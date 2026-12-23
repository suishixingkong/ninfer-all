#include "ops/linear_attention/gated_delta_net/two_stage/launch.h"

#include "core/device_launch.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

namespace ninfer::ops::detail::gated_delta_net::two_stage {
namespace {

struct PrepareShared {
    QkChunk qk;
    ControlChunk control;
    float prefix[kChunkSize];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
#if defined(NINFER_SM70_DEVICE)
    alignas(16) __half qf[kChunkSize * kStateDim];
    alignas(16) __half kf[kChunkSize * kStateDim];
    int q_undo[kChunkSize];
    int k_undo[kChunkSize];
#endif
};

// Power-of-two row scaling for BF16 -> FP16: put a row's maximum in [2^13, 2^14), so every
// normal BF16 entry within 27 binary orders of that maximum maps exactly to FP16 (BF16 has 7
// explicit mantissa bits, FP16 10). `undo` is the exponent to add back to products; a non-finite
// row or one whose exponent cannot be shifted in FP32 returns false and takes the emulated path.
__device__ __forceinline__ bool prepare_row_scale(float maximum, int& undo, float& factor) {
    undo   = 0;
    factor = 1.0f;
    if (maximum == 0.0f) { return true; }
    if (!(maximum > 0.0f && maximum < INFINITY)) { return false; }
    int exponent = 0;
    frexpf(maximum, &exponent);
    if (exponent < -113 || exponent > 128) { return false; }
    factor = ldexpf(1.0f, 14 - exponent);
    undo   = exponent - 14;
    return true;
}

#if defined(NINFER_SM70_DEVICE)
// Volta's native FP16 warp MMA: four independent 8x8x4 products per instruction, one per quad
// pair q = (lane >> 2) & 3. In each quad pair (h = lane / 16), A row and B column are
// (lane & 3) + 4h; accumulator i is row (lane & 1) + (i & 2) + 4h, column
// (i & 4) + (lane & 2) + (i & 1). a0/a1 pack k=0,1 and k=2,3; b0/b1 the same for k.
__device__ __forceinline__ void prepare_mma884_f16(float (&c)[8], unsigned a0, unsigned a1,
                                                   unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                   "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

template <bool Normalize>
__global__
__launch_bounds__(256, 2) void prepare_kernel(Arguments args, QkChunk* __restrict__ qk_workspace,
                                              ControlChunk* __restrict__ control_workspace) {
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    const int head = blockIdx.x % args.value_heads, chunk = blockIdx.x / args.value_heads;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    const int row = tid / 16, col = (tid & 15) * 8;
    const auto qo = (static_cast<std::int64_t>(start + row) * args.qk_heads + qh) * kStateDim;

    float q[8]{}, k[8]{};
    if (row < length) {
        const uint4 qp = load_vec<uint4>(args.q + qo + col);
        const uint4 kp = load_vec<uint4>(args.k + qo + col);
        const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = __bfloat162float(qb[i]);
            k[i] = __bfloat162float(kb[i]);
        }
    }
    if constexpr (Normalize) {
        float qs = 0, ks = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = warp_sum<16>(qs);
        ks             = warp_sum<16>(ks);
        const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= qi;
            k[i] *= ki;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __nv_bfloat16 qb = __float2bfloat16_rn(q[i]);
        const __nv_bfloat16 kb = __float2bfloat16_rn(k[i]);
        q[i]                   = __bfloat162float(qb);
        k[i]                   = __bfloat162float(kb);
        sm.qk.q[vector_index(row, col + i)] = qb;
        sm.qk.k[vector_index(row, col + i)] = kb;
    }
    if (tid < 32) sm.control.padding[tid] = 0;
    if (tid < kChunkSize) {
        const auto off = static_cast<std::int64_t>(start + tid) * args.value_heads + head;
        float g        = tid < length ? args.g[off] : 0.0F;
        sm.beta[tid]   = tid < length ? args.beta[off] : 0.0F;
#pragma unroll
        for (int offset = 1; offset < kChunkSize; offset <<= 1) {
            const float previous = __shfl_up_sync(0xffffU, g, offset, kChunkSize);
            if (tid >= offset) g += previous;
        }
        sm.prefix[tid]         = g;
        sm.control.prefix[tid] = exp2_approx(g * kLog2e);
        const float last       = __shfl_sync(0xffffU, g, kChunkSize - 1, kChunkSize);
        sm.control.suffix[tid] = exp2_approx((last - g) * kLog2e);
    }
#if defined(NINFER_SM70_DEVICE)
    bool fp16_unsafe = false;
    {
        float qmax = 0.0f, kmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qmax = fmaxf(qmax, fabsf(q[i]));
            kmax = fmaxf(kmax, fabsf(k[i]));
        }
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, offset, 16));
            kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, offset, 16));
        }
        int q_undo = 0, k_undo = 0;
        float q_factor = 1.0f, k_factor = 1.0f;
        const bool row_ok =
            prepare_row_scale(qmax, q_undo, q_factor) &&
            prepare_row_scale(kmax, k_undo, k_factor);
        fp16_unsafe = !row_ok;
        if (row_ok) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = q[i] * q_factor;
                const float kv = k[i] * k_factor;
                if ((qv != 0.0f && !(fabsf(qv) >= 0x1p-14f && fabsf(qv) < INFINITY)) ||
                    (kv != 0.0f && !(fabsf(kv) >= 0x1p-14f && fabsf(kv) < INFINITY))) {
                    fp16_unsafe = true;
                }
                sm.qf[row * kStateDim + col + i] = __float2half_rn(qv);
                sm.kf[row * kStateDim + col + i] = __float2half_rn(kv);
            }
            if ((tid & 15) == 0) {
                sm.q_undo[row] = q_undo;
                sm.k_undo[row] = k_undo;
            }
        }
    }
    const bool fp16_fallback = __syncthreads_or(fp16_unsafe);
#else
    __syncthreads();
#endif

    // Both products consume the same represented Q/K that recurrence will load.
    if (tid < 64) {
#if defined(NINFER_SM70_DEVICE)
        if (!fp16_fallback) {
            const int quad = (lane >> 2) & 3, h = lane >> 4, r = lane & 3;
            const bool is_q    = tid >= 32;
            const int arow     = 8 * (quad >> 1) + r + 4 * h;
            const int bcol     = 8 * (quad & 1) + r + 4 * h;
            const __half* asrc = (is_q ? sm.qf : sm.kf) + arow * kStateDim;
            const __half* bsrc = sm.kf + bcol * kStateDim;
            float prod[8]      = {};
#pragma unroll 4
            for (int k0 = 0; k0 < kStateDim; k0 += 4) {
                const uint2 av = *reinterpret_cast<const uint2*>(asrc + k0);
                const uint2 bv = *reinterpret_cast<const uint2*>(bsrc + k0);
                prepare_mma884_f16(prod, av.x, av.y, bv.x, bv.y);
            }
            const int* const undo_a = is_q ? sm.q_undo : sm.k_undo;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = 8 * (quad >> 1) + (lane & 1) + (i & 2) + 4 * h;
                const int cc = 8 * (quad & 1) + (i & 4) + (lane & 2) + (i & 1);
                const float dot = ldexpf(prod[i], undo_a[rr] + sm.k_undo[cc]);
                const float value =
                    rr >= cc ? dot * exp2_approx((sm.prefix[rr] - sm.prefix[cc]) * kLog2e)
                             : 0.0F;
                if (!is_q) {
                    sm.lower[rr * kChunkSize + cc] = rr > cc ? sm.beta[rr] * value : 0.0F;
                } else {
                    sm.control.mqk[square_index(rr, cc)] = value;
                }
            }
        } else
#endif
        {
        const auto* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4]{};
#pragma unroll
        for (int offset = 0; offset < kStateDim; offset += 16) {
            unsigned af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                   offset + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned bf[2];
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7),
                                                             offset + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3],
                         bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8;
                const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                const float value =
                    r >= c ? acc[n][i] * exp2_approx((sm.prefix[r] - sm.prefix[c]) * kLog2e) : 0.0F;
                if (tid < 32)
                    sm.lower[r * kChunkSize + c] = r > c ? sm.beta[r] * value : 0.0F;
                else
                    sm.control.mqk[square_index(r, c)] = value;
            }
        }
        }
    }
    __syncthreads();
    if (tid < 32) {
        const int c = lane & 15;
#pragma unroll
        for (int r = 0; r < kChunkSize; ++r) {
            float value = r == c ? 1.0F : 0.0F;
#pragma unroll
            for (int j = 0; j < r; ++j)
                value = fmaf(-sm.lower[r * kChunkSize + j], sm.control.solve[square_index(j, c)],
                             value);
            if (lane < 16) sm.control.solve[square_index(r, c)] = value;
            __syncwarp();
        }
    }
    __syncthreads();
    sm.control.solve[square_index(row, tid & 15)] *= sm.beta[tid & 15];
    __syncthreads();

    const int chunks = chunk_count(args.tokens);
    auto* ctrl       = reinterpret_cast<uint4*>(control_workspace +
                                                static_cast<std::int64_t>(head) * chunks + chunk);
    const auto* src  = reinterpret_cast<const uint4*>(&sm.control);
    if (tid < sizeof(ControlChunk) / 16) ctrl[tid] = src[tid];
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid; i < sizeof(QkChunk) / 16; i += 256) dst[i] = data[i];
    }
}
} // namespace

void launch_prepare(const Arguments& args, QkChunk* qk, ControlChunk* control, bool normalize_qk,
                    cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(static_cast<std::int64_t>(args.value_heads) *
                                                  chunk_count(args.tokens));
    if (normalize_qk)
        prepare_kernel<true><<<blocks, 256, 0, stream>>>(args, qk, control);
    else
        prepare_kernel<false><<<blocks, 256, 0, stream>>>(args, qk, control);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gated_delta_net::two_stage
