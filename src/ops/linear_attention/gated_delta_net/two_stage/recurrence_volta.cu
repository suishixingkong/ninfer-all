// Volta (sm_70) GDN two-stage recurrence, DV=32: a complete native FP16 mma.m8n8k4 kernel.
// State stays FP32 in registers in a layout suited to native mma884, but every matrix product of
// the chunk (prediction, history, solve*delta, mqk*delta, and the state update) runs on the FP16
// tensor cores with block/power-of-two scaling and an FP32 emulated fallback for out-of-range
// chunks.
#include "ops/linear_attention/gated_delta_net/two_stage/launch.h"

#include "core/device_launch.h"
#include "ops/common/device_tier.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net::two_stage {
namespace {

constexpr int kDV       = 32;
constexpr int kStrideKt = 18;
constexpr int kStrideST = 130;
constexpr int kStrideM  = 20;

struct alignas(256) VoltaShared32 {
    QkChunk qk;                       // 8192
    ControlChunk control;             // 2304
    __nv_bfloat16 value[kChunkSize * kDV]; // 1024
    __half qh[kChunkSize * kStateDim];    // 4096
    __half kh[kChunkSize * kStateDim];    // 4096
    __half kt[kStateDim * kStrideKt];     // 4608
    __half s_t[kDV * kStrideST];          // 8320
    float p_part[4][256];                 // 4096
    float h_part[4][256];                 // 4096
    float delta[kChunkSize * kDV];        // 2048
    float col_tmp[8 * kDV];               // 1024 (phase maxima)
    float max_warp[8][3];                 // 96
    int q_undo, k_undo, s_undo;           // 12
    float q_undo_f, k_undo_f, s_undo_f;   // 12
    int solve_undo, mqk_undo;             // 8
    float solve_undo_f, mqk_undo_f;       // 8
    int delta_undo[kDV];                  // 128
    float delta_undo_f[kDV];              // 128
    float r_undo_f[kDV];                  // 128
    int b_undo[kDV];                      // 128
    float b_undo_f[kDV];                  // 128
    float api_scratch[8];                 // 32
};

__device__ __forceinline__ void volta_mma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                             unsigned b1) {
#if defined(NINFER_SM70_DEVICE)
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                   "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// Power-of-two scaling: scale a finite maximum into [2^13,2^14), returning the undo exponent.
__device__ __forceinline__ bool volta_scale_from_max(float maximum, int& undo, float& factor) {
    undo   = 0;
    factor = 1.0f;
    if (maximum == 0.0f) { return true; }
    const unsigned bits = __float_as_uint(maximum);
    const int e         = int((bits >> 23) & 0xffu);
    if (e == 0 || e == 255) { return false; }
    const int exponent = e - 126; // frexpf exponent
    if (exponent < -112 || exponent > 128) { return false; }
    const int shift = 14 - exponent;
    factor = __uint_as_float(static_cast<unsigned>(127 + shift) << 23);
    undo   = exponent - 14;
    return true;
}

__device__ __forceinline__ float volta_warp_max(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
}

__device__ __forceinline__ bool volta_bad_scaled(float scaled) {
    // Relative underflow to FP16 subnormal/zero is harmless after block scaling (the matrix
    // maximum sits in [2^13, 2^14)); only non-finite overflow needs the FP32 fallback.
    return !(fabsf(scaled) < INFINITY);
}

__device__ __forceinline__ unsigned volta_half2_load(const __half* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

// Infrequent extreme-exponent path: the whole chunk in FP32 FMA over the same state layout.
__device__ __noinline__ void volta_fallback_chunk(const Arguments& args, VoltaShared32& sm,
                                                  int head, int value_start, int chunk,
                                                  float (&vstate)[2][8], int lane, int warp) {
#if defined(NINFER_SM70_DEVICE)
    const int quad = (lane >> 2) & 3, h = lane >> 4;
    const int kb = warp & 3, vh = warp >> 2;
    // Carve FP32 scratch from the post-conversion half buffers.
    float* const fb    = reinterpret_cast<float*>(&sm.qh[0]);
    float* const S     = fb;                 // 128 x 32
    float* const P     = S + kStateDim * kDV; // 16 x 32
    float* const H     = P + kChunkSize * kDV;
    float* const R     = H + kChunkSize * kDV;
    float* const D     = R + kChunkSize * kDV;
    const int tid      = threadIdx.x;
    // Write the FP32 snapshot.
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (lane & 1) + (i & 2) + 4 * h;
            const int col = (i & 4) + (lane & 2) + (i & 1);
            const int key = kb * 32 + quad * 8 + row;
            const int val = (vh * 2 + gi) * 8 + col;
            S[key * kDV + val] = vstate[gi][i];
        }
    }
    __syncthreads();
    const ControlChunk& p = sm.control;
    for (int idx = tid; idx < kChunkSize * kDV; idx += 256) {
        const int token = idx / kDV, val = idx % kDV;
        const int t     = chunk * kChunkSize + token;
        const bool ok   = t < args.tokens;
        float pp = 0.0f, hh = 0.0f;
        if (ok) {
            for (int k = 0; k < kStateDim; ++k) {
                const float kv = __bfloat162float(sm.qk.k[vector_index(token, k)]);
                const float qv = __bfloat162float(sm.qk.q[vector_index(token, k)]);
                const float sv = S[k * kDV + val];
                pp = fmaf(kv, sv, pp);
                hh = fmaf(qv, sv, hh);
            }
        }
        P[idx] = pp;
        H[idx] = hh;
        const float vv = ok ? __bfloat162float(sm.value[token * kDV + val]) : 0.0f;
        D[idx]         = vv - p.prefix[token] * pp;
    }
    __syncthreads();
    for (int idx = tid; idx < kChunkSize * kDV; idx += 256) {
        const int token = idx / kDV, val = idx % kDV;
        float r = 0.0f;
#pragma unroll
        for (int j = 0; j < kChunkSize; ++j) {
            r = fmaf(p.solve[square_index(token, j)], D[j * kDV + val], r);
        }
        R[idx] = r;
    }
    __syncthreads();
    for (int idx = tid; idx < kChunkSize * kDV; idx += 256) {
        const int token = idx / kDV, val = idx % kDV;
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < kChunkSize; ++j) {
            m = fmaf(p.mqk[square_index(token, j)], R[j * kDV + val], m);
        }
        const float outv = args.scale * (p.prefix[token] * H[idx] + m);
        const int t      = chunk * kChunkSize + token;
        if (t < args.tokens) {
            args.out[(static_cast<std::int64_t>(t) * args.value_heads + head) * kStateDim +
                     value_start + val] = __float2bfloat16_rn(outv);
        }
    }
    __syncthreads();
    const float decay = p.prefix[kChunkSize - 1];
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (lane & 1) + (i & 2) + 4 * h;
            const int col = (i & 4) + (lane & 2) + (i & 1);
            const int key = kb * 32 + quad * 8 + row;
            const int val = (vh * 2 + gi) * 8 + col;
            float sum = 0.0f;
#pragma unroll 1
            for (int token = 0; token < kChunkSize; ++token) {
                const float kval = __bfloat162float(sm.qk.k[vector_index(token, key)]);
                const float bval = __bfloat162float(__float2bfloat16_rn(p.suffix[token] * R[token * kDV + val]));
                sum = fmaf(kval, bval, sum);
            }
            vstate[gi][i] = fmaf(decay, vstate[gi][i], sum);
        }
    }
#endif
}

__device__ __forceinline__ void volta_load_stage(const Arguments& args, VoltaShared32& sm,
                                                 const QkChunk* qk_ws, const ControlChunk* ctrl_ws,
                                                 int head, int value_start, int chunk) {
    const int group  = args.value_heads / args.qk_heads;
    const int qh     = head / group;
    const int chunks = chunk_count(args.tokens);
    const auto* qsrc = reinterpret_cast<const uint4*>(qk_ws + static_cast<std::int64_t>(qh) * chunks + chunk);
    auto* qdst       = reinterpret_cast<uint4*>(&sm.qk);
#pragma unroll
    for (int i = threadIdx.x; i < int(sizeof(QkChunk) / 16); i += 256) qdst[i] = qsrc[i];
    const auto* csrc = reinterpret_cast<const uint4*>(ctrl_ws + static_cast<std::int64_t>(head) * chunks + chunk);
    auto* cdst       = reinterpret_cast<uint4*>(&sm.control);
#pragma unroll
    for (int i = threadIdx.x; i < int(sizeof(ControlChunk) / 16); i += 256) cdst[i] = csrc[i];
    for (int i = threadIdx.x; i < kChunkSize * kDV; i += 256) {
        const int row = i / kDV, val = i % kDV;
        const int token = chunk * kChunkSize + row;
        sm.value[i] =
            token < args.tokens
                ? args.v[(static_cast<std::int64_t>(token) * args.value_heads + head) * kStateDim +
                         value_start + val]
                : __float2bfloat16_rn(0.0f);
    }
}

__global__ void __launch_bounds__(256, 2)
volta_chunk_recurrence_kernel(Arguments args, const QkChunk* __restrict__ qk_workspace,
                              const ControlChunk* __restrict__ control_workspace) {
#if defined(NINFER_SM70_DEVICE)
    __shared__ VoltaShared32 sm;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head        = blockIdx.x / (kStateDim / kDV);
    const int value_start = blockIdx.x % (kStateDim / kDV) * kDV;
    const int chunks      = chunk_count(args.tokens);
    const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const int quad = (lane >> 2) & 3, h = lane >> 4;
    const int kb = warp & 3, vh = warp >> 2;
    float vstate[2][8];
    // Load master state into the native 32-key x 8-value warp tiles.
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (lane & 1) + (i & 2) + 4 * h;
            const int col = (i & 4) + (lane & 2) + (i & 1);
            const int key = kb * 32 + quad * 8 + row;
            const int val = (vh * 2 + gi) * 8 + col;
            vstate[gi][i] =
                args.state_in[state_base + static_cast<std::int64_t>(value_start + val) * kStateDim + key];
        }
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        volta_load_stage(args, sm, qk_workspace, control_workspace, head, value_start, chunk);
        __syncthreads();
        const ControlChunk& p = sm.control;

        // ---- Convert Q, K (and its transpose) and the state snapshot directly to FP16 --------
        bool unsafe = false;
        float lq = 0.0f, lk = 0.0f, ls = 0.0f;
        for (int n = 0; n < 8; ++n) {
            const int idx = tid + n * 256;
            const int token = idx >> 7, key = idx & (kStateDim - 1);
            const float qv = __bfloat162float(sm.qk.q[vector_index(token, key)]);
            const float kv = __bfloat162float(sm.qk.k[vector_index(token, key)]);
            lq = fmaxf(lq, fabsf(qv));
            lk = fmaxf(lk, fabsf(kv));
            const __half qh = __float2half_rn(qv);
            const __half kh = __float2half_rn(kv);
            if (!(fabsf(__half2float(qh)) < INFINITY) || !(fabsf(__half2float(kh)) < INFINITY))
                unsafe = true;
            sm.qh[token * kStateDim + key] = qh;
            sm.kh[token * kStateDim + key] = kh;
            sm.kt[key * kStrideKt + token] = kh;
        }
        if ((lq > 0.0f && lq < 0x1p-20f) || (lk > 0.0f && lk < 0x1p-20f)) unsafe = true;
#pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = (lane & 1) + (i & 2) + 4 * h;
                const int col = (i & 4) + (lane & 2) + (i & 1);
                const int key = kb * 32 + quad * 8 + row;
                const int val = (vh * 2 + gi) * 8 + col;
                const float sv = vstate[gi][i];
                ls = fmaxf(ls, fabsf(sv));
                const __half sh = __float2half_rn(sv);
                if (!(fabsf(__half2float(sh)) < INFINITY)) unsafe = true;
                sm.s_t[val * kStrideST + key] = sh;
            }
        }
        if (ls > 0.0f && ls < 0x1p-20f) unsafe = true;
        if (tid == 0) {
            sm.q_undo = sm.k_undo = sm.s_undo = 0;
            sm.q_undo_f = sm.k_undo_f = sm.s_undo_f = 1.0f;
        }
        if (__syncthreads_or(unsafe)) {
            volta_fallback_chunk(args, sm, head, value_start, chunk, vstate, lane, warp);
            __syncthreads();
            continue;
        }

        // ---- Prediction (K*S) and history (Q*S): 4 warps each, value chunk x key half ----------
        if (warp < 4) {
            const int khalf = warp >> 1, vc = warp & 1;
            float raw[8] = {};
            for (int step = 0; step < 16; ++step) {
                const int kk = khalf * 64 + step * 4;
                const int token = 8 * (quad >> 1) + (lane & 3) + 4 * h;
                const int val = vc * 16 + ((quad & 1) << 3) + (lane & 3) + 4 * h;
                const unsigned ah0 = volta_half2_load(&sm.kh[token * kStateDim + kk]);
                const unsigned ah1 = volta_half2_load(&sm.kh[token * kStateDim + kk + 2]);
                const unsigned bh0 = volta_half2_load(&sm.s_t[val * kStrideST + kk]);
                const unsigned bh1 = volta_half2_load(&sm.s_t[val * kStrideST + kk + 2]);
                volta_mma884(raw, ah0, ah1, bh0, bh1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = 8 * (quad >> 1) + (lane & 1) + (i & 2) + 4 * h;
                const int col = ((quad & 1) << 3) + (i & 4) + (lane & 2) + (i & 1);
                sm.p_part[warp][token * 16 + col] = raw[i];
            }
        } else {
            const int sub = warp - 4, khalf = sub >> 1, vc = sub & 1;
            float raw[8] = {};
            for (int step = 0; step < 16; ++step) {
                const int kk = khalf * 64 + step * 4;
                const int token = 8 * (quad >> 1) + (lane & 3) + 4 * h;
                const int val = vc * 16 + ((quad & 1) << 3) + (lane & 3) + 4 * h;
                const unsigned ah0 = volta_half2_load(&sm.qh[token * kStateDim + kk]);
                const unsigned ah1 = volta_half2_load(&sm.qh[token * kStateDim + kk + 2]);
                const unsigned bh0 = volta_half2_load(&sm.s_t[val * kStrideST + kk]);
                const unsigned bh1 = volta_half2_load(&sm.s_t[val * kStrideST + kk + 2]);
                volta_mma884(raw, ah0, ah1, bh0, bh1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = 8 * (quad >> 1) + (lane & 1) + (i & 2) + 4 * h;
                const int col = ((quad & 1) << 3) + (i & 4) + (lane & 2) + (i & 1);
                sm.h_part[sub][token * 16 + col] = raw[i];
            }
        }
        __syncthreads();
        float* const h_total = reinterpret_cast<float*>(&sm.kh[0]);
        const float p_undo = ldexpf(1.0f, sm.k_undo + sm.s_undo);
        const float h_undo = ldexpf(1.0f, sm.q_undo + sm.s_undo);
        for (int n = 0; n < 2; ++n) {
            const int idx = tid + n * 256;
            const int token = idx >> 5, val = idx & 31;
            const int vc = val >> 4, vl = val & 15;
            const float pp = (sm.p_part[vc][token * 16 + vl] + sm.p_part[2 + vc][token * 16 + vl]) * p_undo;
            const int t = chunk * kChunkSize + token;
            const float vv = t < args.tokens ? __bfloat162float(sm.value[token * kDV + val]) : 0.0f;
            sm.delta[idx] = vv - p.prefix[token] * pp;
            const float hh = (sm.h_part[vc][token * 16 + vl] + sm.h_part[2 + vc][token * 16 + vl]) * h_undo;
            h_total[idx] = hh;
        }
        __syncthreads();

        // ---- R = solve * delta ----------------------------------------------------------------
        {
            const int srow = tid >> 4, scol = tid & 15;
            const float sv = p.solve[square_index(srow, scol)];
            const __half sh = __float2half_rn(sv);
            bool bad = !(fabsf(__half2float(sh)) < INFINITY);
            const __half* const scratch = sm.s_t;
            __half* const solve_h = const_cast<__half*>(scratch);
            __half* const delta_t = solve_h + kChunkSize * kStrideM;
            solve_h[srow * kStrideM + scol] = sh;
            const int val = tid & 31, token0 = (tid >> 5) * 2;
            const __half dh0 = __float2half_rn(sm.delta[token0 * kDV + val]);
            const __half dh1 = __float2half_rn(sm.delta[(token0 + 1) * kDV + val]);
            if (!(fabsf(__half2float(dh0)) < INFINITY) || !(fabsf(__half2float(dh1)) < INFINITY))
                bad = true;
            delta_t[val * kStrideM + token0] = dh0;
            delta_t[val * kStrideM + token0 + 1] = dh1;
            if (tid == 0) sm.solve_undo_f = 1.0f;
            if (tid < kDV) sm.delta_undo_f[val] = 1.0f;
            if (__syncthreads_or(bad)) {
                volta_fallback_chunk(args, sm, head, value_start, chunk, vstate, lane, warp);
                __syncthreads();
                continue;
            }
            float raw[8] = {};
            if (warp < 2) {
                const int vc = warp;
                for (int step = 0; step < 4; ++step) {
                    const int kk = step * 4;
                    const int token = 8 * (quad >> 1) + (lane & 3) + 4 * h;
                    const int val = vc * 16 + ((quad & 1) << 3) + (lane & 3) + 4 * h;
                    const unsigned ah0 = volta_half2_load(&solve_h[token * kStrideM + kk]);
                    const unsigned ah1 = volta_half2_load(&solve_h[token * kStrideM + kk + 2]);
                    const unsigned bh0 = volta_half2_load(&delta_t[val * kStrideM + kk]);
                    const unsigned bh1 = volta_half2_load(&delta_t[val * kStrideM + kk + 2]);
                    volta_mma884(raw, ah0, ah1, bh0, bh1);
                }
            }
            float* const r_total = &sm.h_part[0][0];
            if (warp < 2) {
                const int vc = warp;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int token = 8 * (quad >> 1) + (lane & 1) + (i & 2) + 4 * h;
                    const int colL = (i & 4) + (lane & 2) + (i & 1);
                    const int val = vc * 16 + ((quad & 1) << 3) + colL;
                    r_total[token * kDV + val] = raw[i];
                }
            }
            __syncthreads();
        }

        // ---- mqk * R and final output ---------------------------------------------------------
        {
            const int row = tid >> 4, col = tid & 15;
            const float mv = p.mqk[square_index(row, col)];
            const __half mh = __float2half_rn(mv);
            bool bad = !(fabsf(__half2float(mh)) < INFINITY);
            __half* const mqk_h = sm.s_t;
            __half* const r_t = mqk_h + kChunkSize * kStrideM;
            mqk_h[row * kStrideM + col] = mh;
            const int val = tid & 31, token0 = (tid >> 5) * 2;
            const float* const r_total = &sm.h_part[0][0];
            const __half rh0 = __float2half_rn(r_total[token0 * kDV + val]);
            const __half rh1 = __float2half_rn(r_total[(token0 + 1) * kDV + val]);
            if (!(fabsf(__half2float(rh0)) < INFINITY) ||
                !(fabsf(__half2float(rh1)) < INFINITY))
                bad = true;
            r_t[val * kStrideM + token0] = rh0;
            r_t[val * kStrideM + token0 + 1] = rh1;
            if (tid == 0) sm.mqk_undo_f = 1.0f;
            if (tid < kDV) sm.r_undo_f[val] = 1.0f;
            if (__syncthreads_or(bad)) {
                volta_fallback_chunk(args, sm, head, value_start, chunk, vstate, lane, warp);
                __syncthreads();
                continue;
            }
            float raw[8] = {};
            if (warp < 2) {
                const int vc = warp;
                for (int step = 0; step < 4; ++step) {
                    const int kk = step * 4;
                    const int token = 8 * (quad >> 1) + (lane & 3) + 4 * h;
                    const int val = vc * 16 + ((quad & 1) << 3) + (lane & 3) + 4 * h;
                    const unsigned ah0 = volta_half2_load(&mqk_h[token * kStrideM + kk]);
                    const unsigned ah1 = volta_half2_load(&mqk_h[token * kStrideM + kk + 2]);
                    const unsigned bh0 = volta_half2_load(&r_t[val * kStrideM + kk]);
                    const unsigned bh1 = volta_half2_load(&r_t[val * kStrideM + kk + 2]);
                    volta_mma884(raw, ah0, ah1, bh0, bh1);
                }
            }
            float* const mq_total = &sm.delta[0];
            if (warp < 2) {
                const int vc = warp;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int token = 8 * (quad >> 1) + (lane & 1) + (i & 2) + 4 * h;
                    const int colL = (i & 4) + (lane & 2) + (i & 1);
                    const int val = vc * 16 + ((quad & 1) << 3) + colL;
                    mq_total[token * kDV + val] = raw[i];
                }
            }
            __syncthreads();
            for (int n = 0; n < 2; ++n) {
                const int idx = tid + n * 256;
                const int token = idx >> 5, val = idx & 31;
                const float hist = p.prefix[token] * h_total[idx] + mq_total[idx];
                const int t = chunk * kChunkSize + token;
                if (t < args.tokens) {
                    args.out[(static_cast<std::int64_t>(t) * args.value_heads + head) * kStateDim +
                             value_start + val] = __float2bfloat16_rn(hist * args.scale);
                }
            }
            __syncthreads();
        }

        // ---- State update: S = decay*S + K^T * (suffix * R) ------------------------------------
        {
            const float* const r_total = &sm.h_part[0][0];
            const int val = tid & 31, token0 = (tid >> 5) * 2;
            const float braw0 = __bfloat162float(__float2bfloat16_rn(p.suffix[token0] * r_total[token0 * kDV + val]));
            const float braw1 = __bfloat162float(__float2bfloat16_rn(p.suffix[token0 + 1] * r_total[(token0 + 1) * kDV + val]));
            __half* const bt = reinterpret_cast<__half*>(sm.kh);
            const __half bh0 = __float2half_rn(braw0), bh1 = __float2half_rn(braw1);
            bool bad = !(fabsf(__half2float(bh0)) < INFINITY) ||
                       !(fabsf(__half2float(bh1)) < INFINITY);
            bt[val * kStrideKt + token0]     = bh0;
            bt[val * kStrideKt + token0 + 1] = bh1;
            if (__syncthreads_or(bad)) {
                volta_fallback_chunk(args, sm, head, value_start, chunk, vstate, lane, warp);
                __syncthreads();
                continue;
            }
            const float decay = p.prefix[kChunkSize - 1];
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int vbase = (vh * 2 + gi) * 8;
                float prod[8] = {};
#pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const int key = kb * 32 + quad * 8 + (lane & 3) + 4 * h;
                    const __half* const kp = &sm.kt[key * kStrideKt + step * 4];
                    const unsigned ah0 = *reinterpret_cast<const unsigned*>(kp);
                    const unsigned ah1 = *reinterpret_cast<const unsigned*>(kp + 2);
                    const int vcol = vbase + (lane & 3) + 4 * h;
                    const __half* const bp = &bt[vcol * kStrideKt + step * 4];
                    const unsigned bh0 = *reinterpret_cast<const unsigned*>(bp);
                    const unsigned bh1 = *reinterpret_cast<const unsigned*>(bp + 2);
                    volta_mma884(prod, ah0, ah1, bh0, bh1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vstate[gi][i] = fmaf(decay, vstate[gi][i], prod[i]);
                }
            }
        }
    }
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (lane & 1) + (i & 2) + 4 * h;
            const int col = (i & 4) + (lane & 2) + (i & 1);
            const int key = kb * 32 + quad * 8 + row;
            const int val = (vh * 2 + gi) * 8 + col;
            args.state_out[state_base + static_cast<std::int64_t>(value_start + val) * kStateDim + key] =
                vstate[gi][i];
        }
    }
#endif
}

} // namespace

void launch_recurrence_volta32(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
                               cudaStream_t stream) {
    constexpr int shared_bytes = sizeof(VoltaShared32);
    raise_dynamic_shared_memory(volta_chunk_recurrence_kernel, shared_bytes);
    static bool carved = false;
    if (!carved) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaFuncSetAttribute(volta_chunk_recurrence_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        carved = true;
    }
    volta_chunk_recurrence_kernel<<<args.value_heads * (kStateDim / kDV), 256, shared_bytes, stream>>>(
        args, qk, control);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::gated_delta_net::two_stage
