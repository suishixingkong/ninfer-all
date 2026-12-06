#pragma once

// The packed dense Softmax Attention of the vision tower on sm_70 (Tesla V100). The tier above
// runs kernel.cuh's tiles as m16n8k16 BF16 products, which sm_70 emulates on CUDA cores at about
// a twelfth of Volta's tensor rate; this one keeps the same tiles and issues Volta's own
// mma.m8n8k4 on FP16 operands.
//
// A warp owns eight query rows and walks its segment's keys in tiles of 32:
//   S = Q K^T   .row.col  a quad pair takes eight keys, each lane four dimensions of one key (B)
//                         and four of one query row (A), nine 8-dimension steps of the head
//   softmax     FP32 online, each row's maximum and sum over the four quad pairs
//   P           the warp's shared FP16 tile, read back four keys at a time as PV's A
//   O += P V    .row.col  a quad pair takes one 8-dimension window (8 qp), each lane four
//                         contiguous keys of one dimension (B, from a transposed V tile) and four
//                         keys of one query row (A)
//
// Seventy-two head dimensions are nine QK steps and three PV rounds of 32; the third round only
// quad pair 0 fills (d 64..71), so the other pairs run it with accumulators nothing stores. That
// costs a third of PV's products and keeps every tile one warp-wide instruction sequence.
//
// Q, K and V stay BF16 in shared memory and convert in registers: BF16 -> FP16 is exact below
// 65504, which the tower's post-norm activations are, for one operation a pair.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/common/history_rescale.cuh"
#include "ops/softmax_attention/dense/packed/kernel.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops {

// Volta's 8x8x4 FP16 product. RowB selects `.row.row` (B's four halves are four dimensions of
// one key) over `.row.col` (four keys of one dimension).
template <bool RowB>
__device__ __forceinline__ void packed_attention_mma884(float (&c)[8], unsigned a0, unsigned a1,
                                                        unsigned b0, unsigned b1) {
#if defined(NINFER_SM70_DEVICE)
    if constexpr (RowB) {
        asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                       "+f"(c[6]), "+f"(c[7])
                     : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                       "+f"(c[6]), "+f"(c[7])
                     : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    }
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#endif
}

// Two BF16 as one FP16 pair.
__device__ __forceinline__ unsigned packed_attention_f16x2(unsigned bf16x2) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bf16x2);
    const __half2 p        = __floats2half2_rn(__bfloat162float(b.x), __bfloat162float(b.y));
    return *reinterpret_cast<const unsigned*>(&p);
}

__device__ __forceinline__ uint4 packed_attention_zero8() { return make_uint4(0u, 0u, 0u, 0u); }

// PV's dimension of element i of round n: 32 n + 8 qp + (i & 4) + (lane & 2) + (i & 1).
__device__ __forceinline__ int packed_attention_acc_dim(int lane, int n, int i) {
    return 32 * n + 8 * ((lane >> 2) & 3) + (i & 4) + (lane & 2) + (i & 1);
}

// V transposed for PV: dimension d of key k at d * kStride + k, kStride padded to 36 keys so the
// eight dimensions a warp reads land on distinct banks.
inline constexpr int kPackedAttentionVStride = 36;

// BF16 rows of `rows` into shared memory, zero past the segment's end. The rows are Dp halves
// apart, so a 16-byte store stays aligned; nothing is swizzled, as this kernel reads 16 bytes of
// one row at a time.
template <int Threads>
__device__ __forceinline__ void packed_attention_stage_sm70(__nv_bfloat16* dst,
                                                            const __nv_bfloat16* src, int row0,
                                                            int end, int head, int rows, int tid,
                                                            std::int64_t stride_d,
                                                            std::int64_t stride_h,
                                                            std::int64_t stride_t) {
    constexpr int Dp          = kPackedAttentionHeadDim;
    constexpr int VecsPerRow  = kPackedAttentionHeadDim / 8;
    for (int chunk = tid; chunk < rows * VecsPerRow; chunk += Threads) {
        const int row       = chunk / VecsPerRow;
        const int d         = (chunk % VecsPerRow) * 8;
        const bool in_range = row0 + row < end;
        cp_async_zfill<16, Cache::cg>(
            dst + row * Dp + d,
            packed_attention_ptr(src, stride_d, stride_h, stride_t, d, head,
                                 in_range ? row0 + row : row0),
            in_range ? 16 : 0);
    }
}

// V into its transposed tile. The reads are issued before the scores are computed so their
// latency overlaps that work; the barrier before PV publishes the stores.
template <int Bc, int Threads>
__device__ __forceinline__ void packed_attention_stage_v_sm70(__half* v_t,
                                                             const __nv_bfloat16* src, int key0,
                                                             int end, int head, int tid,
                                                             std::int64_t stride_d,
                                                             std::int64_t stride_h,
                                                             std::int64_t stride_t) {
    constexpr int D       = kPackedAttentionHeadDim;
    constexpr int Chunks  = D / 8;
    for (int chunk = tid; chunk < Bc * Chunks; chunk += Threads) {
        const int key       = chunk / Chunks;
        const int d         = (chunk % Chunks) * 8;
        const bool in_range = key0 + key < end;
        const __nv_bfloat16* from = packed_attention_ptr(
            src, stride_d, stride_h, stride_t, d, head, in_range ? key0 + key : key0);
        const uint4 v8 = in_range ? *reinterpret_cast<const uint4*>(from) : packed_attention_zero8();
        const unsigned lo[4] = {packed_attention_f16x2(v8.x), packed_attention_f16x2(v8.y),
                                packed_attention_f16x2(v8.z), packed_attention_f16x2(v8.w)};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned pair = (i & 1) ? (lo[i / 2] >> 16) : (lo[i / 2] & 0xFFFFu);
            v_t[std::int64_t(d + i) * kPackedAttentionVStride + key] =
                *reinterpret_cast<const __half*>(&pair);
        }
    }
}

template <int Warps, int Bc>
__launch_bounds__(32 * Warps) __global__ void packed_attention_flash_sm70_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const PackedAttentionTile* __restrict__ tiles,
    std::int32_t tokens, std::int32_t uniform_segment_length, __nv_bfloat16* __restrict__ out,
    std::int64_t q_stride_d, std::int64_t q_stride_h, std::int64_t q_stride_t,
    std::int64_t k_stride_d, std::int64_t k_stride_h, std::int64_t k_stride_t,
    std::int64_t v_stride_d, std::int64_t v_stride_h, std::int64_t v_stride_t) {
    constexpr int D             = kPackedAttentionHeadDim;
    constexpr int Dp            = kPackedAttentionHeadDim;
    constexpr int Threads       = 32 * Warps;
    constexpr int Br            = 8 * Warps;
    constexpr int PStride       = 40;
    constexpr float ScaleLog2E  = 0.11785113019775792073f * 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    PackedAttentionTile tile;
    if (tiles != nullptr) {
        tile = tiles[blockIdx.x];
    } else if (uniform_segment_length > 0) {
        const int tiles_per_segment = (uniform_segment_length + Br - 1) / Br;
        const int segment           = static_cast<int>(blockIdx.x) / tiles_per_segment;
        const int tile_in_segment   = static_cast<int>(blockIdx.x) - segment * tiles_per_segment;
        const int begin             = segment * uniform_segment_length;
        tile = {begin + tile_in_segment * Br, begin, begin + uniform_segment_length, 0};
    } else {
        tile = {static_cast<std::int32_t>(blockIdx.x) * Br, 0, tokens, 0};
    }
    if (tile.q0 < 0) { return; }
    const int head  = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* q_s  = shared;
    __nv_bfloat16* k_s  = q_s + Br * Dp;
    __half* v_t         = reinterpret_cast<__half*>(k_s + Bc * Dp);
    __half* p_s         = v_t + D * kPackedAttentionVStride;

    const int qp        = (lane >> 2) & 3;
    const int h         = lane >> 4;
    const int a_row     = (lane & 3) + 4 * h; // this lane's query row of its warp's eight
    const int warp_row0 = warp * 8;

    packed_attention_stage_sm70<Threads>(q_s, q, tile.q0, tile.end, head, Br, tid, q_stride_d,
                                         q_stride_h, q_stride_t);

    float acc[3][8];
#pragma unroll
    for (int n = 0; n < 3; ++n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[n][i] = 0.0f; }
    }
    float m_a    = -CUDART_INF_F;
    float m_b    = -CUDART_INF_F;
    float l_a    = 0.0f;
    float l_b    = 0.0f;
    __half* p_tile = p_s + warp * 8 * PStride;

    cp_commit();
    packed_attention_stage_sm70<Threads>(k_s, k, tile.begin, tile.end, head, Bc, tid, k_stride_d,
                                         k_stride_h, k_stride_t);
    cp_commit();

    const int key_blocks = (tile.end - tile.begin + Bc - 1) / Bc;
    for (int kb = 0; kb < key_blocks; ++kb) {
        const int key0 = tile.begin + kb * Bc;
        cp_wait<0>();
        __syncthreads();

        packed_attention_stage_v_sm70<Bc, Threads>(v_t, v, key0, tile.end, head, tid, v_stride_d,
                                                   v_stride_h, v_stride_t);

        // S = Q K^T: this lane's key among its quad pair's eight, and its query row.
        const int key_lane      = key0 + qp * 8 + (lane & 3) + 4 * h;
        const bool key_lane_live = key_lane < tile.end;
        float score[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { score[i] = 0.0f; }
#pragma unroll
        for (int step = 0; step < D; step += 8) {
            const uint4 q8 = *reinterpret_cast<const uint4*>(q_s + (warp_row0 + a_row) * Dp + step);
            const uint4 k8 = key_lane_live
                                 ? *reinterpret_cast<const uint4*>(
                                       k_s + (key_lane - key0) * Dp + step)
                                 : packed_attention_zero8();
            packed_attention_mma884<false>(score, packed_attention_f16x2(q8.x),
                                           packed_attention_f16x2(q8.y),
                                           packed_attention_f16x2(k8.x),
                                           packed_attention_f16x2(k8.y));
            packed_attention_mma884<false>(score, packed_attention_f16x2(q8.z),
                                           packed_attention_f16x2(q8.w),
                                           packed_attention_f16x2(k8.z),
                                           packed_attention_f16x2(k8.w));
        }

        // Mask, scale, and this tile's maxima for the lane's two rows (a: i & 2 == 0).
        float block_max_a = -CUDART_INF_F;
        float block_max_b = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key    = key0 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
            const int query  = tile.q0 + warp_row0 + (lane & 1) + (i & 2) + 4 * h;
            const bool keep  = query < tile.end && key < tile.end;
            score[i]         = keep ? score[i] : -CUDART_INF_F;
            if ((i & 2) != 0) {
                block_max_b = fmaxf(block_max_b, score[i]);
            } else {
                block_max_a = fmaxf(block_max_a, score[i]);
            }
        }
#pragma unroll
        for (int mask = 2; mask <= 8; mask <<= 1) {
            block_max_a = fmaxf(block_max_a, __shfl_xor_sync(FullMask, block_max_a, mask));
            block_max_b = fmaxf(block_max_b, __shfl_xor_sync(FullMask, block_max_b, mask));
        }

        const float next_m_a = fmaxf(m_a, block_max_a);
        const float next_m_b = fmaxf(m_b, block_max_b);
        const float m_a_l2   = next_m_a * ScaleLog2E;
        const float m_b_l2   = next_m_b * ScaleLog2E;
        const float alpha_a  = softmax_history_rescale(m_a, ScaleLog2E, m_a_l2);
        const float alpha_b  = softmax_history_rescale(m_b, ScaleLog2E, m_b_l2);

        float block_sum_a = 0.0f;
        float block_sum_b = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool upper = (i & 2) != 0;
            const float m_l2 = upper ? m_b_l2 : m_a_l2;
            const float p    = score[i] > -CUDART_INF_F
                                   ? exp2_approx(__fmaf_rn(score[i], ScaleLog2E, -m_l2))
                                   : 0.0f;
            if (upper) {
                block_sum_b += p;
            } else {
                block_sum_a += p;
            }
            const int row = (lane & 1) + (i & 2) + 4 * h;
            const int col = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
            p_tile[row * PStride + col] = __float2half_rn(p);
        }
#pragma unroll
        for (int mask = 2; mask <= 8; mask <<= 1) {
            block_sum_a += __shfl_xor_sync(FullMask, block_sum_a, mask);
            block_sum_b += __shfl_xor_sync(FullMask, block_sum_b, mask);
        }

        l_a = __fmaf_rn(l_a, alpha_a, block_sum_a);
        l_b = __fmaf_rn(l_b, alpha_b, block_sum_b);
        m_a = next_m_a;
        m_b = next_m_b;
#pragma unroll
        for (int n = 0; n < 3; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[n][i] *= (i & 2) ? alpha_b : alpha_a; }
        }

        __syncthreads();
        if (kb + 1 < key_blocks) {
            packed_attention_stage_sm70<Threads>(k_s, k, key0 + Bc, tile.end, head, Bc, tid,
                                                 k_stride_d, k_stride_h, k_stride_t);
            cp_commit();
        }

        // O += P V: four keys a product, the lane's key of each; its quad pair's 8-dimension
        // window of round n.
        __syncwarp();
#pragma unroll
        for (int step = 0; step < Bc / 4; ++step) {
            const uint2 p4 = *reinterpret_cast<const uint2*>(p_tile + a_row * PStride + 4 * step);
            // This lane reads four keys (4 step .. 4 step + 3) of its dimension, so the gate is the
            // group's first key, not the lane's own: a group that is only partly in range has its
            // tail already zeroed in the transposed tile. Gating per lane instead would drop the
            // whole group for whichever lane owns the first key past the end.
            const bool live = key0 + 4 * step < tile.end;
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                // This lane's dimension of round n, and the four keys a product takes from the
                // transposed tile. The third round's window (d 64..71) belongs to quad pair 0; the
                // other pairs run the product too (mma.sync takes every lane) and store nothing.
                const int d = 32 * n + 8 * qp + (lane & 3) + 4 * h;
                const int d_read = (n == 2 && qp != 0) ? 0 : d;
                const __half* row = v_t + std::int64_t(d_read) * kPackedAttentionVStride + 4 * step;
                const uint2 v4 = live ? *reinterpret_cast<const uint2*>(row) : make_uint2(0u, 0u);
                packed_attention_mma884<false>(acc[n], p4.x, p4.y, v4.x, v4.y);
            }
        }
        __syncwarp();
    }

    const float inv_l_a = l_a > 0.0f ? __frcp_rn(l_a) : 0.0f;
    const float inv_l_b = l_b > 0.0f ? __frcp_rn(l_b) : 0.0f;
    const int row_a     = tile.q0 + warp_row0 + (lane & 1) + 4 * h;
    const int row_b     = row_a + 2;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
        if (n == 2 && qp != 0) { continue; }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & 1) != 0) { continue; } // i and i + 1 are adjacent dimensions
            const int d      = packed_attention_acc_dim(lane, n, i);
            const bool upper = (i & 2) != 0;
            if (upper) {
                if (row_b < tile.end) {
                    const std::int64_t offset =
                        (static_cast<std::int64_t>(row_b) * kPackedAttentionHeads + head) * D + d;
                    store_vec(&out[offset], pack_bf16x2(acc[n][i] * inv_l_b,
                                                        acc[n][i + 1] * inv_l_b));
                }
            } else if (row_a < tile.end) {
                const std::int64_t offset =
                    (static_cast<std::int64_t>(row_a) * kPackedAttentionHeads + head) * D + d;
                store_vec(&out[offset],
                          pack_bf16x2(acc[n][i] * inv_l_a, acc[n][i + 1] * inv_l_a));
            }
        }
    }
}

} // namespace ninfer::ops
