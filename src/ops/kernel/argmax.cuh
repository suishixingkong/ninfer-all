#pragma once

// Implements: include/ninfer/ops/argmax.h
// Match: contiguous BF16 or FP32 [physical_rows,C], valid_rows <= physical_rows, with
// tuned routes qualified for the 248077-row and 131072-row vocabularies.
// Algorithm assumptions: one CTA reduces each blockDim.x-row tile and an atomic
// winner selects the exact value/lower-id maximum per column.

#include <cuda_bf16.h>
#include "core/pdl.cuh"
#include <cstdint>
#include <climits>
#include <math_constants.h>

namespace ninfer::ops {

// Small-column execution uses 512 threads to reduce atomic contenders. Aggregate
// execution dispatches registered vocab profiles to a smaller block so the much
// larger 2-D grid exposes enough resident CTAs without oversized reductions.
inline constexpr int kArgmaxBlock          = 512;
inline constexpr int kArgmaxItemsPerThread = 1;

__device__ __forceinline__ float argmax_logit(const __nv_bfloat16* logits, std::int64_t index) {
    return __bfloat162float(logits[index]);
}

__device__ __forceinline__ float argmax_logit(const float* logits, std::int64_t index) {
    return logits[index];
}

__device__ __forceinline__ bool argmax_better(float value, std::int32_t index, float best_value,
                                              std::int32_t best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__device__ __forceinline__ void argmax_warp_reduce(float& value, std::int32_t& index) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value        = __shfl_down_sync(kMask, value, offset);
        const std::int32_t other_index = __shfl_down_sync(kMask, index, offset);
        if (argmax_better(other_value, other_index, value, index)) {
            value = other_value;
            index = other_index;
        }
    }
}

__device__ __forceinline__ void argmax_block_reduce(float& value, std::int32_t& index) {
    __shared__ float warp_values[16];
    __shared__ std::int32_t warp_indices[16];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    argmax_warp_reduce(value, index);
    if (lane == 0) {
        warp_values[warp]  = value;
        warp_indices[warp] = index;
    }
    __syncthreads();

    value = (lane < (blockDim.x >> 5)) ? warp_values[lane] : -CUDART_INF_F;
    index = (lane < (blockDim.x >> 5)) ? warp_indices[lane] : INT32_MAX;
    if (warp == 0) { argmax_warp_reduce(value, index); }
}

template <typename Logit>
__launch_bounds__(kArgmaxBlock) __global__
    void argmax_kernel(const Logit* logits, std::int32_t* out, std::int32_t valid_rows,
                       std::int32_t physical_rows) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;

    float best_value        = argmax_logit(logits, base);
    std::int32_t best_index = 0;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < valid_rows; v += blockDim.x) {
        const float value = argmax_logit(logits, base + v);
        if (argmax_better(value, v, best_value, best_index)) {
            best_value = value;
            best_index = v;
        }
    }

    __shared__ float values[kArgmaxBlock];
    __shared__ std::int32_t indices[kArgmaxBlock];
    values[threadIdx.x]  = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_value        = values[threadIdx.x + stride];
            const std::int32_t other_index = indices[threadIdx.x + stride];
            if (argmax_better(other_value, other_index, values[threadIdx.x],
                              indices[threadIdx.x])) {
                values[threadIdx.x]  = other_value;
                indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) { out[t] = indices[0]; }
}

template <typename Logit>
__launch_bounds__(kArgmaxBlock) __global__
    void argmax_tiled_atomic_kernel(const Logit* logits, std::int32_t* out,
                                    std::int32_t valid_rows, std::int32_t physical_rows) {
    pdl::enter();
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;
    const std::int32_t tile_start =
        static_cast<std::int32_t>(blockIdx.x) * blockDim.x * kArgmaxItemsPerThread;

    float best_value        = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
#pragma unroll
    for (int item = 0; item < kArgmaxItemsPerThread; ++item) {
        const std::int32_t v = tile_start + threadIdx.x + item * blockDim.x;
        if (v < valid_rows) {
            const float value = argmax_logit(logits, base + v);
            if (argmax_better(value, v, best_value, best_index)) {
                best_value = value;
                best_index = v;
            }
        }
    }

    argmax_block_reduce(best_value, best_index);
    if (threadIdx.x != 0 || best_index == INT32_MAX) { return; }

    int current = out[t];
    while (true) {
        const float current_value = argmax_logit(logits, base + current);
        if (!argmax_better(best_value, best_index, current_value, current)) { break; }
        const int observed = atomicCAS(reinterpret_cast<int*>(out + t), current, best_index);
        if (observed == current) { break; }
        current = observed;
    }
}

__global__ void argmax_second_init(const std::int32_t* first, std::int32_t* second,
                                  std::int32_t tokens) {
    const auto t = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t < tokens) { second[t] = first[t] == 0 ? 1 : 0; }
}

// A top-two pair of candidates; an unused slot holds (-inf, INT32_MAX), which loses to every
// real logit (including -inf, whose row index is below INT32_MAX) under argmax_better.
struct ArgmaxCandidate {
    float value;
    std::int32_t index;
};
struct ArgmaxTop2 {
    ArgmaxCandidate first;
    ArgmaxCandidate second;
};

__device__ __forceinline__ ArgmaxTop2 argmax_top2_empty() {
    return {{-CUDART_INF_F, INT32_MAX}, {-CUDART_INF_F, INT32_MAX}};
}

// The top two candidates of the union: the best of both firsts and the better of the losing
// first and both seconds. Tiles/threads cover disjoint rows, so the candidates are distinct.
__device__ __forceinline__ ArgmaxTop2 argmax_top2_merge(const ArgmaxTop2& a, const ArgmaxTop2& b) {
    const bool a_first = argmax_better(a.first.value, a.first.index, b.first.value, b.first.index);
    const ArgmaxCandidate loser = a_first ? b.first : a.first;
    const ArgmaxCandidate top   = a_first ? a.first : b.first;
    const ArgmaxCandidate other =
        argmax_better(a.second.value, a.second.index, b.second.value, b.second.index) ? a.second
                                                                                      : b.second;
    ArgmaxTop2 out;
    out.first  = top;
    out.second = argmax_better(loser.value, loser.index, other.value, other.index) ? loser
                                                                                   : other;
    return out;
}

__device__ __forceinline__ void argmax_top2_warp_reduce(ArgmaxTop2& value) {
    constexpr unsigned int kMask = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ArgmaxTop2 other;
        other.first.value  = __shfl_xor_sync(kMask, value.first.value, offset);
        other.first.index  = __shfl_xor_sync(kMask, value.first.index, offset);
        other.second.value = __shfl_xor_sync(kMask, value.second.value, offset);
        other.second.index = __shfl_xor_sync(kMask, value.second.index, offset);
        value              = argmax_top2_merge(value, other);
    }
}

// Four rows a thread over a 1,024-row tile per CTA: each column's tile top two, written as
// {first value/index, second value/index} to `partial[(token * tiles + tile) * 4]`.
template <typename Logit>
__launch_bounds__(256) __global__ void argmax_top2_tiles_kernel(
    const Logit* __restrict__ logits, float* __restrict__ partial, std::int32_t valid_rows,
    std::int32_t physical_rows, std::int32_t tiles) {
    constexpr int kBlock     = 256;
    constexpr int kItems     = 4;
    constexpr int kTileRows  = kBlock * kItems;
    const int tid            = static_cast<int>(threadIdx.x);
    const int tile           = static_cast<int>(blockIdx.x);
    const int t              = static_cast<int>(blockIdx.y);
    const std::int64_t base  = static_cast<std::int64_t>(t) * physical_rows;
    const int row0           = tile * kTileRows + tid;
    ArgmaxTop2 best          = argmax_top2_empty();
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int v = row0 + item * kBlock;
        if (v < valid_rows) {
            const float value = argmax_logit(logits, base + v);
            const ArgmaxCandidate candidate{value, v};
            if (argmax_better(candidate.value, candidate.index, best.first.value,
                              best.first.index)) {
                best.second = best.first;
                best.first  = candidate;
            } else if (argmax_better(candidate.value, candidate.index, best.second.value,
                                     best.second.index)) {
                best.second = candidate;
            }
        }
    }
    argmax_top2_warp_reduce(best);
    __shared__ ArgmaxTop2 warps[8];
    if ((tid & 31) == 0) { warps[tid >> 5] = best; }
    __syncthreads();
    if (tid < 32) {
        ArgmaxTop2 total = tid < 8 ? warps[tid] : argmax_top2_empty();
        argmax_top2_warp_reduce(total);
        if (tid == 0) {
            auto* out = reinterpret_cast<ArgmaxTop2*>(partial) +
                        static_cast<std::int64_t>(t) * tiles + tile;
            *out = total;
        }
    }
}

// Reduces the tiles' pairs (one CTA per column) and maps the winning rows to public ids through
// `id_map` when given; `second_out` is only written for a top-two call.
__launch_bounds__(256) __global__ void argmax_top2_reduce_kernel(
    const float* __restrict__ partial, std::int32_t tiles,
    const std::int32_t* __restrict__ id_map, std::int32_t* __restrict__ first_out,
    std::int32_t* __restrict__ second_out) {
    constexpr int kBlock = 256;
    const int tid        = static_cast<int>(threadIdx.x);
    const int t          = static_cast<int>(blockIdx.x);
    const auto* pairs    = reinterpret_cast<const ArgmaxTop2*>(partial) +
                        static_cast<std::int64_t>(t) * tiles;
    ArgmaxTop2 best = argmax_top2_empty();
    for (int i = tid; i < tiles; i += kBlock) { best = argmax_top2_merge(best, pairs[i]); }
    argmax_top2_warp_reduce(best);
    __shared__ ArgmaxTop2 warps[8];
    if ((tid & 31) == 0) { warps[tid >> 5] = best; }
    __syncthreads();
    if (tid < 32) {
        ArgmaxTop2 total = tid < 8 ? warps[tid] : argmax_top2_empty();
        argmax_top2_warp_reduce(total);
        if (tid == 0) {
            const auto map = [&](std::int32_t row) {
                return id_map != nullptr ? id_map[row] : row;
            };
            first_out[t] = map(total.first.index);
            if (second_out != nullptr) { second_out[t] = map(total.second.index); }
        }
    }
}

__launch_bounds__(kArgmaxBlock) __global__
void argmax_second_kernel(const __nv_bfloat16* logits, const std::int32_t* first,
                          std::int32_t* second, std::int32_t valid_rows,
                          std::int32_t physical_rows) {
    const auto t = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;
    const auto v = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    float value = -CUDART_INF_F;
    std::int32_t index = INT32_MAX;
    if (v < valid_rows && v != first[t]) {
        value = __bfloat162float(logits[base + v]);
        index = v;
    }
    argmax_block_reduce(value, index);
    if (threadIdx.x != 0 || index == INT32_MAX) { return; }
    int current = second[t];
    for (;;) {
        if (!argmax_better(value, index, __bfloat162float(logits[base + current]), current)) {
            break;
        }
        const int observed = atomicCAS(reinterpret_cast<int*>(second + t), current, index);
        if (observed == current) { break; }
        current = observed;
    }
}

} // namespace ninfer::ops
