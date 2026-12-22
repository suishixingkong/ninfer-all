// ninfer::ops - the block indexer of Qwen3.8-Flash-Next's sparse attention (contract in
// include/ninfer/ops/qsa_indexer.h). Pooling runs one CTA per completed block. Selection scores the
// blocks into workspace, a few tokens with one CTA per token and 64 blocks, prompts in tiles of
// tokens x blocks (grids sized by the capacity, so a graph replays them at any position), then one
// CTA per query runs a four-pass radix select of the 512th key and two ordered passes that keep
// ties at the lower block index and write the blocks in increasing order
// (ops/common/radix_select.cuh). Past 4,096 blocks, a few queries' selections run split: a CTA per
// 4,096 blocks keeps its part's best 512, and the last CTA of the query selects among those. A
// windowed pool takes the tiles too: its gate is a per-query predicate on a row, not a reason to
// score one query at a time, so the key matrix is read once a tile there as well (docs §12.32).
#include "ninfer/ops/qsa_indexer.h"
#include "ops/common/direct_weight.cuh"
#include "ninfer/ops/rope.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ops/common/math.h"
#include "ops/common/mma.cuh"
#include "ops/common/pre_sm80.cuh"
#include "ops/common/radix_select.cuh"

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kHeadDim     = 128;
constexpr int kHeads       = 4;
constexpr int kRotaryPairs = 32;
constexpr int kBlock       = 4;
// The paged KV's page, and how many indexer blocks it holds: a windowed history pools by page.
constexpr int kPageTokens  = 64;
constexpr int kPageBlocks  = kPageTokens / kBlock;
constexpr int kTopBlocks   = 512;
constexpr int kProjection  = kHeads * kHeadDim + kHeadDim;
constexpr int kThreads     = 512;
constexpr int kScoreBlocks = 64; // blocks one scoring CTA covers
// Pool page scoring batches this many queries per CTA: the page keys stay in registers across
// them and one atomicMax a page replaces one an query (docs §12.26 shortlist path).
constexpr int kScoreTokenTile = 8;
// Prompt tiles: queries prepared once per token, then scored in tiles of tokens x blocks.
constexpr int kTileThreads  = 256;
constexpr int kTileBlocks   = 64;
constexpr int kStageDims    = 16;
constexpr int kWideTokens   = 32;
constexpr int kNarrowTokens = 16;
constexpr int kTensorTokens = 32;
constexpr int kTensorBlocks = 128;
// Below these token counts the per-token scalar kernel is faster: the tiles' separate query
// kernel and eight dependent stages cost 9-25 us, which a context of 525-700 blocks does not repay.
constexpr int kTileMinTokens   = 64;
constexpr int kTensorMinTokens = 80;
// A split selection's part: a CTA of each query keeps the best 512 of every 4,096 blocks, then the
// query's last CTA selects 512 of those, where one CTA read every block four to six times.
constexpr int kPartBlocks = 4096;
// Each query's keys take four bytes a block, and queries are selected independently, so a call past
// the caller's key budget runs span after span of a multiple of this many queries in it.
constexpr int kSelectSpan = 256;

// Whether a windowed selection may score in tiles (docs §12.32). A tile reads the key matrix once
// for the queries it holds; a windowed call scored one query at a time before, reading it once a
// query. NINFER_WINDOWED_TILES=0 pins the scalar route, which is what the two arms of a cell are
// measured against.
const bool kWindowedTiles = [] {
    const char* value = std::getenv("NINFER_WINDOWED_TILES");
    return value == nullptr || value[0] != '0';
}();
// NINFER_QSA_APPEND_FUSED=0 keeps separate pool and tail launches for short calls (A/B lever).
const bool kFusedShortAppend = [] {
    const char* value = std::getenv("NINFER_QSA_APPEND_FUSED");
    return value == nullptr || value[0] != '0';
}();

// fl32(1e7^(-2i/64)) for i < 32: the text RoPE frequencies of theta 1e7 over 64 rotary dims.
__device__ __forceinline__ float rope_frequency(int pair) {
    return static_cast<float>(exp(-(2.0 * pair / 64.0) * 16.11809565095832)); // ln(1e7)
}

// YaRN's rotation: each pair's inverse frequency and the attention factor on cos and sin. A kernel
// parameter, so a captured graph keeps it. The kernels take it as a template choice: their unscaled
// instantiation is the original code, so it rounds as before.
struct QsaRope {
    float inverse_frequency[kRotaryPairs];
    float attention_factor;
    int scaled;
};

// cos and sin of pair `pair` at `position` under YaRN.
__device__ __forceinline__ void yarn_sincos(const QsaRope& rope, int pair, int position,
                                            float* sine, float* cosine) {
    sincosf(static_cast<float>(position) * rope.inverse_frequency[pair], sine, cosine);
    *sine *= rope.attention_factor;
    *cosine *= rope.attention_factor;
}

// RMSNorm of a 128-vector held one value per thread of a 128-thread group, then the
// rotate-half rotation of its first 64 dims at `position`. `values` is the group's shared row.
template <bool Yarn>
__device__ void norm_rope_row(float* values, DirectWeight weight, float eps, bool unit_offset,
                              int position, int lane128, float* reduce, const QsaRope& rope) {
    const float x = values[lane128];
    float square  = x * x;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
    const int warp = lane128 >> 5;
    if ((lane128 & 31) == 0) reduce[warp] = square;
    __syncwarp();
    __syncthreads();
    const float total = reduce[0] + reduce[1] + reduce[2] + reduce[3];
    const float normed =
        x * rsqrtf(total / kHeadDim + eps) * ((unit_offset ? 1.0f : 0.0f) + weight[lane128]);
    __syncthreads();
    values[lane128] = normed;
    __syncthreads();
    if (lane128 < kRotaryPairs) {
        float sine, cosine;
        if constexpr (Yarn) {
            yarn_sincos(rope, lane128, position, &sine, &cosine);
        } else {
            const float angle = static_cast<float>(position) * rope_frequency(lane128);
            sincosf(angle, &sine, &cosine);
        }
        const float x1 = values[lane128], x2 = values[lane128 + kRotaryPairs];
        values[lane128]                = x1 * cosine - x2 * sine;
        values[lane128 + kRotaryPairs] = x2 * cosine + x1 * sine;
    }
    __syncthreads();
}

// One 128-thread CTA per block completing in the call: mean of its four raw keys (from the tail
// or the projection), norm, rope at the block's first position. The grid covers every block a call
// of `tokens` can complete; a CTA past the call's completed blocks has nothing to do.
template <bool Yarn>
__global__ void __launch_bounds__(kHeadDim)
    qsa_pool_kernel(const __nv_bfloat16* __restrict__ projection, const int* __restrict__ first,
                    int tokens, DirectWeight key_norm, float eps, bool unit_offset,
                    const float* __restrict__ tail, int capacity, float* __restrict__ pooled,
                    const QsaRope rope, KvWindow window) {
    __shared__ float row[kHeadDim];
    __shared__ float reduce[4];
    const int first_position = *first;
    const int block          = first_position / kBlock + static_cast<int>(blockIdx.x);
    if (block >= (first_position + tokens) / kBlock) { return; }
    // A windowed history pools by ring row: the page the block lands in, at its own offset. The row
    // is always inside the pool, so no bound of the history applies here.
    const int slot = window.enabled() ? window.block(block, kPageBlocks) : block;
    const int d     = threadIdx.x;
    float sum       = 0.0f;
#pragma unroll
    for (int i = 0; i < kBlock; ++i) {
        const int position = block * kBlock + i;
        sum += position < first_position
                   ? tail[(position % kBlock) * kHeadDim + d]
                   : __bfloat162float(projection[static_cast<std::int64_t>(position - first_position) *
                                                     kProjection +
                                                 kHeads * kHeadDim + d]);
    }
    row[d] = sum * 0.25f;
    __syncthreads();
    norm_rope_row<Yarn>(row, key_norm, eps, unit_offset, block * kBlock, d, reduce, rope);
    pooled[static_cast<std::int64_t>(slot) * kHeadDim + d] = row[d];
}

// The raw keys of the incomplete block after the call, at slot position mod 4. Positions of that
// block before the call are already in place.
__global__ void qsa_tail_kernel(const __nv_bfloat16* __restrict__ projection,
                                const int* __restrict__ first, int tokens,
                                float* __restrict__ tail) {
    const int first_position = *first;
    const int last      = first_position + tokens - 1;
    const int start     = (last + 1) / kBlock * kBlock; // first position of the incomplete block
    const int d         = threadIdx.x;
    for (int position = max(start, first_position); position <= last; ++position) {
        tail[(position % kBlock) * kHeadDim + d] = __bfloat162float(
            projection[static_cast<std::int64_t>(position - first_position) * kProjection +
                       kHeads * kHeadDim + d]);
    }
}

// One-token calls complete at most one block and leave at most the same token's tail: one CTA of
// 128 threads does both, the pool row first (it reads the tail slots the call leaves behind only
// when no block completes, where the tail write is empty) and then the incomplete block's tail.
// The separate launches cost a kernel's launch/teardown between them on a token's step.
template <bool Yarn>
__global__ void __launch_bounds__(kHeadDim)
    qsa_pool_tail_kernel(const __nv_bfloat16* __restrict__ projection,
                         const int* __restrict__ first, DirectWeight key_norm, float eps,
                         bool unit_offset, const float* __restrict__ tail_in,
                         float* __restrict__ tail_out, int capacity,
                         float* __restrict__ pooled, const QsaRope rope, KvWindow window) {
    __shared__ float row[kHeadDim];
    __shared__ float reduce[4];
    const int first_position = *first;
    const int block          = first_position / kBlock;
    const int d              = threadIdx.x;
    if (tail_out != tail_in) {
        for (int i = 0; i < kBlock; ++i) {
            tail_out[i * kHeadDim + d] = tail_in[i * kHeadDim + d];
        }
    }
    if (block < (first_position + 1) / kBlock) {
        const int slot = window.enabled() ? window.block(block, kPageBlocks) : block;
        float sum      = 0.0f;
#pragma unroll
        for (int i = 0; i < kBlock; ++i) {
            const int position = block * kBlock + i;
            sum += position < first_position
                       ? tail_in[(position % kBlock) * kHeadDim + d]
                       : __bfloat162float(
                             projection[static_cast<std::int64_t>(position - first_position) *
                                            kProjection +
                                        kHeads * kHeadDim + d]);
        }
        row[d] = sum * 0.25f;
        __syncthreads();
        norm_rope_row<Yarn>(row, key_norm, eps, unit_offset, block * kBlock, d, reduce, rope);
        pooled[static_cast<std::int64_t>(slot) * kHeadDim + d] = row[d];
    }
    __syncthreads();
    // Unless the token completes its block, it joins the incomplete block's tail (slot 0..3).
    if (first_position % kBlock != kBlock - 1) {
        tail_out[(first_position % kBlock) * kHeadDim + d] =
            __bfloat162float(projection[kHeads * kHeadDim + d]);
    }
}

// A short multi-token verification call completes at most two blocks and leaves at most one
// incomplete tail: one CTA does the pool blocks and the tail in one launch for 1..8 tokens, with
// distinct tail input/output so a verify graph can read the committed tail and write scratch
// without a D2D copy node per layer.
template <bool Yarn>
__global__ void __launch_bounds__(kHeadDim)
    qsa_pool_tail_multi_kernel(const __nv_bfloat16* __restrict__ projection,
                               const int* __restrict__ first, int tokens,
                               DirectWeight key_norm, float eps, bool unit_offset,
                               const float* __restrict__ tail_in, float* __restrict__ tail_out,
                               float* __restrict__ pooled, const QsaRope rope, KvWindow window) {
    __shared__ float row[kHeadDim];
    __shared__ float reduce[4];
    const int first_position = *first;
    const int d              = threadIdx.x;
    if (tail_out != tail_in) {
        for (int i = 0; i < kBlock; ++i) {
            tail_out[i * kHeadDim + d] = tail_in[i * kHeadDim + d];
        }
    }
    const int blocks = (first_position + tokens) / kBlock - first_position / kBlock;
    for (int b = 0; b < blocks; ++b) {
        const int block = first_position / kBlock + b;
        const int slot  = window.enabled() ? window.block(block, kPageBlocks) : block;
        float sum       = 0.0f;
#pragma unroll
        for (int i = 0; i < kBlock; ++i) {
            const int position = block * kBlock + i;
            sum += position < first_position
                       ? tail_in[(position % kBlock) * kHeadDim + d]
                       : __bfloat162float(
                             projection[static_cast<std::int64_t>(position - first_position) *
                                            kProjection +
                                        kHeads * kHeadDim + d]);
        }
        row[d] = sum * 0.25f;
        __syncthreads();
        norm_rope_row<Yarn>(row, key_norm, eps, unit_offset, block * kBlock, d, reduce, rope);
        pooled[static_cast<std::int64_t>(slot) * kHeadDim + d] = row[d];
    }
    __syncthreads();
    const int last = first_position + tokens - 1;
    const int start = (last + 1) / kBlock * kBlock;
    for (int position = max(start, first_position); position <= last; ++position) {
        tail_out[(position % kBlock) * kHeadDim + d] =
            __bfloat162float(projection[static_cast<std::int64_t>(position - first_position) *
                                            kProjection +
                                        kHeads * kHeadDim + d]);
    }
}

// Orderable key of a non-negative or negative float: larger floats give larger keys.
__device__ __forceinline__ unsigned order_key(float value) {
    const unsigned bits = __float_as_uint(value);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

// A row a windowed query may not read (core/kv_window.h readable()): a key below every real score,
// which is order_key of a non-negative one, so the row is never among a query's best.
constexpr unsigned kUnreadable = 0x7fffffffu;

// One query preparation per token, shared by every block tile. Keep the original FP32
// normalization/reduction and angle boundaries; only its materialization location changes. A query
// that sees at most 512 blocks needs no selection and is left unprepared -- unless `every` asks for
// it: a windowed call's selection scans the whole row, so a short prompt's early queries score the
// rows they may read and their scores come from this preparation too (docs §12.32).
template <bool Yarn>
__global__ void __launch_bounds__(kThreads)
    qsa_query_kernel(const __nv_bfloat16* projection, const int* first, DirectWeight query_norm,
                     float eps, bool unit_offset, float* queries, const QsaRope rope,
                     bool every = false) {
    __shared__ float row[kHeads * kHeadDim];
    __shared__ float reduce[kHeads][4];
    const int tid = threadIdx.x, head = tid / kHeadDim, lane = tid % kHeadDim;
    const int t = blockIdx.x, position = *first + t;
    if (!every && (position + 1) / kBlock <= kTopBlocks) { return; }
    row[tid] = __bfloat162float(projection[static_cast<std::int64_t>(t) * kProjection + tid]);
    __syncthreads();
    norm_rope_row<Yarn>(row + head * kHeadDim, query_norm, eps, unit_offset, position, lane,
                        reduce[head], rope);
    queries[static_cast<std::int64_t>(t) * kHeads * kHeadDim + tid] = row[tid];
}

// Prompt scoring tiles: a 256-thread CTA scores Tok tokens (4 Tok query rows, one per head) against
// 64 blocks in FP32 FMA, a 16 x 16 thread grid where each thread owns Tok / 16 tokens and four
// blocks 1 apart. Dims arrive in eight 16-dim stages through double-buffered shared memory, the
// next stage's loads in flight while the current one is multiplied. Each stage's 16 products run in
// a fresh partial that is then added to the total: one FMA chain over all 128 dims erred up to
// 9.8e-8 of the products' absolute sum, the partials 4.6e-8 (the scalar route 4.4e-8) on an RTX
// 3090, 4090, 5090, 5060 Ti, 2080 Ti, Tesla V100 and A100. GeForce parts multiply FP32 as fast as
// TF32 on their tensor cores, which need three products for FP32 accuracy: at 512 tokens and 32768
// blocks the wide tile took 0.28-0.35 of the time of the earlier 3xTF32 MMA route on the RTX 3090,
// 4090, 5090 and 5060 Ti, and 0.33-0.42 of its FMA form on the 2080 Ti and V100.
//
// `Windowed` is the same tile over a ring: a prompt chunk's queries then read a set that is not a
// prefix of the row numbers, so the gate travels with the tile instead of being the route's reason
// to score one query at a time (docs §12.32). A row's readability grows with a query's own block,
// so the tile loads the rows any of its queries may read (`own_max`, the newest of them) and marks
// the rest unreadable per query at the write, where the keys are already being produced one query
// at a time: the key matrix is read once a tile instead of once a query, which is the whole of what
// a windowed prompt scored per token before.
template <int Tok, bool Windowed = false>
__global__ void __launch_bounds__(kTileThreads, 2)
    qsa_tile_score_kernel(const float* __restrict__ queries, const int* __restrict__ first,
                          const float* __restrict__ pooled, unsigned* __restrict__ keys_workspace,
                          int tokens, int capacity, int ring_rows = 0,
                          KvWindow window = {}, KvArchive archive = {},
                          const int* __restrict__ block_table = nullptr,
                          const std::uint8_t* __restrict__ page_keep = nullptr,
                          const std::int32_t* __restrict__ row_map = nullptr) {
    constexpr int kTokensPerThread = Tok / 16;
    constexpr int kRows            = Tok * kHeads;
    constexpr int kParts           = kStageDims / 4;          // float4 loads per row and stage
    constexpr int kLines           = kTileThreads / kParts;   // rows one pass of loads covers
    constexpr int kQueryLoads      = kRows / kLines;
    constexpr int kKeyLoads        = kTileBlocks / kLines;
    constexpr int kStages          = kHeadDim / kStageDims;
    static_assert(Tok % 16 == 0 && kRows % kLines == 0 && kTileBlocks % kLines == 0,
                  "whole passes of loads");
    // Rows padded by four floats, which keeps the float4 reads aligned.
    __shared__ __align__(16) float query_tile[2][kStageDims][kRows + 4];
    __shared__ __align__(16) float key_tile[2][kStageDims][kTileBlocks + 4];
    const int tid = threadIdx.x;
    const int t0 = blockIdx.x * Tok, b0 = blockIdx.y * kTileBlocks;
    const int start = *first;
    // The call's completed blocks: what the gate reads as the row ahead of a query (the scalar
    // kernel takes it from its grid's token count the same way).
    const int written = (start + tokens) / kBlock;
    // The newest query's own block: the rows past it are behind no query of the tile.
    const int own_max = (start + min(t0 + Tok, tokens)) / kBlock;
    // A windowed call's selection scans the whole row (its gate hides what a query may not read),
    // an unwindowed one only the prefix below each query's own block.
    const int blocks = Windowed ? capacity : min(own_max, capacity);
    if (blocks <= kTopBlocks || b0 >= blocks) { return; }
    // An archived page's slot the recall has not brought back, and a page the shortlist dropped,
    // are hidden from every query of the call -- so a tile does not even read them.
    const int boundary =
        Windowed ? window.first_recent_page((start + tokens + kPageTokens - 1) / kPageTokens) : 0;
    const auto row_gate = [&](int i, int own) {
        const int b = row_map != nullptr ? __ldg(row_map + i) : i;
        if (b < 0) { return false; }
        if (page_keep != nullptr && page_keep[b / kPageBlocks] == 0) { return false; }
        if (b < ring_rows) { return window.readable(b, own, written, kPageBlocks); }
        const int page = archive.absolute_page((b - ring_rows) / kPageBlocks, boundary);
        return page >= 0 && (block_table == nullptr || block_table[page] >= window.capacity_pages);
    };
    const int part = tid % kParts, line = tid / kParts;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* query_src[kQueryLoads];
    bool query_ok[kQueryLoads];
#pragma unroll
    for (int l = 0; l < kQueryLoads; ++l) {
        const int row   = line + kLines * l;
        const int token = t0 + row / kHeads;
        query_ok[l]     = token < tokens &&
                          (Windowed || (start + token + 1) / kBlock > kTopBlocks);
        query_src[l]    = reinterpret_cast<const float4*>(
                           queries + (static_cast<std::int64_t>(t0) * kHeads + row) * kHeadDim) +
                       part;
    }
    const float4* key_src[kKeyLoads];
    bool key_ok[kKeyLoads];
#pragma unroll
    for (int l = 0; l < kKeyLoads; ++l) {
        const int row = line + kLines * l;
        key_ok[l]     = b0 + row < blocks;
        if constexpr (Windowed) { key_ok[l] = key_ok[l] && row_gate(b0 + row, own_max); }
        key_src[l]    = reinterpret_cast<const float4*>(
                         pooled + static_cast<std::int64_t>(row_map != nullptr
                                                                ? max(__ldg(row_map + b0 + row), 0)
                                                                : b0 + row) *
                                      kHeadDim) +
                     part;
    }
    float4 query_v[kQueryLoads], key_v[kKeyLoads];
    const auto load = [&](int stage) {
#pragma unroll
        for (int l = 0; l < kQueryLoads; ++l) {
            query_v[l] = query_ok[l] ? query_src[l][kParts * stage] : zero;
        }
#pragma unroll
        for (int l = 0; l < kKeyLoads; ++l) {
            key_v[l] = key_ok[l] ? key_src[l][kParts * stage] : zero;
        }
    };
    const auto put = [&](int buffer) {
#pragma unroll
        for (int l = 0; l < kQueryLoads; ++l) {
            const int row = line + kLines * l;
            query_tile[buffer][4 * part + 0][row] = query_v[l].x;
            query_tile[buffer][4 * part + 1][row] = query_v[l].y;
            query_tile[buffer][4 * part + 2][row] = query_v[l].z;
            query_tile[buffer][4 * part + 3][row] = query_v[l].w;
        }
#pragma unroll
        for (int l = 0; l < kKeyLoads; ++l) {
            const int row = line + kLines * l;
            key_tile[buffer][4 * part + 0][row] = key_v[l].x;
            key_tile[buffer][4 * part + 1][row] = key_v[l].y;
            key_tile[buffer][4 * part + 2][row] = key_v[l].z;
            key_tile[buffer][4 * part + 3][row] = key_v[l].w;
        }
    };
    load(0);
    put(0);
    __syncthreads();
    const int tx = tid & 15, ty = tid >> 4;
    constexpr int kOwnRows = 4 * kTokensPerThread;
    float total[kOwnRows][4];
#pragma unroll
    for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) total[i][j] = 0.0f;
    }
    // Volta's FP32 tile is compute bound; fully unrolling the eight stages removes the
    // loop and branch overhead without changing the per-stage partial accumulation order.
    // The kernel-iter probe measured 0.8965x time (6/6 robust wins, byte-exact) at
    // 8K-32K capacities. Keep the smaller loop body on the other architectures.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#pragma unroll
#else
#pragma unroll 1
#endif
    for (int stage = 0; stage < kStages; ++stage) {
        const int buffer = stage & 1;
        if (stage + 1 < kStages) { load(stage + 1); }
        float partial[kOwnRows][4];
#pragma unroll
        for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) partial[i][j] = 0.0f;
        }
#pragma unroll
        for (int d = 0; d < kStageDims; ++d) {
            float q[kOwnRows];
#pragma unroll
            for (int k = 0; k < kTokensPerThread; ++k) {
                const float4 x =
                    *reinterpret_cast<const float4*>(&query_tile[buffer][d][4 * (ty + 16 * k)]);
                q[4 * k + 0] = x.x;
                q[4 * k + 1] = x.y;
                q[4 * k + 2] = x.z;
                q[4 * k + 3] = x.w;
            }
            const float4 key = *reinterpret_cast<const float4*>(&key_tile[buffer][d][4 * tx]);
            const float kv[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
            for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) partial[i][j] = fmaf(q[i], kv[j], partial[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) total[i][j] += partial[i][j];
        }
        if (stage + 1 < kStages) { put(buffer ^ 1); }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < kTokensPerThread; ++k) {
        const int t       = t0 + ty + 16 * k;
        const int visible = min((start + t + 1) / kBlock, capacity);
        if (t < tokens && (Windowed || visible > kTopBlocks)) {
            unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
            // A windowed tile's rows are the whole row, and this query's gate decides each one.
            const int own = (start + t + 1) / kBlock;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = b0 + 4 * tx + j;
                if (b < (Windowed ? blocks : visible)) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < kHeads; ++h) score += fmaxf(total[4 * k + h][j], 0.0f);
                    if constexpr (Windowed) {
                        keys[b] = row_gate(b, own) ? order_key(score) : kUnreadable;
                    } else {
                        keys[b] = order_key(score);
                    }
                }
            }
        }
    }
}

// The A100 class's prompt tile: 32 tokens x 128 blocks per 256-thread CTA in m16n8k8 TF32 MMA,
// whose TF32 rate there is eight times its FP32 FMA rate (0.63 of the wide SIMT tile's time and
// 0.39 of the earlier route's at 512 tokens and 32768 blocks). Each FP32 operand splits into a TF32
// high part and its TF32 residual; three products omit low*low. Each 8-dim step starts the high
// product and the two cross products in zeroed accumulators and adds them to the FP32 total in
// registers: the tensor cores lose bits when they add products into a larger accumulator, and one
// fragment accumulating all 16 steps erred up to 6.7e-7 of the products' absolute sum and selected
// blocks outside the contract's 1e-5 tie band on an RTX 5060 Ti. Per-step accumulators err at most
// 4.7e-8. Eight warps: warp & 1 takes tokens 16 (warp & 1) to 16 (warp & 1) + 15, warp >> 1 blocks
// 32 (warp >> 1) to 32 (warp >> 1) + 31; MMA k index c is dim 2c of the step's eight and c + 4 dim
// 2c + 1, for queries and keys alike. Only an sm_80 image runs it (tensor_scoring_here); the other
// images hold a trap in its place.
__global__ void __launch_bounds__(kTileThreads, 1)
    qsa_tensor_score_kernel(const float* __restrict__ queries, const int* __restrict__ first,
                            const float* __restrict__ pooled, unsigned* __restrict__ keys_workspace,
                            int tokens, int capacity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 800
    (void)queries, (void)first, (void)pooled, (void)keys_workspace, (void)tokens, (void)capacity;
    __trap();
#else
    namespace wmma = nvcuda::wmma;
    constexpr int kTiles  = kTensorBlocks / 32; // n8 tiles per warp
    constexpr int kSteps  = kHeadDim / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int wm = warp & 1, wn = warp >> 1;
    const int t0 = blockIdx.x * kTensorTokens, b0 = blockIdx.y * kTensorBlocks;
    const int start  = *first;
    const int blocks = min((start + min(t0 + kTensorTokens, tokens)) / kBlock, capacity);
    if (blocks <= kTopBlocks || b0 >= blocks) { return; }
    const float* query_base[2];
    bool query_ok[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int token  = t0 + 16 * wm + g + 8 * half;
        query_ok[half]   = token < tokens && (start + token + 1) / kBlock > kTopBlocks;
        query_base[half] = queries + static_cast<std::int64_t>(token) * kHeads * kHeadDim + 2 * c;
    }
    const float* key_base[kTiles];
    bool key_ok[kTiles];
#pragma unroll
    for (int n = 0; n < kTiles; ++n) {
        const int b  = b0 + 8 * kTiles * wn + 8 * n + g;
        key_ok[n]    = b < blocks;
        key_base[n]  = pooled + static_cast<std::int64_t>(b) * kHeadDim + 2 * c;
    }
    const float2 zero = make_float2(0.0f, 0.0f);
    const auto load = [&](int step, float2 (&query_v)[2][kHeads], float2 (&key_v)[kTiles]) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                query_v[half][h] = query_ok[half] ? *reinterpret_cast<const float2*>(
                                                        query_base[half] + h * kHeadDim + 8 * step)
                                                  : zero;
            }
        }
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
            key_v[n] = key_ok[n] ? *reinterpret_cast<const float2*>(key_base[n] + 8 * step) : zero;
        }
    };
    const auto split = [](float x, unsigned& high, unsigned& low) {
        const float h = wmma::__float_to_tf32(x);
        high          = __float_as_uint(h);
        low           = __float_as_uint(wmma::__float_to_tf32(x - h));
    };
    float2 query_v[2][kHeads], key_v[kTiles];
    load(0, query_v, key_v);
    float total[kHeads][kTiles][4];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[h][n][e] = 0.0f;
        }
    }
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
        float2 query_next[2][kHeads], key_next[kTiles];
        if (step + 1 < kSteps) { load(step + 1, query_next, key_next); }
        unsigned key_high[kTiles][2], key_low[kTiles][2];
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
            split(key_v[n].x, key_high[n][0], key_low[n][0]);
            split(key_v[n].y, key_high[n][1], key_low[n][1]);
        }
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float x[4] = {query_v[0][h].x, query_v[1][h].x, query_v[0][h].y,
                                query_v[1][h].y};
            unsigned high[4], low[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) split(x[i], high[i], low[i]);
#pragma unroll
            for (int n = 0; n < kTiles; ++n) {
                float product[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cross[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_tf32_bits(product[0], product[1], product[2], product[3], high[0], high[1],
                              high[2], high[3], key_high[n][0], key_high[n][1]);
                mma_tf32_bits(cross[0], cross[1], cross[2], cross[3], high[0], high[1], high[2],
                              high[3], key_low[n][0], key_low[n][1]);
                mma_tf32_bits(cross[0], cross[1], cross[2], cross[3], low[0], low[1], low[2],
                              low[3], key_high[n][0], key_high[n][1]);
#pragma unroll
                for (int e = 0; e < 4; ++e) total[h][n][e] += product[e] + cross[e];
            }
        }
        if (step + 1 < kSteps) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int h = 0; h < kHeads; ++h) query_v[half][h] = query_next[half][h];
            }
#pragma unroll
            for (int n = 0; n < kTiles; ++n) key_v[n] = key_next[n];
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int t       = t0 + 16 * wm + g + 8 * half;
        const int visible = min((start + t + 1) / kBlock, capacity);
        if (t < tokens && visible > kTopBlocks) {
            unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
#pragma unroll
            for (int n = 0; n < kTiles; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int b = b0 + 8 * kTiles * wn + 8 * n + 2 * c + e;
                    if (b < visible) {
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < kHeads; ++h) {
                            score += fmaxf(total[h][n][2 * half + e], 0.0f);
                        }
                        keys[b] = order_key(score);
                    }
                }
            }
        }
    }
#endif
}

// The scores of blocks [64 x, 64 x + 64) for query y (the 1/sqrt(128) scale does not change the
// order), as orderable keys. A query that sees at most 512 blocks needs none.
//
// With a window the pool is a ring (see qsa_pool_kernel) and a query only reads the rows holding a
// block behind its own position: its chunk appended the whole chunk before this call, so the rows
// the chunk filled ahead of it are hidden with a key below every real score.
template <bool Yarn>
__global__ void __launch_bounds__(kThreads)
    qsa_score_kernel(const __nv_bfloat16* __restrict__ projection, const int* __restrict__ first,
                     DirectWeight query_norm, float eps, bool unit_offset,
                     const float* __restrict__ pooled, unsigned* __restrict__ keys_workspace,
                     int capacity, const QsaRope rope, unsigned* __restrict__ done,
                     KvWindow window, KvArchive archive, const int* __restrict__ block_table,
                     int ring_rows, const std::uint8_t* __restrict__ page_keep,
                     const std::int32_t* __restrict__ row_map) {
    __shared__ __align__(16) float query[kHeads * kHeadDim];
    __shared__ float reduce[kHeads][4];
    const int t        = blockIdx.y;
    // A split selection's count of finished parts, from zero (qsa_split_select_kernel).
    if (done != nullptr && blockIdx.x == 0 && threadIdx.x == 0) done[t] = 0;
    const int position = *first + t;
    // The window's rows hold the blocks behind the query's own; past them the pool carries the
    // archived pages' rows, one span a page at its slot, and every one of those is behind any
    // query (an archived page left the window before the call that scored it). A query's rows are
    // therefore the union of the ring rows it may read and every pool row, which is what the gate
    // below marks row by row -- not a prefix of the row numbers: once the ring has wrapped, the
    // readable ring rows are the ring minus the arc its chunk wrote ahead and they sit above the
    // query's own row as often as below it.
    //
    // `own` is the row gate of an unwindowed pool, where a row is its own block and the rows above
    // it are the ones no call has written (`readable` covers the windowed case).
    const int own = min((position + 1) / kBlock, ring_rows);
    const int boundary =
        window.first_recent_page((*first + gridDim.y + kPageTokens - 1) / kPageTokens);
    const int b0 = blockIdx.x * kScoreBlocks;
    if (capacity <= kTopBlocks || b0 >= capacity) { return; }
    // A graph-safe compact domain has active rows as a prefix and -1 past them. Its split
    // selection treats those tail rows as unreadable without reading keys, so a CTA wholly past
    // the prefix can leave before normalising its query or touching the pool.
    if (row_map != nullptr && gridDim.y < kTileMinTokens && capacity > kPartBlocks &&
        __ldg(row_map + b0) < 0) {
        return;
    }
    const int tid = threadIdx.x;

    // Normalised, rotated query heads: four 128-thread groups.
    const int head = tid / kHeadDim, lane = tid % kHeadDim;
    query[tid] = __bfloat162float(projection[static_cast<std::int64_t>(t) * kProjection + tid]);
    __syncthreads();
    {
        // norm_rope_row synchronises the whole CTA; every group runs it together.
        float* row = query + head * kHeadDim;
        const float x = row[lane];
        float square  = x * x;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
        if ((lane & 31) == 0) reduce[head][lane >> 5] = square;
        __syncthreads();
        const float total = reduce[head][0] + reduce[head][1] + reduce[head][2] + reduce[head][3];
        const float normed =
            x * rsqrtf(total / kHeadDim + eps) * ((unit_offset ? 1.0f : 0.0f) + query_norm[lane]);
        __syncthreads();
        row[lane] = normed;
        __syncthreads();
        if (lane < kRotaryPairs) {
            float sine, cosine;
            if constexpr (Yarn) {
                yarn_sincos(rope, lane, position, &sine, &cosine);
            } else {
                const float angle = static_cast<float>(position) * rope_frequency(lane);
                sincosf(angle, &sine, &cosine);
            }
            const float x1 = row[lane], x2 = row[lane + kRotaryPairs];
            row[lane]                = x1 * cosine - x2 * sine;
            row[lane + kRotaryPairs] = x2 * cosine + x1 * sine;
        }
        __syncthreads();
    }

    // One warp per block, four dims per lane against every head.
    unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    const int block       = (position + 1) / kBlock;
    // The call's completed blocks: its grid's y dimension is its token count.
    const int written     = (*first + static_cast<int>(gridDim.y)) / kBlock;
    const int warp = tid >> 5, warp_lane = tid & 31;
    float4 q[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        q[h] = reinterpret_cast<const float4*>(query + h * kHeadDim)[warp_lane];
    }
    for (int i = b0 + warp; i < min(b0 + kScoreBlocks, capacity); i += kThreads / 32) {
        // A compact domain (docs §12.27) scores the shortlist's rows only: `row_map[i]` is the pool
        // row the compact row `i` stands for (-1 past the kept pages), and the key goes to slot `i`.
        const int b = row_map != nullptr ? __ldg(row_map + i) : i;
        if (b < 0) {
            if (warp_lane == 0) keys[i] = kUnreadable;
            continue;
        }
        // The pool's page shortlist (docs §12.26): a page is `b / kPageBlocks` in the capability
        // pool's own index space -- the ring's pages, then the recalled pages at their slots --
        // and a row of a page the shortlist dropped is not read. With `ring_rows` 0 that index is
        // the archive slot, which is the pass 1 mask. A compact domain has already applied it.
        if (page_keep != nullptr && page_keep[b / kPageBlocks] == 0) {
            if (warp_lane == 0) keys[i] = kUnreadable;
            continue;
        }
        if (b >= ring_rows) {
            // An archived page's row: scorable while its slot still holds the page. With a
            // block_table only the pages a recall brought back to the pool score -- the second
            // pass of a two-pass selection, where the first named what to recall -- so the
            // selection's top rows are not spent on pages the attention cannot read.
            const int page = archive.absolute_page((b - ring_rows) / kPageBlocks, boundary);
            // A page the call's coarse filter left out of its shortlist is hidden too: its rows
            // were not among the best the page keys showed, so scoring them would spend the
            // query's 512 names on what a cheaper rank already put behind.
            if (page < 0 || (block_table != nullptr && block_table[page] < window.capacity_pages)) {
                if (warp_lane == 0) keys[i] = kUnreadable;
                continue;
            }
        } else if (window.enabled() ? !window.readable(b, block, written, kPageBlocks) : b >= own) {
            if (warp_lane == 0) keys[i] = kUnreadable;
            continue;
        }
        const float4 k = reinterpret_cast<const float4*>(pooled + static_cast<std::int64_t>(b) *
                                                                      kHeadDim)[warp_lane];
        float score    = 0.0f;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            float dot = q[h].x * k.x + q[h].y * k.y + q[h].z * k.z + q[h].w * k.w;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            score += fmaxf(dot, 0.0f);
        }
        if (warp_lane == 0) keys[i] = order_key(score);
    }
}

// The coarse key of one archived page: the mean of the page's `kPageBlocks` block keys, written at
// `page_keys[slot]`. A page's rank is read from this key rather than from its sixteen rows, which
// is what makes a large archive affordable to score (docs/maintainer/qwen4-kvmem.md §12.13).
__global__ void qsa_page_key_kernel(const float* __restrict__ archive_keys,
                                    float* __restrict__ page_keys, int slot) {
    const int d = threadIdx.x;
    const float* rows = archive_keys + std::int64_t(slot) * kPageBlocks * kHeadDim;
    float sum         = 0.0f;
#pragma unroll
    for (int b = 0; b < kPageBlocks; ++b) { sum += rows[std::int64_t(b) * kHeadDim + d]; }
    page_keys[std::int64_t(slot) * kHeadDim + d] = sum * (1.0f / float(kPageBlocks));
}

// A page's coarse score for one query: sum_h relu(q_h . page_key), the form a row's score takes
// (qsa_score_kernel) against the page's mean key. `page_score` keeps the best the call's queries
// showed a page -- the pages a selection may read are the union of the queries' best -- and a page
// the archive no longer holds takes no part. One CTA covers kScoreBlocks pages of one query, one
// warp four of them.
__global__ void __launch_bounds__(kThreads)
    qsa_page_score_kernel(const float* __restrict__ queries, const float* __restrict__ page_keys,
                          int pages, KvArchive archive, int boundary,
                          unsigned* __restrict__ page_score) {
    const int p0 = blockIdx.x * kScoreBlocks;
    if (p0 >= pages) { return; }
    const float* q = queries + std::int64_t(blockIdx.y) * kHeads * kHeadDim;
    const int warp = threadIdx.x >> 5, warp_lane = threadIdx.x & 31;
    float4 qh[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        qh[h] = reinterpret_cast<const float4*>(q + h * kHeadDim)[warp_lane];
    }
    for (int p = p0 + warp; p < min(p0 + kScoreBlocks, pages); p += kThreads / 32) {
        if (archive.absolute_page(p, boundary) < 0) { continue; }
        const float4 key =
            reinterpret_cast<const float4*>(page_keys + std::int64_t(p) * kHeadDim)[warp_lane];
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            float dot = qh[h].x * key.x + qh[h].y * key.y + qh[h].z * key.z + qh[h].w * key.w;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            score += fmaxf(dot, 0.0f);
        }
        if (warp_lane == 0) { atomicMax(page_score + p, order_key(score)); }
    }
}

// The same archive-page score, with the eviction boundary derived from the device first position
// and token count: a captured verification/decode graph replays at advancing positions, so the
// boundary used to deactivate archive slots cannot be baked into its node arguments.
__global__ void __launch_bounds__(kThreads)
    qsa_page_score_tokens_kernel(const float* __restrict__ queries,
                                 const float* __restrict__ page_keys, int pages,
                                 const int* __restrict__ first, int tokens, KvWindow window,
                                 KvArchive archive, unsigned* __restrict__ page_score) {
    const int p0 = blockIdx.x * kScoreBlocks;
    if (p0 >= pages) { return; }
    const int start     = __ldg(first);
    const int used      = (start + tokens + kPageTokens - 1) / kPageTokens;
    const int boundary  = window.first_recent_page(used);
    const float* q      = queries + std::int64_t(blockIdx.y) * kHeads * kHeadDim;
    const int warp      = threadIdx.x >> 5, warp_lane = threadIdx.x & 31;
    float4 qh[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        qh[h] = reinterpret_cast<const float4*>(q + h * kHeadDim)[warp_lane];
    }
    for (int p = p0 + warp; p < min(p0 + kScoreBlocks, pages); p += kThreads / 32) {
        if (archive.absolute_page(p, boundary) < 0) { continue; }
        const float4 key =
            reinterpret_cast<const float4*>(page_keys + std::int64_t(p) * kHeadDim)[warp_lane];
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            float dot = qh[h].x * key.x + qh[h].y * key.y + qh[h].z * key.z + qh[h].w * key.w;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            score += fmaxf(dot, 0.0f);
        }
        if (warp_lane == 0) { atomicMax(page_score + p, order_key(score)); }
    }
}

// The coarse key of one pool page (docs §12.26): the mean of its `kPageBlocks` rows of `pooled`,
// the form qsa_page_key_kernel takes of an archived page's rows, but read from the pool the call
// will score rather than from the archive's copy -- so the ring's pages get a key too. Written at
// `page_keys[page]`, one page a CTA, a lane a dimension, over the pages [`first`, `first + count`).
__global__ void qsa_pool_page_key_kernel(const float* __restrict__ pooled,
                                         float* __restrict__ page_keys, int first, int count) {
    if (blockIdx.x >= count) { return; }
    const int p = first + blockIdx.x;
    const int d = threadIdx.x;
    const float* rows = pooled + std::int64_t(p) * kPageBlocks * kHeadDim;
    float sum         = 0.0f;
#pragma unroll
    for (int b = 0; b < kPageBlocks; ++b) { sum += rows[std::int64_t(b) * kHeadDim + d]; }
    page_keys[std::int64_t(p) * kHeadDim + d] = sum * (1.0f / float(kPageBlocks));
}

// A pool page's coarse score for one query, in qsa_page_score_kernel's form and `page_score`'s
// convention (the best any of the call's queries showed it). `pages` is the capability pool in
// pages: the first `ring_pages` are the window's, and each later one is a pool slot whose page the
// archive still holds only while a recall has it at that slot -- an empty slot takes no part, the
// same rule the row gate applies.
__global__ void __launch_bounds__(kThreads)
    qsa_pool_page_score_kernel(const float* __restrict__ queries,
                               const float* __restrict__ page_keys, int pages, int tokens,
                               int ring_pages, int active_ring_pages,
                               KvWindow window, KvArchive archive, int boundary,
                               const int* __restrict__ block_table,
                               unsigned* __restrict__ page_score) {
    constexpr int kPagesPerWarp = kScoreBlocks / (kThreads / 32);
    const int p0 = blockIdx.x * kScoreBlocks;
    if (p0 >= pages) { return; }
    const int warp = threadIdx.x >> 5, warp_lane = threadIdx.x & 31;
    float4 key[kPagesPerWarp];
    unsigned best[kPagesPerWarp];
    bool valid[kPagesPerWarp];
#pragma unroll
    for (int i = 0; i < kPagesPerWarp; ++i) {
        const int p   = p0 + warp + i * (kThreads / 32);
        best[i]       = 0;
        valid[i]      = p < min(p0 + kScoreBlocks, pages);
        if (valid[i] && p < ring_pages && p >= active_ring_pages) {
            valid[i] = false;
        } else if (valid[i] && p >= ring_pages) {
            const int page = archive.absolute_page(p - ring_pages, boundary);
            if (page < 0 ||
                (block_table != nullptr && block_table[page] < window.capacity_pages)) {
                valid[i] = false;
            }
        }
        if (valid[i]) {
            key[i] = reinterpret_cast<const float4*>(page_keys + std::int64_t(p) * kHeadDim)[warp_lane];
        }
    }
    const int t0 = blockIdx.y * kScoreTokenTile;
#pragma unroll
    for (int j = 0; j < kScoreTokenTile; ++j) {
        const int t = t0 + j;
        if (t >= tokens) { break; }
        const float* q = queries + std::int64_t(t) * kHeads * kHeadDim;
        float4 qh[kHeads];
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            qh[h] = reinterpret_cast<const float4*>(q + h * kHeadDim)[warp_lane];
        }
#pragma unroll
        for (int i = 0; i < kPagesPerWarp; ++i) {
            if (!valid[i]) { continue; }
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                float dot = qh[h].x * key[i].x + qh[h].y * key[i].y + qh[h].z * key[i].z +
                            qh[h].w * key[i].w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }
                score += fmaxf(dot, 0.0f);
            }
            if (warp_lane == 0) {
                const unsigned ordered = order_key(score);
                if (ordered > best[i]) { best[i] = ordered; }
            }
        }
    }
    if (warp_lane == 0) {
#pragma unroll
        for (int i = 0; i < kPagesPerWarp; ++i) {
            if (valid[i]) {
                const int p = p0 + warp + i * (kThreads / 32);
                atomicMax(page_score + p, best[i]);
            }
        }
    }
}

// The shortlist: the `keep` best pages of the call by their coarse score, every page at or above
// the keep-th score marked 1 in `page_keep`. Ties at the threshold keep their whole run, so the
// mask may hold a page or two more than `keep` -- it only has to hold the best. With `exact` the
// mask holds exactly `keep` pages instead (the ties truncated by index), which is what lets a
// caller size a compact row domain off `keep * kPageBlocks` rows.
__global__ void __launch_bounds__(kThreads)
    qsa_page_keep_kernel(const unsigned* __restrict__ page_score, int first_page, int count,
                         int keep, std::uint8_t* __restrict__ page_keep, bool exact,
                         int second_page, int second_count, bool active_only, int live_min_keep) {
    __shared__ RadixSelectStorage storage;
    __shared__ unsigned threshold;
    __shared__ int keep_equal;
    // A page no query scored keeps a zero key, below every real one: the caller holds more pages
    // than it keeps, which is what gives the threshold something to select.
    const int total = count + second_count;
    const auto page_of = [first_page, count, second_page](int i) {
        return i < count ? first_page + i : second_page + (i - count);
    };
    const auto key_at = [page_score, page_of](int i, bool& valid) {
        const unsigned key = page_score[page_of(i)];
        valid = key >= 0x80000000u;
        return key;
    };
    int select_keep = keep;
    if (active_only) {
        __shared__ int valid_total;
        if (threadIdx.x == 0) { valid_total = 0; }
        __syncthreads();
        int mine = 0;
        for (int i = threadIdx.x; i < total; i += kThreads) {
            bool valid = false;
            (void)key_at(i, valid);
            if (valid) { ++mine; }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            mine += __shfl_down_sync(0xffffffffu, mine, offset);
        }
        if ((threadIdx.x & 31) == 0 && mine != 0) { atomicAdd(&valid_total, mine); }
        __syncthreads();
        // Match the host-boundary formula at this replay: min(held, max(floor, held/4)).
        const int quarter = valid_total / 4;
        const int wanted = valid_total <= live_min_keep
                               ? valid_total
                               : (live_min_keep > quarter ? live_min_keep : quarter);
        if (wanted >= valid_total) {
            for (int i = threadIdx.x; i < total; i += kThreads) {
                bool valid = false;
                (void)key_at(i, valid);
                page_keep[page_of(i)] = valid ? std::uint8_t(1) : std::uint8_t(0);
            }
            return;
        }
        select_keep = wanted;
    }
    radix_select_threshold<kThreads>(key_at, total, select_keep, storage, threshold, keep_equal);
    if (exact) {
        // Exactly `keep` pages, so a caller can size a compact row domain off the count: every page
        // above the threshold and the first `keep_equal` ties by index -- radix_select_threshold's
        // own contract, taken literally. One lane, page order (a few thousand compares), because
        // the tie quota is sequential; deterministic, which a mask used as an index must be.
        if (threadIdx.x != 0) { return; }
        int ties = keep_equal;
        for (int i = 0; i < total; ++i) {
            const int page     = page_of(i);
            const unsigned key = page_score[page];
            std::uint8_t mark  = 0;
            if (key >= 0x80000000u) {
                if (key > threshold) {
                    mark = 1;
                } else if (key == threshold && ties > 0) {
                    mark = 1;
                    --ties;
                }
            }
            page_keep[page] = mark;
        }
        return;
    }
    for (int i = threadIdx.x; i < total; i += kThreads) {
        const int page = page_of(i);
        page_keep[page] = page_score[page] >= threshold ? std::uint8_t(1) : std::uint8_t(0);
    }
}

// The compact row domain a shortlisted selection scores (docs §12.27): `row_map[i]` is the pool row
// the i-th compact row stands for -- every kept page's `kPageBlocks` rows, in page order -- and a
// slot past the kept pages holds -1, which the score kernel leaves unreadable. Page order, and a
// thread's chunk of pages is its own span of the map, so the result is the serial scan's and the
// decode path does not pay a few thousand dependent loads a layer for it.
__global__ void qsa_shortlist_map_kernel(const std::uint8_t* __restrict__ page_keep, int pages,
                                         std::int32_t* __restrict__ row_map, int rows) {
    __shared__ int warp_totals[kThreads / 32];
    __shared__ int mapped_rows;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int chunk = (pages + kThreads - 1) / kThreads;
    const int lo    = min(pages, tid * chunk), hi = min(pages, lo + chunk);
    int kept        = 0;
    for (int p = lo; p < hi; ++p) { kept += page_keep[p] != 0 ? 1 : 0; }
    int scan = kept;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, scan, offset);
        if (lane >= offset) { scan += up; }
    }
    if (lane == 31) { warp_totals[warp] = scan; }
    __syncthreads();
    if (warp == 0) {
        int total = lane < kThreads / 32 ? warp_totals[lane] : 0;
#pragma unroll
        for (int offset = 1; offset < kThreads / 32; offset <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, total, offset);
            if (lane >= offset) { total += up; }
        }
        if (lane < kThreads / 32) { warp_totals[lane] = total; }
        if (lane == kThreads / 32 - 1) { mapped_rows = total * kPageBlocks; }
    }
    __syncthreads();
    // The tail past the kept pages is unreadable, and `rows` is the domain's size: with an exact
    // mask the two agree, and this only covers a caller that asked for more (or a graph-safe
    // active mask whose fixed capacity exceeds the pages active at this replay). Fill it with all
    // threads; a serial fill by thread 0 cost tens of microseconds per verification layer.
    for (int i = mapped_rows + tid; i < rows; i += kThreads) { row_map[i] = -1; }
    const int prior = scan - kept + (warp == 0 ? 0 : warp_totals[warp - 1]);
    int n           = prior * kPageBlocks;
    for (int p = lo; p < hi && n < rows; ++p) {
        if (page_keep[p] == 0) { continue; }
        for (int k = 0; k < kPageBlocks && n < rows; ++k) { row_map[n++] = p * kPageBlocks + k; }
    }
}

// A shortlisted selection's rows back to the pool's own: `selected` holds compact indices, and the
// row-to-block step (qsa_indexer_blocks) reads pool rows. Run after the selection's ordering -- a
// best-first order is a permutation, so mapping after it keeps the order.
__global__ void qsa_shortlist_unmap_kernel(const std::int32_t* __restrict__ row_map,
                                           int* __restrict__ selected,
                                           const int* __restrict__ counts) {
    const int t = blockIdx.x, j = threadIdx.x;
    if (j >= counts[t]) { return; }
    int* const slot = selected + std::int64_t(t) * kTopBlocks + j;
    *slot           = row_map[*slot];
}

// The query's selection by one CTA: every block when at most 512 are visible. `staged` holds the
// row's keys in shared memory when the caller copied them there (`staged` non-null, `blocks` at
// most kPartBlocks): the radix passes then read shared memory instead of a single CTA's repeated
// dependent global loads (19.6 us at 3,328 blocks before staging).
__device__ __forceinline__ void select_row(const unsigned* __restrict__ keys, int blocks,
                                           int* __restrict__ out, int* __restrict__ count,
                                           RadixSelectStorage& storage,
                                           const unsigned* __restrict__ staged) {
    const int tid = threadIdx.x;
    if (blocks <= kTopBlocks) {
        for (int b = tid; b < blocks; b += kThreads) out[b] = b;
        if (tid == 0) *count = blocks;
        return;
    }
    const auto run = [&](const auto& key_at) {
        unsigned threshold = 0;
        int keep_equal     = 0;
        radix_select_threshold<kThreads>(key_at, blocks, kTopBlocks, storage, threshold,
                                         keep_equal);
        const int taken = radix_select_compact<kThreads>(
            key_at, blocks, threshold, keep_equal, storage,
            [out](int b, int slot) { out[slot] = b; });
        if (tid == 0) *count = taken;
    };
    if (staged != nullptr) {
        run([staged](int b, bool& valid) {
            valid = staged[b] != kUnreadable;
            return staged[b];
        });
    } else {
        run([keys](int b, bool& valid) {
            // A row the call could not read holds kUnreadable (qsa_score_kernel's gate): it is no
            // candidate at all, so the selection neither ranks nor counts it. A wide row -- a ring
            // plus a pool past it, or an archive -- is scanned whole and leaves its unreadable rows
            // out here.
            valid = keys[b] != kUnreadable;
            return keys[b];
        });
    }
}

// The 512-element bitonic network of the ordering and window-block steps, one value a thread in
// registers: compare-exchanges at distances below 32 run on warp shuffles, the ten stages at 32
// and above exchange through shared memory. Every comparison keeps the network's direction and
// tie rule bit for bit, and replaces 45 block barriers with twenty.
// Sorts `(score, row)` descending by score and then ascending by row, each thread one element.
__device__ __forceinline__ void bitonic_sort_scored_512(unsigned& score, int& row,
                                                        unsigned* __restrict__ sscore,
                                                        int* __restrict__ srow) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    for (int k = 2; k <= kTopBlocks; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            unsigned other_score;
            int other_row;
            if (j < 32) {
                other_score = __shfl_xor_sync(0xffffffffu, score, j);
                other_row   = __shfl_xor_sync(0xffffffffu, row, j);
            } else {
                __syncthreads();
                sscore[tid] = score;
                srow[tid]   = row;
                __syncthreads();
                other_score = sscore[tid ^ j];
                other_row   = srow[tid ^ j];
            }
            const bool pref = score != other_score ? score > other_score : row < other_row;
            const bool up   = (tid & k) == 0;
            const bool low  = (tid & j) == 0;
            const bool keep = low ? (pref == up) : (pref != up);
            if (!keep) {
                score = other_score;
                row   = other_row;
            }
            (void)lane;
        }
    }
}

// Sorts `value` ascending, each thread one element.
__device__ __forceinline__ void bitonic_sort_int_512(int& value, int* __restrict__ scratch) {
    const int tid = threadIdx.x;
    for (int k = 2; k <= kTopBlocks; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int other;
            if (j < 32) {
                other = __shfl_xor_sync(0xffffffffu, value, j);
            } else {
                __syncthreads();
                scratch[tid] = value;
                __syncthreads();
                other = scratch[tid ^ j];
            }
            const bool pref = value < other;
            const bool up   = (tid & k) == 0;
            const bool low  = (tid & j) == 0;
            const bool keep = low ? (pref == up) : (pref != up);
            if (!keep) { value = other; }
        }
    }
}

// The selection's rows, best first: a recall fills its pool in the order the rows come, and the
// rows a query ranked highest must not lose their slots to rows it ranked lower. Ties keep the
// lower row. The row-to-block step re-sorts the blocks it names for the attention, so this order
// serves the recall alone.
__global__ void __launch_bounds__(kTopBlocks)
    qsa_order_selected_kernel(const unsigned* __restrict__ keys_workspace, int capacity,
                              int* __restrict__ selected, const int* __restrict__ counts) {
    __shared__ int srow[kTopBlocks];
    __shared__ unsigned sscore[kTopBlocks];
    const int t          = blockIdx.x;
    int* out             = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    const int n          = counts[t];
    const unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    const int tid        = threadIdx.x;
    int row              = tid < n ? out[tid] : 0x7fffffff;
    unsigned score       = tid < n ? keys[row] : 0u;
    bitonic_sort_scored_512(score, row, sscore, srow);
    if (tid < n) { out[tid] = row; }
}

__global__ void __launch_bounds__(kThreads)
    qsa_select_kernel(const int* __restrict__ first, const unsigned* __restrict__ keys_workspace,
                      int capacity, int* __restrict__ selected, int* __restrict__ counts,
                      bool whole_row) {
    __shared__ RadixSelectStorage storage;
    __shared__ unsigned staged[kPartBlocks];
    const int t          = blockIdx.x;
    const unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    // A windowed call defines a key for every row of its pool (its gate writes kUnreadable where the
    // query may not read), so its selection scans the whole row and leaves those out; a tiled route
    // writes keys only up to the query's own block and its selection is that prefix.
    const int blocks = whole_row ? capacity : min((*first + t + 1) / kBlock, capacity);
    const unsigned* stage = nullptr;
    if (blocks <= kPartBlocks) {
        for (int i = threadIdx.x; i < blocks; i += kThreads) { staged[i] = keys[i]; }
        __syncthreads();
        stage = staged;
    }
    select_row(keys, blocks, selected + static_cast<std::int64_t>(t) * kTopBlocks, counts + t,
               storage, stage);
}

// CTA (x, y): part x of query y's visible blocks, [4096 x, 4096 x + 4096). Its best 512 (all of
// a shorter last part) go to the query's candidates at 512 x in increasing block order; the last
// part to finish (`done`, zeroed by qsa_score_kernel) selects the query's 512 among them, ranked
// as one CTA ranks the whole row: a block of the 512 best is among its part's 512 best, and the
// candidates run in block order, so ties keep the lower block. A query of at most 4,096 blocks is
// selected whole by its first CTA.
__global__ void __launch_bounds__(kThreads)
    qsa_split_select_kernel(const int* __restrict__ first,
                            const unsigned* __restrict__ keys_workspace, int capacity,
                            int* candidates, unsigned* __restrict__ done,
                            int* __restrict__ selected, int* __restrict__ counts, bool whole_row,
                            const int* __restrict__ row_map) {
    __shared__ RadixSelectStorage storage;
    __shared__ unsigned staged[kPartBlocks];
    __shared__ bool last;
    __shared__ int part_any;
    __shared__ int live_rows;
    const int part = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int blocks = whole_row ? capacity : min((*first + t + 1) / kBlock, capacity);
    const int parts  = (blocks + kPartBlocks - 1) / kPartBlocks;
    const unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    int* out             = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    if (parts <= 1) {
        if (part == 0) {
            const unsigned* stage = nullptr;
            if (blocks <= kPartBlocks) {
                for (int i = tid; i < blocks; i += kThreads) { staged[i] = keys[i]; }
                __syncthreads();
                stage = staged;
            }
            select_row(keys, blocks, out, counts + t, storage, stage);
        }
        return;
    }
    if (part >= parts) return;
    int* row         = candidates + static_cast<std::int64_t>(t) * gridDim.x * kTopBlocks;
    int* mine        = row + part * kTopBlocks;
    const int lo     = part * kPartBlocks;
    const int length = min(blocks - lo, kPartBlocks);
    // A part of a wide row may hold fewer than 512 readable rows -- its span may sit over pool rows
    // the gate hid -- so every slot starts at -1 and the final ranking skips those.
    for (int i = tid; i < kTopBlocks; i += kThreads) mine[i] = -1;
    if (tid == 0) {
        part_any = 0;
        int rows_live = blocks;
        if (row_map != nullptr) {
            int lo_row = 0, hi_row = blocks;
            while (lo_row < hi_row) {
                const int mid = (lo_row + hi_row) >> 1;
                if (__ldg(row_map + mid) >= 0) {
                    lo_row = mid + 1;
                } else {
                    hi_row = mid;
                }
            }
            rows_live = lo_row;
        }
        live_rows = rows_live;
    }
    __syncthreads();
    // A compact row map has the active rows as a prefix and -1 past them: an all-negative 4,096-row
    // part has no readable key, so skip its key loads and radix work altogether (its candidates
    // stay -1).
    const int active_rows = live_rows;
    const int live_length = row_map == nullptr ? length : max(0, min(length, active_rows - lo));
    if (live_length > 0) {
    if (live_length <= kTopBlocks) {
        for (int i = tid; i < live_length; i += kThreads) {
            if ((row_map == nullptr || __ldg(row_map + lo + i) >= 0) &&
                keys[lo + i] != kUnreadable) {
                mine[i] = lo + i;
            }
        }
    } else {
        bool local_any = false;
        for (int i = tid; i < live_length; i += kThreads) {
            if (row_map != nullptr && __ldg(row_map + lo + i) < 0) {
                staged[i] = kUnreadable;
                continue;
            }
            const unsigned key = keys[lo + i];
            staged[i]           = key;
            local_any |= key != kUnreadable;
        }
        if (local_any) { atomicOr(&part_any, 1); }
        __syncthreads();
        // A compact domain's fixed tail can leave whole 4,096-row parts unreadable. Skipping the
        // radix passes there is exact (there are no candidates to emit) and cuts verify selection
        // from five expensive parts to the one part that holds active rows at an 8K context.
        if (part_any != 0) {
            const unsigned* const stage_ptr = staged;
            const auto key_at = [stage_ptr](int i, bool& valid) {
                valid = stage_ptr[i] != kUnreadable;
                return stage_ptr[i];
            };
            unsigned threshold = 0;
            int keep_equal     = 0;
            radix_select_threshold<kThreads>(key_at, live_length, kTopBlocks, storage, threshold,
                                             keep_equal);
            (void)radix_select_compact<kThreads>(
                key_at, live_length, threshold, keep_equal, storage,
                [mine, lo](int i, int slot) { mine[slot] = lo + i; });
        }
    }
    }
    // Every thread's candidates before thread 0's release; its acquire before every thread's reads.
    __syncthreads();
    if (tid == 0) {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> finished(done[t]);
        last = finished.fetch_add(1u, cuda::memory_order_acq_rel) + 1u == unsigned(parts);
    }
    __syncthreads();
    if (!last) return;
    // Every part but the last holds 512 candidates (4,096 > 512 blocks each).
    const int active_parts =
        row_map != nullptr ? (active_rows + kPartBlocks - 1) / kPartBlocks : parts;
    if (active_parts == 0) {
        if (tid == 0) { counts[t] = 0; }
        return;
    }
    const int total =
        (active_parts - 1) * kTopBlocks +
        min(active_rows - (active_parts - 1) * kPartBlocks, kTopBlocks);
    if (total <= kTopBlocks) {
        const auto key_at = [row](int i, bool& valid) {
            const int candidate = __ldcg(row + i);
            valid               = candidate >= 0;
            return valid ? 1u : 0u;
        };
        const int taken = radix_select_compact<kThreads>(
            key_at, total, 0u, total, storage,
            [out, row](int i, int slot) { out[slot] = __ldcg(row + i); });
        if (tid == 0) { counts[t] = taken; }
        return;
    }
    const auto key_at = [keys, row](int i, bool& valid) {
        const int candidate = __ldcg(row + i);
        valid               = candidate >= 0;
        return valid ? keys[candidate] : 0u;
    };
    unsigned threshold = 0;
    int keep_equal     = 0;
    radix_select_threshold<kThreads>(key_at, total, kTopBlocks, storage, threshold, keep_equal);
    const int taken = radix_select_compact<kThreads>(
        key_at, total, threshold, keep_equal, storage,
        [out, row](int i, int slot) { out[slot] = __ldcg(row + i); });
    if (tid == 0) counts[t] = taken;
}

// A windowed selection scores and names ring rows (a row is a block only until the ring wraps);
// this names the block that occupies each chosen row now, and restores the increasing order the
// selection's contract states -- rows are increasing in ring order, which crosses the window's
// start once the ring has wrapped.
__global__ void __launch_bounds__(kTopBlocks)
    qsa_window_blocks_kernel(const int* __restrict__ first, KvWindow window, KvArchive archive,
                             int ring_rows, int storage_pages, const int* __restrict__ table,
                             int* __restrict__ selected, int* __restrict__ counts) {
    __shared__ int scratch[kTopBlocks];
    __shared__ int kept;
    const int t     = blockIdx.x;
    int* out        = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    const int n     = counts[t];
    // The history's pages written, unclamped (the inverse is over the ring, not the pool): a page
    // exists from the first position written into it.
    const std::int32_t used = (*first + t) / kPageTokens + 1;
    const std::int32_t boundary = window.first_recent_page(used);
    const int tid    = threadIdx.x;
    if (tid == 0) { kept = 0; }
    __syncthreads();
    int block = 0x7fffffff;
    if (tid < n) {
        const int row = out[tid];
        if (row >= ring_rows) {
            // An archived page's row names the page its slot holds. Only a page a recall brought
            // back to the pool is readable -- the table names the pool past the ring's pages -- so
            // the rest are dropped and the query attends to fewer blocks.
            const int page = archive.absolute_page((row - ring_rows) / kPageBlocks, boundary);
            if (page >= 0 && table[page] >= storage_pages) {
                block = page * kPageBlocks + (row - ring_rows) % kPageBlocks;
            }
        } else {
            block = window.absolute_block(row, used, kPageBlocks);
        }
    }
    if (block != 0x7fffffff) { atomicAdd(&kept, 1); }
    __syncthreads();
    // Bitonic sort of the 512 (the padded tail sorts last and is dropped).
    bitonic_sort_int_512(block, scratch);
    // The drops and the padded tail sorted last, so the query attends to `kept` blocks.
    if (tid == 0) { counts[t] = kept; }
    if (tid < kept) { out[tid] = block; }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("qsa_indexer: ") + message); }
}

void require_projection(const Tensor& projection) {
    require(projection.dtype == DType::BF16 && projection.is_contiguous() &&
                projection.data != nullptr && projection.ne[0] == kProjection &&
                projection.ne[1] > 0 && projection.ne[2] == 1 && projection.ne[3] == 1,
            "projection must be contiguous BF16 [640, tokens]");
}

const int* require_position(const Tensor& first_position) {
    require(first_position.dtype == DType::I32 && first_position.data != nullptr &&
                first_position.numel() >= 1,
            "first_position must be a device I32 word");
    return static_cast<const int*>(first_position.data);
}

void require_norm(const Tensor* norm, const char* message) {
    require(norm != nullptr && norm->data != nullptr &&
                (norm->dtype == DType::BF16 || norm->dtype == DType::FP32) &&
                norm->is_contiguous() && norm->ne[0] == kHeadDim && norm->ne[1] == 1,
            message);
}

void require_pooled(const Tensor& pooled) {
    require(pooled.dtype == DType::FP32 && pooled.is_contiguous() && pooled.data != nullptr &&
                pooled.ne[0] == kHeadDim && pooled.ne[1] > 0 && pooled.ne[2] == 1,
            "pooled must be contiguous FP32 [128, capacity]");
}

// Scoring routes. The per-token scalar kernel prepares its query in every CTA and reads the keys
// once per token; the tiles read them once per 16 or 32 tokens after one query kernel.
enum class ScoreRoute : std::uint8_t { Scalar, Narrow, Wide, Tensor };

// Whether the current device is an A100-class part (compute capability 8.0) running this binary's
// sm_80 code, whose TF32 tensor cores outrun its FP32 FMA (qsa_tensor_score_kernel).
bool tensor_scoring_here() {
    if (current_device_tier() != DeviceTier::Ampere) { return false; }
    return detail::current_device_compute_capability(0) == 80;
}

// The route of `tokens` queries over `capacity` blocks. The grid is sized by the capacity (a graph
// replays it at any position), so the choice is too. Wide tiles halve the key reads of narrow ones
// and win once their CTAs fill the SMs; narrow tiles keep more CTAs at work below that. The A100's
// tensor tile wins at half a wave of its CTAs. Measured on the cards of the score kernels' comments
// at 1-2048 tokens and 700-114688 blocks, full and 525-block contexts.
ScoreRoute score_route(std::int32_t tokens, std::int32_t capacity) {
    const std::int64_t multiprocessors = detail::current_device_multiprocessors(82);
    const auto tiles = [&](int tile_tokens, int tile_blocks) {
        return static_cast<std::int64_t>((tokens + tile_tokens - 1) / tile_tokens) *
               ((capacity + tile_blocks - 1) / tile_blocks);
    };
    if (tensor_scoring_here()) {
        if (tokens < kTensorMinTokens) { return ScoreRoute::Scalar; }
        return 2 * tiles(kTensorTokens, kTensorBlocks) >= multiprocessors ? ScoreRoute::Tensor
                                                                          : ScoreRoute::Narrow;
    }
    if (tokens < kTileMinTokens) { return ScoreRoute::Scalar; }
    return tiles(kWideTokens, kTileBlocks) >= multiprocessors ? ScoreRoute::Wide
                                                              : ScoreRoute::Narrow;
}

// Whether `tokens` queries over `capacity` blocks select split: a few queries (the scalar route's,
// on any device) whose rows may pass 4,096 blocks. The grid is sized by the capacity; a query that
// sees fewer blocks runs in its first CTA.
bool split_selection(std::int32_t tokens, std::int32_t capacity) {
    return tokens < kTileMinTokens && capacity > kPartBlocks;
}

int select_parts(std::int32_t capacity) { return (capacity + kPartBlocks - 1) / kPartBlocks; }

// The queries whose keys over `capacity` blocks fit `key_bytes` (every query when 0).
std::int64_t select_fit(std::int32_t capacity, std::size_t key_bytes) {
    if (key_bytes == 0) { return std::numeric_limits<std::int32_t>::max(); }
    return static_cast<std::int64_t>(key_bytes / (static_cast<std::size_t>(capacity) * 4));
}

// How many of a call's `tokens` queries one pass scores.
std::int32_t select_span(std::int32_t tokens, std::int32_t capacity, std::size_t key_bytes) {
    const std::int64_t fit = select_fit(capacity, key_bytes);
    if (tokens <= fit) { return tokens; }
    const std::int64_t span = std::max<std::int64_t>(kSelectSpan, fit / kSelectSpan * kSelectSpan);
    return static_cast<std::int32_t>(std::min<std::int64_t>(tokens, span));
}

// The position of a span's first query, for the kernels that read a call's first position.
__global__ void qsa_span_position_kernel(const int* first, int offset, int* position) {
    *position = *first + offset;
}

QsaRope make_rope(const RopeYarn& yarn) {
    require(!(yarn.interpolation_factor > 1.0F), "linear position interpolation is not supported");
    QsaRope rope{};
    if (yarn.factor > 1.0F) {
        const RopeYarnFrequencies f =
            rope_yarn_frequencies(2 * kRotaryPairs, kRotaryPairs, 1.0e7F, yarn);
        for (int i = 0; i < kRotaryPairs; ++i) rope.inverse_frequency[i] = f.inverse_frequency[i];
        rope.attention_factor = f.attention_factor;
        rope.scaled           = 1;
    }
    return rope;
}

} // namespace

void qsa_indexer_append(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        Tensor& pooled, Tensor& tail, cudaStream_t stream, KvWindow window,
                        Tensor* tail_out) {
    require_projection(projection);
    const int* first = require_position(first_position);
    require_norm(weights.key_norm, "key_norm must be BF16 or FP32 [128]");
    require(eps > 0.0f, "eps must be positive");
    require_pooled(pooled);
    require(tail.dtype == DType::FP32 && tail.is_contiguous() && tail.data != nullptr &&
                tail.ne[0] == kHeadDim && tail.ne[1] == kBlock - 1,
            "tail must be contiguous FP32 [128, 3]");
    if (tail_out != nullptr) {
        require(tail_out->dtype == DType::FP32 && tail_out->is_contiguous() &&
                    tail_out->data != nullptr && tail_out->ne[0] == kHeadDim &&
                    tail_out->ne[1] == kBlock - 1,
                "tail_out must be contiguous FP32 [128, 3]");
    }
    const auto* const tail_in = static_cast<const float*>(tail.data);
    auto* const tail_out_p =
        tail_out != nullptr ? static_cast<float*>(tail_out->data) : const_cast<float*>(tail_in);
    const QsaRope rope        = make_rope(yarn);
    const std::int32_t tokens = projection.ne[1];
    // A call of `tokens` positions completes at most tokens / 4 + 1 blocks, wherever it starts.
    auto* const pool_kernel = rope.scaled ? qsa_pool_kernel<true> : qsa_pool_kernel<false>;
    if (tokens == 1) {
        auto* const fused = rope.scaled ? qsa_pool_tail_kernel<true> : qsa_pool_tail_kernel<false>;
        fused<<<1, kHeadDim, 0, stream>>>(static_cast<const __nv_bfloat16*>(projection.data), first,
                                          direct_weight(*weights.key_norm), eps,
                                          weights.unit_offset, tail_in, tail_out_p,
                                          pooled.ne[1], static_cast<float*>(pooled.data), rope,
                                          window);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (tokens <= 8 && kFusedShortAppend) {
        auto* const fused =
            rope.scaled ? qsa_pool_tail_multi_kernel<true> : qsa_pool_tail_multi_kernel<false>;
        fused<<<1, kHeadDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(projection.data), first, tokens,
            direct_weight(*weights.key_norm), eps, weights.unit_offset, tail_in, tail_out_p,
            static_cast<float*>(pooled.data), rope, window);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (tail_out_p != tail_in) {
        CUDA_CHECK(cudaMemcpyAsync(tail_out_p, tail_in, tail.bytes(), cudaMemcpyDeviceToDevice,
                                   stream));
    }
    pool_kernel<<<tokens / kBlock + 1, kHeadDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projection.data), first, tokens,
        direct_weight(*weights.key_norm), eps, weights.unit_offset,
        tail_in, pooled.ne[1], static_cast<float*>(pooled.data), rope,
        window);
    CUDA_CHECK(cudaGetLastError());
    qsa_tail_kernel<<<1, kHeadDim, 0, stream>>>(static_cast<const __nv_bfloat16*>(projection.data),
                                                first, tokens, tail_out_p);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_indexer_select_workspace_bytes(std::int32_t tokens, std::int32_t capacity,
                                               std::size_t key_bytes) {
    require(tokens > 0 && capacity > 0, "tokens and capacity must be positive");
    // The most queries a call of at most `tokens` scores at once: a call that fits, or the span of
    // one that does not.
    const std::int32_t longest = select_span(tokens, capacity, key_bytes);
    const std::int32_t whole   = static_cast<std::int32_t>(
        std::min<std::int64_t>(tokens, select_fit(capacity, key_bytes)));
    const std::int32_t span = std::max(whole, longest);
    const bool spans        = longest < tokens;
    const auto layout_bytes = [capacity, spans](std::int32_t n) {
        WorkspaceLayoutBuilder layout;
        // A span's first position.
        if (spans) { (void)layout.alloc(DType::I32, {1}); }
        (void)layout.alloc(DType::I32, {capacity, n});
        // A compact selection's row map (one I32 per maximum compact row).
        if (capacity > kTopBlocks) { (void)layout.alloc(DType::I32, {capacity}); }
        // The prepared queries of a tiled route, on any device (kTensorMinTokens > kTileMinTokens).
        if (n >= kTileMinTokens && capacity > kTopBlocks) {
            (void)layout.alloc(DType::FP32, {kHeads * kHeadDim, n});
        }
        // A split selection's candidates and finished parts.
        if (split_selection(n, capacity)) {
            (void)layout.alloc(DType::I32, {kTopBlocks * select_parts(capacity), n});
            (void)layout.alloc(DType::I32, {n});
        }
        return layout.peak_bytes(1);
    };
    // A split call or a last span of fewer queries may need more than `span`.
    return std::max(layout_bytes(span), layout_bytes(std::min(span, kTileMinTokens - 1)));
}

void qsa_indexer_select_rows(const Tensor& projection, const Tensor& first_position,
                             const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                             const Tensor& pooled, WorkspaceArena& workspace, Tensor& selected,
                             Tensor& counts, cudaStream_t stream, std::size_t key_bytes,
                             KvWindow window, KvArchive archive,
                             const std::int32_t* block_table, std::int32_t ring_rows,
                             unsigned* score_rows, bool best_first,
                             const std::uint8_t* page_keep, std::int32_t shortlist_rows) {
    require_projection(projection);
    const int* first = require_position(first_position);
    require_norm(weights.query_norm, "query_norm must be BF16 or FP32 [128]");
    require(eps > 0.0f, "eps must be positive");
    require_pooled(pooled);
    const QsaRope rope = make_rope(yarn);
    const std::int32_t tokens = projection.ne[1];
    require(selected.dtype == DType::I32 && selected.is_contiguous() && selected.data != nullptr &&
                selected.ne[0] == kTopBlocks && selected.ne[1] == tokens,
            "selected must be contiguous I32 [512, tokens]");
    require(counts.dtype == DType::I32 && counts.is_contiguous() && counts.data != nullptr &&
                counts.ne[0] == tokens,
            "counts must be contiguous I32 [tokens]");
    const std::int32_t capacity = pooled.ne[1];
    // The tiles' blocks run along the grid's y dimension, at most 65,535 tiles of 64.
    require(capacity <= 65535 * kTileBlocks, "pooled capacity must be at most 4,194,240 blocks");
    // A shortlisted call scores a compact row domain (docs §12.27): `shortlist_rows` rows, the pages
    // a page shortlist kept, standing for the pool's own rows through `row_map`. Everything the
    // selection touches -- the keys' stride, the chosen rows, the ordering -- speaks the compact
    // index; only the score kernel's gate and the row-to-block step speak pool rows, and the map is
    // what carries one to the other. A rank diagnostic reads the keys matrix the pool sized, so a
    // compact domain and `score_rows` never run together.
    const bool compact = page_keep != nullptr && shortlist_rows > 0 && score_rows == nullptr;
    require(!compact || (shortlist_rows % kPageBlocks == 0 && shortlist_rows <= capacity &&
                         shortlist_rows > kTopBlocks),
            "a compact row domain must be whole pages of the pool and more than 512 rows");
    const std::int32_t rows = compact ? shortlist_rows : capacity;
    // A window never selects a query's whole row: the rows a chunk filled ahead of it are hidden
    // with a sentinel key, and a row of at most 512 blocks is taken as it is (select_row).
    require(!window.enabled() || capacity > kTopBlocks,
            "a window's pool must hold more than 512 blocks, so that its gate can exclude rows");
    auto scope                  = workspace.scope();
    const std::int32_t span     = select_span(tokens, rows, key_bytes);
    if (span < tokens) {
        Tensor position = workspace.alloc(DType::I32, {1});
        for (std::int32_t begin = 0; begin < tokens; begin += span) {
            const std::int32_t count = std::min(span, tokens - begin);
            qsa_span_position_kernel<<<1, 1, 0, stream>>>(first, begin,
                                                          static_cast<int*>(position.data));
            CUDA_CHECK(cudaGetLastError());
            const Tensor span_projection(static_cast<__nv_bfloat16*>(projection.data) +
                                             std::size_t(begin) * kProjection,
                                         DType::BF16, {kProjection, count});
            Tensor span_selected(static_cast<int*>(selected.data) + std::size_t(begin) * kTopBlocks,
                                 DType::I32, {kTopBlocks, count});
            Tensor span_counts(static_cast<int*>(counts.data) + begin, DType::I32, {count});
            qsa_indexer_select_rows(span_projection, position, weights, eps, yarn, pooled,
                                    workspace, span_selected, span_counts, stream, key_bytes,
                                    window, archive, block_table, ring_rows,
                                    score_rows != nullptr
                                        ? score_rows + std::size_t(begin) *
                                                          std::size_t(capacity)
                                        : nullptr,
                                    best_first, page_keep, shortlist_rows);
        }
        return;
    }
    Tensor keys                 = workspace.alloc(DType::I32, {rows, tokens});
    const bool split            = split_selection(tokens, rows);
    // A compact domain's map: compact row -> pool row (docs §12.27). It is what the score kernel
    // reads instead of walking the pool, and what a chosen row is unmapped through afterwards.
    Tensor row_map;
    if (compact) {
        row_map = workspace.alloc(DType::I32, {rows});
        qsa_shortlist_map_kernel<<<1, kThreads, 0, stream>>>(
            page_keep, capacity / kPageBlocks, static_cast<std::int32_t*>(row_map.data), rows);
        CUDA_CHECK(cudaGetLastError());
    }
    Tensor candidates, done;
    if (split) {
        candidates = workspace.alloc(DType::I32, {kTopBlocks * select_parts(rows), tokens});
        done       = workspace.alloc(DType::I32, {tokens});
    }
    if (rows > kTopBlocks) {
        // A windowed pool scores a row that is not a prefix of the row numbers: the rows a query may
        // not read are hidden by the gate. Few queries (a decode step, a verification) score them
        // one query at a time -- the scalar route, whose kernel is the only one that carries the
        // gate without a tile to share the key matrix over. A prompt chunk has the queries to fill a
        // tile, and then the matrix is read once a tile rather than once a query, with the same gate
        // applied where each query's keys are written (docs §12.32). The tensor tile stays
        // unwindowed: it splits its operands for TF32 and a tile of gates is the FMA tile's work.
        ScoreRoute route = score_route(tokens, rows);
        if (window.enabled()) {
            route = !kWindowedTiles                       ? ScoreRoute::Scalar
                    : route == ScoreRoute::Tensor         ? ScoreRoute::Narrow
                                                          : route;
        }
        if (route == ScoreRoute::Scalar) {
            const dim3 grid(static_cast<unsigned>((rows + kScoreBlocks - 1) / kScoreBlocks),
                            static_cast<unsigned>(tokens));
            auto* const score_kernel =
                rope.scaled ? qsa_score_kernel<true> : qsa_score_kernel<false>;
            score_kernel<<<grid, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(projection.data), first,
                direct_weight(*weights.query_norm), eps, weights.unit_offset,
                static_cast<const float*>(pooled.data), static_cast<unsigned*>(keys.data), rows,
                rope, split ? static_cast<unsigned*>(done.data) : nullptr, window, archive,
                block_table, ring_rows, page_keep,
                compact ? static_cast<const std::int32_t*>(row_map.data) : nullptr);
        } else {
            Tensor queries = workspace.alloc(DType::FP32, {kHeads * kHeadDim, tokens});
            auto* const query_kernel =
                rope.scaled ? qsa_query_kernel<true> : qsa_query_kernel<false>;
            query_kernel<<<tokens, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(projection.data), first,
                direct_weight(*weights.query_norm), eps, weights.unit_offset,
                static_cast<float*>(queries.data), rope, /*every=*/window.enabled());
            CUDA_CHECK(cudaGetLastError());
            const int tile_tokens = route == ScoreRoute::Narrow ? kNarrowTokens : kWideTokens;
            const int tile_blocks = route == ScoreRoute::Tensor ? kTensorBlocks : kTileBlocks;
            const bool windowed   = window.enabled();
            const dim3 grid(static_cast<unsigned>((tokens + tile_tokens - 1) / tile_tokens),
                            static_cast<unsigned>((rows + tile_blocks - 1) / tile_blocks));
            if (route == ScoreRoute::Tensor) {
                qsa_tensor_score_kernel<<<grid, kTileThreads, 0, stream>>>(
                    static_cast<const float*>(queries.data), first,
                    static_cast<const float*>(pooled.data), static_cast<unsigned*>(keys.data),
                    tokens, rows);
            } else {
                const auto launch = [&](auto* kernel) {
                    kernel<<<grid, kTileThreads, 0, stream>>>(
                        static_cast<const float*>(queries.data), first,
                        static_cast<const float*>(pooled.data), static_cast<unsigned*>(keys.data),
                        tokens, rows, ring_rows, window, archive, block_table, page_keep,
                        compact ? static_cast<const std::int32_t*>(row_map.data) : nullptr);
                };
                if (route == ScoreRoute::Wide) {
                    if (windowed) { launch(qsa_tile_score_kernel<kWideTokens, true>); }
                    else { launch(qsa_tile_score_kernel<kWideTokens, false>); }
                } else {
                    if (windowed) { launch(qsa_tile_score_kernel<kNarrowTokens, true>); }
                    else { launch(qsa_tile_score_kernel<kNarrowTokens, false>); }
                }
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (split) {
        const dim3 grid(static_cast<unsigned>(select_parts(rows)),
                        static_cast<unsigned>(tokens));
        qsa_split_select_kernel<<<grid, kThreads, 0, stream>>>(
            first, static_cast<const unsigned*>(keys.data), rows,
            static_cast<int*>(candidates.data), static_cast<unsigned*>(done.data),
            static_cast<int*>(selected.data), static_cast<int*>(counts.data), window.enabled(),
            compact ? static_cast<const int*>(row_map.data) : nullptr);
    } else {
        qsa_select_kernel<<<tokens, kThreads, 0, stream>>>(
            first, static_cast<const unsigned*>(keys.data), rows,
            static_cast<int*>(selected.data), static_cast<int*>(counts.data), window.enabled());
    }
    CUDA_CHECK(cudaGetLastError());
    if (best_first) {
        qsa_order_selected_kernel<<<tokens, kTopBlocks, 0, stream>>>(
            static_cast<const unsigned*>(keys.data), rows,
            static_cast<int*>(selected.data), static_cast<const int*>(counts.data));
        CUDA_CHECK(cudaGetLastError());
    }
    if (compact) {
        // The chosen compact rows back to the pool's rows, after the ordering (a permutation keeps).
        qsa_shortlist_unmap_kernel<<<tokens, kTopBlocks, 0, stream>>>(
            static_cast<const std::int32_t*>(row_map.data), static_cast<int*>(selected.data),
            static_cast<const int*>(counts.data));
        CUDA_CHECK(cudaGetLastError());
    }
    if (score_rows != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(score_rows, keys.data,
                                   std::size_t(capacity) * std::size_t(tokens) * sizeof(unsigned),
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

// The rows a selection picked, named as blocks in increasing order (qsa_indexer_select_rows'
// output rewritten in place), and how many of them the query may attend to: a row whose page
// `block_table` has not brought back to the pool is dropped, since the attention reads the table.
void qsa_indexer_blocks(const Tensor& first_position, KvWindow window, KvArchive archive,
                        const std::int32_t* block_table, Tensor& selected, Tensor& counts,
                        cudaStream_t stream) {
    if (!window.enabled()) { return; }
    const int* first    = require_position(first_position);
    const int tokens    = selected.ne[1];
    const std::int32_t ring_rows = window.capacity_pages * kPageBlocks;
    qsa_window_blocks_kernel<<<tokens, kTopBlocks, 0, stream>>>(
        first, window, archive, ring_rows, window.capacity_pages, block_table,
        static_cast<int*>(selected.data), static_cast<int*>(counts.data));
    CUDA_CHECK(cudaGetLastError());
}

// The pages a selection named among the archive, one weight a page: a row past the ring is an
// archived page's row, and its rank (best first, so `kTopBlocks - i` is the demand) tops up that
// page. Atomic across the query's threads, so a page takes the strongest rank any query gave it.
__global__ void qsa_recall_pages_kernel(const int* __restrict__ first, KvWindow window,
                                        KvArchive archive, int ring_rows,
                                        const int* __restrict__ selected,
                                        const int* __restrict__ counts,
                                        std::int32_t* __restrict__ best) {
    const int t     = blockIdx.x;
    const int n     = counts[t];
    const std::int32_t used     = (*first + t) / kPageTokens + 1;
    const std::int32_t boundary = window.first_recent_page(used);
    const int* rows             = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int row = rows[i];
        if (row < ring_rows) { continue; }
        const int page = archive.absolute_page((row - ring_rows) / kPageBlocks, boundary);
        if (page < 0) { continue; }
        atomicMax(&best[page], kTopBlocks - i);
    }
}

void qsa_recall_pages(const Tensor& first_position, KvWindow window, KvArchive archive,
                      const Tensor& selected, const Tensor& counts, std::int32_t ring_rows,
                      std::int32_t* best, cudaStream_t stream) {
    if (!archive.enabled()) { return; }
    const int* first = require_position(first_position);
    const int tokens = selected.ne[1];
    qsa_recall_pages_kernel<<<tokens, kThreads, 0, stream>>>(
        first, window, archive, ring_rows, static_cast<const int*>(selected.data),
        static_cast<const int*>(counts.data), best);
    CUDA_CHECK(cudaGetLastError());
}

// The batch kernel of a recall bring-back (docs §12.34): one CTA a page-plane copy and one thread
// the block-table entries, so a call's recall copies and entry writes are one launch. The copies
// read the archive's pinned host pages in place (UVA on WDDM and Linux alike) and write the
// pool's device slots; a table entry written twice by the batch ends at its last value because
// the entries run in order on one thread.
__global__ void qsa_recall_batch_kernel(const QsaRecallCopy* __restrict__ copies,
                                        int copy_count,
                                        const QsaRecallEntry* __restrict__ entries,
                                        int entry_count) {
    const int block = static_cast<int>(blockIdx.x);
    if (block < copy_count) {
        const QsaRecallCopy copy = copies[block];
        const auto bytes         = copy.bytes;
        auto* const destination  = static_cast<std::byte*>(copy.destination);
        const auto* const source = static_cast<const std::byte*>(copy.source);
        const auto aligned       = ((reinterpret_cast<std::uintptr_t>(destination) |
                               reinterpret_cast<std::uintptr_t>(source)) &
                              15u) == 0;
        const std::uint64_t vectors = aligned ? bytes >> 4 : 0;
        if (aligned) {
            auto* const dst      = reinterpret_cast<uint4*>(destination);
            const auto* const src = reinterpret_cast<const uint4*>(source);
            for (std::uint64_t i = threadIdx.x; i < vectors; i += blockDim.x) { dst[i] = src[i]; }
        }
        const std::uint64_t done = vectors << 4;
        for (std::uint64_t i = done + threadIdx.x; i < bytes; i += blockDim.x) {
            destination[i] = source[i];
        }
    } else if (block == copy_count && threadIdx.x == 0) {
        for (int i = 0; i < entry_count; ++i) {
            entries[i].table[entries[i].page] = entries[i].entry;
        }
    }
}

void qsa_recall_batch(const QsaRecallCopy* copies_device, std::int32_t copy_count,
                      const QsaRecallEntry* entries_device, std::int32_t entry_count,
                      cudaStream_t stream) {
    if (copy_count <= 0 && entry_count <= 0) { return; }
    const int blocks = (copy_count > 0 ? copy_count : 0) + (entry_count > 0 ? 1 : 0);
    qsa_recall_batch_kernel<<<blocks, 256, 0, stream>>>(copies_device, copy_count,
                                                        entries_device, entry_count);
    CUDA_CHECK(cudaGetLastError());
}

// The coarse key of one page: the mean of the page's pooled keys, from the archive's own rows. The
// caller runs it where the eviction copies the page's keys in (archive_evicted), so a page costs
// one kernel of 128 threads and its rank is afterwards read sixteen rows at a time cheaper.
void qsa_indexer_page_key(const Tensor& archive_keys, Tensor& page_keys, std::int32_t slot,
                          cudaStream_t stream) {
    require(archive_keys.dtype == DType::FP32 && archive_keys.is_contiguous() &&
                archive_keys.data != nullptr && archive_keys.ne[0] == kHeadDim,
            "archive_keys must be contiguous FP32 [128, slots]");
    require(page_keys.dtype == DType::FP32 && page_keys.is_contiguous() &&
                page_keys.data != nullptr && page_keys.ne[0] == kHeadDim,
            "page_keys must be contiguous FP32 [128, pages]");
    require(slot >= 0 && slot < page_keys.ne[1], "page_keys must hold the page's slot");
    qsa_page_key_kernel<<<1, kHeadDim, 0, stream>>>(static_cast<const float*>(archive_keys.data),
                                                    static_cast<float*>(page_keys.data), slot);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_page_select(const Tensor& projection, const Tensor& first_position,
                             const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                             const Tensor& page_keys, WorkspaceArena& workspace,
                             std::uint8_t* page_keep, std::int32_t keep, cudaStream_t stream,
                             KvArchive archive, std::int32_t boundary, bool exact, KvWindow window,
                             bool live_boundary, std::int32_t live_min_keep) {
    require_projection(projection);
    const int* first = require_position(first_position);
    require_norm(weights.query_norm, "query_norm must be BF16 or FP32 [128]");
    require(eps > 0.0f, "eps must be positive");
    require(page_keys.dtype == DType::FP32 && page_keys.is_contiguous() &&
                page_keys.data != nullptr && page_keys.ne[0] == kHeadDim && page_keys.ne[1] > 0,
            "page_keys must be contiguous FP32 [128, pages]");
    require(page_keep != nullptr && keep > 0, "a page select needs a mask and a keep count");
    const std::int32_t pages  = page_keys.ne[1];
    const std::int32_t tokens = projection.ne[1];
    const QsaRope rope        = make_rope(yarn);
    auto scope                = workspace.scope();
    // The queries as the rows' selection prepares them (qsa_query_kernel), so a page's key is
    // compared in the same rotation and norm as the blocks' keys under it.
    Tensor queries = workspace.alloc(DType::FP32, {kHeads * kHeadDim, tokens});
    auto* const query_kernel =
        rope.scaled ? qsa_query_kernel<true> : qsa_query_kernel<false>;
    query_kernel<<<tokens, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projection.data), first,
        direct_weight(*weights.query_norm), eps, weights.unit_offset,
        static_cast<float*>(queries.data), rope, /*every=*/false);
    CUDA_CHECK(cudaGetLastError());
    // A page no query scored keeps a zero key, which the keep kernel reads as no candidate.
    Tensor page_score = workspace.alloc(DType::I32, {pages});
    CUDA_CHECK(cudaMemsetAsync(page_score.data, 0, std::size_t(pages) * 4, stream));
    if (live_boundary) {
        require(window.enabled() && archive.enabled(), "a live page select needs a window and archive");
        const dim3 grid(static_cast<unsigned>((pages + kScoreBlocks - 1) / kScoreBlocks),
                        static_cast<unsigned>(tokens));
        qsa_page_score_tokens_kernel<<<grid, kThreads, 0, stream>>>(
            static_cast<const float*>(queries.data), static_cast<const float*>(page_keys.data),
            pages, first, tokens, window, archive, static_cast<unsigned*>(page_score.data));
        CUDA_CHECK(cudaGetLastError());
        qsa_page_keep_kernel<<<1, kThreads, 0, stream>>>(
            static_cast<const unsigned*>(page_score.data), 0, pages, keep, page_keep,
            /*exact=*/true, 0, 0, /*active_only=*/true, live_min_keep);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // The archive ring fills from slot 0 until it wraps. Before `boundary` passes capacity every
    // slot at or past `boundary` is unheld; do not launch CTAs that immediately exit.
    const std::int32_t held =
        archive.enabled() ? std::max(0, boundary - archive.first_held(boundary)) : pages;
    std::int32_t first_page = 0, count = pages;
    if (archive.enabled() && held < pages) {
        count      = held;
        first_page = archive.slot(archive.first_held(boundary));
        if (first_page < 0 || first_page + count > pages) {
            first_page = 0;
            count      = pages;
        }
    }
    const std::int32_t active_pages = std::min(pages, first_page + count);
    const dim3 grid(static_cast<unsigned>((active_pages + kScoreBlocks - 1) / kScoreBlocks),
                    static_cast<unsigned>(tokens));
    qsa_page_score_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const float*>(queries.data), static_cast<const float*>(page_keys.data), pages,
        archive, boundary, static_cast<unsigned*>(page_score.data));
    CUDA_CHECK(cudaGetLastError());
    if (first_page != 0 || count != pages) {
        // Inactive slots outside the active range are zeroed before the active radix select
        // writes its portion of the mask.
        CUDA_CHECK(cudaMemsetAsync(page_keep, 0, std::size_t(pages), stream));
    }
    qsa_page_keep_kernel<<<1, kThreads, 0, stream>>>(static_cast<const unsigned*>(page_score.data),
                                                     first_page, count, keep, page_keep, exact, 0,
                                                     0, false, 0);
    CUDA_CHECK(cudaGetLastError());
}

// The mask's tally, for a caller that has to know how many pages a shortlist really kept (a
// diagnostic: a page-level shortlist that silently keeps fewer pages than it asks for gates the
// rows the recall brought back, which shows up as speed, not as an error). It reports the first
// call of the process only, so on a prompt's first chunk it counts the ring's pages and nothing of
// a pool no recall has filled yet -- read it as the geometry (pages, ring pages), not as a verdict.
__global__ void qsa_count_kernel(const std::uint8_t* __restrict__ mask, int n,
                                 unsigned* __restrict__ total) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (mask[i] != 0) { atomicAdd(total, 1u); }
    }
}

void qsa_indexer_pool_page_select(const Tensor& projection, const Tensor& first_position,
                                  const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                                  const Tensor& pooled, WorkspaceArena& workspace,
                                  std::uint8_t* page_keep, std::int32_t keep, cudaStream_t stream,
                                  KvWindow window, KvArchive archive,
                                  const std::int32_t* block_table, std::int32_t ring_rows,
                                  std::int32_t boundary, Tensor* pool_page_keys,
                                  std::int32_t active_ring_pages) {
    require_projection(projection);
    const int* first = require_position(first_position);
    require_norm(weights.query_norm, "query_norm must be BF16 or FP32 [128]");
    require(eps > 0.0f, "eps must be positive");
    require_pooled(pooled);
    require(window.enabled(), "a pool page shortlist needs a window (the pages are its ring's)");
    require(page_keep != nullptr && keep > 0, "a page shortlist needs a mask and a keep count");
    const std::int32_t tokens   = projection.ne[1];
    const std::int32_t capacity = pooled.ne[1];
    require(capacity % kPageBlocks == 0, "the pool's rows must be whole pages");
    const std::int32_t pages      = capacity / kPageBlocks;
    const std::int32_t ring_pages = (ring_rows > 0 ? ring_rows : capacity) / kPageBlocks;
    const std::int32_t ring_active =
        active_ring_pages < 0 ? ring_pages
                              : std::min(ring_pages, std::max(0, active_ring_pages));
    require(keep < pages, "a shortlist of every page saves nothing and selects no page");
    const QsaRope rope = make_rope(yarn);
    auto scope         = workspace.scope();
    // The queries as the rows' selection prepares them, so a page's key is compared in the same
    // rotation and norm as the blocks' keys under it (qsa_page_select does the same).
    Tensor queries = workspace.alloc(DType::FP32, {kHeads * kHeadDim, tokens});
    auto* const query_kernel = rope.scaled ? qsa_query_kernel<true> : qsa_query_kernel<false>;
    query_kernel<<<tokens, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projection.data), first,
        direct_weight(*weights.query_norm), eps, weights.unit_offset,
        static_cast<float*>(queries.data), rope, /*every=*/false);
    CUDA_CHECK(cudaGetLastError());
    // The pages' mean keys: one key a page, from the pool's own rows -- the ring's as well as the
    // ones a recall brought back, which is what the archive's page_keys cannot cover. A caller that
    // owns the keys (`pool_page_keys`) has the pages past the ring written where their rows arrive
    // (qsa_indexer_pool_page_key, at the eviction that copies them in), so a call only re-reads the
    // ring, whose rows rotate with the append: 144 pages at 262K against 4,240, and that is the
    // difference between 1.2 MB and 68 MB a layer a decode step (docs §12.28).
    Tensor page_keys;
    if (pool_page_keys != nullptr) {
        // At least the call's pages: a caller owns the keys of the whole pool, and a call that scores
        // a narrower view (no recall pool, so no archived rows in its domain) still indexes them the
        // same way -- the pages past its view belong to slots it never reaches.
        require(pool_page_keys->dtype == DType::FP32 && pool_page_keys->is_contiguous() &&
                    pool_page_keys->data != nullptr && pool_page_keys->ne[0] == kHeadDim &&
                    pool_page_keys->ne[1] >= pages,
                "pool_page_keys must be contiguous FP32 [128, at least the call's pages]");
        page_keys = *pool_page_keys;
        if (ring_pages > 0) {
            qsa_pool_page_key_kernel<<<static_cast<unsigned>(ring_pages), kHeadDim, 0, stream>>>(
                static_cast<const float*>(pooled.data), static_cast<float*>(page_keys.data), 0,
                ring_pages);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        page_keys = workspace.alloc(DType::FP32, {kHeadDim, pages});
        qsa_pool_page_key_kernel<<<static_cast<unsigned>(pages), kHeadDim, 0, stream>>>(
            static_cast<const float*>(pooled.data), static_cast<float*>(page_keys.data), 0, pages);
        CUDA_CHECK(cudaGetLastError());
    }
    Tensor page_score = workspace.alloc(DType::I32, {pages});
    CUDA_CHECK(cudaMemsetAsync(page_score.data, 0, std::size_t(pages) * 4, stream));
    // Slots past the archive's written prefix hold no page until the ring wraps. The pool pages
    // this call can read are the written ring prefix plus the held archive slots whose page the
    // recall pool holds; score and keep only those ranges, not the allocated capacity.
    const std::int32_t held =
        archive.enabled() ? std::max(0, boundary - archive.first_held(boundary)) : 0;
    std::int32_t archive_first = 0, archive_count = 0;
    if (held > 0) {
        if (held >= archive.capacity_pages) {
            archive_first = ring_pages;
            archive_count = std::min(pages - ring_pages, archive.capacity_pages);
        } else {
            const int slot = archive.slot(archive.first_held(boundary));
            if (slot >= 0 && ring_pages + slot + held <= pages) {
                archive_first = ring_pages + slot;
                archive_count = held;
            }
        }
    }
    const std::int32_t scan_pages = std::max(
        1, std::min(pages, std::max(ring_active, archive_count > 0 ? archive_first + archive_count
                                                                  : ring_active)));
    const dim3 grid(static_cast<unsigned>((scan_pages + kScoreBlocks - 1) / kScoreBlocks),
                    static_cast<unsigned>((tokens + kScoreTokenTile - 1) / kScoreTokenTile));
    qsa_pool_page_score_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const float*>(queries.data), static_cast<const float*>(page_keys.data), pages,
        tokens, ring_pages, ring_active, window, archive, boundary, block_table,
        static_cast<unsigned*>(page_score.data));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(page_keep, 0, std::size_t(pages), stream));
    qsa_page_keep_kernel<<<1, kThreads, 0, stream>>>(static_cast<const unsigned*>(page_score.data),
                                                     0, ring_active, keep, page_keep,
                                                     /*exact=*/true, archive_first, archive_count,
                                                     false, 0);
    CUDA_CHECK(cudaGetLastError());
    if (std::getenv("NINFER_PAGE_SHORTLIST_TALLY") != nullptr) {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) {
            unsigned* tally = nullptr;
            CUDA_CHECK(cudaMalloc(&tally, sizeof(unsigned)));
            CUDA_CHECK(cudaMemsetAsync(tally, 0, sizeof(unsigned), stream));
            qsa_count_kernel<<<1, kThreads, 0, stream>>>(page_keep, pages, tally);
            unsigned count = 0;
            CUDA_CHECK(cudaMemcpyAsync(&count, tally, sizeof(unsigned), cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(tally));
            std::fprintf(stderr, "KVMEM_PAGE_TALLY kept=%u of %d pages (%d ring, %d rows)\n", count,
                         int(pages), int(ring_pages), int(keep) * kPageBlocks);
        }
    }
}

// The active pages' mask: ring pages already written plus the archive slots whose page the recall
// pool holds. One thread a pool page, so the whole mask is one small launch beside the selection
// it compacts, instead of a coarse score over the allocated pool.
__global__ void qsa_pool_active_mask_kernel(int pages, int ring_pages, int active_ring_pages,
                                            KvWindow window, KvArchive archive, int boundary,
                                            const int* __restrict__ block_table,
                                            std::uint8_t* __restrict__ page_keep) {
    for (int p = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
         p < pages; p += static_cast<int>(blockDim.x * gridDim.x)) {
        std::uint8_t mark = 0;
        if (p < active_ring_pages) {
            mark = 1;
        } else if (p >= ring_pages) {
            const int page = archive.absolute_page(p - ring_pages, boundary);
            if (page >= 0 && (block_table == nullptr || block_table[page] >= window.capacity_pages)) {
                mark = 1;
            }
        }
        page_keep[p] = mark;
    }
}

void qsa_indexer_pool_active_mask(std::int32_t pages, std::int32_t ring_pages,
                                  std::int32_t active_ring_pages, KvWindow window, KvArchive archive,
                                  std::int32_t boundary, const std::int32_t* block_table,
                                  std::uint8_t* page_keep, cudaStream_t stream) {
    require(pages > 0 && ring_pages >= 0 && ring_pages <= pages && page_keep != nullptr,
            "a pool active mask needs a mask over the pool's pages");
    const int blocks = std::min(1024, (pages + kThreads - 1) / kThreads);
    qsa_pool_active_mask_kernel<<<blocks, kThreads, 0, stream>>>(
        pages, ring_pages, active_ring_pages, window, archive, boundary, block_table, page_keep);
    CUDA_CHECK(cudaGetLastError());
}

// The same active-page mask, with the call's written position and page boundary read from the
// device word `first_position` at execution time. This is the graph-safe form used by decode and
// verification graphs: their positions advance across replays while the captured node list stays
// the same. Ring pages already written plus held archive pages resident in the recall pool are
// marked, and the caller gives the selection a fixed compact-row capacity large enough for all of
// them; unused compact tail rows are emitted as -1 by qsa_shortlist_map_kernel.
__global__ void qsa_pool_active_mask_tokens_kernel(int pages, int ring_pages, int tokens,
                                                   KvWindow window, KvArchive archive,
                                                   const int* __restrict__ first_position,
                                                   const int* __restrict__ block_table,
                                                   std::uint8_t* __restrict__ page_keep) {
    const int first        = __ldg(first_position);
    const int used         = (first + tokens + kPageTokens - 1) / kPageTokens;
    const int active_ring  = min(ring_pages, max(0, used));
    const int boundary     = window.first_recent_page(used);
    for (int p = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                 static_cast<int>(threadIdx.x);
         p < pages; p += static_cast<int>(blockDim.x * gridDim.x)) {
        std::uint8_t mark = 0;
        if (p < active_ring) {
            mark = 1;
        } else if (p >= ring_pages) {
            const int page = archive.absolute_page(p - ring_pages, boundary);
            if (page >= 0 && (block_table == nullptr || block_table[page] >= window.capacity_pages)) {
                mark = 1;
            }
        }
        page_keep[p] = mark;
    }
}

void qsa_indexer_pool_active_mask(const Tensor& first_position, std::int32_t tokens,
                                  std::int32_t pages, std::int32_t ring_pages, KvWindow window,
                                  KvArchive archive, const std::int32_t* block_table,
                                  std::uint8_t* page_keep, cudaStream_t stream) {
    const int* first = require_position(first_position);
    require(tokens > 0 && pages > 0 && ring_pages >= 0 && ring_pages <= pages &&
                page_keep != nullptr,
            "a pool active mask needs a mask over the pool's pages and positive tokens");
    const int blocks = std::min(1024, (pages + kThreads - 1) / kThreads);
    qsa_pool_active_mask_tokens_kernel<<<blocks, kThreads, 0, stream>>>(
        pages, ring_pages, tokens, window, archive, first, block_table, page_keep);
    CUDA_CHECK(cudaGetLastError());
}

// One pool page's coarse key, for a caller that keeps the keys across calls: the rows a page is
// given arrive in a copy (the eviction that puts the page in the pool), and this is that copy's
// key, written once rather than re-averaged by every call that scores the pool (docs §12.28). The
// ring's pages are the exception -- their rows rotate with the append -- and qsa_indexer_pool_
// page_select re-reads those itself.
void qsa_indexer_pool_page_key(const Tensor& pooled, Tensor& pool_page_keys, std::int32_t page,
                               cudaStream_t stream) {
    require_pooled(pooled);
    require(pool_page_keys.dtype == DType::FP32 && pool_page_keys.is_contiguous() &&
                pool_page_keys.data != nullptr && pool_page_keys.ne[0] == kHeadDim,
            "pool_page_keys must be contiguous FP32 [128, pages]");
    require(pooled.ne[1] % kPageBlocks == 0 &&
                pool_page_keys.ne[1] >= pooled.ne[1] / kPageBlocks,
            "pool_page_keys must hold one key a page of the pool");
    require(page >= 0 && page < pool_page_keys.ne[1], "pool_page_keys must hold the page's slot");
    qsa_pool_page_key_kernel<<<1, kHeadDim, 0, stream>>>(
        static_cast<const float*>(pooled.data), static_cast<float*>(pool_page_keys.data), page, 1);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_select(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        const Tensor& pooled, WorkspaceArena& workspace, Tensor& selected,
                        Tensor& counts, cudaStream_t stream, std::size_t key_bytes,
                        KvWindow window, KvArchive archive, const std::int32_t* block_table) {
    qsa_indexer_select_rows(projection, first_position, weights, eps, yarn, pooled, workspace,
                            selected, counts, stream, key_bytes, window, archive, block_table,
                            window.enabled() ? window.capacity_pages * kPageBlocks
                                             : static_cast<std::int32_t>(pooled.ne[1]));
    qsa_indexer_blocks(first_position, window, archive, block_table, selected, counts, stream);
}

} // namespace ninfer::ops
