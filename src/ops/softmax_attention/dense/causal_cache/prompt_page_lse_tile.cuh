#pragma once

#include "core/device.h"
#include "ops/softmax_attention/dense/causal_cache/prompt_page_lse_tile.h"
#include "ops/common/math.h"
#include "ops/common/warp.cuh"

#include <algorithm>
#include <functional>
#include <math_constants.h>

namespace ninfer::ops {

__device__ __forceinline__ int prompt_page_lse_slot(const PromptPageLseTile& tile, int row) {
        if (row < 0) return -1;
        const auto absolute_row = static_cast<std::uint32_t>(row) + tile.row_offset;
        int lo = 0, hi = tile.samples;
        while (lo < hi) {
            const int middle = lo + (hi - lo) / 2;
            if (tile.rows[middle] < absolute_row) lo = middle + 1; else hi = middle;
        }
        return lo < tile.samples && tile.rows[lo] == absolute_row ? lo : -1;
    }

// One four-lane group owns two rows. Only the group leader writes, and all
// lanes in a sampled warp participate in the reductions.
struct PromptPageLseRows {
    int first;
    int second;
    bool sampled;

    __device__ __forceinline__ PromptPageLseRows(const PromptPageLseTile& tile, int row)
        : PromptPageLseRows(tile, row, row + 8) {}

    __device__ __forceinline__ PromptPageLseRows(const PromptPageLseTile& tile, int row0, int row1)
        : first(prompt_page_lse_slot(tile, row0)), second(prompt_page_lse_slot(tile, row1)),
          sampled(tile.values && __any_sync(0xffffffffu, first >= 0 || second >= 0)) {}

    __device__ __forceinline__ void store_reduced(const PromptPageLseTile& tile, int page,
        int head0, int head1, int heads, float max0, float max1, float sum0, float sum1) const {
        if (first >= 0 && sum0 > 0)
            tile.values[(size_t(first) * heads + head0) * tile.pages + page] = max0 + logf(sum0);
        if (second >= 0 && sum1 > 0)
            tile.values[(size_t(second) * heads + head1) * tile.pages + page] = max1 + logf(sum1);
    }

    __device__ __forceinline__ void store(const PromptPageLseTile& tile, int page, int head,
                                        int heads, float max0, float max1, float sum0,
                                        float sum1, int lane) const {
        if (sampled && page < tile.pages) {
            sum0 = warp_sum<4>(sum0, 0xffffffffu);
            sum1 = warp_sum<4>(sum1, 0xffffffffu);
            if ((lane & 3) == 0)
                store_reduced(tile, page, head, head, heads, max0, max1, sum0, sum1);
        }
    }
};

// The smaller FP4 kernels sweep two 32-key tiles per physical KV page.
// Rescale the first half with the same online-softmax alpha that joins the tiles.
struct PromptHalfPageLse {
    int slot;
    float first_half = 0;

    __device__ __forceinline__ void add(const PromptPageLseTile& tile, int half, bool last,
        int head, int heads, float max, float alpha, float sum) {
        const int page = half / 2;
        if (slot < 0 || page >= tile.pages) return;
        if ((half & 1) != 0) sum = __fmaf_rn(first_half, alpha, sum);
        else if (!last) {
            first_half = sum;
            return;
        }
        if (sum > 0)
            tile.values[(size_t(slot) * heads + head) * tile.pages + page] = max + logf(sum);
    }
};

} // namespace ninfer::ops
