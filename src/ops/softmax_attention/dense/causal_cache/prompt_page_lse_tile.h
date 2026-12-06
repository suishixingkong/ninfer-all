#pragma once

#include "ninfer/ops/prompt_page_lse.h"

namespace ninfer::ops {

struct PromptPageLseTile {
    float* values = nullptr;
    const std::uint32_t* rows = nullptr;
    std::uint32_t row_offset = 0;
    int pages = 0;
    int samples = 0;
};

bool prepare_prompt_page_lse_tile(const Tensor& q, PagedKVBatchLayerView cache,
                                 std::uint32_t max_visible, const PromptPageLse& capture,
                                 PromptPageLseTile& tile, cudaStream_t stream);

} // namespace ninfer::ops
