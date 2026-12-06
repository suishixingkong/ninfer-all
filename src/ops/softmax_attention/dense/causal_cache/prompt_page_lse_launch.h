#pragma once
#include "ninfer/ops/prompt_page_lse.h"

namespace ninfer::ops::detail {
// Optional single-layer prefill scratch: widen each visible FP8 KV row once.
std::size_t prompt_fp8_wide_workspace(int width, std::uint32_t max_visible);
bool try_prompt_fp8_page_lse(const Tensor& q, const Tensor& k, const Tensor& v,
    const Tensor& positions, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    std::uint32_t max_visible, WorkspaceArena& workspace, Tensor& out, cudaStream_t stream, PromptPageLse&);
} // namespace ninfer::ops::detail
