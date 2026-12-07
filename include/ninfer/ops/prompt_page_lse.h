#pragma once

#include "ninfer/ops/softmax_attention.h"

#include <cstdlib>
#include <cstring>
#include <span>

namespace ninfer::ops {
inline bool prefill_page_lse_reuse_enabled() {
    const char* value = std::getenv("NINFER_PREFILL_PAGE_LSE_REUSE");
    return !value || std::strcmp(value, "1") == 0;
}

// Eager single-sequence prompt feedback. The sorted host rows share an origin;
// row_offset is the first row of this physical call in that coordinate system.
// The caller keeps rows, device_rows and scratch alive through reduction.
// Unsupported attention routes leave captured=false and perform normal attention.
struct PromptPageLse {
    Tensor scratch;     // Contiguous FP32 [page,head,sample].
    Tensor device_rows; // Contiguous I32 [sample].
    std::span<const std::uint32_t> rows;
    std::uint32_t row_offset = 0;
    bool captured = false;
};
void causal_softmax_attention_with_page_lse(const Tensor& q, const Tensor& k, const Tensor& v,
    const Tensor& positions, const Tensor& valid_columns, const Tensor& kv_table_rows,
    AttentionHeadGeometry geometry, float scale, PagedKVBatchLayerView cache,
    CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace, Tensor& out,
    cudaStream_t stream, const Tensor* gate, Tensor* partial, PromptPageLse* capture);

// Normalize the captured natural-log page sums over all visible pages per head,
// then average heads, exactly as in the independent attention_page_mass path.
void attention_page_mass_from_lse(const Tensor& scratch, Tensor& norms, Tensor& output,
    cudaStream_t stream);

namespace detail {
bool try_dense_prompt_page_lse(const Tensor& q, const Tensor& k, const Tensor& v,
    const Tensor& positions, const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
    std::uint32_t max_visible, WorkspaceArena& workspace, Tensor& out, bool fast,
    cudaStream_t stream, PromptPageLse& capture, bool fast_nvfp4 = false);
} // namespace detail
} // namespace ninfer::ops
