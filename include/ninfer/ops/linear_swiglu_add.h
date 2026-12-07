#pragma once
#include "ninfer/ops/linear.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

namespace ninfer::ops {
// residual += down * BF16(silu(gate*x) * (up*x)), under each product's policy.
// GGUF block matrices only; a null up names a stacked [gate;up] parent. On the
// optional NVFP4 route, gate and up products round to BF16 before SiLU, and the
// fused producer encodes that same BF16 activation for down. Other widths/policies
// reproduce linear_swiglu followed by linear_add. Workspace is scoped to this call.
void linear_swiglu_add(const Tensor& x, const Weight& gate, const Weight* up, const Weight& down,
                       Tensor& residual, LinearPolicy gate_policy, LinearPolicy down_policy,
                       WorkspaceArena& workspace, cudaStream_t stream);
[[nodiscard]] std::size_t
linear_swiglu_add_workspace_capacity_bytes(QType gate, const QType* up, std::int32_t gate_rows,
                                           std::int32_t k, QType down, std::int32_t output_rows,
                                           LinearPolicy gate_policy, LinearPolicy down_policy,
                                           std::int32_t min_tokens, std::int32_t max_tokens);
} // namespace ninfer::ops
