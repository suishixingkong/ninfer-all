#pragma once

// ninfer::ops::detail - private launch prototype for argmax.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream);
void argmax_second_launch(const Tensor& logits, const Tensor& first, Tensor& second,
                          std::int32_t valid_rows, cudaStream_t stream);
void argmax_top2_remap_launch(const Tensor& logits, Tensor& first, Tensor* second,
                              const std::int32_t* id_map, std::int32_t valid_rows,
                              void* partial, cudaStream_t stream);

} // namespace ninfer::ops::detail
