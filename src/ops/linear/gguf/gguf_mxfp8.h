#pragma once

#include "ggml_bridge.h"
#include "gguf_prefill_modes.h"

// Experimental GGUF prefill: per-32 E4M3 operands / E8M0 power-of-two scales,
// native block-scaled GEMM with FP32 accumulation/output. All storage is caller-owned.
// The environment switch is read once at process start and must precede workspace planning.
namespace ninfer::ops::gguf::mxfp8 {
inline constexpr int kMinColumns = 256; // above every supported decode/verify batch (<=128)
[[nodiscard]] bool supported(GgmlType type, int k);
[[nodiscard]] bool takes_tile(GgmlType type, int k, int columns);
[[nodiscard]] std::size_t tile_activation_bytes(int k, int columns);
void quantize_tile(const __nv_bfloat16* x, int k, int columns,
                   const std::int32_t* input_columns, void* activation, cudaStream_t stream);
void tile_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                  const void* activation, int columns, const VectorOutput& out,
                  cudaStream_t stream);
[[nodiscard]] std::size_t weight_image_bytes();
[[nodiscard]] std::size_t activation_bytes(int k, int columns);
[[nodiscard]] std::size_t scratch_bytes(int k, int rows, int columns);
void quantize(const __nv_bfloat16* x, int k, int columns,
              const std::int32_t* input_columns, void* activation, cudaStream_t stream);
void product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
             const void* activation, int columns, float* out, std::int64_t stride,
             void* scratch, std::size_t scratch_size, cudaStream_t stream);
// FP32 accumulation written directly at the public BF16 Store/Add boundary.
[[nodiscard]] bool takes_bf16_output(const VectorOutput& out);
[[nodiscard]] std::size_t bf16_scratch_bytes(int k,int rows);
void bf16_product(GgmlType type,const void* weight,std::int64_t row_bytes,int rows,int k,
                  const void* activation,int columns,const VectorOutput& out,
                  void* scratch,std::size_t bytes,cudaStream_t stream);
} // namespace ninfer::ops::gguf::mxfp8
