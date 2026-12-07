#pragma once
#include "ggml_bridge.h"
#include "gguf_prefill_modes.h"

namespace ninfer::ops::gguf {
// GGUF NVFP4 prefill, explicitly enabled at process start and admitted only by AllowA4.
// Each slab decodes weights into E2M1 codes with an E4M3 scale per 16 values. Activations
// use the same form, with one power-of-two global per operand (max |v| g <= 2688).
// Each scale is selected from four candidates using half-precision squared-error sums.
// cuBLASLt accumulates in FP32 into BF16; gated products round each product to BF16
// before SiLU/GELU. Caller-owned activation/image scratch; immutable weight globals
// and optional scale-choice tables are prepared before sizing/capture.

enum class LtForm : std::uint8_t { Nvfp4 };

// Keep every supported decode/verification batch (<=128) on its existing arithmetic.
[[nodiscard]] constexpr int lt_min_columns(LtForm form) {
    (void)form;
    return 129;
}

// The row budget is based on this many one-byte values; an FP4 image uses half the bytes.
inline constexpr std::size_t kLtImageBytes = std::size_t{21} << 19; // 10.5 MiB

// Requires a 120a build/device, supported packed type, whole 256-value K steps, and cuBLASLt.
[[nodiscard]] bool has_lt_product(GgmlType type, int k, LtForm form);

// Whether an output can take it: BF16 Store or Accumulate, 16-byte aligned columns.
[[nodiscard]] bool lt_takes_output(const VectorOutput& out);

// Its activation: values [columns][k] from byte 0 (e2m1 codes, two a byte, the first value in the
// low nibble), then from lt_activation_scales_offset() the scales in cuBLASLt's layout (Mxfp8:
// UE8M0 exponents E of d = 2^(E - 127), E = 127 for the padding up to 128 columns; Nvfp4: E4M3,
// zero for the padding), then for Nvfp4 the activation's max |x| (FP32 bits) and, in the scales'
// layout, the quantizer's per-group powers of two.
[[nodiscard]] std::size_t lt_activation_bytes(int k, int columns, LtForm form);
[[nodiscard]] std::size_t lt_activation_scales_offset(int k, int columns, LtForm form);
void quantize_lt_activation(const __nv_bfloat16* x, int k, int columns,
                            const std::int32_t* input_columns, LtForm form, void* out,
                            cudaStream_t stream);

// The parts of an Nvfp4 activation of x [columns][k] for a producer outside the bridge that
// encodes x as it forms it, in lt_fp4_encode_kernel's form (lt_fp4.cuh lt_fp4_encode_group and
// lt_fp4_block_max): begin_lt_fp4_activation zeroes the max |x| slot; after the encode,
// finish_lt_fp4_activation runs the scale pass over x, which leaves quantize_lt_activation(x, k,
// columns, input_columns, Nvfp4) byte for byte for the gather the encode took.
struct LtFp4Parts {
    std::uint8_t* codes;
    std::uint8_t* scales;
    std::int8_t* shifts;
    unsigned* slot;
};

[[nodiscard]] LtFp4Parts begin_lt_fp4_activation(void* activation, int k, int columns,
                                                 cudaStream_t stream);
void finish_lt_fp4_activation(const __nv_bfloat16* x, const std::int32_t* input_columns, int k,
                              int columns, const LtFp4Parts& parts, cudaStream_t stream);

// Scratch of a pass over `rows` rows, a gated pass's `rows` gate and `rows` up rows with their
// BF16 products; the most rows per pass (whole 128-row tiles) a scratch of `scratch_bytes` holds
// (a product runs passes of at most that many, as many as fill the GEMM's waves best); and the
// scratch a product of `rows` rows plans (passes of up to a slab).
[[nodiscard]] std::size_t lt_scratch_bytes(int k, int rows, int columns, bool gated, LtForm form);
[[nodiscard]] int lt_rows_per_pass(int k, int columns, bool gated, LtForm form,
                                   std::size_t scratch_bytes);
[[nodiscard]] std::size_t lt_planned_scratch_bytes(int k, int rows, int columns, bool gated,
                                                   LtForm form);

// The scale-choice table of an Nvfp4 weight image: which of fp4_encode16's four candidate scales
// (lt_fp4.cuh) each 16-value group of the image takes, two bits a group, row-major (k / 64 bytes a
// row), built by fp4_choices under the power-of-two global of `weight_amax`. A product whose own
// global is that one, given the table 128-byte aligned, encodes each group's recorded candidate
// instead of searching: the same image, in about a third of the image pass's instructions
// (decode-bound then). It ignores any other table and searches. The table may live in mapped host
// memory: a pass reads one 2-bit choice per 16 weights over the bus.
struct Fp4Choices {
    const std::uint8_t* table = nullptr;
    float weight_amax         = 0.0F;
};

// Bytes of the table of `rows` rows (whole 128-byte blocks); the table of rows [first, ...) of a
// table (null where row `first` does not start a byte); the table of the search's winners for a
// matrix that matrix_amax serves, into `table` (128-byte aligned, fp4_choice_bytes,
// device-writable).
[[nodiscard]] std::size_t fp4_choice_bytes(int rows, int k);
[[nodiscard]] const std::uint8_t* fp4_choice_rows(const std::uint8_t* table, int first, int k);
void fp4_choices(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                 float weight_amax, std::uint8_t* table, cudaStream_t stream);

// out[r, c] <- epilogue(sum_k W[r, k] x[k, c]) for an output lt_takes_output accepts, rows [0,
// rows) and columns [0, columns); `activation` from quantize_lt_activation in `form`. Nvfp4:
// `weight_amax` is max |w| over the matrix (matrix_amax), positive; `choices` the weight's table,
// if any.
void lt_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                LtForm form, float weight_amax, const Fp4Choices& choices, const void* activation,
                int columns, const VectorOutput& out, void* scratch, std::size_t scratch_bytes,
                cudaStream_t stream);

// out[r, c] = act(gate_r . x_c) * (up_r . x_c) in BF16 (out 16-byte aligned, out_column_stride a
// multiple of 8), gate and up rows each of their own type. A pass stacks its gate and up rows in
// one image and, over one activation (`up_activation` null), one GEMM; an up activation of its
// own (another input gather) takes a GEMM per half. Nvfp4: `weight_amax` covers gate and up (and
// the global each one's choice table must have), and a non-null `out_activation`
// (lt_activation_bytes(rows, columns, Nvfp4), out contiguous [columns][rows], rows whole 256-value
// steps) also receives quantize_lt_activation(out, rows, columns, no gather, Nvfp4), encoded as the
// products are formed.
void lt_gated_product(GgmlType gate_type, const void* gate, std::int64_t gate_row_bytes,
                      GgmlType up_type, const void* up, std::int64_t up_row_bytes, int rows, int k,
                      LtForm form, float weight_amax, const Fp4Choices& gate_choices,
                      const Fp4Choices& up_choices, const void* activation,
                      const void* up_activation, int columns, __nv_bfloat16* out,
                      std::int64_t out_column_stride, GateActivation gate_activation,
                      void* out_activation, void* scratch, std::size_t scratch_bytes,
                      cudaStream_t stream);

// max |w| over the decoded values of rows [0, rows) of a type has_lt_product serves in Nvfp4, into
// *amax as FP32 bits (zeroed here first). Load-time preparation of the Nvfp4 form's weight global.
void matrix_amax(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                 unsigned* amax, cudaStream_t stream);


} // namespace ninfer::ops::gguf
