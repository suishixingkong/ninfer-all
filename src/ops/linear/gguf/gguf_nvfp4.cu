// NVFP4 algorithms adapted from 2-com-org/ninfer-5060-qwen 08c4fb70.
// Uses the existing GGUF decoder; all activation/image storage belongs to the caller.
#include "gguf_nvfp4.h"
#include "ggml_bridge_vec.cuh"
#include "lt_fp4.cuh"
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <cstdlib>
#include <string_view>

namespace ninfer::ops::gguf {
bool nvfp4_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_GGUF_PREFILL_NVFP4");
        if (value == nullptr || std::string_view(value) == "0") return false;
        if (std::string_view(value) == "1") return true;
        throw std::invalid_argument("NINFER_GGUF_PREFILL_NVFP4 must be 0 or 1");
    }();
    return enabled;
}

namespace detail {
namespace {
constexpr int kImageThreads = 256;

struct Fp4ImageArgs {
    const std::uint8_t* weight;
    std::int64_t row_bytes;
    int rows;
    int k;
    std::uint8_t* image;
    std::uint8_t* scales;
    float global;           // lt_fp4_global of the weight's max |w|
    const unsigned* x_amax; // the activation's max |x| (FP32 bits)
    float* alpha;
    // The rows' scale-choice table: fp4_encode16's candidate index of each 16-value group, two
    // bits, a 32-value slice's two in a nibble (its first group in the low bits), slice s of the
    // rows (row major) in byte s / 2, the even slice in the low nibble. 128-byte aligned, read in
    // whole 128-byte blocks of 256 slices. With it the image encodes each group's named candidate
    // (fp4_encode16_pick), the search's result when the table holds the search's winners under
    // this global; null: the image searches.
    const std::uint8_t* choices = nullptr;
};

template <ggml_type type>
void image_fp4_launch(const Fp4ImageArgs& args, cudaStream_t stream);

// The table pass: the search's winners of rows [0, rows) under `global` into `table` (the layout
// of Fp4ImageArgs::choices, whole 128-byte blocks written); no image, scales or alpha.
template <ggml_type type>
void fp4_choices_launch(const Fp4ImageArgs& args, std::uint8_t* table, cudaStream_t stream);

// max |w| over the decoded values of rows [0, rows) into *amax as FP32 bits (atomicMax; the caller
// zeroes it).
struct AmaxArgs {
    const std::uint8_t* weight;
    std::int64_t row_bytes;
    int rows;
    int k;
    unsigned* amax;
};

template <ggml_type type>
void amax_launch(const AmaxArgs& args, cudaStream_t stream);

template <ggml_type type>
__device__ __forceinline__ void slice_values(const vec::Slice& s, float (&v)[32]) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const unsigned byte = (unsigned(s.w[i / 4]) >> (8 * (i % 4))) & 0xFFu;
        if constexpr (type == GGML_TYPE_Q2_K) {
            v[i] = i < 16 ? s.f[0] * float(byte) - s.f[2] : s.f[1] * float(byte) - s.f[3];
        } else if constexpr (type == GGML_TYPE_IQ1_S) {
            v[i] = s.f[0] * (float(byte) + s.f[1]);
        } else if constexpr (type == GGML_TYPE_IQ1_M) {
            // This backend's exact IQ1_M decoder folds the per-eight offset into
            // signed integers 8*c-7 or 8*c-9, and divides each half's scale by 8.
            v[i] = (i < 16 ? s.f[0] : s.f[1]) * float(static_cast<signed char>(byte));
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            v[i] = s.f[0] * float(byte) - s.f[1];
        } else {
            const float c = float(static_cast<signed char>(byte));
            if constexpr (type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
                          type == GGML_TYPE_Q6_K) {
                v[i] = (i < 16 ? s.f[0] : s.f[1]) * c;
            } else {
                v[i] = s.f[0] * c;
            }
        }
    }
}

// Slice `at` of a [rows][k] GGUF matrix (row-major over the rows' 32-value slices) as 32 floats,
// its row and its first value's column; false past the last row.
template <ggml_type type>
__device__ __forceinline__ bool
decode_slice(const std::uint8_t* weight, std::int64_t row_bytes, int rows, int k, std::int64_t at,
             const std::uint32_t* table, int& row, std::int64_t& first, float (&v)[32]) {
    using D                      = vec::Decoder<type>;
    constexpr int kSlices        = D::kBlockElems / 32;
    const int blocks             = k / D::kBlockElems;
    const int u                  = int(at % kSlices);
    const std::int64_t row_block = at / kSlices;
    const int b                  = int(row_block % blocks);
    row                          = int(row_block / blocks);
    first                        = std::int64_t(b) * D::kBlockElems + 32 * u;
    if (row >= rows) { return false; }
    vec::Slice s;
    D::decode(weight + std::int64_t(row) * row_bytes + std::int64_t(b) * D::kBlockBytes, u, table,
              s);
    slice_values<type>(s, v);
    return true;
}

// The decoder's grid table in shared memory (every thread of the block calls this first).
template <ggml_type type>
__device__ __forceinline__ const std::uint32_t* stage_table() {
    using D = vec::Decoder<type>;
    __shared__ std::uint32_t table[D::kTableWords > 0 ? D::kTableWords : 1];
    if constexpr (D::kTableWords > 0) {
        for (int i = threadIdx.x; i < D::kTableWords; i += blockDim.x) { table[i] = D::table()[i]; }
        __syncthreads();
    }
    return table;
}

template <ggml_type type>
__launch_bounds__(kImageThreads) __global__ void amax_kernel(AmaxArgs p) {
    const std::uint32_t* table = stage_table<type>();
    const std::int64_t at      = std::int64_t(blockIdx.x) * kImageThreads + threadIdx.x;
    float v[32];
    int row            = 0;
    std::int64_t first = 0;
    float m            = 0.0f;
    if (decode_slice<type>(p.weight, p.row_bytes, p.rows, p.k, at, table, row, first, v)) {
#pragma unroll
        for (int i = 0; i < 32; ++i) { m = fmaxf(m, fabsf(v[i])); }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, offset));
    }
    if ((threadIdx.x & 31) == 0) { atomicMax(p.amax, __float_as_uint(m)); }
}

// How the NVFP4 image pass takes each group's scale: Search runs fp4_encode16's candidate search,
// Pick encodes the candidate the choice table names (Fp4ImageArgs::choices), Choices runs the
// search and writes only the table.
enum Fp4ImageMode : int { kFp4Search, kFp4Pick, kFp4Choices };

// A block covers 256 slices, whose choices are its 128 table bytes: eight 16-byte words, which
// Pick loads before the decode (the table is mapped host memory; the bus latency then overlaps the
// decode) and Choices stores after the search.
template <ggml_type type, int Mode>
__launch_bounds__(kImageThreads) __global__
    void image_fp4_kernel(Fp4ImageArgs p, std::uint8_t* table_out) {
#if defined(NINFER_SM120_FP8)
    constexpr int kWords = kImageThreads / 32;
    __shared__ uint4 block_choices[kWords];
    uint4 loaded = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (Mode == kFp4Pick) {
        if (threadIdx.x < kWords) {
            loaded = reinterpret_cast<const uint4*>(
                p.choices + std::int64_t(blockIdx.x) * (kImageThreads / 2))[threadIdx.x];
        }
    }
    const std::uint32_t* table = stage_table<type>();
    const std::int64_t at      = std::int64_t(blockIdx.x) * kImageThreads + threadIdx.x;
    if constexpr (Mode != kFp4Choices) {
        if (at == 0) {
            p.alpha[0] = 1.0f / (p.global * lt_fp4_global(__uint_as_float(*p.x_amax)));
            p.alpha[1] = 0.0f;
            p.alpha[2] = 1.0f;
        }
    }
    float v[32];
    int row            = 0;
    std::int64_t first = 0;
    const bool live =
        decode_slice<type>(p.weight, p.row_bytes, p.rows, p.k, at, table, row, first, v);
    if constexpr (Mode == kFp4Pick) {
        if (threadIdx.x < kWords) { block_choices[threadIdx.x] = loaded; }
        __syncthreads();
    }
    unsigned nibble = 0;
    if (live) {
#    pragma unroll
        for (int i = 0; i < 32; ++i) { v[i] *= p.global; }
        uint2 c0, c1;
        unsigned short s0, s1;
        if constexpr (Mode == kFp4Pick) {
            nibble =
                (unsigned(reinterpret_cast<const std::uint8_t*>(block_choices)[threadIdx.x / 2]) >>
                 (4 * (threadIdx.x % 2))) &
                0xFu;
            s0 = fp4_encode16_pick(v, nibble & 3u, c0);
            s1 = fp4_encode16_pick(v + 16, nibble >> 2, c1);
        } else {
            unsigned w0 = 0, w1 = 0;
            s0     = fp4_encode16(v, c0, Mode == kFp4Choices ? &w0 : nullptr);
            s1     = fp4_encode16(v + 16, c1, Mode == kFp4Choices ? &w1 : nullptr);
            nibble = w0 | (w1 << 2);
        }
        if constexpr (Mode != kFp4Choices) {
            *reinterpret_cast<uint4*>(p.image + std::int64_t(row) * (p.k / 2) + first / 2) =
                make_uint4(c0.x, c0.y, c1.x, c1.y);
            *reinterpret_cast<unsigned short*>(p.scales +
                                               lt_scale_offset(row, int(first / 16), p.k / 16)) =
                static_cast<unsigned short>((s0 & 0xFFu) | ((s1 & 0xFFu) << 8));
        }
    }
    if constexpr (Mode == kFp4Choices) {
        // A slice past the rows writes 0.
        const unsigned next = __shfl_down_sync(0xFFFFFFFFu, nibble, 1);
        if (threadIdx.x % 2 == 0) {
            reinterpret_cast<std::uint8_t*>(block_choices)[threadIdx.x / 2] =
                static_cast<std::uint8_t>(nibble | (next << 4));
        }
        __syncthreads();
        if (threadIdx.x < kWords) {
            reinterpret_cast<uint4*>(table_out +
                                     std::int64_t(blockIdx.x) * (kImageThreads / 2))[threadIdx.x] =
                block_choices[threadIdx.x];
        }
    }
#else
    __trap(); // a 120a build only
#endif
}

template <ggml_type type>
void image_fp4_launch(const Fp4ImageArgs& args, cudaStream_t stream) {
#if defined(NINFER_SM120_FP8)
    const std::int64_t slices = std::int64_t(args.rows) * (args.k / 32);
    const auto grid           = static_cast<unsigned>((slices + kImageThreads - 1) / kImageThreads);
    if (args.choices != nullptr) {
        image_fp4_kernel<type, kFp4Pick><<<grid, kImageThreads, 0, stream>>>(args, nullptr);
    } else {
        image_fp4_kernel<type, kFp4Search><<<grid, kImageThreads, 0, stream>>>(args, nullptr);
    }
    check(cudaGetLastError(), "NVFP4 image launch");
#else
    (void)args;
    (void)stream;
    throw std::invalid_argument("gguf NVFP4 image: this build has no NVFP4 form");
#endif
}

template <ggml_type type>
void fp4_choices_launch(const Fp4ImageArgs& args, std::uint8_t* table, cudaStream_t stream) {
#if defined(NINFER_SM120_FP8)
    const std::int64_t slices = std::int64_t(args.rows) * (args.k / 32);
    const auto grid           = static_cast<unsigned>((slices + kImageThreads - 1) / kImageThreads);
    image_fp4_kernel<type, kFp4Choices><<<grid, kImageThreads, 0, stream>>>(args, table);
    check(cudaGetLastError(), "NVFP4 choice table launch");
#else
    (void)args;
    (void)table;
    (void)stream;
    throw std::invalid_argument("gguf NVFP4 choice table: this build has no NVFP4 form");
#endif
}

template <ggml_type type>
void amax_launch(const AmaxArgs& args, cudaStream_t stream) {
    const std::int64_t slices = std::int64_t(args.rows) * (args.k / 32);
    const auto grid           = static_cast<unsigned>((slices + kImageThreads - 1) / kImageThreads);
    amax_kernel<type><<<grid, kImageThreads, 0, stream>>>(args);
    check(cudaGetLastError(), "GGUF amax launch");
}

#if defined(NINFER_SM120_FP8)
// x BF16 [columns][k] (input columns gathered when given) -> lt_fp4_encode_group's activation, a
// thread a group of 16 values; max |x| over all groups goes to the zeroed slot.
// lt_fp4_scale_kernel then takes the scales to the global.
__launch_bounds__(kFp4EncodeThreads) __global__
    void lt_fp4_encode_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::int32_t* __restrict__ input_columns,
                              std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                              std::int8_t* __restrict__ shifts, int k, int columns,
                              unsigned* __restrict__ slot) {
    const int groups     = k / 16;
    const std::int64_t i = blockIdx.x * std::int64_t(kFp4EncodeThreads) + threadIdx.x;
    float amax           = 0.0f;
    if (i < std::int64_t(columns) * groups) {
        const int column = int(i / groups);
        const int group  = int(i - std::int64_t(column) * groups);
        float v[16];
        lt_fp4_load16(x, input_columns, k, column, group, v);
#    pragma unroll
        for (int j = 0; j < 16; ++j) { amax = fmaxf(amax, fabsf(v[j])); }
        lt_fp4_encode_group(v, amax, codes, scales, shifts, k, column, group);
    }
    lt_fp4_block_max(amax, slot);
}

// lt_fp4_encode_kernel's activation at its global g = 2^G (lt_fp4_global of the slot), a thread
// four scale bytes: the four groups of one column in a 128x4 scale tile, one aligned word of scales
// and one of shifts. fp4_encode16 is invariant under power-of-two scaling while every candidate
// scale stays a normal, unsaturated E4M3 value at both powers: a group at 2^n has its candidates in
// [0x5B, 0x69] (max |x| 2^n in [128, 256)), which moved by m = G - n octaves stay in [0x0B, 0x79]
// for m in [-10, 2], so its code moves by m octaves and its e2m1 codes stand. Any other group,
// among them the one holding max |x| (m 3 or 4), is encoded here from x g. Zero scales for the
// padding of the last 128-column tile and of the last 4-group tile.
__global__ void lt_fp4_scale_kernel(const __nv_bfloat16* __restrict__ x,
                                    const std::int32_t* __restrict__ input_columns,
                                    std::uint8_t* __restrict__ codes,
                                    std::uint8_t* __restrict__ scales,
                                    const std::int8_t* __restrict__ shifts, int k, int columns,
                                    std::int64_t scale_bytes, const unsigned* __restrict__ slot) {
    const std::int64_t at = 4 * (blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x);
    if (at >= scale_bytes) { return; }
    // The inverse of lt_scale_offset; the word's bytes are groups group0 .. group0 + 3.
    const int groups        = k / 16;
    const int tile_groups   = (groups + 3) / 4;
    const std::int64_t tile = at / 512;
    const int within        = int(at % 512);
    const int column        = int(tile / tile_groups) * 128 + (within % 16) / 4 * 32 + within / 16;
    const int group0        = int(tile % tile_groups) * 4;
    auto* word              = reinterpret_cast<unsigned*>(scales + at);
    if (column >= columns) {
        *word = 0u;
        return;
    }
    const unsigned scale4 = *word;
    const unsigned shift4 = *reinterpret_cast<const unsigned*>(shifts + at);
    const float global    = lt_fp4_global(__uint_as_float(*slot));
    const int power       = int((__float_as_uint(global) >> 23) & 0xFFu) - 127;
    unsigned moved        = 0u;
    unsigned reencode     = 0u; // bit b: group group0 + b is encoded from x
#    pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int scale = int((scale4 >> (8 * b)) & 0xFFu);
        const int shift = int(static_cast<std::int8_t>((shift4 >> (8 * b)) & 0xFFu));
        if (group0 + b >= groups || (scale == 0 && shift == 0)) { continue; } // zero at any global
        const int move = power - shift;
        if (shift != kFp4Reencode && move >= -10 && move <= 2) {
            moved |= unsigned(scale + 8 * move) << (8 * b);
        } else {
            reencode |= 1u << b;
        }
    }
#    pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        if ((reencode >> b & 1u) == 0u) { continue; }
        float v[16];
        lt_fp4_load16(x, input_columns, k, column, group0 + b, v);
#    pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] *= global; }
        uint2 c;
        const unsigned short s = fp4_encode16(v, c);
        *reinterpret_cast<uint2*>(codes + std::int64_t(column) * (k / 2) + 8 * (group0 + b)) = c;
        moved |= unsigned(s & 0xFFu) << (8 * b);
    }
    *word = moved;
}
#endif

// out[c, r] = act(plane[c, r]) * plane[c, up + r] for a gated two-pass slab: its BF16 products,
// gate rows from 0 and up rows from `up`, columns `ld` apart. A thread takes eight rows, in 16-byte
// accesses where all eight lie in the slab: the plane, `ld`, `up`, out and its column stride keep
// every group of eight rows aligned.
__global__ void lt_gate_kernel(const __nv_bfloat16* __restrict__ plane, std::int64_t ld, int up,
                               int rows, __nv_bfloat16* __restrict__ out,
                               std::int64_t out_column_stride, int activation) {
    const int row0   = 8 * (blockIdx.x * blockDim.x + threadIdx.x);
    const int column = blockIdx.y;
    if (row0 >= rows) { return; }
    const __nv_bfloat16* c = plane + column * ld;
    __nv_bfloat16* o       = out + column * out_column_stride;
    const auto product     = [&](__nv_bfloat16 gate, __nv_bfloat16 value) {
        return __float2bfloat16(vec_gate(__bfloat162float(gate), activation) *
                                    __bfloat162float(value));
    };
    if (row0 + 8 <= rows) {
        const uint4 gate  = *reinterpret_cast<const uint4*>(c + row0);
        const uint4 value = *reinterpret_cast<const uint4*>(c + up + row0);
        const auto* g     = reinterpret_cast<const __nv_bfloat16*>(&gate);
        const auto* v     = reinterpret_cast<const __nv_bfloat16*>(&value);
        uint4 result;
        auto* r = reinterpret_cast<__nv_bfloat16*>(&result);
#pragma unroll
        for (int j = 0; j < 8; ++j) { r[j] = product(g[j], v[j]); }
        *reinterpret_cast<uint4*>(o + row0) = result;
        return;
    }
    for (int row = row0; row < rows; ++row) { o[row] = product(c[row], c[up + row]); }
}

#if defined(NINFER_SM120_FP8)
// lt_gate_kernel's products, a thread sixteen rows, for a pass whose rows start at row `first` of
// out, the BF16 [columns][k] input of the next product: they go to out and, encoded from their
// BF16 values, to that input's NVFP4 activation in lt_fp4_encode_kernel's form (codes, scales and
// shifts at their places, max |product| to the slot). `rows` and `first` are whole groups.
__launch_bounds__(kFp4EncodeThreads) __global__
    void lt_gate_fp4_kernel(const __nv_bfloat16* __restrict__ plane, std::int64_t ld, int up,
                            int rows, int columns, int first, int k,
                            __nv_bfloat16* __restrict__ out, int activation,
                            std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales,
                            std::int8_t* __restrict__ shifts, unsigned* __restrict__ slot) {
    const int pass_groups = rows / 16;
    const std::int64_t i  = blockIdx.x * std::int64_t(kFp4EncodeThreads) + threadIdx.x;
    float amax            = 0.0f;
    if (i < std::int64_t(columns) * pass_groups) {
        const int column       = int(i / pass_groups);
        const int group        = int(i - std::int64_t(column) * pass_groups);
        const __nv_bfloat16* c = plane + column * ld + 16 * group;
        const uint4 gate[2]    = {reinterpret_cast<const uint4*>(c)[0],
                                  reinterpret_cast<const uint4*>(c)[1]};
        const uint4 value[2]   = {reinterpret_cast<const uint4*>(c + up)[0],
                                  reinterpret_cast<const uint4*>(c + up)[1]};
        const auto* g          = reinterpret_cast<const __nv_bfloat16*>(gate);
        const auto* u          = reinterpret_cast<const __nv_bfloat16*>(value);
        uint4 result[2];
        auto* r = reinterpret_cast<__nv_bfloat16*>(result);
        float v[16];
#    pragma unroll
        for (int j = 0; j < 16; ++j) {
            r[j] = __float2bfloat16(vec_gate(__bfloat162float(g[j]), activation) *
                                    __bfloat162float(u[j]));
            v[j] = __bfloat162float(r[j]);
            amax = fmaxf(amax, fabsf(v[j]));
        }
        // Evict-first: only lt_fp4_scale_kernel's rare re-encodes read the products back.
        auto* o = reinterpret_cast<uint4*>(out + std::int64_t(column) * k + first + 16 * group);
        __stcs(o, result[0]);
        __stcs(o + 1, result[1]);
        lt_fp4_encode_group(v, amax, codes, scales, shifts, k, column, first / 16 + group);
    }
    lt_fp4_block_max(amax, slot);
}
#endif

constexpr std::size_t kLtAlign = 256;

// Bytes of an image or activation row of k values, and its scale groups.
std::size_t lt_row_bytes(int k, LtForm form) {
    return form == LtForm::Nvfp4 ? std::size_t(k) / 2 : std::size_t(k);
}

int lt_groups(int k, LtForm form) { return form == LtForm::Nvfp4 ? k / 16 : k / 32; }

// Nvfp4: the slot after an activation's scales (its max |x| as FP32 bits) and after a pass's
// ({alpha, 0, 1} of its gate or only half, then the up half's).
constexpr std::size_t kLtFp4Slot = 256;

std::size_t lt_round(std::size_t bytes) { return (bytes + kLtAlign - 1) / kLtAlign * kLtAlign; }

// Scale bytes of `rows` rows of `groups` groups: whole 128-row x 4-group tiles.
std::size_t lt_scale_bytes(int rows, int groups) {
    return std::size_t((rows + 127) / 128) * 128 * std::size_t((groups + 3) / 4) * 4;
}

// Rows per pass of a product of `rows` rows over `columns` columns, at most `most`: the GEMM
// (cuBLASLt's 128 x 128-tile block-scaled kernel, one CTA per SM) takes ceil(tiles / SMs) waves, so
// the pass is the multiple of 128 that runs the product in the fewest waves, weighed against the
// passes' own cost (an image launch and a GEMM ramp each, about 1024 / k of a wave), the largest on
// a tie. `stacked`: a pass is one GEMM over its gate and up rows. On the RTX 5060 Ti (36 SMs) at
// 1152 columns, 5120 rows of K = 6144 take 1536-row passes (3 + 3 + 3 + 1 waves) instead of
// 1792-row ones (4 + 4 + 3), 5.5% faster.
int lt_wave_pass(int rows, int columns, int k, int most, bool stacked) {
    const std::int64_t sms          = std::max(1, device_facts().sm_count);
    const std::int64_t column_tiles = (columns + 127) / 128;
    const auto waves                = [&](int count) {
        const std::int64_t row_tiles = (count + 127) / 128 * (stacked ? 2 : 1);
        return (row_tiles * column_tiles + sms - 1) / sms;
    };
    const double pass_cost = 1024.0 / double(std::max(k, 1024));
    int best               = most;
    double best_cost       = 0.0;
    for (int pass = most; pass >= 128; pass -= 128) {
        const int full = rows / pass, rest = rows % pass;
        const int passes = full + (rest != 0 ? 1 : 0);
        const double cost =
            double(full * waves(pass) + (rest != 0 ? waves(rest) : 0)) + pass_cost * passes;
        if (pass == most || cost < best_cost - 1e-9) {
            best      = pass;
            best_cost = cost;
        }
    }
    return best;
}

void check_lt(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("gguf cuBLASLt ") + what + ": status " +
                                 std::to_string(int(status)));
    }
}

cublasLtHandle_t lt_handle() {
    static std::array<cublasLtHandle_t, 16> handles{};
    static std::array<std::once_flag, 16> once;
    int device = 0;
    check(cudaGetDevice(&device), "device");
    if (device < 0 || device >= int(handles.size())) {
        throw std::invalid_argument("gguf: device ordinal out of range");
    }
    // As blas_handle: the first use may be inside a CUDA graph capture.
    std::call_once(once[device], [&] {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        check(cudaThreadExchangeStreamCaptureMode(&mode), "capture mode");
        const cublasStatus_t created = cublasLtCreate(&handles[device]);
        check(cudaThreadExchangeStreamCaptureMode(&mode), "capture mode");
        check_lt(created, "create");
    });
    return handles[device];
}

// D[m, n] (BF16, column-major, columns ld apart) = image[m, k] x activation[n, k]^T, plus D when
// accumulating, FP32 accumulation, no workspace. Mxfp8: e4m3 operands under VEC32_UE8M0 scales;
// Nvfp4 (`fp4_slots` {alpha, 0, 1} on device): e2m1 under VEC16_UE4M3 scales, times alpha.
struct LtKey {
    int device;
    int m;
    int n;
    int k;
    std::int64_t ld;
    bool accumulate;
    bool fp4;
    auto operator<=>(const LtKey&) const = default;
};

struct LtPlan {
    cublasLtMatmulDesc_t op  = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

void lt_gemm(int m, int n, int k, const std::uint8_t* image, const std::uint8_t* image_scales,
             const std::uint8_t* x, const std::uint8_t* x_scales, __nv_bfloat16* out,
             std::int64_t ld, bool accumulate, const float* fp4_slots, cudaStream_t stream) {
    const bool fp4 = fp4_slots != nullptr;
    static std::mutex mutex;
    static std::map<LtKey, LtPlan> plans;
    int device = 0;
    check(cudaGetDevice(&device), "device");
    const cublasLtHandle_t handle = lt_handle();
    const std::lock_guard lock(mutex);
    const auto set_scales = [&](cublasLtMatmulDesc_t op) {
        check_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                &image_scales, sizeof image_scales),
                 "image scales");
        check_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scales,
                                                sizeof x_scales),
                 "activation scales");
    };
    auto [found, inserted] = plans.try_emplace(LtKey{device, m, n, k, ld, accumulate, fp4});
    LtPlan& plan           = found->second;
    if (inserted) {
        try {
            check_lt(cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
            const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
            check_lt(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta,
                                                    sizeof ta),
                     "transa");
            check_lt(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb,
                                                    sizeof tb),
                     "transb");
            const cublasLtMatmulMatrixScale_t mode = fp4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                                         : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            if (fp4) {
                const cublasLtPointerMode_t pointers = CUBLASLT_POINTER_MODE_DEVICE;
                check_lt(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_POINTER_MODE,
                                                        &pointers, sizeof pointers),
                         "pointer mode");
            }
            check_lt(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                                    &mode, sizeof mode),
                     "image scale mode");
            check_lt(cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                                    &mode, sizeof mode),
                     "activation scale mode");
            // The heuristic requires the scale pointers set (it finds no algorithm without them).
            set_scales(plan.op);
            const cudaDataType_t in_type = fp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
            check_lt(cublasLtMatrixLayoutCreate(&plan.a, in_type, k, m, k), "image layout");
            check_lt(cublasLtMatrixLayoutCreate(&plan.b, in_type, k, n, k), "x layout");
            check_lt(cublasLtMatrixLayoutCreate(&plan.d, CUDA_R_16BF, m, n, ld), "out layout");
            cublasLtMatmulPreference_t preference = nullptr;
            check_lt(cublasLtMatmulPreferenceCreate(&preference), "preference");
            const std::size_t workspace = 0;
            const cublasStatus_t set    = cublasLtMatmulPreferenceSetAttribute(
                preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof workspace);
            cublasLtMatmulHeuristicResult_t results[8]{};
            int count = 0;
            const cublasStatus_t heuristic =
                set == CUBLAS_STATUS_SUCCESS
                    ? cublasLtMatmulAlgoGetHeuristic(handle, plan.op, plan.a, plan.b, plan.d,
                                                     plan.d, preference, 8, results, &count)
                    : set;
            cublasLtMatmulPreferenceDestroy(preference);
            check_lt(heuristic, "heuristic");
            if (count == 0) {
                throw std::runtime_error(
                    "gguf cuBLASLt: no block-scaled algorithm for m=" + std::to_string(m) +
                    " n=" + std::to_string(n) + " k=" + std::to_string(k));
            }
            // The candidates share one kernel and differ in split-K and cluster shape. On the RTX
            // 5060 Ti (cuBLASLt 13.1) NVFP4's split-K ones ran at half the rate at K = 17408 or
            // 17408 rows and 3% slower at 2048 x 5120, the cluster shapes alike, and the
            // heuristic can rank split-K first: take the first without it.
            plan.algo = results[0].algo;
            for (int c = 0; c < count; ++c) {
                std::uint32_t splits = 0;
                std::size_t written  = 0;
                if (cublasLtMatmulAlgoConfigGetAttribute(
                        &results[c].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splits, sizeof splits,
                        &written) == CUBLAS_STATUS_SUCCESS &&
                    written == sizeof splits && splits == 1) {
                    plan.algo = results[c].algo;
                    break;
                }
            }
        } catch (...) {
            if (plan.d != nullptr) { cublasLtMatrixLayoutDestroy(plan.d); }
            if (plan.b != nullptr) { cublasLtMatrixLayoutDestroy(plan.b); }
            if (plan.a != nullptr) { cublasLtMatrixLayoutDestroy(plan.a); }
            if (plan.op != nullptr) { cublasLtMatmulDescDestroy(plan.op); }
            plans.erase(found);
            throw;
        }
    } else {
        set_scales(plan.op);
    }
    const float alpha          = 1.0f;
    const float beta           = accumulate ? 1.0f : 0.0f;
    const float* alpha_pointer = fp4 ? fp4_slots : &alpha;
    const float* beta_pointer  = fp4 ? fp4_slots + (accumulate ? 2 : 1) : &beta;
    check_lt(cublasLtMatmul(handle, plan.op, alpha_pointer, image, plan.a, x, plan.b, beta_pointer,
                            out, plan.d, out, plan.d, &plan.algo, nullptr, 0, stream),
             "matmul");
}

// The NVFP4 image of `rows` rows under the weight's global, taking the rows' choice table where
// given; pass slots {alpha, 0, 1} for the activation whose max |x| is at x_amax.
void image_fp4(GgmlType type, const std::uint8_t* weight, std::int64_t row_bytes, int rows, int k,
               float global, const std::uint8_t* choices, std::uint8_t* image, std::uint8_t* scales,
               const unsigned* x_amax, float* slots, cudaStream_t stream) {
    const Fp4ImageArgs args{weight, row_bytes, rows,   k,     image,
                            scales, global,    x_amax, slots, choices};
    switch (type) {
    case GgmlType::IQ3_XXS:
        return image_fp4_launch<GGML_TYPE_IQ3_XXS>(args, stream);
    case GgmlType::IQ3_S:
        return image_fp4_launch<GGML_TYPE_IQ3_S>(args, stream);
    case GgmlType::IQ2_XXS:
        return image_fp4_launch<GGML_TYPE_IQ2_XXS>(args, stream);
    case GgmlType::IQ4_XS:
        return image_fp4_launch<GGML_TYPE_IQ4_XS>(args, stream);
    case GgmlType::IQ2_XS:
        return image_fp4_launch<GGML_TYPE_IQ2_XS>(args, stream);
    case GgmlType::IQ2_S:
        return image_fp4_launch<GGML_TYPE_IQ2_S>(args, stream);
    case GgmlType::Q2_K:
        return image_fp4_launch<GGML_TYPE_Q2_K>(args, stream);
    case GgmlType::Q4_K:
        return image_fp4_launch<GGML_TYPE_Q4_K>(args, stream);
    case GgmlType::IQ1_S:
        return image_fp4_launch<GGML_TYPE_IQ1_S>(args, stream);
    case GgmlType::IQ1_M:
        return image_fp4_launch<GGML_TYPE_IQ1_M>(args, stream);
    case GgmlType::Q6_K:
        return image_fp4_launch<GGML_TYPE_Q6_K>(args, stream);
    default:
        break;
    }
    throw std::invalid_argument("gguf NVFP4 image: no NVFP4 form for this block type");
}

bool has_fp4_image(GgmlType type) {
    switch (type) {
    case GgmlType::IQ3_XXS:
    case GgmlType::IQ3_S:
    case GgmlType::IQ2_XXS:
    case GgmlType::IQ4_XS:
    case GgmlType::IQ2_XS:
    case GgmlType::IQ2_S:
    case GgmlType::Q2_K:
    case GgmlType::Q4_K:
    case GgmlType::IQ1_S:
    case GgmlType::IQ1_M:
    case GgmlType::Q6_K:
        return true;
    default:
        return false;
    }
}


} // namespace
} // namespace detail

bool has_lt_product(GgmlType type, int k, LtForm form) {
#if !defined(NINFER_SM120_FP8)
    return false;
#endif
    (void)form;
    const detail::DeviceFacts& facts = detail::device_facts();
    if (!detail::has_fp4_image(type) || facts.cc < 1200 || facts.cc >= 1300 || k <= 0 ||
        k % 256 != 0 || std::size_t(k) * sizeof(__nv_bfloat16) > facts.shared_per_block_optin) {
        return false;
    }
    static const bool block_scaled = cublasLtGetVersion() >= 120800;
    return block_scaled;
}

bool lt_takes_output(const VectorOutput& out) {
    return out.bf16 != nullptr && out.f32 == nullptr && out.epilogue != Epilogue::GateProduct &&
           reinterpret_cast<std::uintptr_t>(out.bf16) % 16 == 0 && out.column_stride % 8 == 0;
}

std::size_t lt_activation_scales_offset(int k, int columns, LtForm form) {
    return detail::lt_round(detail::lt_row_bytes(k, form) * columns);
}

std::size_t lt_activation_bytes(int k, int columns, LtForm form) {
    const std::size_t scales =
        detail::lt_round(detail::lt_scale_bytes(columns, detail::lt_groups(k, form)));
    return lt_activation_scales_offset(k, columns, form) + scales +
           (form == LtForm::Nvfp4 ? detail::kLtFp4Slot + scales : 0);
}

namespace {
// An Nvfp4 activation's max |x| slot.
const unsigned* lt_fp4_activation_slot(const void* activation, int k, int columns) {
    return reinterpret_cast<const unsigned*>(
        static_cast<const std::uint8_t*>(activation) +
        lt_activation_scales_offset(k, columns, LtForm::Nvfp4) +
        detail::lt_round(detail::lt_scale_bytes(columns, detail::lt_groups(k, LtForm::Nvfp4))));
}

#if defined(NINFER_SM120_FP8)
LtFp4Parts fp4_parts(void* activation, int k, int columns) {
    auto* base = static_cast<std::uint8_t*>(activation);
    auto* slot = const_cast<unsigned*>(lt_fp4_activation_slot(activation, k, columns));
    return {base, base + lt_activation_scales_offset(k, columns, LtForm::Nvfp4),
            reinterpret_cast<std::int8_t*>(slot) + detail::kLtFp4Slot, slot};
}

// The scale pass after the encode of x [columns][k] into `parts` (see lt_fp4_scale_kernel).
void fp4_scale_pass(const __nv_bfloat16* x, const std::int32_t* input_columns,
                    const LtFp4Parts& parts, int k, int columns, cudaStream_t stream) {
    const auto scale_bytes = std::int64_t(detail::lt_scale_bytes(columns, k / 16));
    detail::lt_fp4_scale_kernel<<<int((scale_bytes / 4 + 255) / 256), 256, 0, stream>>>(
        x, input_columns, parts.codes, parts.scales, parts.shifts, k, columns, scale_bytes,
        parts.slot);
}
#endif
} // namespace

void quantize_lt_activation(const __nv_bfloat16* x, int k, int columns,
                            const std::int32_t* input_columns, LtForm form, void* out,
                            cudaStream_t stream) {
    if (k <= 0 || k % 256 != 0 || columns <= 0) {
        throw std::invalid_argument("gguf two-pass activation: K must be whole 256-value steps");
    }
#if defined(NINFER_SM120_FP8)
    auto* base = static_cast<std::uint8_t*>(out);
    if (form == LtForm::Nvfp4) {
        // One pass encodes every group at its own power of two and finds max |x|; the scale pass
        // then takes the scales to the global (see lt_fp4_scale_kernel).
        const LtFp4Parts parts = fp4_parts(out, k, columns);
        detail::check(cudaMemsetAsync(parts.slot, 0, sizeof(unsigned), stream), "NVFP4 amax reset");
        const std::int64_t total = std::int64_t(columns) * (k / 16);
        const auto blocks =
            int((total + detail::kFp4EncodeThreads - 1) / detail::kFp4EncodeThreads);
        detail::lt_fp4_encode_kernel<<<blocks, detail::kFp4EncodeThreads, 0, stream>>>(
            x, input_columns, parts.codes, parts.scales, parts.shifts, k, columns, parts.slot);
        fp4_scale_pass(x, input_columns, parts, k, columns, stream);
        detail::check(cudaGetLastError(), "NVFP4 activation launch");
        return;
    }
#else
    (void)x;
    (void)input_columns;
    (void)form;
    (void)out;
    (void)stream;
    throw std::invalid_argument("gguf two-pass activation: this build has no block-scaled form");
#endif
}

LtFp4Parts begin_lt_fp4_activation(void* activation, int k, int columns, cudaStream_t stream) {
    if (activation == nullptr || k <= 0 || k % 256 != 0 || columns <= 0) {
        throw std::invalid_argument("gguf NVFP4 activation: K must be whole 256-value steps");
    }
#if defined(NINFER_SM120_FP8)
    const LtFp4Parts parts = fp4_parts(activation, k, columns);
    detail::check(cudaMemsetAsync(parts.slot, 0, sizeof(unsigned), stream), "NVFP4 amax reset");
    return parts;
#else
    (void)stream;
    throw std::invalid_argument("gguf NVFP4 activation: this build has no NVFP4 form");
#endif
}

void finish_lt_fp4_activation(const __nv_bfloat16* x, const std::int32_t* input_columns, int k,
                              int columns, const LtFp4Parts& parts, cudaStream_t stream) {
#if defined(NINFER_SM120_FP8)
    fp4_scale_pass(x, input_columns, parts, k, columns, stream);
    detail::check(cudaGetLastError(), "NVFP4 activation scale pass");
#else
    (void)x;
    (void)input_columns;
    (void)k;
    (void)columns;
    (void)parts;
    (void)stream;
    throw std::invalid_argument("gguf NVFP4 activation: this build has no NVFP4 form");
#endif
}

std::size_t lt_scratch_bytes(int k, int rows, int columns, bool gated, LtForm form) {
    const int image_rows = gated ? 2 * rows : rows;
    std::size_t bytes =
        detail::lt_round(std::size_t(image_rows) * detail::lt_row_bytes(k, form)) +
        detail::lt_round(detail::lt_scale_bytes(image_rows, detail::lt_groups(k, form)));
    if (gated) { bytes += detail::lt_round(std::size_t(image_rows) * columns * 2); }
    if (form == LtForm::Nvfp4) { bytes += detail::kLtFp4Slot; }
    return bytes;
}

namespace {

// The table an Nvfp4 product of weight global `global` reads (Fp4Choices), or null.
const std::uint8_t* product_choices(const Fp4Choices& choices, float global) {
    if (choices.table == nullptr || reinterpret_cast<std::uintptr_t>(choices.table) % 128 != 0 ||
        !(choices.weight_amax > 0.0f) || detail::lt_fp4_global(choices.weight_amax) != global) {
        return nullptr;
    }
    return choices.table;
}

} // namespace

std::size_t fp4_choice_bytes(int rows, int k) {
    const std::size_t bytes = (std::size_t(rows) * std::size_t(k / 32) + 1) / 2;
    return (bytes + 127) / 128 * 128;
}

const std::uint8_t* fp4_choice_rows(const std::uint8_t* table, int first, int k) {
    const std::size_t slices = std::size_t(first) * std::size_t(k / 32);
    return table == nullptr || slices % 2 != 0 ? nullptr : table + slices / 2;
}

void fp4_choices(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                 float weight_amax, std::uint8_t* table, cudaStream_t stream) {
    if (!detail::has_fp4_image(type) || rows <= 0 || k <= 0 || k % 256 != 0 ||
        !(weight_amax > 0.0f) || table == nullptr ||
        reinterpret_cast<std::uintptr_t>(table) % 128 != 0) {
        throw std::invalid_argument("gguf NVFP4 choice table: invalid matrix or table");
    }
    const detail::Fp4ImageArgs args{
        static_cast<const std::uint8_t*>(weight), row_bytes, rows,   k, nullptr, nullptr,
        detail::lt_fp4_global(weight_amax),       nullptr,   nullptr};
    switch (type) {
    case GgmlType::IQ3_XXS:
        return detail::fp4_choices_launch<GGML_TYPE_IQ3_XXS>(args, table, stream);
    case GgmlType::IQ3_S:
        return detail::fp4_choices_launch<GGML_TYPE_IQ3_S>(args, table, stream);
    case GgmlType::IQ2_XXS:
        return detail::fp4_choices_launch<GGML_TYPE_IQ2_XXS>(args, table, stream);
    case GgmlType::IQ4_XS:
        return detail::fp4_choices_launch<GGML_TYPE_IQ4_XS>(args, table, stream);
    case GgmlType::IQ2_XS:
        return detail::fp4_choices_launch<GGML_TYPE_IQ2_XS>(args, table, stream);
    case GgmlType::IQ2_S:
        return detail::fp4_choices_launch<GGML_TYPE_IQ2_S>(args, table, stream);
    case GgmlType::Q2_K:
        return detail::fp4_choices_launch<GGML_TYPE_Q2_K>(args, table, stream);
    case GgmlType::Q4_K:
        return detail::fp4_choices_launch<GGML_TYPE_Q4_K>(args, table, stream);
    case GgmlType::IQ1_S:
        return detail::fp4_choices_launch<GGML_TYPE_IQ1_S>(args, table, stream);
    case GgmlType::IQ1_M:
        return detail::fp4_choices_launch<GGML_TYPE_IQ1_M>(args, table, stream);
    case GgmlType::Q6_K:
        return detail::fp4_choices_launch<GGML_TYPE_Q6_K>(args, table, stream);
    default:
        break;
    }
}

int lt_rows_per_pass(int k, int columns, bool gated, LtForm form, std::size_t scratch_bytes) {
    int rows = 0;
    while (rows < (1 << 20) &&
           lt_scratch_bytes(k, rows + 128, columns, gated, form) <= scratch_bytes) {
        rows += 128;
    }
    return rows;
}

std::size_t lt_planned_scratch_bytes(int k, int rows, int columns, bool gated, LtForm form) {
    // Rows of an MXFP8 slab of kLtImageBytes, in either form (an Nvfp4 slab holds half the bytes).
    const int image_rows = std::max(128, int(kLtImageBytes / std::size_t(k)) / 128 * 128);
    const int pass       = std::min(gated ? std::max(128, image_rows / 256 * 128) : image_rows,
                              (rows + 127) / 128 * 128);
    return lt_scratch_bytes(k, pass, columns, gated, form);
}

void lt_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                LtForm form, float weight_amax, const Fp4Choices& choices, const void* activation,
                int columns, const VectorOutput& out, void* scratch, std::size_t scratch_bytes,
                cudaStream_t stream) {
    const bool fp4 = form == LtForm::Nvfp4;
    if (!lt_takes_output(out) || rows <= 0 || columns <= 0 || !has_lt_product(type, k, form) ||
        (fp4 && !(weight_amax > 0.0f))) {
        throw std::invalid_argument("gguf two-pass product: invalid product");
    }
    const int most = lt_rows_per_pass(k, columns, false, form, scratch_bytes);
    if (most <= 0) { throw std::invalid_argument("gguf two-pass product: scratch too small"); }
    const int pass = detail::lt_wave_pass(rows, columns, k, most, false);
    auto* image    = static_cast<std::uint8_t*>(scratch);
    auto* image_scales =
        image + detail::lt_round(std::size_t(pass) * detail::lt_row_bytes(k, form));
    auto* slots = reinterpret_cast<float*>(
        image_scales + detail::lt_round(detail::lt_scale_bytes(pass, detail::lt_groups(k, form))));
    const auto* x             = static_cast<const std::uint8_t*>(activation);
    const auto* x_scales      = x + lt_activation_scales_offset(k, columns, form);
    const float global        = fp4 ? detail::lt_fp4_global(weight_amax) : 1.0f;
    const std::uint8_t* table = fp4 ? product_choices(choices, global) : nullptr;
    for (int first = 0; first < rows; first += pass) {
        const int count         = std::min(pass, rows - first);
        const auto* rows_weight = static_cast<const std::uint8_t*>(weight) + first * row_bytes;
        if (fp4) {
            detail::image_fp4(type, rows_weight, row_bytes, count, k, global,
                              fp4_choice_rows(table, first, k), image, image_scales,
                              lt_fp4_activation_slot(activation, k, columns), slots, stream);
        }
        detail::lt_gemm(count, columns, k, image, image_scales, x, x_scales, out.bf16 + first,
                        out.column_stride, out.epilogue == Epilogue::Accumulate,
                        fp4 ? slots : nullptr, stream);
    }
}

void lt_gated_product(GgmlType gate_type, const void* gate, std::int64_t gate_row_bytes,
                      GgmlType up_type, const void* up, std::int64_t up_row_bytes, int rows, int k,
                      LtForm form, float weight_amax, const Fp4Choices& gate_choices,
                      const Fp4Choices& up_choices, const void* activation,
                      const void* up_activation, int columns, __nv_bfloat16* out,
                      std::int64_t out_column_stride, GateActivation gate_activation,
                      void* out_activation, void* scratch, std::size_t scratch_bytes,
                      cudaStream_t stream) {
    const bool fp4 = form == LtForm::Nvfp4;
    if (out == nullptr || reinterpret_cast<std::uintptr_t>(out) % 16 != 0 ||
        out_column_stride % 8 != 0 || rows <= 0 || columns <= 0 ||
        !has_lt_product(gate_type, k, form) || !has_lt_product(up_type, k, form) ||
        (fp4 && !(weight_amax > 0.0f)) ||
        (out_activation != nullptr && (!fp4 || out_column_stride != rows || rows % 256 != 0))) {
        throw std::invalid_argument("gguf two-pass gated product: invalid product");
    }
#if defined(NINFER_SM120_FP8)
    LtFp4Parts encoded{};
    if (out_activation != nullptr) {
        encoded = fp4_parts(out_activation, rows, columns);
        detail::check(cudaMemsetAsync(encoded.slot, 0, sizeof(unsigned), stream),
                      "NVFP4 amax reset");
    }
#else
    if (out_activation != nullptr) {
        throw std::invalid_argument("gguf two-pass gated product: this build has no NVFP4 form");
    }
#endif
    const int most = lt_rows_per_pass(k, columns, true, form, scratch_bytes);
    if (most <= 0) {
        throw std::invalid_argument("gguf two-pass gated product: scratch too small");
    }
    const bool stacked = up_activation == nullptr;
    const int pass     = detail::lt_wave_pass(rows, columns, k, most, stacked);
    // A pass of `count` rows: gate rows at image rows [0, count), up rows from `offset` (whole
    // 128-row scale tiles), products in a BF16 plane of 2 * offset rows a column. Nvfp4: gate and
    // up share the pair's global, so over one activation their stacked GEMM takes one alpha.
    const std::size_t row_image = detail::lt_row_bytes(k, form);
    const int groups            = detail::lt_groups(k, form);
    auto* image                 = static_cast<std::uint8_t*>(scratch);
    auto* image_scales          = image + detail::lt_round(std::size_t(2) * pass * row_image);
    auto* plane                 = reinterpret_cast<__nv_bfloat16*>(
        image_scales + detail::lt_round(detail::lt_scale_bytes(2 * pass, groups)));
    auto* gate_slots =
        reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(plane) +
                                 detail::lt_round(std::size_t(2) * pass * columns * 2));
    auto* up_slots                 = gate_slots + 4;
    const auto* x                  = static_cast<const std::uint8_t*>(activation);
    const auto* x_scales           = x + lt_activation_scales_offset(k, columns, form);
    const auto* ux                 = stacked ? x : static_cast<const std::uint8_t*>(up_activation);
    const float global             = fp4 ? detail::lt_fp4_global(weight_amax) : 1.0f;
    const std::uint8_t* gate_table = fp4 ? product_choices(gate_choices, global) : nullptr;
    const std::uint8_t* up_table   = fp4 ? product_choices(up_choices, global) : nullptr;
    for (int first = 0; first < rows; first += pass) {
        const int count         = std::min(pass, rows - first);
        const int offset        = (count + 127) / 128 * 128;
        const auto* gate_weight = static_cast<const std::uint8_t*>(gate) + first * gate_row_bytes;
        const auto* up_weight   = static_cast<const std::uint8_t*>(up) + first * up_row_bytes;
        std::uint8_t* up_image  = image + std::size_t(offset) * row_image;
        std::uint8_t* up_scales = image_scales + detail::lt_scale_bytes(offset, groups);
        if (fp4) {
            detail::image_fp4(gate_type, gate_weight, gate_row_bytes, count, k, global,
                              fp4_choice_rows(gate_table, first, k), image, image_scales,
                              lt_fp4_activation_slot(activation, k, columns), gate_slots, stream);
            detail::image_fp4(up_type, up_weight, up_row_bytes, count, k, global,
                              fp4_choice_rows(up_table, first, k), up_image, up_scales,
                              lt_fp4_activation_slot(ux, k, columns), up_slots, stream);
        }
        if (stacked) {
            detail::lt_gemm(offset + count, columns, k, image, image_scales, x, x_scales, plane,
                            2 * offset, false, fp4 ? gate_slots : nullptr, stream);
        } else {
            detail::lt_gemm(count, columns, k, image, image_scales, x, x_scales, plane, 2 * offset,
                            false, fp4 ? gate_slots : nullptr, stream);
            detail::lt_gemm(count, columns, k, up_image, up_scales, ux,
                            ux + lt_activation_scales_offset(k, columns, form), plane + offset,
                            2 * offset, false, fp4 ? up_slots : nullptr, stream);
        }
        // Passes start at whole 128-row tiles, so out + first keeps out's 16-byte alignment.
#if defined(NINFER_SM120_FP8)
        if (out_activation != nullptr) {
            const std::int64_t total = std::int64_t(columns) * (count / 16);
            detail::lt_gate_fp4_kernel<<<int((total + detail::kFp4EncodeThreads - 1) /
                                             detail::kFp4EncodeThreads),
                                         detail::kFp4EncodeThreads, 0, stream>>>(
                plane, 2 * offset, offset, count, columns, first, rows, out,
                static_cast<int>(gate_activation), encoded.codes, encoded.scales, encoded.shifts,
                encoded.slot);
            detail::check(cudaGetLastError(), "two-pass gate launch");
            continue;
        }
#endif
        detail::lt_gate_kernel<<<dim3((count + 1023) / 1024, columns, 1), 128, 0, stream>>>(
            plane, 2 * offset, offset, count, out + first, out_column_stride,
            static_cast<int>(gate_activation));
        detail::check(cudaGetLastError(), "two-pass gate launch");
    }
#if defined(NINFER_SM120_FP8)
    if (out_activation != nullptr) {
        fp4_scale_pass(out, nullptr, encoded, rows, columns, stream);
        detail::check(cudaGetLastError(), "NVFP4 activation launch");
    }
#endif
}

void matrix_amax(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                 unsigned* amax, cudaStream_t stream) {
    if (!detail::has_fp4_image(type) || rows <= 0 || k <= 0 || k % 256 != 0 || amax == nullptr) {
        throw std::invalid_argument("gguf matrix amax: invalid matrix");
    }
    detail::check(cudaMemsetAsync(amax, 0, sizeof(unsigned), stream), "amax reset");
    const detail::AmaxArgs args{static_cast<const std::uint8_t*>(weight), row_bytes, rows, k, amax};
    switch (type) {
    case GgmlType::IQ3_XXS:
        return detail::amax_launch<GGML_TYPE_IQ3_XXS>(args, stream);
    case GgmlType::IQ3_S:
        return detail::amax_launch<GGML_TYPE_IQ3_S>(args, stream);
    case GgmlType::IQ2_XXS:
        return detail::amax_launch<GGML_TYPE_IQ2_XXS>(args, stream);
    case GgmlType::IQ4_XS:
        return detail::amax_launch<GGML_TYPE_IQ4_XS>(args, stream);
    case GgmlType::IQ2_XS:
        return detail::amax_launch<GGML_TYPE_IQ2_XS>(args, stream);
    case GgmlType::IQ2_S:
        return detail::amax_launch<GGML_TYPE_IQ2_S>(args, stream);
    case GgmlType::Q2_K:
        return detail::amax_launch<GGML_TYPE_Q2_K>(args, stream);
    case GgmlType::Q4_K:
        return detail::amax_launch<GGML_TYPE_Q4_K>(args, stream);
    case GgmlType::IQ1_S:
        return detail::amax_launch<GGML_TYPE_IQ1_S>(args, stream);
    case GgmlType::IQ1_M:
        return detail::amax_launch<GGML_TYPE_IQ1_M>(args, stream);
    case GgmlType::Q6_K:
        return detail::amax_launch<GGML_TYPE_Q6_K>(args, stream);
    default:
        break;
    }
}


} // namespace ninfer::ops::gguf
