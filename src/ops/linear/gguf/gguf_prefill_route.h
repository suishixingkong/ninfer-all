#pragma once

#include "core/qtype.h"

// Host-only routing metadata. Keep this out of the CUDA kernel headers: a new
// device measurement must not rebuild the arithmetic implementations.
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace ninfer::ops::gguf::mxfp8 {

enum class PrefillRoute { Q8, Tile, Lt };
enum class PrefillEpilogue { F32, BF16, Add, Silu, Other };
struct PrefillFormat { QType qtype; GgmlType type; std::string_view name; };
inline constexpr std::array<PrefillFormat, 8> kPrefillFormats = {{
    {QType::GGUF_IQ3_XXS, GgmlType::IQ3_XXS, "iq3_xxs"},
    {QType::GGUF_IQ3_S, GgmlType::IQ3_S, "iq3_s"},
    {QType::GGUF_IQ2_XXS, GgmlType::IQ2_XXS, "iq2_xxs"},
    {QType::GGUF_IQ2_XS, GgmlType::IQ2_XS, "iq2_xs"},
    {QType::GGUF_IQ2_S, GgmlType::IQ2_S, "iq2_s"},
    {QType::GGUF_IQ4_XS, GgmlType::IQ4_XS, "iq4_xs"},
    {QType::GGUF_Q2_K, GgmlType::Q2_K, "q2_k"},
    {QType::GGUF_Q4_K, GgmlType::Q4_K, "q4_k"},
}};
struct PrefillShape { std::int32_t n; std::int32_t k; };
inline constexpr std::array<PrefillShape, 10> kPrefillShapes = {{
    {5120,5120}, {5120,6144}, {5120,17408}, {6144,5120}, {17408,5120},
    {4096,5120}, {8192,5120}, {1024,5120}, {10240,5120}, {34816,5120},
}};
inline constexpr std::array<PrefillEpilogue, 4> kPrefillEpilogues = {
    PrefillEpilogue::F32, PrefillEpilogue::BF16, PrefillEpilogue::Add, PrefillEpilogue::Silu};
inline constexpr std::string_view kPrefillRoutePrefix = "gguf_prefill_mxfp8/";

[[nodiscard]] std::string prefill_route_key(GgmlType type, std::int32_t n, std::int32_t k,
                                           PrefillEpilogue epilogue);
[[nodiscard]] PrefillRoute prefill_route(GgmlType type, std::int32_t n, std::int32_t k,
                                        std::int32_t tokens, PrefillEpilogue epilogue);
// Numeric route choices participate in persistent state and prefill-cost bindings.
// Rank order matters; physical CUDA ordinals do not enter the serialized signature.
[[nodiscard]] std::string prefill_profile_signature(std::span<const int> devices);

} // namespace ninfer::ops::gguf::mxfp8
