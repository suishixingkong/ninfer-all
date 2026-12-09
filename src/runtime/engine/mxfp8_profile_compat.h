#pragma once

#include <string_view>

namespace ninfer::runtime::detail {

// One strictly additive catalog transition. Tests recompute both digests and
// verify that removing only this new namespace reproduces the old catalog.
// A future change to an existing key/candidate must not inherit this exception.
inline constexpr std::string_view kBeforeMxfp8Catalog = "bf76da3e0a4a647c";
inline constexpr std::string_view kWithMxfp8Catalog = "fd1b5dd8822c63cd";
inline constexpr std::string_view kMxfp8ProfilePrefix = "gguf_prefill_mxfp8/";

[[nodiscard]] inline bool additive_mxfp8_catalog(std::string_view current,
                                                 std::string_view stored) {
    return current == kWithMxfp8Catalog && stored == kBeforeMxfp8Catalog;
}

} // namespace ninfer::runtime::detail
