#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ninfer {

enum class KvmemReselect : std::uint8_t { Auto, Force, Off };

struct KvmemQuerySpan {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    friend bool operator==(KvmemQuerySpan, KvmemQuerySpan) noexcept = default;
};

// Original token coordinates. Providing a span does not imply Force.
struct KvmemRequestPolicy {
    KvmemReselect reselect = KvmemReselect::Auto;
    std::optional<KvmemQuerySpan> query;
};

inline KvmemReselect parse_kvmem_reselect(std::string_view value) {
    if (value == "auto") return KvmemReselect::Auto;
    if (value == "force") return KvmemReselect::Force;
    if (value == "off") return KvmemReselect::Off;
    throw std::invalid_argument("kvmem.reselect must be auto, force, or off");
}

} // namespace ninfer
