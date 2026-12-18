#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

namespace ninfer::runtime {

// Pinning every routed expert keeps a Windows host-expert model on the staged host path, with
// its CUDA Graphs and CPU share. The artifact materializer otherwise leaves 4 GiB of the WDDM
// shared segment for later pins (context-cache images, vision windows), and that reserve can
// push a large artifact's last experts into its files. That downgrade moves the whole model to
// the disk path and loses the graphs and CPU share. When the later host-pinned budget is known
// and modest, keep that budget plus a small safety margin (at least 1 GiB, and never more than
// the materializer's existing 4 GiB headroom). Unknown retention keeps the materializer policy.
inline constexpr std::uint64_t kHostExpertHeadroomWithoutRetentionBytes = 1ULL << 30;
inline constexpr std::uint64_t kHostExpertRetentionSafetyBytes = 512ULL << 20;
inline constexpr std::uint64_t kHostExpertRetentionHeadroomLimitBytes = 4ULL << 30;

[[nodiscard]] inline std::optional<std::uint64_t>
host_expert_pin_cap(std::optional<std::uint64_t> pinnable_host_bytes,
                    std::optional<std::uint64_t> later_pinned_bytes) noexcept {
    if (!later_pinned_bytes || !pinnable_host_bytes) { return std::nullopt; }
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t requested =
        *later_pinned_bytes > kMax - kHostExpertRetentionSafetyBytes
            ? kMax
            : *later_pinned_bytes + kHostExpertRetentionSafetyBytes;
    const std::uint64_t reserve =
        std::min(kHostExpertRetentionHeadroomLimitBytes,
                 std::max(kHostExpertHeadroomWithoutRetentionBytes, requested));
    return *pinnable_host_bytes > reserve ? *pinnable_host_bytes - reserve : 0;
}

} // namespace ninfer::runtime
