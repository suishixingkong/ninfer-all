// Dependency-free checks for the Windows host-expert pin cap selection
// (src/runtime/engine/host_expert_pinning.h).

#include "runtime/engine/host_expert_pinning.h"

#include <cstdint>
#include <cstdio>
#include <optional>

namespace {

int failures = 0;

void expect(std::optional<std::uint64_t> actual, std::optional<std::uint64_t> expected,
            const char* label) {
    if (actual != expected) {
        std::fprintf(stderr, "%s: mismatch\n", label);
        ++failures;
    }
}

} // namespace

int main() {
    using ninfer::runtime::host_expert_pin_cap;
    using ninfer::runtime::kHostExpertHeadroomWithoutRetentionBytes;

    const std::uint64_t gib = 1ULL << 30;
    expect(host_expert_pin_cap(std::nullopt, std::uint64_t{0}), std::nullopt,
           "no platform pin capacity leaves the default policy alone");
    expect(host_expert_pin_cap(std::optional<std::uint64_t>(16 * gib), std::nullopt), std::nullopt,
           "unknown retention keeps the four-GiB materializer reserve");
    expect(host_expert_pin_cap(std::optional<std::uint64_t>(16 * gib), std::uint64_t{0}),
           std::optional<std::uint64_t>(16 * gib - kHostExpertHeadroomWithoutRetentionBytes),
           "no later pins subtract only the one-GiB safety reserve");
    expect(host_expert_pin_cap(std::optional<std::uint64_t>(16 * gib), gib / 2),
           std::optional<std::uint64_t>(16 * gib - kHostExpertHeadroomWithoutRetentionBytes),
           "a half-GiB retention budget fits inside the one-GiB floor");
    expect(host_expert_pin_cap(std::optional<std::uint64_t>(16 * gib), 2 * gib),
           std::optional<std::uint64_t>(16 * gib - 2 * gib -
                                        ninfer::runtime::kHostExpertRetentionSafetyBytes),
           "a two-GiB retention budget plus safety is reserved");
    expect(host_expert_pin_cap(std::optional<std::uint64_t>(16 * gib), 8 * gib),
           std::optional<std::uint64_t>(
               16 * gib - ninfer::runtime::kHostExpertRetentionHeadroomLimitBytes),
           "large retention budgets stay at the four-GiB reserve");
    expect(host_expert_pin_cap(std::optional<std::uint64_t>(gib), std::uint64_t{0}),
           std::optional<std::uint64_t>(0),
           "a segment at the safety reserve leaves a zero cap");
    expect(host_expert_pin_cap(std::optional<std::uint64_t>(gib / 2), std::uint64_t{0}),
           std::optional<std::uint64_t>(0),
           "a smaller segment does not underflow the cap");

    if (failures == 0) { std::printf("OK host_expert_pinning: all checks passed\n"); }
    return failures == 0 ? 0 : 1;
}
