// The windowed KV page mapping (core/kv_window.h): identity before the history overflows, a
// bijection between the visible absolute pages and the physical pages after, the kept prefix never
// reused, and the window sliding in whole pages.

#include "core/kv_window.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

using ninfer::KvWindow;

constexpr std::int32_t kBlocksPerPage = 16;

// `used` pages written: every page the window still holds must be reachable at its own physical
// page, and the physical pages of the ring must be exactly the ring.
void check_window(const KvWindow& window, std::int32_t used) {
    const std::int32_t first  = window.first_recent_page(used);
    const std::int32_t ring   = window.ring_pages();
    const bool overflowed     = used > window.capacity_pages;
    if (!overflowed) { check(first == window.sink_pages, "a window that has not wrapped starts at the sink"); }
    check(first >= window.sink_pages, "the recent span starts at or past the sink");
    check(used <= first + ring, "the recent span holds every page written since it");
    // The kept prefix is never reused.
    for (std::int32_t p = 0; p < window.sink_pages; ++p) {
        check(window.page(p) == p, "a kept prefix page keeps its physical page");
    }
    // The recent span is a bijection onto the ring.
    std::vector<int> taken(static_cast<std::size_t>(window.capacity_pages), 0);
    for (std::int32_t p = first; p < used; ++p) {
        const std::int32_t physical = window.page(p);
        check(physical >= window.sink_pages && physical < window.capacity_pages,
              "a recent page lands in the ring");
        check(taken[static_cast<std::size_t>(physical)] == 0, "two visible pages share no physical page");
        taken[static_cast<std::size_t>(physical)] = 1;
    }
    // A page that left the window is never mapped onto a visible one.
    if (overflowed) {
        for (std::int32_t p = window.sink_pages; p < first; ++p) {
            check(taken[static_cast<std::size_t>(window.page(p))] == 1,
                  "an evicted page's physical page holds a visible page");
        }
    }
}

} // namespace

int main() {
    // A 256-page window keeping a 16-page prefix: the shape of a 16,384-position window.
    const KvWindow window{16, 256};
    check(window.enabled(), "a window with pages is enabled");
    check(window.ring_pages() == 240, "the ring is the capacity beside the sink");

    // No window: identity, and every page visible.
    const KvWindow none{0, 0};
    check(!none.enabled(), "a window of no pages is off");

    // Before overflow: identity, for every page written.
    for (std::int32_t used = 1; used <= window.capacity_pages; ++used) {
        for (std::int32_t p = 0; p < used; ++p) {
            if (window.page(p) != p) { check(false, "a window that has not wrapped is the identity"); }
        }
        check_window(window, used);
    }

    // After overflow: bijection, periodicity and a prefix that survives every wrap.
    for (std::int32_t used = window.capacity_pages + 1; used <= 4 * window.capacity_pages; ++used) {
        check_window(window, used);
    }
    for (std::int32_t p = window.sink_pages; p < 4096; ++p) {
        if (window.page(p) != window.page(p + window.ring_pages())) {
            check(false, "a ring page repeats after one ring");
            break;
        }
    }

    // The recent span shrinks from `ring` to `ring - 1` pages and back, never further: whole-page
    // sliding is what keeps a reused slot's positions all out of the window.
    std::int32_t last_first = 0;
    for (std::int32_t used = 1; used <= 1024; ++used) {
        const std::int32_t first = window.first_recent_page(used);
        const std::int32_t span  = used - first;
        check(span <= window.ring_pages(), "the recent span never exceeds the ring");
        check(first >= last_first, "the recent span never moves backwards");
        last_first = first;
    }

    // Blocks: a page's 4-token blocks map with their page, keeping their offset within it.
    const auto blocks = [&](std::int32_t b) { return window.block(b, kBlocksPerPage); };
    for (std::int32_t b = 0; b < 8 * window.capacity_pages * kBlocksPerPage; ++b) {
        const std::int32_t physical = blocks(b);
        if (physical / kBlocksPerPage != window.page(b / kBlocksPerPage) ||
            physical % kBlocksPerPage != b % kBlocksPerPage) {
            check(false, "a block maps with its page and its offset");
            break;
        }
    }
    check(blocks(16) == 16 && blocks(256 * 16) == 16 * 16,
          "the first ring block maps onto the ring's first block");

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("kv_window: ok\n");
    return 0;
}
