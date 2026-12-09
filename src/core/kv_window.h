#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_KV_WINDOW_HD __host__ __device__
#else
#    define NINFER_KV_WINDOW_HD
#endif

namespace ninfer {

/**
 * A windowed history's page mapping (Qwen4-35B-A3B: docs/maintainer/qwen4-kvmem.md §4).
 *
 * The physical storage holds `capacity_pages` 64-token pages and the history it keeps is the pages
 * [0, sink_pages) plus a ring of the last `capacity_pages - sink_pages` ones. The kept prefix stays
 * where it is (`sink_pages` is also the first physical page of the ring); every later absolute page
 * lands on `sink_pages + (absolute - sink_pages) % ring`.
 *
 * A page is identity-mapped until the history first overflows (`used <= capacity_pages`), which is
 * what makes a prompt shorter than the window bitwise identical to an unwindowed run.
 *
 * `page()` is only meaningful for a page the window still holds: `absolute < sink_pages` or
 * `absolute >= first_recent_page(used)`. An older absolute page maps onto a physical page that now
 * holds a newer one, and nothing may read it.
 *
 * The window slides in whole pages, never in part of one: a ring slot is reused only when every
 * position it held has left the window. That is why the visible recent span varies by up to 63
 * positions, and why `first_recent_page` (not a position) is what a selection must clamp to.
 */
struct KvWindow {
    std::int32_t sink_pages     = 0; // the kept prefix, absolute pages [0, sink_pages)
    std::int32_t capacity_pages = 0; // physical pages, ring included

    [[nodiscard]] NINFER_KV_WINDOW_HD bool enabled() const noexcept { return capacity_pages > 0; }
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t ring_pages() const noexcept {
        return capacity_pages - sink_pages;
    }
    // The physical page of an absolute page the window holds.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t page(std::int32_t absolute) const noexcept {
        if (absolute < sink_pages) { return absolute; }
        return sink_pages + (absolute - sink_pages) % ring_pages();
    }
    // The physical page of a 4-token block (16 a page): its page's mapping and its offset.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t block(std::int32_t absolute,
                                                         std::int32_t blocks_per_page) const noexcept {
        const std::int32_t page = absolute / blocks_per_page;
        return this->page(page) * blocks_per_page + absolute % blocks_per_page;
    }
    // The first recent absolute page once `used` pages have been written.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t first_recent_page(std::int32_t used) const noexcept {
        const std::int32_t first = used - ring_pages();
        return first > sink_pages ? first : sink_pages;
    }
    // The first visible absolute block, at `blocks_per_page` blocks a page.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t first_recent_block(
        std::int32_t used_pages, std::int32_t blocks_per_page) const noexcept {
        return first_recent_page(used_pages) * blocks_per_page;
    }
};

} // namespace ninfer
