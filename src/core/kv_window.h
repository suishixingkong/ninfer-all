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
 * holds a newer one, and nothing may read it. `absolute()` is the inverse over that set, which is
 * how a selection that iterates physical pages names the block it picked.
 *
 * The window slides in whole pages, never in part of one: a ring slot is reused only when every
 * position it held has left the window. That is why the visible recent span varies by up to 63
 * positions, and why `first_recent_page` (not a position) is what a selection must clamp to.
 *
 * `capacity_pages` is also allowed to exceed the window by one prompt chunk. A chunk appends all of
 * its positions before it selects, so the chunk's own newest pages take ring slots; the slack keeps
 * every page its queries may still read in place, and `readable()` then hides the rows the chunk
 * filled ahead of each query. What a query reads is `W = capacity - chunk` pages either way.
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
        if (absolute < sink_pages || ring_pages() <= 0) { return absolute; }
        return sink_pages + (absolute - sink_pages) % ring_pages();
    }
    // The absolute page a physical page holds once `used` pages have been written: the inverse of
    // page() over that window. `physical` must be below `used`.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t absolute(std::int32_t physical,
                                                            std::int32_t used) const noexcept {
        if (physical < sink_pages || ring_pages() <= 0) { return physical; }
        const std::int32_t back = (used - 1 - physical) % ring_pages();
        return used - 1 - (back < 0 ? back + ring_pages() : back);
    }
    // The physical page of a 4-token block (16 a page): its page's mapping and its offset.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t block(std::int32_t absolute,
                                                         std::int32_t blocks_per_page) const noexcept {
        const std::int32_t page = absolute / blocks_per_page;
        return this->page(page) * blocks_per_page + absolute % blocks_per_page;
    }
    // The absolute block a physical block holds once `used_pages` pages have been written.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t absolute_block(std::int32_t physical,
                                                                  std::int32_t used_pages,
                                                                  std::int32_t blocks_per_page)
        const noexcept {
        return absolute(physical / blocks_per_page, used_pages) * blocks_per_page +
               physical % blocks_per_page;
    }
    // The first recent absolute page once `used` pages have been written.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t first_recent_page(std::int32_t used) const noexcept {
        if (ring_pages() <= 0) { return used; }
        const std::int32_t first = used - ring_pages();
        return first > sink_pages ? first : sink_pages;
    }
    // The first visible absolute block, at `blocks_per_page` blocks a page.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t first_recent_block(
        std::int32_t used_pages, std::int32_t blocks_per_page) const noexcept {
        return first_recent_page(used_pages) * blocks_per_page;
    }
    // Whether block `physical` holds a block the query whose own blocks number `own` may read, once
    // a call has written its whole chunk up to block `written`. A prompt chunk appends every one of
    // its positions before it selects, so the newest `written - own` blocks sit in ring rows a query
    // before them must not read: they are the blocks ahead of its own position. The chunk's rows are
    // a cyclic run of the ring that starts at own's row (the run is shorter than the ring, since the
    // storage keeps one chunk of slack over the window), so the test is a distance along the ring.
    //
    // This is the gate a windowed selection applies: without it a query would score -- and the
    // attention would then read -- positions its chunk wrote after it.
    [[nodiscard]] NINFER_KV_WINDOW_HD bool readable(std::int32_t physical, std::int32_t own,
                                                    std::int32_t written,
                                                    std::int32_t blocks_per_page) const noexcept {
        // A kept prefix block stays where it is and never wraps.
        if (physical < sink_pages * blocks_per_page) { return physical < own; }
        const std::int32_t ring = ring_pages() * blocks_per_page;
        const std::int32_t ahead = written - own;
        if (ring <= 0 || ahead <= 0) { return physical < own; }
        std::int32_t distance = (physical - block(own, blocks_per_page)) % ring;
        if (distance < 0) { distance += ring; }
        return distance >= ahead;
    }
};

} // namespace ninfer
