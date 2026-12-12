#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#    define NINFER_KV_WINDOW_HD __host__ __device__
#else
#    define NINFER_KV_WINDOW_HD
#endif

namespace ninfer {

// An inclusive range of absolute pages; `last < first` is empty.
struct KvPageRange {
    std::int32_t first = 0;
    std::int32_t last  = -1;

    [[nodiscard]] bool empty() const noexcept { return last < first; }
    [[nodiscard]] std::int32_t count() const noexcept { return empty() ? 0 : last - first + 1; }
};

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
    // Until the pool overflows the mapping is the identity and the gate is the prefix of the rows
    // below `own` -- the rows above it are the ones no call has written yet. Afterwards every row
    // holds a block, so a query reads all but the arc its chunk wrote ahead of it.
    //
    // This is the gate a windowed selection applies: without it a query would score -- and the
    // attention would then read -- positions its chunk wrote after it.
    //
    // The absolute pages a call that writes `count` positions from `first_position` takes out of
    // the ring: a ring slot is reused when the call writes the first position of the page landing
    // in it, and the page it held was the one a ring earlier. A page entered by an earlier call
    // was that call's to take out, so the range starts at the first page this call enters; the
    // kept prefix never leaves, which bounds it below.
    //
    // `last < first` is an empty range (a call that fills no whole page, or one inside the prefix).
    [[nodiscard]] KvPageRange evicted_pages(std::int32_t first_position, std::int32_t count,
                                            std::int32_t page_tokens) const noexcept {
        KvPageRange range{};
        if (ring_pages() <= 0 || count <= 0 || page_tokens <= 0) { return range; }
        const std::int32_t entered_first = (first_position + page_tokens - 1) / page_tokens;
        const std::int32_t entered_last  = (first_position + count - 1) / page_tokens;
        const std::int32_t evicted_first = entered_first - ring_pages();
        range.first = evicted_first > sink_pages ? evicted_first : sink_pages;
        range.last  = entered_last - ring_pages();
        if (range.last < range.first) { range.last = range.first - 1; }
        return range;
    }

    [[nodiscard]] NINFER_KV_WINDOW_HD bool readable(std::int32_t physical, std::int32_t own,
                                                    std::int32_t written,
                                                    std::int32_t blocks_per_page) const noexcept {
        // A kept prefix block stays where it is and never wraps.
        if (physical < sink_pages * blocks_per_page) { return physical < own; }
        const std::int32_t ring = ring_pages() * blocks_per_page;
        // Identity-mapped until the pool first overflows: a row is its own block, so the rows above
        // `own` are unwritten (or the call's own rows ahead of this query) and stay hidden.
        if (ring <= 0 || written <= capacity_pages * blocks_per_page) { return physical < own; }
        const std::int32_t ahead = written - own;
        if (ahead <= 0) { return true; }
        std::int32_t distance = (physical - block(own, blocks_per_page)) % ring;
        if (distance < 0) { distance += ring; }
        return distance >= ahead;
    }
};

/**
 * The host copy of a windowed history's evicted pages (docs/maintainer/qwen4-kvmem.md §12).
 *
 * A window is storage, not a cache: the page a ring slot reuses is gone unless something else keeps
 * it. This is that something -- a host ring of `capacity_pages` pages, one per plane, where the
 * absolute page `p` lands at `slot(p) = p % capacity_pages`. It starts at the kept prefix, which
 * never leaves the window, so only recent pages ever arrive.
 *
 * The archive asks nothing of the page's content: a caller copies the page's bytes out before the
 * append that overwrites it (`KvWindow::evicted_pages` names which) and copies them back when a
 * recall wants the page on the device again. Its ring is at least the window's, so that a page it
 * holds is not overwritten by a page the window still reads.
 */
struct KvArchive {
    std::int32_t capacity_pages = 0; // host pages, a ring over the absolute page number
    // The first page ever given to it: a window's kept prefix never leaves the ring, so it never
    // reaches the archive.
    std::int32_t first_given = 0;

    [[nodiscard]] NINFER_KV_WINDOW_HD bool enabled() const noexcept {
        return capacity_pages > 0;
    }
    // The host page an absolute page is kept at.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t slot(std::int32_t absolute) const noexcept {
        return absolute % capacity_pages;
    }
    // The first absolute page the ring still holds once `boundary` pages have been given to it --
    // `boundary` is the count of the history's pages that left the window (KvWindow::
    // first_recent_page of what has been written), not what has been written: a slot is reused when
    // the page one capacity later *leaves* the window, so the retention is the archive's own last
    // `capacity_pages` pages and not the history's.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t first_held(std::int32_t boundary) const noexcept {
        const std::int32_t first = boundary - capacity_pages;
        return first > first_given ? first : first_given;
    }
    // Whether the page is one the archive kept and has not overwritten: a page that left the
    // window less than `capacity_pages` pages ago.
    [[nodiscard]] NINFER_KV_WINDOW_HD bool holds(std::int32_t absolute,
                                          std::int32_t boundary) const noexcept {
        return enabled() && absolute >= first_held(boundary) && absolute < boundary;
    }
    // The absolute page a slot holds once `boundary` pages have been given to the archive, or -1
    // when the ring holds none for it. The inverse of slot() over what it holds.
    [[nodiscard]] NINFER_KV_WINDOW_HD std::int32_t absolute_page(std::int32_t absolute_slot,
                                             std::int32_t boundary) const noexcept {
        if (!enabled() || absolute_slot < 0 || absolute_slot >= capacity_pages) { return -1; }
        const std::int32_t last = boundary - 1;
        const std::int32_t back = (last - absolute_slot) % capacity_pages;
        const std::int32_t page = last - (back < 0 ? back + capacity_pages : back);
        return page >= first_held(boundary) ? page : -1;
    }
};

// The recall pool's residency across calls (LRFU, the shape of libkvmem's lrfu.hpp): each slot
// holds one archived page, and its utility is the demand the selections have shown -- raised by
// the rank a call named the page at and decayed every call (`lambda`, the utility kept). A page
// that arrives to a full pool takes the least useful slot only when its own demand is higher;
// the caller then rewrites the evicted page's block table entry back to the window's mapping,
// since the slot is about to hold the new page's KV. The slots are the indices the block table
// names past the window's pages, so a page keeps its slot for as long as it is resident.
struct RecallPool {
    std::int32_t slots = 0;
    double lambda      = 0.5; // utility kept per call (libkvmem's lrfu_lambda default)
    std::vector<std::int32_t> page; // slot -> absolute page, -1 empty
    std::vector<double> utility;    // slot -> decayed demand

    RecallPool() = default;
    explicit RecallPool(std::int32_t capacity, double decay = 0.5)
        : slots(capacity > 0 ? capacity : 0),
          lambda(decay),
          page(std::size_t(slots), -1),
          utility(std::size_t(slots), 0.0) {}

    [[nodiscard]] std::int32_t slot_of(std::int32_t absolute) const noexcept {
        for (std::int32_t s = 0; s < slots; ++s) {
            if (page[std::size_t(s)] == absolute) { return s; }
        }
        return -1;
    }
    // Whether every slot holds a page: a full pool's next name can only displace a resident
    // (admit), so a caller that fills free slots may skip the scoring that names pages.
    [[nodiscard]] bool full() const noexcept {
        for (std::int32_t s = 0; s < slots; ++s) {
            if (page[std::size_t(s)] < 0) { return false; }
        }
        return true;
    }
    void raise(std::int32_t slot, double demand) { utility[std::size_t(slot)] += demand; }
    void decay() noexcept {
        for (double& u : utility) { u *= lambda; }
    }
    // The slot `absolute` takes: its own when it is already resident (raised by `demand`), an
    // empty one, or the least useful one when `demand` is higher than what it holds. `evicted` is
    // the page that slot held (-1 for an empty one); a full pool of stronger pages refuses with
    // -1 and `evicted` left at -1.
    std::int32_t admit(std::int32_t absolute, double demand, std::int32_t& evicted) {
        evicted = -1;
        if (slots <= 0) { return -1; }
        if (const std::int32_t own = slot_of(absolute); own >= 0) {
            raise(own, demand);
            return own;
        }
        std::int32_t slot = -1;
        for (std::int32_t s = 0; s < slots; ++s) {
            if (page[std::size_t(s)] < 0) {
                slot = s;
                break;
            }
        }
        if (slot < 0) {
            slot = 0;
            for (std::int32_t s = 1; s < slots; ++s) {
                if (utility[std::size_t(s)] < utility[std::size_t(slot)]) { slot = s; }
            }
            if (demand <= utility[std::size_t(slot)]) { return -1; }
            evicted = page[std::size_t(slot)];
        }
        page[std::size_t(slot)]     = absolute;
        utility[std::size_t(slot)]  = demand;
        return slot;
    }
    void clear() noexcept {
        std::fill(page.begin(), page.end(), -1);
        std::fill(utility.begin(), utility.end(), 0.0);
    }
};

} // namespace ninfer
