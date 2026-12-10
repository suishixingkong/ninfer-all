// The windowed KV page mapping (core/kv_window.h): identity before the history overflows, a
// bijection between the visible absolute pages and the physical pages after, the kept prefix never
// reused, and the window sliding in whole pages. Then the archive beside it: which pages a call
// takes out of the ring, and whether the bytes a page had when it left come back from the host
// ring unchanged.

#include "core/kv_window.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

using ninfer::KvArchive;
using ninfer::KvPageRange;
using ninfer::KvWindow;
using ninfer::RecallPool;

constexpr std::int32_t kBlocksPerPage = 16;
constexpr std::int32_t kPageTokens    = 64;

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
    // Every absolute page maps inside the storage. The sequence image takes one region per
    // resident page at `page(p) * per_page`, which is bounded only by this.
    for (std::int32_t p = 0; p < used; ++p) {
        check(window.page(p) >= 0 && window.page(p) < window.capacity_pages,
              "a page maps inside the window's storage");
    }
    // A page's blocks sit at its own rows: `block(p * bpp + i)` is the page's first row plus the
    // block's offset. The archive's key copy takes the page's span at `page(p)`, which is the
    // block's row mapping -- the append writes there -- only by this.
    for (std::int32_t p = 0; p < used; ++p) {
        for (std::int32_t i = 0; i < 16; ++i) {
            check(window.block(p * 16 + i, 16) == window.page(p) * 16 + i,
                  "a page's blocks are the rows of its own physical page");
        }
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

// The history as a log: each position's bytes are `byte_of`, and a page's storage holds the 64
// positions it covers, `kPlanes` bytes wide, and their pooled keys -- one `kKeyRow`-byte row per
// 4-position block, `kKeyBlocks` of them. Calls of `chunk` positions write it in order; before a
// call appends, it takes the pages it enters out of the ring into the host archive
// (KvWindow::evicted_pages, KvArchive::slot), the KV span and the keys as the executor's two copies
// are. Afterwards every page the window still holds must be
// in the storage where the mapping says, and every page that left it must come back from the host
// ring byte for byte -- except the ones the host ring itself has wrapped past.
void check_archive(const KvWindow& window, const KvArchive& archive, std::int32_t chunk,
                   std::int32_t positions) {
    constexpr std::int32_t kPlanes     = 4;
    constexpr std::int32_t kPlaneBytes = kPageTokens; // one byte a position a plane
    constexpr std::int32_t kKeyBlocks  = kPageTokens / 4;
    constexpr std::int32_t kKeyRow     = 8;
    constexpr std::int32_t kKvBytes    = kPlanes * kPlaneBytes;
    constexpr std::int32_t kPageBytes  = kKvBytes + kKeyBlocks * kKeyRow;
    const auto byte_of = [](std::int32_t position, std::int32_t plane) {
        return static_cast<std::uint8_t>((position * 7 + plane * 31 + 1) & 0xff);
    };
    const auto key_of = [](std::int32_t block, std::int32_t column) {
        return static_cast<std::uint8_t>((block * 13 + column * 5 + 2) & 0xff);
    };
    const auto page_of = [](std::int32_t position) { return position / kPageTokens; };
    std::vector<std::uint8_t> log(std::size_t(positions) * kPlanes, 0);
    std::vector<std::uint8_t> storage(std::size_t(window.capacity_pages) * kPageBytes, 0xee);
    std::vector<std::uint8_t> host(std::size_t(archive.capacity_pages) * kPageBytes, 0xdd);
    std::int32_t used = 0;
    for (std::int32_t first = 0; first < positions; first += chunk) {
        const std::int32_t count = (positions - first < chunk) ? positions - first : chunk;
        const KvPageRange gone   = window.evicted_pages(first, count, kPageTokens);
        for (std::int32_t page = gone.first; page <= gone.last; ++page) {
            if (page < window.sink_pages) { check(false, "the kept prefix never leaves the ring"); }
            const auto slot = std::size_t(archive.slot(page)) * kPageBytes;
            const auto from = std::size_t(window.page(page)) * kPageBytes;
            std::memcpy(host.data() + slot, storage.data() + from, kKvBytes);
            std::memcpy(host.data() + slot + kKvBytes, storage.data() + from + kKvBytes,
                        kKeyBlocks * kKeyRow);
        }
        for (std::int32_t i = 0; i < count; ++i) {
            const std::int32_t position = first + i;
            for (std::int32_t b = 0; b < kPlanes; ++b) {
                log[std::size_t(position) * kPlanes + b] = byte_of(position, b);
                storage[std::size_t(window.page(page_of(position))) * kPageBytes + b * kPlaneBytes +
                        position % kPageTokens] = byte_of(position, b);
            }
            // The block's key rows, whenever one of its positions is written.
            const std::int32_t block = position / 4;
            for (std::int32_t j = 0; j < kKeyRow; ++j) {
                storage[std::size_t(window.page(page_of(position))) * kPageBytes + kKvBytes +
                        (block % kKeyBlocks) * kKeyRow + j] = key_of(block, j);
            }
        }
        used = (first + count + kPageTokens - 1) / kPageTokens;
    }

    // What the window still holds is where the mapping put it, with the bytes most recently written
    // there: a slot reused by a page the window keeps would show an older page's bytes.
    for (std::int32_t position = 0; position < positions; ++position) {
        const std::int32_t page = page_of(position);
        if (page >= used) { continue; }
        if (page >= window.sink_pages && page < window.first_recent_page(used)) { continue; }
        for (std::int32_t b = 0; b < kPlanes; ++b) {
            const auto kept = storage[std::size_t(window.page(page)) * kPageBytes +
                                      b * kPlaneBytes + position % kPageTokens];
            if (kept != byte_of(position, b)) {
                check(false, "a page the window holds keeps the bytes written to it");
                break;
            }
        }
    }
    // What left it comes back from the host ring unchanged, for as long as the ring holds it: the
    // KV span and the keys both, since a recall needs the keys to find the page at all. What the
    // ring holds is measured against the pages that left the window, not against what has been
    // written: a slot is reused when the page one capacity later leaves.
    const std::int32_t boundary = window.first_recent_page(used);
    std::int32_t checked = 0;
    for (std::int32_t page = window.sink_pages; page < used; ++page) {
        if (page >= boundary) { continue; }
        if (!archive.holds(page, boundary)) { continue; }
        ++checked;
        // The recall finds the page by its slot: the inverse names it back.
        check(archive.absolute_page(archive.slot(page), boundary) == page,
              "a slot names the page the archive holds");
        const auto slot = std::size_t(archive.slot(page)) * kPageBytes;
        for (std::int32_t i = 0; i < kPageTokens; ++i) {
            const std::int32_t position = page * kPageTokens + i;
            if (position >= positions) { break; }
            for (std::int32_t b = 0; b < kPlanes; ++b) {
                const auto back = host[slot + b * kPlaneBytes + i];
                if (back != byte_of(position, b)) {
                    check(false, "a page that left the window comes back from the archive");
                    break;
                }
            }
        }
        for (std::int32_t blk = 0; blk < kKeyBlocks; ++blk) {
            const std::int32_t block = page * kKeyBlocks + blk;
            if (block * 4 >= positions) { break; }
            for (std::int32_t j = 0; j < kKeyRow; ++j) {
                const auto back = host[slot + kKvBytes + blk * kKeyRow + j];
                if (back != key_of(block, j)) {
                    check(false, "a page's pooled keys come back from the archive");
                    break;
                }
            }
        }
    }
    check(checked > 0, "a wrapped history leaves pages the archive keeps");
    // Every evicted page the host ring still covers was checked; the ones past its own wrap are
    // gone, which is the archive's budget and not a mapping error. The expectation is the
    // semantics rather than the function under test: the archive holds its own last
    // `capacity_pages` pages of what left the window.
    const std::int32_t left = boundary - window.sink_pages;
    const std::int32_t expected =
        left < archive.capacity_pages ? left : archive.capacity_pages;
    check(checked == expected, "the archive keeps exactly the pages its ring still covers");
    // A slot past the ring's wrap names no page the archive holds.
    for (std::int32_t s = 0; s < archive.capacity_pages; ++s) {
        const std::int32_t page = archive.absolute_page(s, boundary);
        check(page == -1 || archive.holds(page, boundary),
              "a slot names only pages the archive holds");
    }
}

} // namespace

// The recall pool's residency: pages keep their slots across calls, demand raises a slot's
// utility, every call decays it, and a full pool only gives way to a stronger demand.
void check_pool() {
    RecallPool pool(3, 0.5);
    check(pool.slot_of(10) == -1, "an empty pool holds nothing");
    std::int32_t evicted = -99;
    check(pool.admit(10, 1.0, evicted) == 0 && evicted == -1,
          "the first page takes the first slot, empty");
    check(pool.admit(20, 0.8, evicted) == 1 && evicted == -1, "pages fill the slots in order");
    check(pool.admit(30, 0.6, evicted) == 2 && evicted == -1, "the last slot takes the last page");
    check(pool.admit(10, 0.4, evicted) == 0 && evicted == -1,
          "a resident page keeps its slot and is raised");
    check(pool.admit(40, 0.1, evicted) == -1 && evicted == -1,
          "a full pool refuses a demand below the least useful page");
    check(pool.admit(40, 0.7, evicted) == 2 && evicted == 30,
          "a stronger demand takes the least useful slot, evicting its page");
    check(pool.slot_of(30) == -1 && pool.slot_of(40) == 2, "the slot names the new page");
    // 10: 1.4 (raised twice), 20: 0.8, 40: 0.7. One call later at lambda 0.5: 0.7, 0.4, 0.35.
    pool.decay();
    check(pool.admit(50, 0.5, evicted) == 2 && evicted == 40,
          "after the decay the weakest slot is the one a middling demand replaces");
    check(pool.admit(10, 0.0, evicted) == 0, "a resident page is raised even by a demand of zero");
    // 50: 0.5, 10: 0.7, 20: 0.4. Decay: 0.25, 0.35, 0.2 -- 20 has not been named for two calls
    // and falls below 50, which arrived last call at a lower demand.
    pool.decay();
    check(pool.admit(60, 0.3, evicted) == 1 && evicted == 20,
          "decay lets a freshly named page outrank a stronger one gone stale");
    pool.clear();
    check(pool.slot_of(10) == -1 && pool.slot_of(60) == -1, "a cleared pool holds nothing");
    check(pool.admit(70, 0.1, evicted) == 0 && evicted == -1, "a cleared pool fills from slot 0");
    // A zero-capacity pool refuses everything rather than touching a slot.
    RecallPool empty(0);
    check(empty.admit(1, 1.0, evicted) == -1 && evicted == -1, "a pool of no slots holds nothing");
}

int main() {    // A 256-page window keeping a 16-page prefix: the shape of a 16,384-position window.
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

    // The inverse: every physical page a written page occupies names that page back. This is what
    // a selection that iterates physical rows reports as its block.
    for (std::int32_t used = 1; used <= 4 * window.capacity_pages; ++used) {
        const std::int32_t first = window.first_recent_page(used);
        // Every row an occupied page lands in, over the whole physical range: a row below the
        // written count names the page that holds it.
        for (std::int32_t p = 0; p < window.sink_pages && p < used; ++p) {
            if (window.absolute(window.page(p), used) != p) {
                check(false, "a kept page names itself back");
                break;
            }
        }
        const std::int32_t rows = used < window.capacity_pages ? used : window.capacity_pages;
        for (std::int32_t physical = window.sink_pages; physical < rows; ++physical) {
            const std::int32_t back = window.absolute(physical, used);
            check(back < used && back >= first, "a row's page is visible");
            if (window.page(back) != physical) {
                check(false, "a row names the page that occupies it");
                break;
            }
        }
        // At block granularity: the same, at the block's own offset within its page.
        for (std::int32_t physical = window.sink_pages * kBlocksPerPage;
             physical < rows * kBlocksPerPage; ++physical) {
            const std::int32_t back = window.absolute_block(physical, used, kBlocksPerPage);
            if (blocks(back) != physical) {
                check(false, "a block row names the block that occupies it");
                break;
            }
        }
    }

    // The selection's gate: a prompt chunk writes every one of its blocks before it selects, so a
    // query may read a row only when the block the row holds now is behind its own position. The
    // expectation below names that block by brute force (a row's latest occupant), independently of
    // the cyclic distance the gate computes.
    const KvWindow slack{16, 256 + 32}; // a 256-page window with one 32-page chunk of slack
    const std::int32_t rows = slack.capacity_pages * kBlocksPerPage;
    const std::int32_t chunk = 32 * kBlocksPerPage;
    const auto occupant = [&](std::int32_t row, std::int32_t written) {
        if (row < slack.sink_pages * kBlocksPerPage && row < written) { return row; }
        const std::int32_t ring = slack.ring_pages() * kBlocksPerPage;
        return row + ring * ((written - 1 - row) / ring);
    };
    for (const std::int32_t first_block : {0, 100, 4600, 20000, 20001}) {
        const std::int32_t written = first_block + chunk;
        for (std::int32_t own = first_block; own < written; ++own) {
            std::int32_t readable = 0;
            // A row past the written blocks is never scanned (a scan is bounded by the query's
            // own blocks, which the chunk has written), so only written rows are compared.
            const std::int32_t reach = written < rows ? written : rows;
            for (std::int32_t row = 0; row < reach; ++row) {
                const bool expected = occupant(row, written) < own;
                if (slack.readable(row, own, written, kBlocksPerPage) != expected) {
                    check(false, "a chunk's own newest rows are not readable");
                    row = reach; // one report per query is enough
                }
                readable += expected ? 1 : 0;
            }
            // The block's own writes leave the window intact: a query a whole window behind reads
            // 512 blocks at least, which keeps the sentinel rows out of its selection.
            if (own >= 512 && readable < 512) { check(false, "a query keeps at least 512 blocks"); }
            // What it reads is its own blocks, less the ones its chunk wrote ahead of it.
            const std::int32_t behind = written > rows ? written - rows : 0;
            if (readable != own - behind) {
                check(false, "a query reads exactly the blocks its chunk left behind it");
            }
        }
    }
    // A call of one token (a decode step) finishes at the query's own block, so it hides nothing:
    // a row is readable exactly when its block is behind the query, and every row of a wrapped
    // history is.
    for (const std::int32_t own : {0, 100, 4600, 20000, 20001, 40000}) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const bool expected = own > rows || row < own;
            if (slack.readable(row, own, own, kBlocksPerPage) != expected) {
                check(false, "a decode step gates no row");
                break;
            }
        }
    }
    // Without a window the gate is the plain visible bound.
    check(none.readable(0, 1, 1, kBlocksPerPage) && !none.readable(1, 1, 1, kBlocksPerPage),
          "an unwindowed gate is the visible block count");

    // The archive beside the window. A call takes out the pages it enters, whichever page of the
    // call they belong to: the first page's only when the call starts on its boundary. The ring
    // starts at the kept prefix, so the first page a call takes out is page 16, when page 256
    // lands in the slot it held.
    const auto gone = [](const KvWindow& w, std::int32_t first, std::int32_t count) {
        return w.evicted_pages(first, count, kPageTokens);
    };
    check(gone(window, 0, 64).empty(), "a call inside the ring takes nothing out");
    check(gone(window, 255 * kPageTokens, 64).empty(), "the last page before the wrap takes nothing");
    check(gone(window, 256 * kPageTokens, 64).count() == 1 &&
              gone(window, 256 * kPageTokens, 64).first == 16,
          "a call that enters the first wrapping page takes out the page it lands over");
    // Starting mid-page: the page it starts in was entered by the call before it, so only the pages
    // after it are this call's to take out.
    const KvPageRange mid = gone(window, 256 * kPageTokens + 100, 200); // pages 258..260 entered
    check(mid.first == 18 && mid.last == 20, "a call from mid-page takes out the pages after it");
    check(gone(window, 256 * kPageTokens, 160).count() == 3,
          "a call of two and a half pages takes three out");

    // A 240-page ring and 768 pages of history: one archive short of it, one long enough for all.
    const std::int32_t positions = 768 * kPageTokens;
    for (const std::int32_t chunk : {kPageTokens, 160, 2048}) {
        check_archive(window, KvArchive{768, window.sink_pages}, chunk, positions); // every page that left is kept
        check_archive(window, KvArchive{256, window.sink_pages}, chunk, positions); // the host ring wraps first
    }
    check(!KvArchive{0, 0}.holds(1, 100), "an archive of no pages holds nothing");
    check(KvArchive{768, 0}.slot(0) == 0 && KvArchive{768, 0}.slot(769) == 1,
          "an absolute page lands at its own slot of the host ring");
    check(KvArchive{256, 0}.first_held(100) == 0 && KvArchive{256, 0}.first_held(300) == 44,
          "the host ring holds the pages left less its own length");
    check(KvArchive{256, 0}.absolute_page(44, 300) == 44 &&
              KvArchive{256, 0}.absolute_page(43, 300) == 299 &&
              KvArchive{256, 0}.absolute_page(200, 50) == -1,
          "a slot names the newest page of its residue the ring holds");
    check(KvArchive{256, 16}.absolute_page(2, 30) == -1,
          "a kept-prefix page never reached the archive, so its slot holds none of it");

    check_pool();

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("kv_window: ok\n");
    return 0;
}
