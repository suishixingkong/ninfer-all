#pragma once

#include "core/arena.h"
#include "core/kv_window.h"
#include "core/tensor.h"
#include "ninfer/ops/rope.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * The block indexer of Qwen3.8-Flash-Next's sparse attention (transformers
 * Qwen4ExpTextQSAIndexer), for one sequence. A query at position p sees the complete 4-token
 * blocks b with 4b + 3 <= p; each block has a pooled key
 *
 *   K_b = rope(groupnorm(mean_{i<4} k[4b + i], key_norm), 4b)            FP32 [128]
 *
 * from the raw indexer keys k (projection rows 512..639), and the query selects
 *
 *   score_b = sum_{h<4} relu(q_h . K_b),   q_h = rope(groupnorm(q[h], query_norm), p)
 *
 * the min(512, blocks) best blocks, ties to the lower block index. groupnorm is
 * RMSNorm x / sqrt(mean x^2 + eps) * (offset + w) over 128 values, where offset is one for
 * unit_offset and zero for stored multiplicative gamma; rope rotates the first 64 dims
 * rotate-half at angle fl32(fl32(position) * f_i), f_i = fl32(1e7^(-2i/64)), i < 32, and passes
 * dims 64..127 through. Under `yarn` (a factor above one; the model's attention takes the same
 * rotation) f_i is instead the pair's YaRN inverse frequency, rope_yarn_frequencies(64, 32, 1e7,
 * yarn), and cos and sin both carry its attention factor; linear position interpolation is not
 * supported.
 * The indexer's rotation carries YaRN's attention factor as the main attention's does: the
 * reference indexer (Hugging Face's `Qwen4ExpTextQSAIndexer`) rotates with the layer's shared
 * `position_embeddings`, whose cos and sin carry `attention_scaling`.
 * The query's own incomplete block (positions 4 floor((p+1)/4) .. p) is attended by every query
 * and is not part of the selection.
 *
 * `projection` is BF16 [640, tokens] (4 query heads of 128, then the key) for the consecutive
 * positions `first_position` .. `first_position + tokens - 1`; `first_position` is a device I32
 * word, so a call captured in a graph replays at whatever position the word holds. `pooled` is
 * FP32 [128, capacity], the sequence's pooled keys by block, sized by the caller for every
 * position it will reach (blocks at or past `capacity` are neither pooled nor selected); `tail`
 * FP32 [128, 3] the raw keys of the incomplete block before `first_position` (slot = position
 * mod 4). The oracle evaluates in FP64 from the
 * represented inputs (angles as above); pooled keys are compared as FP32, and a selection must
 * equal the oracle's up to blocks whose FP64 scores tie the 512th within 1e-5 relative.
 *
 * With `window` (a bounded history, core/kv_window.h) `pooled` is a ring: a block's row is its
 * physical block (kv_window block(), 16 blocks a 64-token page), and the rows a query scans are
 * [0, min(blocks, capacity)) -- exactly the pages the window still holds, in ring order. The
 * selection therefore reports `kv_window.absolute(row, blocks)`, the block that occupies the row
 * now, while scoring, rotation and positions stay absolute. `capacity` must then be the ring's
 * block count, not the history's.
 */
struct QsaIndexerWeights {
    const Tensor* query_norm = nullptr; // BF16 or FP32 [128]
    const Tensor* key_norm   = nullptr; // BF16 or FP32 [128]
    bool unit_offset         = true;
};

// Pools every block that completes in [first_position, first_position + tokens) into `pooled`
// and leaves the incomplete block's raw keys in `tail`.
void qsa_indexer_append(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        Tensor& pooled, Tensor& tail, cudaStream_t stream,
                        KvWindow window = {}, Tensor* tail_out = nullptr);

// The workspace of any qsa_indexer_select call of at most `tokens` queries over `capacity` blocks
// with the same `key_bytes`.
[[nodiscard]] std::size_t qsa_indexer_select_workspace_bytes(std::int32_t tokens,
                                                             std::int32_t capacity,
                                                             std::size_t key_bytes = 0);

// Writes each query's selected blocks into `selected` I32 [512, tokens] and
// their number into `counts` I32 [tokens]. Run after qsa_indexer_append for the same tokens. Each
// query's block scores take four bytes a block of the workspace; a call whose scores would take
// more than a nonzero `key_bytes` scores its queries in spans of a multiple of 256 (at least 256)
// within it, with the same selections. With a `window` the scores are per ring row and the
// selection names the block that occupies the row (see above); `pooled` may carry the archived
// pages' rows past the window's own, whose blocks come from `archive`'s slots, and a row whose
// page `block_table` has not brought back to the pool is hidden from the selection.
void qsa_indexer_select(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        const Tensor& pooled, WorkspaceArena& workspace, Tensor& selected,
                        Tensor& counts, cudaStream_t stream, std::size_t key_bytes = 0,
                        KvWindow window = {}, KvArchive archive = {},
                        const std::int32_t* block_table = nullptr);

// The two halves of qsa_indexer_select, for a caller that names the rows' pages between them --
// a recall brings the archived pages the selection named back to the pool before the rows become
// blocks. `selected` holds rows I32 [512, tokens] after the first and blocks after the second.
// With a `block_table`, `select_rows` scores only the archived pages a recall already brought
// back: a caller runs it once without (to name what to recall) and once with (to pick the blocks
// among the window's rows and those). `ring_rows` is how many of the pool's rows are the window's
// (the rest are the archived pages' spans): 0 scores only the archive, and -1 takes the window's
// own count. `score_rows` (U32 [capacity, tokens], query-major) receives the scores' orderable
// keys after the call -- monotonic in the score, kUnreadable (0x7fffffff) below every real one --
// for a caller that reads a row's rank out of them (the rank diagnostic). The rows are in
// increasing row order, or best first (`best_first`) -- a recall that fills its pool in the order
// the rows come must not let rows a query ranked lower take the slots. `page_keep`, when given, is
// a byte a page of the capability pool indexed by `row / kPageBlocks` (so an archive-only call with
// `ring_rows` 0 reads it at its slot, and a whole-pool call reads the ring's pages and the pool's
// in one space): a row of a page marked 0 is not scored. `shortlist_rows`, when given, makes the
// call score a **compact** domain instead (docs §12.27): that many rows, standing for the pages the
// mask kept (`shortlist_rows / kPageBlocks` of them) through a map the call builds itself, so the
// keys matrix and the selection span the shortlist rather than the whole pool; the chosen rows are
// mapped back to pool rows before the call returns, and `score_rows` may not be asked for.
void qsa_indexer_select_rows(const Tensor& projection, const Tensor& first_position,
                             const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                             const Tensor& pooled, WorkspaceArena& workspace, Tensor& selected,
                             Tensor& counts, cudaStream_t stream, std::size_t key_bytes = 0,
                             KvWindow window = {}, KvArchive archive = {},
                             const std::int32_t* block_table = nullptr, std::int32_t ring_rows = -1,
                             unsigned* score_rows = nullptr, bool best_first = false,
                             const std::uint8_t* page_keep = nullptr,
                             std::int32_t shortlist_rows = 0);

// The coarse filter of a large archive (docs/maintainer/qwen4-kvmem.md §12.13): one key a page
// (the mean of its `kPageBlocks` pooled keys) instead of sixteen rows, written at `page_keys[slot]`
// from the archive's own rows (`archive_keys`, FP32 [128, slots]). The caller runs it where an
// eviction copies the page in, so the key costs one small kernel a page and the archive's pages can
// afterwards be ranked sixteen times cheaper than its rows.
void qsa_indexer_page_key(const Tensor& archive_keys, Tensor& page_keys, std::int32_t slot,
                          cudaStream_t stream);

// The pages a call keeps in view: every page's coarse key scored against the call's queries, the
// best `keep` of them marked 1 in `page_keep` (an I8 [pages] the caller owns) and every other 0,
// which a selection then scores through (`select_rows`' page_keep). Ties at the keep-th score are
// all kept: the mask only has to hold the best. `keep` must be below the number of pages the
// archive still holds (`KvArchive::first_held`).
// With `exact`, exactly `keep` pages are marked (ties at the keep-th score truncated by slot
// index), which lets a caller size a compact row domain off `keep * kPageBlocks` rows.
void qsa_indexer_page_select(const Tensor& projection, const Tensor& first_position,
                             const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                             const Tensor& page_keys, WorkspaceArena& workspace,
                             std::uint8_t* page_keep, std::int32_t keep, cudaStream_t stream,
                             KvArchive archive = {}, std::int32_t boundary = 0,
                             bool exact = false, KvWindow window = {},
                             bool live_boundary = false, std::int32_t live_min_keep = 64);
// The pool's own page shortlist (docs §12.26), the same coarse form over the rows a windowed
// selection scores: a mean key a page of the capability pool -- the window's ring pages, then the
// recalled archive pages at their slots -- in one index space where a row's page is
// `row / kPageBlocks`. Only the `keep` best pages (ties kept) stay marked 1 in `page_keep`, an I8
// [capacity / kPageBlocks] the caller owns, and `select_rows` reads it as its `page_keep`: a row
// of a page it dropped is not scored, which is what a shortlist is for. A pool slot no recall has
// filled takes no part, and `boundary` is the archive's own (the caller's, as page_select takes
// it: `first_position` is a device word this host side never dereferences). `page_keep` must hold
// fewer pages than the pool has, or nothing is saved. `pool_page_keys` (FP32 [128, pages], the
// caller's own) makes the keys persistent: the caller writes the pages past the ring where their
// rows arrive (`qsa_indexer_pool_page_key`, at the eviction), and this call then re-reads only the
// ring -- whose rows rotate with the append -- instead of averaging the whole pool every call,
// which is what a decode step was paying (docs §12.28).
void qsa_indexer_pool_page_select(const Tensor& projection, const Tensor& first_position,
                                  const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                                  const Tensor& pooled, WorkspaceArena& workspace,
                                  std::uint8_t* page_keep, std::int32_t keep, cudaStream_t stream,
                                  KvWindow window, KvArchive archive,
                                  const std::int32_t* block_table, std::int32_t ring_rows,
                                  std::int32_t boundary, Tensor* pool_page_keys = nullptr,
                                  std::int32_t active_ring_pages = -1);

// The pages of the capability pool a call can actually read: the written part of the window's
// ring (`active_ring_pages` of its first `ring_pages` pages) and the archive slots whose page is
// still held by the archive and resident in the recall pool (`block_table[page]` names a pool
// slot). Marks exactly those pages 1 in `page_keep` (I8 [pages]) and every other page 0. A call
// whose shortlist would keep every one of them uses this mask as its compact domain's page set:
// it scores the active pages only, without ranking or dropping any.
void qsa_indexer_pool_active_mask(std::int32_t pages, std::int32_t ring_pages,
                                  std::int32_t active_ring_pages, KvWindow window, KvArchive archive,
                                  std::int32_t boundary, const std::int32_t* block_table,
                                  std::uint8_t* page_keep, cudaStream_t stream);
// The graph-safe form: `first_position` is the device I32 word a captured call reads at replay, and
// `tokens` is the call's fixed token count. It derives the written ring prefix and archive boundary
// on the device, then marks the same active pages as the host-driven form.
void qsa_indexer_pool_active_mask(const Tensor& first_position, std::int32_t tokens,
                                  std::int32_t pages, std::int32_t ring_pages, KvWindow window,
                                  KvArchive archive, const std::int32_t* block_table,
                                  std::uint8_t* page_keep, cudaStream_t stream);

// One pool page's coarse key, for a caller that keeps the pool's keys across calls: the mean of the
// page's `kPageBlocks` rows of `pooled`. Run it where the page's rows are written -- the eviction
// copies a page into the pool -- so a call that scores the pool reads the keys instead of the rows.
void qsa_indexer_pool_page_key(const Tensor& pooled, Tensor& pool_page_keys, std::int32_t page,
                               cudaStream_t stream);

void qsa_indexer_blocks(const Tensor& first_position, KvWindow window, KvArchive archive,
                        const std::int32_t* block_table, Tensor& selected, Tensor& counts,
                        cudaStream_t stream);

// The archive pages a selection named, one weight a page: every row a query chose that lies past
// the ring is an archived page's row, and the page it names takes the strongest rank that named it
// (`best[page] = max(kTopBlocks - i)`, zero for a page nothing named). The caller zeroes `best`
// (I32 [archive.capacity_pages]) first and reads it back: one int a page instead of a walk over
// tokens x budget rows, which measured 1.28 s of a 9.2 s prefill at 16K (docs §12.20).
void qsa_recall_pages(const Tensor& first_position, KvWindow window, KvArchive archive,
                      const Tensor& selected, const Tensor& counts, std::int32_t ring_rows,
                      std::int32_t* best, cudaStream_t stream);

// A recall's bring-back applied as one batch (docs §12.34): every archived page it brings into a
// pool slot copies one span a layer plane, and names itself in every rank's block table. As
// individual transfers that was a cudaMemcpyAsync and a synchronous entry write per layer plane
// page -- hundreds of host API calls in a decode step. These two descriptors (host-built, read
// from device memory) let one kernel do every copy and every entry write a call: a copy per CTA,
// the entries written in order by one thread so a table entry written twice ends at its last
// value. `bytes` is a multiple of 16 in practice; the kernel falls back to byte copies otherwise.
struct QsaRecallCopy {
    void* destination;
    const void* source;
    std::uint64_t bytes;
};
struct QsaRecallEntry {
    std::int32_t* table;
    std::int32_t page;
    std::int32_t entry;
};
void qsa_recall_batch(const QsaRecallCopy* copies_device, std::int32_t copy_count,
                      const QsaRecallEntry* entries_device, std::int32_t entry_count,
                      cudaStream_t stream);

} // namespace ninfer::ops
