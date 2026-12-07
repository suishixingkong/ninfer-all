#include "models/qwen3_5/program/native_layerwise_media.h"
#include "models/qwen3_5/program/native_layerwise_staging.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/frontend/layerwise_query_policy.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/storage/layerwise_admission_plan.h"
#include "models/qwen3_5/program/storage/layerwise_statistics_admission.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/storage/kvmem_transfer_trace.h"
#include "models/qwen3_5/program/storage/kvmem_payload_budget.h"
#include "models/qwen3_5/program/storage/checkpoint_recompute_policy.h"
#include "models/qwen3_5/program/storage/layerwise_kv_transfer.h"
#include "models/qwen3_5/program/storage/unique_query_anchor.h"
#include "models/qwen3_5/program/storage/layerwise_refresh_profile.h"
#include "models/qwen3_5/program/native_layerwise_probe.h"
#include "models/qwen3_5/program/native_mtp_boundary.h"
#include "runtime/contract/dflash_conditioning.h"
#include "models/qwen3_5/program/native_dflash_features.h"
#include "kvmem/cache_owner.hpp"
#include "kvmem/content_cache.hpp"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/scalar.h"
#include "ops/kv_cache/re_rope.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <unordered_set>
#include <unordered_map>
#include <numeric>

namespace ninfer::models::qwen3_5::detail {
namespace {
constexpr std::uint32_t page_tokens = 64;
constexpr std::size_t transfer_staging_limit = 64ULL << 20;
std::atomic<std::uint64_t> next_window_session{1};
std::atomic<std::uint64_t> next_history_access{1};
std::atomic<std::uint64_t> next_checkpoint_origin{1};
std::atomic<std::uint64_t> next_snapshot_group{1};
std::atomic<std::uint64_t> next_canonical_epoch{1};

std::uint32_t valid_columns(std::uint32_t logical_page, std::uint32_t frontier) {
    return std::min(page_tokens, frontier - logical_page * page_tokens);
}

// Enumerate backend-owned checkpoint attachments into the existing physical
// identity accounts. Repeated slots are intentional; callers deduplicate the
// public allocation identity, including records shared with the active archive.
template<class Visitor>
void visit_memory_checkpoints(const KvmemWindowState& window, Visitor&& visitor) {
    if (window.execution_checkpoint) visitor(*window.execution_checkpoint);
    for (const auto& entry : window.checkpoints) if (entry.data) visitor(*entry.data);
    for (const auto& entry : window.coverage)
        if (entry.info.identity && entry.record.data) visitor(*entry.record.data);
}

struct CanonicalSnapshotInput {
    std::size_t frontier = 0;
    const KvmemPrefixCheckpoint* checkpoint = nullptr;
    explicit operator bool() const noexcept { return checkpoint != nullptr; }
};

// Capacity lineage is the complete accepted input, excluding only the proven
// rendering opener. A short edit to a real user/tool input is still a branch;
// the anonymous continuation tail allowance is not an input-identity proof.
CanonicalSnapshotInput canonical_snapshot_input(const KvmemWindowState& window,
                                                std::size_t image_bytes) {
    if (!window.stamp.valid || !window.statistics || !window.selector || !image_bytes) return {};
    std::size_t frontier = window.output_begin;
    bool found = false;
    if (window.request_messages) for (const auto& span : *window.request_messages) if (!span.end_known) {
        if (!span.begin || span.begin > window.output_begin || (found && frontier != span.begin)) return {};
        frontier = span.begin; found = true;
    }
    if (!frontier) return {};
    const KvmemPrefixCheckpoint* latest = nullptr;
    const auto consider = [&](const std::shared_ptr<KvmemPrefixCheckpoint>& candidate) {
        if (!candidate) return;
        const auto& cp = *candidate;
        const auto end = cp.prefix.size();
        if (end < frontier || end > UINT32_MAX || end > window.statistics_frontier ||
            !cp.identity.stamp.valid || cp.identity.stamp.frontier != end ||
            !(cp.identity.stamp.session == window.stamp.session) ||
            cp.state_bytes() != image_bytes || cp.prefix_identity.size() < end ||
            cp.graph.accepted_through != end || cp.graph.block_tokens != page_tokens) return;
        const auto pages = (end + page_tokens - 1) / page_tokens;
        if (!kvmem_checkpoint_payload_covers(cp, pages, cp.identity.layout.record_bytes)) return;
        if (!std::all_of(cp.resident_pages.begin(), cp.resident_pages.end(),
                        [pages](auto page) { return page < pages; })) return;
        if (!latest || end > latest->prefix.size()) latest = &cp;
    };
    for (const auto& record : window.checkpoints) consider(record.data);
    for (const auto& entry : window.coverage) if (entry.info.identity) consider(entry.record.data);
    return latest ? CanonicalSnapshotInput{frontier, latest} : CanonicalSnapshotInput{};
}

bool snapshot_input_matches(const CanonicalSnapshotInput& source, const PreparedPromptData& prompt) {
    return source && source.frontier <= prompt.token_ids.size() &&
        std::equal(source.checkpoint->prefix.begin(), source.checkpoint->prefix.begin() + source.frontier,
                   prompt.token_ids.begin()) &&
        source.checkpoint->prefix_identity.matches(prompt, source.frontier);
}

bool snapshot_inputs_comparable(const CanonicalSnapshotInput& left, const CanonicalSnapshotInput& right) {
    if (!left || !right) return false;
    const auto common = std::min(left.frontier, right.frontier);
    return std::equal(left.checkpoint->prefix.begin(), left.checkpoint->prefix.begin() + common,
                      right.checkpoint->prefix.begin()) &&
        left.checkpoint->prefix_identity.prefix_equals(right.checkpoint->prefix_identity, common);
}

std::uint64_t snapshot_content_group(const CanonicalSnapshotInput& input, std::uint64_t previous,
        const std::vector<std::optional<KvmemWindowState>>& histories, std::size_t image_bytes) {
    if (!input) return next_snapshot_group.fetch_add(1);
    std::vector<std::uint64_t> checked(histories.size());
    std::size_t count = 0, deepest = 0;
    std::uint64_t selected = 0;
    for (const auto& history : histories) {
        if (!history || !history->cache_group || std::find(checked.begin(), checked.begin() + count,
                history->cache_group) != checked.begin() + count) continue;
        const auto group = history->cache_group;
        checked[count++] = group;
        bool comparable = true;
        std::size_t depth = 0;
        for (const auto& member : histories) if (member && member->cache_group == group) {
            const auto other = canonical_snapshot_input(*member, image_bytes);
            if (!snapshot_inputs_comparable(input, other)) { comparable = false; break; }
            depth = std::max(depth, std::min(input.frontier, other.frontier));
        }
        if (comparable && (!selected || depth > deepest ||
                (depth == deepest && group == previous && selected != previous) ||
                (depth == deepest && selected != previous && group < selected))) {
            selected = group; deepest = depth;
        }
    }
    return selected ? selected : next_snapshot_group.fetch_add(1);
}

void publish_memory_checkpoint_source(KvmemWindowState& window,
                                     std::shared_ptr<KvmemPrefixCheckpoint> checkpoint,
                                     bool query_source) {
    // Create both entries before borrowing their vector-backed references. A
    // forked catalog's capacity can be smaller than its configured slot limit.
    (void)window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay);
    (void)window.checkpoints.slot(kvmem::CheckpointPurpose::PromptTail);
    publish_checkpoint_execution_source(
        window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay).data,
        window.checkpoints.slot(kvmem::CheckpointPurpose::PromptTail).data,
        std::move(checkpoint), query_source, window.query_replay_active);
    if (query_source) window.execution_checkpoint = window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay).data;
}
} // namespace

namespace {
kvmem::MemoryDescriptor native_window_descriptor(ProgramImpl& program,const HostKVPageLayout& layout,
    const std::optional<HostKVPageLayout>& mtp_layout,std::size_t page_bytes,
    const PagedKVCache* auxiliary_cache) {
    kvmem::MemoryDescriptor d;
    std::string model_id;
    constexpr char hex[] = "0123456789abcdef";
    for (const auto value : program.parameters.model.info().artifact_id) {
        const auto byte = std::to_integer<unsigned char>(value);
        model_id += hex[byte >> 4]; model_id += hex[byte & 15];
    }
    d.identity = {"ninfer", program.backend_kv_pages ? "kvmem-main-mtp-pages-v4" : "kvmem-native-pages-v2",
        model_id, "qwen3.5-kvmem-state-image-v5"};
    // StateImage contains every GDN shard, including ranks without KV heads.
    // Bind checkpoints to this partition rather than only to its byte size.
    for (std::size_t i = 0; i < program.state_images->shard_count(); ++i) {
        const auto& shard = program.state_images->shard(i);
        d.identity.state_schema += ":" + std::to_string(shard.rank) + "," +
            std::to_string(shard.first_layer) + "," + std::to_string(shard.layers) + "," +
            std::to_string(shard.part) + "," + std::to_string(shard.value_heads) + "," +
            std::to_string(shard.conv_channels);
    }
    const char* layout_name = nullptr;
    switch (program.kv_storage) {
    case KvCacheStorage::BFloat16: layout_name = "ninfer.bf16.page.v1"; break;
    case KvCacheStorage::Int8Group64: layout_name = "ninfer.int8-g64.page.v1"; break;
    case KvCacheStorage::Fp8E4M3Row256: layout_name = "ninfer.fp8-e4m3-row256.page.v1"; break;
    case KvCacheStorage::Nvfp4Group16: layout_name = "ninfer.nvfp4-g16.page.v1"; break;
    case KvCacheStorage::Fp8KeyNvfp4Value: layout_name = "ninfer.k8v4-fp8-nvfp4.page.v1"; break;
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        layout_name = "ninfer.rk8v4-k64-v32.page.v1";
        break;
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        layout_name = "ninfer.rk4v4-lloyd-k64-v32.page.v1";
        break;
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        layout_name = "ninfer.rk4v4-e8-k64-v32.page.v1";
        break;
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        layout_name = "ninfer.rk2v4-e8-root-k64-v32.page.v1";
        break;
    default: throw std::logic_error("Unsupported KVMem native KV storage");
    }
    const auto& cache = program.decoder->text_kv;
    const std::string format = cache.retains_raw_keys() ? std::string(layout_name) + (program.kvmem_options.compact_rope_bf16_source ? ".raw-key" :
        ".key-position-v1." + std::to_string(program.kvmem_options.rope_reuse_limit(program.kv_storage))) : layout_name;
    d.layout = {format, 2, page_tokens, page_bytes, 256, {}};
    const auto& config = program.parameters.model.config().text;
    const std::uint32_t planes = (program.kv_storage == KvCacheStorage::BFloat16 ? 2 : 4) +
        cache.retains_raw_keys();
    const kvmem::PayloadPlaneKind kinds[] = {kvmem::PayloadPlaneKind::Key,
        kvmem::PayloadPlaneKind::Value, kvmem::PayloadPlaneKind::KeyScale,
        kvmem::PayloadPlaneKind::ValueScale};
    const auto plane_kind = [&](std::size_t index, std::size_t count, bool raw) {
        return raw && index + 1 == count ? (program.kvmem_options.compact_rope_bf16_source ?
            kvmem::PayloadPlaneKind::RawKey : kvmem::PayloadPlaneKind::KeyPosition) : kinds[index];
    };
    std::size_t ordinal = 0;
    if (cache.position_ranks() > 1)
        throw std::logic_error("KVMem native pages require heads attention");
    const auto shares = cache.head_shares();
    const auto ranks = shares.empty() ? 1U : shares.size();
    std::uint32_t attention_layer = 0;
    for (std::uint32_t layer = 0; layer < config.layer_types.size(); ++layer) {
        if (config.layer_types[layer] != MixerKind::FullAttention) { continue; }
        std::uint32_t head_begin = 0;
        for (std::size_t rank = 0; rank < ranks; ++rank) {
            const auto head_count = static_cast<std::uint32_t>(
                shares.empty() ? config.attention->num_key_value_heads : shares[rank]);
            const auto owner = static_cast<std::uint32_t>(
                shares.empty() ? cache.layer_rank(attention_layer) : rank);
            for (std::uint32_t kind = 0; kind < planes; ++kind) {
                const auto& plane = layout.planes.at(ordinal++);
                d.layout.planes.push_back({layer, plane_kind(kind, planes, cache.retains_raw_keys()), plane.offset,
                    plane.page_payload_bytes, 1, 0, owner, head_begin, head_count});
            }
            head_begin += head_count;
        }
        if (head_begin != config.attention->num_key_value_heads)
            throw std::logic_error("KVMem page inventory does not cover every KV head");
        ++attention_layer;
    }
    if (ordinal != layout.planes.size()) { throw std::logic_error("KVMem plane inventory mismatch"); }
    if (mtp_layout) {
        const auto* mtp = auxiliary_cache;
        if (mtp == nullptr || mtp->position_ranks() > 1) {
            throw std::logic_error("KVMem MTP pages require a heads cache");
        }
        const auto mtp_shares = mtp->head_shares();
        const auto mtp_ranks = mtp_shares.empty() ? 1U : mtp_shares.size();
        const auto mtp_heads = mtp_shares.empty()
            ? static_cast<std::uint32_t>(mtp->page_pool().geometry().planes.at(0).head_extent)
            : static_cast<std::uint32_t>(std::accumulate(mtp_shares.begin(), mtp_shares.end(), 0));
        // The auxiliary cache owns its storage geometry: DFlash full-attention
        // KV is BF16 even when the target cache has quantized scale planes.
        const auto groups = std::size_t(mtp->layers()) * mtp_ranks;
        if (groups == 0 || mtp_layout->planes.size() % groups != 0) {
            throw std::logic_error("KVMem auxiliary KV plane groups mismatch");
        }
        const auto auxiliary_planes = mtp_layout->planes.size() / groups;
        const auto raw = mtp->retains_raw_keys() ? 1U : 0U;
        if (auxiliary_planes != 2U + raw && auxiliary_planes != 4U + raw) {
            throw std::logic_error("KVMem auxiliary KV has an unsupported storage geometry");
        }
        std::size_t mtp_ordinal = 0;
        for (std::uint32_t layer = 0; layer < mtp->layers(); ++layer) {
            std::uint32_t head_begin = 0;
            for (std::size_t rank = 0; rank < mtp_ranks; ++rank) {
                const auto head_count = static_cast<std::uint32_t>(mtp_shares.empty()
                    ? mtp_heads : mtp_shares[rank]);
                const auto owner = static_cast<std::uint32_t>(mtp_shares.empty()
                    ? mtp->layer_rank(layer) : rank);
                for (std::uint32_t kind = 0; kind < auxiliary_planes; ++kind) {
                    const auto& plane = mtp_layout->planes.at(mtp_ordinal++);
                    d.layout.planes.push_back({static_cast<std::uint32_t>(config.layer_types.size()) + layer,
                        plane_kind(kind, auxiliary_planes, mtp->retains_raw_keys()), layout.page_stride + plane.offset, plane.page_payload_bytes,
                        1, 0, owner, head_begin, head_count});
                }
                head_begin += head_count;
            }
            if (head_begin != mtp_heads) {
                throw std::logic_error("KVMem MTP inventory does not cover every KV head");
            }
        }
        if (mtp_ordinal != mtp_layout->planes.size()) {
            throw std::logic_error("KVMem MTP plane inventory mismatch");
        }
    }
    d.capabilities = {page_tokens, program.capacity, true, true, true, false, false, false};
    return d;
}

void materialize_compact_cache(const PagedKVCache& cache, const Tensor& table,
                               std::uint32_t tokens, cudaStream_t stream, std::uint32_t first=0) {
    if (first>=tokens || !cache.retains_raw_keys()) return;
    for (std::uint32_t layer = 0; layer < cache.layers(); ++layer) {
        const auto view = cache.batch_layer_view(layer);
        ops::materialize_compact_keys(*cache.raw_key_pages(layer), view.k_pages, view.k_scale_pages,
                                      cache.storage(), table, first, tokens-first, stream);
    }
}
} // namespace

// This bridge borrows Program's existing native pool, address space, stream and
// reservation. It owns no device allocator. Its lifetime is one safe boundary;
// durable history and versions travel with SequenceState.
class WindowMemoryBackend final : public kvmem::MemoryBackend {
public:
    WindowMemoryBackend(ProgramImpl& program, SequenceState& sequence, std::uint32_t end, bool resident_native = false)
        : program(program), sequence(sequence), end(end), resident_native(resident_native),
          layout(plan_host_kv_page_layout(program.text_kv_pages->physical_pool().geometry())) {
        if (program.backend_kv_pages) {
            if (sequence.mtp_kv_valid != sequence.text_kv_valid) {
                throw std::logic_error("KVMem dual-pool transfer requires a committed safe boundary");
            }
            mtp_layout = plan_host_kv_page_layout(program.backend_kv_pages->physical_pool().geometry());
        }
        page_bytes = layout.page_stride + (mtp_layout ? mtp_layout->page_stride : 0);
        auto& stamp = sequence.window.stamp;
        if (!stamp.session.id) {
            stamp = {true, {next_window_session.fetch_add(1), 1}, 1, 0, 0, 1};
        }
        if (!stamp.valid) { throw std::logic_error("KVMem sequence requires fresh prefill"); }
        if (stamp.frontier != sequence.text_kv_valid) {
            stamp.frontier = sequence.text_kv_valid;
            ++stamp.history_revision;
        }
        const auto count = kv_pages_for_tokens(sequence.text_kv_valid);
        // Append preparation may already own buffers for the next GPU chunk.
        // Keep them until publication or explicit history truncation.
        if (sequence.window.archive.size() < count) sequence.window.archive.resize(count);
        if (sequence.window.host_versions.size() < count) sequence.window.host_versions.resize(count);
    }

    kvmem::MemoryDescriptor descriptor() const override {
        return native_window_descriptor(program,layout,mtp_layout,page_bytes,program.backend_kv_cache());
    }

    kvmem::MemorySnapshot snapshot() const override {
        kvmem::MemorySnapshot s;
        s.stamp = stamp();
        const auto count = kv_pages_for_tokens(sequence.text_kv_valid);
        for (std::uint32_t id = 0; id < count; ++id) {
            const auto columns = valid_columns(id, sequence.text_kv_valid);
            s.blocks.push_back({{s.stamp.session, id, id * page_tokens, columns, columns, 0},
                sequence.window.host_versions.at(id)});
        }
        for (auto id : sequence.window.pages) {
            if (id < count) { s.resident.push_back(id); }
        }
        return s;
    }
    kvmem::MemoryStamp stamp() const noexcept override { return sequence.window.stamp; }
    std::unique_ptr<kvmem::MemoryTransfer> prepare(const kvmem::WorkingSetPlan&) override;
    void invalidate() noexcept override { sequence.window.stamp.valid = false; }

    ProgramImpl& program;
    SequenceState& sequence;
    std::uint32_t end;
    bool live_selection = false;
    bool resident_native = false; // materialization owns RAM leases through restore
    HostKVPageLayout layout;
    std::optional<HostKVPageLayout> mtp_layout;
    std::size_t page_bytes = 0;
};

class WindowMemoryTransfer final : public kvmem::MemoryTransfer {
public:
    WindowMemoryTransfer(WindowMemoryBackend& backend, const kvmem::WorkingSetPlan& plan,
                         bool verify_restore = true)
        : backend(backend), plan(plan), restore_enabled(verify_restore),
          asynchronous(backend.program.memory_io && backend.program.kvmem_options.disk_bytes &&
                       verify_restore && !backend.resident_native) {
        auto& seq = backend.sequence;
        auto& p = backend.program;
        const auto count = kv_pages_for_tokens(seq.text_kv_valid);
        std::uint64_t growth=0;
        for (const auto id:seq.window.pages) if (id<count) {
            const auto& record=seq.window.archive.at(id);
            if (!record || (seq.window.host_versions.at(id)!=valid_columns(id,seq.text_kv_valid) &&
                (asynchronous || !record.mutable_resident()))) growth+=backend.page_bytes;
        }
        // Optional snapshots may borrow unused future-history capacity. Revoke
        // those aliases before an append/COW consumes that capacity, not after
        // allocating the new native payload.
        p.enforce_memory_payload_budget(growth,false,false,&seq);
        pending.resize(count);
        // Rebuilding a native compact address space also moves retained pages.
        // Reserve their host records up front and include them in physical H and logical history admission.
        // Complete host copies are reused; only the changed tail is copied again.
        std::uint64_t bytes = seq.window.payload_bytes;
        for (std::uint32_t slot = 0; slot < seq.window.pages.size(); ++slot) {
            const auto id = seq.window.pages[slot];
            if (id >= count) { continue; }
            if (!seq.window.archive[id]) {
                if (bytes > p.memory_retained_budget ||
                    backend.page_bytes > p.memory_retained_budget - bytes) {
                    throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                        "KVMem retained payload budget exhausted before transfer");
                }
                bytes += backend.page_bytes;
                if (!asynchronous) pending[id] = p.memory_payload_storage.allocate(backend.page_bytes);
            }
            if (seq.window.host_versions[id] != valid_columns(id, seq.text_kv_valid)) {
                std::uint32_t auxiliary_slot=slot;
                if (seq.window.layer_views.active()) {
                    for (const auto& layer:seq.window.layer_views.target)
                        if (slot>=layer.pages.size() || layer.pages[slot]!=id)
                            throw std::logic_error("a mixed-layer native page cannot become a canonical Host record");
                    if (seq.window.layer_views.has_auxiliary) {
                        const auto& auxiliary=seq.window.layer_views.auxiliary_pages;
                        const auto found=std::lower_bound(auxiliary.begin(),auxiliary.end(),id);
                        if (found==auxiliary.end() || *found!=id)
                            throw std::logic_error("a canonical append lost its native auxiliary payload");
                        auxiliary_slot=static_cast<std::uint32_t>(found-auxiliary.begin());
                    }
                }
                spill_ids.push_back(id);
                spill_slots.push_back(slot);
                sources.push_back(p.text_kv_addresses->physical_page(seq.kv->text, slot));
                source_epochs.push_back(p.text_kv_addresses->content_epoch(seq.kv->text, slot));
                if (backend.mtp_layout) {
                    mtp_spill_slots.push_back(auxiliary_slot);
                    mtp_sources.push_back(p.backend_kv_addresses->physical_page(*seq.kv->backend, auxiliary_slot));
                    mtp_source_epochs.push_back(p.backend_kv_addresses->content_epoch(*seq.kv->backend, auxiliary_slot));
                }
            }
        }
        prepared_payload_bytes = bytes;
        for (const auto& block : plan.next.blocks) {
            const auto id = static_cast<std::uint32_t>(block.block.id);
            if (!record(id) && (!asynchronous || std::find(spill_ids.begin(), spill_ids.end(), id) == spill_ids.end()))
                throw std::logic_error("KVMem selected page has no native payload");
            selected.push_back(id);
        }
        if (seq.text_kv_valid % page_tokens &&
            (selected.empty() || selected.back() != seq.text_kv_valid / page_tokens)) {
            throw std::logic_error("KVMem partial append page must remain the last selected page");
        }
        const auto rows = std::max(spill_ids.size(), restore_enabled ? selected.size() : 0U);
        if (rows > p.kvmem_window_tokens / page_tokens) {
            throw std::logic_error("KVMem staging exceeds its physical window");
        }
        // One Program-owned buffer is shared by every batch and lane. Transfers
        // synchronize before returning, so no pointer survives a scheduler yield.
        // Grow only to the batch limit. Small captures need no fixed 64 MiB floor.
        if (rows) {
            const auto staging_limit=seq.window.layerwise_request?
                seq.window.layerwise_request->options().query.transfer_staging_host_bytes:transfer_staging_limit;
            if (staging_limit<backend.page_bytes)
                throw std::length_error("native canonical spill exceeds explicit layerwise staging resources");
            const auto pages = std::min<std::size_t>(rows,
                std::max<std::size_t>(1, staging_limit / backend.page_bytes));
            const auto bytes = pages * backend.page_bytes;
            if (!p.memory_kv_staging || p.memory_kv_staging->size() < bytes || p.memory_kv_staging->size()>staging_limit) {
                // No batch is in flight here. Drop old pin before allocation so
                // growth never temporarily charges both capacities to the driver.
                p.memory_kv_staging.reset();
                p.memory_kv_staging = std::make_unique<PinnedHostBuffer>(bytes);
            }
        }
        if (verify_restore && p.kvmem_options.verify_transfers) {
            const auto bytes_state = p.state_images->host_layout().image_bytes;
            before = std::make_unique<PinnedHostBuffer>(bytes_state);
            after = std::make_unique<PinnedHostBuffer>(bytes_state);
            std::memset(before->data(), 0, bytes_state);
            std::memset(after->data(), 0, bytes_state);
        }
        if (asynchronous) seq.window.pending_window_payload_growth=growth;
    }

    ~WindowMemoryTransfer() override {
        if (asynchronous) {
            ticket.cancel();
            try { ticket.wait(); } catch (...) {}
            backend.sequence.window.pending_window_payload_growth=0;
        }
    }

    void start_spill() override {
        auto& p = backend.program;
        auto& seq = backend.sequence;
        KvmemTransferTrace trace(p.device, p.compute_streams, "d2h", spill_ids.size(),
            p.memory_kv_staging ? p.memory_kv_staging->size() : 0, asynchronous);
        if (before) {
            std::array<std::byte*, 1> rows{static_cast<std::byte*>(before->data())};
            p.state_images->copy_to_host_segments(p.state_store->physical_slot(seq.state.write),
                rows, p.state_images->host_layout().image_bytes, p.compute_streams);
            p.device.synchronize(); // Also complete verification capture when no page needs spilling.
        }
        if (asynchronous) {
            storage_work = std::make_shared<StorageWork>(p.memory_payload_storage, backend.page_bytes);
            auto& work = *storage_work;
            work.records.resize(pending.size());
            work.spill_ids = spill_ids;
            const auto moves=live_page_moves();
            prepared_rows.assign(selected.size(),SIZE_MAX);
            for (std::size_t dst=0;dst<selected.size();++dst) {
                if (moves && moves->sources[dst]>=0 &&
                    !std::binary_search(moves->capped.begin(),moves->capped.end(),dst)) continue;
                prepared_rows[dst]=work.selected.size();work.selected.push_back(selected[dst]);
            }
            work.sources.resize(work.selected.size());
            auto scratch = p.memory_transfer_storage.reserve((spill_ids.size() + work.selected.size()) * backend.page_bytes);
            work.captured = scratch.allocate(spill_ids.size() * backend.page_bytes);
            work.restored = scratch.allocate(work.selected.size() * backend.page_bytes);
        }
        // Finish every D2H batch before touching its host bytes or reusing pin.
        // No Device page is unmapped until all source pages have durable copies.
        for (std::size_t begin = 0; begin < spill_ids.size();) {
            const auto count = std::min(batch_pages(), spill_ids.size() - begin);
            auto rows = staging_records(count);
            std::memset(rows.front(), 0, count * backend.page_bytes);
            // Every row is a slot of this one pinned batch. Logical block IDs are not allocation
            // groups: supplying them would disable physical run merging, one copy per page.
            const std::span<const std::uint32_t> record_groups;
            std::vector<std::byte*> mtp_rows;
            if (backend.mtp_layout) {
                mtp_rows = rows;
                for (auto& row : mtp_rows) row += backend.layout.page_stride;
                trace.add_copy(p.backend_kv_pages->physical_pool(),
                    std::span(mtp_sources).subspan(begin, count), mtp_rows, *backend.mtp_layout,
                    record_groups);
            }
            trace.add_copy(p.text_kv_pages->physical_pool(), std::span(sources).subspan(begin, count),
                rows, backend.layout, record_groups);
            trace.begin_copy();
            p.text_kv_pages->physical_pool().copy_to_host_records(
                std::span(sources).subspan(begin, count), rows, record_groups, backend.layout, p.compute_streams);
            if (backend.mtp_layout) {
                p.backend_kv_pages->physical_pool().copy_to_host_records(
                    std::span(mtp_sources).subspan(begin, count), mtp_rows,
                    record_groups, *backend.mtp_layout, p.compute_streams);
            }
            trace.end_copy();
            p.device.synchronize();
            p.memory_snapshot_capture_bytes += count * backend.page_bytes;
            trace.batch_complete();
            for (std::size_t i = 0; i < count; ++i) {
                const auto index = begin + i;
                if (source_epochs[index] != p.text_kv_addresses->content_epoch(seq.kv->text, spill_slots[index]))
                    throw std::logic_error("KVMem source epoch changed during spill");
                if (backend.mtp_layout && mtp_source_epochs[index] !=
                    p.backend_kv_addresses->content_epoch(*seq.kv->backend, mtp_spill_slots[index]))
                    throw std::logic_error("KVMem MTP source epoch changed during spill");
                const auto id=spill_ids[index];
                const auto cols=seq.window.host_versions[id];
                if (p.kvmem_options.layerwise_compact_rope && !p.kvmem_options.compact_rope_bf16_source &&
                    cols && cols<page_tokens && seq.window.archive[id]) {
                    // The old prefix already has its immutable first encoding and coordinate.
                    // Only newly accepted rows become part of this archive version.
                    const auto keep=[&](const HostKVPageLayout& layout,std::size_t base,std::uint32_t prefix) {
                        for (const auto& plane:layout.planes) {
                            const auto row=plane.head_payload_bytes/page_tokens;
                            for (std::size_t head=0;head<plane.page_payload_bytes;head+=plane.head_payload_bytes) {
                                const auto offset=base+plane.offset+head;
                                seq.window.archive[id].read(offset,rows[i]+offset,prefix*row);
                            }
                        }
                    };
                    keep(backend.layout,0,cols);
                    if (backend.mtp_layout) keep(*backend.mtp_layout,backend.layout.page_stride,cols-1);
                }
                if (asynchronous) {
                    std::memcpy(storage_work->captured.writable_data() + index * backend.page_bytes,
                        rows[i], backend.page_bytes);
                } else {
                    auto* destination = record(spill_ids[index]);
                    destination->write(0, rows[i], backend.page_bytes);
                    if (valid_columns(spill_ids[index], seq.text_kv_valid) == page_tokens) destination->seal();
                }
            }
            trace.host_done();
            begin += count;
        }
        if (asynchronous) {
            auto& work = *storage_work;
            for (auto id : spill_ids)
                if (auto* old = record(id)) old->seal();
            for (std::size_t i = 0; i < work.selected.size(); ++i) {
                if (std::find(spill_ids.begin(), spill_ids.end(), work.selected[i]) != spill_ids.end()) continue;
                auto* source = record(work.selected[i]);
                source->seal();
                work.sources[i] = source->source();
            }
            ticket = p.memory_io->submit(work.captured.size() + work.restored.size(), [work = storage_work] {
                for (std::size_t i = 0; i < work->spill_ids.size(); ++i) {
                    auto& destination = work->records[work->spill_ids[i]];
                    destination = work->storage.allocate(work->stride, work->captured.data() + i * work->stride);
                    destination.seal();
                }
                for (std::size_t i = 0; i < work->selected.size(); ++i) {
                    auto* destination = work->restored.writable_data() + i * work->stride;
                    if (const auto& record = work->records[work->selected[i]]; record)
                        record.read(0, destination, work->stride);
                    else work->sources[i].read(0, destination, work->stride);
                }
            });
            seq.window.pending_window_io = ticket;
            trace.finish(); // The storage worker's asynchronous I/O is outside this CPU call.
            return;
        }
        publish_host();
        trace.finish();
    }

    kvmem::TransferPoll poll() override {
        if (asynchronous && !host_published) {
            if (!ticket.ready()) return {kvmem::TransferStatus::Pending, {}};
            try {
                ticket.wait();
                pending = std::move(storage_work->records);
                publish_host();
            } catch (const std::exception& error) {
                return {kvmem::TransferStatus::Failed, error.what()};
            }
        }
        return {kvmem::TransferStatus::Complete, {}};
    }

    void publish_host() {
        auto& seq = backend.sequence;
        for (std::size_t id = 0; id < pending.size(); ++id) {
            if (pending[id]) { seq.window.archive[id] = std::move(pending[id]); }
        }
        for (auto id : spill_ids) { seq.window.host_versions[id] = valid_columns(id, seq.text_kv_valid); }
        seq.window.payload_bytes = prepared_payload_bytes;
        seq.window.spilled_bytes += spill_ids.size() * backend.page_bytes;
        if (asynchronous) seq.window.pending_window_payload_growth=0;
        host_published = true;
    }

    void start_restore() override {
        auto& p = backend.program;
        auto& seq = backend.sequence;
        KvmemTransferTrace trace(p.device, p.compute_streams, "h2d", selected.size(),
            p.memory_kv_staging ? p.memory_kv_staging->size() : 0, asynchronous);
        if (!restore_enabled) throw std::logic_error("KVMem archive-only transfer cannot restore");
        if (asynchronous && !host_published)
            throw std::logic_error("KVMem restored before storage completion");
        // Synchronous restores use RAM-only history or materialization's resident
        // records. Retain and validate those leases before destroying the old
        // view, so batching cannot move a fallible disk read past this boundary.
        auto live_moves=live_page_moves();
        std::vector<kvmem::HostKvLease> resident;
        if (!asynchronous) {
            resident.reserve(selected.size());
            for (std::size_t dst=0;dst<selected.size();++dst) {
                if (live_moves && live_moves->sources[dst]>=0 &&
                    !std::binary_search(live_moves->capped.begin(),live_moves->capped.end(),dst)) {
                    resident.emplace_back();
                    continue;
                }
                auto lease = record(selected[dst])->lease();
                if (!lease.data() || lease.size() != backend.page_bytes)
                    throw std::logic_error("KVMem synchronous restore requires a complete resident page");
                resident.push_back(std::move(lease));
            }
        }
        const auto read_selected=[&](std::size_t dst,std::size_t off,void* bytes,std::size_t size) {
            if (!asynchronous) std::memcpy(bytes,resident[dst].data()+off,size);
            else if (const auto row=prepared_rows.at(dst);row!=SIZE_MAX)
                std::memcpy(bytes,storage_work->restored.data()+row*backend.page_bytes+off,size);
            else record(selected[dst])->read(off,bytes,size); // ownership changed during asynchronous I/O
        };
        const auto compact_end = static_cast<std::uint32_t>(plan.next.visible_tokens) + backend.end - seq.text_kv_valid;
        if (live_moves) {
            auto& moves=*live_moves;
            const auto restore_pool=[&](const PagedKVCache& cache,auto& owner,auto address,
                                        DeviceKVPagePool& pool,std::size_t offset) {
                KVLayerStripeWrite writer(owner,address,0,owner.mapped_pages(address),p.device,p.compute_streams);
                destructive=true;
                writer.copy_native_pages();writer.commit_unpublished_destination();
                owner.ensure_mapped_to_tokens(address,compact_end,p.compute_streams);
                std::vector<std::size_t> planes,key_planes;
                const std::size_t kinds=pool.geometry().planes.size()/cache.layers();
                for (std::size_t i=0;i<pool.geometry().planes.size();++i) {
                    planes.push_back(i);
                    if (i%kinds==0 || i%kinds==kinds-1 || (kinds==5 && i%kinds==2)) key_planes.push_back(i);
                }
                transfer_compact_pages(moves,planes,key_planes,pool,owner,address,p.compute_streams,p.memory_kv_staging.get(),
                    [&](std::uint32_t dst,std::size_t off,void* bytes,std::size_t size) {
                        read_selected(dst,offset+off,bytes,size);
                    });
                materialize_compact_cache(cache,owner.device_page_table(address),plan.next.visible_tokens,p.compute_streams[0],
                    moves.first_changed*page_tokens);
            };
            restore_pool(p.decoder->text_kv,*p.text_kv_addresses,seq.kv->text,p.text_kv_pages->physical_pool(),0);
            if (backend.mtp_layout) restore_pool(*p.backend_kv_cache(),*p.backend_kv_addresses,*seq.kv->backend,
                p.backend_kv_pages->physical_pool(),backend.layout.page_stride);
            p.device.synchronize();
            next_rope_moves=std::move(moves.counts);
            std::uint64_t key_bytes=0;
            for (const auto& plane:backend.descriptor().layout.planes)
                if (plane.kind==kvmem::PayloadPlaneKind::Key || plane.kind==kvmem::PayloadPlaneKind::KeyScale ||
                    plane.kind==kvmem::PayloadPlaneKind::KeyPosition) key_bytes+=plane.bytes;
            seq.window.restored_bytes+=moves.cold.size()*backend.page_bytes+moves.capped.size()*key_bytes;
            trace.finish();
            return;
        }
        trace.prepare_done();
        destructive = true;
        p.text_kv_addresses->destructive_truncate(seq.kv->text, 0);
        p.text_kv_addresses->ensure_mapped_to_tokens(seq.kv->text, compact_end, p.compute_streams);
        if (backend.mtp_layout) {
            p.backend_kv_addresses->destructive_truncate(*seq.kv->backend, 0);
            p.backend_kv_addresses->ensure_mapped_to_tokens(*seq.kv->backend, compact_end, p.compute_streams);
        }
        std::vector<std::byte> expected;
        for (std::size_t begin = 0; begin < selected.size();) {
            const auto count = std::min(batch_pages(), selected.size() - begin);
            auto rows = staging_records(count);
            trace.prepare_done();
            for (std::size_t i = 0; i < count; ++i) {
                read_selected(begin+i,0,rows[i],backend.page_bytes);
            }
            trace.host_done();
            if (before) expected.assign(rows.front(), rows.front() + count * backend.page_bytes);
            const std::vector<const std::byte*> input(rows.begin(), rows.end());
            // As in spill, all rows belong to this batch's single pinned allocation.
            const std::span<const std::uint32_t> record_groups;
            std::vector<DeviceKVPageHandle> destinations, mtp_destinations;
            for (std::size_t i = 0; i < count; ++i)
                destinations.push_back(p.text_kv_addresses->physical_page(seq.kv->text,
                    static_cast<std::uint32_t>(begin + i)));
            auto& pool = p.text_kv_pages->physical_pool();
            std::vector<const std::byte*> mtp_input;
            if (backend.mtp_layout) {
                mtp_input = input;
                for (auto& row : mtp_input) row += backend.layout.page_stride;
                for (std::size_t i = 0; i < count; ++i)
                    mtp_destinations.push_back(p.backend_kv_addresses->physical_page(*seq.kv->backend,
                        static_cast<std::uint32_t>(begin + i)));
                trace.add_copy(p.backend_kv_pages->physical_pool(), mtp_destinations, mtp_input,
                    *backend.mtp_layout, record_groups);
            }
            trace.add_copy(pool, destinations, input, backend.layout, record_groups);
            trace.begin_copy();
            pool.copy_from_host_records(input, record_groups, destinations, backend.layout, p.compute_streams);
            if (backend.mtp_layout) {
                p.backend_kv_pages->physical_pool().copy_from_host_records(mtp_input, record_groups,
                    mtp_destinations, *backend.mtp_layout, p.compute_streams);
            }
            trace.end_copy();
            p.device.synchronize();
            trace.batch_complete();
            if (before) {
                // Verify through the same pin window; expected bytes stay in pageable RAM.
                pool.copy_to_host_records(destinations, rows, {}, backend.layout, p.compute_streams);
                if (backend.mtp_layout) {
                    auto mtp_rows = rows;
                    for (auto& row : mtp_rows) row += backend.layout.page_stride;
                    p.backend_kv_pages->physical_pool().copy_to_host_records(mtp_destinations, mtp_rows,
                        {}, *backend.mtp_layout, p.compute_streams);
                }
                p.device.synchronize();
                if (std::memcmp(rows.front(), expected.data(), expected.size()))
                    throw std::logic_error("KVMem native payload changed during restore");
            }
            begin += count;
        }
        if (before) {
            std::array<std::byte*, 1> state{static_cast<std::byte*>(after->data())};
            p.state_images->copy_to_host_segments(p.state_store->physical_slot(seq.state.write),
                state, p.state_images->host_layout().image_bytes, p.compute_streams);
            p.device.synchronize();
            if (std::memcmp(before->data(), after->data(), p.state_images->host_layout().image_bytes))
                throw std::logic_error("KVMem page transfer changed recurrent state");
        }
        if (p.kvmem_options.layerwise_compact_rope) {
            DeviceBinding binding(p.device.rank(0).device);
            const auto tokens = static_cast<std::uint32_t>(plan.next.visible_tokens);
            materialize_compact_cache(p.decoder->text_kv,
                p.text_kv_addresses->device_page_table(seq.kv->text), tokens, p.compute_streams[0]);
            if (const auto* auxiliary = p.backend_kv_cache()) {
                materialize_compact_cache(*auxiliary,
                    p.backend_kv_addresses->device_page_table(*seq.kv->backend), tokens, p.compute_streams[0]);
            }
            CUDA_CHECK(cudaStreamSynchronize(p.compute_streams[0]));
        }
        seq.window.restored_bytes += selected.size() * backend.page_bytes;
        trace.finish();
    }

    void publish(const kvmem::ExecutionView& view) override {
        auto& p = backend.program;
        auto& seq = backend.sequence;
        p.text_kv_addresses->commit_frontier(seq.kv->text, static_cast<std::uint32_t>(view.visible_tokens));
        if (backend.mtp_layout) {
            p.backend_kv_addresses->commit_frontier(*seq.kv->backend,
                static_cast<std::uint32_t>(view.visible_tokens));
            // The earlier proposal was generated against the previous view. Rebuild
            // it from the next verified anchor instead of publishing stale drafts.
            seq.mtp_draft_count = 0;
        }
        seq.window.removed_tokens = seq.text_kv_valid - static_cast<std::uint32_t>(view.visible_tokens);
        seq.window.pages = std::move(selected);
        seq.window.legacy_rope_moves = std::move(next_rope_moves);
        seq.window.stamp = view.stamp;
        ++seq.window.swaps;
        published = true;
        if (p.kvmem_options.verify_transfers) {
            std::fprintf(stderr, "KVMEM_NATIVE_VIEW logical=%u compact=%llu physical_pages=%u host_bytes=%llu swap=%u payload_exact=1 state_exact=1\n",
                seq.text_kv_valid, static_cast<unsigned long long>(view.visible_tokens),
                p.text_kv_pages->physical_pool().allocated_pages(),
                static_cast<unsigned long long>(seq.window.payload_bytes), seq.window.swaps);
        }
    }

    kvmem::AbortResult abort() noexcept override {
        // Cancellation never publishes a partial restore. Drain a started
        // CPU task before the caller may reuse this sequence's old records.
        if (asynchronous) {
            ticket.cancel();
            try { ticket.wait(); } catch (...) {}
        }
        try { backend.program.device.synchronize(); }
        catch (...) { backend.invalidate(); return kvmem::AbortResult::SessionInvalidated; }
        if (destructive && !published) {
            backend.invalidate();
            return kvmem::AbortResult::SessionInvalidated;
        }
        return kvmem::AbortResult::PreviousViewPreserved;
    }

private:
    struct StorageWork {
        StorageWork(const kvmem::HostKvStorage& storage, std::size_t stride) : storage(storage), stride(stride) {}
        kvmem::HostKvStorage storage;
        std::size_t stride;
        std::vector<std::uint32_t> spill_ids, selected;
        std::vector<KvmemHostRecord> records;
        std::vector<kvmem::HostKvSource> sources;
        KvmemHostRecord captured, restored;
    };
    std::size_t batch_pages() const {
        const auto& buffer = backend.program.memory_kv_staging;
        if (!buffer || buffer->size() < backend.page_bytes)
            throw std::logic_error("KVMem transfer staging cannot hold one native page");
        return buffer->size() / backend.page_bytes;
    }
    std::vector<std::byte*> staging_records(std::size_t count) const {
        auto* staging = static_cast<std::byte*>(backend.program.memory_kv_staging->data());
        std::vector<std::byte*> records;
        records.reserve(count);
        for (std::size_t i = 0; i < count; ++i) records.push_back(staging + i * backend.page_bytes);
        return records;
    }
    std::optional<CompactPageMoves> live_page_moves() const {
        auto& seq=backend.sequence;auto& p=backend.program;
        if (!backend.live_selection || p.kvmem_options.verify_transfers ||
            !p.kvmem_options.layerwise_compact_rope || p.kvmem_options.compact_rope_bf16_source) return {};
        const auto private_pool=[](auto& owner,auto address) {
            return KVLayerStripeWrite::copy_pages_required(owner,address,0,owner.mapped_pages(address))==0;
        };
        if (!private_pool(*p.text_kv_addresses,seq.kv->text) ||
            (backend.mtp_layout && !private_pool(*p.backend_kv_addresses,*seq.kv->backend))) return {};
        const auto end=kv_pages_for_tokens(seq.text_kv_valid);
        const auto& pages=seq.window.pages;
        const auto count=std::lower_bound(pages.begin(),pages.end(),end)-pages.begin();
        const auto counts = std::span(seq.window.legacy_rope_moves);
        return plan_compact_page_moves(std::span(pages).first(count),selected,counts.first(std::min<std::size_t>(count,counts.size())),
            p.kvmem_options.rope_reuse_limit(p.kv_storage));
    }
    KvmemHostRecord* record(std::uint32_t id) {
        if (pending.at(id)) return &pending[id];
        auto & archived = backend.sequence.window.archive.at(id);
        return archived ? &archived : nullptr;
    }
    WindowMemoryBackend& backend;
    kvmem::WorkingSetPlan plan;
    std::vector<KvmemHostRecord> pending;
    std::vector<std::uint32_t> spill_ids, spill_slots, mtp_spill_slots, selected, next_rope_moves;
    std::vector<std::size_t> prepared_rows;
    std::vector<DeviceKVPageHandle> sources, mtp_sources;
    std::vector<std::uint64_t> mtp_source_epochs;
    std::vector<std::uint64_t> source_epochs;
    std::unique_ptr<PinnedHostBuffer> before, after;
    std::uint64_t prepared_payload_bytes = 0;
    const bool restore_enabled;
    const bool asynchronous;
    bool host_published = false;
    std::shared_ptr<StorageWork> storage_work;
    kvmem::StorageTicket ticket;
    bool destructive = false, published = false;
};

std::unique_ptr<kvmem::MemoryTransfer> WindowMemoryBackend::prepare(const kvmem::WorkingSetPlan& plan) {
    if (!(plan.expected == stamp())) { throw std::logic_error("KVMem plan is stale"); }
    if (sequence.window.layerwise_rewrite_pending || sequence.window.layer_views.active())
        throw std::logic_error("a layerwise native view requires its per-layer transfer owner");
    return std::make_unique<WindowMemoryTransfer>(*this, plan);
}

struct NativeLayerwiseProgramQuery::Impl {
    ProgramImpl& program;SequenceState& sequence;RequestControl& request;
    const RequestControl::Prefill* input_owner;
    const PreparedPromptData* input;
    std::shared_ptr<KvmemPrefixCheckpoint> checkpoint;
    NativeFrozenLayerArchive archive;
    std::vector<kvmem::LayerMemorySnapshot> source_layers;
    std::vector<std::uint32_t> query_pins;
    KvmemLayerViews pending_maps;
    std::shared_ptr<const NativeLayerwiseFeedbackSnapshot> query_prefill_feedback;
    std::unique_ptr<kvmem::RawKvStore> frozen_keys;
    std::unique_ptr<DeviceArena> score_workspace;
    std::unique_ptr<kvmem::PageSoftmaxCuda> owned_scorer;
    std::unique_ptr<kvmem::HostKvStorage> probe_metadata;
    std::optional<kvmem::LayerwiseProbeHistorySelection> probe_history;
    NativeLayerwiseProbeWork probe_work;
    kvmem::PageSoftmaxCuda* scorer=nullptr;
    std::unique_ptr<kvmem::KvMemStore> policy;
    std::unique_ptr<kvmem::LayerwiseQueryRequest> transaction;
    std::unique_ptr<kvmem::LayerwiseWindowPlan> window_plan;
    std::unique_ptr<NativeLayerwiseQueryExecution> runner;
    std::unique_ptr<NativeLayerwiseDFlashFeatures> dflash_features;
    std::unique_ptr<kvmem::LayerWorkingSetPlan> auxiliary_plan;
    std::unique_ptr<DeviceArena> auxiliary_controls;
    std::unique_ptr<kvmem::HostKvStorage> auxiliary_metadata;
    std::unique_ptr<kvmem::HostKvReservation> auxiliary_metadata_lease;
    Tensor auxiliary_ids,auxiliary_positions,auxiliary_rope,auxiliary_embeddings;
    std::uint32_t rope_axes=1;bool visual_query=false;
    std::vector<std::int32_t> cache_host,rope_host;
    kvmem::HostKvRecord auxiliary_boundary_record;
    kvmem::LayerwiseQueryIdentity identity;
    NativeQueryWorkIdentity work_identity;
    std::uint32_t history_tokens=0,auxiliary_tokens=0,rows=0,auxiliary_lead=0,tile_limit=0;
    std::uint64_t scored_rows=0;
    bool accepted=false,invalid=false,mutated=false,auxiliary_restored=false,auxiliary_boundary_ready=false;

    Impl(ProgramImpl& p,SequenceState& s,RequestControl& r,execution::PrefillContext& context,
        std::uint64_t request_id,std::shared_ptr<KvmemPrefixCheckpoint> source,
        NativeLayerwiseQueryResources resources)
        :program(p),sequence(s),request(r),input_owner(r.prefill?&*r.prefill:nullptr),
         input(input_owner?&input_owner->prompt:nullptr),checkpoint(std::move(source)) {
        validate_owner(context);
        auto& window=s.window;
        work_identity={s.lane,p.lane_epochs.at(s.lane),request_id};
        const auto& config=p.parameters.model.config().text;
        const auto begin=s.text_kv_valid,end=input_owner->prompt_tokens;
        const auto query=p.memory_query_span(*input);
        if (!request_id || !resources.selected_tokens || resources.selected_tokens%64 ||
            !p.kvmem_window_tokens || !p.memory_statistics ||
            !window.statistics || !window.selector || !config.attention || !config.full_attention_layers || !s.kv || begin%64 || end<=begin ||
            end>input->token_ids.size() || begin!=input_owner->cursor || begin!=window.statistics_frontier ||
            query.count==0 || query.begin<begin || query.begin>end || query.count>end-query.begin ||
            (p.device.size()>1 && !p.stage_runtime) ||
            r.branches || (is_masked_draft_backend(p.speculative_backend) && p.speculative_backend!=SpeculativeBackend::DFlash2) ||
            input_owner->mtp_bridge!=MtpBridgeMode::None ||
            (begin && (!checkpoint || checkpoint->prefix.size()!=begin || !checkpoint->state ||
                       !p.complete_memory_checkpoint(s,*checkpoint))))
            throw std::logic_error("native layerwise Query requires an exact aligned native source and owning ordinary native request");
        validate_layerwise_media(*input);rope_axes=input->has_media()?3u:1u;
        visual_query=std::any_of(input->token_types.begin()+begin,input->token_types.end(),[](auto type){return type!=0;});
        if (visual_query && !input_owner->vision)
            throw std::logic_error("native Query visual input has no owning Vision session");
        if (begin!=layerwise_media_replay_begin(*input,begin,64))
            throw std::logic_error("native Query source would divide a media input item");
        const auto selectors=p.state_selectors(s);
        if (selectors.source!=selectors.destination || context.state_source_slot!=selectors.source ||
            context.state_destination_slot!=selectors.destination)
            throw std::logic_error("native layerwise Query GDN source was not settled after aligned checkpoint restore");
        WindowMemoryBackend backend(p,s,begin);
        archive={backend.descriptor(),backend.snapshot(),{}};
        identity={archive.canonical.stamp,request_id,{begin,end},{query.begin,query.begin+query.count}};
        const auto& envelope=resources.envelope;
        if (envelope.prompt_end!=end || end!=input->token_ids.size() || envelope.block_tokens!=page_tokens ||
            envelope.generation_tokens!=p.kvmem_options.reserve_tokens ||
            std::uint64_t(resources.selected_tokens)+envelope.generation_tokens!=p.kvmem_window_tokens ||
            !envelope.query || envelope.query->begin!=query.begin || envelope.query->end!=query.begin+query.count)
            throw std::logic_error("native Query envelope differs from its complete ordinary request or admitted K+G window");
        window_plan=std::make_unique<kvmem::LayerwiseWindowPlan>(envelope,p.kvmem_window_tokens);
        if (!p.layerwise_source_account) p.layerwise_source_account=std::make_shared<NativeSourceVersionAccount>(resources.source_versions_host_bytes);
        if (p.layerwise_source_account->limit()!=resources.source_versions_host_bytes ||
            (window.source_versions && window.source_versions!=p.layerwise_source_account))
            throw std::logic_error("native Query immutable source account differs from its explicit resources");
        window.source_versions=p.layerwise_source_account;
        p.memory_checkpoint_pool->configure_metadata(p.layerwise_source_account);
        if (checkpoint && !checkpoint->metadata_charge)
            checkpoint->metadata_charge=std::make_shared<NativeSourceVersionCharge>(
                p.layerwise_source_account->reserve(checkpoint->metadata_bytes()+64));
        const auto evaluation=window_plan->query_evaluation();
        const auto source_native_tokens=p.text_kv_addresses->committed_frontier(s.kv->text);
        if (!evaluation || evaluation->begin!=begin || evaluation->end!=end ||
            window_plan->action({begin,source_native_tokens})!=kvmem::LayerwiseWindowAction::Query)
            throw std::logic_error("native Query source does not match the reference atomic evaluation boundary");
        const auto selected_budget=window_plan->selection_budget(begin);
        if (selected_budget>UINT32_MAX)
            throw std::length_error("native Query selection budget exceeds native coordinates");
        rows=end-begin;history_tokens=static_cast<std::uint32_t>(std::min<std::uint64_t>(begin,selected_budget));
        if (history_tokens%64 || std::uint64_t(history_tokens)+rows>p.kvmem_window_tokens)
            throw std::length_error("native layerwise Query selected history plus full evaluation exceeds physical capacity");
        if (window_plan->admit({begin,history_tokens},rows)!=rows)
            throw std::length_error("native complete Query cannot consume the reference atomic tile credit");
        for (std::size_t id=0;id<archive.canonical.blocks.size();++id) {
            const auto& block=archive.canonical.blocks[id];
            if (block.host_version!=block.block.content_version || !window.archive[id] ||
                window.archive[id].size()!=archive.descriptor.layout.record_bytes)
                throw std::logic_error("native layerwise Query must publish sealed canonical history before admission");
            archive.records.push_back(window.archive[id].source());
        }
        std::vector<std::uint32_t> model_layers;
        for (std::uint32_t model=0;model<config.layer_types.size();++model)
            if (config.layer_types[model]==MixerKind::FullAttention) model_layers.push_back(model);
        pending_maps=window.layer_views;
        if (!pending_maps.active()) {
            std::vector<std::uint32_t> resident(archive.canonical.resident.begin(),archive.canonical.resident.end());
            pending_maps.initialize(model_layers,resident,window.stamp.view_version,begin,bool(p.backend_kv_pages));
        }
        if (pending_maps.target.size()!=model_layers.size() || pending_maps.has_auxiliary!=bool(p.backend_kv_pages))
            throw std::logic_error("native layerwise source has a different plane inventory");
        if (pending_maps.validate(begin)!=source_native_tokens || window.removed_tokens>begin ||
            begin-window.removed_tokens!=source_native_tokens)
            throw std::logic_error("native Query source maps differ from actual accepted physical coverage");
        for (auto model:model_layers) {
            const auto& map=pending_maps.layer(model);auto snapshot=archive.canonical;
            snapshot.stamp.view_version=map.view_version;snapshot.resident.assign(map.pages.begin(),map.pages.end());
            source_layers.push_back({model,std::move(snapshot)});
        }
        // Freeze the actual native index, not an unrelated stamp and not a
        // previous Query tensor. Bound the deep-copy peak before constructing it.
        if (window.statistics->allocated_bytes()>resources.frozen_index_host_bytes)
            throw std::length_error("native layerwise frozen Mean-K index exceeds its explicit host resources");
        frozen_keys=window.statistics->fork_mean_prefix(begin);
        if (frozen_keys->config().n_layer!=config.full_attention_layers ||
            frozen_keys->config().n_embd_k!=config.attention->key_width())
            throw std::logic_error("native layerwise frozen index changed its native statistics geometry");
        const auto mean_block = frozen_keys->config().block_tokens;
        if (mean_block != p.kvmem_options.mean_key_block_tokens())
            throw std::logic_error("native Query Mean-K geometry differs from its current Program");
        for (std::uint32_t layer=0;layer<config.full_attention_layers;++layer)
            for (std::uint32_t id=0;id<begin/mean_block;++id)
                if (frozen_keys->mean_k_tokens(id,layer)!=mean_block)
                    throw std::logic_error("native layerwise frozen index has incomplete accepted Mean-K coverage");
        kvmem::KvMemStoreConfig configuration;
        kvmem::validate_layerwise_selection_bands({resources.sink_blocks,resources.recent_blocks},64,selected_budget);
        configuration.block_tokens=64;configuration.select_budget=static_cast<std::uint32_t>(selected_budget);
        configuration.layerwise_half_max=p.kvmem_options.layerwise_half_max;
        configuration.sink_blocks=resources.sink_blocks;configuration.recent_blocks=resources.recent_blocks;
        policy=std::make_unique<kvmem::KvMemStore>(configuration);policy->register_append(begin);
        // A new layerwise mode has its own literal Mean-K/TopK policy. Legacy
        // LRFU, graph expansion, score aggregation or cached Query settings do
        // not alter the new algorithm's source, denominator or native picker.
        if (p.kvmem_options.layerwise_unique_query_anchor && checkpoint && !input->has_media()) {
            const auto anchor = unique_query_anchor(checkpoint->prefix,
                std::span(input->token_ids).subspan(query.begin,query.count), page_tokens,
                history_tokens/page_tokens, resources.sink_blocks, resources.recent_blocks);
            query_pins.assign(anchor.pages.begin(), anchor.pages.begin()+anchor.count);
        }
        const auto* global_flag=std::getenv("NINFER_LAYERWISE_GLOBAL_QUERY");
        if (global_flag && std::strcmp(global_flag,"0") && std::strcmp(global_flag,"1"))
            throw std::invalid_argument("NINFER_LAYERWISE_GLOBAL_QUERY must be 0 or 1");
        const bool global_query=global_flag && std::strcmp(global_flag,"1")==0;
        std::vector<kvmem::LayerwiseRequestLayer> specs;
        const kvmem::MemoryBudget target_budget{selected_budget,rows,
            p.kvmem_window_tokens,p.memory_retained_budget};
        const auto* hybrid_flag=std::getenv("NINFER_LAYERWISE_HYBRID_QUERY");
        if (hybrid_flag && std::strcmp(hybrid_flag,"0") && std::strcmp(hybrid_flag,"1"))
            throw std::invalid_argument("NINFER_LAYERWISE_HYBRID_QUERY must be 0 or 1");
        const bool hybrid=begin && hybrid_flag && std::strcmp(hybrid_flag,"1")==0;
        if (global_query && hybrid)
            throw std::invalid_argument("global Mean-K and prefill hybrid Query sources are mutually exclusive");
        if (hybrid) {
            query_prefill_feedback=window.layer_views.feedback;
            if (!query_prefill_feedback)
                throw std::logic_error("hybrid Query requires accepted layerwise prefill feedback");
            query_prefill_feedback->validate(window.stamp.session,begin,model_layers);
            if (query_prefill_feedback->options.block_tokens!=page_tokens)
                throw std::logic_error("hybrid Query prefill scores must address native 64-token pages");
        }
        for (auto model:model_layers) {
            const kvmem::LayerwisePrefillState* prefill=nullptr;
            if (hybrid && (model==3 || model==7 || model==11 || model==15)) {
                const auto& states=query_prefill_feedback->prefill.layers;
                const auto found=std::find_if(states.begin(),states.end(),[&](const auto& state){return state.model_layer==model;});
                if (found==states.end()) throw std::logic_error("hybrid Query lost its layer's prefill source");
                prefill=&*found;
                std::fprintf(stderr,"KVMEM_HYBRID_QUERY source_h=%u model_layer=%u source=prefill_attention score_end=%llu samples=%llu\n",
                    begin,model,static_cast<unsigned long long>(prefill->end),static_cast<unsigned long long>(prefill->samples));
            }
            specs.push_back({model,{config.compact_layer_indices[model],config.attention->num_attention_heads,
                config.attention->num_key_value_heads,config.attention->head_dim,resources.attention_scale},target_budget,query_pins,prefill});
        }
        transaction=std::make_unique<kvmem::LayerwiseQueryRequest>(identity,
            kvmem::LayerwiseMemoryCatalog(archive.descriptor,source_layers),*policy,*frozen_keys,std::move(specs),
            history_tokens,[this]{return identity.history;});
        // Validate the shared policy/frame before native mutation, using its
        // existing constructor rather than duplicating selection semantics.
        const kvmem::LayerwiseQuerySelection admission(*policy,*frozen_keys,identity,
            {0,config.attention->num_attention_heads,config.attention->num_key_value_heads,
             config.attention->head_dim,resources.attention_scale},[this]{return identity.history;},query_pins);
        const auto max_blocks=std::max(1u,begin/mean_block);
        const auto score_bytes=kvmem::PageSoftmaxCuda::workspace_bytes(max_blocks,config.attention->num_attention_heads,
            config.attention->num_key_value_heads,config.attention->head_dim);
        if (resources.borrow_program_buffers) {
            if (!p.layerwise_query_storage || !p.memory_query_scorer || !p.layerwise_query_work.owns(work_identity))
                throw std::logic_error("native Query lost its startup-admitted exclusive storage");
            resources.activation.device_storage={p.layerwise_query_storage->data,p.layerwise_query_storage->bytes()};
            resources.activation.device_bytes=p.layerwise_query_storage->bytes();
            if (p.layerwise_query_extra_storage.size()+1!=p.device.size())
                throw std::logic_error("native Query lost a pipeline stage's startup storage");
            for (const auto& tensor:p.layerwise_query_extra_storage)
                resources.activation.extra_rank_storage.push_back({tensor.data,tensor.bytes()});
            scorer=p.memory_query_scorer.get();
        } else {
        if (p.device.size()!=1)
            throw std::logic_error("pipeline Query requires startup-owned rank resources");
        if (score_bytes>resources.activation.device_bytes)
            throw std::length_error("native current-layer scorer exceeds explicit activation device resources");
        resources.activation.device_bytes-=score_bytes;
        {
            DeviceBinding binding(p.device.device);
            score_workspace=std::make_unique<DeviceArena>(score_bytes);
            owned_scorer=std::make_unique<kvmem::PageSoftmaxCuda>(p.device.device,score_workspace->base(),score_bytes,
                max_blocks,config.attention->num_attention_heads,config.attention->num_key_value_heads,config.attention->head_dim);
            scorer=owned_scorer.get();
        }
        }
        const auto state_bytes=checkpoint?checkpoint->state_bytes():0;
        const auto staging_bytes=std::max<std::uint64_t>({backend.layout.page_stride,
            backend.mtp_layout?backend.mtp_layout->page_stride:0,std::min<std::size_t>(state_bytes,64U<<10)});
        if (staging_bytes>resources.transfer_staging_host_bytes)
            throw std::length_error("native layerwise transfer/state proof exceeds its separate pinned staging resources");
        if (!p.memory_kv_staging || p.memory_kv_staging->size()<staging_bytes) {
            p.memory_kv_staging.reset();p.memory_kv_staging=std::make_unique<PinnedHostBuffer>(staging_bytes);
        }
        if (p.backend_kv_pages && p.kvmem_options.layerwise_mtp_history==kvmem::LayerwiseMtpHistory::UpstreamGlobal) {
            if (!resources.auxiliary_selected.empty())
                throw std::logic_error("upstream-global MTP requires its own private probe, not supplied target IDs");
        }
        tile_limit=resources.activation.max_tile_tokens
            ? std::min(p.prefill_chunk,resources.activation.max_tile_tokens)
            : (p.layerwise_query_chunk ? std::min(p.prefill_chunk,p.layerwise_query_chunk)
                                       : native_query_tile_capacity(p.prefill_chunk));
        resources.activation.max_tile_tokens=tile_limit;
        std::uint64_t control_bytes=0;
        if (p.backend_kv_pages) {
            kvmem::validate_layerwise_mtp_history(p.kvmem_options.recall_strategy,
                p.speculative_backend==SpeculativeBackend::Mtp,p.kvmem_options.layerwise_mtp_history);
            // Both supported history alternatives choose exactly the target
            // historical extent B. Their IDs can differ from the draft's old
            // resident map; restoration always uses its OWN canonical K/V.
            auxiliary_tokens=history_tokens;
            auxiliary_lead=input_owner->initial_mtp_extent?input_owner->initial_mtp_extent-1:0;
            if (!p.backend_kv_cache() ||
                std::uint64_t(auxiliary_tokens)+rows+auxiliary_lead>p.backend_kv_cache()->max_context())
                throw std::length_error("native independent auxiliary history plus Query/drafts exceeds capacity");
            if (begin) {
                // NInfer native row i consumes target hidden_i and token_i+1.
                // Admit a branch-private last record BEFORE any native work:
                // the row A-1 must be rebuilt for this request's token_A even
                // though the target's aligned prefix A remains immutable.
                p.enforce_memory_payload_budget(window.archive.at(begin/64-1).size(),false,false,&sequence);
                auxiliary_boundary_record=window.archive.at(begin/64-1).fork();
                std::byte first;auxiliary_boundary_record.read(0,&first,1);
                auxiliary_boundary_record.write(0,&first,1);
                window.execution_auxiliary_bytes=auxiliary_boundary_record.size();
            }
            if (p.kvmem_options.layerwise_mtp_history==kvmem::LayerwiseMtpHistory::FirstLayer &&
                !resources.auxiliary_selected.empty())
                throw std::logic_error("first-layer MTP cannot accept a preselected auxiliary history");
            LayoutBuilder controls;
            const auto count=dimension(std::min(rows,tile_limit));
            const auto ids_plane=controls.add_tensor(DType::I32,{count},256,"auxiliary shifted IDs");
            const auto positions=controls.add_tensor(DType::I32,{count},256,"auxiliary compact positions");
            const auto rope=controls.add_tensor(DType::I32,{count,dimension(rope_axes)},256,"auxiliary original RoPE positions");
            TensorRegion composed;
            if (visual_query) composed=controls.add_tensor(DType::BF16,{dimension(config.hidden_size),count},256,"auxiliary shifted composed input");
            control_bytes=controls.finish(256);
            const auto metadata_bytes=std::uint64_t(count)*(1+rope_axes)*sizeof(std::int32_t)+
                sizeof(kvmem::HostKvStorage)+sizeof(kvmem::HostKvReservation)+128;
            if (metadata_bytes>resources.activation.metadata_host_bytes)
                throw std::length_error("native MTP stable controls exceed finite activation metadata");
            resources.activation.metadata_host_bytes-=metadata_bytes;
            auxiliary_metadata=std::make_unique<kvmem::HostKvStorage>(metadata_bytes);
            auxiliary_metadata_lease=std::make_unique<kvmem::HostKvReservation>(auxiliary_metadata->reserve(metadata_bytes));
            if (control_bytes>resources.activation.device_bytes)
                throw std::length_error("native auxiliary controls exceed separately admitted activation resources");
            resources.activation.device_bytes-=control_bytes;
            DeviceBinding binding(p.device.device);
            DeviceSpan backing;
            if (resources.borrow_program_buffers) {
                auto& storage=resources.activation.device_storage;
                if (!storage.data || storage.bytes<control_bytes ||
                    (reinterpret_cast<std::uintptr_t>(storage.data)+storage.bytes-control_bytes)%256)
                    throw std::length_error("native MTP lost its startup-admitted aligned control planes");
                backing={static_cast<std::byte*>(storage.data)+storage.bytes-control_bytes,static_cast<std::size_t>(control_bytes)};
                storage.bytes-=control_bytes;
            } else {
                auxiliary_controls=std::make_unique<DeviceArena>(control_bytes);
                backing={auxiliary_controls->base(),auxiliary_controls->capacity()};
            }
            auxiliary_ids=ids_plane.bind(backing);auxiliary_positions=positions.bind(backing);auxiliary_rope=rope.bind(backing);
            if (visual_query) auxiliary_embeddings=composed.bind(backing);
            cache_host.resize(count);rope_host.resize(std::size_t(count)*rope_axes);
            if (cache_host.capacity()>std::size_t(count) || rope_host.capacity()>std::size_t(count)*rope_axes)
                throw std::length_error("native MTP host controls exceeded their admitted exact vector capacity");
        } else if (!resources.auxiliary_selected.empty())
            throw std::logic_error("native auxiliary selection has no actual auxiliary pool");
        if (p.speculative_backend==SpeculativeBackend::DFlash2) {
            if (!config.layer_types.size() || !p.parameters.model.config().draft || !p.dflash ||
                s.dflash_context_frontier!=begin || s.dflash_context_floor!=0)
                throw std::logic_error("native DFlash2 Query lost its exact independent source ring");
            DeviceBinding binding(p.device.device);
            dflash_features=std::make_unique<NativeLayerwiseDFlashFeatures>(config,*p.parameters.model.config().draft,
                identity,std::min(rows,tile_limit),resources.activation);
        }
        NativeQueryRunnerBindings hooks;
        hooks.historical_tokens=history_tokens;hooks.attention_scale=resources.attention_scale;
        hooks.score=[this](const kvmem::RawKvStore& keys,kvmem::NativeCurrentLayerQuery q,const kvmem::QueryScoreFrame& frame) {
            auto values=layer_scorer(q.layer).score_current_layer(keys,q,frame,program.device.stream);scored_rows+=q.rows;return values;
        };
        hooks.restore=[this](std::uint32_t model,const kvmem::LayerWorkingSetPlan& plan) {
            const auto found=std::find_if(source_layers.begin(),source_layers.end(),[&](const auto& s){return s.model_layer==model;});
            if (found==source_layers.end()) throw std::logic_error("native Query restored a foreign model layer");
            auto view=restore_native_layer_stripe(archive,found->memory,plan,program.text_kv_pages->physical_pool(),
                *program.text_kv_addresses,sequence.kv->text,program.device,program.compute_streams,
                *program.memory_kv_staging,0,program.kvmem_options.verify_transfers,program.kv_storage,
                &pending_maps.layer(model).rope_moves,program.kvmem_options.rope_reuse_limit(program.kv_storage));
            pending_maps.restored(model,view);
            if (program.backend_kv_pages && model==source_layers.front().model_layer &&
                program.kvmem_options.layerwise_mtp_history==kvmem::LayerwiseMtpHistory::FirstLayer) {
                std::vector<std::uint32_t> ids;
                for (const auto& item:view.blocks) ids.push_back(static_cast<std::uint32_t>(item.block.id));
                bind_auxiliary_selection(ids);
            }
            if (sequence.window.layerwise_request) sequence.window.layerwise_request->restored_query_view(model,view);
            return actual_view(model,plan.plan.next.stamp);
        };
        hooks.commit_mean=[this](std::uint32_t layer,std::uint64_t begin,std::uint32_t count,std::span<const float> sums) {
            const auto& stats = sequence.window.statistics->config();
            const auto width=stats.n_embd_k;
            for (std::uint32_t at=0,bucket=0;at<count;++bucket) {
                const auto take=std::min(count-at,stats.block_tokens-static_cast<std::uint32_t>((begin+at)%stats.block_tokens));
                if (std::uint64_t(bucket+1)*width>sums.size()) throw std::logic_error("native Query lost its exact FP32 key-sum bucket");
                sequence.window.statistics->write_layer_mean_sum(static_cast<std::uint32_t>(begin+at),take,layer,sums.data()+std::size_t(bucket)*width);
                at+=take;
            }
        };
        hooks.final_hidden=[this](std::uint64_t begin,const Tensor& hidden,const Tensor* logits) {
            final_hidden(begin,hidden,logits);
        };
        if (dflash_features) hooks.layer_output=[this](std::uint32_t model,std::uint64_t begin,const Tensor& value,cudaStream_t stream) {
            dflash_features->capture(model,begin,value,stream);
        };
        if (window.layerwise_request) {
            window.layerwise_request->prepare_query(begin,rows,history_tokens);
            hooks.attention_boundary=&window.layerwise_request->boundary();
        }
        runner=std::make_unique<NativeLayerwiseQueryExecution>(context,*transaction,std::move(resources.activation),
            std::move(hooks),s.rope_delta,rope_axes==3?
                NativeQueryPromptInput{input,input_owner->vision.get(),visual_query && bool(p.backend_kv_pages)}:NativeQueryPromptInput{});
        if (state_bytes) {
            // Exact all-byte proof, with one admitted fixed staging range.
            // No whole-image temporary is required even for large GDN state.
            for (std::size_t offset=0;offset<state_bytes;) {
                const auto count=std::min<std::size_t>(state_bytes-offset,p.memory_kv_staging->size());
                auto destination=std::span(static_cast<std::byte*>(p.memory_kv_staging->data()),count);
                p.state_images->copy_to_host_range(p.state_store->physical_slot(s.state.write),offset,destination,p.compute_streams);
                p.device.synchronize();
                if (std::memcmp(destination.data(),static_cast<const std::byte*>(checkpoint->state->data())+offset,count))
                    throw std::logic_error("native layerwise source StateImage differs from the aligned checkpoint");
                offset+=count;
            }
        }
        if (checkpoint) {
            if (!checkpoint->canonical_source) {
                // A source-less pre-activation CP can be upgraded only while
                // its exact accepted branch/frontier and native State are live.
                if (checkpoint->identity.stamp.execution_history!=window.stamp.execution_history ||
                    checkpoint->identity.stamp.frontier!=begin)
                    throw std::logic_error("cross-branch native checkpoint lacks immutable canonical sources");
                checkpoint->canonical_source=p.freeze_canonical_source(s);
                if (checkpoint->layer_views.active()) {
                    checkpoint->layer_views.source_epoch=checkpoint->canonical_source->epoch;
                    checkpoint->layer_view_digest=checkpoint->layer_views.provenance_digest();
                }
            }
            checkpoint->canonical_source->validate();
            if (!window.canonical_source || window.canonical_source.get()!=checkpoint->canonical_source.get())
                throw std::logic_error("native Query has not restored its checkpoint's exact canonical/index source owner");
        }
        // Materialize the one original native composed input source. This is
        // input preparation only: no target layer, Mean-K, PF or draft work.
        // Probe and real Query both read this immutable, separately charged tape.
        if (rope_axes==3) while (runner->stage()==NativeQueryRunnerStage::Embedding)
            (void)runner->advance(context,input->token_ids);
        // Every tape/control/index/staging allocation and both native overlap
        // reservations precede the first physical mutation.
        KVLayerStripeWrite target(*p.text_kv_addresses,s.kv->text,0,p.text_kv_addresses->mapped_pages(s.kv->text),p.device,p.compute_streams);
        std::unique_ptr<KVLayerStripeWrite> auxiliary;
        if (p.backend_kv_pages) auxiliary=std::make_unique<KVLayerStripeWrite>(*p.backend_kv_addresses,*s.kv->backend,0,
            p.backend_kv_addresses->mapped_pages(*s.kv->backend),p.device,p.compute_streams);
        if (p.backend_kv_pages && p.kvmem_options.layerwise_mtp_history==kvmem::LayerwiseMtpHistory::UpstreamGlobal) {
            if (begin==history_tokens) {
                // The pinned global path needs no ranking/probe when all H
                // fits B. Restore all canonical IDs, including any cold ones.
                std::vector<std::uint32_t> all;
                for (std::uint32_t id=0;id<begin/64;++id) all.push_back(id);
                bind_auxiliary_selection(all);
            } else {
                run_private_probe(context,resources.frozen_index_host_bytes,resources.attention_scale);
                bind_auxiliary_selection(probe_history->selected);
            }
        }
        if (global_query && begin>history_tokens) {
            // Reuse the qualified same-Query TARGET probe, including exact GDN,
            // KV frontier and coordinate rollback. The all-layer score mean is
            // shared only by early target layers; MTP still follows its option.
            std::vector<std::uint32_t> early;
            for (auto model:model_layers) if (model<=15) early.push_back(model);
            if (!early.empty()) {
                if (!probe_history) run_private_probe(context,resources.frozen_index_host_bytes,resources.attention_scale);
                transaction->use_shared_history(identity,*probe_history,early);
                std::fprintf(stderr,"KVMEM_GLOBAL_QUERY source_h=%u target_layers=%zu shared_layers=%zu selected_pages=%zu probe_rows=%llu restored=1\n",
                    begin,model_layers.size(),early.size(),probe_history->selected.size(),
                    static_cast<unsigned long long>(probe_work.scored_query_rows));
            }
        }
        // A fresh Query creates a distinct accepted execution branch. All
        // target/auxiliary maps bind it even before a later CP captures bytes.
        pending_maps.source_epoch=next_canonical_epoch.fetch_add(1);
        window.layerwise_rewrite_pending=true;mutated=true;
        try {
            target.copy_native_pages();if (auxiliary) auxiliary->copy_native_pages();
            target.commit_unpublished_destination();if (auxiliary) auxiliary->commit_unpublished_destination();
            p.text_kv_addresses->ensure_mapped_to_tokens(s.kv->text,history_tokens+rows,p.compute_streams);
            if (p.backend_kv_pages) p.backend_kv_addresses->ensure_mapped_to_tokens(*s.kv->backend,
                auxiliary_tokens+rows+auxiliary_lead,p.compute_streams);
            p.bind_sequence_kv(s);
        } catch (...) { abort();throw; }
    }
    execution::PrefillContext* active_context=nullptr;
    kvmem::PageSoftmaxCuda& layer_scorer(std::uint32_t attention_layer) const {
        for (const auto& layer:source_layers) {
            const auto model=layer.model_layer;
            if (program.parameters.model.config().text.compact_layer_indices[model]!=attention_layer) continue;
            // Heads-TP assembles represented native Q in original global head
            // order on rank 0 before invoking the unchanged full-head scorer.
            const auto rank=program.parameters.text.tensor_parallel()?0:program.parameters.text.layers[model].rank;
            if (rank!=program.device.active_rank())
                throw std::logic_error("native current-Q scorer called outside its layer's owning rank");
            auto* selected=rank?program.memory_query_extra_scorers.at(rank-1).get():scorer;
            if (!selected) throw std::logic_error("native pipeline stage has no startup-admitted current-Q scorer");
            return *selected;
        }
        throw std::logic_error("native current-Q scorer received a foreign attention ordinal");
    }
    void verify_probe_state() const {
        auto& p=program;
        if (!checkpoint || !checkpoint->state || !p.memory_kv_staging)
            throw std::logic_error("native private probe has no exact retained source StateImage");
        for (std::size_t offset=0;offset<checkpoint->state_bytes();) {
            const auto count=std::min<std::size_t>(checkpoint->state_bytes()-offset,p.memory_kv_staging->size());
            auto bytes=std::span(static_cast<std::byte*>(p.memory_kv_staging->data()),count);
            p.state_images->copy_to_host_range(p.state_store->physical_slot(sequence.state.write),offset,bytes,p.compute_streams);
            p.device.synchronize();
            if (std::memcmp(bytes.data(),static_cast<const std::byte*>(checkpoint->state->data())+offset,count))
                throw std::logic_error("private probe source/rollback differs from its complete native StateImage");
            offset+=count;
        }
    }
    void run_private_probe(execution::PrefillContext& context,std::uint64_t frozen_limit,float scale) {
        auto& p=program;auto& s=sequence;
        const auto physical=p.text_kv_addresses->committed_frontier(s.kv->text);
        if (!checkpoint || physical%64 || p.text_kv_addresses->mapped_pages(s.kv->text)!=physical/64 ||
            std::uint64_t(physical)+rows>p.kvmem_window_tokens-64 ||
            frozen_keys->allocated_bytes()>frozen_limit)
            throw std::length_error("private probe requires the admitted original resident view and complete evaluation headroom");
        verify_probe_state();
        // Native prefill updates this shared round coordinate even without
        // final sampling. It belongs to the exact private rollback envelope.
        std::int32_t saved_rope_delta=0;
        CUDA_CHECK(cudaMemcpyAsync(&saved_rope_delta,p.io.rope_delta.data,4,cudaMemcpyDeviceToHost,p.device.stream));
        p.device.synchronize();
        const auto metadata_limit=frozen_limit-frozen_keys->allocated_bytes();
        probe_metadata=std::make_unique<kvmem::HostKvStorage>(metadata_limit);
        std::vector<kvmem::LayerwiseQueryGeometry> targets;
        const auto& config=p.parameters.model.config().text;
        for (const auto& layer:source_layers) targets.push_back({config.compact_layer_indices[layer.model_layer],
            config.attention->num_attention_heads,config.attention->num_key_value_heads,config.attention->head_dim,scale});
        auto restore=[&] {
            try {
                p.device.synchronize();
                const std::array<const std::byte*,1> source{static_cast<const std::byte*>(checkpoint->state->data())};
                p.state_images->copy_from_host_segments(source,checkpoint->state_bytes(),
                    p.state_store->physical_slot(s.state.write),p.compute_streams);
                p.device.synchronize();
                p.text_kv_addresses->destructive_truncate(s.kv->text,physical);
                ops::set_i32_scalar(p.io.rope_delta,saved_rope_delta,p.device.stream);
                p.bind_sequence_kv(s);verify_probe_state();
            } catch (...) {s.window.stamp.valid=false;throw;}
        };
        auto score=[&](const kvmem::RawKvStore& keys,kvmem::NativeCurrentLayerQuery q,const kvmem::QueryScoreFrame& frame) {
            return layer_scorer(q.layer).score_current_layer(keys,q,frame,p.device.stream);
        };
        // Only new unpublished suffix pages are written. The accepted aligned
        // history stripes, logical maps, index, counters, feedback, all draft
        // KV and speculative state remain untouched throughout the probe.
        auto prepare=[&] {
            p.text_kv_addresses->ensure_mapped_to_tokens(s.kv->text,physical+rows,p.compute_streams);
            p.bind_sequence_kv(s);p.state_store->begin_active_overwrite(s.state.write);
        };
        auto private_context=context;private_context.text_kv=p.text_kv_view(s);
        if (tile_limit) private_context.execution.prefill_chunk=std::min(private_context.execution.prefill_chunk,tile_limit);
        Tensor tensor_query;std::span<std::byte> tensor_host;
        if (p.parameters.text.tensor_parallel()) {
            tensor_query=runner->tensor_probe_query();tensor_host=runner->tensor_probe_staging();
        }
        const auto probe_started=std::chrono::steady_clock::now();
        const auto prior_work=probe_work;
        probe_history.emplace(native_layerwise_probe(private_context,input->token_ids,identity,physical,
            *policy,*frozen_keys,targets,[this]{return identity.history;},*probe_metadata,score,prepare,restore,probe_work,query_pins,
            p.parameters.text.tensor_parallel()?&tensor_query:nullptr,tensor_host,
            rope_axes==3?runner.get():nullptr,rope_axes==3?input:nullptr));
        if (p.kvmem_options.verify_transfers) {
            const auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-probe_started).count();
            std::fprintf(stderr,"KVMEM_LAYERWISE_PROBE evaluation_rows=%llu projected_target_rows=%llu scored_query_rows=%llu restored=1 elapsed_us=%lld source_h=%llu source_l=%u\n",
                static_cast<unsigned long long>(probe_work.evaluated_rows-prior_work.evaluated_rows),
                static_cast<unsigned long long>(probe_work.projected_target_rows-prior_work.projected_target_rows),
                static_cast<unsigned long long>(probe_work.scored_query_rows-prior_work.scored_query_rows),
                static_cast<long long>(elapsed),static_cast<unsigned long long>(identity.evaluation.begin),physical);
        }
    }
    void validate_owner(const execution::PrefillContext& context) const {
        if (!input_owner || !input || request.lifecycle!=Lifecycle::Prefilling || !request.prefill ||
            &*request.prefill!=input_owner || &request.prefill->prompt!=input ||
            sequence.lane>=program.max_concurrency || &program.requests[sequence.lane]!=&request ||
            &context.execution.device!=&program.device || &context.execution.parameters!=&program.parameters)
            throw std::logic_error("native layerwise Query public-input owner or native request identity changed");
    }
    kvmem::ExecutionView actual_view(std::uint32_t model,kvmem::MemoryStamp stamp) const {
        kvmem::ExecutionView view{stamp,{},0};
        for (auto id:pending_maps.layer(model).pages) {
            const auto& block=archive.canonical.blocks.at(id).block;
            view.blocks.push_back({block,view.visible_tokens});view.visible_tokens+=block.valid_tokens;
        }
        return view;
    }
    void bind_auxiliary_selection(const std::vector<std::uint32_t>& selected) {
        auto& p=program;const auto begin=static_cast<std::uint32_t>(identity.evaluation.begin);
        if (!p.backend_kv_pages || auxiliary_plan ||
            KvmemLayerViews::visible_tokens(selected,begin)!=history_tokens ||
            !std::is_sorted(selected.begin(),selected.end()) ||
            std::adjacent_find(selected.begin(),selected.end())!=selected.end())
            throw std::logic_error("native MTP history binding differs from the one selected target extent");
        auto aux=archive.canonical;
        aux.resident.assign(pending_maps.auxiliary_pages.begin(),pending_maps.auxiliary_pages.end());
        aux.stamp.view_version=pending_maps.auxiliary_view_version;
        const auto model=static_cast<std::uint32_t>(p.parameters.model.config().text.layer_types.size());
        const kvmem::LayerwiseMemoryCatalog catalog(archive.descriptor,{{model,aux}});
        std::vector<std::uint64_t> ids(selected.begin(),selected.end());
        auxiliary_plan=std::make_unique<kvmem::LayerWorkingSetPlan>(catalog.plan_layer({model,aux.stamp,ids,{},
            {p.kvmem_window_tokens,std::uint64_t(rows)+auxiliary_lead,p.kvmem_window_tokens,p.memory_retained_budget}}));
    }
    void rebuild_auxiliary_boundary(execution::PrefillContext& context) {
        if (auxiliary_boundary_ready) throw std::logic_error("native MTP prefix boundary was rebuilt twice");
        auto& p=program;const auto begin=static_cast<std::uint32_t>(identity.evaluation.begin);
        if (!begin) {auxiliary_boundary_ready=true;return;}
        if (!auxiliary_boundary_record || !auxiliary_restored || auxiliary_tokens%64 ||
            !sequence.tail_hidden_valid || sequence.tail_hidden.ne[1]!=1)
            throw std::logic_error("native MTP boundary lost its exact prefix hidden/own canonical record");
        auto& pool=p.backend_kv_pages->physical_pool();
        const auto layout=plan_host_kv_page_layout(pool.geometry());
        const auto offset=plan_host_kv_page_layout(p.text_kv_pages->physical_pool().geometry()).page_stride;
        const auto scratch_slot=auxiliary_tokens/64;
        KVLayerStripeWrite::require_unpublished_destination(*p.backend_kv_addresses,*sequence.kv->backend,pool,scratch_slot+1);
        const std::array scratch{p.backend_kv_addresses->physical_page(*sequence.kv->backend,scratch_slot)};
        const std::array inputs{static_cast<const std::byte*>(p.memory_kv_staging->data())};
        const std::array outputs{static_cast<std::byte*>(p.memory_kv_staging->data())};
        // The scratch page is the unpublished first Query page, so no extra
        // physical capacity or selected-history row is introduced. Later real
        // MTP Query rows replace its live columns before any attention reads.
        auxiliary_boundary_record.read(offset,p.memory_kv_staging->data(),layout.page_stride);
        pool.copy_from_host_records(inputs,{},scratch,layout,p.compute_streams);p.device.synchronize();
        auto ids=auxiliary_ids.slice(0,0,1),positions=auxiliary_positions.slice(0,0,1);
        auto rope=Tensor(auxiliary_rope.data,DType::I32,{1,dimension(rope_axes)});
        const auto token=input->token_ids.at(begin);
        cache_host[0]=static_cast<std::int32_t>(auxiliary_tokens+63);
        for (std::uint32_t axis=0;axis<rope_axes;++axis)
            rope_host[axis]=rope_axes==3?input->positions.at(std::size_t(axis)*input->token_ids.size()+begin-1):
                static_cast<std::int32_t>(begin-1)+sequence.rope_delta;
        CUDA_CHECK(cudaMemcpyAsync(ids.data,&token,sizeof(token),cudaMemcpyHostToDevice,p.device.stream));
        CUDA_CHECK(cudaMemcpyAsync(positions.data,cache_host.data(),4,cudaMemcpyHostToDevice,p.device.stream));
        CUDA_CHECK(cudaMemcpyAsync(rope.data,rope_host.data(),4*rope_axes,cudaMemcpyHostToDevice,p.device.stream));
        execution::TextContext card(p.device,p.parameters,p.work,context.text_kv,context.execution.linear_attention,
            p.io,p.prefill_hidden,p.prefill_chunk,begin,context.mtp_kv,&context.text_cache,context.mtp_cache);
        card.set_expert_runtime(p.experts.get());card.set_rope_yarn(p.rope_yarn);card.set_mtp_attention_window(p.mtp_attention_window);
        execution::configure_text_card(card, context.execution, nullptr, nullptr,
                                       context.state_source_slot, context.state_destination_slot, 0);
        card.set_stage_runtime(context.execution.stages);
        Tensor composed;const Tensor* embedding=nullptr;
        if (visual_query) {
            composed=auxiliary_embeddings.slice(1,0,1);
            runner->copy_composed_embeddings(begin,1,composed);embedding=&composed;
        }
        card.query_mtp_prefill(ids,sequence.tail_hidden,positions,rope,{auxiliary_tokens+64,auxiliary_tokens+64},false,
            nullptr,nullptr,nullptr,embedding);
        pool.copy_to_host_records(scratch,outputs,{},layout,p.compute_streams);p.device.synchronize();
        auxiliary_boundary_record.write(offset,p.memory_kv_staging->data(),layout.page_stride);
        auxiliary_boundary_record.seal();
        const auto id=begin/64-1;archive.records.at(id)=auxiliary_boundary_record.source();
        const auto selected=std::lower_bound(pending_maps.auxiliary_pages.begin(),pending_maps.auxiliary_pages.end(),id);
        if (selected!=pending_maps.auxiliary_pages.end() && *selected==id) {
            const auto slot=static_cast<std::uint32_t>(selected-pending_maps.auxiliary_pages.begin());
            pool.copy_page(scratch.front(),p.backend_kv_addresses->physical_page(*sequence.kv->backend,slot),p.compute_streams);
            if (const auto* raw = context.mtp_kv.raw_key_pages(0)) {
                const auto cache = context.mtp_kv.layer_view(0);
                ops::materialize_compact_keys(*raw, cache.k_pages, cache.k_scale_pages,
                    cache.storage, cache.block_table, slot * kPagedKVPageSize, kPagedKVPageSize, p.device.stream);
            }
            p.device.synchronize();
        }
        auxiliary_boundary_ready=true;
    }
    void final_hidden(std::uint64_t begin,const Tensor& hidden,const Tensor* logits) {
        if (!active_context) throw std::logic_error("native Query final hidden escaped its finite context");
        auto& context=*active_context;auto& p=program;const auto n=static_cast<std::uint32_t>(hidden.ne[1]);
        if (logits) {
            execution::gather_logprobs(context.execution,logits->view({logits->ne[0],1,1}),context.sampling,nullptr);
            if (context.readout_count>0) ops::readout_logprobs(*logits,p.io.readout_ids,context.readout_count,
                dimension(p.parameters.model.resources().public_token_count),p.io.readout_values,p.device.stream);
            ops::set_i32_scalar(p.io.pos,dimension(identity.evaluation.end),p.device.stream);
            ops::set_i32_scalar(p.io.rope_pos,static_cast<std::int32_t>(identity.evaluation.end)+sequence.rope_delta,p.device.stream);
            if (context.sampling) ops::sample(*logits,p.io.token,dimension(p.parameters.model.resources().public_token_count),
                context.sampling,p.io.pos,ops::kSamplePurposePrefill,p.work,p.device.stream);
            else ops::argmax(*logits,p.io.token,dimension(p.parameters.model.resources().public_token_count),p.device.stream);
        }
        if (dflash_features) dflash_features->append(context,begin,n);
        if (!p.backend_kv_pages) return;
        if (!auxiliary_restored) {
            if (!auxiliary_plan)
                throw std::logic_error("native MTP cannot consume hidden rows before its explicit history selection");
            auto current=archive.canonical;current.resident.assign(pending_maps.auxiliary_pages.begin(),pending_maps.auxiliary_pages.end());
            current.stamp.view_version=pending_maps.auxiliary_view_version;
            const auto offset=plan_host_kv_page_layout(p.text_kv_pages->physical_pool().geometry()).page_stride;
            const auto view=restore_native_layer_stripe(archive,current,*auxiliary_plan,p.backend_kv_pages->physical_pool(),
                *p.backend_kv_addresses,*sequence.kv->backend,p.device,p.compute_streams,*p.memory_kv_staging,offset,
                p.kvmem_options.verify_transfers,p.backend_kv_cache()->storage(),
                &pending_maps.auxiliary_rope_moves,p.kvmem_options.rope_reuse_limit(p.kv_storage));
            pending_maps.auxiliary_pages.clear();for (const auto& item:view.blocks) pending_maps.auxiliary_pages.push_back(static_cast<std::uint32_t>(item.block.id));
            pending_maps.auxiliary_view_version=view.stamp.view_version;
            pending_maps.auxiliary_removed_tokens=static_cast<std::uint32_t>(identity.evaluation.begin)-auxiliary_tokens;
            auxiliary_restored=true;
            rebuild_auxiliary_boundary(context);
        }
        auto ids=auxiliary_ids.slice(0,0,dimension(n));
        auto positions=auxiliary_positions.slice(0,0,dimension(n));
        auto rope=Tensor(auxiliary_rope.data,DType::I32,{dimension(n),dimension(rope_axes)});
        const auto prompt_columns=n-(logits?1u:0u);
        if (prompt_columns) CUDA_CHECK(cudaMemcpyAsync(ids.data,input->token_ids.data()+begin+1,
            std::size_t(prompt_columns)*sizeof(TokenId),cudaMemcpyHostToDevice,p.device.stream));
        if (logits) CUDA_CHECK(cudaMemcpyAsync(ids.slice(0,dimension(n)-1,1).data,p.io.token.data,sizeof(TokenId),cudaMemcpyDeviceToDevice,p.device.stream));
        for (std::uint32_t i=0;i<n;++i) {
            cache_host[i]=static_cast<std::int32_t>(auxiliary_tokens+begin-identity.evaluation.begin+i);
            for (std::uint32_t axis=0;axis<rope_axes;++axis)
                rope_host[std::size_t(axis)*n+i]=rope_axes==3?
                    input->positions.at(std::size_t(axis)*input->token_ids.size()+begin+i):
                    static_cast<std::int32_t>(begin+i)+sequence.rope_delta;
        }
        CUDA_CHECK(cudaMemcpyAsync(positions.data,cache_host.data(),std::size_t(n)*4,cudaMemcpyHostToDevice,p.device.stream));
        CUDA_CHECK(cudaMemcpyAsync(rope.data,rope_host.data(),std::size_t(n)*4*rope_axes,cudaMemcpyHostToDevice,p.device.stream));
        execution::TextContext card(p.device,p.parameters,p.work,context.text_kv,context.execution.linear_attention,
            p.io,p.prefill_hidden,p.prefill_chunk,static_cast<std::uint32_t>(begin),context.mtp_kv,&context.text_cache,context.mtp_cache);
        card.set_expert_runtime(p.experts.get());card.set_rope_yarn(p.rope_yarn);card.set_mtp_attention_window(p.mtp_attention_window);
        execution::configure_text_card(card, context.execution, context.sampling,
                                       context.draft_sampling, context.state_source_slot,
                                       context.state_destination_slot, input_owner->initial_mtp_extent);
        card.set_stage_runtime(context.execution.stages);
        Tensor composed;const Tensor* embedding=nullptr;
        if (visual_query) {
            composed=auxiliary_embeddings.slice(1,0,dimension(n));
            // Embed actual shifted IDs first, including the final generated
            // token. Every prompt column is overwritten with its exact original
            // native composed embedding; visual placeholder IDs never stand in
            // for an image embedding.
            card.query_embed(ids,composed);
            if (prompt_columns) runner->copy_composed_embeddings(begin+1,prompt_columns,
                composed.slice(1,0,dimension(prompt_columns)));
            embedding=&composed;
        }
        const auto visible=static_cast<std::uint32_t>(auxiliary_tokens+begin-identity.evaluation.begin+n);
        if (logits && input_owner->initial_mtp_extent) {
            Tensor draft0=p.io.mtp->draft_tokens.slice(0,0,1),output=p.io.logits.slice(1,0,1);
            card.query_mtp_prefill(ids,hidden,positions,rope,{visible,visible},true,&p.io.mtp->ar_hidden,&output,&draft0,embedding);
            auto position=p.io.mtp->position.slice(0,0,1);
            ops::set_i32_scalar(position,static_cast<std::int32_t>(visible)-1,p.device.stream);
            ops::set_i32_scalar(p.io.rope_delta,sequence.rope_delta+static_cast<std::int32_t>(pending_maps.auxiliary_removed_tokens),p.device.stream);
            for (std::uint32_t i=1;i<input_owner->initial_mtp_extent;++i) {
                auto scope=p.work.scope();Tensor next=p.work.alloc(DType::BF16,{dimension(p.parameters.model.config().text.hidden_size),1});
                auto previous=p.io.mtp->draft_tokens.slice(0,static_cast<std::int32_t>(i)-1,1);
                auto next_token=p.io.mtp->draft_tokens.slice(0,static_cast<std::int32_t>(i),1);
                card.mtp_forward_ar_step(previous,p.io.mtp->ar_hidden,position,{visible+i,visible+i},next,output,next_token);
                CUDA_CHECK(cudaMemcpyAsync(p.io.mtp->ar_hidden.data,next.data,next.bytes(),cudaMemcpyDeviceToDevice,p.device.stream));
                ops::increment_i32_scalar(position,p.device.stream);
            }
            ops::set_i32_scalar(p.io.rope_delta,sequence.rope_delta+static_cast<std::int32_t>(identity.evaluation.begin-history_tokens),p.device.stream);
        } else card.query_mtp_prefill(ids,hidden,positions,rope,{visible,visible},false,nullptr,nullptr,nullptr,embedding);
    }
    void abort() noexcept {
        if (accepted || invalid) return;
        if (runner) runner->abort();
        try { program.device.synchronize(); } catch (...) {}
        // The native request's private PF matrix can borrow the sole Program
        // Query supplement. Retire it before the outer work slot releases;
        // otherwise a failed request could overlap the next owner's credit.
        if (sequence.window.layerwise_request) sequence.window.layerwise_request->abort();
        if (mutated) { sequence.window.stamp.valid=false;sequence.window.layerwise_rewrite_pending=true; }
        if (transaction) transaction->abort();invalid=true;
    }
};

NativeLayerwiseProgramQuery::NativeLayerwiseProgramQuery(ProgramImpl& p,SequenceState& s,RequestControl& r,
    execution::PrefillContext& context,std::uint64_t id,std::shared_ptr<KvmemPrefixCheckpoint> source,
    NativeLayerwiseQueryResources resources)
    :impl_(std::make_unique<Impl>(p,s,r,context,id,std::move(source),std::move(resources))) {}
NativeLayerwiseProgramQuery::~NativeLayerwiseProgramQuery() {
    if (!impl_) return;abort();
    auto& program=impl_->program;const auto lease=impl_->work_identity;
    impl_->sequence.window.execution_auxiliary_bytes=0;
    // Destroy every sealed source/staging account BEFORE a waiter may acquire
    // the same complete Query resources or startup-owned device slab.
    impl_.reset();
    if (program.layerwise_query_work.owns(lease)) program.layerwise_query_work.release(lease);
}
bool NativeLayerwiseProgramQuery::complete() const noexcept { return impl_->runner->complete(); }
kvmem::LayerwiseQueryWork NativeLayerwiseProgramQuery::work() const noexcept { return impl_->transaction->work(); }
std::uint64_t NativeLayerwiseProgramQuery::scored_rows() const noexcept {return impl_->scored_rows;}
NativeLayerwiseProbeWork NativeLayerwiseProgramQuery::probe_work() const noexcept {return impl_->probe_work;}
NativeQueryRunnerStep NativeLayerwiseProgramQuery::advance(execution::PrefillContext& context) {
    auto& p=*impl_;p.validate_owner(context);
    if (p.accepted || p.invalid) throw std::logic_error("native Program Query is already closed");
    p.active_context=&context;
    try { const auto result=p.runner->advance(context,p.input->token_ids);p.active_context=nullptr;return result; }
    catch (...) { p.active_context=nullptr;p.abort();throw; }
}
void NativeLayerwiseProgramQuery::accept() {
    auto& q=*impl_;auto& p=q.program;auto& s=q.sequence;auto& window=s.window;
    if (q.accepted || q.invalid || !q.runner->complete() || !window.layerwise_rewrite_pending ||
        q.transaction->phase()!=kvmem::LayerwiseRequestPhase::AwaitingAcceptance ||
        (p.backend_kv_pages && (!q.auxiliary_restored || !q.auxiliary_boundary_ready)) ||
        (q.dflash_features && !q.dflash_features->complete()))
        throw std::logic_error("native Program Query cannot publish incomplete target/GDN/auxiliary work");
    try {
        p.device.synchronize();
        auto maps=q.pending_maps;const auto begin=static_cast<std::uint32_t>(q.identity.evaluation.begin);
        const auto end=static_cast<std::uint32_t>(q.identity.evaluation.end);
        maps.accepted_target_append(begin,end);if (maps.has_auxiliary) maps.accepted_auxiliary_append(begin,end);
        maps.validate(end);
        // Prepare metadata privately before exposing native accepted coverage.
        auto stamp=window.stamp;stamp.frontier=end;++stamp.history_revision;++stamp.view_version;
        auto graph=kvmem::prepare_graph_accept(window.graph,window.graph.accepted_through,end,{},32u<<20);
        std::vector<kvmem::LayerMemorySnapshot> accepted;
        for (const auto& layer:maps.target) {
            kvmem::MemorySnapshot snapshot;snapshot.stamp=stamp;snapshot.stamp.view_version=layer.view_version;
            for (std::uint32_t id=0;id<kv_pages_for_tokens(end);++id) {
                const auto count=valid_columns(id,end);
                snapshot.blocks.push_back({{stamp.session,id,std::uint64_t(id)*64,count,count,0},id<q.archive.canonical.blocks.size()?count:0});
            }
            snapshot.resident.assign(layer.pages.begin(),layer.pages.end());accepted.push_back({layer.model_layer,std::move(snapshot)});
        }
        q.policy->register_append(q.rows);
        p.copy_tail(s,q.runner->tail_hidden());p.device.synchronize();
        p.text_kv_addresses->commit_frontier(s.kv->text,q.history_tokens+q.rows);
        p.text_kv_addresses->destructive_truncate(s.kv->text,q.history_tokens+q.rows);
        if (p.backend_kv_pages) {
            p.backend_kv_addresses->commit_frontier(*s.kv->backend,q.auxiliary_tokens+q.rows);
            // The native draft IDs already live in round storage. Release AR
            // scratch before the accepted Query can be checkpointed or forked.
            p.backend_kv_addresses->destructive_truncate(*s.kv->backend,q.auxiliary_tokens+q.rows);
        }
        window.layer_views=std::move(maps);window.pages=window.layer_views.target.front().pages;
        if (q.auxiliary_boundary_record) {
            const auto id=begin/64-1;
            window.archive.at(id)=std::move(q.auxiliary_boundary_record);
            window.execution_auxiliary_bytes=0;
            window.host_versions.at(id)=64;
        }
        window.canonical_source.reset();
        window.removed_tokens=end-(q.history_tokens+q.rows);window.stamp=stamp;
        window.selector=std::move(q.policy);window.statistics_frontier=end;window.graph=std::move(graph);
        window.query_capture=false;window.query_replayed=false;window.query_replay_active=false;
        window.query_tokens=0;window.query_sums.clear();for (auto& rows:window.query_rows) rows.clear();
        s.text_kv_valid=end;if (p.backend_kv_pages) {s.mtp_kv_valid=end;s.mtp_draft_count=q.input_owner->initial_mtp_extent;}
        if (q.dflash_features) {s.dflash_context_frontier=end;s.dflash_context_floor=0;}
        p.settle_state_fork(s);window.layerwise_rewrite_pending=false;
        if (window.layerwise_request) window.layerwise_request->accept_query(stamp);
        q.transaction->accepted(q.identity,std::move(accepted));
        q.request.prefill->cursor=end;q.accepted=true;
    } catch (...) { q.abort();throw; }
}
void NativeLayerwiseProgramQuery::abort() noexcept { if (impl_) impl_->abort(); }
void ProgramImpl::begin_layerwise_query(SequenceState& sequence,RequestControl& request,
    execution::PrefillContext& context,std::uint64_t id,std::shared_ptr<KvmemPrefixCheckpoint> checkpoint,
    NativeLayerwiseQueryResources resources) {
    if (!request.prefill || request.prefill->layerwise_query || sequence.window.layerwise_rewrite_pending)
        throw std::logic_error("native Program Query owner is already active");
    const NativeQueryWorkIdentity lease{sequence.lane,lane_epochs.at(sequence.lane),id};
    if (!layerwise_query_work.acquire(lease))
        throw kvmem::MemoryError(kvmem::MemoryErrorCode::Pending,"another request owns the Program Query work slot");
    try {
        sequence.window.execution_checkpoint = checkpoint;
        request.prefill->layerwise_query=std::make_unique<NativeLayerwiseProgramQuery>(*this,sequence,request,context,
            id,std::move(checkpoint),std::move(resources));
    } catch (...) {sequence.window.execution_auxiliary_bytes=0;layerwise_query_work.release(lease);throw;}
}

std::uint64_t NativeLayerwiseMtpBoundary::next_source_epoch() {
    return next_canonical_epoch.fetch_add(1);
}

kvmem::LayerwiseMemoryCatalog ProgramImpl::layerwise_catalog(SequenceState& sequence) {
    if (!sequence.kv || sequence.window.layerwise_rewrite_pending)
        throw std::logic_error("native layerwise catalog requires accepted complete coverage");
    WindowMemoryBackend backend(*this,sequence,sequence.text_kv_valid);
    auto& maps=sequence.window.layer_views;
    if (!maps.active()) {
        std::vector<std::uint32_t> models,resident;
        const auto& types=parameters.model.config().text.layer_types;
        for (std::uint32_t model=0;model<types.size();++model) if (types[model]==MixerKind::FullAttention) models.push_back(model);
        for (auto id:backend.snapshot().resident) resident.push_back(static_cast<std::uint32_t>(id));
        maps.initialize(models,resident,sequence.window.stamp.view_version,sequence.text_kv_valid,bool(backend_kv_pages));
    }
    const auto extent=maps.validate(sequence.text_kv_valid);
    if (maps.feedback) {
        std::vector<std::uint32_t> models;for (const auto& layer:maps.target) models.push_back(layer.model_layer);
        maps.feedback->validate(sequence.window.stamp.session,sequence.text_kv_valid,models);
    }
    if (extent!=text_kv_addresses->committed_frontier(sequence.kv->text))
        throw std::logic_error("native layerwise catalog differs from physical accepted coverage");
    std::vector<kvmem::LayerMemorySnapshot> layers;
    for (const auto& map:maps.target) {
        auto snapshot=backend.snapshot();snapshot.stamp.view_version=map.view_version;
        snapshot.resident.assign(map.pages.begin(),map.pages.end());layers.push_back({map.model_layer,std::move(snapshot)});
    }
    return {backend.descriptor(),std::move(layers)};
}

std::shared_ptr<const NativeCanonicalHistoryVersion> ProgramImpl::freeze_canonical_source(SequenceState& sequence) {
    return freeze_canonical_source(sequence,nullptr);
}
std::shared_ptr<const NativeCanonicalHistoryVersion> ProgramImpl::freeze_canonical_source(
    SequenceState& sequence,NativeSourceVersionCharge* admitted) {
    auto& window=sequence.window;const auto frontier=sequence.text_kv_valid;
    if (!frontier || window.layerwise_rewrite_pending || !window.source_versions ||
        frontier!=window.statistics_frontier || !window.statistics)
        throw std::logic_error("immutable native source requires an admitted complete accepted prefix");
    if (window.canonical_source && window.canonical_source->frontier==frontier) {
        window.canonical_source->validate();return window.canonical_source;
    }
    WindowMemoryBackend backend(*this,sequence,frontier);
    auto descriptor=backend.descriptor();const auto pages=kv_pages_for_tokens(frontier);
    const auto estimate=sizeof(NativeCanonicalHistoryVersion)+64+NativeCanonicalHistoryVersion::descriptor_bytes(descriptor)+
        std::uint64_t(pages)*(sizeof(kvmem::HostKvRecord)+sizeof(std::uint32_t))+window.statistics->allocated_bytes();
    if (admitted && admitted->account()!=window.source_versions)
        throw std::logic_error("native canonical source credit belongs to another Program account");
    auto charge=admitted?admitted->split(estimate):window.source_versions->reserve(estimate);
    archive_memory_window(sequence);
    auto version=std::make_shared<NativeCanonicalHistoryVersion>();version->descriptor=std::move(descriptor);
    version->accepted=window.stamp;version->frontier=frontier;
    version->epoch=window.layer_views.active() && window.layer_views.source_epoch?
        window.layer_views.source_epoch:next_canonical_epoch.fetch_add(1);
    version->records.reserve(pages);version->valid_tokens.reserve(pages);
    for (std::uint32_t id=0;id<pages;++id) {
        const auto valid=valid_columns(id,frontier);
        if (!window.archive[id] || window.host_versions[id]!=valid)
            throw std::logic_error("immutable native source lacks complete sealed canonical bytes");
        // The spill path leaves the accepted partial page writable for ordinary
        // appends. This version freezes its complete accepted image; fork() makes
        // subsequent writes detach before changing any checkpoint-owned bytes.
        window.archive[id].seal();
        version->records.push_back(window.archive[id].fork());version->valid_tokens.push_back(valid);
    }
    version->mean_index=window.statistics->fork_mean_prefix(frontier);
    charge.shrink(version->metadata_bytes());version->charge=std::move(charge);version->validate();
    window.canonical_source=version;if (window.layer_views.active()) window.layer_views.source_epoch=version->epoch;
    return version;
}

void ProgramImpl::begin_layerwise_request(SequenceState& sequence,RequestControl& request,std::uint64_t id,
    kvmem::LayerwiseRequestEnvelope envelope,NativeLayerwiseRequestOptions options) {
    if (sequence.window.layerwise_request || sequence.window.layerwise_rewrite_pending)
        throw std::logic_error("native layerwise request is already active");
    // A fresh history has not passed through a transfer/checkpoint bridge yet.
    // Establish its accepted native identity before the request validates its
    // owner. This only initializes an absent session; an invalidated existing
    // session still fails and cannot be revived by a resource-admission retry.
    WindowMemoryBackend accepted(*this,sequence,sequence.text_kv_valid);
    std::shared_ptr<NativeLayerwiseAdmission> admitted;
    if (auto* transaction=std::get_if<MaterializationTransaction>(&context_transaction_);
        transaction && transaction->destination.value==sequence.lane && transaction->memory_history &&
        transaction->memory_history->work) {
        admitted=transaction->memory_history->work->layerwise_admission;
        if (!admitted) throw std::logic_error("public native input has no complete Waiting resource owner");
    }
    sequence.window.layerwise_request=std::make_unique<NativeLayerwiseRequest>(*this,sequence,request,id,
        std::move(envelope),std::move(options),std::move(admitted));
}

// One private stream/event per in-flight request, bounded by max_concurrency.
// It borrows neither the shared Host staging nor model scratch across a yield.
class NativeLayerwiseResidentPressure final : public NativeLayerwisePressure {
public:
    NativeLayerwiseResidentPressure(ProgramImpl& program,SequenceState& sequence,
        NativeSourceVersionCharge metadata)
        : p_(program),sequence_(sequence),metadata_(std::move(metadata)),
          source_(sequence.window.stamp),epoch_(p_.lane_epochs.at(sequence.lane)),
          address_(sequence.kv->text),producer_(p_.device),done_(p_.device) {
        const auto* flag=std::getenv("NINFER_TIME_LAYER_REFRESH");timed_=flag && flag[0]=='1';
        if (timed_) started_=phase_=LayerRestoreTrace::Clock::now();
        DeviceBinding binding(p_.device.rank(0).device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking));
    }
    ~NativeLayerwiseResidentPressure() override {
        if (stream_) {
            DeviceBinding binding(p_.device.rank(0).device);
            // Also covers partial submission/failed event recording in begin().
            (void)cudaStreamSynchronize(stream_);(void)cudaStreamDestroy(stream_);
        }
        if (mutated_ && !published_) {
            sequence_.window.stamp.valid=false;
            sequence_.window.layerwise_rewrite_pending=false;
        }
        if (timed_)
            std::fprintf(stderr,"REFRESH_RESIDENT lane=%u frontier=%llu complete=%d archive_ms=%.3f plan_ms=%.3f cow_ms=%.3f submit_ms=%.3f publish_ms=%.3f active_ms=%.3f elapsed_ms=%.3f wait_ms=%.3f batches=%llu pages=%llu bytes=%llu polls=%llu\n",
                sequence_.lane,(unsigned long long)source_.frontier,published_,archive_ms_,plan_ms_,cow_ms_,submit_ms_,publish_ms_,
                archive_ms_+plan_ms_+cow_ms_+submit_ms_+publish_ms_,LayerRestoreTrace::elapsed(started_),wait_ms_,
                (unsigned long long)copies_.batches,(unsigned long long)copies_.pages,
                (unsigned long long)copies_.bytes,(unsigned long long)polls_);
    }
    void begin(const std::vector<kvmem::LayerwisePressureChoice>& choices) {
        auto& window=sequence_.window;
        if (window.layerwise_rewrite_pending || !window.layer_views.active() ||
            choices.size()!=window.layer_views.target.size() || p_.backend_kv_pages)
            throw std::logic_error("resident Pressure requires an accepted complete target-only boundary");
        p_.archive_memory_window(sequence_);archive_ms_=lap();
        const auto catalog=p_.layerwise_catalog(sequence_);
        WindowMemoryBackend backend(p_,sequence_,sequence_.text_kv_valid);
        const auto descriptor=backend.descriptor();
        std::vector<kvmem::LayerWorkingSetSelection> selections;
        for (const auto& choice:choices) {
            const auto& source=catalog.snapshot(choice.model_layer);
            if (choice.candidates!=source.resident ||
                !std::includes(source.resident.begin(),source.resident.end(),choice.selected.begin(),choice.selected.end()) ||
                (sequence_.text_kv_valid%64 && (choice.selected.empty() || choice.selected.back()!=sequence_.text_kv_valid/64)))
                throw std::logic_error("resident Pressure changed its resident source or partial tail");
            selections.push_back({choice.model_layer,source.stamp,choice.selected,choice.fixed,
                {p_.kvmem_window_tokens,0,p_.kvmem_window_tokens,p_.memory_retained_budget}});
        }
        const auto planned=catalog.plan(selections);
        auto& pool=p_.text_kv_pages->physical_pool();
        std::vector<NativeResidentStripe> recipes;
        std::vector<CompactPageMoves> movements;
        const bool native=p_.kvmem_options.layerwise_compact_rope && !p_.kvmem_options.compact_rope_bf16_source;
        maps_=window.layer_views;
        for (const auto& plan:planned.layers) {
            recipes.push_back(plan_native_resident_stripe(descriptor,catalog.snapshot(plan.model_layer),plan,pool,p_.kv_storage));
            if (native) {
                const auto& accepted=window.layer_views.layer(plan.model_layer);
                std::vector<std::uint32_t> chosen;
                for (const auto& item:plan.plan.next.blocks) chosen.push_back(item.block.id);
                auto moves=plan_compact_page_moves(accepted.pages,chosen,accepted.rope_moves,p_.kvmem_options.rope_reuse_limit(p_.kv_storage));
                maps_.layer(plan.model_layer).rope_moves=moves.counts;
                movements.push_back(std::move(moves));
            }
            // These maps remain private until the event has completed.
            maps_.restored(plan.model_layer,plan.plan.next);
        }
        extent_=static_cast<std::uint32_t>(maps_.validate(sequence_.text_kv_valid));
        pages_=maps_.target.front().pages;
        const auto held=sizeof(*this)+maps_.allocated_bytes()-(maps_.feedback?maps_.feedback->allocated_bytes():0)+
            pages_.capacity()*sizeof(std::uint32_t);
        if (held>metadata_.bytes()) throw std::length_error("resident Pressure exceeded its admitted metadata");
        plan_ms_=lap();
        KVLayerStripeWrite writer(*p_.text_kv_addresses,address_,0,
            p_.text_kv_addresses->mapped_pages(address_),p_.device,p_.compute_streams);
        window.layerwise_rewrite_pending=true;mutated_=true;
        writer.copy_native_pages();writer.commit_unpublished_destination();
        cow_ms_=lap();
        // COW publication uploads the table on the producing stream. The copy
        // stream must wait for that boundary, but never borrows a peer's stream.
        producer_.record(p_.compute_streams[0]);producer_.wait(stream_);
        for (std::size_t i=0;i<recipes.size();++i) {
            const auto& recipe=recipes[i];
            if (!native) {
                submit_native_resident_stripe(recipe,pool,*p_.text_kv_addresses,address_,RankStreams(stream_),timed_?&copies_:nullptr);
                continue;
            }
            const auto& key=recipe.compact_keys.value();
            std::vector<std::size_t> key_planes{key.key,key.raw};
            if (key.scale!=SIZE_MAX) key_planes.push_back(key.scale);
            const auto& moves=movements[i];
            const auto& ids=maps_.layer(planned.layers[i].model_layer).pages;
            transfer_compact_pages(moves,recipe.planes,key_planes,pool,*p_.text_kv_addresses,address_,RankStreams(stream_),
                p_.memory_kv_staging.get(),[&](std::uint32_t dst,std::size_t off,void* ptr,std::size_t len) {
                    window.archive.at(ids.at(dst)).read(off,ptr,len);
                });
            const auto begin=moves.first_changed*page_tokens;
            if (begin<recipe.visible_tokens)
                ops::materialize_compact_keys(pool.plane(key.raw),pool.plane(key.key),key.scale==SIZE_MAX?Tensor{}:pool.plane(key.scale),
                    key.storage,p_.text_kv_addresses->device_page_table(address_),begin,recipe.visible_tokens-begin,stream_);
        }
        done_.record(stream_);submitted_=true;submit_ms_=lap();
    }
    bool ready() const override {
        ++polls_;return submitted_ && done_.ready();
    }
    void wait() override {
        const auto start=timed_?LayerRestoreTrace::Clock::now():LayerRestoreTrace::Clock::time_point{};
        if (!submitted_) throw std::logic_error("resident Pressure has no completion fence");
        done_.synchronize();if (timed_) wait_ms_+=LayerRestoreTrace::elapsed(start);
    }
    void finish() override {
        if (published_ || !ready() || source_!=sequence_.window.stamp ||
            epoch_!=p_.lane_epochs.at(sequence_.lane) || !sequence_.kv ||
            !(address_==sequence_.kv->text) || sequence_.text_kv_valid!=source_.frontier)
            throw std::logic_error("resident Pressure lost its exact accepted owner before publication");
        const auto start=timed_?LayerRestoreTrace::Clock::now():LayerRestoreTrace::Clock::time_point{};
        KVLayerStripeWrite::require_unpublished_destination(*p_.text_kv_addresses,address_,
            p_.text_kv_pages->physical_pool(),static_cast<std::uint32_t>(pages_.size()));
        p_.text_kv_addresses->commit_frontier(address_,extent_);
        p_.text_kv_addresses->destructive_truncate(address_,extent_);
        auto& window=sequence_.window;
        window.layer_views=std::move(maps_);window.pages=std::move(pages_);
        window.removed_tokens=sequence_.text_kv_valid-extent_;
        ++window.stamp.view_version;++window.swaps;
        window.layerwise_rewrite_pending=false;
        p_.bind_sequence_kv(sequence_);published_=true;
        if (timed_) publish_ms_=LayerRestoreTrace::elapsed(start);
    }
private:
    double lap() {
        if (!timed_) return 0;
        const auto elapsed=LayerRestoreTrace::elapsed(phase_);phase_=LayerRestoreTrace::Clock::now();return elapsed;
    }
    ProgramImpl& p_;SequenceState& sequence_;
    NativeSourceVersionCharge metadata_;
    kvmem::MemoryStamp source_;
    std::uint64_t epoch_;
    KVAddressSpaceHandle address_;
    CudaCompletionEvent producer_,done_;
    cudaStream_t stream_=nullptr;
    KvmemLayerViews maps_;
    std::vector<std::uint32_t> pages_;
    std::uint32_t extent_=0;
    bool timed_=false,mutated_=false,submitted_=false,published_=false;
    mutable std::uint64_t polls_=0;
    LayerRestoreTrace copies_;
    LayerRestoreTrace::Clock::time_point started_,phase_;
    double archive_ms_=0,plan_ms_=0,cow_ms_=0,submit_ms_=0,publish_ms_=0,wait_ms_=0;
};

std::unique_ptr<NativeLayerwisePressure> ProgramImpl::start_layerwise_pressure(SequenceState& sequence,
    const std::vector<kvmem::LayerwisePressureChoice>& choices,NativeSourceVersionCharge& metadata) {
    const auto* flag=std::getenv("NINFER_RESIDENT_LAYER_PRESSURE");
    // MTP has an independently selected auxiliary map which may require cold
    // recall. TP residue layouts and diagnostic readback keep the proven path.
    if ((flag && std::strcmp(flag,"0")==0) || device.size()!=1 || backend_kv_pages || kvmem_options.verify_transfers)
        return {};
    const auto& maps=sequence.window.layer_views;
    const auto bytes=sizeof(NativeLayerwiseResidentPressure)+maps.allocated_bytes()-
        (maps.feedback?maps.feedback->allocated_bytes():0)+
        (kvmem_window_tokens/64+1)*sizeof(std::uint32_t)*(1+
            (kvmem_options.layerwise_compact_rope && !kvmem_options.compact_rope_bf16_source ? maps.target.size() : 0));
    auto work=std::make_unique<NativeLayerwiseResidentPressure>(*this,sequence,metadata.split(bytes));
    work->begin(choices);return work;
}

void ProgramImpl::compact_layerwise_pressure(SequenceState& sequence,const std::vector<kvmem::LayerwisePressureChoice>& choices) {
    LayerwiseRefreshProfile profile(sequence.lane,sequence.text_kv_valid);
    auto& window=sequence.window;
    if (window.layerwise_rewrite_pending || !window.layer_views.active() ||
        choices.size()!=window.layer_views.target.size() ||
        (backend_kv_pages && speculative_backend!=SpeculativeBackend::Mtp))
        throw std::logic_error("native layerwise Pressure requires an accepted complete native boundary");
    // Full canonical records are sealed before mixed-stripe destinations exist.
    // Previously mixed historical pages must already have their sealed source;
    // archive_memory_window refuses manufacturing one from unlike layer IDs.
    archive_memory_window(sequence);
    profile.archive_ms=profile.lap();
    const auto catalog=layerwise_catalog(sequence);
    WindowMemoryBackend backend(*this,sequence,sequence.text_kv_valid);
    NativeFrozenLayerArchive archive{backend.descriptor(),backend.snapshot(),{}};
    for (std::size_t id=0;id<archive.canonical.blocks.size();++id) {
        const auto& b=archive.canonical.blocks[id];
        if (!window.archive[id] || b.host_version!=b.block.content_version)
            throw std::logic_error("native Pressure source is not complete canonical history");
        // Import Pressure may start at a partial accepted tail. Its complete
        // native page image is immutable during stripe restoration; future
        // accepted appends detach through HostKvRecord's existing COW owner.
        window.archive[id].seal();archive.records.push_back(window.archive[id].source());
    }
    std::vector<kvmem::LayerWorkingSetSelection> selections;
    for (const auto& choice:choices) {
        const auto& source=catalog.snapshot(choice.model_layer);
        if (choice.candidates!=source.resident || !std::includes(source.resident.begin(),source.resident.end(),choice.selected.begin(),choice.selected.end()))
            throw std::logic_error("native Pressure attempted cold-history recall");
        if (sequence.text_kv_valid%64 && (choice.selected.empty() || choice.selected.back()!=sequence.text_kv_valid/64))
            throw std::logic_error("native import Pressure must preserve its exact accepted partial tail");
        selections.push_back({choice.model_layer,source.stamp,choice.selected,choice.fixed,
            {kvmem_window_tokens,0,kvmem_window_tokens,memory_retained_budget}});
    }
    const auto planned=catalog.plan(selections);auto maps=window.layer_views;
    std::unique_ptr<kvmem::LayerWorkingSetPlan> auxiliary;
    auto aux=archive.canonical;
    if (backend_kv_pages) {
        if (!sequence.kv->backend || !maps.has_auxiliary)
            throw std::logic_error("native MTP Pressure lost its independently owned historical map");
        aux.resident.assign(maps.auxiliary_pages.begin(),maps.auxiliary_pages.end());
        aux.stamp.view_version=maps.auxiliary_view_version;
        const auto model=static_cast<std::uint32_t>(parameters.model.config().text.layer_types.size());
        const kvmem::LayerwiseMemoryCatalog aux_catalog(archive.descriptor,{{model,aux}});
        // Pinned Pressure follows target chosen[0] original IDs. These are
        // resident-only TARGET choices; draft restores its own archived bytes,
        // which need not already be in its independently selected old map.
        auxiliary=std::make_unique<kvmem::LayerWorkingSetPlan>(aux_catalog.plan_layer(
            {model,aux.stamp,choices.front().selected,{},
             {kvmem_window_tokens,0,kvmem_window_tokens,memory_retained_budget}}));
    }
    const auto bytes=std::max(backend.layout.page_stride,backend.mtp_layout?backend.mtp_layout->page_stride:0);
    const auto limit=window.layerwise_request?window.layerwise_request->options().query.transfer_staging_host_bytes:transfer_staging_limit;
    if (bytes>limit) throw std::length_error("native Pressure layer staging exceeds its explicit pinned resources");
    if (!memory_kv_staging || memory_kv_staging->size()<bytes || memory_kv_staging->size()>limit) {
        memory_kv_staging.reset();memory_kv_staging=std::make_unique<PinnedHostBuffer>(bytes);
    }
    profile.plan_ms=profile.lap();
    KVLayerStripeWrite writer(*text_kv_addresses,sequence.kv->text,0,text_kv_addresses->mapped_pages(sequence.kv->text),device,compute_streams);
    std::unique_ptr<KVLayerStripeWrite> auxiliary_writer;
    if (auxiliary) auxiliary_writer=std::make_unique<KVLayerStripeWrite>(*backend_kv_addresses,*sequence.kv->backend,
        0,backend_kv_addresses->mapped_pages(*sequence.kv->backend),device,compute_streams);
    window.layerwise_rewrite_pending=true;
    try {
        writer.copy_native_pages();if (auxiliary_writer) auxiliary_writer->copy_native_pages();
        writer.commit_unpublished_destination();if (auxiliary_writer) auxiliary_writer->commit_unpublished_destination();
        profile.cow_ms=profile.lap();
        for (const auto& plan:planned.layers) {
            const auto view=restore_native_layer_stripe(archive,catalog.snapshot(plan.model_layer),plan,text_kv_pages->physical_pool(),
                *text_kv_addresses,sequence.kv->text,device,compute_streams,*memory_kv_staging,0,
                    kvmem_options.verify_transfers,kv_storage,&maps.layer(plan.model_layer).rope_moves,
                kvmem_options.rope_reuse_limit(kv_storage));
            maps.restored(plan.model_layer,view);
        }
        if (auxiliary) {
            const auto view=restore_native_layer_stripe(archive,aux,*auxiliary,backend_kv_pages->physical_pool(),
                *backend_kv_addresses,*sequence.kv->backend,device,compute_streams,*memory_kv_staging,
                backend.layout.page_stride,kvmem_options.verify_transfers,backend_kv_cache()->storage(),
                &maps.auxiliary_rope_moves,kvmem_options.rope_reuse_limit(kv_storage));
            maps.auxiliary_pages.clear();
            for (const auto& item:view.blocks) maps.auxiliary_pages.push_back(static_cast<std::uint32_t>(item.block.id));
            maps.auxiliary_view_version=view.stamp.view_version;
            maps.auxiliary_removed_tokens=sequence.text_kv_valid-static_cast<std::uint32_t>(view.visible_tokens);
        }
        profile.restore_ms=profile.lap();
        device.synchronize();const auto extent=static_cast<std::uint32_t>(maps.validate(sequence.text_kv_valid));
        text_kv_addresses->commit_frontier(sequence.kv->text,extent);text_kv_addresses->destructive_truncate(sequence.kv->text,extent);
        if (auxiliary) {
            const auto auxiliary_extent=sequence.text_kv_valid-maps.auxiliary_removed_tokens;
            backend_kv_addresses->commit_frontier(*sequence.kv->backend,auxiliary_extent);
            backend_kv_addresses->destructive_truncate(*sequence.kv->backend,auxiliary_extent);
        }
        window.layer_views=std::move(maps);window.pages=window.layer_views.target.front().pages;
        window.removed_tokens=sequence.text_kv_valid-extent;++window.stamp.view_version;++window.swaps;window.layerwise_rewrite_pending=false;
        bind_sequence_kv(sequence);
        profile.publish_ms=profile.lap();profile.complete=true;
    } catch (...) {try {device.synchronize();} catch (...) {}window.stamp.valid=false;throw;}
}

std::vector<std::uint32_t> ProgramImpl::memory_image_pages(const PreparedPromptData& prompt) const {
    std::vector<std::uint32_t> pages;
    for (const auto& item : prompt.vision_items) {
        if (item.modality != PromptModality::Image) {
            throw RequestError(RequestErrorKind::InvalidMedia, "KVMem currently supports images, not video");
        }
        for (const auto& span : item.token_spans) {
            if (!span.count || span.begin > prompt.token_ids.size() ||
                span.count > prompt.token_ids.size() - span.begin) {
                throw std::logic_error("KVMem received an invalid image token span");
            }
            const auto last = (span.begin + span.count - 1) / page_tokens;
            for (auto id = span.begin / page_tokens; id <= last; ++id)
                pages.push_back(static_cast<std::uint32_t>(id));
        }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    if (!pages.empty()) {
        std::uint32_t extra_sink = 0;
        for (std::uint32_t id = 0; id < kvmem_options.sink_blocks(); ++id) {
            if (!std::binary_search(pages.begin(), pages.end(), id)) ++extra_sink;
        }
        // Recent pages include the mandatory partial append tail; startup requires at least one.
        const auto tail_pages = kvmem_options.recent_blocks();
        if (pages.size() + extra_sink + tail_pages > kvmem_options.selected_tokens / page_tokens) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                "KVMem selection budget cannot retain complete image regions; increase the budget or reduce image resolution");
        }
    }
    return pages;
}

bool ProgramImpl::prepare_memory_append(SequenceState& sequence, std::uint32_t begin,
                                       std::uint32_t end, bool allow_pending) {
    if (!memory_io || begin == end) return true;
    // A legal short/non-reusable request may have no Host payload reservation.
    if (!kvmem_options.disk_bytes && !requests.at(sequence.lane).memory_payload_reservation) return true;
    auto& window = sequence.window;
    if (window.pending_append) {
        auto& preparation = *window.pending_append;
        if (!preparation.ticket.ready()) {
            if (allow_pending) return false;
            preparation.ticket.wait();
        }
        preparation.ticket.wait();
        auto& work = *preparation.work;
        for (std::size_t i = 0; i < work.ids.size(); ++i) {
            auto& destination = window.archive.at(work.ids[i]);
            if (!destination) window.payload_bytes += work.records[i].size();
            destination = std::move(work.records[i]);
        }
        window.pending_append.reset();
    }
    const auto count = kv_pages_for_tokens(end);
    if (window.archive.size() < count) window.archive.resize(count);
    if (window.host_versions.size() < count) window.host_versions.resize(count);
    const auto stride = text_host_kv_page_stride + backend_host_kv_page_stride;
    // Speculative device mappings can extend beyond the request's output limit.
    // RAM lookahead may prepare only the history admitted for this request;
    // those extra device positions never need durable Host records.
    const auto prepare_count = kvmem_options.disk_bytes ? count :
        std::min<std::uint64_t>(count, requests.at(sequence.lane).memory_payload_reservation / stride);
    std::shared_ptr<KvmemAppendPreparation::Work> work;
    for (auto id = begin / page_tokens; id < prepare_count; ++id) {
        const auto& record = window.archive[id];
        // Preserve the existing RAM owner-borrow/write path, without speculative COW.
        if (!kvmem_options.disk_bytes && record) continue;
        if (record.mutable_resident()) continue;
        if (!work) work = std::make_shared<KvmemAppendPreparation::Work>();
        work->ids.push_back(id);
        work->sources.push_back(record ? record.source() : kvmem::HostKvSource{});
    }
    if (!work) return true;
    enforce_memory_payload_budget(work->ids.size()*stride,false,false,&sequence);
    work->records.resize(work->ids.size());
    auto preparation = std::make_unique<KvmemAppendPreparation>();
    preparation->work = work;
    preparation->ticket = memory_io->submit(work->ids.size() * stride,
        [work, storage = memory_payload_storage, stride]() mutable {
            for (std::size_t i = 0; i < work->ids.size(); ++i) {
                auto& destination = work->records[i];
                destination = storage.allocate(stride);
                if (work->sources[i]) work->sources[i].read(0, destination.writable_data(), stride);
            }
            work->sources.clear();
        });
    window.pending_append = std::move(preparation);
    if (allow_pending) return false;
    return prepare_memory_append(sequence, begin, end, false);
}

bool ProgramImpl::prepare_window(SequenceState& sequence, std::uint32_t begin, std::uint32_t end,
                                  bool force_selection, bool allow_pending, kvmem::SelectionReason reason) {
    if (!kvmem_window_tokens) { return true; }
    if (sequence.window.layerwise_rewrite_pending)
        throw std::logic_error("Pressure cannot observe an unpublished layerwise destination");
    if (!sequence.kv || begin != sequence.text_kv_valid || end < begin || end > capacity ||
        end - begin > kvmem_options.reserve_tokens) {
        throw std::logic_error("KVMem append exceeds logical frontier or reserve");
    }
    if (sequence.window.layerwise_request) {
        if (force_selection || compact_position(sequence,end)>kvmem_window_tokens)
            throw std::logic_error("native layerwise append requires its exact accepted Pressure credit");
        if (!prepare_memory_append(sequence,begin,end,allow_pending)) return false;
        ensure_sequence_kv_mapped(sequence,end,backend_kv_pages?end:0);return true;
    }
    auto& pending = sequence.window.pending_window;
    if (pending) {
        if (sequence.window.pending_window_begin != begin ||
            (end > sequence.window.pending_window_end && sequence.window.pending_window_end != begin))
            throw std::logic_error("KVMem pending window no longer matches its request boundary");
        for (;;) {
            const auto epoch = memory_io->completion_epoch();
            const auto phase = pending->advance();
            if (phase == kvmem::MemoryPhase::Ready) break;
            if (phase == kvmem::MemoryPhase::Spilling) {
                if (allow_pending) { sequence.window.pending_io_epoch = epoch; return false; }
                memory_io->wait_for_completion(epoch, std::chrono::milliseconds(1));
            }
        }
        pending->publish();
        pending.reset();
        force_selection = false;
    }
    if (end == begin && !force_selection) { return true; }
    if (force_selection || compact_position(sequence, end) > kvmem_window_tokens) {
        // A reselection replaces the selected blocks; only the trailing recent pages are
        // guaranteed to stay. Raise the masked-draft floor to that trailing continuous segment
        // so the DFlash2 ring stops reading features of blocks that were swapped out.
        const std::uint64_t recent_tokens =
            static_cast<std::uint64_t>(kvmem_options.recent_blocks()) * page_tokens;
        sequence.dflash_context_floor =
            end > recent_tokens ? static_cast<std::uint32_t>(end - recent_tokens) : 0U;
        if (speculative_backend == SpeculativeBackend::DFlash2) {
            runtime::clamp_dflash_context_floor(sequence.dflash_context_floor,
                                                sequence.dflash_context_frontier);
        }
        auto backend = std::make_shared<WindowMemoryBackend>(*this, sequence, end);
        backend->live_selection = true;
        const auto count = kv_pages_for_tokens(begin);
        const auto keep = std::min(count, kvmem_options.selected_tokens / page_tokens);
        auto& state = sequence.window;
        std::vector<std::uint64_t> mandatory;
        if (count == 0) {
            mandatory.push_back(0);
        } else {
            const auto sink_keep = std::min(kvmem_options.sink_blocks(), count);
            for (std::uint32_t id = 0; id < sink_keep; ++id) mandatory.push_back(id);
            for (const auto id : state.media_pages) if (id < count) mandatory.push_back(id);
            const auto recent_keep = std::min(kvmem_options.recent_blocks(), count);
            for (std::uint32_t i = 0; i < recent_keep; ++i) mandatory.push_back(count - 1 - i);
        }
        std::sort(mandatory.begin(), mandatory.end());
        mandatory.erase(std::unique(mandatory.begin(), mandatory.end()), mandatory.end());
        std::vector<std::uint64_t> selected;
        const bool query_complete = state.query_tokens != 0 &&
            (state.query_replayed || begin >= state.query_end) &&
            state.query_tokens == state.query_end - state.query_begin;
        if (state.query_replay_active && !force_selection) {
            // Frozen first-pass Q ranks only the prefix rebuilt so far.
            // The initial prefix restore below uses its separately admitted set.
            if (!query_complete || !state.selector || state.statistics_frontier != begin ||
                state.selector->total_tokens() != begin)
                throw std::logic_error("Query replay lost its frozen Q or evaluated index");
            const std::vector<std::uint32_t> required(mandatory.begin(),mandatory.end());
            score_memory_query(sequence,required,nullptr);
            std::vector<std::uint32_t> candidates;
            std::vector<double> scores;
            candidates.reserve(count); scores.reserve(count);
            for (std::uint32_t id=0;id<count;++id) {
                candidates.push_back(id);scores.push_back(state.selector->selection_score(id));
            }
            const auto ids=state.selector->pick_scored_blocks(candidates,scores,required,keep,true);
            selected.assign(ids.begin(),ids.end());
            if (kvmem_options.verify_transfers)
                std::fprintf(stderr,"KVMEM_REPLAY_QUERY_SELECTION logical=%u query_tokens=%u candidates=%u selected=%zu\n",
                    begin,state.query_tokens,count,selected.size());
        } else if (reason==kvmem::SelectionReason::Query && query_complete) {
            if (!state.selector || state.statistics_frontier != begin ||
                state.selector->total_tokens() != begin) {
                throw std::logic_error("KVMem retrieval index does not match the evaluated prefix");
            }
            if (state.query_selected.empty())
                throw std::logic_error("Query selection must be admitted before native restore");
            const auto& ids=state.query_selected;
            selected.assign(ids.begin(),ids.end());
            mandatory.assign(state.query_required.begin(),state.query_required.end());
            if (kvmem_options.verify_transfers) {
                std::size_t cold = 0;
                for (auto id : ids) {
                    if (std::find(state.pages.begin(), state.pages.end(), id) == state.pages.end()) ++cold;
                }
                std::fprintf(stderr, "KVMEM_RETRIEVAL logical=%u query_tokens=%u cold=%zu selected=",
                    begin, state.query_tokens, cold);
                for (std::size_t i = 0; i < ids.size(); ++i) std::fprintf(stderr, "%s%u", i ? "," : "", ids[i]);
                std::fprintf(stderr, "\n");
            }
        } else {
            std::vector<std::uint32_t> candidates;
            std::vector<std::uint64_t> starts;
            for(auto id:state.pages) if(id<count) { candidates.push_back(id); starts.push_back(std::uint64_t(id)*64); }
            const std::vector<std::uint32_t> required(mandatory.begin(),mandatory.end());
            for(auto id:required) if(std::find(candidates.begin(),candidates.end(),id)==candidates.end() && count)
                throw std::logic_error("KVMem pressure cannot recall a cold mandatory page");
            const auto scores=state.feedback.pressure_scores(starts);
            const auto ids=kvmem::pressure_selection(candidates,scores,required,std::max(1u,keep));
            selected.assign(ids.begin(),ids.end());
            if(kvmem_options.verify_transfers) std::fprintf(stderr,
                "KVMEM_PRESSURE phase=%s logical=%u candidates=%zu selected=%zu graph=0\n",
                reason==kvmem::SelectionReason::DecodePressure?"decode":"prefill",begin,candidates.size(),ids.size());
        }
        const kvmem::MemoryBudget budget{kvmem_options.selected_tokens, kvmem_options.reserve_tokens,
            kvmem_window_tokens, memory_retained_budget};
        if (memory_io && kvmem_options.disk_bytes) {
            auto session = std::make_unique<kvmem::MemorySession>(backend);
            session->prepare(backend->stamp(), selected, mandatory, budget);
            sequence.window.pending_window_begin = begin;
            sequence.window.pending_window_end = end;
            pending = std::move(session);
            return prepare_window(sequence, begin, end, false, allow_pending, reason);
        }
        kvmem::MemorySession session(backend);
        session.prepare(backend->stamp(), selected, mandatory, budget);
        while (session.advance() != kvmem::MemoryPhase::Ready) {}
        session.publish();
    }
    // Any host allocation/promotion that might spill belongs to the I/O job.
    // Checkpoint capture after this chunk only writes already-resident buffers.
    if (!prepare_memory_append(sequence, begin, end, allow_pending)) return false;
    ensure_sequence_kv_mapped(sequence, end, backend_kv_pages ? end : 0);
    const auto mapped = kv_pages_for_tokens(compact_position(sequence, end));
    while (sequence.window.pages.size() < mapped) {
        const auto slot = static_cast<std::uint32_t>(sequence.window.pages.size());
        sequence.window.pages.push_back(slot + sequence.window.removed_tokens / page_tokens);
    }
    if (text_kv_pages->physical_pool().allocated_pages() >
        static_cast<std::uint64_t>(max_concurrency) * kvmem_window_tokens / page_tokens) {
        throw std::logic_error("KVMem exceeded its native physical page budget");
    }
    return true;
}
bool ProgramImpl::memory_pending(SequenceHandle handle) const noexcept {
    if (!valid_sequence(handle)) return false;
    const auto lane=ContractAccess::lane(handle).value;
    const auto& sequence=active_sequence(lane);const auto& request=requests[lane];
    if (sequence.window.layerwise_request && sequence.window.layerwise_request->pressure_pending())
        return sequence.window.layerwise_request->pressure_waiting();
    if (layerwise_query_work.occupied() && request.prefill && !request.prefill->layerwise_query &&
        sequence.window.layerwise_request) {
        const auto& owner=*sequence.window.layerwise_request;
        const auto evaluation=owner.plan().query_evaluation();
        if (evaluation && request.prefill->cursor==evaluation->begin) {
            const NativeQueryWorkIdentity lease{lane,lane_epochs.at(lane),owner.request_identity()};
            if (!layerwise_query_work.owns(lease))
                try {if (owner.query_refresh_required() || owner.query_workspace_needed()) return true;} catch (...) {}
        }
    }
    if (!memory_io) return false;
    const auto& window = active_sequence(ContractAccess::lane(handle).value).window;
    if (window.pending_append && !window.pending_append->ticket.ready()) return true;
    return window.pending_window && window.pending_io_epoch == memory_io->completion_epoch() &&
        memory_io->pending_jobs() != 0;
}

bool ProgramImpl::prepare_decode_memory(SequenceHandle handle) {
    if (valid_sequence(handle)) {
        auto& sequence=active_sequence(ContractAccess::lane(handle).value);
        if (auto* owner=sequence.window.layerwise_request.get()) {
            const auto rows=owner->admit_output(std::min(64U,widest_verify_window()+1U));
            if (!rows) return false;
            // Block-aligned credit never reserves an extra canonical page for
            // a smaller later extent. This preflights mappings/quota per row;
            // actual cohort preparation can only narrow this private grant.
            owner->prepare_output_physical(rows,std::min(64U,widest_verify_window()+1U));
            return true;
        }
    }
    if (!memory_io || !kvmem_options.disk_bytes) return true;
    if (!valid_sequence(handle)) throw std::logic_error("KVMem decode preparation has a stale sequence");
    if (memory_pending(handle)) return false;
    auto& sequence = active_sequence(ContractAccess::lane(handle).value);
    const auto append = backend_kv_pages ? std::max(draft_window, ngram_draft_window) + draft_window : 1U;
    return prepare_window(sequence, sequence.execution_frontier,
        std::min(capacity, sequence.execution_frontier + append), false, true,kvmem::SelectionReason::DecodePressure);
}
std::uint32_t ProgramImpl::memory_control_chunk() const noexcept {
    return memory_io && kvmem_options.disk_bytes
        ? std::min(prefill_chunk, kvmem_options.reserve_tokens) : UINT32_MAX;
}
std::uint32_t ProgramImpl::memory_control_chunk(SequenceHandle handle) const noexcept {
    if (valid_sequence(handle)) {
        const auto& sequence=active_sequence(ContractAccess::lane(handle).value);
        if (sequence.window.layerwise_request)
            return std::min(memory_control_chunk(),64U-sequence.text_kv_valid%64U);
    }
    return memory_control_chunk();
}
bool ProgramImpl::prepare_control_memory(SequenceHandle handle, std::uint32_t tokens) {
    if (valid_sequence(handle)) {
        auto& sequence=active_sequence(ContractAccess::lane(handle).value);
        if (auto* owner=sequence.window.layerwise_request.get()) {
            const auto admitted=owner->admit_output(tokens);
            if (!admitted && owner->pressure_pending()) return false;
            if (admitted!=tokens)
                throw std::logic_error("control membership exceeded its perowner accepted boundary");
            owner->prepare_output_control(tokens);return true;
        }
    }
    if (!memory_io || !kvmem_options.disk_bytes) return true;
    if (!valid_sequence(handle)) throw std::logic_error("KVMem control preparation has a stale sequence");
    if (memory_pending(handle)) return false;
    auto& sequence = active_sequence(ContractAccess::lane(handle).value);
    return prepare_window(sequence, sequence.execution_frontier,
                          sequence.execution_frontier + tokens, false, true,kvmem::SelectionReason::DecodePressure);
}
bool ProgramImpl::cancel_memory_ready(SequenceHandle handle) noexcept {
    if (!memory_io || !valid_sequence(handle)) return true;
    auto& window = active_sequence(ContractAccess::lane(handle).value).window;
    if (window.pending_append) window.pending_append->ticket.cancel();
    window.pending_window_io.cancel();
    // Keep the sequence parked while an already-started CPU task drains.
    // Other lanes remain runnable; abort will only encounter ready tickets.
    return (!window.pending_append || window.pending_append->ticket.ready()) &&
           window.pending_window_io.ready();
}
// Capture uses the same complete-before-publish Host spill as a working-set
// transfer, but stops before any destructive restore. Native device ownership
// and attention view remain unchanged.
void ProgramImpl::archive_memory_window(SequenceState& sequence) {
    if (sequence.window.layerwise_rewrite_pending)
        throw std::logic_error("an unpublished layerwise destination cannot be archived");
    WindowMemoryBackend backend(*this, sequence, sequence.text_kv_valid);
    const auto snapshot = backend.snapshot();
    kvmem::WorkingSetPlan plan;
    plan.expected = snapshot.stamp;
    for (auto id : snapshot.resident) {
        const auto& block = snapshot.blocks.at(static_cast<std::size_t>(id));
        plan.next.blocks.push_back({block.block, plan.next.visible_tokens});
        plan.next.visible_tokens += block.block.valid_tokens;
    }
    WindowMemoryTransfer spill(backend, plan, false);
    try {
        spill.start_spill();
    } catch (...) {
        (void)spill.abort();
        throw;
    }
}

bool ProgramImpl::memory_query_probe(const SequenceState& sequence, std::uint32_t prompt_tokens) const {
    if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise) return false;
    const auto& window = sequence.window;
    if (window.layerwise_request) return false;
    if (window.layerwise_rewrite_pending || window.layer_views.active()) return false;
    const auto workspace=backend_kv_pages ? std::max(draft_window,ngram_draft_window)+draft_window : 0;
    const auto admission=kvmem::streaming_query_replay_plan({window.query_begin,window.query_end},
        window.query_begin,prompt_tokens,kvmem_options.query_replay_max_tokens,page_tokens,
        std::min(kv_pages_for_tokens(window.query_begin),kvmem_options.selected_tokens/page_tokens),
        kvmem_window_tokens/page_tokens,workspace);
    // A small logical prompt is not proof of a complete native view: an earlier
    // draft workspace can already have caused Pressure below B+R.
    const bool needs_recall=window.removed_tokens != 0 ||
        std::uint64_t(prompt_tokens)+workspace>kvmem_window_tokens;
    return kvmem_window_tokens && needs_recall &&
        window.query_begin > 0 && !window.query_replayed && admission.admitted;
}


void ProgramImpl::progress_checkpoint_coverage(KvmemWindowState& window, bool force) {
    if(!window.coverage.policy().enabled) return;
    std::vector<kvmem::CheckpointInfo> fixed_info;
    for(const auto& record:window.checkpoints) fixed_info.push_back(record.checkpoint_info());
    window.coverage.prune(fixed_info);
    const auto fixed = [&](const KvmemPrefixCheckpoint* cp) {
        for(const auto& lane:continuation_states) for(const auto kind:kKvmemCheckpointKinds)
            if(memory_checkpoint(lane.window,kind)==cp) return true;
        return false;
    };
    if(memory_coverage_transfer) {
        auto& pending=*memory_coverage_transfer;
        if(!pending.ticket.ready()) return;
        bool owned=false;
        const auto contains=[&](const KvmemWindowState& owner) {
            if(!owner.stamp.valid || owner.stamp.session != pending.checkpoint->identity.stamp.session) return;
            for(const auto& entry:owner.coverage) if(entry.info.identity==pending.checkpoint.get()) owned=true;
        };
        for(const auto& lane:continuation_states) contains(lane.window);
        for(const auto& history:memory_histories) if(history) contains(*history);
        if(pending.ticket.status()==kvmem::StorageTaskStatus::Complete && owned &&
                pending.checkpoint->state==pending.source && !fixed(pending.checkpoint.get())) {
            pending.checkpoint->cold_state=std::move(pending.destination);
            pending.checkpoint->cold_payload_bytes=pending.source->size();
            pending.checkpoint->cold_tag=uint64_t(reinterpret_cast<uintptr_t>(pending.checkpoint.get()));
            pending.checkpoint->state.reset();
            if(kvmem_options.verify_transfers) std::fprintf(stderr,"KVMEM_COVERAGE_TIER write_bytes=%zu\n",pending.source->size());
        }
        memory_coverage_transfer.reset();
    }
    const auto disk=memory_payload_storage.spill_file();
    if(!disk || !memory_io || memory_idle_transfer) return;
    std::vector<const KvmemPrefixCheckpoint*> hot;
    for(const auto kind:kKvmemCheckpointKinds) if(const auto* cp=memory_checkpoint(window,kind); cp && cp->state)
        if(std::find(hot.begin(),hot.end(),cp)==hot.end()) hot.push_back(cp);
    const kvmem::CheckpointArchive<KvmemCheckpointRecord>::Entry* victim=nullptr;
    for(const auto& entry:window.coverage) if(entry.info.identity && entry.record.data && entry.record.data->state) {
        if(std::find(hot.begin(),hot.end(),entry.record.data.get())==hot.end()) hot.push_back(entry.record.data.get());
        if(!fixed(entry.record.data.get()) && (!victim || entry.info.used<victim->info.used)) victim=&entry;
    }
    if(!victim || (!force && hot.size()<=window.coverage.policy().hot_count)) return;
    try {
        auto pending=std::make_unique<KvmemCoverageTransfer>();
        pending->checkpoint=victim->record.data;
        pending->source=pending->checkpoint->state;
        const auto bytes=pending->source->size();
        pending->destination=disk->reserve(kvmem::checkpoint_image_size(bytes,1));
        const auto destination=pending->destination;
        const auto tag=uint64_t(reinterpret_cast<uintptr_t>(pending->checkpoint.get()));
        // The engine owns the pinned allocation; worker only borrows its bytes.
        const auto data=pending->source->data();
        pending->ticket=memory_io->submit(bytes,[destination,tag,data,bytes] {
            kvmem::write_checkpoint_image(destination,tag,{{data,bytes}});
        });
        if(pending->ticket) memory_coverage_transfer=std::move(pending);
    } catch(const std::exception& error) {
        std::fprintf(stderr,"KVMEM_COVERAGE_TIER retained RAM: %s\n",error.what());
    }
}

std::uint64_t ProgramImpl::native_checkpoint_policy_bytes() const {
    // Source/index leases have their own explicit layerwise metadata
    // account. memory_summary reports them in the retained total, but
    // checkpoint Host policy admits native images and CP metadata only.
    // Count that physical domain directly: subtracting two separately
    // sampled shared-account totals could undercount if a lease changes.
    std::uint64_t used=memory_checkpoint_pool->allocated_bytes();
    std::unordered_set<const KvmemPrefixCheckpoint*> seen;
    std::unordered_set<const void*> manifests;
    const auto collect_checkpoint=[&](const KvmemPrefixCheckpoint* checkpoint) {
        if (checkpoint && seen.insert(checkpoint).second) {
            used+=checkpoint->metadata_bytes();
            if (checkpoint->kv_snapshot) {
                used-=checkpoint->kv_snapshot->metadata_bytes();
                checkpoint->kv_snapshot->account_metadata([&](const void* identity,size_t bytes) {
                    if (manifests.insert(identity).second) used+=bytes;
                });
            }
        }
    };
    const auto collect=[&](const KvmemWindowState& owner) {
        if (!owner.statistics) return;
        if (owner.layerwise_request) used+=owner.layerwise_request->checkpoint_metadata_reserved();
        for (const auto kind:checkpoint_kinds(owner)) collect_checkpoint(memory_checkpoint(owner,kind));
    };
    for (const auto& sequence:continuation_states) collect(sequence.window);
    for (const auto& history:memory_histories) if (history) collect(*history);
    if (const auto* transaction=std::get_if<MaterializationTransaction>(&context_transaction_);
        transaction && transaction->memory_history && transaction->memory_history->fork)
        collect(*transaction->memory_history->fork);
    if (memory_coverage_transfer) collect_checkpoint(memory_coverage_transfer->checkpoint.get());
    return used;
}

void ProgramImpl::checkpoint_memory_room(KvmemWindowState& window,size_t bytes,bool optional) {
    const auto& policy=window.coverage.policy();
    if(!policy.enabled) return;
    const auto budget=policy.host_bytes*max_concurrency;
    // Reserve the single bounded worker read buffer even before it starts.
    const auto staging=kvmem_options.disk_bytes ? state_images->host_layout().image_bytes : 0;
    const auto fits=[&] {
        const auto used=native_checkpoint_policy_bytes()+staging;
        return used<=budget && bytes<=budget-used;
    };
    if(fits()) return;
    memory_checkpoint_pool->trim();
    if(!optional) {
        if(memory_idle_transfer) {
            // The idle and active paths share the one checkpoint writer. A
            // required capture may drain it, without immediately starting a
            // second write that would keep the released pinned image leased.
            const bool requested=std::exchange(memory_idle_requested,false);
            try { memory_idle_transfer->ticket.wait(); } catch(...) {}
            (void)progress_memory_storage();
            memory_idle_requested=memory_idle_requested || requested;
            memory_checkpoint_pool->trim();
        }
        if(memory_coverage_transfer) { try { memory_coverage_transfer->ticket.wait(); } catch(...) {} }
        progress_checkpoint_coverage(window);
        while(!fits()) {
            progress_checkpoint_coverage(window,true);
            if(!memory_coverage_transfer) break;
            const auto before=memory_checkpoint_pool->allocated_bytes();
            try { memory_coverage_transfer->ticket.wait(); } catch(...) {}
            progress_checkpoint_coverage(window);
            memory_checkpoint_pool->trim();
            if(memory_checkpoint_pool->allocated_bytes()>=before) break;
        }
        // The admitted restore source is an execution lease, including its
        // archive directory entry while the caller holds a slot reference.
        const auto restoring=borrowed_memory_history();
        const auto reclaim=[&](KvmemWindowState& owner) {
            if(restoring && owner.stamp.session.id==restoring) return;
            for(auto& entry:owner.coverage) if(entry.info.identity && !fits()) {
                bool held=false;
                for(const auto kind:kKvmemCheckpointKinds) held|=memory_checkpoint(owner,kind)==entry.record.data.get();
                if(!held) entry={};
                memory_checkpoint_pool->trim();
            }
        };
        for(auto& lane:continuation_states) reclaim(lane.window);
        // Published recovery points remain immutable. In spread mode all
        // points live in coverage; clearing it in slot order would preserve
        // an empty directory shell while bypassing group-aware retention.
        // Reclaim idle sources as complete directory entries below instead.
        // A fresh conversation may need the quota held by an older idle owner.
        // The currently admitted restore source remains protected until publish.
        while(!fits()) {
            std::vector<kvmem::ContentCacheSlot> slots;
            for(std::size_t i=0; i<memory_histories.size(); ++i) {
                const auto& history=memory_histories[i];
                slots.push_back({bool(history),history && (history->stamp.session.id==restoring || retained_history_pinned(i)),
                    history ? history->publication_order : 0,
                    history ? static_cast<const void*>(&*history) : nullptr,history ? history->cache_group : 0});
            }
            const auto victim=kvmem::select_content_eviction(slots);
            if(!victim) break;
            memory_histories[*victim].reset(); ++memory_history_evictions;
            memory_checkpoint_pool->trim();
        }
    }
    if(!fits()) throw std::runtime_error("checkpoint Host budget exhausted");
}

bool ProgramImpl::skip_memory_coverage(const SequenceState& sequence) const {
    const auto* earlier=sequence.window.coverage.nearby(sequence.text_kv_valid,[&](const auto& record) {
        const auto& cp=*record.data;
        const auto frontier=cp.prefix.size();
        return cp.state_bytes() && frontier==cp.identity.stamp.frontier &&
            cp.identity.stamp.session==sequence.window.stamp.session &&
            cp.prefix_identity.prefix_equals(sequence.prefix_identity,frontier);
    });
    if(!earlier) return false;
    if(kvmem_options.verify_transfers) std::fprintf(stderr,"KVMEM_CHECKPOINT_NEARBY frontier=%u earlier=%zu\n",
        sequence.text_kv_valid,earlier->data->prefix.size());
    return true;
}

void ProgramImpl::capture_memory_coverage(SequenceState& sequence,uint32_t chunk_tokens) noexcept {
    auto& window=sequence.window;
    if(!window.coverage.policy().enabled || !chunk_tokens ||
        (window.layerwise_request && window.layerwise_request->pending_native())) return;
    try {
        progress_checkpoint_coverage(sequence.window);
        const auto frontier=sequence.text_kv_valid;
        const auto purpose=window.capture_plan.due(frontier);
        if(!purpose) return;
        window.capture_plan.saved(frontier);
        const auto& request=requests[sequence.lane];
        if(request.prefill) for(const auto& item:request.prefill->prompt.vision_items)
            if(!item.token_spans.empty() && item.token_spans.front().begin<frontier &&
                frontier<item.token_spans.back().begin+item.token_spans.back().count) return;
        if(skip_memory_coverage(sequence)) return;
        const auto bytes=state_images->host_layout().image_bytes;
        // Keep one further native image available for required execution state.
        checkpoint_memory_room(sequence.window,2*bytes,true);
        copy_tail(sequence,prefill_hidden.slice(1,int32_t(chunk_tokens)-1,1));
        std::shared_ptr<KvmemPrefixCheckpoint> checkpoint=capture_memory_checkpoint(sequence,true);
        const bool kept=window.coverage.remember({kvmem::CheckpointPurpose::None,checkpoint},*purpose);
        if(kvmem_options.verify_transfers) std::fprintf(stderr,"KVMEM_COVERAGE frontier=%u retained=%d count=%zu\n",frontier,int(kept),window.coverage.size());
        progress_checkpoint_coverage(sequence.window);
    } catch(const std::exception& error) {
        std::fprintf(stderr,"KVMEM_COVERAGE capture skipped: %s\n",error.what());
    }
}

std::uint32_t ProgramImpl::memory_checkpoint_frontier(const SequenceState& sequence,
    std::uint32_t prompt_tokens, bool allow_reuse) const {
    if (sequence.window.layerwise_request) {
        const auto point=sequence.window.layerwise_request->plan().prefill_checkpoint();
        if (!point) return 0;
        const auto& request=requests.at(sequence.lane);
        if (request.prefill && *point!=layerwise_media_replay_begin(request.prefill->prompt,*point,64))
            return 0; // no native checkpoint may divide a media item
        return static_cast<std::uint32_t>(*point);
    }
    if (memory_query_probe(sequence, prompt_tokens)) return sequence.window.query_begin;
    // Leave one suffix token to evaluate and sample normally, including the MTP
    // boundary row rebuilt on restore. No query probe/replay is needed in this path.
    if (kvmem_window_tokens && allow_reuse && prompt_tokens > 1 &&
        prompt_tokens <= kvmem_window_tokens) return prompt_tokens - 1;
    return 0;
}

bool ProgramImpl::complete_memory_checkpoint(const SequenceState& sequence,
                                             const KvmemPrefixCheckpoint& checkpoint) const {
    const auto& window = sequence.window;
    if (window.layerwise_request && window.layerwise_request->pending_native()) return false;
    const auto frontier = checkpoint.prefix.size();
    // These records were captured by, or natively admitted into, this Program's
    // window. The session binds their backend/layout; restore still verifies the
    // full descriptor before mutation. This lookup performs no I/O or allocation.
    if (window.layerwise_rewrite_pending || !window.stamp.valid || !frontier || frontier > sequence.text_kv_valid ||
        frontier > sequence.ledger.size() || !window.statistics || !window.selector ||
        frontier > window.statistics_frontier || frontier != checkpoint.identity.stamp.frontier ||
        !(checkpoint.identity.stamp.session == window.stamp.session) ||
        checkpoint.state_bytes() != state_images->host_layout().image_bytes ||
        checkpoint.graph.accepted_through != frontier || checkpoint.graph.block_tokens != page_tokens ||
        !std::equal(checkpoint.prefix.begin(), checkpoint.prefix.end(), sequence.ledger.begin()) ||
        !checkpoint.prefix_identity.prefix_equals(sequence.prefix_identity, frontier)) return false;
    const auto pages = kv_pages_for_tokens(static_cast<std::uint32_t>(frontier));
    if (checkpoint.canonical_source) {
        try {
            checkpoint.canonical_source->validate();
            if (checkpoint.canonical_source->frontier!=frontier ||
                checkpoint.canonical_source->descriptor.identity!=checkpoint.identity.backend ||
                checkpoint.canonical_source->descriptor.layout!=checkpoint.identity.layout ||
                (checkpoint.layer_views.active() && checkpoint.layer_views.source_epoch!=checkpoint.canonical_source->epoch)) return false;
        } catch (...) {return false;}
    } else {
        if (window.source_versions && checkpoint.identity.stamp.execution_history!=window.stamp.execution_history) return false;
        if (!kvmem_checkpoint_payload_covers(checkpoint, pages,
            text_host_kv_page_stride + backend_host_kv_page_stride)) return false;
    }
    if (checkpoint.layer_views.active()) {
        try {
            checkpoint.layer_views.validate(static_cast<std::uint32_t>(frontier));
            if (checkpoint.layer_views.feedback) {
                std::vector<std::uint32_t> models;for (const auto& layer:checkpoint.layer_views.target) models.push_back(layer.model_layer);
                checkpoint.layer_views.feedback->validate(checkpoint.identity.stamp.session,static_cast<std::uint32_t>(frontier),models);
            }
            if (checkpoint.layer_views.provenance_digest()!=checkpoint.layer_view_digest ||
                checkpoint.layer_views.has_auxiliary!=bool(backend_kv_pages)) return false;
        } catch (const std::exception&) { return false; }
    }
    return std::all_of(checkpoint.resident_pages.begin(), checkpoint.resident_pages.end(),
                       [pages](auto page) { return page < pages; });
}

bool ProgramImpl::skip_memory_tail_checkpoint(SequenceState& sequence, std::uint32_t prompt_tokens) {
    auto& window = sequence.window;
    const auto limit = window.coverage.policy().extra_recompute_tokens;
    if (!limit || !kvmem_window_tokens || prompt_tokens <= 1 ||
        prompt_tokens > kvmem_window_tokens || memory_query_probe(sequence, prompt_tokens)) return false;
    const auto frontier = prompt_tokens - 1;
    if (const auto* existing = memory_checkpoint(window, KvmemCheckpointKind::PromptTail);
        existing && existing->prefix.size() == frontier) return false;
    const auto minimum = window.query_end;
    std::shared_ptr<KvmemPrefixCheckpoint> earlier;
    for (const auto kind : checkpoint_kinds(window)) {
        const auto& candidate = memory_checkpoint_slot(window, kind);
        if (!candidate || !checkpoint_recompute_allowed(candidate->prefix.size(), frontier, limit, minimum) ||
            (earlier && candidate->prefix.size() <= earlier->prefix.size()) ||
            !complete_memory_checkpoint(sequence, *candidate)) continue;
        earlier = candidate;
    }
    if (!earlier) return false; // A planned or failed InputFallback is not a saved state.
    auto& lease = window.checkpoints.slot(kvmem::CheckpointPurpose::PromptTail).data;
    const bool changed = lease != earlier;
    lease = std::move(earlier);
    // A fixed slot keeps both directory identity and payload alive for this
    // request, including cancellation, without creating another native image.
    if (changed && kvmem_options.verify_transfers)
        std::fprintf(stderr, "KVMEM_CHECKPOINT_SKIP purpose=prompt_tail frontier=%u earlier=%zu extra_tokens=%zu limit=%llu source_cold=%d\n",
            frontier, lease->prefix.size(), frontier - lease->prefix.size(),
            static_cast<unsigned long long>(limit), int(!lease->state));
    return true;
}

std::uint32_t ProgramImpl::memory_input_reuse_frontier(const PreparedPromptData& prompt) const {
    if (!kvmem_window_tokens || !prompt.identity.rewrite_checkpoint) return 0;
    auto frontier = structural_input_reuse_frontier(static_cast<std::uint32_t>(prompt.token_ids.size()),
        prompt.memory_input_end, prompt.identity.rewrite_checkpoint->frontier);
    // A checkpoint hint may fall inside a native block; it does not authorize
    // splitting an ordinary Window acceptance there. Retain a real earlier P
    // and its exact state/maps/index. Query coordinates and complete T stay
    // unchanged, and a pre-Query point cannot stand in for post-Query input.
    if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise) frontier=frontier/64*64;
    const auto query = memory_query_span(prompt);
    if (!frontier || (query.count && frontier < query.begin + query.count)) return 0;
    for (const auto& item : prompt.vision_items) if (!item.token_spans.empty() &&
        item.token_spans.front().begin < frontier &&
        frontier < item.token_spans.back().begin + item.token_spans.back().count) return 0;
    return frontier;
}

bool ProgramImpl::reuse_memory_input_checkpoint(SequenceState& sequence, std::uint32_t frontier,
                                                std::uint32_t fallback, bool query_protected) {
    auto& window = sequence.window;
    const auto limit = window.coverage.policy().extra_recompute_tokens;
    std::shared_ptr<KvmemPrefixCheckpoint> source;
    for (const auto kind : checkpoint_kinds(window)) {
        const auto& cp = memory_checkpoint_slot(window, kind);
        if (!cp || !input_reuse_source_allowed(cp->prefix.size(), frontier, limit, window.query_end) ||
            (source && cp->prefix.size() <= source->prefix.size()) ||
            !complete_memory_checkpoint(sequence, *cp)) continue;
        source = cp;
    }
    if (!source) return false;
    auto& input = window.checkpoints.slot(kvmem::CheckpointPurpose::InputReuse).data;
    const bool changed = input != source;
    input = std::move(source);
    // This role never retires QueryReplay. Its exact source remains necessary
    // throughout the probe, waiting-for-rewind and active-replay phases.
    if (changed && kvmem_options.verify_transfers)
        std::fprintf(stderr, "KVMEM_INPUT_REUSE action=%s frontier=%u earlier=%zu extra_tokens=%zu limit=%llu fallback=%u query_protected=%d\n",
            input->prefix.size() == frontier ? "share" : "nearby", frontier, input->prefix.size(),
            frontier - input->prefix.size(), static_cast<unsigned long long>(limit), fallback, int(query_protected));
    return true;
}

void ProgramImpl::capture_memory_input_reuse(SequenceState& sequence, std::uint32_t chunk_tokens,
                                             std::uint32_t frontier, std::uint32_t fallback,
                                             bool query_protected) noexcept {
    try {
        if (!chunk_tokens || sequence.text_kv_valid != frontier) return;
        // An anchor/coverage image captured at this same completed chunk can
        // serve both roles. Equal token position alone never proves validity.
        if (reuse_memory_input_checkpoint(sequence, frontier, fallback, query_protected)) return;
        copy_tail(sequence, prefill_hidden.slice(1, static_cast<std::int32_t>(chunk_tokens) - 1, 1));
        auto captured = capture_memory_checkpoint(sequence, true);
        sequence.window.checkpoints.slot(kvmem::CheckpointPurpose::InputReuse).data = std::move(captured);
        if (kvmem_options.verify_transfers)
            std::fprintf(stderr, "KVMEM_INPUT_REUSE action=capture frontier=%u earlier=%u extra_tokens=0 limit=%llu fallback=%u query_protected=%d\n",
                frontier, frontier, static_cast<unsigned long long>(sequence.window.coverage.policy().extra_recompute_tokens),
                fallback, int(query_protected));
    } catch (const std::exception& error) {
        // Optional input reuse must not consume the prior safe rewrite source,
        // an in-flight Query source, or the previously retained input image.
        std::fprintf(stderr, "KVMEM_INPUT_REUSE action=failed frontier=%u fallback=%u reason=%s\n",
            frontier, fallback, error.what());
    }
}

void ProgramImpl::prune_completed_memory_checkpoints(SequenceState& sequence) {
    auto& window = sequence.window;
    const auto limit = window.coverage.policy().extra_recompute_tokens;
    if (!limit) return;
    std::vector<std::shared_ptr<KvmemPrefixCheckpoint>> checkpoints;
    std::vector<CheckpointRecomputePoint> points;
    const auto* endpoint = memory_checkpoint(window, KvmemCheckpointKind::Endpoint);
    for (const auto kind : checkpoint_kinds(window)) {
        const auto& cp = memory_checkpoint_slot(window, kind);
        if (!cp || std::find(checkpoints.begin(), checkpoints.end(), cp) != checkpoints.end()) continue;
        checkpoints.push_back(cp);
        const auto frontier = cp->prefix.size();
        // The newest endpoint serves append; an input-side representative serves
        // repeat/regenerate. Do not replace that latter role by a pre-Query point
        // or by an endpoint beyond the next prompt's legal restore limit.
        const auto minimum = window.query_end && frontier >= window.query_end &&
            frontier < window.output_begin ? window.query_end : 0U;
        points.push_back({frontier, minimum, complete_memory_checkpoint(sequence, *cp),
                          cp.get() == endpoint || frontier == sequence.execution_frontier});
    }
    const auto replacements = checkpoint_recompute_plan(points, limit);
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
        if (replacements[i] == no_checkpoint_surrogate) continue;
        const auto& cp = checkpoints[i];
        const auto& earlier = checkpoints[replacements[i]];
        const bool query_checkpoint = memory_checkpoint(window, KvmemCheckpointKind::Base) == cp.get();
        if (kvmem_options.verify_transfers)
            std::fprintf(stderr, "KVMEM_CHECKPOINT_PRUNE frontier=%zu earlier=%zu extra_tokens=%zu limit=%llu extra_exact_capture_required=%d source_cold=%d\n",
                cp->prefix.size(), earlier->prefix.size(), cp->prefix.size() - earlier->prefix.size(),
                static_cast<unsigned long long>(limit), int(query_checkpoint), int(!earlier->state));
        window.coverage.erase(cp.get());
        for (auto& slot : window.checkpoints) if (slot.data == cp) slot.data.reset();
        // Outstanding I/O and foreign owners retain their own shared references.
        // Removing this owner's aliases never releases their borrowed bytes.
    }
}

void ProgramImpl::capture_memory_prefix(SequenceState& sequence, std::uint32_t chunk_tokens, bool query_checkpoint) {
    auto& window = sequence.window;
    const auto* previous = memory_checkpoint(window, query_checkpoint ? KvmemCheckpointKind::Base : KvmemCheckpointKind::PromptTail);
    if (!chunk_tokens || (previous && previous->prefix.size() >= sequence.text_kv_valid)) {
        throw std::logic_error("KVMem prefix checkpoint is not at an uncaptured evaluated boundary");
    }
    copy_tail(sequence, prefill_hidden.slice(1, static_cast<std::int32_t>(chunk_tokens) - 1, 1));
    // A normal prompt tail only accelerates a later request. A real Query
    // source (including native layerwise's admitted boundary) is execution.
    const bool required = query_checkpoint || bool(window.layerwise_request);
    std::shared_ptr<KvmemPrefixCheckpoint> checkpoint;
    try { checkpoint = capture_memory_checkpoint(sequence, !required); }
    catch (const std::exception& error) {
        if (required) throw;
        std::fprintf(stderr, "KVMEM_CHECKPOINT_CAPTURE purpose=prompt_tail skipped: %s\n", error.what());
        return;
    }
    publish_memory_checkpoint_source(window, checkpoint, query_checkpoint);
    if (required) window.execution_checkpoint = std::move(checkpoint);
    if (query_checkpoint) window.query_probe_swaps = window.swaps;
    if (kvmem_options.verify_transfers)
        std::fprintf(stderr, "KVMEM_CHECKPOINT_CAPTURE purpose=%s frontier=%u\n",
            query_checkpoint ? "query_replay" : "prompt_tail", sequence.text_kv_valid);
}

std::unique_ptr<KvmemPrefixCheckpoint> ProgramImpl::capture_memory_checkpoint(SequenceState& sequence, bool optional) {
    return capture_memory_checkpoint(sequence,NativeLayerwiseCheckpointRole::General,optional);
}
std::unique_ptr<KvmemPrefixCheckpoint> ProgramImpl::capture_memory_checkpoint(SequenceState& sequence,
    NativeLayerwiseCheckpointRole role,bool optional) {
    auto& window = sequence.window;
    const auto frontier = sequence.text_kv_valid;
    if (window.layerwise_rewrite_pending || (window.layerwise_request && window.layerwise_request->pending_native()) ||
        !frontier || frontier > sequence.ledger.size() || frontier != window.statistics_frontier ||
        window.graph.accepted_through!=frontier ||
        !sequence.tail_hidden_valid || sequence.state.fork_pending ||
        (backend_kv_pages && sequence.mtp_kv_valid != frontier)) {
        throw std::logic_error("KVMem checkpoint is not a complete committed boundary");
    }
    WindowMemoryBackend backend(*this, sequence, frontier);
    auto descriptor = backend.descriptor();
    kvmem::CheckpointIdentity identity{std::move(descriptor.identity), std::move(descriptor.layout), backend.stamp()};
    const auto history = window.selector->retrieval_checkpoint();
    const auto& statistics = window.statistics->config();
    const auto mean_bytes = frontier % statistics.block_tokens
        ? size_t(statistics.n_layer) * (size_t(statistics.n_embd_k) + 1) * sizeof(float) : 0;
    // This optional optimization must not retain a new immutable index when
    // a later metadata/native-image allocation refuses the checkpoint. Old CP
    // leases remain independent; only this window's unpublished cache rolls back.
    struct CanonicalCachePublication {
        KvmemWindowState& window;
        std::shared_ptr<const NativeCanonicalHistoryVersion> previous;
        std::uint64_t previous_epoch=0;
        bool enabled=false,committed=false;
        explicit CanonicalCachePublication(KvmemWindowState& value)
            :window(value),previous(value.canonical_source),previous_epoch(value.layer_views.source_epoch),
             enabled(bool(value.source_versions)) {}
        ~CanonicalCachePublication() noexcept {
            if (enabled && !committed) {
                window.canonical_source=std::move(previous);
                window.layer_views.source_epoch=previous_epoch;
            }
        }
    } canonical_publication(window);
    std::unique_ptr<NativeLayerwiseCheckpointCredit> credit;
    if (!optional && window.layerwise_request)
        credit=window.layerwise_request->take_checkpoint_admission(role,frontier,state_images->host_layout().image_bytes);
    std::shared_ptr<const NativeLayerwiseFeedbackSnapshot> checkpoint_feedback;
    if (window.layer_views.feedback) {
        const auto feedback_bytes=window.layer_views.feedback->allocated_bytes();
        if (credit && feedback_bytes>credit->feedback_bound)
            throw std::logic_error("native checkpoint feedback exceeds its Waiting snapshot bound");
        NativeSourceVersionCharge feedback_charge;
        if (credit) feedback_charge=credit->metadata.split(feedback_bytes);
        else if (role==NativeLayerwiseCheckpointRole::Endpoint && layerwise_source_account)
            feedback_charge=layerwise_source_account->reserve(feedback_bytes);
        else feedback_charge=reserve_native_source_feedback(layerwise_source_account,feedback_bytes);
        checkpoint_feedback=window.layer_views.feedback->funded_copy(std::move(feedback_charge));
    }
    NativeSourceVersionCharge admitted_index;
    if (credit) admitted_index=credit->metadata.split(credit->index_bound);
    const auto source=window.source_versions?freeze_canonical_source(sequence,credit?&admitted_index:nullptr):nullptr;
    const auto metadata = sizeof(KvmemPrefixCheckpoint) + KvmemPrefixCheckpoint::identity_bytes(identity) +
        size_t(frontier)*sizeof(TokenId) + sequence.prefix_identity.allocated_bytes() +
        window.pages.size()*sizeof(uint64_t) + mean_bytes + history.scores->capacity()*sizeof(double) +
        window.graph.bytes() + window.feedback.snapshot().bytes() + window.layer_views.allocated_bytes()-
        (window.layer_views.feedback?window.layer_views.feedback->allocated_bytes():0);
    const auto bytes = state_images->host_layout().image_bytes;
    // Copying then truncating identity retains its full allocation. Admit that
    // capacity, all attachments and the native image before constructing them.
    checkpoint_memory_room(sequence.window,(credit?0:(optional?2*bytes:bytes))+metadata,optional);
    NativeSourceVersionCharge metadata_admission;
    if (credit) {
        if (metadata+64>credit->checkpoint_bound || credit->metadata.account()!=layerwise_source_account)
            throw std::logic_error("native checkpoint metadata exceeds its derived Waiting bound");
        metadata_admission=credit->metadata.split(metadata+64);
    } else if (layerwise_source_account) metadata_admission=layerwise_source_account->reserve(metadata+64);
    auto checkpoint = std::make_unique<KvmemPrefixCheckpoint>();
    checkpoint->immutable_origin=next_checkpoint_origin.fetch_add(1);
    checkpoint->last_used=next_history_access.fetch_add(1);
    checkpoint->identity = std::move(identity);
    checkpoint->prefix.assign(sequence.ledger.begin(), sequence.ledger.begin() + frontier);
    checkpoint->prefix_identity = sequence.prefix_identity;
    checkpoint->prefix_identity.truncate(frontier);
    checkpoint->prefix_digest = sequence.prefix_digests.at(frontier);
    checkpoint->mean_tail = window.statistics->mean_checkpoint(frontier);
    checkpoint->history = history;
    checkpoint->graph=window.graph;
    checkpoint->feedback=window.feedback.snapshot();
    checkpoint->attention_scope=window.attention_scope;
    checkpoint->canonical_source=source;
    checkpoint->resident_pages.reserve(window.pages.size());
    const auto pages = kv_pages_for_tokens(frontier);
    for (auto id : window.pages) if (id < pages) checkpoint->resident_pages.push_back(id);
    // Layerwise owns its richer immutable canonical/index version. Legacy
    // owns the mainline sealed manifest. Never capture a second KV image
    // or bypass the layerwise Waiting credits to represent the same prefix.
    size_t added_metadata = 0;
    if (checkpoint->canonical_source) {
    if (window.layer_views.active()) {
        window.layer_views.validate(frontier);
        checkpoint->layer_views=window.layer_views;
        checkpoint->layer_views.feedback=std::move(checkpoint_feedback);
        checkpoint->layer_view_digest=checkpoint->layer_views.provenance_digest();
    }
    if (checkpoint->metadata_bytes() > metadata)
        throw std::logic_error("checkpoint metadata exceeded admission");
    added_metadata = checkpoint->metadata_bytes();
    if (metadata_admission.account()) {
        metadata_admission.shrink(checkpoint->metadata_bytes()+64);
        checkpoint->metadata_charge=std::make_shared<NativeSourceVersionCharge>(std::move(metadata_admission));
    }
    checkpoint->state = credit?std::move(credit->image):memory_checkpoint_pool->acquire(bytes);
    } else {
    archive_memory_window(sequence);
    for (uint32_t page=0;page<frontier/page_tokens;++page) window.archive.at(page).seal();
    reserve_memory_history(sequence, requests.at(sequence.lane),
        frontier % page_tokens ? backend.page_bytes : 0, optional);
    // Budget reclamation above may retire optional snapshots. Do not keep an
    // unaccounted local alias across that boundary merely to share metadata.
    std::shared_ptr<const kvmem::KvSnapshot> previous;
    for (const auto kind : checkpoint_kinds(window)) {
        const auto* saved = memory_checkpoint(window,kind);
        if (saved && saved->kv_snapshot && saved->prefix.size() <= frontier &&
            (!previous || saved->kv_snapshot->size() > previous->size())) previous=saved->kv_snapshot;
    }
    checkpoint->kv_snapshot=capture_kvmem_snapshot(window.archive,pages,frontier%page_tokens,memory_payload_storage,previous);
    if (frontier % page_tokens) memory_snapshot_tail_copy_bytes += backend.page_bytes;
    // Manifest allocation is transient metadata, not a second payload account.
    // Admit its actual footprint before publishing or allocating native state.
    const auto incremental_metadata = [&] {
        std::unordered_set<const void*> retained_metadata;
        const auto remember_metadata = [&](const KvmemPrefixCheckpoint& cp) {
            if (cp.kv_snapshot) cp.kv_snapshot->account_metadata([&](const void* id, size_t) {
                retained_metadata.insert(id);
            });
        };
        for (const auto& lane : continuation_states)
            if (lane.window.statistics) visit_memory_checkpoints(lane.window, remember_metadata);
        for (const auto& owner : memory_histories)
            if (owner) visit_memory_checkpoints(*owner, remember_metadata);
        if (const auto* transaction = std::get_if<MaterializationTransaction>(&context_transaction_);
            transaction && transaction->memory_history && transaction->memory_history->fork)
            visit_memory_checkpoints(*transaction->memory_history->fork, remember_metadata);
        if (memory_coverage_transfer) remember_metadata(*memory_coverage_transfer->checkpoint);
        auto added_metadata = checkpoint->metadata_bytes() - checkpoint->kv_snapshot->metadata_bytes();
        checkpoint->kv_snapshot->account_metadata([&](const void* id, size_t size) {
            if (retained_metadata.insert(id).second) added_metadata += size;
        });
        return added_metadata;
    };
    do {
        added_metadata = incremental_metadata();
        checkpoint_memory_room(window,(optional ? 2*bytes : bytes)+added_metadata,optional);
        // Admission can evict the last published owner of an inherited origin.
        // Re-evaluate the candidate's incremental metadata after that reclamation.
    } while (incremental_metadata() > added_metadata);
    checkpoint->state = memory_checkpoint_pool->acquire(bytes);
    }
    std::memset(checkpoint->state->data(), 0, bytes);
    std::array<std::byte*, 1> host{static_cast<std::byte*>(checkpoint->state->data())};
    state_images->copy_to_host_segments(state_store->physical_slot(sequence.state.write),
        host, bytes, compute_streams);
    device.synchronize();
    memory_snapshot_view_bytes+=kvmem_checkpoint_payload_bytes(*checkpoint);
    if (kvmem_options.verify_transfers) {
        std::fprintf(stderr, "KVMEM_PREFIX_CHECKPOINT frontier=%u state_bytes=%zu metadata_bytes=%llu admitted_metadata_bytes=%zu\n",
            frontier, bytes, (unsigned long long)checkpoint->metadata_bytes(), added_metadata);
        if (window.coverage.policy().enabled) {
            const auto staging = kvmem_options.disk_bytes ? bytes : 0;
            // The image is already in the pool; its unpublished metadata is not
            // yet reachable through the retained/active checkpoint directories.
            const auto charged = memory_summary().kvmem.checkpoint_bytes + added_metadata + staging;
            std::fprintf(stderr, "KVMEM_CHECKPOINT_HOST charged_bytes=%llu budget_bytes=%llu\n",
                (unsigned long long)charged, (unsigned long long)(window.coverage.policy().host_bytes*max_concurrency));
        }
    }
    canonical_publication.committed=true;
    if (credit) credit->published=true;
    return checkpoint;
}

std::shared_ptr<KvmemPrefixCheckpoint>& ProgramImpl::memory_checkpoint_slot(KvmemWindowState& window,
                                                                          KvmemCheckpointKind kind) {
    switch (kind) {
    case KvmemCheckpointKind::Base: return window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay).data;
    case KvmemCheckpointKind::Endpoint: return window.checkpoints.slot(kvmem::CheckpointPurpose::Endpoint).data;
    case KvmemCheckpointKind::InputFallback: return window.checkpoints.slot(kvmem::CheckpointPurpose::InputFallback).data;
    case KvmemCheckpointKind::Reconstruction: return window.checkpoints.slot(kvmem::CheckpointPurpose::Reconstruction).data;
    case KvmemCheckpointKind::ReuseAnchor: return window.checkpoints.slot(kvmem::CheckpointPurpose::ReuseAnchor).data;
    case KvmemCheckpointKind::PromptTail: return window.checkpoints.slot(kvmem::CheckpointPurpose::PromptTail).data;
    case KvmemCheckpointKind::InputReuse: return window.checkpoints.slot(kvmem::CheckpointPurpose::InputReuse).data;
    }
    const auto index = unsigned(kind)-unsigned(KvmemCheckpointKind::CoverageBegin);
    if (auto* entry=window.coverage.at(index)) return entry->record.data;
    throw std::logic_error("invalid KVMem checkpoint kind");
}

const KvmemPrefixCheckpoint* ProgramImpl::memory_checkpoint(const KvmemWindowState& window,
                                                           KvmemCheckpointKind kind) const {
    kvmem::CheckpointPurpose purpose;
    switch (kind) {
    case KvmemCheckpointKind::Base: purpose = kvmem::CheckpointPurpose::QueryReplay; break;
    case KvmemCheckpointKind::Endpoint: purpose = kvmem::CheckpointPurpose::Endpoint; break;
    case KvmemCheckpointKind::InputFallback: purpose = kvmem::CheckpointPurpose::InputFallback; break;
    case KvmemCheckpointKind::Reconstruction: purpose = kvmem::CheckpointPurpose::Reconstruction; break;
    case KvmemCheckpointKind::ReuseAnchor: purpose = kvmem::CheckpointPurpose::ReuseAnchor; break;
    case KvmemCheckpointKind::PromptTail: purpose = kvmem::CheckpointPurpose::PromptTail; break;
    case KvmemCheckpointKind::InputReuse: purpose = kvmem::CheckpointPurpose::InputReuse; break;
    default: {
        const auto* entry=window.coverage.at(unsigned(kind)-unsigned(KvmemCheckpointKind::CoverageBegin));
        return entry ? entry->record.data.get() : nullptr;
    }
    }
    const auto record = window.checkpoints.find(purpose);
    return record ? record->data.get() : nullptr;
}

std::uint32_t ProgramImpl::memory_observed_prefix(const PreparedPromptData& prompt) const {
    if (!prompt.identity.reusable) return 0;
    std::size_t best = 0;
    for (const auto& history : memory_histories) {
        if (!history || !history->stamp.valid) continue;
        for (const auto kind : checkpoint_kinds(*history)) {
            const auto* checkpoint = memory_checkpoint(*history, kind);
            if (!checkpoint) continue;
            const auto limit = std::min(prompt.token_ids.size(), checkpoint->prefix.size());
            std::size_t common = 0;
            while (common < limit && prompt.token_ids[common] == checkpoint->prefix[common]) ++common;
            // This is a capture hint, never permission to restore old state.
            best = std::max(best, common);
        }
    }
    return static_cast<std::uint32_t>(best);
}

std::uint32_t ProgramImpl::memory_reuse_anchor(const PreparedPromptData& prompt, std::uint32_t base,
                                             std::uint32_t observed) const {
    const auto end = prompt.token_ids.size() > 0 ? prompt.token_ids.size() - 1 : 0;
    const auto workspace=backend_kv_pages ? std::max(draft_window,ngram_draft_window)+draft_window : 0;
    const bool has_query=kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise?
        memory_query_span(prompt).count!=0:bool(prompt.memory_query);
    const auto query = has_query && prompt.token_ids.size()+workspace > kvmem_window_tokens
        ? std::max<std::size_t>(base, memory_query_span(prompt).begin) : std::max<std::size_t>(base, end);
    std::vector<kvmem::PrefixRange> groups;
    for (const auto& item : prompt.vision_items) {
        if (!item.token_spans.empty()) {
            const auto& first = item.token_spans.front();
            const auto& last = item.token_spans.back();
            groups.push_back({first.begin, last.begin + last.count});
        }
    }
    auto anchor=kvmem::prefix_anchor(base, observed, query, groups);
    if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise)
        anchor=std::max<std::uint64_t>(base,layerwise_media_replay_begin(prompt,anchor,64));
    return static_cast<std::uint32_t>(anchor);
}

void ProgramImpl::capture_memory_anchor(SequenceState& sequence, std::uint32_t chunk_tokens) noexcept {
    try {
        auto& window = sequence.window;
        for (const auto kind : checkpoint_kinds(window)) {
            const auto& candidate = memory_checkpoint_slot(window, kind);
            if (candidate && candidate->prefix.size() == sequence.text_kv_valid) {
                auto shared = candidate;
                memory_checkpoint_slot(window, KvmemCheckpointKind::ReuseAnchor) = std::move(shared);
                window.coverage.remember({kvmem::CheckpointPurpose::ReuseAnchor,
                    memory_checkpoint_slot(window,KvmemCheckpointKind::ReuseAnchor)},kvmem::CoveragePurpose::Anchor);
                window.checkpoints.prune();
                progress_checkpoint_coverage(sequence.window);
                return;
            }
        }
        if (!chunk_tokens) return; // A restored boundary can only alias an existing complete state.
        if (skip_memory_coverage(sequence)) return;
        copy_tail(sequence, prefill_hidden.slice(1, static_cast<std::int32_t>(chunk_tokens) - 1, 1));
        { auto cp = capture_memory_checkpoint(sequence); std::fprintf(stderr,"KVMEM_ANCHOR_CAPTURE frontier=%zu tok0=%d tok1=%d tok2=%d tok3=%d\n",(size_t)sequence.text_kv_valid,(int)sequence.ledger.empty()?-1:(int)sequence.ledger[0],sequence.ledger.size()>1?(int)sequence.ledger[1]:-1,sequence.ledger.size()>2?(int)sequence.ledger[2]:-1,sequence.ledger.size()>3?(int)sequence.ledger[3]:-1); memory_checkpoint_slot(window, KvmemCheckpointKind::ReuseAnchor) = std::move(cp); }
        window.coverage.remember({kvmem::CheckpointPurpose::ReuseAnchor,
            memory_checkpoint_slot(window,KvmemCheckpointKind::ReuseAnchor)},kvmem::CoveragePurpose::Anchor);
        window.checkpoints.prune();
        progress_checkpoint_coverage(sequence.window);
        if (kvmem_options.verify_transfers)
            std::fprintf(stderr, "KVMEM_REUSE_ANCHOR frontier=%u committed=1\n", sequence.text_kv_valid);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "KVMEM_REUSE_ANCHOR capture skipped: %s\n", error.what());
    }
}

std::uint64_t ProgramImpl::borrowed_memory_history() const noexcept {
    const auto* transaction=std::get_if<MaterializationTransaction>(&context_transaction_);
    if (!transaction) return 0;
    if (transaction->memory_history)
        return transaction->memory_history->directory_borrowed ? transaction->memory_history->generation : 0;
    const auto& staged=requests[transaction->destination.value].prefill;
    return staged ? staged->memory_restore_generation : 0;
}

bool ProgramImpl::retained_history_pinned(std::size_t slot) const {
    const auto& history = *memory_histories[slot];
    const auto generation = history.stamp.session.id;
    if ((memory_idle_transfer && memory_idle_transfer->history == slot) ||
        borrowed_memory_history() == generation) return true;
    bool transferring = false;
    if (memory_coverage_transfer) visit_memory_checkpoints(history, [&](const auto& cp) {
        transferring |= &cp == memory_coverage_transfer->checkpoint.get();
    });
    return transferring;
}

std::optional<std::uint64_t> ProgramImpl::oldest_retained_checkpoint(std::optional<std::uint32_t> hot_limit) const {
    struct Point { std::uint64_t used = 0; bool pinned = false; };
    std::unordered_map<std::uint64_t, Point> points;
    for (std::size_t i = 0; i < memory_histories.size(); ++i) {
        if (!memory_histories[i]) continue;
        const bool pinned = retained_history_pinned(i);
        visit_memory_checkpoints(*memory_histories[i], [&](const auto& cp) {
            // Byte pressure can reclaim an old cold manifest before a newer hot
            // point. An explicit count limit applies only to hot native images.
            if (!cp.state && (hot_limit || !cp.cold_state)) return;
            auto& point = points[cp.immutable_origin];
            point.used = std::max(point.used, cp.last_used);
            point.pinned |= pinned;
        });
    }
    if (points.size() <= hot_limit.value_or(0)) return {};
    auto oldest = points.end();
    for (auto it = points.begin(); it != points.end(); ++it)
        if (!it->second.pinned && (oldest == points.end() ||
            std::tie(it->second.used, it->first) < std::tie(oldest->second.used, oldest->first))) oldest = it;
    if (oldest == points.end()) return {};
    return oldest->first;
}

bool ProgramImpl::evict_retained_checkpoint(std::optional<std::uint32_t> hot_limit) {
    const auto victim = oldest_retained_checkpoint(hot_limit);
    if (!victim) return false;
    if (kvmem_options.verify_transfers)
        std::fprintf(stderr, "KVMEM_CHECKPOINT_EVICT reason=%s origin=%llu\n",
            hot_limit ? "count" : "metadata", (unsigned long long)*victim);
    const auto matches = [&](const auto& cp) {
        return cp && (!hot_limit || cp->state) && cp->immutable_origin == *victim;
    };
    for (auto& history : memory_histories) if (history) {
        bool removed = false;
        for (auto& record : history->checkpoints) if (matches(record.data)) {
            record.data.reset();
            removed = true;
        }
        for (auto& entry : history->coverage) if (entry.info.identity && matches(entry.record.data)) {
            entry = {};
            removed = true;
        }
        if (removed) {
            bool remaining = false;
            visit_memory_checkpoints(*history, [&](const auto&) { remaining = true; });
            if (!remaining) { history.reset(); ++memory_history_evictions; }
        }
    }
    return true;
}

void ProgramImpl::trim_hot_checkpoints() {
    const auto before = count_evictions;
    while (evict_retained_checkpoint(kvmem_options.checkpoint_target)) ++count_evictions;
    if (count_evictions != before) memory_checkpoint_pool->trim();
}

bool ProgramImpl::reclaim_idle_metadata(std::uint64_t shortfall) {
    // Capture has unwound. Aliases can keep a removed history's bytes live.
    const auto& account=layerwise_source_account;
    const auto before=account->charged_bytes();
    if (shortfall>before) return false;
    const auto target=before-shortfall;
    memory_checkpoint_pool->trim();
    while (account->charged_bytes()>target) {
        if (!evict_retained_checkpoint(std::nullopt)) return false;
        ++metadata_evictions;
        memory_checkpoint_pool->trim();
    }
    return true;
}

void ProgramImpl::capture_memory_endpoint(SequenceState& sequence, const RequestControl& request) noexcept {
    if (sequence.window.layerwise_request) {
        try {sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();}
        catch (...) {sequence.window.stamp.valid=false;return;}
    }
    if (!kvmem_window_tokens || !request.allow_memory_reuse || !sequence.window.statistics ||
        request.lifecycle != Lifecycle::Finishable) return;
    try {
        sequence.window.graph.reserve_extra(sequence.window.feedback.snapshot().bytes());
        sequence.window.feedback.finish_output();
        sequence.window.graph.include_feedback(sequence.window.feedback.snapshot().bytes());
    }
    catch(const std::exception& error) {
        std::fprintf(stderr,"KVMEM_ATTENTION finish failed: %s\n",error.what()); return;
    }
    const auto frontier = sequence.execution_frontier;
    if (sequence.text_kv_valid != frontier || !sequence.tail_hidden_valid ||
        sequence.state.fork_pending || (backend_kv_pages && sequence.mtp_kv_valid != frontier)) return;
    // Endpoint export is optional cross-request retention. Keep Query/replay
    // and accepted-state cleanup above, but avoid a copy for a short history.
    if (!kvmem::admit_content_history(frontier, kvmem_options.cache_min_tokens)) return;
    if (!sequence.window.coverage.policy().extra_recompute_tokens &&
        !sequence.window.query_replay_active &&
        memory_checkpoint(sequence.window, KvmemCheckpointKind::PromptTail)) {
        // Normal finish has accepted the replay. Retire its superseded T=0
        // execution role before allocating the endpoint, preserving the original
        // single-Base peak rather than holding Query + tail + a new endpoint.
        memory_checkpoint_slot(sequence.window, KvmemCheckpointKind::Base).reset();
    }
    for (const auto kind : kKvmemCheckpointKinds)
        if (const auto* checkpoint = memory_checkpoint(sequence.window, kind);
            checkpoint && checkpoint->prefix.size() == frontier) return;
    try {
        const auto started = Clock::now();
        for (;;) {
            try {
                auto checkpoint=capture_memory_checkpoint(sequence,NativeLayerwiseCheckpointRole::Endpoint,false);
                memory_checkpoint_slot(sequence.window,KvmemCheckpointKind::Endpoint)=std::move(checkpoint);
                break;
            } catch (const NativeSourceQuotaExceeded& failure) {
                if (!layerwise_source_account || failure.account!=layerwise_source_account.get() ||
                    failure.growth>layerwise_source_account->limit() || !reclaim_idle_metadata(failure.shortfall))
                    throw;
            }
        }
        sequence.window.coverage.remember(sequence.window.checkpoints.slot(kvmem::CheckpointPurpose::Endpoint),kvmem::CoveragePurpose::Endpoint);
        progress_checkpoint_coverage(sequence.window);
        if (kvmem_options.verify_transfers)
            std::fprintf(stderr, "KVMEM_ENDPOINT frontier=%u committed=1 capture_ms=%.3f\n", frontier,
                std::chrono::duration<double, std::milli>(Clock::now() - started).count());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "KVMEM_ENDPOINT capture skipped: %s\n", error.what());
    }
}

bool ProgramImpl::memory_user_already_evaluated(const PreparedPromptData& prompt,
                                               std::uint32_t frontier) const {
    if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise) {
        const auto* policy=prompt.layerwise_policy.get();
        return policy && policy->bound && policy->exact_source && policy->source_history==frontier &&
            policy->request.reselect==KvmemReselect::Auto && policy->original_query &&
            !policy->effective_query && policy->original_query->end<=frontier;
    }
    if (!prompt.memory_query) return false;
    const auto query = memory_query_span(prompt);
    // Caller proved the complete token/position prefix. Continuation is an
    // input-boundary fact and does not require retained Query feature rows.
    return query.count && query.begin+query.count<=frontier;
}

void ProgramImpl::capture_memory_rewrite(SequenceState& sequence, KvmemCheckpointKind kind) noexcept {
    auto& window = sequence.window;
    const auto* purpose = kind == KvmemCheckpointKind::InputFallback ? "input" : "reconstruction";
    try {
        if (kind != KvmemCheckpointKind::InputFallback && kind != KvmemCheckpointKind::Reconstruction)
            throw std::logic_error("invalid KVMem rewrite checkpoint purpose");
        if ((!window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay).data ||
             window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay).data->prefix.size() != sequence.text_kv_valid) &&
            (!window.checkpoints.slot(kvmem::CheckpointPurpose::PromptTail).data ||
             window.checkpoints.slot(kvmem::CheckpointPurpose::PromptTail).data->prefix.size() != sequence.text_kv_valid))
            memory_checkpoint_slot(window, kind) = capture_memory_checkpoint(sequence);
        if (kvmem_options.verify_transfers)
            std::fprintf(stderr, "KVMEM_REWRITE purpose=%s frontier=%u canonical=1\n",
                         purpose, sequence.text_kv_valid);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "KVMEM_REWRITE purpose=%s capture skipped: %s\n", purpose, error.what());
    }
    if (kind == KvmemCheckpointKind::Reconstruction) window.reconstruction_frontier = 0;
}

void ProgramImpl::capture_memory_reconstruction_if_ready(SequenceState& sequence) {
    auto& window = sequence.window;
    if (window.reconstruction_frontier < sequence.text_kv_valid) window.reconstruction_frontier = 0;
    if (!kvmem_window_tokens || !requests[sequence.lane].allow_memory_reuse ||
        !window.reconstruction_frontier || window.reconstruction_frontier != sequence.text_kv_valid ||
        sequence.execution_frontier != sequence.text_kv_valid ||
        (backend_kv_pages && sequence.mtp_kv_valid != sequence.text_kv_valid)) return;
    capture_memory_rewrite(sequence, KvmemCheckpointKind::Reconstruction);
}

bool ProgramImpl::rewind_memory_query(SequenceState& sequence) {
    auto& window = sequence.window;
    if (!window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay).data || window.query_replayed ||
        window.query_tokens != window.query_end - window.query_begin ||
        sequence.state.read != sequence.state.write || sequence.state.fork_pending) {
        throw std::logic_error("KVMem query replay has no complete exclusive checkpoint");
    }
    const auto& checkpoint = *window.checkpoints.slot(kvmem::CheckpointPurpose::QueryReplay).data;
    if (checkpoint.prefix.size() != window.query_begin) {
        throw std::logic_error("KVMem query checkpoint is not the current query boundary");
    }
    const auto frontier=uint32_t(checkpoint.prefix.size());
    const auto pages=kv_pages_for_tokens(frontier);
    window.query_required=kvmem::query_prefix_required(frontier,page_tokens,
        kvmem_options.sink_blocks(),kvmem_options.recent_blocks(),window.media_pages);
    score_memory_query(sequence,window.query_required,&checkpoint);
    std::vector<uint32_t> candidates;
    std::vector<double> scores;
    for(uint32_t id=0;id<pages;++id) {candidates.push_back(id);scores.push_back(window.selector->selection_score(id));}
    window.query_selected=window.selector->pick_scored_blocks(candidates,scores,window.query_required,
        kvmem_options.selected_tokens/page_tokens,true);
#ifdef NINFER_KVMEM_QUERY_TEST_HOOKS
    std::fprintf(stderr,"KVMEM_QUERY_TEST phase=selected lane=%u rows=%u pages=",sequence.lane,window.query_tokens);
    for (auto page:window.query_selected) std::fprintf(stderr,"%u,",page);
    std::fprintf(stderr,"\n");
#endif
    const auto admission=kvmem::streaming_query_replay_plan({window.query_begin,window.query_end},frontier,
        sequence.text_kv_valid,kvmem_options.query_replay_max_tokens,page_tokens,
        window.query_selected.size(),kvmem_window_tokens/page_tokens,
        backend_kv_pages ? std::max(draft_window,ngram_draft_window)+draft_window : 0);
    auto next=window.query_selected;
    for(auto id=frontier/page_tokens;id<kv_pages_for_tokens(sequence.text_kv_valid);++id)
        next.push_back(id);
    std::sort(next.begin(),next.end());
    next.erase(std::unique(next.begin(),next.end()),next.end());
    const bool unchanged=window.query_probe_swaps==window.swaps && next==window.pages;
    if(!admission.admitted || unchanged) {
        window.query_replayed=true;
        window.query_selected.clear();window.query_required.clear();
        if(kvmem_options.verify_transfers) std::fprintf(stderr,
            "KVMEM_PREFILL_DECISION path=%s reason=%s replay_rows=0\n",
            unchanged?"unchanged_selection":"query_replay_skipped",
            unchanged?"same_attention_view":admission.reason);
        return false;
    }
    const auto previous_frontier = sequence.text_kv_valid;
    window.query_replayed = true; // Probe Q stays frozen while replay replaces K once.
    window.query_replay_active=true;
    restore_memory_prefix(sequence, checkpoint, false, true);
    if (kvmem_options.verify_transfers) {
        std::fprintf(stderr, "KVMEM_QUERY_REPLAY from=%u to=%u query_tokens=%u replay_rows=%u prefix_match=1 state_exact=1\n",
            previous_frontier, sequence.text_kv_valid, window.query_tokens,previous_frontier-sequence.text_kv_valid);
    }
    return true;
}

void ProgramImpl::restore_memory_prefix(SequenceState& sequence, const KvmemPrefixCheckpoint& checkpoint,
                                        bool preserve_view, bool allow_pending, bool resident_native) {
    restore_memory_prefix(sequence,checkpoint,preserve_view,allow_pending,resident_native,nullptr);
}

void ProgramImpl::restore_memory_prefix(SequenceState& sequence, const KvmemPrefixCheckpoint& checkpoint,
                                        bool preserve_view, bool allow_pending, bool resident_native,
                                        KvmemHistoryPreparation::Work* prepared) {
    auto& window = sequence.window;
    if (window.layerwise_request)
        throw std::logic_error("native checkpoint restore must retire its current request feedback owner first");
    const auto frontier = static_cast<std::uint32_t>(checkpoint.prefix.size());
    WindowMemoryBackend backend(*this, sequence, sequence.text_kv_valid);
    const auto descriptor = backend.descriptor();
    const kvmem::CheckpointIdentity expected{descriptor.identity, descriptor.layout, checkpoint.identity.stamp};
    if (window.layerwise_rewrite_pending || !checkpoint.identity.compatible_with(expected) ||
        !(checkpoint.identity.stamp.session == window.stamp.session) ||
        frontier != checkpoint.identity.stamp.frontier || frontier > sequence.ledger.size() ||
        !std::equal(checkpoint.prefix.begin(), checkpoint.prefix.end(), sequence.ledger.begin()) ||
        !checkpoint.prefix_identity.prefix_equals(sequence.prefix_identity, frontier)) {
        throw std::logic_error("KVMem rejected a stale query checkpoint before mutation");
    }
    if (checkpoint.layer_views.active()) {
        checkpoint.layer_views.validate(frontier);
        if (checkpoint.layer_views.provenance_digest()!=checkpoint.layer_view_digest)
            throw std::logic_error("KVMem checkpoint lost its complete layer-map provenance");
        if (!preserve_view)
            throw std::logic_error("a layerwise checkpoint requires an explicit layerwise Query owner");
    }
    const auto bytes = state_images->host_layout().image_bytes;
    // All prefix records were made durable at capture. Query appends cannot alter
    // native values/scales in earlier rows; the partial page is explicitly clipped.
    const auto pages = kv_pages_for_tokens(frontier);
    std::vector<KvmemHostRecord> restored_archive;
    std::vector<kvmem::HostKvRecord> source_records;
    std::vector<std::uint64_t> source_versions;
    std::unique_ptr<kvmem::RawKvStore> source_index;
    NativeSourceVersionCharge restore_charge;
    if (checkpoint.canonical_source) {
        const auto& source=*checkpoint.canonical_source;source.validate();
        if (source.frontier!=frontier || source.descriptor.identity!=descriptor.identity || source.descriptor.layout!=descriptor.layout ||
            (checkpoint.layer_views.active() && checkpoint.layer_views.source_epoch!=source.epoch))
            throw std::logic_error("native checkpoint immutable source geometry/provenance changed");
        const auto copy_bytes=source.mean_index->allocated_bytes()+
            std::uint64_t(pages)*(sizeof(kvmem::HostKvRecord)+sizeof(std::uint64_t));
        if (prepared) {
            if (prepared->layerwise_restore_source.get()!=&source || prepared->layerwise_restore_epoch!=source.epoch ||
                prepared->layerwise_restore_frontier!=frontier || prepared->layerwise_restore_copy_bytes!=copy_bytes ||
                prepared->layerwise_restore_metadata.account()!=source.charge.account() ||
                prepared->layerwise_restore_metadata.bytes()<copy_bytes)
                throw std::logic_error("native checkpoint restore lost its exact Waiting metadata admission");
            // Reuse the already admitted bytes, rather than reserving a second
            // copy. Work's own finite metadata stays charged until its owner dies.
            restore_charge=prepared->layerwise_restore_metadata.split(copy_bytes);
            prepared->layerwise_restore_source.reset();prepared->layerwise_restore_epoch=0;
            prepared->layerwise_restore_frontier=0;prepared->layerwise_restore_copy_bytes=0;
        } else restore_charge=source.charge.account()->reserve(copy_bytes);
        source_records.reserve(pages);source_versions.reserve(pages);
        for (std::uint32_t id=0;id<pages;++id) {
            source_records.push_back(source.records[id].fork());source_versions.push_back(source.valid_tokens[id]);
        }
        source_index=source.mean_index->fork_mean_prefix(frontier);
    } else {
        if (window.source_versions || window.layer_views.active())
            throw std::logic_error("native branch restore requires checkpoint-owned immutable canonical/index sources");
    if (!kvmem_checkpoint_payload_covers(checkpoint, pages, backend.page_bytes))
        throw std::logic_error("KVMem checkpoint lost sealed native prefix");
    // A materialization transaction has already prepared private resident copies
    // from this exact snapshot. In-lane Query rewind instead stages new handles.
    restored_archive = resident_native ? std::vector<KvmemHostRecord>{}
                                           : fork_kvmem_snapshot(*checkpoint.kv_snapshot);
    if (resident_native) {
        if (window.archive.size() < pages || window.host_versions.size() < pages)
            throw std::logic_error("KVMem prepared checkpoint lost native prefix");
        for (std::uint32_t id = 0; id < pages; ++id)
            if (!window.archive[id] || window.host_versions[id] != valid_columns(id, frontier))
                throw std::logic_error("KVMem prepared checkpoint has an incomplete native prefix");
    }
    }
    if(checkpoint.graph.accepted_through!=frontier || checkpoint.graph.block_tokens!=page_tokens)
        throw std::logic_error("KVMem checkpoint graph has a different accepted prefix");
    if (!checkpoint.state) {
        checkpoint_memory_room(sequence.window, bytes);
        auto loaded = memory_checkpoint_pool->acquire(bytes);
        checkpoint.read_state(loaded->data(), loaded->size());
        auto& mutable_checkpoint = const_cast<KvmemPrefixCheckpoint&>(checkpoint);
        mutable_checkpoint.state = std::move(loaded);
        mutable_checkpoint.cold_state = {};
    }
    auto restored_graph=checkpoint.graph;
    restored_graph.set_messages(window.request_messages);
    auto restored_feedback=window.feedback;
    restored_feedback.restore(checkpoint.feedback);
    if (source_index) {
        window.statistics=std::move(source_index);window.archive=std::move(source_records);window.host_versions=std::move(source_versions);
        window.source_versions=checkpoint.canonical_source->charge.account();window.canonical_source=checkpoint.canonical_source;
    } else {
        window.statistics->truncate_to(frontier);
        window.statistics->restore_mean_checkpoint(frontier, checkpoint.mean_tail);window.canonical_source.reset();
    }
    window.selector->truncate_to(frontier);
    if (preserve_view) window.selector->restore_retrieval(checkpoint.history);
    window.graph=std::move(restored_graph);
    ++window.graph.epoch;
    window.feedback=std::move(restored_feedback);
    // Query replay happens inside this request's prefill: preserve its fresh
    // generation parser state. A resumed native continuation restores its own.
    if(preserve_view) window.attention_scope=checkpoint.attention_scope;
    window.statistics_frontier = frontier;
    if (!resident_native && !checkpoint.canonical_source) window.archive=std::move(restored_archive);
    window.archive.resize(pages);
    window.host_versions.resize(pages);
    for (uint32_t page = 0; page < pages; ++page)
        window.host_versions[page] = valid_columns(page, frontier);
    window.payload_bytes = pages * backend.page_bytes;
    // A consumed history has one archive. Rewinding explicitly revokes later states
    // before their payload/statistics can be overwritten; no full-history COW is needed.
    window.coverage.truncate(frontier);
    for (const auto kind : kKvmemCheckpointKinds) {
        auto& slot = memory_checkpoint_slot(window, kind);
        if (slot && slot->prefix.size() > frontier) slot.reset();
    }
    sequence.text_kv_valid = frontier;
    if (speculative_backend == SpeculativeBackend::DFlash2) {
        sequence.dflash_context_frontier = frontier;
        const auto recent = static_cast<std::uint64_t>(kvmem_options.recent_blocks()) * page_tokens;
        sequence.dflash_context_floor = kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise ? 0U : frontier > recent
            ? static_cast<std::uint32_t>(frontier - recent) : 0U;
        runtime::clamp_dflash_context_floor(sequence.dflash_context_floor,
                                            sequence.dflash_context_frontier);
    }
    if (backend_kv_pages) { sequence.mtp_kv_valid = frontier; sequence.mtp_draft_count = 0; }
    ++window.stamp.execution_history;
    state_store->begin_active_overwrite(sequence.state.write);
    std::array<const std::byte*, 1> host{static_cast<const std::byte*>(checkpoint.state->data())};
    state_images->copy_from_host_segments(host, bytes,
        state_store->physical_slot(sequence.state.write), compute_streams);
    device.synchronize();
    if (kvmem_options.verify_transfers) {
        PinnedHostBuffer verify(bytes);
        std::memset(verify.data(), 0, bytes);
        std::array<std::byte*, 1> destination{static_cast<std::byte*>(verify.data())};
        state_images->copy_to_host_segments(state_store->physical_slot(sequence.state.write),
            destination, bytes, compute_streams);
        device.synchronize();
        if (std::memcmp(verify.data(), checkpoint.state->data(), bytes)) {
            throw std::logic_error("KVMem query StateImage restore changed native bytes");
        }
    }
    if (checkpoint.layer_views.active() || checkpoint.canonical_source) {
        // A physical page can hold different canonical IDs in different model
        // stripes. Restoring one representative full record would silently
        // replace every other layer's execution history. Restore all exact maps
        // through the same private, byte-preserving transport as fresh Query.
        window.layerwise_rewrite_pending=true;
        try {
            WindowMemoryBackend native(*this,sequence,frontier,resident_native);
            NativeFrozenLayerArchive archive{native.descriptor(),native.snapshot(),{}};
            archive.canonical.resident.clear();
            archive.records.reserve(archive.canonical.blocks.size());
            for (std::size_t id=0;id<archive.canonical.blocks.size();++id)
                archive.records.push_back(window.archive[id].source());
            auto maps=checkpoint.layer_views;
            const auto& types=parameters.model.config().text.layer_types;
            std::vector<std::uint32_t> target_layers;
            for (std::uint32_t model=0;model<types.size();++model)
                if (types[model]==MixerKind::FullAttention) target_layers.push_back(model);
            if (!maps.active()) {
                const std::vector<std::uint32_t> resident(checkpoint.resident_pages.begin(),checkpoint.resident_pages.end());
                maps.initialize(target_layers,resident,checkpoint.identity.stamp.view_version,frontier,bool(backend_kv_pages));
            }
            if (checkpoint.canonical_source) maps.source_epoch=checkpoint.canonical_source->epoch;
            if (maps.target.size()!=target_layers.size() || maps.has_auxiliary!=bool(backend_kv_pages))
                throw std::logic_error("layerwise checkpoint differs from the native model plane inventory");
            for (std::size_t i=0;i<target_layers.size();++i)
                if (maps.target[i].model_layer!=target_layers[i])
                    throw std::logic_error("layerwise checkpoint changed an original model layer identity");
            const auto extent=maps.validate(frontier);
            if (extent>kvmem_window_tokens || (maps.has_auxiliary &&
                frontier-maps.auxiliary_removed_tokens>kvmem_window_tokens))
                throw std::logic_error("layerwise checkpoint exceeds native compact capacity");
            const auto pin_bytes=std::max(native.layout.page_stride,
                native.mtp_layout?native.mtp_layout->page_stride:std::size_t(0));
            if (!memory_kv_staging || memory_kv_staging->size()<pin_bytes) {
                memory_kv_staging.reset();memory_kv_staging=std::make_unique<PinnedHostBuffer>(pin_bytes);
            }
            // Reserve every required COW destination before issuing any copies
            // in either native pool. The accepted State checkpoint and sealed
            // canonical record sources above remain alive on every failure.
            KVLayerStripeWrite target(*text_kv_addresses,sequence.kv->text,0,
                text_kv_addresses->mapped_pages(sequence.kv->text),device,compute_streams);
            std::unique_ptr<KVLayerStripeWrite> auxiliary;
            if (backend_kv_pages) auxiliary=std::make_unique<KVLayerStripeWrite>(*backend_kv_addresses,
                *sequence.kv->backend,0,backend_kv_addresses->mapped_pages(*sequence.kv->backend),device,compute_streams);
            target.copy_native_pages();if (auxiliary) auxiliary->copy_native_pages();
            target.commit_unpublished_destination();if (auxiliary) auxiliary->commit_unpublished_destination();
            text_kv_addresses->ensure_mapped_to_tokens(sequence.kv->text,static_cast<std::uint32_t>(extent),compute_streams);
            if (maps.has_auxiliary) backend_kv_addresses->ensure_mapped_to_tokens(*sequence.kv->backend,
                frontier-maps.auxiliary_removed_tokens,compute_streams);
            const kvmem::MemoryBudget budget{kvmem_window_tokens,0,kvmem_window_tokens,memory_retained_budget};
            // Pre-activation checkpoints acquire their layer inventory above
            // from the frozen representative view. Restore that inventory as
            // well as checkpoints that already carried independent maps.
            for (const auto& expected:maps.target) {
                const kvmem::LayerwiseMemoryCatalog catalog(archive.descriptor,{{expected.model_layer,archive.canonical}});
                std::vector<std::uint64_t> selected(expected.pages.begin(),expected.pages.end());
                const auto plan=catalog.plan_layer({expected.model_layer,archive.canonical.stamp,selected,selected,budget});
                const auto view=restore_native_layer_stripe(archive,archive.canonical,plan,text_kv_pages->physical_pool(),
                    *text_kv_addresses,sequence.kv->text,device,compute_streams,*memory_kv_staging,0,
                    kvmem_options.verify_transfers,kv_storage);
                maps.restored(expected.model_layer,view);
            }
            if (maps.has_auxiliary) {
                const auto model=static_cast<std::uint32_t>(types.size());
                const kvmem::LayerwiseMemoryCatalog catalog(archive.descriptor,{{model,archive.canonical}});
                std::vector<std::uint64_t> selected(maps.auxiliary_pages.begin(),maps.auxiliary_pages.end());
                const auto plan=catalog.plan_layer({model,archive.canonical.stamp,selected,selected,budget});
                const auto view=restore_native_layer_stripe(archive,archive.canonical,plan,backend_kv_pages->physical_pool(),
                    *backend_kv_addresses,*sequence.kv->backend,device,compute_streams,*memory_kv_staging,
                    native.layout.page_stride,kvmem_options.verify_transfers,backend_kv_cache()->storage());
                maps.auxiliary_view_version=view.stamp.view_version;
            }
            device.synchronize();
            text_kv_addresses->commit_frontier(sequence.kv->text,static_cast<std::uint32_t>(extent));
            text_kv_addresses->destructive_truncate(sequence.kv->text,static_cast<std::uint32_t>(extent));
            if (maps.has_auxiliary) {
                const auto aux=frontier-maps.auxiliary_removed_tokens;
                backend_kv_addresses->commit_frontier(*sequence.kv->backend,aux);
                backend_kv_addresses->destructive_truncate(*sequence.kv->backend,aux);
            }
            // This checkpoint was rebuilt from its canonical archive in every layer.
            for (auto& layer:maps.target) layer.rope_moves.clear();
            maps.auxiliary_rope_moves.clear();
            window.layer_views=std::move(maps);
            window.pages=window.layer_views.target.front().pages; // legacy diagnostic representative only
            window.removed_tokens=frontier-static_cast<std::uint32_t>(extent);
            ++window.stamp.view_version;window.layerwise_rewrite_pending=false;
        } catch (...) { window.stamp.valid=false;throw; }
    } else if (preserve_view || !window.query_tokens || window.query_tokens!=window.query_end-window.query_begin) {
        auto restored = std::make_shared<WindowMemoryBackend>(*this, sequence, frontier, resident_native);
        kvmem::MemorySession session(restored);
        // A checkpoint includes already appended reserve rows. Restore its exact
        // view within B+R, then ordinary append pressure restores the B/R split.
        session.prepare(restored->stamp(), checkpoint.resident_pages, checkpoint.resident_pages,
            {kvmem_window_tokens, 0, kvmem_window_tokens, memory_retained_budget});
        for (;;) {
            const auto epoch = memory_io ? memory_io->completion_epoch() : 0;
            if (session.advance() == kvmem::MemoryPhase::Ready) break;
            if (memory_io && kvmem_options.disk_bytes && session.phase() == kvmem::MemoryPhase::Spilling)
                memory_io->wait_for_completion(epoch, std::chrono::milliseconds(1));
        }
        session.publish();
        window.layer_views={};
    } else {
        prepare_window(sequence, frontier, frontier, true, allow_pending,kvmem::SelectionReason::Query);
    }
    sequence.tail_hidden_valid = true;
}

KvmemHistoryPreparation::~KvmemHistoryPreparation() { ticket.cancel(); }

std::optional<KvmemHistoryMatch> ProgramImpl::memory_restorable_history(
    const PreparedPromptData& prompt, const PrefixShortlistDigests* digests) const {
    if (!kvmem_window_tokens || !prompt.identity.reusable) return std::nullopt;
    const auto started = Clock::now();
    const auto limit = kvmem::prefix_restore_limit(prompt.token_ids.size(), prompt.token_ids.size(),
                                                   prompt.token_ids.size(), true);
    struct Candidate {
        KvmemHistoryMatch match;
        const KvmemPrefixCheckpoint* checkpoint;
        uint64_t cold_bytes;
        size_t rank;
    };
    unsigned prefix_rejected=0, identity_rejected=0, query_rejected=0, incomplete=0, branch_rejected=0;
    unsigned shortlisted=0, exact_checks=0;
    uint64_t compared_tokens=0;
    PrefixShortlistDigests incoming;
    std::optional<KvmemHistoryMatch> best;
    bool fork=false;
    const bool new_query = kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise
        ? memory_query_span(prompt).count!=0 : bool(prompt.memory_query && prompt.memory_query->count);
    {
        std::vector<Candidate> candidates;
        for (size_t index=0; index<memory_histories.size(); ++index) {
            const auto& history=memory_histories[index];
            if (!history || !history->stamp.valid) continue;
            if (!new_query) {
                const KvmemPrefixCheckpoint* latest=nullptr;
                for (const auto kind:checkpoint_kinds(*history)) {
                    const auto* cp=memory_checkpoint(*history,kind);
                    if(cp && (!latest || cp->prefix.size()>latest->prefix.size())) latest=cp;
                }
                if(!latest) continue;
                const auto shared=std::mismatch(latest->prefix.begin(),latest->prefix.end(),
                    prompt.token_ids.begin(),prompt.token_ids.end()).first-latest->prefix.begin();
                if(!kvmem::checkpoint_anonymous_continuation(shared,history->output_begin,latest->prefix.size()) ||
                   !latest->prefix_identity.matches(prompt,std::min<size_t>(shared,history->output_begin))) {
                    ++branch_rejected; continue;
                }
            }
            std::unordered_set<const KvmemPrefixCheckpoint*> seen;
            size_t rank=0;
            for(const auto kind:checkpoint_kinds(*history)) {
                const auto* cp=memory_checkpoint(*history,kind);
                const auto order=rank++;
                if(!cp || !seen.insert(cp).second || !cp->prefix.size() || cp->prefix.size()>limit) continue;
                {
                    if(!digests || digests->size()!=prompt.token_ids.size()) {
                        incoming.assign(prompt); digests=&incoming;
                    }
                    if(cp->prefix_digest!=digests->at(cp->prefix.size())) { ++prefix_rejected; continue; }
                }
                uint64_t cold=cp->state ? 0 : cp->state_bytes();
                for(const auto page:cp->resident_pages) {
                    if(page>=kvmem_checkpoint_payload_pages(*cp)) { cold=UINT64_MAX; break; }
                    const auto record=kvmem_checkpoint_payload_record(*cp,page);
                    if(!record) { cold=UINT64_MAX; break; }
                    if(!record.resident_bytes()) cold+=record.size();
                }
                candidates.push_back({{index,kind,static_cast<uint32_t>(cp->prefix.size()),true},cp,cold,order});
            }
        }
        std::vector<kvmem::ContentCacheCandidate> ranked;
        ranked.reserve(candidates.size());
        for(size_t index=0;index<candidates.size();++index) {
            const auto& candidate=candidates[index];
            ranked.push_back({index,candidate.match.frontier,candidate.cold_bytes,
                memory_histories[candidate.match.history]->publication_order,!new_query});
        }
        // The native directory is bounded. Do not let incomplete or Query-
        // incompatible points consume a shortlist cap before native validation.
        ranked=kvmem::rank_content_candidates(std::move(ranked),new_query,candidates.size());
        shortlisted+=static_cast<unsigned>(candidates.size());
        for(const auto& ranked_candidate:ranked) {
            const auto& candidate=candidates[ranked_candidate.slot];
            const auto& checkpoint=*candidate.checkpoint;
            const auto& history=*memory_histories[candidate.match.history];
            const auto frontier=candidate.match.frontier;
            if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise) {
                const auto query=memory_query_span(prompt);
                const auto previous=checkpoint.layer_views.feedback ? checkpoint.layer_views.feedback->original_query:std::nullopt;
                if (query.count && frontier>layerwise_media_replay_begin(prompt,query.begin,64) &&
                    !layerwise_query_may_continue(prompt,previous,frontier)) {++query_rejected;continue;}
            }
            const auto pages=kv_pages_for_tokens(frontier);
            bool complete=checkpoint.state_bytes()==state_images->host_layout().image_bytes &&
                frontier==checkpoint.identity.stamp.frontier && history.statistics && history.selector &&
                checkpoint.identity.stamp.session==history.stamp.session &&
                history.statistics_frontier>=frontier &&
                kvmem_checkpoint_payload_covers(checkpoint, pages,
                    text_host_kv_page_stride + backend_host_kv_page_stride);
            for(const auto page:checkpoint.resident_pages) complete=complete && page<pages;
            if(!complete) { ++incomplete; continue; }
            ++exact_checks; compared_tokens+=frontier;
            if(frontier>=prompt.token_ids.size() ||
               !std::equal(checkpoint.prefix.begin(),checkpoint.prefix.end(),prompt.token_ids.begin())) {
                ++prefix_rejected; continue;
            }
            if(!checkpoint.prefix_identity.matches(prompt,frontier)) { ++identity_rejected; continue; }
            if (kvmem_options.recall_strategy!=kvmem::RecallStrategy::Layerwise) {
            const auto query=memory_query_span(prompt);
            const auto workspace=backend_kv_pages ? std::max(draft_window,ngram_draft_window)+draft_window : 0;
            const auto admission=kvmem::streaming_query_replay_plan({query.begin,query.begin+query.count},query.begin,
                prompt.token_ids.size(),kvmem_options.query_replay_max_tokens,page_tokens,
                std::min<uint64_t>((query.begin+63)/64,kvmem_options.selected_tokens/page_tokens),
                kvmem_window_tokens/page_tokens,workspace);
            const bool needs_recall=checkpoint.resident_pages.size()<pages ||
                prompt.token_ids.size()+workspace>kvmem_window_tokens;
            if(admission.admitted && needs_recall && prompt.memory_query && frontier>query.begin &&
               !memory_user_already_evaluated(prompt,frontier)) { ++query_rejected; continue; }
            }
            best=candidate.match; fork=true; break;
        }
    }
    if(kvmem_options.verify_transfers) std::fprintf(stderr,
        "KVMEM_HISTORY_LOOKUP frontier=%u prefix_rejected=%u identity_rejected=%u query_rejected=%u incomplete=%u branch_rejected=%u fork=%u candidates=%u exact_checks=%u compared_tokens=%llu lookup_us=%.3f\n",
        best ? best->frontier : 0,prefix_rejected,identity_rejected,query_rejected,incomplete,branch_rejected,
        unsigned(fork),shortlisted,exact_checks,(unsigned long long)compared_tokens,
        std::chrono::duration<double,std::micro>(Clock::now()-started).count());
    return best;
}

std::unique_ptr<KvmemWindowState> ProgramImpl::fork_memory_history(
    const KvmemWindowState& source, const KvmemPrefixCheckpoint& checkpoint) {
    const auto frontier = static_cast<uint32_t>(checkpoint.prefix.size());
    if (!checkpoint.kv_snapshot && !checkpoint.canonical_source) throw std::logic_error("missing sealed NInfer checkpoint");
    const auto started=Clock::now();
    const auto pages=kv_pages_for_tokens(frontier);
    std::unordered_map<const KvmemPrefixCheckpoint*,std::shared_ptr<KvmemPrefixCheckpoint>> copies;
    size_t metadata=0;
    for(const auto kind:checkpoint_kinds(source)) {
        const auto* cp=memory_checkpoint(source,kind);
        if(cp == &checkpoint && copies.emplace(cp,nullptr).second)
            metadata+=cp->metadata_bytes()-(cp->kv_snapshot ? cp->kv_snapshot->metadata_bytes() : 0);
    }
    // The finite metadata copy is admitted while the directory is borrowed.
    // Only the selected complete recovery point becomes an execution owner.
    checkpoint_memory_room(const_cast<KvmemWindowState&>(source),metadata,true);
    NativeSourceVersionCharge mutable_metadata;
    if (source.source_versions) mutable_metadata=source.source_versions->reserve(
        source.statistics_metadata.account()?source.statistics_metadata.bytes():
            sizeof(KvmemWindowState)+source.statistics->capacity_bytes(capacity)+
            2*std::uint64_t(kv_pages_for_tokens(capacity))*(sizeof(kvmem::HostKvRecord)+sizeof(std::uint64_t)));
    auto child=std::make_unique<KvmemWindowState>();
    child->cache_group=source.cache_group;
    child->stamp=source.stamp;
    child->stamp.session={next_window_session.fetch_add(1),1};
    child->stamp.frontier=frontier;
    child->stamp.history_revision=1;
    child->stamp.execution_history=1;
    child->source_versions=source.source_versions;
    for (const auto& [original,unused]:copies) if (original->prefix.size()==frontier && original->canonical_source) {
        child->canonical_source=original->canonical_source;break;
    }
    child->statistics_metadata=std::move(mutable_metadata);
    if (child->canonical_source) {
        child->statistics=child->canonical_source->mean_index->fork_mean_prefix(frontier);
    } else child->statistics=source.statistics->fork_mean_prefix(frontier);
    child->statistics_frontier=frontier;
    child->selector=std::make_unique<kvmem::KvMemStore>(*source.selector);
    child->selector->truncate_to(frontier);
    child->graph=checkpoint.graph;
    child->feedback=source.feedback;
    child->request_messages=source.request_messages;
    child->query_rows.resize(source.query_rows.size());
    child->coverage=source.coverage;
    child->coverage.truncate(frontier);
    child->checkpoints=source.checkpoints;
    for(auto& [original,copy]:copies) {
        NativeSourceVersionCharge metadata_admission;
        if (child->source_versions) metadata_admission=child->source_versions->reserve(original->metadata_bytes()+64);
        copy=std::make_shared<KvmemPrefixCheckpoint>(*original);
        if (metadata_admission.account()) {
            metadata_admission.shrink(copy->metadata_bytes()+64);
            copy->metadata_charge=std::make_shared<NativeSourceVersionCharge>(std::move(metadata_admission));
        }
        copy->identity.stamp.session=child->stamp.session;
        if (copy->layer_views.feedback) {
            copy->layer_views.feedback=copy->layer_views.feedback->fork(child->stamp.session);
            copy->layer_view_digest=copy->layer_views.provenance_digest();
        }
    }
    for(const auto kind:kKvmemCheckpointKinds) {
        auto& cp=memory_checkpoint_slot(*child,kind);
        if(cp) cp=cp.get()==&checkpoint ? copies.at(cp.get()) : nullptr;
    }
    for(auto& entry:child->coverage) if(entry.info.identity) {
        if (entry.record.data.get()!=&checkpoint) {entry={};continue;}
        entry.record.data=copies.at(entry.record.data.get());
        entry.info.identity=entry.record.data.get();
        entry.info.bytes=entry.record.checkpoint_info().bytes;
    }
    child->host_versions.resize(pages);
    child->archive = fork_kvmem_checkpoint_payload(checkpoint);
    if (child->archive.size() != pages) throw std::logic_error("NInfer snapshot frontier mismatch");
    for (uint32_t page=0;page<pages;++page) child->host_versions[page]=valid_columns(page,frontier);
    child->payload_bytes=kvmem_checkpoint_payload_bytes(checkpoint);
    if(kvmem_options.verify_transfers) std::fprintf(stderr,
        "KVMEM_HISTORY_FORK frontier=%u shared_kv_bytes=%llu metadata_bytes=%zu statistics_bytes=%zu fork_us=%.3f\n",
        frontier,(unsigned long long)child->payload_bytes,metadata,child->statistics->allocated_bytes(),
        std::chrono::duration<double,std::micro>(Clock::now()-started).count());
    return child;
}

namespace {
std::uint64_t admission_add(std::uint64_t a,std::uint64_t b) {
    if (b>UINT64_MAX-a) throw std::length_error("native Waiting metadata sum overflows");
    return a+b;
}
std::uint64_t admission_mul(std::uint64_t a,std::uint64_t b) {
    if (b && a>UINT64_MAX/b) throw std::length_error("native Waiting metadata product overflows");
    return a*b;
}
// Copy only public immutable graph state. This pricing snapshot intentionally
// has no GraphStatisticsBudget lease and cannot publish into an execution lane.
kvmem::GraphSnapshot admission_graph(const KvmemPrefixCheckpoint* source,
    const PreparedPromptData& prompt,std::uint32_t capacity) {
    kvmem::GraphSnapshot graph;
    if (source) {
        const auto& from=source->graph;
        graph.accepted_through=from.accepted_through;graph.completed_through=from.completed_through;
        graph.revision=from.revision;graph.epoch=from.epoch;graph.block_tokens=from.block_tokens;
        graph.chunks=from.chunks;graph.partial=from.partial;
    }
    std::vector<kvmem::GraphMessageSpan> messages;
    for (const auto& span:prompt.memory_messages) messages.push_back({span.begin,span.begin+span.count,true});
    if (prompt.memory_input_end) messages.push_back({prompt.memory_input_end,capacity,false});
    graph.set_messages(messages);
    return graph;
}
}

void ProgramImpl::prepare_layerwise_admission(MaterializationTransaction& transaction,
    const KvmemPrefixCheckpoint* checkpoint,const KvmemWindowState* prospective) {
    auto& staged=*requests[transaction.destination.value].prefill;
    const auto envelope=layerwise_envelope(staged.prompt,transaction.plan->impl_->summary.effective_output_tokens);
    const kvmem::LayerwiseWindowPlan window(envelope,kvmem_window_tokens);
    const auto source_h=checkpoint?static_cast<std::uint32_t>(checkpoint->prefix.size()):0U;
    const auto source_l=checkpoint?checkpoint->layer_views.validate(source_h):0U;
    const auto phases=plan_native_query_admission(window,{source_h,source_l},prefill_chunk,
        speculative_backend==SpeculativeBackend::Mtp &&
        kvmem_options.layerwise_mtp_history==kvmem::LayerwiseMtpHistory::UpstreamGlobal);
    const auto source_partition=kvmem_options.layerwise.metadata_bytes-2*(kvmem_options.layerwise.metadata_bytes/8);
    if (!layerwise_source_account || layerwise_source_account->limit()!=source_partition || !memory_checkpoint_pool)
        throw std::logic_error("native Waiting has no owning finite Program source account/pool");
    memory_checkpoint_pool->configure_metadata(layerwise_source_account);
    if (transaction.memory_history && transaction.memory_history->work &&
        transaction.memory_history->work->layerwise_admission) {
        const auto& old=*transaction.memory_history->work->layerwise_admission;
        if (old.input_owner!=&staged.prompt || old.prompt_end!=staged.prompt_tokens ||
            old.source_frontier!=source_h || old.account()!=layerwise_source_account ||
            old.source.get()!=(checkpoint?checkpoint->canonical_source.get():nullptr) ||
            old.source_epoch!=(checkpoint && checkpoint->canonical_source?checkpoint->canonical_source->epoch:0))
            throw std::logic_error("native Waiting retry changed its exact input/source reservation");
        return;
    }
    auto log=[&](const char* action,std::uint32_t count) {
        if (!kvmem_options.verify_transfers) return;
        const auto allocated=memory_checkpoint_pool->allocated_bytes(),idle=memory_checkpoint_pool->idle_bytes();
        std::fprintf(stderr,"KVMEM_LAYERWISE_ADMISSION action=%s phase=waiting source_h=%u source_l=%llu source_epoch=%llu source_used=%llu source_limit=%llu pool_allocated=%zu pool_idle=%zu pool_active=%zu checkpoint_credits=%u history_moved=0 model_forward_rows=0\n",
            action,source_h,(unsigned long long)source_l,
            (unsigned long long)(checkpoint && checkpoint->canonical_source?checkpoint->canonical_source->epoch:0),
            (unsigned long long)layerwise_source_account->charged_bytes(),(unsigned long long)source_partition,
            allocated,idle,allocated-idle,count);
    };
    log("begin",phases.checkpoint_count);
    if (const auto evaluation=window.query_evaluation()) {
        std::uint32_t attention_ranks=1;
        if (parameters.text.tensor_parallel() && stage_runtime && stage_runtime->tensor_parallel) {
            attention_ranks=0;
            for (const auto& share:stage_runtime->tensor_parallel->shares) {
                if (share.kv_head_end>share.kv_head_begin) ++attention_ranks;
            }
        }
        const auto dflash_taps=speculative_backend==SpeculativeBackend::DFlash2 &&
                parameters.model.config().draft
            ? static_cast<std::uint32_t>(parameters.model.config().draft->target_layer_ids.size())
            : 0u;
        const auto query_chunk=layerwise_query_chunk
            ? layerwise_query_chunk
            : native_query_tile_capacity(prefill_chunk);
        const auto graph_staging=layerwise_graph_feedback?layerwise_graph_feedback->staging_bytes():0ULL;
        const auto min_transfer=layerwise_min_transfer_bytes
            ? layerwise_min_transfer_bytes
            : std::max<std::uint64_t>({text_host_kv_page_stride+backend_host_kv_page_stride,
                std::min<std::uint64_t>(state_images->host_layout().image_bytes,64ULL<<10),1ULL});
        const auto resource_check=check_native_layerwise_query_resources(
            parameters.model.config().text,query_chunk,evaluation->end-evaluation->begin,
            parameters.text.tensor_parallel(),static_cast<std::uint32_t>(device.size()),
            attention_ranks,staged.prompt.has_media(),staged.prompt.has_media() && bool(backend_kv_pages),
            speculative_backend==SpeculativeBackend::DFlash2,dflash_taps,
            graph_staging,min_transfer,kvmem_options.layerwise.staging_bytes,
            kvmem_options.layerwise.activation_ram_bytes,kvmem_options.layerwise.activation_disk_bytes,
            !kvmem_options.disk_path.empty());
        if (!resource_check.ok) {
            log("denied",phases.checkpoint_count);
            throw ContextCacheExhausted(resource_check.reason);
        }
    }
    auto build=[&]() {
        // Charge the owner, bounded phase vector and optional new Work before
        // allocating their control blocks. Existing v1 Work is already funded.
        const auto descriptor_planes=std::uint64_t(parameters.model.config().text.full_attention_layers)*
            std::max<std::size_t>(1,device.size())*4+(backend_kv_pages?4:0);
        const auto pricing_bytes=admission_add(checkpoint?2*checkpoint->graph.bytes():2*sizeof(kvmem::GraphSnapshot),
            admission_add(admission_mul(2*(staged.prompt.memory_messages.size()+1),sizeof(kvmem::GraphMessageSpan)),
                admission_add(admission_mul(6*descriptor_planes,sizeof(kvmem::PayloadPlane)),
                    4096+256*state_images->shard_count())));
        const auto controls=admission_add(pricing_bytes,sizeof(NativeLayerwiseAdmission)+128+
            3*sizeof(NativeLayerwiseCheckpointCredit)+
            ((!transaction.memory_history || !transaction.memory_history->work)?
                sizeof(KvmemHistoryPreparation)+sizeof(KvmemHistoryPreparation::Work)+128:0));
        auto control=layerwise_source_account->reserve(controls);
        auto owner=std::make_shared<NativeLayerwiseAdmission>();
        owner->control_metadata=std::move(control);owner->pool=memory_checkpoint_pool;
        owner->verify=kvmem_options.verify_transfers;owner->input_owner=&staged.prompt;
        owner->prompt_end=staged.prompt_tokens;owner->source_frontier=source_h;
        owner->query_begin=envelope.query?static_cast<std::uint32_t>(envelope.query->begin):0;
        owner->query_end=envelope.query?static_cast<std::uint32_t>(envelope.query->end):0;
        owner->source=checkpoint?checkpoint->canonical_source:nullptr;
        owner->source_epoch=owner->source?owner->source->epoch:0;
        owner->checkpoints.reserve(3);
        prepare_native_layerwise_fresh_statistics_admission(*owner,prospective,capacity,kvmem_window_tokens,
            parameters.model.config().text.full_attention_layers,memory_statistics->key_width,kvmem_options.mean_key_block_tokens());
        // Graph/cohort adapter prices sizeof its actual Impl and reserves all
        // three feedback tickets in Waiting; this is not a capacity-only probe.
        NativeLayerwiseRequest::prepare_feedback_admission(*this,*owner,envelope,
            native_layerwise_prefill_options(kvmem_options.selected_tokens,kvmem_options.reserve_tokens));
        const auto layout=plan_host_kv_page_layout(text_kv_pages->physical_pool().geometry());
        std::optional<HostKVPageLayout> auxiliary;
        if (backend_kv_pages) auxiliary=plan_host_kv_page_layout(backend_kv_pages->physical_pool().geometry());
        const auto descriptor=native_window_descriptor(*this,layout,auxiliary,
            layout.page_stride+(auxiliary?auxiliary->page_stride:0),backend_kv_cache());
        const kvmem::CheckpointIdentity identity{descriptor.identity,descriptor.layout,{}};
        kvmem::RawKvStoreConfig config;
        config.n_layer=parameters.model.config().text.full_attention_layers;
        config.n_embd_k=memory_statistics->key_width;config.block_tokens=kvmem_options.mean_key_block_tokens();
        kvmem::RawKvStore empty(config);
        const auto& mean=prospective && prospective->statistics?*prospective->statistics:empty;
        auto graph=admission_graph(checkpoint,staged.prompt,capacity);
        const auto compact_pages=(std::uint64_t(kvmem_window_tokens)+63)/64;
        const auto layers=std::uint64_t(config.n_layer);
        // Native map vectors grow geometrically by at most two capacities.
        const auto maps=admission_add(admission_mul(2*layers,sizeof(KvmemLayerResidentView)),
            admission_mul((kvmem_options.layerwise_compact_rope && !kvmem_options.compact_rope_bf16_source ? 4 : 2)*compact_pages*(layers+1),sizeof(std::uint32_t)));
        const auto feedback=checkpoint?3*checkpoint->feedback.bytes():0;
        auto reserve_phase=[&](NativeCheckpointPhase phase) {
            const auto frontier=phase.frontier;
            if (frontier<graph.accepted_through)
                throw std::logic_error("native Waiting checkpoint precedes its exact source graph");
            graph=kvmem::prepare_graph_accept(graph,graph.accepted_through,frontier,{},32u<<20);
            const auto pages=(std::uint64_t(frontier)+63)/64;
            const auto index=phase.new_canonical_index?
                admission_add(sizeof(NativeCanonicalHistoryVersion)+64+NativeCanonicalHistoryVersion::descriptor_bytes(descriptor),
                    admission_add(admission_mul(pages,sizeof(kvmem::HostKvRecord)+sizeof(std::uint32_t)),mean.capacity_bytes(frontier))):0;
            const auto identity_bytes=std::max<std::uint64_t>(materialization_identity_.allocated_bytes(),
                checkpoint?checkpoint->prefix_identity.allocated_bytes():0);
            auto metadata=admission_add(sizeof(KvmemPrefixCheckpoint)+64+KvmemPrefixCheckpoint::identity_bytes(identity),
                admission_add(admission_mul(2*std::uint64_t(frontier),sizeof(TokenId)),identity_bytes));
            const auto score_capacity=std::max<std::uint64_t>(2*pages,
                checkpoint?checkpoint->history.scores->capacity():0);
            metadata=admission_add(metadata,admission_add(admission_mul(compact_pages,sizeof(std::uint64_t)),
                admission_mul(score_capacity,sizeof(double))));
            metadata=admission_add(metadata,admission_add(graph.bytes(),admission_add(feedback,maps)));
            NativeLayerwiseCheckpointCredit credit;credit.role=phase.role;credit.frontier=frontier;
            credit.image_bytes=state_images->host_layout().image_bytes;
            credit.index_bound=index;credit.checkpoint_bound=metadata;credit.pool=memory_checkpoint_pool;
            credit.feedback_bound=owner->feedback_snapshot_bytes;
            credit.metadata=layerwise_source_account->reserve(admission_add(index,admission_add(metadata,credit.feedback_bound)));
            credit.image=memory_checkpoint_pool->acquire(credit.image_bytes);
            owner->checkpoints.push_back(std::move(credit));
        };
        for (std::uint32_t i=0;i<phases.checkpoint_count;++i) reserve_phase(phases.checkpoints[i]);
        // Ordinary PromptTail is required unless a structural input checkpoint
        // suppresses it. Media cannot be divided. A saved nearby surrogate may
        // still make this credit unnecessary; detach releases that unused lease.
        if (!envelope.query) if (const auto point=window.prefill_checkpoint();point && *point>source_h &&
            !memory_input_reuse_frontier(staged.prompt) &&
            *point==layerwise_media_replay_begin(staged.prompt,*point,64))
            reserve_phase({NativeLayerwiseCheckpointRole::PrefillBoundary,static_cast<std::uint32_t>(*point),true});
        const auto& policy=prospective?prospective->coverage.policy():
            continuation_states.at(transaction.destination.value).window.coverage.policy();
        if (policy.enabled) {
            // Images are already in the real pool. Count the unpublished CP
            // metadata exactly once, alongside all peers' future CP credits.
            auto used=native_checkpoint_policy_bytes();
            for (const auto& credit:owner->checkpoints) used=admission_add(used,credit.checkpoint_bound);
            if (kvmem_options.disk_bytes) used=admission_add(used,state_images->host_layout().image_bytes);
            const auto budget=admission_mul(policy.host_bytes,max_concurrency);
            if (used>budget)
                throw ContextCacheExhausted("native Waiting cannot admit its complete checkpoint Host policy peak");
        }
        return owner;
    };
    std::shared_ptr<NativeLayerwiseAdmission> owner;
    for (unsigned attempt=0;;++attempt) {
        try {owner=build();break;}
        catch (const NativeSourceQuotaExceeded& error) {
            if (error.account==layerwise_source_account.get() && error.growth<=layerwise_source_account->limit() &&
                reclaim_idle_metadata(error.shortfall)) continue;
            log("denied",phases.checkpoint_count);
            throw ContextCacheExhausted("native Waiting cannot admit the required metadata after idle reclamation");
        } catch (const std::length_error&) {
            if (!attempt && memory_checkpoint_pool->idle_bytes()) {memory_checkpoint_pool->trim();continue;}
            log("denied",phases.checkpoint_count);
            throw ContextCacheExhausted("native Waiting cannot hold its complete Query/feedback/checkpoint metadata peak");
        } catch (const ContextCacheExhausted&) {
            if (!attempt && memory_checkpoint_pool->idle_bytes()) {memory_checkpoint_pool->trim();continue;}
            log("denied",phases.checkpoint_count);throw;
        } catch (const kvmem::MemoryError& error) {
            if (error.code()!=kvmem::MemoryErrorCode::BudgetExceeded) throw;
            if (!attempt && memory_checkpoint_pool->idle_bytes()) {memory_checkpoint_pool->trim();continue;}
            log("denied",phases.checkpoint_count);throw ContextCacheExhausted(error.what());
        } catch (const std::bad_alloc&) {
            log("denied",phases.checkpoint_count);
            throw ContextCacheExhausted("native Waiting could not allocate its complete bounded request resources");
        } catch (const std::runtime_error& error) {
            // Pool/acquire and CUDA pinned allocation are engineering resource
            // refusals here; no Native model work or old-history move occurred.
            log("denied",phases.checkpoint_count);throw ContextCacheExhausted(error.what());
        }
    }
    if (!transaction.memory_history) transaction.memory_history=std::make_unique<KvmemHistoryPreparation>();
    if (!transaction.memory_history->work) transaction.memory_history->work=std::make_shared<KvmemHistoryPreparation::Work>();
    transaction.memory_history->work->layerwise_admission=std::move(owner);
    log("reserved",static_cast<std::uint32_t>(transaction.memory_history->work->layerwise_admission->checkpoints.size()));
}


bool ProgramImpl::prepare_memory_materialization(MaterializationTransaction& transaction) {
    auto& staged=*requests[transaction.destination.value].prefill;
    const auto prepare_source=[&]() -> bool {

    if(!staged.memory_restore_frontier || !staged.memory_restore_generation) return true;
    auto& pending=transaction.memory_history;
    try {
        if(!pending) {
            const auto match=memory_restorable_history(staged.prompt,&materialization_prefix_digests_);
            if(!match || match->frontier!=staged.memory_restore_frontier ||
               memory_histories[match->history]->stamp.session.id!=staged.memory_restore_generation) {
                staged.memory_restore_generation=0;
                transaction.plan->impl_->memory_payload_envelope=transaction.plan->impl_->memory_payload_root_envelope;
                return true;
            }
            const auto& source=*memory_histories[match->history];
            pending=std::make_unique<KvmemHistoryPreparation>();
            pending->history=match->history;
            pending->generation=source.stamp.session.id;
            pending->selected=match->kind;
            memory_checkpoint_slot(*memory_histories[match->history], match->kind)->last_used =
                next_history_access.fetch_add(1);
            {
                const auto* checkpoint=memory_checkpoint(source,match->kind);
                for (;;) {
                    try { pending->fork=fork_memory_history(source,*checkpoint); break; }
                    catch (const NativeSourceQuotaExceeded& error) {
                        if (error.account!=layerwise_source_account.get() || error.growth>layerwise_source_account->limit() ||
                            !reclaim_idle_metadata(error.shortfall)) throw;
                    }
                }
                const auto input = canonical_snapshot_input(source, state_images->host_layout().image_bytes);
                if (!snapshot_input_matches(input, staged.prompt))
                    pending->fork->cache_group=0;
                memory_histories[match->history]->publication_order=next_history_access.fetch_add(1);
            }
            // No source reference or directory lookup may cross this boundary.
            // The fork and its immutable checkpoint independently own the source.
            pending->directory_borrowed=false;
            if(kvmem_options.verify_transfers) std::fprintf(stderr,
                "KVMEM_HISTORY_DETACH generation=%llu frontier=%u directory_borrowed=0\n",
                (unsigned long long)pending->generation,staged.memory_restore_frontier);
        }
        try {
            enforce_memory_payload_budget(0,false,true);
        } catch(const ContextCacheExhausted&) {
            // A directory hit is optional. Before any read/submission, compare
            // the root plan under the same complete-history reservation instead
            // of rejecting a request solely for the restore's copy peak.
            if(pending->ticket || pending->work || pending->native_ready) throw;
            // Vision suffix planning may already have released cached-prefix
            // media. Root replay is legal only when the admitted plan still
            // covers every original item and retains its input payload.
            if(staged.prompt.has_media()) {
                const auto& vision=transaction.plan->impl_->vision;
                const auto count=staged.prompt.vision_items.size();
                bool complete=vision && vision->uses.size()==count &&
                    staged.prompt.media_payloads.size()==count;
                for(std::size_t i=0;complete && i<count;++i)
                    complete=vision->uses[i].prepared_item_index==i &&
                        bool(staged.prompt.media_payloads[i]);
                if(!complete) throw;
            }
            const auto generation=pending->generation;
            pending.reset();
            staged.memory_restore_generation=0;
            transaction.plan->impl_->memory_payload_envelope=transaction.plan->impl_->memory_payload_root_envelope;
            // Preserve the quoted frontier. start_request records it as hidden
            // replay and reports zero actual reuse when no source was restored.
            enforce_memory_payload_budget(0,false,true);
            if(kvmem_options.verify_transfers) std::fprintf(stderr,
                "KVMEM_HISTORY_ROOT_FALLBACK generation=%llu frontier=%u reason=restore_payload_peak\n",
                (unsigned long long)generation,staged.memory_restore_frontier);
            return true;
        }
        if(pending->native_ready) return true;
        auto* history=pending->fork.get();
        if(!history) throw std::logic_error("memory restoration lost its independently owned fork");
        if(!memory_io || !kvmem_options.disk_bytes) return true;
        if(pending->ticket && !pending->ticket.ready()) return false;
        if(pending->ticket) {
            pending->ticket.wait();
            auto& work=*pending->work;
            if(pending->checkpoint) {
                auto& checkpoint=memory_checkpoint_slot(*history,*pending->checkpoint);
                if(!checkpoint || checkpoint->state || checkpoint->state_bytes()!=work.state.size())
                    throw std::logic_error("prepared state image changed before publication");
                checkpoint_memory_room(*history,work.state.size());
                auto state=memory_checkpoint_pool->acquire(work.state.size());
                std::memcpy(state->data(),work.state.data(),work.state.size());
                if(kvmem_options.verify_transfers) std::fprintf(stderr,
                    "KVMEM_COVERAGE_TIER read_bytes=%zu frontier=%zu fork=%u\n",work.state.size(),checkpoint->prefix.size(),unsigned(bool(pending->fork)));
                checkpoint->state=std::move(state);
                checkpoint->cold_state={};
                pending->checkpoint.reset(); pending->work.reset(); pending->ticket={};
            } else {
                for(size_t i=0;i<work.ids.size();++i) if(work.records[i]) {
                    work.records[i].seal();
                    history->archive.at(work.ids[i])=std::move(work.records[i]);
                }
                pending->native_ready=true;
                return true;
            }
        }
        for(const auto kind:checkpoint_kinds(*history)) {
            if((pending->fork || history->coverage.policy().enabled) && kind!=pending->selected) continue;
            const auto* checkpoint=memory_checkpoint(*history,kind);
            if(!checkpoint || checkpoint->state || !checkpoint->cold_state.size()) continue;
            if(memory_state_staging.charged_bytes()) return false;
            pending->checkpoint=kind;
            pending->work=std::make_shared<KvmemHistoryPreparation::Work>();
            auto work=pending->work;
            work->state_source=checkpoint->cold_state;
            work->state_tag=checkpoint->cold_tag;
            work->state_payload_bytes=checkpoint->state_bytes();
            work->payload_inputs.emplace_back(checkpoint->cold_state.storage_identity(),checkpoint->cold_state.size());
            memory_history_work.emplace_back(work);
            pending->ticket=memory_io->submit(checkpoint->state_bytes(),[work,storage=memory_state_staging]() mutable {
                work->state=storage.allocate(work->state_payload_bytes);
                if(work->state_tag) kvmem::read_checkpoint_image(work->state_source,work->state_tag,{{work->state.writable_data(),work->state.size()}});
                else work->state_source.read(0,work->state.writable_data(),work->state.size());
            });
            work->accounting_ticket=pending->ticket;
            return false;
        }
        pending->work=std::make_shared<KvmemHistoryPreparation::Work>();
        auto work=pending->work;
        const auto& checkpoint=*memory_checkpoint(*history,pending->selected);
        for(const auto id:checkpoint.resident_pages) {
            work->ids.push_back(static_cast<uint32_t>(id));
            work->sources.push_back(history->archive.at(id).source());
            const auto& record=history->archive.at(id);
            work->payload_inputs.emplace_back(record.storage_identity(),record.size());
            // Deferred sources may change tier before their worker obtains a
            // lease. Every selected page can therefore require a private read
            // destination, even if resident at submission time.
            work->payload_growth+=record.size();
        }
        work->records.resize(work->ids.size()); work->leases.resize(work->ids.size());
        const auto stride=text_host_kv_page_stride+backend_host_kv_page_stride;
        const auto tail=(staged.memory_restore_frontier-1)/page_tokens;
        memory_history_work.emplace_back(work);
        pending->ticket=memory_io->submit(work->ids.size()*stride,[work,storage=memory_payload_storage,stride,tail]() mutable {
            for(size_t i=0;i<work->ids.size();++i) {
                auto source=work->sources[i].lease();
                if(source.data() && work->ids[i]!=tail) work->leases[i]=std::move(source);
                else {
                    auto& record=work->records[i];
                    record=storage.allocate(stride);
                    source.read(0,record.writable_data(),stride);
                    record.seal();
                    work->leases[i]=record.lease();
                }
            }
            work->sources.clear();
        });
        work->accounting_ticket=pending->ticket;
        return false;
    } catch(const ContextCacheExhausted&) {
        throw; // The materialization boundary aborts only this request.
    } catch(const std::exception& error) {
        std::fprintf(stderr,"KVMEM_HISTORY preparation failed; replaying prefix: %s\n",error.what());
        pending.reset(); staged.memory_restore_generation=0;
        transaction.plan->impl_->memory_payload_envelope=transaction.plan->impl_->memory_payload_root_envelope;
        return true;
    }
    };
    if (!prepare_source()) return false;
    // Includes misses/fallbacks. No payload capacity decision is deferred until
    // start_request has overwritten native state or published a new ledger.
    enforce_memory_payload_budget(0,false,true);
    if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise) {
        const KvmemPrefixCheckpoint* checkpoint=nullptr;
        const auto& prepared=transaction.memory_history;
        if (staged.memory_restore_generation && prepared) {
            const auto* history=prepared->fork.get();
            if (!history) throw std::logic_error("native Query lost its owned restore source");
            checkpoint=memory_checkpoint(*history,prepared->selected);
            if (!checkpoint || checkpoint->prefix.size()!=staged.memory_restore_frontier)
                throw std::logic_error("native Query binding differs from its selected actual checkpoint");
        }
        // The selected history still owns its immutable CP here. Reserve the
        // exact temporary mean-index/directory copy before moving that history
        // into an active native lane. This lies outside prepare_source's
        // optional-cache fallback catch: a hard quota is an admission refusal.
        if (checkpoint && checkpoint->canonical_source) {
            const auto& source=*checkpoint->canonical_source;source.validate();
            auto& pending=*transaction.memory_history;
            if (source.frontier!=checkpoint->prefix.size() || source.charge.account()!=layerwise_source_account)
                throw std::logic_error("native Waiting restore source/account changed before admission");
            const auto pages=kv_pages_for_tokens(source.frontier);
            const auto copy_bytes=source.mean_index->allocated_bytes()+
                std::uint64_t(pages)*(sizeof(kvmem::HostKvRecord)+sizeof(std::uint64_t));
            const auto* work=pending.work.get();
            if (work && work->layerwise_restore_metadata.account()) {
                if (work->layerwise_restore_source.get()!=&source || work->layerwise_restore_epoch!=source.epoch ||
                    work->layerwise_restore_frontier!=source.frontier || work->layerwise_restore_copy_bytes!=copy_bytes ||
                    work->layerwise_restore_metadata.account()!=source.charge.account())
                    throw std::logic_error("native Waiting restore admission belongs to a different immutable source");
            } else {
                std::uint64_t work_bytes=sizeof(KvmemHistoryPreparation::Work)+64;
                if (work) work_bytes+=work->ids.capacity()*sizeof(std::uint32_t)+
                    work->sources.capacity()*sizeof(kvmem::HostKvSource)+work->records.capacity()*sizeof(KvmemHostRecord)+
                    work->leases.capacity()*sizeof(kvmem::HostKvLease)+
                    work->payload_inputs.capacity()*sizeof(std::pair<const void*,std::uint64_t>);
                if (copy_bytes>UINT64_MAX-work_bytes)
                    throw ContextCacheExhausted("native Waiting restore metadata bound overflows");
                NativeSourceVersionCharge admission;
                for (;;) {
                    try { admission=source.charge.account()->reserve(copy_bytes+work_bytes); break; }
                    catch (const NativeSourceQuotaExceeded& error) {
                        if (error.growth>layerwise_source_account->limit() || !reclaim_idle_metadata(error.shortfall))
                            throw ContextCacheExhausted("native layerwise source metadata cannot admit the complete checkpoint restore");
                    }
                }
                // The charge covers Work/control metadata before allocation.
                if (!pending.work) pending.work=std::make_shared<KvmemHistoryPreparation::Work>();
                auto& next=*pending.work;next.layerwise_restore_metadata=std::move(admission);
                next.layerwise_restore_source=checkpoint->canonical_source;
                next.layerwise_restore_epoch=source.epoch;next.layerwise_restore_frontier=source.frontier;
                next.layerwise_restore_copy_bytes=copy_bytes;
            }
        }
        bind_layerwise_request_source(staged.prompt,transaction.plan->impl_->summary.effective_output_tokens,checkpoint);
        const KvmemWindowState* prospective=nullptr;
        if (transaction.memory_history) {
            prospective=transaction.memory_history->fork.get();
        }
        prepare_layerwise_admission(transaction,checkpoint,prospective);
    }
    return true;
}

bool ProgramImpl::restore_memory_history(SequenceState& sequence, RequestControl::Prefill& staged) {
    const auto started = Clock::now();
    auto* transaction=std::get_if<MaterializationTransaction>(&context_transaction_);
    auto* prepared=transaction ? transaction->memory_history.get() : nullptr;
    if(!staged.memory_restore_generation || !prepared || prepared->generation!=staged.memory_restore_generation) return false;
    const bool fork=bool(prepared->fork);
    const auto kind=prepared->selected;
    const auto frontier=std::optional<uint32_t>(staged.memory_restore_frontier);
    if(!fork || prepared->directory_borrowed)
        throw std::logic_error("memory restore has no detached execution owner");
    sequence.window=std::move(*prepared->fork);
    auto& window = sequence.window;
    const bool same_query = memory_user_already_evaluated(staged.prompt, *frontier);
    auto checkpoint = memory_checkpoint_slot(window, kind);
    window.execution_checkpoint = checkpoint;
    window.coverage.touch(checkpoint.get());
    // The previous Program address-space lease has been released. These IDs
    // must never be treated as resident in the new native address space.
    window.pages.clear();
    window.legacy_rope_moves.clear();
    window.removed_tokens = 0;
    window.reconstruction_frontier = 0;
    window.query_replayed = same_query;
    window.query_capture = false;
    window.query_replay_active = false;
    window.query_selected.clear();window.query_required.clear();
    const auto query = memory_query_span(staged.prompt);
    window.query_begin = static_cast<std::uint32_t>(query.begin);
    window.query_end = static_cast<std::uint32_t>(query.begin + query.count);
    // Query features are request-local seeds. The verified input prefix alone
    // determines continuation; never retain features from a discarded suffix.
    window.query_tokens = 0;
    for(auto& rows:window.query_rows) rows.clear();
    window.query_sums.clear();
    // The durable archive already covers the quoted prefix. This is not a
    // native allocation frontier; force-selection creates only B resident rows.
    sequence.text_kv_valid = *frontier;
    if (backend_kv_pages) sequence.mtp_kv_valid = *frontier;
    auto* materialization = std::get_if<MaterializationTransaction>(&context_transaction_);
    const bool resident_native = materialization && materialization->memory_history &&
        materialization->memory_history->native_ready;
    if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise) {
        if (!prepared->work || !prepared->work->layerwise_restore_metadata.account())
            throw std::logic_error("native materialization has no complete Waiting restore admission");
        restore_memory_prefix(sequence,*checkpoint,true,false,resident_native,prepared->work.get());
    } else restore_memory_prefix(sequence, *checkpoint, true, false, resident_native);
    if (resident_native && kvmem_options.recall_strategy!=kvmem::RecallStrategy::Layerwise)
        materialization->memory_history.reset();

    // A pre-Query checkpoint already owns an uncommitted round whose scores
    // are the preceding committed history. Reuse it when editing that Query.
    // Starting again would count the same discarded Query in the round number.
    const auto restored_history=window.selector->retrieval_checkpoint();
    if (!restored_history.round || restored_history.committed)
        window.selector->begin_retrieval_round();
    if (backend_kv_pages && kvmem_options.recall_strategy!=kvmem::RecallStrategy::Layerwise) {
        // An MTP row combines target hidden at i with the embedding of token i+1.
        // Prefix identity proves only [0,frontier), so its last MTP row must be
        // rebuilt using this request's first suffix token before it is trusted.
        const auto last = *frontier - 1U;
        sequence.mtp_kv_valid = last;
        trim_sequence_kv(sequence, *frontier, last);
        ensure_sequence_kv_mapped(sequence, *frontier, *frontier);
        const auto selectors = state_selectors(sequence);
        execution::PrefillContext bridge{
            {device, parameters, work, state_images->linear(0),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, stage_runtime.get(), rope_yarn, fast_prefill_kernel,
             mtp_attention_window},
            text_kv_view(sequence), mtp_kv_view(sequence), decoder->text_kv,
            decoder->mtp_cache(), nullptr, *frontier, nullptr, nullptr,
            selectors.source, selectors.destination, 0, 0};
        bridge.cache_position_shift = window.removed_tokens;
        set_device_i32(io.rope_delta, sequence.rope_delta +
            checked_i32(window.removed_tokens, "restored MTP cache shift"));
        auto token = io.mtp->target_input_ids.slice(0, 0, 1);
        set_device_i32(token, staged.prompt.token_ids[*frontier]);
        const auto tokens = staged.prompt.token_ids.size();
        const std::array<std::int32_t, 3> rope{
            staged.prompt.positions.at(last), staged.prompt.positions.at(tokens + last),
            staged.prompt.positions.at(2 * tokens + last)};
        mark_workspace_usage(workspace_plan.mtp_prefill);
        if (staged.vision) {
            execution::mtp_bridge_multimodal(bridge, staged.prompt, *staged.vision,
                {.previous_hidden = &sequence.tail_hidden,
                 .position = checked_i32(last, "restored MTP tail"), .rope_position = rope});
        } else {
            execution::mtp_bridge_and_propose(bridge, token, sequence.tail_hidden,
                checked_i32(last, "restored MTP tail"), rope, false);
        }
        device.synchronize();
        work.reset();
        sequence.mtp_kv_valid = *frontier;
        commit_sequence_kv(sequence, *frontier, *frontier);
        window.host_versions.at(last / page_tokens) = 0;
        // Same-boundary query replay can restore before another view switch.
        archive_memory_window(sequence);
    }
    window.query_probe_swaps=window.swaps;
    if (*frontier == memory_checkpoint_frontier(sequence, staged.prompt_tokens, true) &&
        (memory_query_probe(sequence, staged.prompt_tokens) || !memory_input_reuse_frontier(staged.prompt)))
        publish_memory_checkpoint_source(window, std::move(checkpoint), memory_query_probe(sequence, staged.prompt_tokens));
    else
        // An exact replay can start at the input capture boundary, so prefill
        // will not cross it again. Keep the restored complete state for repeats
        // and cancellation recovery; restoring does not consume its payload.
        memory_checkpoint_slot(window, kind) = std::move(checkpoint);
    // The ordinary restore source has served its last native/MTP read. Keep
    // its directory alias for reuse, but do not protect its old partial tail
    // while capturing a different Query source later in this prefill.
    // Native layerwise's Query owner retains its selected source explicitly.
    if (kvmem_options.recall_strategy!=kvmem::RecallStrategy::Layerwise &&
        !(memory_query_probe(sequence,staged.prompt_tokens) && *frontier==window.query_begin))
        window.execution_checkpoint.reset();
    staged.base = *frontier;
    staged.cursor = *frontier;
    ++memory_history_hits;
    if (kvmem_options.verify_transfers) {
        std::fprintf(stderr, "KVMEM_HISTORY_RESTORE frontier=%u kind=%u same_query=%u prefix_match=1 state_exact=1 restore_ms=%.3f fork=%u\n",
            *frontier, static_cast<unsigned>(kind), same_query ? 1U : 0U,
            std::chrono::duration<double, std::milli>(Clock::now() - started).count(),unsigned(fork));
    }
    return true;
}

void ProgramImpl::reserve_memory_history(SequenceState& sequence, RequestControl& request,
                                         uint64_t additional, bool optional) {
    if(!sequence.window.cache_group) sequence.window.cache_group=next_snapshot_group.fetch_add(1);
    if (!sequence.window.statistics) ++memory_history_misses;
    (void)request;
    enforce_memory_payload_budget(additional,optional,false,&sequence);
}

KvmemPayloadBudget ProgramImpl::required_memory_payload(uint64_t additional,
        const SequenceState* owner, bool include_optional) const {
    KvmemPayloadBudget required;
    if (!owner) required.reserve(additional);
    std::vector<std::uint64_t> credits;
    credits.reserve(requests.size());
    for (const auto& active : requests) {
        required.reserve(active.memory_payload_envelope);
        credits.push_back(active.memory_payload_envelope);
    }
    const auto* transaction=std::get_if<MaterializationTransaction>(&context_transaction_);
    const auto* pending=transaction ? transaction->memory_history.get() : nullptr;
    if (transaction) {
        const auto installed=requests[transaction->destination.value].memory_payload_envelope;
        const auto quoted=transaction->plan->impl_->memory_payload_envelope;
        if (quoted>installed) required.reserve(quoted-installed);
        credits[transaction->destination.value]=std::max(installed,quoted);
    }
    // Establish all primary archive credits before charging immutable private
    // versions. Preparation owns the same full-history credit as its destination.
    for (const auto& lane : continuation_states) if (lane.window.statistics)
        for (const auto& record : lane.window.archive) if (record)
            required.require(record.storage_identity(),record.size(),credits.at(lane.lane));
    if (pending && pending->fork && pending->fork->statistics)
        for (const auto& record:pending->fork->archive) if(record)
            required.require(record.storage_identity(),record.size(),credits.at(transaction->destination.value));
    const auto checkpoint_payload=[&](const KvmemPrefixCheckpoint& cp, std::uint64_t& credit) {
        account_kvmem_checkpoint_payload(cp,[&](const void* id,size_t bytes) {required.require(id,bytes,credit);});
        if(cp.cold_state) required.require(cp.cold_state.storage_identity(),cp.cold_state.size(),credit);
    };
    for (const auto& lane : continuation_states) if (lane.window.statistics) {
        auto& credit=credits.at(lane.lane);
        if (lane.window.execution_checkpoint) checkpoint_payload(*lane.window.execution_checkpoint,credit);
        required.reserve(lane.window.execution_auxiliary_bytes,credit);
        if (const auto& append=lane.window.pending_append) {
            if (!append->ticket.ready())
                required.reserve(append->work->ids.size()*(text_host_kv_page_stride+backend_host_kv_page_stride),credit);
            else for (const auto& record:append->work->records) if (record)
                required.require(record.storage_identity(),record.size(),credit);
        }
        required.reserve(lane.window.pending_window_payload_growth,credit);
        if (include_optional) visit_memory_checkpoints(lane.window,[&](const auto& cp) {checkpoint_payload(cp,credit);});
    }
    if(pending && pending->fork && pending->fork->statistics)
        visit_memory_checkpoints(*pending->fork,[&](const auto& cp) {checkpoint_payload(cp,credits.at(transaction->destination.value));});
    std::uint64_t no_credit=0;
    if(memory_coverage_transfer) checkpoint_payload(*memory_coverage_transfer->checkpoint,no_credit);
    if(memory_idle_transfer)
        required.require(memory_idle_transfer->work->destination.storage_identity(),memory_idle_transfer->work->destination.size());

    // The engine reads only immutable quotes while workers are running. The
    // physical storage account keeps the same bytes charged after cancellation;
    // this weak registry keeps the admission ledger aware until the read drains.
    const auto work_payload=[&](const KvmemHistoryPreparation::Work& work, std::uint64_t& credit) {
        for(const auto& [id,bytes]:work.payload_inputs) required.require(id,bytes,credit);
        if(work.accounting_ticket && !work.accounting_ticket.ready()) {
            required.reserve(work.payload_growth,credit);
        } else {
            for(const auto& record:work.records) if(record)
                required.require(record.storage_identity(),record.size(),credit);
        }
    };
    for(const auto& weak:memory_history_work) {
        const auto work=weak.lock();
        if(work && !(work->accounting_ticket && work->accounting_ticket.ready()) &&
           (!pending || work!=pending->work)) work_payload(*work,no_credit);
    }
    if(pending && pending->work) work_payload(*pending->work,credits.at(transaction->destination.value));
    // Reserve transient restore copies before the first I/O submission/native
    // mutation. Once submitted, Work owns either its growth quote or its ready
    // records until publication; do not charge the same copy a second time.
    if(pending && pending->fork && pending->fork->statistics && !pending->native_ready &&
       !(pending->work && pending->work->accounting_ticket &&
         pending->work->payload_growth)) {
        const auto* cp=memory_checkpoint(*pending->fork,pending->selected);
        if(!cp || cp->prefix.empty()) throw std::logic_error("restore budget has no selected checkpoint");
        const auto tail=(cp->prefix.size()-1)/page_tokens;
        for(const auto page:cp->resident_pages) {
            const auto& record=pending->fork->archive.at(page);
            if((memory_io && kvmem_options.disk_bytes) || page==tail || !record.resident_bytes())
                required.reserve(record.size(),credits.at(transaction->destination.value));
        }
    }
    if (owner) required.reserve(additional,credits.at(owner->lane));
    return required;
}

bool ProgramImpl::reclaim_optional_memory_checkpoints() {
    bool changed=false;
    for (auto& lane:continuation_states) {
        auto& window=lane.window;
        if (!window.statistics) continue;
        const auto* required=window.execution_checkpoint.get();
        for (auto& slot:window.checkpoints) if (slot.data && slot.data.get()!=required) {
            slot.data.reset();changed=true;
        }
        for (auto& entry:window.coverage) if (entry.record.data && entry.record.data.get()!=required) {
            entry={};changed=true;
        }
    }
    if (changed && kvmem_options.verify_transfers)
        std::fprintf(stderr,"KVMEM_CHECKPOINT_EVICT reason=payload_pressure scope=optional_active\n");
    return changed;
}

void ProgramImpl::enforce_memory_payload_budget(uint64_t additional, bool optional, bool admission,
                                               const SequenceState* owner) {
    if(!kvmem_window_tokens) return;
    auto required=required_memory_payload(additional,owner);
    const auto denied=[&]() {
        if(optional) throw std::runtime_error("optional snapshot exceeds retained payload budget");
        if(admission) throw ContextCacheExhausted("KVMem required execution payload exceeds the retained budget");
        // Active KVMem steps already have a request-local storage failure/drain
        // path. Do not send expected capacity pressure to the invariant handler.
        throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                                "KVMem required execution payload exceeds the retained budget");
    };
    if(!required.fits(memory_retained_budget)) {
        if (!optional && reclaim_optional_memory_checkpoints()) required=required_memory_payload(additional,owner);
        if(!required.fits(memory_retained_budget)) denied();
    }
    for (;;) {
        auto total=required;
        std::vector<kvmem::ContentCacheSlot> slots;
        for (std::size_t index = 0; index < memory_histories.size(); ++index) {
            const auto& history = memory_histories[index];
            slots.push_back({bool(history),history && retained_history_pinned(index),
                history ? history->publication_order : 0,
                history ? static_cast<const void*>(&*history) : nullptr,history ? history->cache_group : 0});
            if (!history) continue;
            for(const auto& record:history->archive)
                if(record) total.require(record.storage_identity(),record.size());
            visit_memory_checkpoints(*history,[&](const KvmemPrefixCheckpoint& cp) {
                account_kvmem_checkpoint_payload(cp,[&](const void* id,size_t bytes) {total.require(id,bytes);});
                if(cp.cold_state) total.require(cp.cold_state.storage_identity(),cp.cold_state.size());
            });
        }
        if(total.fits(memory_retained_budget)) break;
        if (optional) throw std::runtime_error("optional snapshot exceeds retained payload budget");
        const auto victim=kvmem::select_content_eviction(slots);
        if(!victim) denied();
        const auto generation=memory_histories[*victim]->stamp.session.id;
        const auto physical_before=memory_payload_storage.charged_bytes();
        memory_histories[*victim].reset();
        ++memory_history_evictions;
        if(kvmem_options.verify_transfers) std::fprintf(stderr,
            "KVMEM_HISTORY_EVICT generation=%llu required_bytes=%llu total_before=%llu budget=%llu physical_before=%llu physical_after=%llu\n",
            (unsigned long long)generation,(unsigned long long)required.used(),(unsigned long long)total.used(),
            (unsigned long long)memory_retained_budget,(unsigned long long)physical_before,
            (unsigned long long)memory_payload_storage.charged_bytes());
    }
}

bool ProgramImpl::admit_retained_history(std::uint32_t frontier) noexcept {
    memory_cache_candidate_tokens = frontier;
    if (kvmem::admit_content_history(frontier, kvmem_options.cache_min_tokens)) return true;
    ++memory_cache_below_minimum;
    if (kvmem_options.verify_transfers) std::fprintf(stderr,
        "KVMEM_SNAPSHOT_SKIP reason=below_min_tokens candidate_tokens=%u minimum_tokens=%u\n",
        frontier, kvmem_options.cache_min_tokens);
    return false;
}

void ProgramImpl::retain_memory_history(SequenceState& sequence, const RequestControl& request,
                                       bool completed) noexcept {
    // A cancelled request can retain an earlier complete checkpoint, but cannot
    // move a transaction whose backend still addresses the active sequence.
    sequence.window.pending_window.reset();
    sequence.window.pending_append.reset();
    if (sequence.window.layerwise_request) {
        try {sequence.window.layerwise_request->retire();}
        catch (...) {sequence.window.layerwise_request->abort();}
        sequence.window.layerwise_request.reset();
    }
    if (sequence.window.layerwise_rewrite_pending || !kvmem_window_tokens || !request.allow_memory_reuse || !sequence.window.stamp.valid) return;
    auto& window = sequence.window;
    if (!window.update_session_index) return;
    // The endpoint capture may have been skipped solely because this complete
    // accepted state is short. Report its actual logical boundary once, before
    // pruning or allocating any optional retention metadata. Cancellation uses
    // the surviving checkpoint frontier below, never pending execution rows.
    if (completed && request.lifecycle == Lifecycle::Finishable &&
        sequence.text_kv_valid == sequence.execution_frontier && sequence.tail_hidden_valid &&
        !sequence.state.fork_pending && (!backend_kv_pages || sequence.mtp_kv_valid == sequence.execution_frontier) &&
        !kvmem::admit_content_history(sequence.execution_frontier, kvmem_options.cache_min_tokens)) {
        (void)admit_retained_history(sequence.execution_frontier);
        return;
    }
    if (window.checkpoints.empty() && window.coverage.size()==0) return;
    window.query_tokens=0;
    window.query_capture=false;
    for(auto& rows:window.query_rows) std::vector<float>().swap(rows);
    std::vector<float>().swap(window.query_sums);
    // Only the successful finish caller releases execution protection. Neither
    // query_replayed (set at rewind start) nor a late cancellation of a Finishable
    // request is proof that this is the successful publication path.
    if (completed && request.lifecycle == Lifecycle::Finishable &&
        !window.coverage.policy().extra_recompute_tokens &&
        memory_checkpoint(window, KvmemCheckpointKind::PromptTail)) {
        // T=0 preserves the previous single-Base retention footprint after the
        // temporary overlap needed to protect a currently executing replay.
        memory_checkpoint_slot(window, KvmemCheckpointKind::Base).reset();
    }
    if (completed && request.lifecycle == Lifecycle::Finishable && window.coverage.policy().extra_recompute_tokens) {
        try { prune_completed_memory_checkpoints(sequence); }
        catch (const std::exception& error) {
            std::fprintf(stderr, "KVMEM_CHECKPOINT_PRUNE skipped: %s\n", error.what());
        }
    }
    if(window.coverage.policy().enabled) {
      try {
        std::shared_ptr<KvmemPrefixCheckpoint> input;
        if (window.coverage.policy().extra_recompute_tokens ||
            memory_checkpoint(window, KvmemCheckpointKind::InputReuse)) {
            for (const auto kind : checkpoint_kinds(window)) {
                const auto& cp = memory_checkpoint_slot(window, kind);
                if (!cp || cp->prefix.size() >= window.output_begin ||
                    (input && cp->prefix.size() <= input->prefix.size()) ||
                    (cp->prefix.size() > window.query_begin && cp->prefix.size() < window.query_end) ||
                    !complete_memory_checkpoint(sequence, *cp)) continue;
                input = cp;
            }
            // Input-side reuse and append endpoints have distinct legal restore
            // limits. Prefer both under ordinary budgets; tiny budgets may evict.
            if (input) window.coverage.remember({kvmem::CheckpointPurpose::None, input}, kvmem::CoveragePurpose::Input);
        }
        // Reverse equal-frontier priority: the native Endpoint is published last.
        for(auto it=kKvmemCheckpointKinds.rbegin();it!=kKvmemCheckpointKinds.rend();++it) {
            const auto& cp=memory_checkpoint_slot(window,*it);
            if(cp) window.coverage.remember({kvmem::CheckpointPurpose::None,cp},
                *it==KvmemCheckpointKind::Endpoint ? kvmem::CoveragePurpose::Endpoint :
                *it==KvmemCheckpointKind::ReuseAnchor ? kvmem::CoveragePurpose::Anchor :
                cp==input ? kvmem::CoveragePurpose::Input : kvmem::CoveragePurpose::Periodic);
        }
        window.checkpoints.clear();
        window.coverage.prune();
      } catch(const std::exception& error) {
        // Retention is optional; never terminate a completed request if a
        // directory allocation fails. The active owner keeps its valid state.
        std::fprintf(stderr,"KVMEM_COVERAGE retention skipped: %s\n",error.what());
        return;
      }
    }
    std::uint32_t frontier = 0;
    for (const auto kind : checkpoint_kinds(window))
        if (const auto* checkpoint = memory_checkpoint(window, kind))
            frontier = std::max(frontier, static_cast<std::uint32_t>(checkpoint->prefix.size()));
    if (!admit_retained_history(frontier)) return;
    const auto pages = kv_pages_for_tokens(frontier);
    if (!pages || pages > window.archive.size() || pages > window.host_versions.size() ||
        !window.archive.front()) return;
    const auto page_bytes = window.archive.front().size();
    // Trim the latest active archive; each checkpoint owns its exact manifest.
    // Uncommitted/cancelled rows past that frontier are never retained.
    window.archive.resize(pages);
    window.host_versions.resize(pages);
    window.payload_bytes = pages * page_bytes;
    try {
    // Recheck at publication: two independent requests can prepare from the
    // same old ancestor before either branch publishes. Only groups whose
    // complete canonical inputs all lie on one exact path may be inherited.
    const auto input = canonical_snapshot_input(window, state_images->host_layout().image_bytes);
    window.cache_group = snapshot_content_group(input, window.cache_group, memory_histories,
                                                state_images->host_layout().image_bytes);
    if (kvmem_options.verify_transfers) std::fprintf(stderr,
        "KVMEM_SNAPSHOT_GROUP canonical=%zu accepted=%zu group=%llu\n", input.frontier,
        input ? input.checkpoint->prefix.size() : 0, (unsigned long long)window.cache_group);
    const auto origins=[&](const KvmemWindowState& owner) {
        std::vector<uint64_t> result;
        for(const auto kind:checkpoint_kinds(owner))
            if(const auto* cp=memory_checkpoint(owner,kind)) result.push_back(cp->immutable_origin);
        return result;
    };
    const auto incoming_origins=origins(window);
    std::vector<kvmem::ContentCacheSlot> slots;
    std::vector<size_t> superseded;
    slots.reserve(memory_histories.size());
    for (size_t index=0;index<memory_histories.size();++index) {
        const auto& history=memory_histories[index];
        const bool pinned=history && retained_history_pinned(index);
        bool covered=history && !pinned && kvmem::content_snapshot_covers(incoming_origins,origins(*history));
        // State-origin numbers alone do not prove KV. Compaction additionally
        // requires the same strongly owned immutable manifest for every source.
        if (covered) visit_memory_checkpoints(*history, [&](const KvmemPrefixCheckpoint& old) {
            bool found = false;
            visit_memory_checkpoints(window, [&](const KvmemPrefixCheckpoint& next) {
                found |= old.immutable_origin == next.immutable_origin && same_kvmem_checkpoint_payload(old,next);
            });
            covered &= found;
        });
        if(covered) superseded.push_back(index);
        slots.push_back({bool(history) && !covered, pinned, history ? history->publication_order : 0,
                         history ? static_cast<const void*>(&*history) : nullptr,
                         history ? history->cache_group : 0});
    }
    const auto destination=kvmem::plan_content_group_publication(slots,
        layerwise_source_account ? memory_histories.size() : std::min<size_t>(memory_histories.size(),kvmem_options.retained_sessions),
        kvmem_options.retained_sessions,window.cache_group);
    if (!destination) {
        if(kvmem_options.verify_transfers) std::fprintf(stderr,"KVMEM_SNAPSHOT_PUBLISH admitted=0 reason=%u\n",unsigned(destination.reason));
        return;
    }
    if(memory_histories[*destination] && slots[*destination].occupied) {
        ++memory_history_evictions; ++memory_history_retention_evictions;
    }
    // Capture already completed every Host copy. The active state's later
    // writes and unpublished output never become this checkpoint's contents.
    for (auto& record : window.archive) record.seal();
    if(window.coverage.policy().enabled && kvmem_options.verify_transfers) {
        std::vector<const KvmemPrefixCheckpoint*> seen;
        for(const auto kind:checkpoint_kinds(window)) if(const auto* cp=memory_checkpoint(window,kind);
                cp && std::find(seen.begin(),seen.end(),cp)==seen.end()) {
            seen.push_back(cp);
            std::fprintf(stderr,"KVMEM_CHECKPOINT_DIRECTORY frontier=%zu cold=%d bytes=%llu identity=%p\n",
                cp->prefix.size(),int(!cp->state),(unsigned long long)(cp->state_bytes()+cp->metadata_bytes()),(const void*)cp);
        }
    }
    window.publication_order=next_history_access.fetch_add(1);
    memory_histories[*destination].emplace(std::move(window));
    for(const auto index:superseded) if(index!=*destination) memory_histories[index].reset();
    for(const auto index:destination.retired_slots) if(index!=*destination && memory_histories[index]) {
        memory_histories[index].reset(); ++memory_history_evictions; ++memory_history_retention_evictions;
    }
    if(kvmem_options.verify_transfers) std::fprintf(stderr,"KVMEM_SNAPSHOT_PUBLISH admitted=1 reason=%u slot=%zu group=%llu\n",
        unsigned(destination.reason),*destination,(unsigned long long)memory_histories[*destination]->cache_group);
    if (layerwise_source_account && memory_io && memory_payload_storage.spill_file())
        memory_idle_requested = true; // Demote the oldest excess hot point in the existing idle writer.
    else if (layerwise_source_account) trim_hot_checkpoints();
    else if (memory_io && memory_payload_storage.disk_bytes()) memory_idle_requested = true;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"KVMEM_SNAPSHOT_PUBLISH admitted=0 reason=allocation_failed error=%s\n",error.what());
    }

}

bool ProgramImpl::memory_maintenance_pending() const noexcept {
    return memory_io && (memory_idle_requested || memory_idle_transfer || memory_coverage_transfer ||
                         !memory_history_work.empty());
}

bool ProgramImpl::progress_memory_storage() {
    if (!memory_maintenance_pending()) return false;
    bool changed = false;
    // Ready includes release of the worker's captured owners. Report this
    // capacity change so Waiting requests blocked on cancelled reads retry.
    for(auto it=memory_history_work.begin();it!=memory_history_work.end();) {
        const auto work=it->lock();
        if(!work || (work->accounting_ticket && work->accounting_ticket.ready())) {
            it=memory_history_work.erase(it); changed=true;
        } else ++it;
    }
    if(memory_coverage_transfer) {
        progress_checkpoint_coverage(continuation_states.front().window);
        if(memory_coverage_transfer) return changed;
        changed = true;
    }
    const auto being_restored = [&](std::uint64_t generation) {
        return borrowed_memory_history()==generation;
    };
    if (memory_idle_transfer) {
        if (!memory_idle_transfer->ticket.ready()) return changed;
        auto completed = std::move(memory_idle_transfer);
        auto& pending = *completed;
        try {
            pending.ticket.wait();
            auto& history = memory_histories.at(pending.history);
            if (history && history->stamp.session.id == pending.generation && !being_restored(pending.generation)) {
                auto& checkpoint = memory_checkpoint_slot(*history, pending.kind);
                // Reads and publication can change LRU while the asynchronous write is in flight.
                const bool eligible = !layerwise_source_account || (checkpoint &&
                    oldest_retained_checkpoint(kvmem_options.checkpoint_target) == checkpoint->immutable_origin);
                if (eligible && checkpoint && checkpoint->state == pending.source && !checkpoint->cold_state.size()) {
                    if (layerwise_source_account) ++count_demotions;
                    // Fork metadata has its own lifetime, but an immutable native
                    // image gets one SSD extent even when several owners retain it.
                    for(auto& owner:memory_histories) if(owner && !being_restored(owner->stamp.session.id))
                        for(const auto kind:checkpoint_kinds(*owner)) {
                            auto& alias=memory_checkpoint_slot(*owner,kind);
                            if(!alias || alias->state!=pending.source || alias->cold_state) continue;
                            alias->cold_tag=pending.work->tag;
                            alias->cold_payload_bytes=pending.source->size();
                            alias->cold_state=pending.work->destination;
                            alias->state.reset();
                        }
                }
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "KVMEM_IDLE state spill retained RAM: %s\n", error.what());
            memory_idle_requested = false; // retry on a subsequent retention boundary
        }
        completed.reset(); // release the writer's pinned image on the engine thread
        if (layerwise_source_account && !memory_idle_requested) trim_hot_checkpoints();
        changed = true;
    }
    if (!memory_idle_requested || has_context_transaction()) return changed;
    memory_idle_requested = false;
    const auto disk = memory_payload_storage.spill_file();
    const auto victim = layerwise_source_account ? oldest_retained_checkpoint(kvmem_options.checkpoint_target) :
        std::optional<std::uint64_t>{};
    if (layerwise_source_account && !victim) return changed;
    auto payload_budget=required_memory_payload();
    for (const auto& history : memory_histories) {
        if (!history) continue;
        for(const auto& record:history->archive)
            if(record) payload_budget.require(record.storage_identity(),record.size());
        visit_memory_checkpoints(*history,[&](const auto& checkpoint) {
            account_kvmem_checkpoint_payload(checkpoint,[&](const void* identity,size_t bytes) {
                payload_budget.require(identity,bytes);
            });
            if(checkpoint.cold_state)
                payload_budget.require(checkpoint.cold_state.storage_identity(),checkpoint.cold_state.size());
        });
    }
    const auto used=payload_budget.used();
    // One background image at a time. Its original pinned owner is retained,
    // so there is no second full state-image allocation and no worker CUDA call.
    for (std::size_t index = 0; index < memory_histories.size(); ++index) {
        const auto& history = memory_histories[index];
        if (!history) continue;
        for (const auto kind : checkpoint_kinds(*history)) {
            const auto* checkpoint = memory_checkpoint(*history, kind);
            if (!checkpoint || !checkpoint->state || checkpoint->cold_state.size() ||
                (victim && checkpoint->immutable_origin != *victim)) continue;
            const auto bytes = checkpoint->state->size();
            const auto disk_bytes = history->coverage.policy().enabled ? kvmem::checkpoint_image_size(bytes,1) : bytes;
            if (used > memory_retained_budget || disk_bytes > memory_retained_budget - used ||
                disk_bytes > disk->capacity_bytes() - disk->charged_bytes()) continue;
            try {
                auto pending = std::make_unique<KvmemIdleTransfer>();
                pending->history = index;
                pending->generation = history->stamp.session.id;
                pending->kind = kind;
                pending->source = checkpoint->state;
                pending->work = std::make_shared<KvmemIdleTransfer::Work>();
                pending->work->destination = disk->reserve(disk_bytes);
                pending->work->data = pending->source->data();
                pending->work->bytes = bytes;
                pending->work->tag = history->coverage.policy().enabled ? uint64_t(reinterpret_cast<uintptr_t>(checkpoint)) : 0;
                pending->ticket = memory_io->submit(bytes, [work = pending->work] {
                    if(work->tag) kvmem::write_checkpoint_image(work->destination,work->tag,{{work->data,work->bytes}});
                    else work->destination.write(0, work->data, work->bytes);
                });
                memory_idle_transfer = std::move(pending);
                memory_idle_requested = true;
                return true;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "KVMEM_IDLE state spill retained RAM: %s\n", error.what());
                if (layerwise_source_account) trim_hot_checkpoints();
                return changed;
            }
        }
    }
    // No SSD or retained-payload room for the selected victim. Keep the hot
    // bound effective even when an optional spill cannot be admitted.
    if (layerwise_source_account) trim_hot_checkpoints();
    return changed;
}

} // namespace ninfer::models::qwen3_5::detail
