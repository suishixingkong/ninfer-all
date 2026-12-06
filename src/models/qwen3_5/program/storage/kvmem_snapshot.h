#pragma once
#include "kvmem/kv_snapshot.hpp"
#include <unordered_map>

namespace ninfer::models::qwen3_5 {
// The native manifest is one complete, sealed record per logical page. Check
// this without allocating owner handles, reading SSD, or promoting cold data.
inline bool kvmem_snapshot_covers(const std::shared_ptr<const kvmem::KvSnapshot>& snapshot,
                                  size_t pages, size_t stride) {
    if (!snapshot || !pages || !stride || pages > SIZE_MAX / stride ||
        snapshot->size() != pages * stride || snapshot->blocks().size() != pages ||
        snapshot->spans().size() != pages) return false;
    for (size_t page = 0; page < pages; ++page) {
        const auto& block = snapshot->blocks()[page];
        const auto& span = snapshot->spans()[page];
        if (block->size() != stride || !block->ready() || span.block != page ||
            span.source || span.destination != page * stride || span.bytes != stride) return false;
    }
    return true;
}

// Called after native accepted-boundary capture. Archive records include all
// attention/scale/MTP planes. Only live allocation identity proves reuse.
inline std::shared_ptr<const kvmem::KvSnapshot> capture_kvmem_snapshot(
    const std::vector<kvmem::HostKvRecord>& archive, size_t pages, bool partial_tail,
    kvmem::HostKvStorage& storage,
    const std::shared_ptr<const kvmem::KvSnapshot>& previous = {}) {
    if (!pages || pages > archive.size())
        throw std::logic_error("NInfer snapshot has incomplete archive coverage");
    std::unordered_map<const void*, std::shared_ptr<kvmem::SealedKvBlock>> inherited;
    if (previous) for (const auto& origin : previous->blocks()) {
        auto record = origin->record();
        if (record) inherited.emplace(record.storage_identity(), origin);
    }
    std::vector<std::shared_ptr<kvmem::SealedKvBlock>> blocks;
    std::vector<kvmem::KvSnapshot::Span> spans;
    blocks.reserve(pages); spans.reserve(pages);
    size_t bytes = 0;
    for (size_t page = 0; page < pages; ++page) {
        const auto& record = archive[page];
        if (!record || record.size() > SIZE_MAX - bytes)
            throw std::logic_error("NInfer snapshot has invalid native record");
        std::shared_ptr<kvmem::SealedKvBlock> origin;
        if (!(partial_tail && page + 1 == pages)) {
            auto found = inherited.find(record.storage_identity());
            if (found != inherited.end()) origin = found->second;
        }
        if (partial_tail && page + 1 == pages) {
            // Pay for the private tail now, not during the next append. The
            // active archive keeps its independent mutable allocation.
            auto source=record.lease();
            auto tail=storage.allocate(record.size());
            source.read(0,tail.writable_data(),tail.size());
            tail.seal();
            origin=std::make_shared<kvmem::SealedKvBlock>(tail);
        } else if (!origin) origin = std::make_shared<kvmem::SealedKvBlock>(record);
        blocks.push_back(std::move(origin));
        spans.push_back({page, 0, bytes, record.size()});
        bytes += record.size();
    }
    return std::make_shared<kvmem::KvSnapshot>(std::move(blocks), std::move(spans), bytes);
}

// Prepare private owner handles before publication; cold records stay cold.
inline std::vector<kvmem::HostKvRecord> fork_kvmem_snapshot(const kvmem::KvSnapshot& snapshot) {
    std::vector<kvmem::HostKvRecord> result;
    result.reserve(snapshot.blocks().size());
    for (const auto& block : snapshot.blocks()) {
        auto record = block->record();
        if (!record) throw std::logic_error("NInfer snapshot is not sealed");
        result.push_back(std::move(record));
    }
    return result;
}

// A layerwise checkpoint also owns exact pre-RoPE Mean-K and per-layer source
// provenance. Its immutable canonical version is the payload owner; a second
// manifest/tail capture would duplicate ownership outside its Waiting credits.
// Directory lookup, eviction and restoration must use either immutable owner,
// never the active window's mutable archive as a substitute.
template<class Checkpoint>
size_t kvmem_checkpoint_payload_pages(const Checkpoint& cp) {
    return cp.canonical_source ? cp.canonical_source->records.size() :
        cp.kv_snapshot ? cp.kv_snapshot->blocks().size() : 0;
}

template<class Checkpoint>
bool kvmem_checkpoint_payload_covers(const Checkpoint& cp,size_t pages,size_t stride) {
    if (!cp.canonical_source) return kvmem_snapshot_covers(cp.kv_snapshot,pages,stride);
    if (!pages || !stride || pages>SIZE_MAX/stride) return false;
    try {
        const auto& source=*cp.canonical_source;
        source.validate();
        return source.records.size()==pages && source.frontier==cp.prefix.size() &&
            source.descriptor.identity==cp.identity.backend && source.descriptor.layout==cp.identity.layout &&
            source.descriptor.layout.record_bytes==stride &&
            (!cp.layer_views.active() || cp.layer_views.source_epoch==source.epoch);
    } catch (const std::exception&) {return false;}
}

template<class Checkpoint>
kvmem::HostKvRecord kvmem_checkpoint_payload_record(const Checkpoint& cp,size_t page) {
    if (page>=kvmem_checkpoint_payload_pages(cp)) return {};
    return cp.canonical_source ? cp.canonical_source->records[page].fork() :
        cp.kv_snapshot->blocks()[page]->record();
}

template<class Checkpoint>
size_t kvmem_checkpoint_payload_bytes(const Checkpoint& cp) {
    if (!cp.canonical_source) return cp.kv_snapshot ? cp.kv_snapshot->size() : 0;
    const auto pages=cp.canonical_source->records.size(),stride=cp.canonical_source->descriptor.layout.record_bytes;
    if (stride && pages>SIZE_MAX/stride) throw std::overflow_error("checkpoint payload byte count overflow");
    return pages*stride;
}

template<class Checkpoint>
std::vector<kvmem::HostKvRecord> fork_kvmem_checkpoint_payload(const Checkpoint& cp) {
    if (!cp.canonical_source) {
        if (!cp.kv_snapshot) throw std::logic_error("checkpoint has no immutable native payload");
        return fork_kvmem_snapshot(*cp.kv_snapshot);
    }
    std::vector<kvmem::HostKvRecord> records;
    records.reserve(cp.canonical_source->records.size());
    for (const auto& record:cp.canonical_source->records) records.push_back(record.fork());
    return records;
}

template<class Checkpoint,class Visitor>
void account_kvmem_checkpoint_payload(const Checkpoint& cp,Visitor&& visitor) {
    if (cp.canonical_source) {
        for (const auto& record:cp.canonical_source->records)
            visitor(record.storage_identity(),record.size());
    } else if (cp.kv_snapshot) cp.kv_snapshot->account(std::forward<Visitor>(visitor));
}

template<class Checkpoint>
bool same_kvmem_checkpoint_payload(const Checkpoint& left,const Checkpoint& right) {
    if (left.canonical_source || right.canonical_source)
        return left.canonical_source && left.canonical_source==right.canonical_source;
    return left.kv_snapshot && left.kv_snapshot==right.kv_snapshot;
}
} // namespace ninfer::models::qwen3_5
