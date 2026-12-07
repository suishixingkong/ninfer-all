#pragma once

#include "core/host_kv_arena.h"
#include "models/qwen3_5/program/storage/layerwise_kv_write.h"
#include "kvmem/host_kv_storage.hpp"
#include "kvmem/layerwise_memory.hpp"
#include "ninfer/kv_cache_storage.h"
#include <functional>

namespace ninfer::models::qwen3_5::detail {

// The Program owner freezes the complete, sealed canonical archive before any
// stripe mutation. Sources retain immutable native bytes and the storage quota;
// this descriptor does not duplicate the records or promote cold records.
// Native block IDs are original 64-token page ordinals, never compact slots.
struct NativeFrozenLayerArchive {
    kvmem::MemoryDescriptor descriptor;
    kvmem::MemorySnapshot canonical;
    std::vector<kvmem::HostKvSource> records;
};

// Only an owner of the old, accepted physical rows may supply move counts.
struct CompactPageMoves {
    std::vector<std::int32_t> sources;  // -1 is a cold page
    std::vector<std::uint32_t> counts;  // consecutive resident moves per selected block
    std::vector<std::uint32_t> cold, capped;
    std::uint32_t first_changed = 0;
};
CompactPageMoves plan_compact_page_moves(std::span<const std::uint32_t> resident,
    std::span<const std::uint32_t> chosen, std::span<const std::uint32_t> prior, std::uint32_t limit);

using ReadCompactPage = std::function<void(std::uint32_t, std::size_t, void*, std::size_t)>;
void transfer_compact_pages(const CompactPageMoves&, std::span<const std::size_t> planes,
    std::span<const std::size_t> key_planes, DeviceKVPagePool&, KVAddressSpaceStore&,
    KVAddressSpaceHandle, RankStreams, PinnedHostBuffer*, const ReadCompactPage&);

// Restore every selected page of one model layer, including retained pages whose
// compact slot may have changed. Other layer/rank stripes are untouched. The
// caller has already reserved COW overlap, frozen an exact State checkpoint and
// established the explicit unpublished destination over the complete address.
//
// staging is pinned caller-owned transfer memory, separately admitted from the
// canonical KV storage. Only the packed layer record must fit (or the full pool
// record when diagnostic_readback is requested). The call drains native copies
// before reusing staging or returning a receipt. A failed transfer can leave the
// unpublished destination partially written; its owner must restore/invalidate
// the whole execution, never publish only old metadata.
kvmem::ExecutionView restore_native_layer_stripe(
    const NativeFrozenLayerArchive&, const kvmem::MemorySnapshot& current_layer,
    const kvmem::LayerWorkingSetPlan&, DeviceKVPagePool&, KVAddressSpaceStore&,
    KVAddressSpaceHandle, DeviceContext&, RankStreams, PinnedHostBuffer& staging,
    std::uint64_t canonical_pool_offset=0, bool diagnostic_readback=false,
    std::optional<KvCacheStorage> compact_storage=std::nullopt,
    std::vector<std::uint32_t>* live_counts=nullptr, std::uint32_t reuse_limit=32);

// Build this recipe against the accepted view BEFORE revoking its coverage.
// Only chronological resident subsets qualify; every destination's source slot
// is at least that destination. Ascending copies therefore cannot destroy a
// later unread source. COW changes physical handles, never these logical slots.
struct LayerRestoreTrace;
struct NativeCompactKeyPlanes {
    std::size_t raw, key, scale;
    KvCacheStorage storage;
};
struct NativeResidentStripe {
    std::vector<std::uint32_t> source_slots;
    std::vector<std::size_t> planes;
    std::optional<NativeCompactKeyPlanes> compact_keys;
    std::uint32_t visible_tokens = 0;
};
NativeResidentStripe plan_native_resident_stripe(const kvmem::MemoryDescriptor&,
    const kvmem::MemorySnapshot&,const kvmem::LayerWorkingSetPlan&,const DeviceKVPagePool&,
    std::optional<KvCacheStorage> compact_storage=std::nullopt);
// Does not wait or publish. Caller retains the entire private address until its
// own completion fence, including cancellation and all error paths.
void submit_native_resident_stripe(const NativeResidentStripe&,DeviceKVPagePool&,
    KVAddressSpaceStore&,KVAddressSpaceHandle,RankStreams,LayerRestoreTrace* trace=nullptr);

} // namespace ninfer::models::qwen3_5::detail
