#pragma once

#include <cstdint>

namespace kvmem { class RawKvStore; }
namespace ninfer::models::qwen3_5::detail {
struct KvmemWindowState;
struct NativeLayerwiseAdmission;

// Exactly the existing mutable history ceiling, calculated by both Waiting
// preparation and the eventual NativeRequest consumer. No device allocation.
std::uint64_t native_layerwise_mutable_metadata_bound(
    std::uint32_t logical_capacity,std::uint32_t compact_capacity,
    const kvmem::RawKvStore& statistics,std::uint32_t attention_layers,
    std::uint32_t existing_target_maps);

// prospective is the actual window which materialization will publish, or
// nullptr for an ordinary new history. Existing funded windows retain their
// charge; an unfunded window receives exactly one movable same-account ticket.
void prepare_native_layerwise_fresh_statistics_admission(
    NativeLayerwiseAdmission& admission,const KvmemWindowState* prospective,
    std::uint32_t logical_capacity,std::uint32_t compact_capacity,
    std::uint32_t attention_layers,std::uint32_t key_width,std::uint32_t mean_block_tokens);
} // namespace ninfer::models::qwen3_5::detail
