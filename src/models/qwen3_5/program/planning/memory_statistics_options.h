#pragma once

#include <cstdint>

namespace ninfer::models::qwen3_5::detail {

// Geometry shared by the pre-load split estimate and actual Program planning.
struct MemoryStatisticsPlanning {
    std::uint32_t capacity = 0;
    std::uint32_t window_tokens = 0; // Zero disables all KVMem allocations.
    std::uint32_t prefill_chunk = 0;
    std::uint32_t verify_window = 0;
    std::uint32_t max_concurrency = 1;
    // Internal planning sentinel 0: current-layer Q has no cached-Q
    // or spread3 capture consumer. Keep one BF16 row only for shard geometry.
    // User-facing Query options and admission remain independent.
    std::uint32_t query_max_tokens = 0;
    bool mean_query = false;
    // Independent all-target decode feedback; not cached Query/spread3 Q.
    bool layerwise_graph_capture = false;
    std::uint32_t mean_block_tokens = 64;
};

} // namespace ninfer::models::qwen3_5::detail
