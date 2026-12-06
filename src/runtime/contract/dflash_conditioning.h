#pragma once

#include "ninfer/engine_options.h"
#include "kvmem/keep_bands.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::runtime {

// Resolve once, before publishing Engine options or planning the working set. The existing
// recent policy then owns both Query and resident-only Pressure; no second pinning policy.
// Budget searches may start with a smaller seed B: their minimum candidate uses this resolved
// recent span, whereas an executing Engine must already have enough selected pages.
inline std::uint32_t dflash2_kvmem_recent_tokens(const KvmemOptions& memory,
                                                SpeculativeBackend backend,
                                                std::uint32_t ring_tokens,
                                                bool require_selected_budget = true) {
    if (!memory.selected_tokens || backend != SpeculativeBackend::DFlash2) {
        return memory.recent_tokens;
    }
    if (!ring_tokens) {
        throw std::invalid_argument("DFlash2 requires a positive draft sliding window");
    }
    constexpr std::uint64_t page_tokens = 64;
    const auto ring_pages = (static_cast<std::uint64_t>(ring_tokens) + page_tokens - 1) / page_tokens;
    const auto req_sink = memory.requested_sink_tokens();
    const auto req_recent = memory.requested_recent_tokens();
    std::uint64_t sink_pages = 1;
    std::uint64_t base_recent_pages = 0;
    std::uint32_t base_recent_tokens = 0;
    if (require_selected_budget) {
        kvmem::KvMemKeepAllocation keep;
        try {
            keep = kvmem::resolve_unified_keep_allocation(
                static_cast<std::uint32_t>(page_tokens), memory.selected_tokens, -1, -1, req_sink, req_recent);
        } catch (const std::runtime_error& error) {
            throw std::invalid_argument(error.what());
        }
        sink_pages = keep.sink_blocks;
        base_recent_pages = keep.recent_blocks;
        base_recent_tokens = keep.recent_effective_tokens;
    } else {
        if (req_sink > 0) {
            sink_pages = (static_cast<std::uint64_t>(req_sink) + page_tokens - 1) / page_tokens;
        }
        if (req_recent > 0) {
            base_recent_pages = (static_cast<std::uint64_t>(req_recent) + page_tokens - 1) / page_tokens;
            base_recent_tokens = static_cast<std::uint32_t>(base_recent_pages * page_tokens);
        }
    }
    const auto recent_pages = std::max<std::uint64_t>(base_recent_pages, ring_pages);
    const auto effective = recent_pages * page_tokens;
    if (effective > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("DFlash2 draft recent span exceeds uint32 token capacity");
    }
    const auto required_pages = sink_pages + recent_pages;
    if (required_pages > std::numeric_limits<std::uint32_t>::max() / page_tokens) {
        throw std::invalid_argument("DFlash2 sink-plus-recent span exceeds uint32 token capacity");
    }
    if (require_selected_budget && required_pages > memory.selected_tokens / page_tokens) {
        throw std::invalid_argument(
            "DFlash2 KVMem selected_tokens must hold sink plus the draft-ring recent span; "
            "increase the KVMem budget");
    }
    return base_recent_pages >= ring_pages ? base_recent_tokens
                                           : static_cast<std::uint32_t>(effective);
}

// Truncating reuse can restore an earlier frontier while retaining a later floor. Hiding all
// history is safe, but the lower bound itself must not remain beyond the restored frontier.
constexpr void clamp_dflash_context_floor(std::uint32_t& floor,
                                           std::uint32_t frontier) noexcept {
    floor = std::min(floor, frontier);
}

} // namespace ninfer::runtime
