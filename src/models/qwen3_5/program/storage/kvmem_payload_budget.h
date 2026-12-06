#pragma once

#include <cstdint>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace ninfer::models::qwen3_5::detail {
// A future archive and a temporary prefill checkpoint have different lifetimes.
// Reserve their largest simultaneous live set, not their sum across phases.
inline std::uint64_t kvmem_payload_envelope(std::uint64_t history,
        std::uint64_t prefill, std::uint64_t execution_private) {
    if (execution_private > std::numeric_limits<std::uint64_t>::max() - prefill)
        throw std::overflow_error("KVMem payload phase overflow");
    return std::max(history, prefill + execution_private);
}

struct KvmemHostCapacitySummary {
    std::uint64_t page_bytes = 0;
    std::uint64_t full_context_bytes = 0;
    std::uint32_t max_retained_tokens = 0;
    bool covers_full_context = true;
};

// Mirrors request_plan.cpp's single-session history reservation and MTP prefill
// execution-private envelope so startup warnings and /props match admission.
inline KvmemHostCapacitySummary compute_kvmem_host_capacity(
    std::uint64_t retained_budget_bytes, std::uint64_t page_bytes,
    std::uint32_t max_context, std::uint32_t page_tokens,
    std::uint32_t execution_private_pages) noexcept {
    KvmemHostCapacitySummary out;
    out.page_bytes = page_bytes;
    if (!page_bytes || !page_tokens || !max_context) return out;
    const auto full_pages = (std::uint64_t(max_context) + page_tokens - 1U) / page_tokens;
    const auto needed_pages = full_pages + execution_private_pages;
    out.full_context_bytes = needed_pages <= std::numeric_limits<std::uint64_t>::max() / page_bytes
        ? needed_pages * page_bytes
        : std::numeric_limits<std::uint64_t>::max();
    const auto budget_pages = retained_budget_bytes / page_bytes;
    const auto max_tokens_u64 = budget_pages <= std::numeric_limits<std::uint64_t>::max() / page_tokens
        ? budget_pages * page_tokens
        : std::numeric_limits<std::uint64_t>::max();
    out.max_retained_tokens = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(max_tokens_u64, std::numeric_limits<std::uint32_t>::max()));
    out.covers_full_context =
        out.max_retained_tokens >= max_context && retained_budget_bytes >= out.full_context_bytes;
    return out;
}
// A reservation pays for its archive once. Immutable snapshots and in-flight
// readers can share those records, but private versions retain their own charge.
// Establish every covered identity before adding the remaining owners.
class KvmemPayloadBudget {
public:
    void reserve(std::uint64_t bytes) {
        if (bytes > std::numeric_limits<std::uint64_t>::max() - used_)
            throw std::overflow_error("KVMem payload reservation overflow");
        used_ += bytes;
    }
    void cover(const void* identity) { if (identity) identities_.insert(identity); }
    void require(const void* identity, std::uint64_t bytes) {
        std::uint64_t credit = 0;
        require(identity, bytes, credit);
    }
    // Credit is an already-reserved, finite phase envelope. Each physical
    // identity consumes it once; exhausted credit never hides additional bytes.
    void require(const void* identity, std::uint64_t bytes, std::uint64_t& credit) {
        if (!identity || identities_.find(identity)!=identities_.end()) return;
        const auto funded = std::min(bytes, credit);
        if (bytes - funded > std::numeric_limits<std::uint64_t>::max() - used_)
            throw std::overflow_error("KVMem payload reservation overflow");
        identities_.insert(identity);
        credit -= funded;
        used_ += bytes - funded;
    }
    void reserve(std::uint64_t bytes, std::uint64_t& credit) {
        const auto funded = std::min(bytes, credit);
        reserve(bytes - funded);
        credit -= funded;
    }
    std::uint64_t used() const noexcept { return used_; }
    bool fits(std::uint64_t limit) const noexcept { return used_ <= limit; }
private:
    std::uint64_t used_ = 0;
    std::unordered_set<const void*> identities_;
};
} // namespace ninfer::models::qwen3_5::detail
