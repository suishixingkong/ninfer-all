#pragma once
#include "ninfer/types.h"
#include <algorithm>
#include <nlohmann/json.hpp>

namespace ninfer::serve {
inline nlohmann::json kvmem_status_json(const KvmemMemorySummary& m) {
    nlohmann::json result = {{"enabled", m.enabled}, {"cache_semantics_revision",2},
        {"retained_sessions_unit","internal_content_groups"},
        {"cache_min_tokens",m.cache_min_tokens}, {"cache_below_minimum",m.cache_below_minimum},
        {"cache_candidate_tokens",m.cache_candidate_tokens},
        {"history_retention_evictions",m.history_retention_evictions},
        {"history_capacity_evictions",m.history_evictions-m.history_retention_evictions},
        {"retained_groups",m.retained_sessions}, {"retained_groups_limit",m.retained_sessions_limit},
        {"retained_snapshot_limit",m.checkpoint_target ? std::max<uint64_t>(16,m.checkpoint_target+1) : std::min<uint64_t>(16,m.retained_sessions_limit)}, {"selected_tokens", m.selected_tokens},
        {"reserve_tokens", m.reserve_tokens}, {"host_payload_budget_bytes", m.host_payload_budget_bytes},
        {"host_payload_bytes", m.host_payload_bytes}, {"statistics_bytes", m.statistics_bytes},
        {"disk_payload_budget_bytes", m.disk_payload_budget_bytes}, {"disk_payload_bytes", m.disk_payload_bytes},
        {"retained_payload_budget_bytes", m.retained_payload_budget_bytes},
        {"payload_page_bytes", m.payload_page_bytes},
        {"full_context_payload_bytes", m.full_context_payload_bytes},
        {"max_retained_tokens", m.max_retained_tokens},
        {"disk_read_bytes", m.disk_read_bytes}, {"disk_written_bytes", m.disk_written_bytes},
        {"checkpoint_bytes", m.checkpoint_bytes}, {"evaluated_tokens", m.evaluated_tokens},
        {"transfer_staging_bytes", m.transfer_staging_bytes},
        {"statistics_staging_bytes", m.statistics_staging_bytes},
        {"mtp_resident_pages", m.mtp_resident_pages},
        {"retained_sessions", m.retained_sessions}, {"active_sessions", m.active_sessions},
        {"retained_sessions_limit", m.retained_sessions_limit}, {"history_hits", m.history_hits},
        {"history_misses", m.history_misses}, {"history_evictions", m.history_evictions},
        {"disk_hits", m.disk_hits}, {"disk_writes", m.disk_writes}, {"disk_errors", m.disk_errors},
        {"active_payload_reservation_bytes", m.active_payload_reservation_bytes},
        {"checkpoint_tokens", m.checkpoint_tokens}, {"resident_pages", m.resident_pages},
        {"history_swaps", m.history_swaps}, {"history_spilled_bytes", m.history_spilled_bytes},
        {"history_restored_bytes", m.history_restored_bytes},
        {"logical_payload_bytes", m.logical_payload_bytes}, {"physical_payload_bytes", m.physical_payload_bytes},
        {"sharing_credit_bytes", m.sharing_credit_bytes}, {"payload_references", m.payload_references},
        {"unique_payload_records", m.unique_payload_records}, {"logical_state_bytes", m.logical_state_bytes},
        {"physical_state_bytes", m.physical_state_bytes}, {"state_sharing_credit_bytes", m.state_sharing_credit_bytes},
        {"state_references", m.state_references},
        {"snapshot_capture_bytes",m.snapshot_capture_bytes}, {"snapshot_view_bytes",m.snapshot_view_bytes},
        {"snapshot_tail_copy_bytes",m.snapshot_tail_copy_bytes},
        {"snapshot_count",m.snapshot_count}, {"snapshot_metadata_bytes",m.snapshot_metadata_bytes},
        {"checkpoint_kv_storage","common_sealed_snapshot"},
        {"restore_staging","bounded_gpu_batch_full_selected_host"}};
    if (m.checkpoint_target)
        result["checkpoint_retention"] = {{"target",m.checkpoint_target}, {"retained_hot",m.retained_hot}, {"retained_cold",m.retained_cold},
            {"estimated_hot_capacity",m.estimated_hot_capacity}, {"metadata_bytes",m.checkpoint_metadata_limit},
            {"metadata_mode",m.checkpoint_budget_auto ? "auto" : "manual"}, {"count_evictions",m.count_evictions},
            {"count_demotions",m.count_demotions}, {"metadata_evictions",m.metadata_evictions}};
    return result;
}
} // namespace ninfer::serve
