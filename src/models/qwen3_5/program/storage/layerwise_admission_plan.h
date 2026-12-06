#pragma once

#include "models/qwen3_5/program/storage/layerwise_admission.h"
#include "kvmem/layerwise_import.hpp"
#include <algorithm>
#include <array>
#include <limits>

namespace ninfer::models::qwen3_5::detail {

struct NativeCheckpointPhase {
    NativeLayerwiseCheckpointRole role=NativeLayerwiseCheckpointRole::General;
    std::uint32_t frontier=0;
    bool new_canonical_index=false;
};
struct NativeQueryAdmissionPlan {
    kvmem::LayerwiseWindowState source,after_import,at_query;
    std::array<NativeCheckpointPhase,2> checkpoints{};
    std::uint32_t checkpoint_count=0;
    std::uint64_t old_tail_rows=0,ordinary_credits=0,resident_pressure_actions=0;
    bool has_query=false,refresh=false,probe_pressure=false;
};

// This predicts only the H/L allocation schedule. It calls the SAME immutable
// action/admit/import policy as the native owner, never scores Q, picks page
// IDs, reads KV, or publishes speculative statistics/accepted state.
inline NativeQueryAdmissionPlan plan_native_query_admission(
    const kvmem::LayerwiseWindowPlan& window,kvmem::LayerwiseWindowState source,
    std::uint32_t native_prefill_hint,bool upstream_global) {
    NativeQueryAdmissionPlan result;result.source=source;result.after_import=source;result.at_query=source;
    const auto evaluation=window.query_evaluation();
    if (!evaluation) return result;
    if (!native_prefill_hint || source.history>evaluation->begin ||
        evaluation->begin>std::numeric_limits<std::uint32_t>::max())
        throw std::logic_error("native Waiting Query plan lacks its exact source/evaluation extent");
    result.has_query=true;
    auto state=source;
    const auto imported=kvmem::plan_layerwise_import(window,state);
    if (imported.pressure()) {state.visible_tokens=imported.restore_tokens;++result.resident_pressure_actions;}
    result.after_import=state;
    const auto initial=state.history;
    while (state.history<evaluation->begin) {
        const auto action=window.action(state);
        if (action==kvmem::LayerwiseWindowAction::Pressure) {
            state.visible_tokens=window.selection_budget(state.history);
            ++result.resident_pressure_actions;
        } else if (action!=kvmem::LayerwiseWindowAction::None) {
            throw std::logic_error("native Waiting Query reconstruction differs from literal action policy");
        }
        const auto desired=std::min<std::uint64_t>(native_prefill_hint,evaluation->begin-state.history);
        const auto count=window.admit(state,desired);
        if (!count || count>desired || state.visible_tokens>window.capacity()-count)
            throw std::logic_error("native Waiting Query reconstruction has no exact complete tile credit");
        state.history+=count;state.visible_tokens+=count;++result.ordinary_credits;
    }
    if (window.action(state)!=kvmem::LayerwiseWindowAction::Query)
        throw std::logic_error("native Waiting Query reconstruction missed its exact aligned boundary");
    result.old_tail_rows=state.history-initial;result.at_query=state;
    result.refresh=state.history>=window.selection_budget(state.history);
    if (initial<state.history && state.history) {
        result.checkpoints[result.checkpoint_count++]={NativeLayerwiseCheckpointRole::QueryBoundary,
            static_cast<std::uint32_t>(state.history),true};
    }
    const auto rows=evaluation->end-evaluation->begin;
    if (upstream_global && result.refresh && state.visible_tokens+rows>window.capacity()-64) {
        result.probe_pressure=true;
        result.checkpoints[result.checkpoint_count++]={NativeLayerwiseCheckpointRole::ProbeResident,
            static_cast<std::uint32_t>(state.history),false};
    }
    return result;
}

} // namespace ninfer::models::qwen3_5::detail
