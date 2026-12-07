#pragma once

#include "ninfer/engine_options.h"
#include "ninfer/observability/snapshot.h"
#include "product/speculative_options.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <string_view>

namespace ninfer::serve {

inline nlohmann::json startup_stats(std::string_view build,
                                   std::chrono::milliseconds elapsed, bool router) {
    return {{"event", "startup"}, {"schema_version", 1}, {"backend", "ninfer"},
            {"build", build}, {"mode", router ? "router" : "single"},
            {"startup_ms", elapsed.count()}};
}

inline void add_startup_model_stats(nlohmann::json& stats, const EngineOptions& engine,
                                    const LoadSummary& load) {
    // Use only known, already-resolved fields. Model names, paths, arguments,
    // device identifiers and preset signatures are excluded from this record.
    stats.update(nlohmann::json{
        {"model_architecture", load.architecture}, {"weight_formats", load.weight_formats},
        {"gpu_count", engine.devices.empty() ? 1 : engine.devices.size()},
        {"hardware_class", load.context_cost.hardware_class},
        {"context_tokens", engine.max_context}, {"prefill_tokens", engine.prefill_chunk},
        {"max_concurrency", engine.max_concurrency}, {"vision", engine.enable_vision},
        {"speculative", product::speculative_backend_name(engine.speculative.backend)},
        {"recall_strategy", engine.kvmem.selected_tokens == 0
                                ? "off" : kvmem::recall_strategy_name(engine.kvmem.recall_strategy)},
        {"kvmem_budget_tokens", engine.kvmem.selected_tokens},
    });
}

} // namespace ninfer::serve
