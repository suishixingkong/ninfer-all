#include "runtime/engine/model_instance.h"
#include "kvmem/lrfu.hpp"
#include "kvmem/retrieval_options.hpp"
#include "kvmem/token_options.hpp"

#include "core/vmm.h"
#include "core/mapped_host_copy.h"
#include "core/host_memory.h"
#include "artifact/materializer.h"
#include "calibration/device_calibration.h"
#include "calibration/route_catalog.h"
#include "core/arena.h"
#include "ops/common/device_route.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/device_profile.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/prefill_pacing.h"
#include "runtime/speculative_limits.h"
#include "artifact/reader.h"
#include "artifact/formats.h"
#include "core/paged_kv_view.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "core/wddm_budget.h"
#include "models/qwen3_5/frontend/graft.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/execution/expert_runtime.h"
#include "models/qwen3_5/expert_admission.h"
#include "models/qwen3_5/measurement.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/graph_probe.h"
#include "runtime/engine/memory_recovery.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/contract/dflash_conditioning.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <cmath>
#include <filesystem>
#include <memory>
#include <limits>
#include <optional>
#include <string>
#include <system_error>
#include <chrono>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime {
namespace {
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kMaximumDecodeRoundsPerPrefill = 4096;
void validate_memory_policy(const EngineOptions& options) {
    if (options.cuda_memory_policy != CudaMemoryPolicy::DriverDefault &&
        (options.suspend.enabled || !options.grafts.empty())) {
        throw std::invalid_argument("mixed/strict CUDA memory does not support model suspend or prompt grafts");
    }
    switch (options.cuda_memory_policy) {
    case CudaMemoryPolicy::DriverDefault:
        break;
    case CudaMemoryPolicy::Mixed:
#ifndef _WIN32
        throw std::invalid_argument("mixed CUDA memory requires Windows driver paging");
#endif
        if (options.purpose != EnginePurpose::Generation || options.devices.size() > 1 ||
            options.expert_residency != ExpertResidency::Device ||
            options.enable_vision || options.wddm_evictable_budget) {
            throw std::invalid_argument(
                "mixed CUDA memory supports single-GPU text generation and ordinary CUDA "
                "allocation only; scoring, Vision, pipeline devices and wddm-evictable-budget "
                "are not supported");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument("mixed CUDA memory requires zero automatic KV headroom");
        }
        break;
    case CudaMemoryPolicy::StrictVram:
#ifndef _WIN32
        throw std::invalid_argument("strict requires Windows GPU residency counters");
#endif
        if (options.purpose != EnginePurpose::Generation || options.devices.size() > 1 ||
            options.expert_residency != ExpertResidency::Device ||
            options.enable_vision || options.wddm_evictable_budget ||
            !options.context_cache.enabled || options.context_cache.mode != ContextCacheMode::Hybrid) {
            throw std::invalid_argument(
                "strict supports single-GPU text generation with the Hybrid prefix cache "
                "only; scoring, Vision, pipeline devices, Legacy/disabled cache and "
                "wddm-evictable-budget are not supported");
        }
        if (options.cuda_memory_probe_step_bytes == 0) {
            throw std::invalid_argument("strict probe step must be positive");
        }
        break;
    default:
        throw std::invalid_argument("unknown CUDA memory policy");
    }
}

void validate_options(const EngineOptions& options) {
    validate_memory_policy(options);
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.suspend.enabled) {
        if (options.wddm_evictable_budget) {
            throw std::invalid_argument(
                "model suspend cannot be combined with the WDDM evictable budget: the budget "
                "commits the device arenas at startup, and a suspend releases them");
        }
        const std::vector<int> ids =
            options.devices.empty() ? std::vector<int>{options.device} : options.devices;
        for (const int id : ids) {
            if (!vmm::supported(id)) {
                throw std::invalid_argument(
                    "model suspend requires CUDA virtual memory management on device " +
                    std::to_string(id));
            }
        }
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    const ContextCacheOptions& cache = options.context_cache;
    if (cache.host_cache_auto ? cache.host_cache_budget_bytes.has_value()
                              : cache.host_cache_max_bytes || cache.host_cache_percent) {
        throw std::invalid_argument(
            "an automatic host cache takes no budget, and its cap and percent need it");
    }
    if (cache.host_cache_percent &&
        (*cache.host_cache_percent == 0 || *cache.host_cache_percent > 100)) {
        throw std::invalid_argument("host cache percent must be in [1,100]");
    }
    if (options.decode_rounds_per_prefill > kMaximumDecodeRoundsPerPrefill) {
        throw std::invalid_argument("Engine decode_rounds_per_prefill must be in [0,4096]");
    }
    if (options.prefill_stall_budget_ms > runtime::kMaximumPrefillStallBudgetMs) {
        throw std::invalid_argument("Engine prefill_stall_budget_ms must be in [0,60000]");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.cuda_graph_allowance_bytes != 0 && options.cuda_graph_mode == CudaGraphMode::Off) {
        throw std::invalid_argument(
            "Engine cuda_graph_allowance_bytes requires CUDA graphs to be enabled");
    }
    if (options.kv_host_tier.enabled()) {
        // One device's arena; host-memory pages the device reads in place; and pinned host
        // memory that host or disk experts would compete for.
        if (options.devices.size() > 1 || options.tensor_parallel) {
            throw std::invalid_argument("--kv-host-mib runs on one device");
        }
        if (options.expert_residency != ExpertResidency::Device) {
            throw std::invalid_argument("--kv-host-mib requires --expert-residency device");
        }
        if (serialized_copy_queue()) {
            throw std::invalid_argument(
                "--kv-host-mib needs a native Linux driver: Windows and WSL2 charge pinned host "
                "memory to the GPU's shared segment");
        }
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
    if (!std::isfinite(options.rope_yarn_factor) || options.rope_yarn_factor < 1.0F ||
        options.rope_yarn_factor > 4.0F) {
        throw std::invalid_argument("Engine rope_yarn_factor must be finite and in [1,4]");
    }
    if (!std::isfinite(options.rope_scaling_factor) || options.rope_scaling_factor < 1.0F ||
        options.rope_scaling_factor > 32.0F) {
        throw std::invalid_argument("Engine rope_scaling_factor must be finite and in [1,32]");
    }
    if (options.rope_scaling_factor > 1.0F &&
        (options.rope_yarn || options.rope_yarn_factor > 1.0F)) {
        throw std::invalid_argument(
            "Engine rope_scaling_factor excludes rope_yarn and rope_yarn_factor");
    }
}

// The hybrid index ranks admission sources and values snapshots with the same calibrated
// prefill and Host-to-Device coefficients the Legacy ResourceManager prices materialization with.
// Uncalibrated (zero) terms keep the index's generic defaults.
prefix_cache::CacheCostModel hybrid_cache_cost(const ContextMachineCostModel& model) {
    constexpr double kSecondsPerNs = 1.0e-9;
    constexpr double kQ32          = 4294967296.0;
    prefix_cache::CacheCostModel cost;
    if (model.prefill.chunk_ns != 0) {
        cost.chunk_seconds = static_cast<double>(model.prefill.chunk_ns) * kSecondsPerNs;
    }
    if (model.prefill.token_ns_q32 != 0) {
        cost.token_seconds = static_cast<double>(model.prefill.token_ns_q32) / kQ32 * kSecondsPerNs;
    }
    if (model.prefill.attention_pair_ns_q32 != 0) {
        cost.attention_pair_seconds =
            static_cast<double>(model.prefill.attention_pair_ns_q32) / kQ32 * kSecondsPerNs;
    }
    const ContextTransferCost& h2d =
        model.transfer[static_cast<std::size_t>(ContextTransferDirection::HostToDevice)];
    if (h2d.ns_per_byte_q32 != 0) {
        cost.h2d_bytes_per_second =
            1.0 / (static_cast<double>(h2d.ns_per_byte_q32) / kQ32 * kSecondsPerNs);
    }
    if (h2d.batch_ns != 0) {
        cost.transfer_batch_seconds = static_cast<double>(h2d.batch_ns) * kSecondsPerNs;
    }
    return cost;
}

// The LoRA adapters a request runs are part of its prompt's cache keys; the control vectors every
// request runs are not, so what a persisted cache holds depends on them: their digest in hex, or
// empty without control vectors.
std::string control_vectors_digest(const models::qwen3_5::Steering* steering) {
    if (steering == nullptr || steering->layer_vectors.empty()) { return {}; }
    std::string out;
    for (const std::uint8_t byte : steering->control_digest) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(byte));
        out += hex;
    }
    return out;
}

std::shared_ptr<const models::qwen3_5::Steering>
load_engine_steering(const EngineOptions& options, const models::qwen3_5::TextConfig& text) {
    // A loop adapter's visits have no steering sites or graft states of their own yet.
    if (text.loop && (!options.lora_adapters.empty() || !options.control_vectors.empty() ||
                      !options.grafts.empty())) {
        throw std::invalid_argument(
            "a model with a loop adapter runs without --lora, control vectors or grafts");
    }
    if (options.lora_adapters.empty() && options.control_vectors.empty()) { return nullptr; }
    return std::make_shared<const models::qwen3_5::Steering>(models::qwen3_5::load_steering(
        options.lora_adapters, options.control_vectors, options.control_vector_layers, text));
}

// Everything the bytes of a persisted hybrid Host tier depend on besides its geometry (which the
// file records itself): the exact artifact, its execution signature, the KV and speculative
// formats, RoPE scaling, the control vectors and the product binary's build identity. Any
// difference makes the saved state meaningless, so the file is ignored.
std::string hybrid_cache_fingerprint(const EngineOptions& options, const std::string& signature,
                                     const std::string& control_vectors) {
    std::error_code error;
    const auto size = std::filesystem::file_size(options.artifact_path, error);
    const auto time = std::filesystem::last_write_time(options.artifact_path, error);
    std::string out = "artifact=" + std::filesystem::absolute(options.artifact_path).string();
    out += ";size=" + std::to_string(error ? 0U : size);
    out += ";mtime=" +
           std::to_string(error ? 0LL : static_cast<long long>(time.time_since_epoch().count()));
    out += ";signature=" + signature;
    out += ";kv=" + std::to_string(static_cast<int>(options.kv_cache));
    out += ";speculative=" + std::to_string(static_cast<int>(options.speculative.backend));
    out += ";yarn=" + std::to_string(options.rope_yarn_factor);
    out += ";interpolation=" + std::to_string(options.rope_scaling_factor) + "@" +
           std::to_string(options.rope_scaling_original_context);
    out += ";build=" + options.context_cache.hybrid.persistent_identity;
    if (!control_vectors.empty()) { out += ";control=" + control_vectors; }
    if (!options.loop_depth.adapter.empty()) {
        const auto& adapter     = options.loop_depth.adapter;
        const auto adapter_size = std::filesystem::file_size(adapter, error);
        const auto adapter_time = std::filesystem::last_write_time(adapter, error);
        out += ";loop_adapter=" + std::filesystem::absolute(adapter).string() + "," +
               std::to_string(error ? 0U : adapter_size) + "," +
               std::to_string(
                   error ? 0LL : static_cast<long long>(adapter_time.time_since_epoch().count()));
    }
    if (!options.loop_depth.defaulted()) {
        out += ";loop=" + std::to_string(options.loop_depth.passes) + "," +
               (options.loop_depth.cd_omega ? std::to_string(*options.loop_depth.cd_omega)
                                            : std::string("auto")) +
               "," + std::to_string(static_cast<int>(options.loop_depth.cd_reference)) + "," +
               std::to_string(static_cast<int>(options.loop_depth.cd_mode));
    }
    return out;
}

std::size_t current_free_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

// What an explicit KV capacity leaves free on every device. CUDA loads a kernel on its first launch
// (lazy module loading), and a request can reach kernels the startup graphs never launched, such
// as the prompt tail's widths; with every byte planned that load fails. An RTX 3090 serving
// Bonsai 2.5 PTQ1_0 at 1,036,288 tokens of rk4v4 started with 1.06 MiB free and stopped at the end
// of its first prompt (cudaFuncSetAttribute: out of memory). Automatic capacity keeps its larger
// headroom instead.
constexpr std::size_t kExplicitKernelReserve = std::size_t(64) << 20;

std::size_t kernel_reserve(const EngineOptions& options) {
    return options.kv_capacity.mode == KvCapacityMode::Explicit ? kExplicitKernelReserve : 0;
}

// Free memory on each rank's device, in rank order, less `reserve` on each physical device. Ranks
// that share a physical device (a test mode that exercises the multi-stage path on one card) split
// what is free between them, since each one's budget is spent from the same memory. Under the WDDM
// evictable budget the primary device may also count what other processes hold beyond the desktop
// floor: all of it but the resident weights.
std::vector<std::size_t> free_bytes_by_rank(const DeviceContext& device, std::size_t reserve,
                                            bool evictable_budget      = false,
                                            std::size_t resident_bytes = 0) {
    std::vector<std::size_t> out;
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        std::size_t sharing = 0;
        for (std::size_t other = 0; other < device.size(); ++other) {
            if (device.same_physical_device(rank, other)) { ++sharing; }
        }
        DeviceBinding bind(device.rank(rank).device);
        std::size_t free_bytes = current_free_device_bytes();
        if (evictable_budget && rank == 0) {
            constexpr std::size_t kDesktopFloor = 512ULL << 20;
            std::size_t free_now                = 0;
            std::size_t total                   = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_now, &total));
            if (total > resident_bytes + kDesktopFloor) {
                free_bytes = std::max(free_bytes, total - resident_bytes - kDesktopFloor);
            }
        }
        out.push_back((free_bytes - std::min(free_bytes, reserve)) / sharing);
    }
    return out;
}

// Disk-tier pages are keyed by token digests, which say nothing about the weights that produced
// them: each artifact, each set of control vectors run with it and each DSpine drafter beside it
// (whose ring every StateImage holds) gets its own directory so one model can never restore
// another's KV or drafter state.
EngineOptions artifact_scoped_disk_tier(const EngineOptions& options,
                                        const artifact::ArtifactId& artifact,
                                        const std::string& control_vectors,
                                        const std::string& drafter) {
    EngineOptions scoped = options;
    if (scoped.context_cache.disk_kv_path.empty()) { return scoped; }
    std::string name = "artifact_";
    for (const std::byte byte : artifact) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(byte));
        name += hex;
    }
    if (!control_vectors.empty()) { name += "_control_" + control_vectors; }
    if (!drafter.empty()) { name += "_dspine_" + drafter; }
    if (options.kvmem.layerwise_compact_rope) {
        name += options.kvmem.compact_rope_bf16_source ? "_compact_rope" :
            "_compact_native_v1_" + std::to_string(options.kvmem.rope_reuse_limit(options.kv_cache));
    }
    scoped.context_cache.disk_kv_path /= name;
    return scoped;
}

// Past this many requests a request's Device KV lease is by default a bounded window of its output
// (ContextCacheOptions::kv_lease_growth), and a prefill step beside generating requests is cut to
// about one decode round (EngineOptions::prefill_stall_round_budget).
constexpr std::uint32_t kLeaseGrowthDefaultConcurrency = 8;

// The options of `options` at `concurrency` requests: the counts its normalization derived from
// the request count follow it (the hybrid cache's lanes and its default snapshot slots, and a
// default KV lease). The catalog keeps the capacities it was normalized with, which cover fewer
// requests too.
void adopt_concurrency(EngineOptions& options, std::uint32_t concurrency) {
    options.max_concurrency    = concurrency;
    ContextCacheOptions& cache = options.context_cache;
    if (cache.enabled && !cache.kv_lease_growth) {
        cache.kv_lease_growth = concurrency > kLeaseGrowthDefaultConcurrency;
    }
    if (!options.prefill_stall_round_budget) {
        options.prefill_stall_round_budget =
            options.prefill_stall_budget_ms == 0 && concurrency > kLeaseGrowthDefaultConcurrency;
    }
    if (!cache.enabled || cache.mode == ContextCacheMode::Hybrid) {
        cache.max_private_continuations = concurrency;
    }
    if (cache.enabled && cache.mode == ContextCacheMode::Hybrid &&
        cache.hybrid.fit_device_snapshot_slots) {
        cache.hybrid.device_snapshot_slots = std::min(concurrency, kDefaultCheckpointImages) + 2U;
        cache.device_state_slots           = cache.hybrid.device_snapshot_slots;
    }
}

} // namespace

EngineOptions normalize_engine_options(EngineOptions options) {
    if (options.kvmem.layerwise_compact_rope &&
        (!options.kvmem.selected_tokens || options.tensor_parallel || options.devices.size() > 1 ||
         (options.speculative.backend != SpeculativeBackend::None &&
          options.speculative.backend != SpeculativeBackend::Mtp))) {
        throw std::invalid_argument(
            "--kvmem-re-rope requires single-device KVMem generation with ordinary decode or MTP");
    }
    if (options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise &&
        options.speculative.backend==SpeculativeBackend::Mtp &&
        options.kvmem.layerwise_mtp_history==kvmem::LayerwiseMtpHistory::Unspecified)
        options.kvmem.layerwise_mtp_history=kvmem::LayerwiseMtpHistory::FirstLayer;
    kvmem::validate_layerwise_mtp_history(options.kvmem.recall_strategy,
        options.speculative.backend==SpeculativeBackend::Mtp,options.kvmem.layerwise_mtp_history);
    if (options.purpose == EnginePurpose::Generation) {
        const auto requested_ngram = options.speculative.ngram_draft_tokens;
        options.speculative.ngram_draft_tokens =
            concurrent_ngram_draft_tokens(requested_ngram, options.max_concurrency);
        if (requested_ngram != options.speculative.ngram_draft_tokens) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "ngram draft tokens reduced from %u to %u for max concurrency %u",
                               requested_ngram, options.speculative.ngram_draft_tokens,
                               options.max_concurrency);
        }
    }
    if (options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise) {
        auto limits = options.kvmem.layerwise;
        // Exact automatic limits are resolved and validated with the loaded model, KV and StateImage layouts.
        if (!limits.staging_bytes) limits.staging_bytes = 1;
        if (!limits.metadata_bytes) limits.metadata_bytes = 1;
        kvmem::validate_layerwise_options(limits);
        if (!options.kvmem.checkpoint_target || options.kvmem.checkpoint_target > kMaxLayerwiseCheckpointTarget)
            throw std::invalid_argument("layerwise checkpoint target must be in 1..256");
        const bool native_mtp=options.speculative.backend==SpeculativeBackend::Mtp;
        const bool native_dflash2=options.speculative.backend==SpeculativeBackend::DFlash2;
        if (!options.kvmem.selected_tokens || options.kvmem.reserve_tokens<64u ||
            options.purpose!=EnginePurpose::Generation ||
            (options.tensor_parallel && options.tensor_attention!=TensorAttention::Heads) ||
            (!native_mtp && !native_dflash2 && (options.speculative.backend!=SpeculativeBackend::None || options.speculative.draft_tokens)) ||
            (options.speculative.ngram_draft_tokens && !native_mtp && !native_dflash2))
            throw std::invalid_argument("layerwise recall requires native generation with pipeline or heads tensor partition (ordinary, explicit-policy MTP or independent-ring DFlash2) and G>=one native block");
        const auto requested_prefill=options.prefill_chunk?options.prefill_chunk:1024U;
        options.prefill_chunk=kvmem::normalize_prefill(requested_prefill,options.kvmem.reserve_tokens,64U);
        if (requested_prefill!=options.prefill_chunk)
            publish_diagnostic(options.diagnostic_observer,DiagnosticLevel::Info,
                "layerwise Prefill maximum chunk normalized from %u to %u for reserve %u",
                requested_prefill,options.prefill_chunk,options.kvmem.reserve_tokens);
        if (options.kvmem.layerwise.activation_disk_bytes && options.kvmem.disk_path.empty())
            throw std::invalid_argument("layerwise activation SSD requires an explicit KVMem disk directory");
        // The native Program owns per-row feedback and stable Graph capture
        // storage. Preserve the requested eager/Graph execution policy.
    }
    const bool activation_ssd = options.kvmem.recall_strategy == kvmem::RecallStrategy::Layerwise &&
        options.kvmem.layerwise.activation_disk_bytes != 0;
    if ((options.kvmem.disk_bytes && options.kvmem.disk_path.empty()) ||
        (!options.kvmem.disk_bytes && !options.kvmem.disk_path.empty() && !activation_ssd) ||
        (activation_ssd && options.kvmem.disk_path.empty()) ||
        options.kvmem.disk_bytes > std::uint64_t(INT64_MAX) ||
        options.kvmem.host_bytes > UINT64_MAX - options.kvmem.disk_bytes) {
        throw std::invalid_argument("KVMem SSD requires a directory and a valid nonzero disk quota");
    }
    if (options.kvmem.recall_strategy==kvmem::RecallStrategy::Legacy)
        kvmem::validate_query_scoring(options.kvmem.query_meanq_cosine ? kvmem::QueryScorer::MeanQCosine : kvmem::QueryScorer::PageSoftmax,
            options.kvmem.score_agg_max ? 1 : 0,options.kvmem.graph_alpha);
    if (options.kvmem.selected_tokens)
        publish_diagnostic(options.diagnostic_observer,DiagnosticLevel::Info,"KVMEM_RECALL_STRATEGY strategy=%s",
            kvmem::recall_strategy_name(options.kvmem.recall_strategy));
    if (options.kvmem.selected_tokens && options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise) {
        const auto& limits=options.kvmem.layerwise;
        publish_diagnostic(options.diagnostic_observer,DiagnosticLevel::Info,
            "KVMEM_RECALL strategy=layerwise current_layer_q=1 query_replay=0 sample_thinking=%u mtp_history=%s "
            "activation_ram_bytes=%llu activation_disk_bytes=%llu requested_staging_bytes=%llu (0=auto) "
            "requested_metadata_bytes=%llu (0=auto) activation_metadata_bytes=%llu",
            unsigned(options.kvmem.layerwise_sample_thinking),
            kvmem::layerwise_mtp_history_name(options.kvmem.layerwise_mtp_history),
            static_cast<unsigned long long>(limits.activation_ram_bytes),
            static_cast<unsigned long long>(limits.activation_disk_bytes),
            static_cast<unsigned long long>(limits.staging_bytes),
            static_cast<unsigned long long>(limits.metadata_bytes),
            static_cast<unsigned long long>(limits.activation_metadata_bytes));
    }
    if (options.kvmem.selected_tokens && options.kvmem.recall_strategy==kvmem::RecallStrategy::Legacy)
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "KVMEM_SCORING scorer=%s agg=%s lrfu=%d lambda=%.17g top_frac=%.17g graph_alpha=%.17g",
            options.kvmem.query_meanq_cosine ? "meanq-cosine" : "page-softmax",
            options.kvmem.score_agg_max ? "max" : "mean",int(options.kvmem.lrfu),
            options.kvmem.lrfu_lambda,options.kvmem.lrfu_top_fraction,options.kvmem.graph_alpha);
    if (options.kvmem.selected_tokens && options.kvmem.recall_strategy==kvmem::RecallStrategy::Legacy)
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "KVMEM_LIMITS query_max_tokens=%u query_replay_max_tokens=%u",
            options.kvmem.query_max_tokens,options.kvmem.query_replay_max_tokens);
    const kvmem::LrfuHistory validate_lrfu(options.kvmem.lrfu_lambda, options.kvmem.lrfu_top_fraction);
    if ((options.kvmem.lrfu || options.kvmem.score_agg_max || options.kvmem.query_meanq_cosine || options.kvmem.graph_alpha != 0.2) && !options.kvmem.selected_tokens)
        throw std::invalid_argument("KVMem retrieval options require selected_tokens");
    if (!options.kvmem.selected_tokens &&
        (options.kvmem.reserve_tokens || options.kvmem.host_bytes || options.kvmem.verify_transfers || options.kvmem.cache_min_tokens ||
         !options.kvmem.disk_path.empty() || options.kvmem.disk_bytes)) {
        throw std::invalid_argument("KVMem auxiliary budgets require selected_tokens");
    }
    if (options.kvmem.selected_tokens != 0) {
        if (options.tensor_attention != TensorAttention::Heads) {
            throw std::invalid_argument("KVMem tensor parallelism requires tensor-attention heads");
        }
        if (options.expert_residency != ExpertResidency::Device) {
            throw std::invalid_argument("KVMem does not support host/disk routed expert residency");
        }
        if (options.suspend.enabled || !options.grafts.empty()) {
            throw std::invalid_argument("KVMem does not support model suspend or prompt grafts");
        }
        if (options.speculative.lookup_ngram != 0) {
            throw std::invalid_argument(
                "KVMem disables legacy --lookup-ngram; use --ngram-draft-tokens and --ngram-min-match");
        }
        if (options.kvmem.selected_tokens < 128u || options.kvmem.selected_tokens % 64 != 0) {
            throw std::invalid_argument("KVMem selected_tokens must be a multiple of 64 and at least 128");
        }
        {
            kvmem::KvMemKeepAllocation keep;
            try {
                keep = kvmem::resolve_unified_keep_allocation(
                    64u, options.kvmem.selected_tokens, -1, -1,
                    options.kvmem.requested_sink_tokens(), options.kvmem.requested_recent_tokens());
            } catch (const std::runtime_error& error) {
                throw std::invalid_argument(error.what());
            }
            options.kvmem.sink_tokens = keep.sink_effective_tokens;
            options.kvmem.recent_tokens = keep.recent_effective_tokens;
            options.kvmem.layerwise_sink_tokens =
                keep.sink_source == kvmem::KvMemKeepSource::Auto ? 0U : keep.sink_effective_tokens;
            options.kvmem.layerwise_recent_tokens =
                keep.recent_source == kvmem::KvMemKeepSource::Auto ? 0U : keep.recent_effective_tokens;
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                "KVMEM_KEEP sink_tokens=%u recent_tokens=%u sink_blocks=%u recent_blocks=%u sink_source=%s recent_source=%s budget=%u",
                keep.sink_effective_tokens, keep.recent_effective_tokens,
                keep.sink_blocks, keep.recent_blocks,
                kvmem::keep_source_name(keep.sink_source),
                kvmem::keep_source_name(keep.recent_source),
                options.kvmem.selected_tokens);
        }
        const auto window = options.kvmem.device_tokens();
        const bool ordinary = options.speculative.backend == SpeculativeBackend::None &&
            options.speculative.draft_tokens == 0;
        const bool memory_mtp = options.speculative.backend == SpeculativeBackend::Mtp &&
            (options.speculative.draft_tokens >= 1 && options.speculative.draft_tokens <= 15);
        const bool fixed_mtp = memory_mtp && options.speculative.mtp_policy == MtpDraftPolicy::Fixed;
        const bool adaptive_mtp = memory_mtp &&
            options.speculative.mtp_policy == MtpDraftPolicy::Adaptive;
        // Layer stages return features; heads TP taps the completed rank-0 residual.
        const bool memory_dflash2 = options.speculative.backend == SpeculativeBackend::DFlash2 &&
            options.max_concurrency <= kMaximumConcurrency &&
            options.speculative.draft_tokens >= 1 && options.speculative.draft_tokens <= 15;
        const bool memory_ngram_supported = options.speculative.ngram_draft_tokens == 0 ||
            ((memory_mtp || memory_dflash2) && (options.max_concurrency == 1 || options.speculative.ngram_draft_tokens <= 15) &&
             options.speculative.ngram_draft_tokens <= 63 &&
             options.speculative.ngram_min_match >= 4 && options.speculative.ngram_min_match <= 64 &&
             // Legacy reserves the entire neural/copy overlap inside G.
             // Layerwise admits accepted-valid columns separately and owns
             // native MTP AR scratch outside Main C. The native physical
             // verifier width and neural proposal count remain unchanged.
             (options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise ||
              std::max(options.speculative.draft_tokens, options.speculative.ngram_draft_tokens) +
                 options.speculative.draft_tokens <= options.kvmem.reserve_tokens));
        const bool memory_spec_supported = (ordinary || fixed_mtp || adaptive_mtp || memory_dflash2) && memory_ngram_supported &&
            options.speculative.mtp_attention_window == 0;

        if (options.purpose != EnginePurpose::Generation || options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency ||
            options.concurrent_prefill ||
            (options.enable_vision && options.vision_residency != VisionResidency::Resident &&
                options.vision_residency != VisionResidency::Cpu &&
                options.vision_residency != VisionResidency::Overlay) ||
            !memory_spec_supported ||
            options.cuda_memory_policy != CudaMemoryPolicy::DriverDefault ||
            options.kv_capacity.mode != KvCapacityMode::Explicit ||
            options.kv_capacity.explicit_tokens != window * options.max_concurrency || window % 64 != 0 || window < 256 ||
            window > options.max_context || options.kvmem.selected_tokens <
                (options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise?64u:128u) ||
            options.kvmem.selected_tokens % 64 != 0 || options.kvmem.reserve_tokens < 64 ||
            options.kvmem.reserve_tokens % 64 != 0 || !options.kvmem.host_bytes ||
            options.kvmem.retained_sessions == 0 || options.kvmem.retained_sessions > 16 ||
            options.prefill_chunk == 0 || options.prefill_chunk % 64 != 0 ||
            options.prefill_chunk > options.kvmem.reserve_tokens ||
            options.context_cache.enabled || (options.fast_prefill_kernel &&
                (options.kv_cache != KvCacheStorage::Int8Group64 &&
                 options.kv_cache != KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 &&
                 options.kv_cache != KvCacheStorage::RotatedLloyd4KeyInt4Value &&
                 options.kv_cache != KvCacheStorage::RotatedInt4KeyInt4ValueE8 &&
                 options.kv_cache != KvCacheStorage::RotatedE8RootKeyInt4Value)) ||
            (options.kv_cache != KvCacheStorage::BFloat16 && options.kv_cache != KvCacheStorage::Int8Group64 &&
             options.kv_cache != KvCacheStorage::Nvfp4Group16 &&
             options.kv_cache != KvCacheStorage::Fp8KeyNvfp4Value &&
             options.kv_cache != KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 &&
             options.kv_cache != KvCacheStorage::Fp8E4M3Row256 &&
             options.kv_cache != KvCacheStorage::RotatedLloyd4KeyInt4Value &&
             options.kv_cache != KvCacheStorage::RotatedInt4KeyInt4ValueE8 &&
             options.kv_cache != KvCacheStorage::RotatedE8RootKeyInt4Value)) {
            throw std::invalid_argument("KVMem requires explicit B+R page-aligned "
                "capacity per lane, nonzero global H, aligned prefill <= R, BF16/INT8/FP8/NVFP4/K8V4/RK8V4/RK4V4/RK4V4-E8/RK2V4-E8, 1..8 text or Vision lanes (overlay on one GPU), ordinary/fixed/adaptive MTP1..15 or single-GPU/layer-pipeline/heads-TP DFlash2 1..15 with 1..8 lanes, ngram1..63 (automatically capped at 15 with 2..8 lanes), INT8/RK8V4/RK4V4/RK4V4-E8/RK2V4-E8 fast prefill, "
                "and disabled prefix cache");
        }
    }
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        if (!options.grafts.empty()) {
            throw std::invalid_argument("a CausalScoring Engine takes no prompt grafts");
        }
        options.max_concurrency      = 1;
        options.max_concurrency_auto = false;
        options.max_pending_requests = 1;
        options.prefill_chunk        = 1024;
        options.kv_capacity          = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.speculative          = {};
        options.enable_vision        = false;
        options.cuda_graph_mode      = CudaGraphMode::Off;
        options.context_cache        = ContextCacheOptions{.enabled = false};
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    // An automatic count with a block drafter looks no further than a speculative round's rows;
    // MTP runs ordinary rounds past them.
    if (options.max_concurrency_auto && options.speculative.backend != SpeculativeBackend::None &&
        options.speculative.backend != SpeculativeBackend::Mtp) {
        options.max_concurrency = std::min(options.max_concurrency, kMaximumSpeculativeRows);
    }
    ContextCacheOptions& cache = options.context_cache;
    if (options.cuda_memory_policy == CudaMemoryPolicy::StrictVram) {
        if (!cache.enabled) {
            throw std::invalid_argument("strict CUDA memory requires prefix reuse and cannot disable the context cache");
        }
        // Select the cache before deriving its capacities. Host cache remains an independent
        // setting: an explicit zero or nonzero budget must survive this normalization unchanged.
        cache.mode = ContextCacheMode::Hybrid;
    }
    if (options.kv_capacity.mode == KvCapacityMode::Automatic) {
        if (options.cuda_memory_policy == CudaMemoryPolicy::StrictVram) {
            options.kv_capacity.automatic_headroom_bytes = options.cuda_vram_reserve_bytes;
        } else if (options.cuda_memory_policy == CudaMemoryPolicy::Mixed) {
            options.kv_capacity.automatic_headroom_bytes = 0;
        }
    }
    validate_memory_policy(options);
    if (options.speculative.ngram_archive_bytes != 0 &&
        options.speculative.ngram_draft_tokens == 0) {
        throw std::invalid_argument(
            "the cross-request ngram archive requires ngram drafting; enable --ngram-draft-tokens");
    }
    if (options.speculative.ngram_archive_bytes != 0 &&
        (options.speculative.ngram_session_bytes < (1ULL << 20) ||
         options.speculative.ngram_session_bytes > options.speculative.ngram_archive_bytes)) {
        throw std::invalid_argument("ngram session capacity must be between 1 MiB and the total "
                                    "archive capacity");
    }
    // Invalid widths must not become valid through concurrency normalization.
    if (options.speculative.ngram_draft_tokens > 63) {
        throw std::invalid_argument("ngram draft width exceeds the supported range [0,63]");
    }
    const std::uint32_t concurrency = options.max_concurrency;
    // An automatic count resolves its default lease with the count (adopt_concurrency).
    if (cache.enabled && !options.max_concurrency_auto) {
        cache.kv_lease_growth =
            cache.kv_lease_growth.value_or(concurrency > kLeaseGrowthDefaultConcurrency);
    }
    if (!options.max_concurrency_auto) {
        options.prefill_stall_round_budget = options.prefill_stall_round_budget.value_or(
            options.prefill_stall_budget_ms == 0 && concurrency > kLeaseGrowthDefaultConcurrency);
    }
    // Injected grafts stay resident for the life of the Engine, each in a StateImage and a
    // shared-prefix slot of its own, so the pools grow by that many beyond what requests use.
    const std::uint32_t direct_grafts = models::qwen3_5::count_direct_grafts(options.grafts);
    if (options.lora_adapters.size() > kMaximumLoraAdapters) {
        throw std::invalid_argument("at most " + std::to_string(kMaximumLoraAdapters) +
                                    " LoRA adapters can be loaded");
    }
    // A direct graft's stored KV was computed by the unedited model, and a request's adapter
    // scales are part of the prefix identity it would resume from.
    const bool edits_residual =
        !options.lora_adapters.empty() || !options.control_vectors.empty();
    // Layer-major Query retains projection/residual tiles across chunks. Native
    // steering's per-pass measures must participate in that schedule before
    // edited models can use it; accepting the flags would silently skip edits.
    if (options.kvmem.recall_strategy == kvmem::RecallStrategy::Layerwise && edits_residual) {
        throw std::invalid_argument(
            "layerwise recall does not yet support LoRA adapters or control vectors");
    }
    if (direct_grafts != 0 && edits_residual) {
        throw std::invalid_argument(
            "direct grafts cannot be loaded with LoRA adapters or control vectors");
    }
    if (options.control_vector_layers && options.control_vectors.empty()) {
        throw std::invalid_argument("a control vector layer range needs a control vector");
    }
    if (!cache.enabled && direct_grafts != 0) {
        throw std::invalid_argument(
            "direct grafts are held in the context cache, which is disabled");
    }
    if (cache.enabled && cache.mode == ContextCacheMode::Hybrid && direct_grafts != 0) {
        // A direct graft lives in a pinned Legacy shared-prefix slot; the hybrid tree has none.
        throw std::invalid_argument("direct grafts require the legacy context cache");
    }
    if (cache.enabled && cache.mode == ContextCacheMode::Hybrid) {
        if (cache.device_state_slots || cache.max_private_continuations ||
            cache.max_shared_prefixes || cache.max_long_anchors_per_continuation) {
            throw std::invalid_argument(
                "the hybrid prefix cache does not accept Legacy capacity options (Device state "
                "slots, private/shared catalogs, long anchors)");
        }
        if (cache.rolling_retention || cache.release_diverged_checkpoints ||
            cache.thorough_admission_search || cache.recency_eviction || cache.value_aware_demote ||
            cache.automatic_long_anchors || cache.branch_anchors || !cache.disk_kv_path.empty()) {
            throw std::invalid_argument(
                "the hybrid prefix cache does not accept Legacy cache policies (rolling retention, "
                "diverged-checkpoint release, thorough admission search, recency eviction, "
                "value-aware demotion, automatic long anchors, branch anchors, disk tier)");
        }
        // One pinned Host slab pool serves blocks and snapshots alike; its size is the only
        // capacity a deployment has to choose (docs/maintainer/hybrid-prefix-cache-spec.md §5.4).
        // An automatic budget is sized once the weights are loaded, and holds a Host tier.
        if (!cache.host_cache_auto) {
            cache.host_cache_budget_bytes =
                cache.host_cache_budget_bytes.value_or(kDefaultHybridHostCacheBytes);
        }
        const bool host_tier = cache.host_cache_auto || *cache.host_cache_budget_bytes != 0;
        HybridPrefixCacheOptions& hybrid = cache.hybrid;
        // One resident snapshot per request lane, up to kDefaultCheckpointImages lanes, keeps
        // every live conversation's latest endpoint restorable without PCIe traffic; one more slot
        // stages taps and endpoints while their Host copies are written, and one more keeps a
        // shared prefix or another conversation's snapshot. A Host tier smaller than the
        // conversations it serves cannot stand in for that slot: its images would take the slabs
        // their blocks need. Past kDefaultCheckpointImages lanes more snapshots would take the
        // memory the requests' own states need, and the Host tier keeps the other conversations.
        // The default yields to a KV capacity that would not fit beside it (kv_capacity.cpp).
        hybrid.fit_device_snapshot_slots =
            hybrid.fit_device_snapshot_slots || !hybrid.device_snapshot_slots.has_value();
        hybrid.device_snapshot_slots = hybrid.device_snapshot_slots.value_or(
            std::min(concurrency, kDefaultCheckpointImages) + 2U);
        // Taps without a Host tier would evict other conversations' resident snapshots.
        hybrid.max_new_taps = hybrid.max_new_taps.value_or(host_tier ? 8U : 2U);
        // Ladder taps are realized on prefill chunk boundaries, so the ladder never refines below
        // the chunk: coarser ladders only waste snapshots on taps that share one boundary.
        const std::uint32_t chunk = std::max<std::uint32_t>(options.prefill_chunk, 64U);
        hybrid.tap_ladder_tokens =
            hybrid.tap_ladder_tokens.value_or(std::max<std::uint32_t>(4096U, 2U * chunk));
        hybrid.tap_min_gap_tokens =
            hybrid.tap_min_gap_tokens.value_or(std::max<std::uint32_t>(1024U, chunk));
        if (*hybrid.device_snapshot_slots == 0 || *hybrid.device_snapshot_slots > 64) {
            throw std::invalid_argument("hybrid device snapshot slots must be in [1,64]");
        }
        if (*hybrid.max_new_taps > 64) {
            throw std::invalid_argument("hybrid taps per request must be at most 64");
        }
        if (*hybrid.tap_ladder_tokens < 64 || *hybrid.tap_min_gap_tokens < 64) {
            throw std::invalid_argument(
                "hybrid tap ladder and minimum gap must be at least 64 tokens");
        }
        // The hybrid tree keeps no catalog of owners: every lane holds one active continuation
        // and retained context lives in the Program's prefix index. The Legacy Host pools are
        // replaced by the hybrid slab pool.
        cache.device_state_slots                = hybrid.device_snapshot_slots;
        cache.max_cache_markers_per_request     = cache.max_cache_markers_per_request.value_or(4U);
        cache.max_private_continuations         = concurrency;
        cache.max_shared_prefixes               = 0;
        cache.max_long_anchors_per_continuation = 0;
        cache.host_state_slots                  = 0;
        cache.host_kv_capacity_bytes            = 0;
        // Endpoint and progress anchors are defaults of the catalog; the hybrid tree resumes a
        // branch or a cancelled prefill from its content-addressed blocks and ladder snapshots.
        cache.endpoint_anchors       = false;
        cache.progress_anchor_tokens = 0;
        return options;
    }
    if (!cache.enabled) {
        cache.mode = ContextCacheMode::Legacy;
        if ((cache.device_state_slots && *cache.device_state_slots != 0) ||
            (cache.max_private_continuations && *cache.max_private_continuations != concurrency) ||
            (cache.max_shared_prefixes && *cache.max_shared_prefixes != 0) ||
            (cache.max_long_anchors_per_continuation &&
             *cache.max_long_anchors_per_continuation != 0) ||
            cache.host_cache_budget_bytes || cache.host_cache_auto) {
            throw std::invalid_argument("disabled context cache accepts only root-only capacities");
        }
        cache.device_state_slots                = 0;
        cache.host_state_slots                  = 0;
        cache.host_kv_capacity_bytes            = 0;
        cache.max_private_continuations         = concurrency;
        cache.max_shared_prefixes               = 0;
        cache.max_long_anchors_per_continuation = 0;
        cache.max_cache_markers_per_request     = cache.max_cache_markers_per_request.value_or(4U);
        // Without a catalog no continuation is ever evicted or restored.
        cache.disk_kv_path.clear();
        cache.disk_kv_restore       = false;
        cache.disk_kv_directstorage = false;
        cache.rolling_retention            = false;
        cache.release_diverged_checkpoints = false;
        cache.thorough_admission_search    = false;
        cache.recency_eviction             = false;
        cache.value_aware_demote           = false;
        cache.kv_lease_growth              = false;
        cache.automatic_long_anchors       = false;
        cache.branch_anchors               = false;
        cache.endpoint_anchors             = false;
        cache.progress_anchor_tokens       = 0;
        return options;
    }

    // Checkpoint images grow with the request count up to kDefaultCheckpointImages.
    cache.device_state_slots =
        cache.device_state_slots.value_or(std::min(concurrency, kDefaultCheckpointImages)) +
        direct_grafts;
    const std::uint64_t default_private = 2ULL * concurrency;
    cache.max_private_continuations =
        cache.max_private_continuations.value_or(static_cast<std::uint32_t>(default_private));
    cache.max_shared_prefixes = cache.max_shared_prefixes.value_or(std::max(
        concurrency, static_cast<std::uint32_t>(kMaximumPreparedPromptCacheCandidatesPerRequest))) +
                                direct_grafts;
    cache.max_long_anchors_per_continuation =
        cache.max_long_anchors_per_continuation.value_or(cache.automatic_long_anchors ? 4U : 2U);
    cache.max_cache_markers_per_request     = cache.max_cache_markers_per_request.value_or(4U);
    // Endpoint and progress anchors are long anchors: without long-anchor capacity they have
    // nowhere to stay.
    if (*cache.max_long_anchors_per_continuation == 0) {
        cache.endpoint_anchors       = false;
        cache.progress_anchor_tokens = 0;
    }
    if (cache.progress_anchor_tokens != 0 &&
        cache.progress_anchor_tokens < kMinimumProgressAnchorTokens) {
        throw std::invalid_argument("context cache progress anchors need a stride of at least " +
                                    std::to_string(kMinimumProgressAnchorTokens) + " tokens");
    }

    if (*cache.max_private_continuations < concurrency) {
        throw std::invalid_argument(
            "context cache max_private_continuations must cover every active request");
    }
    const std::uint64_t total_device_state_slots =
        static_cast<std::uint64_t>(concurrency) + *cache.device_state_slots;
    if (total_device_state_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache Device state capacity exceeds uint32");
    }
    const std::uint64_t address_spaces =
        static_cast<std::uint64_t>(*cache.max_private_continuations) + *cache.max_shared_prefixes;
    if (address_spaces > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache address-space capacity exceeds uint32");
    }
    if (*cache.max_long_anchors_per_continuation != 0 &&
        *cache.max_private_continuations >
            std::numeric_limits<std::size_t>::max() / *cache.max_long_anchors_per_continuation) {
        throw std::overflow_error("context cache long-anchor capacity exceeds size_t");
    }
    return options;
}

ModelInstance::ModelInstance(std::unique_ptr<models::qwen3_5::Model> source,
                             const EngineOptions& options)
    : model(std::move(source)), parameters(*model),
      steering(load_engine_steering(options, model->config().text)),
      frontend(models::qwen3_5::make_frontend(
          model->resources(),
          {.chat_template_path       = options.chat_template_path,
           .architecture             = model->config().text.architecture,
           .vision_enabled           = options.enable_vision,
           .max_context              = options.max_context,
           .media_cache_bytes        = options.media_cache_bytes,
           .media_live_bytes         = options.media_live_bytes,
           .media_preprocess_threads = options.media_preprocess_threads,
           .vision_max_merged_tokens = options.vision_max_merged_tokens,
           .thinking_budget_message  = options.thinking_budget_message,
           .ngram_sources_enabled    = options.speculative.ngram_draft_tokens != 0,
           .ngram_archive_enabled    = options.speculative.ngram_archive_bytes != 0,
           .automatic_long_anchors =
               options.context_cache.automatic_long_anchors
                   ? options.context_cache.max_long_anchors_per_continuation.value_or(0U)
                   : 0U,
           .long_anchor_min_spacing_tokens = options.context_cache.long_anchor_min_spacing_tokens,
           .progress_anchor_tokens         = options.context_cache.progress_anchor_tokens,
           .grafts = models::qwen3_5::load_prompt_grafts(options.grafts, model->config().text),
           .steering = steering,
           .loop_cd  = model->config().text.loop && model->config().text.loop->passes > 1 &&
                      model->config().text.loop->cd_omega != 0})),
      capacity(options.max_context) {}

ModelInstance::~ModelInstance() = default;

void ModelInstance::inject_pinned_grafts() {
    for (const auto& graft : frontend.grafts()) {
        if (graft.kind != models::qwen3_5::GraftKind::PrefillKV) { program->inject_graft(graft); }
    }
}

namespace {

// Installs each rank's GPU route profile before any Op runs (see EngineOptions::device_profile).
// A device with no measured profile is calibrated once, in this process, before the weights claim
// its memory; the result goes to the profile file for the next start. The installed profile is the
// calibrated entry layered over the compiled table's (runtime/engine/device_profile.h).
void install_device_route_profile_on(const EngineOptions& options, int device) {
    if (options.device_profile == "off") {
        ops::install_device_route_profile(device, nullptr);
        return;
    }
    const bool calibrate = options.device_profile == "calibrate";
    if (!calibrate && options.device_profile != "auto") {
        throw std::invalid_argument("device_profile must be auto, off or calibrate");
    }
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    const std::string hardware_class = context_cost_hardware_class(props.name, props.major, props.minor);
    const int multiprocessors        = props.multiProcessorCount;
    const std::filesystem::path path = options.device_profile_path.empty()
                                           ? default_device_profile_path()
                                           : options.device_profile_path;
    const std::string& route_catalog =
        calibration::calibration_route_catalog_digest(ops::device_tier(device));
    std::optional<ops::DeviceRouteProfile> profile;
    if (!calibrate) {
        try {
            profile = find_device_route_profile(
                hardware_class, multiprocessors, path, route_catalog, [&](const std::string& line) {
                    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning, "%s",
                                       line.c_str());
                });
        } catch (const std::exception& error) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "device profile %s ignored: %s", path.string().c_str(),
                               error.what());
        }
    }
    if (!profile) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "calibrating routes for %s (%d SMs)", hardware_class.c_str(),
                           multiprocessors);
        int previous = 0;
        CUDA_CHECK(cudaGetDevice(&previous));
        CUDA_CHECK(cudaSetDevice(device));
        ops::install_device_route_profile(device, nullptr);
        calibration::CalibrationOptions calibration_options;
        DeviceProfileEntry entry = calibrated_device_profile_entry(
            calibration::calibrate_device_routes(calibration_options), route_catalog);
        CUDA_CHECK(cudaSetDevice(previous));
        entry.profile.hardware_class = hardware_class;
        try {
            entry = upsert_device_route_profile_atomic(path, entry);
        } catch (const std::exception& error) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "device profile not saved to %s: %s", path.string().c_str(),
                               error.what());
        }
        // Keys calibration does not measure (the unified/* switches of the other formats) keep
        // the compiled table's routes.
        const auto compiled = compiled_device_route_profile(hardware_class, multiprocessors);
        profile = compiled ? layer_device_route_profiles(entry.profile, *compiled) : entry.profile;
    }
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "device profile %s: %zu routed keys (%s)", hardware_class.c_str(),
                       profile->routes.size(), profile->origin.c_str());
    ops::install_device_route_profile(
        device, std::make_shared<const ops::DeviceRouteProfile>(std::move(*profile)));
}

} // namespace

void install_device_route_profile_for(const EngineOptions& options, const DeviceContext& device) {
    std::vector<int> installed;
    for (const int id : device.device_ids()) {
        if (std::find(installed.begin(), installed.end(), id) != installed.end()) { continue; }
        install_device_route_profile_on(options, id);
        installed.push_back(id);
    }
}

void check_expert_route_bias(const EngineOptions& options) {
    const float bias = options.hybrid_experts.route_bias;
    if (!(bias >= 0 && bias <= 1)) {
        throw std::invalid_argument("the expert route bias takes a finite value in 0..1");
    }
    if (bias == 0) { return; }
    if (options.expert_residency == ExpertResidency::Device) {
        throw std::invalid_argument("--expert-route-bias requires host or disk experts "
                                    "(--expert-residency host|disk)");
    }
    if (options.tensor_parallel) {
        throw std::invalid_argument("--expert-route-bias runs on one device: with "
                                    "--tensor-parallel each device would route by its own cache");
    }
}

bool ModelInstance::suspendable() const noexcept {
    return model->weights_suspendable() && program->device_state_suspendable();
}

std::uint64_t ModelInstance::releasable_device_bytes() const noexcept {
    return model->weight_backing_bytes() + program->device_state_backing_bytes();
}

std::uint64_t ModelInstance::weight_host_copy_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& arena : model->device_weight_arenas()) { bytes += arena.span.bytes; }
    return bytes;
}

namespace {

std::vector<DeviceSnapshot::Range>
weight_ranges(const std::vector<artifact::MaterializedArtifact::RankArena>& arenas) {
    std::vector<DeviceSnapshot::Range> out;
    for (const auto& arena : arenas) {
        out.push_back({arena.rank, arena.span.data, arena.span.bytes});
    }
    return out;
}

double seconds_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

} // namespace

ResidencyTransition ModelInstance::suspend(DeviceContext& device, DeviceSnapshot& state,
                                           DeviceSnapshot* weights) {
    if (!suspendable()) { throw std::logic_error("model instance is not suspendable"); }
    const auto start = Clock::now();
    ResidencyTransition out;
    const DeviceSnapshot::Stats state_stats = program->suspend_device_state(state);
    out.state_bytes                         = state_stats.bytes;
    out.state_seconds                       = state_stats.seconds;
    try {
        if (weights != nullptr) {
            const auto ranges                        = weight_ranges(model->device_weight_arenas());
            const DeviceSnapshot::Stats weight_stats = weights->capture(device, ranges);
            out.weight_bytes                         = weight_stats.bytes;
            out.weight_seconds                       = weight_stats.seconds;
        }
        model->release_device_weights();
    } catch (...) {
        // Put the Program back: its memory is free again and its state is in `state`.
        if (weights != nullptr) { weights->clear(); }
        (void)program->resume_device_state(state);
        throw;
    }
    out.seconds = seconds_between(start, Clock::now());
    return out;
}

ResidencyTransition ModelInstance::resume(DeviceContext& device, DeviceSnapshot& state,
                                          DeviceSnapshot* weights) {
    if (!suspendable()) { throw std::logic_error("model instance is not suspendable"); }
    const auto start = Clock::now();
    ResidencyTransition out;
    model->restore_device_weight_backing(device);
    try {
        if (weights != nullptr && !weights->empty()) {
            const DeviceSnapshot::Stats weight_stats = weights->restore(device);
            out.weight_bytes                         = weight_stats.bytes;
            out.weight_seconds                       = weight_stats.seconds;
        } else {
            const auto reload       = model->reload_device_weights(device);
            out.weight_bytes        = reload.h2d_bytes;
            out.weight_seconds      = reload.upload_seconds;
            out.artifact_read_bytes = reload.read_bytes;
        }
        const DeviceSnapshot::Stats state_stats = program->resume_device_state(state);
        out.state_bytes                         = state_stats.bytes;
        out.state_seconds                       = state_stats.seconds;
    } catch (...) {
        try {
            model->release_device_weights();
        } catch (...) {}
        throw;
    }
    if (weights != nullptr) { weights->clear(); }
    out.seconds = seconds_between(start, Clock::now());
    return out;
}

static ConstructedModel construct_model_impl(const EngineOptions& requested, DeviceContext& device,
                                             KvmemBudgetPlan* budget_plan) {
    validate_options(requested);
    install_device_route_profile_for(requested, device);
    std::shared_ptr<core::ResidentMemorySession> residency;
    if (requested.cuda_memory_policy == CudaMemoryPolicy::StrictVram) {
        constexpr std::size_t staging_and_control = 320ULL << 20;
        const std::size_t host_cache = requested.context_cache.host_cache_budget_bytes.value();
        if (host_cache > std::numeric_limits<std::size_t>::max() - staging_and_control) {
            throw std::overflow_error("strict Host pool capacity overflows size_t");
        }
        const std::size_t reserve =
            requested.kv_capacity.mode == KvCapacityMode::Automatic
                ? std::max(requested.cuda_vram_reserve_bytes,
                           requested.kv_capacity.automatic_headroom_bytes)
                : requested.cuda_vram_reserve_bytes;
        residency = std::make_shared<core::ResidentMemorySession>(core::ResidentMemoryConfig{
            .device = device.rank(0).device,
            .reserve_bytes = reserve,
            .host_pool_bytes = host_cache + staging_and_control,
            .probe_step_bytes = requested.cuda_memory_probe_step_bytes,
        });
        publish_diagnostic(requested.diagnostic_observer, DiagnosticLevel::Info,
                           "strict: fixed Host pool %.1f MiB, verified reserve %.1f MiB",
                           static_cast<double>(host_cache + staging_and_control) / 1048576.0,
                           static_cast<double>(reserve) / 1048576.0);
    }
    core::ResidentMemoryBinding resident_binding(residency);
    const auto start = Clock::now();
    // Every later stage of startup checks its options against the ones the model was loaded with, so
    // the stage split is decided once, here, and carried in the options from then on.
    EngineOptions options = requested;
    if (options.prefill_chunk == 0) {
        options.prefill_chunk = options.expert_residency == ExpertResidency::Device ? 1024 : 4096;
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    // Shared so a suspendable model can keep its files open and upload the weights again on resume.
    // A loop adapter overlay joins the artifact's directory: its components replace the
    // artifact's of the same names (artifact::Reader).
    std::vector<std::filesystem::path> overlays;
    if (!options.loop_depth.adapter.empty()) { overlays.push_back(options.loop_depth.adapter); }
    const auto retained_reader =
        std::make_shared<artifact::Reader>(options.artifact_path, overlays);
    const artifact::Reader& reader = *retained_reader;
    inspect.complete();
    // An automatic draft head is the artifact's optimized proposal head when it stores one: it
    // projects drafts onto a shortlist of the vocabulary instead of all of it.
    if (options.speculative.proposal_head == ProposalHead::Auto) {
        // DSpine's refinement reads the whole head's logits, so it never takes a shortlist.
        const bool stored = options.purpose == EnginePurpose::Generation &&
                            options.speculative.backend != SpeculativeBackend::None &&
                            options.speculative.backend != SpeculativeBackend::DSpine &&
                            reader.directory().component("text").proposal.has_value();
        options.speculative.proposal_head = stored ? ProposalHead::Optimized : ProposalHead::Full;
    }
    // Before the splits below, which size the head stage with the table where it will live. Only
    // a pool that takes all free memory puts the table's device memory to use: automatic KV
    // capacity with the hybrid prefix cache, whose pages no request holds are block cache, or
    // the device cache of host or disk experts, which takes what automatic KV leaves
    // (expert_admission.h). Any other automatic pool stops at --max-context per request. A draft
    // step gathers its token's row over the bus on its round's critical path (MTP with 3 drafts
    // decoded 0.15% to 0.39% slower), so drafting keeps the table on the device unless more than
    // kMaximumSpeculativeRows requests may run: rounds past that run without drafts, and their KV
    // takes the table's memory.
    if (options.embedding_residency == EmbeddingResidency::Auto) {
        const bool automatic_kv = options.kv_capacity.mode == KvCapacityMode::Automatic;
        const bool kv_fills_memory =
            automatic_kv &&
            ((options.context_cache.enabled &&
              options.context_cache.mode == ContextCacheMode::Hybrid) ||
             (options.expert_residency != ExpertResidency::Device &&
              options.expert_cache_bytes.value_or(1) != 0));
        const bool drafts = (options.speculative.backend != SpeculativeBackend::None ||
                             options.speculative.lookup_ngram != 0) &&
                            options.max_concurrency <= kMaximumSpeculativeRows;
        options.embedding_residency =
            kv_fills_memory && !drafts &&
                    models::qwen3_5::host_embedding_suits(reader, models::load_options(options))
                ? EmbeddingResidency::Host
                : EmbeddingResidency::Device;
    }
    // Without --tensor-split the first load takes default_tensor_split's shares. Only the loaded
    // model's planner knows what the Engine reserves on each device; a device left short of it
    // (or with room the estimate did not give it) loads the model again with the shares
    // refit_tensor_split moves, so a device gives up only what it lacks. A second refit corrects
    // what the first one sized from the artifact alone; there is no third.
    const bool automatic_split = options.tensor_parallel && options.tensor_split.empty();
    std::vector<double> split_speed;
    models::qwen3_5::StageSizing split_sizing;
    if (automatic_split) {
        const std::vector<std::size_t> free_now =
            free_bytes_by_rank(device, kernel_reserve(options));
        const std::vector<std::uint64_t> free_bytes(free_now.begin(), free_now.end());
        split_sizing = models::qwen3_5::StageSizing{
            .kv_storage = options.kv_cache,
            .state_slots =
                options.max_concurrency + options.context_cache.device_state_slots.value_or(0U) +
                models::stop_hold_slots(options.context_cache, options.max_concurrency),
            .kv_tokens         = std::uint64_t(options.kvmem.selected_tokens
                ? options.kvmem.device_tokens() : options.max_context) * options.max_concurrency,
            .minimum_kv_tokens = options.kvmem.selected_tokens
                ? static_cast<std::uint32_t>(options.kvmem.device_tokens()) : options.max_context,
            .automatic_kv      = options.kv_capacity.mode == KvCapacityMode::Automatic,
            .kv_headroom_bytes = options.kv_capacity.automatic_headroom_bytes,
            .layerwise_mtp_scratch = options.kvmem.recall_strategy == kvmem::RecallStrategy::Layerwise &&
                options.speculative.backend == SpeculativeBackend::Mtp,
            .memory_statistics = {
                .capacity = options.max_context,
                // Normalization already bounds B+R by the uint32 max_context.
                .window_tokens = options.kvmem.selected_tokens
                    ? static_cast<std::uint32_t>(options.kvmem.device_tokens()) : 0U,
                .prefill_chunk = options.prefill_chunk,
                .verify_window = std::max(options.speculative.draft_tokens,
                                           options.speculative.ngram_draft_tokens),
                .max_concurrency = options.max_concurrency,
                .query_max_tokens = options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise ? 0U :
                    (options.kvmem.query_max_tokens ? options.kvmem.query_max_tokens : options.max_context),
                .mean_query = options.kvmem.recall_strategy==kvmem::RecallStrategy::Legacy && options.kvmem.query_meanq_cosine,
                .layerwise_graph_capture = options.use_cuda_graph && options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise,
                .mean_block_tokens = options.kvmem.mean_key_block_tokens()}};
        const bool auxiliary_scratch = options.kvmem.recall_strategy == kvmem::RecallStrategy::Layerwise &&
            options.speculative.backend == SpeculativeBackend::Mtp;
        split_speed = rank_copy_bandwidth(device);
        options.tensor_split = auxiliary_scratch
            ? models::qwen3_5::default_layerwise_tensor_split(
                reader, models::load_options(options), split_sizing, free_bytes, split_speed)
            : models::qwen3_5::default_tensor_split(
                reader, models::load_options(options), split_sizing, free_bytes, split_speed);
    }
    if (options.devices.size() > 1 && options.stage_layers.empty() && !options.tensor_parallel) {
        const std::vector<std::size_t> free_now =
            free_bytes_by_rank(device, kernel_reserve(options));
        const std::vector<std::uint64_t> free_bytes(free_now.begin(), free_now.end());
        const models::qwen3_5::StageSizing sizing{
            .kv_storage = options.kv_cache,
            .state_slots =
                options.max_concurrency + options.context_cache.device_state_slots.value_or(0U) +
                models::stop_hold_slots(options.context_cache, options.max_concurrency),
            .automatic_kv      = options.kv_capacity.mode == KvCapacityMode::Automatic,
            .kv_headroom_bytes = options.kv_capacity.automatic_headroom_bytes,
            .memory_statistics = {
                .capacity = options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise?options.max_context:0U,
                .window_tokens = options.kvmem.selected_tokens
                    ? static_cast<std::uint32_t>(options.kvmem.device_tokens()) : 0U,
                .prefill_chunk = options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise?options.prefill_chunk:0U,
                .verify_window = options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise?
                    std::max(options.speculative.draft_tokens,options.speculative.ngram_draft_tokens):0U,
                .max_concurrency = options.max_concurrency,
                .query_max_tokens = 0U,
                .mean_query = false,
                .layerwise_graph_capture = options.use_cuda_graph && options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise,
                .mean_block_tokens = options.kvmem.mean_key_block_tokens()}};
        const bool auxiliary_scratch = options.kvmem.recall_strategy == kvmem::RecallStrategy::Layerwise &&
            options.speculative.backend == SpeculativeBackend::Mtp;
        options.stage_layers = auxiliary_scratch
            ? models::qwen3_5::default_layerwise_stage_layers(reader, models::load_options(options), sizing, free_bytes)
            : models::qwen3_5::default_stage_layers(reader, models::load_options(options), sizing, free_bytes);
    }
    core::set_wddm_evictable_budget(options.wddm_evictable_budget);
    const ContextCacheOptions requested_cache = options.context_cache;
    std::unique_ptr<ModelInstance> instance;
    std::optional<models::qwen3_5::SequencePlanner> planner;
    std::optional<StartupPhaseScope> planning;
    std::vector<std::size_t> free_by_rank;
    std::size_t overlay_window_bytes = 0;
    std::uint32_t graft_main_pages = 0;
    const auto planning_options = [&] {
        return artifact_scoped_disk_tier(
            options, instance->model->info().artifact_id,
            control_vectors_digest(instance->steering.get()),
            instance->model->dspine() != nullptr ? instance->model->dspine()->artifact_hex()
                                                 : std::string());
    };
    const auto plan_sequences = [&] {
        planner.emplace(models::qwen3_5::make_sequence_planner(
            instance->parameters, device, planning_options(), graft_main_pages));
    };
    for (int refits = 0;; ++refits) {
        StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
        auto plan = models::qwen3_5::plan_load(reader, models::load_options(options),
                                               options.artifact_path,
                                               models::qwen3_5::rank_tiers(device));
        binding.complete();
        auto model = models::qwen3_5::materialize_model(
            std::move(plan), device, &options.startup_observer,
            artifact::MaterializeOptions{
                .suspendable       = options.suspend.enabled,
                .retained_reader   = options.suspend.enabled ? retained_reader : nullptr,
                .files_after_bytes = options.hybrid_experts.host_bytes});
        device.synchronize();
        // An automatic Host budget is sized now that the weights are in place, from what the host
        // still has; the media caches grow after startup, so they are reserved too.
        options.context_cache = requested_cache;
        if (options.context_cache.host_cache_auto) {
            const std::uint64_t media_bytes =
                options.enable_vision
                    ? std::uint64_t(options.media_cache_bytes) + options.media_live_bytes
                    : 0U;
            options.context_cache = resolve_auto_host_cache_now(options.context_cache, media_bytes);
            // The checkpoint catalog sizes its Host pools from a nonzero budget; a host with no
            // memory to spare has none.
            if (options.context_cache.mode == ContextCacheMode::Legacy &&
                options.context_cache.host_cache_budget_bytes == 0U) {
                options.context_cache.host_cache_budget_bytes.reset();
                options.context_cache.host_state_slots       = 0;
                options.context_cache.host_kv_capacity_bytes = 0;
            }
        }
        if (residency && model->storage_stats().pinned_bytes != 0) {
            throw std::invalid_argument(
                "strict requires all selected weights resident on the device; "
                "the artifact materialized pinned Host weights");
        }
        const auto& draft_config = model->config().draft;
        const auto draft_ring = draft_config ? draft_config->sliding_window.value_or(0U) : 0U;
        const auto recent = options.kvmem.recall_strategy==kvmem::RecallStrategy::Layerwise
            ? options.kvmem.recent_tokens : dflash2_kvmem_recent_tokens(
            options.kvmem, options.speculative.backend, draft_ring, budget_plan == nullptr);
        if (recent != options.kvmem.recent_tokens) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                "KVMEM_DFLASH_RECENT requested=%u effective=%u ring=%u",
                options.kvmem.recent_tokens, recent, draft_ring);
            options.kvmem.recent_tokens = recent;
            options.kvmem.layerwise_recent_tokens = recent;
        }
        StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
        instance = std::make_unique<ModelInstance>(std::move(model), options);
        instance->residency = residency;
        if (residency) { residency->verify_working_set(false); }
        frontend.complete();
        // CudaGraphMode::Auto resolves before planning prices the graphs.
        options.cuda_graph_mode = resolved_cuda_graph_mode(
            resolve_cuda_graphs(options, !instance->model->expert_sources().layers.empty()));
        planning.emplace(options.startup_observer, StartupPhase::TargetFinalize);
        overlay_window_bytes =
            models::qwen3_5::prepare_vision_overlay(instance->parameters, device, options);
        // Each injected graft keeps its text KV pages for good; the pool grows by that many so a
        // request can still use all the capacity that was asked for.
        graft_main_pages = 0;
        for (const auto& graft : instance->frontend.grafts()) {
            if (graft.kind != models::qwen3_5::GraftKind::PrefillKV) {
                const auto page_tokens = static_cast<std::uint32_t>(kPagedKVPageSize);
                graft_main_pages += (graft.n_slots + page_tokens - 1U) / page_tokens;
            }
        }
        // The one-shot single-device budget search quotes its own candidates.
        // The validation seed is only needed to load the selected model.
        if (budget_plan) { break; }
        plan_sequences();
        free_by_rank = free_bytes_by_rank(device, kernel_reserve(options),
                                          options.wddm_evictable_budget,
                                          instance->model->storage_stats().device_capacity_bytes);
        if (!automatic_split || refits == 2) { break; }
        const auto& curve = planner->capacity_curve();
        const std::uint32_t context_pages =
            (split_sizing.minimum_kv_tokens + curve.main_page_tokens - 1U) / curve.main_page_tokens;
        const auto extra_free = std::span<const std::size_t>(free_by_rank).subspan(1);
        // Each spare carries its unit, so a list of them does not read as one number.
        const auto mib = [](std::span<const std::int64_t> bytes) {
            std::string out;
            for (std::size_t rank = 0; rank < bytes.size(); ++rank) {
                out += (rank == 0 ? "" : ", ") + std::to_string(bytes[rank] / (1LL << 20)) + " MiB";
            }
            return out;
        };
        const auto shares = [](std::span<const double> split) {
            std::string out;
            for (std::size_t rank = 0; rank < split.size(); ++rank) {
                char text[32];
                std::snprintf(text, sizeof(text), "%.3f", split[rank]);
                out += (rank == 0 ? "" : ",") + std::string(text);
            }
            return out;
        };
        // Shares move work between the devices, not off them: when together they lack even the
        // smallest reservation, no split starts, and the planner says so below.
        const std::vector<std::int64_t> least =
            kv_capacity_spare(options.kv_capacity, curve, 0, free_by_rank.front(), extra_free);
        if (std::accumulate(least.begin(), least.end(), std::int64_t{0}) < 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "tensor split: the devices keep %s beyond the smallest reservation "
                               "at shares %s; no split holds it",
                               mib(least).c_str(), shares(options.tensor_split).c_str());
            break;
        }
        const std::vector<std::int64_t> spare =
            kv_capacity_spare(options.kv_capacity, curve, context_pages * options.max_concurrency,
                              free_by_rank.front(), extra_free);
        auto refit = models::qwen3_5::refit_tensor_split(
            reader, models::load_options(options), split_sizing, spare, split_speed,
            options.artifact_path, models::qwen3_5::rank_tiers(device));
        if (!refit) {
            if (std::ranges::any_of(spare, [](std::int64_t bytes) { return bytes < 0; })) {
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                   "tensor split: the devices keep %s beyond the reservation at "
                                   "shares %s; no other split the weights allow does better",
                                   mib(spare).c_str(), shares(options.tensor_split).c_str());
            }
            break;
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "tensor split: the devices keep %s beyond the reservation at shares "
                           "%s; loading again with %s",
                           mib(spare).c_str(), shares(options.tensor_split).c_str(),
                           shares(*refit).c_str());
        // Free this load's device memory before the next one.
        planner.reset();
        planning->complete();
        planning.reset();
        instance.reset();
        device.synchronize();
        options.tensor_split = std::move(*refit);
    }
    // --max-concurrency auto: the most requests, up to the count asked for, whose recurrent states
    // and one --max-context KV window each fit beside the weights (with an explicit KV capacity,
    // whose windows it holds), the default hybrid snapshot slots yielding as they do to KV.
    if (options.max_concurrency_auto) {
        const auto extra_free = std::span<const std::size_t>(free_by_rank).subspan(1);
        const std::uint32_t page_tokens = planner->capacity_curve().main_page_tokens;
        const std::uint32_t context_pages =
            (options.max_context + page_tokens - 1U) / page_tokens;
        const std::uint64_t explicit_pages =
            options.kv_capacity.mode == KvCapacityMode::Explicit
                ? (std::uint64_t(options.kv_capacity.explicit_tokens) + page_tokens - 1U) /
                      page_tokens
                : std::numeric_limits<std::uint64_t>::max();
        const auto fits = [&](std::uint32_t concurrency) {
            if (std::uint64_t(concurrency) * context_pages > explicit_pages) { return false; }
            EngineOptions trial = options;
            adopt_concurrency(trial, concurrency);
            const auto trial_planner = models::qwen3_5::make_sequence_planner(
                instance->parameters, device,
                artifact_scoped_disk_tier(trial, instance->model->info().artifact_id,
                                          control_vectors_digest(instance->steering.get()),
                                          instance->model->dspine() != nullptr
                                              ? instance->model->dspine()->artifact_hex()
                                              : std::string()),
                graft_main_pages);
            const auto& curve = trial_planner.capacity_curve();
            std::vector<std::int64_t> spare =
                kv_capacity_spare(options.kv_capacity, curve, concurrency * context_pages,
                                  free_by_rank.front(), extra_free);
            if (curve.state_slots_automatic) {
                spare.front() += static_cast<std::int64_t>(
                    std::uint64_t(curve.state_slots - curve.minimum_state_slots) *
                    curve.bytes_per_state_slot);
            }
            return std::ranges::all_of(spare, [](std::int64_t bytes) { return bytes >= 0; });
        };
        std::uint32_t fitted = 1;
        std::uint32_t last   = options.max_concurrency;
        while (fitted < last) {
            const std::uint32_t middle = fitted + (last - fitted + 1U) / 2U;
            if (fits(middle)) {
                fitted = middle;
            } else {
                last = middle - 1U;
            }
        }
        const std::uint32_t asked = options.max_concurrency;
        adopt_concurrency(options, fitted);
        plan_sequences();
        // The default snapshot slots yield afterwards (resolve_capacity), and say so.
        const auto& curve = planner->capacity_curve();
        constexpr double kMiB = 1024.0 * 1024.0;
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "--max-concurrency auto: %u of %u requests fit in the %.1f MiB free after the "
            "weights, each with %.1f MiB of state and %.1f MiB of KV (%u tokens)",
            fitted, asked, static_cast<double>(free_by_rank.front()) / kMiB,
            static_cast<double>(curve.bytes_per_state_slot) / kMiB,
            static_cast<double>(std::uint64_t(context_pages) *
                                curve.bytes_per_additional_main_page_group) /
                kMiB,
            options.max_context);
    }
    const auto signature = models::qwen3_5::prefill_signature(*instance->model);
    auto context_cost    = resolve_context_machine_cost(
        {.hardware_class =
                context_cost_hardware_class(device.props.name, device.props.major, device.props.minor),
            .prefill_signature = signature},
        options.context_cost.preset_path);
    // Calibrate dense single-device execution uniformly, including MTP and DFlash2.
    // Expert streaming, grafts and suspend need separate qualification of
    // temporary Program ownership. Do not reopen production disk stores in a probe.
    const bool can_probe_graphs = options.use_cuda_graph && options.cuda_graph_allowance_bytes == 0 &&
        device.size() == 1 && options.lora_adapters.empty() && options.control_vectors.empty() &&
        instance->model->expert_sources().layers.empty() && options.grafts.empty() &&
        !options.suspend.enabled && options.kvmem.disk_bytes == 0 &&
        options.context_cache.disk_kv_path.empty();
    const auto calibrate_graphs = [&](const EngineOptions& probe_options) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "CUDA graph probe starting");
        const auto result = ninfer::detail::calibrate_graph_allowance([&] {
            return models::qwen3_5::measure_cuda_graph_bytes(
                instance->parameters, device, probe_options);
        });
        if (result.allowance) {
            if (result.second) {
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                    "CUDA graph probe first %.1f MiB, second %.1f MiB; planning allowance %.1f MiB",
                    static_cast<double>(*result.first) / 1048576.0,
                    static_cast<double>(*result.second) / 1048576.0,
                    static_cast<double>(*result.allowance) / 1048576.0);
            } else {
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                    "CUDA graph probe measured %.1f MiB; planning allowance %.1f MiB (second %s)",
                    static_cast<double>(*result.first) / 1048576.0,
                    static_cast<double>(*result.allowance) / 1048576.0,
                    *result.first > ninfer::detail::kGraphProbeFloor ? "unavailable" : "not needed");
            }
        } else {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "CUDA graph probe unavailable; retaining static allowance");
        }
        return result.allowance;
    };
    if (budget_plan) {
        auto budget_options = planning_options();
        const bool probe_budget = can_probe_graphs &&
            options.kvmem.recall_strategy == kvmem::RecallStrategy::Layerwise;
        const auto available_bytes = [&] {
            return free_bytes_by_rank(device, kernel_reserve(options), options.wddm_evictable_budget,
                instance->model->storage_stats().device_capacity_bytes).front();
        };
        const auto quote = [&](const EngineOptions& candidate) {
            const auto planner = models::qwen3_5::make_sequence_planner(
                instance->parameters, device, candidate, graft_main_pages);
            const auto pages = (candidate.kv_capacity.explicit_tokens + 63ULL) / 64 + graft_main_pages;
            return planner.capacity_curve().reservation_bytes(static_cast<std::uint32_t>(pages));
        };
        const auto maximum = budget_options.max_context - budget_options.kvmem.reserve_tokens;
        const auto available = available_bytes();
        if (probe_budget) {
            // Startup charges at least this allowance after a successful probe.
            // Bound the probe's physical window with a quote before allocating it.
            budget_options.cuda_graph_allowance_bytes = ninfer::detail::kGraphProbeFloor;
        }
        *budget_plan = maximum_memory_budget(budget_options, available, maximum, quote);
        if (probe_budget && budget_plan->available) {
            auto probe_options = budget_options;
            probe_options.kvmem.selected_tokens = budget_plan->budget;
            const auto tokens = probe_options.kvmem.device_tokens() * probe_options.max_concurrency;
            probe_options.kv_capacity = KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(tokens));
            const auto allowance = calibrate_graphs(probe_options);
            budget_options.cuda_graph_allowance_bytes = allowance.value_or(ninfer::detail::kGraphProbeFloor);
            *budget_plan = maximum_memory_budget(budget_options, std::min(available, available_bytes()), maximum,
                [&](const EngineOptions& candidate) {
                    const auto required = quote(candidate);
                    if (allowance) return required;
                    // With no measurement, cover both static and calibrated startup.
                    auto static_candidate = candidate;
                    static_candidate.cuda_graph_allowance_bytes = 0;
                    return std::max(required, quote(static_candidate));
                });
        }
        planning->complete();
        return {}; // Release the model and any temporary probe before returning the quote.
    }
    if (can_probe_graphs) {
        if (const auto allowance = calibrate_graphs(planning_options())) {
            options.cuda_graph_allowance_bytes = *allowance;
        }
    }
    plan_sequences();
    free_by_rank = free_bytes_by_rank(device, kernel_reserve(options), options.wddm_evictable_budget,
                                      instance->model->storage_stats().device_capacity_bytes);
    KvCapacityPolicy capacity_policy = options.kv_capacity;
    if (residency) {
        const auto memory = residency->stats();
        const std::size_t physical_upper_bound =
            memory.cuda_total_bytes > memory.device_allocated_bytes
                ? memory.cuda_total_bytes - memory.device_allocated_bytes : 0;
        if (capacity_policy.mode == KvCapacityMode::Automatic) {
            capacity_policy.automatic_headroom_bytes =
                std::max(capacity_policy.automatic_headroom_bytes,
                         options.cuda_vram_reserve_bytes);
            // Temporary probe blocks are released before constructing real contiguous arenas.
            // The probe returns held bytes, without subtracting the reserve a second time.
            free_by_rank.front() = residency->probe_available_bytes(physical_upper_bound);
            residency->verify_working_set(false);
        } else {
            // WDDM free is an estimate, not an allocation limit. This upper bound rejects only
            // impossible sizes; actual allocation and working-set verification decide admission.
            free_by_rank.front() = physical_upper_bound > options.cuda_vram_reserve_bytes
                ? physical_upper_bound - options.cuda_vram_reserve_bytes : 0;
        }
    }
    // A default count of hybrid snapshot slots that yields to the KV capacity is planned again
    // with that many fewer slots, and the capacity resolved on that plan; arena alignment may
    // leave it a little off the curve's estimate, so the smaller plan may yield further.
    const auto resolve_capacity = [&] {
        const auto extra_free = std::span<const std::size_t>(free_by_rank).subspan(1);
        if (options.cuda_memory_policy == CudaMemoryPolicy::Mixed) {
            return resolve_mixed_kv_capacity(capacity_policy, planner->capacity_curve(),
                                             options.max_context, options.max_concurrency,
                                             free_by_rank.front());
        }
        ContextCacheOptions& cache = options.context_cache;
        // The catalog's stop-string hold images give way to the capacity asked for.
        if (models::stop_hold_slots(cache, options.max_concurrency) != 0 &&
            !kv_capacity_fits(capacity_policy, planner->capacity_curve(), free_by_rank.front(),
                              extra_free)) {
            cache.stop_hold_images = false;
            plan_sequences();
            publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Info,
                "stop-string hold images dropped to fit the %s KV capacity: a turn that a stop "
                "string ends rounds after its match began resumes from the prompt",
                options.kv_capacity.mode == KvCapacityMode::Explicit ? "requested"
                                                                     : "--max-context window's");
        }
        const std::uint32_t from   = cache.device_state_slots.value_or(0U);
        const std::size_t per_slot = planner->capacity_curve().bytes_per_state_slot;
        for (;;) {
            KvCapacityResolution fitted = resolve_kv_capacity(
                capacity_policy, planner->capacity_curve(), free_by_rank.front(), extra_free);
            const std::uint32_t slots = cache.device_state_slots.value_or(0U);
            if (fitted.yielded_state_slots == 0) {
                if (slots != from) {
                    publish_diagnostic(
                        options.diagnostic_observer, DiagnosticLevel::Info,
                        "device snapshot slots %u -> %u to fit the %s KV capacity (%.1f MiB per "
                        "slot; --device-snapshot-slots sets them)",
                        from, slots,
                        options.kv_capacity.mode == KvCapacityMode::Explicit
                            ? "requested"
                            : "--max-context window's",
                        static_cast<double>(per_slot) / (1024.0 * 1024.0));
                }
                return fitted;
            }
            if (!cache.enabled || cache.mode != ContextCacheMode::Hybrid ||
                slots <= fitted.yielded_state_slots) {
                throw std::logic_error(
                    "only default hybrid device snapshot slots yield to the KV capacity");
            }
            cache.device_state_slots           = slots - fitted.yielded_state_slots;
            cache.hybrid.device_snapshot_slots = cache.device_state_slots;
            plan_sequences();
        }
    };
<<<<<<< HEAD
    // KV host tier: the pool continues past the device into pinned host memory. Free memory is
    // raised by the tier's host bytes less what each KV plane may keep of its host pages on the
    // device (two partial granules at most), so a plan of M pages keeps no more than the device
    // holds once its last kv_host_pages pages are host memory.
    std::uint32_t kv_host_pages  = 0;
    std::uint64_t kv_device_pages = 0;
    if (options.kv_host_tier.enabled()) {
        const auto shape              = planner->host_tier_shape();
        const auto& curve             = planner->capacity_curve();
        const std::size_t granularity = vmm::granularity(device.device);
        const std::uint64_t step      = curve.bytes_per_additional_main_page_group;
        if (shape.planes == 0 || granularity == 0 || step == 0 || step != shape.page_bytes) {
            throw std::invalid_argument(
                "--kv-host-mib needs one device with CUDA virtual memory management and no "
                "full-attention draft layers");
        }
        const std::uint64_t slack    = 2ULL * granularity * shape.planes;
        const std::uint64_t headroom = options.kv_capacity.mode == KvCapacityMode::Automatic
                                           ? options.kv_capacity.automatic_headroom_bytes
                                           : 0;
        const std::uint64_t fixed    = headroom + slack + curve.minimum_device_reservation_bytes;
        const std::uint64_t free     = free_by_rank.front();
        if (free <= fixed - std::min<std::uint64_t>(fixed, curve.minimum_main_page_groups * step)) {
            throw std::invalid_argument(
                "--kv-host-mib: the device lacks room for the Program beside its KV pages");
        }
        // Main pages the device holds beside the slack: what stays device memory.
        const std::int64_t device_pages =
            static_cast<std::int64_t>(curve.minimum_main_page_groups) +
            (free >= fixed ? static_cast<std::int64_t>((free - fixed) / step)
                           : -static_cast<std::int64_t>((fixed - free + step - 1) / step));
        const std::uint64_t context_pages =
            (std::uint64_t(options.max_context) + curve.main_page_tokens - 1U) /
            curve.main_page_tokens;
        std::uint64_t budget_pages = 0;
        if (options.kv_host_tier.automatic) {
            // Pinned host memory left once the hybrid cache's Host tier and the media caches
            // have theirs, less the headroom every pinned allocation keeps.
            const std::optional<std::uint64_t> available = available_host_memory_bytes();
            if (!available) {
                throw std::runtime_error(
                    "--kv-host-mib auto needs the host's available memory, which this platform "
                    "does not report; give the tier in MiB");
            }
            std::uint64_t taken = artifact::kPinnedHeadroomBytes +
                                  options.context_cache.host_cache_budget_bytes.value_or(0) +
                                  (options.enable_vision ? std::uint64_t(options.media_cache_bytes) +
                                                               options.media_live_bytes
                                                         : 0U);
            budget_pages = *available > taken ? (*available - taken) / step : 0;
        } else {
            budget_pages = options.kv_host_tier.bytes / step;
        }
        std::uint64_t target_pages =
            options.kv_capacity.mode == KvCapacityMode::Explicit
                ? (std::uint64_t(options.kv_capacity.explicit_tokens) + curve.main_page_tokens -
                   1U) / curve.main_page_tokens + curve.resident_main_pages
            : options.kv_host_tier.automatic
                ? context_pages * options.max_concurrency + curve.resident_main_pages
                : static_cast<std::uint64_t>(std::max<std::int64_t>(device_pages, 0)) +
                      budget_pages;
        target_pages = std::min<std::uint64_t>(target_pages, curve.maximum_main_page_groups);
        const std::uint64_t held = static_cast<std::uint64_t>(std::max<std::int64_t>(device_pages, 0));
        if (target_pages > held) {
            if (device_pages <= 0) {
                throw std::invalid_argument(
                    "--kv-host-mib: the device holds no KV page beside the Program");
            }
            const std::uint64_t host = std::min(target_pages - held, budget_pages);
            if (host > 0) {
                kv_host_pages   = static_cast<std::uint32_t>(host);
                kv_device_pages = held;
                free_by_rank.front() += host * step - slack;
            }
        }
        if (kv_host_pages == 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "KV host tier: the device holds the pool, no host pages");
        }
    }
    auto resolution = resolve_capacity();
    if (kv_host_pages != 0) {
        // The pages beyond what the device holds: fewer when the pool's maximum capped the plan.
        const std::uint64_t resolved = resolution.main_page_groups;
        kv_host_pages = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            kv_host_pages, resolved > kv_device_pages ? resolved - kv_device_pages : 0));
    }
=======
    auto resolution = [&] {
        try { return resolve_capacity(); }
        catch (const std::invalid_argument& error) {
            const std::string cause = error.what();
            if (device.size() != 1 || !options.kvmem.selected_tokens ||
                options.cuda_memory_policy != CudaMemoryPolicy::DriverDefault ||
                options.kv_capacity.mode != KvCapacityMode::Explicit ||
                cause.find("requested Engine runtime reservation requires ") != 0) { throw; }
            std::string report;
            try {
                const auto requested_pages = (options.kv_capacity.explicit_tokens + 63ULL) / 64 + graft_main_pages;
                report = memory_recovery_plan(planning_options(), free_by_rank.front(),
                    planner->capacity_curve().reservation_bytes(static_cast<std::uint32_t>(requested_pages)),
                    [&](const EngineOptions& candidate) {
                        const auto candidate_planner = models::qwen3_5::make_sequence_planner(
                            instance->parameters, device, candidate, graft_main_pages);
                        const auto& candidate_curve = candidate_planner.capacity_curve();
                        const auto pages = (candidate.kv_capacity.explicit_tokens + 63ULL) / 64 + graft_main_pages;
                        return candidate_curve.reservation_bytes(static_cast<std::uint32_t>(pages));
                    });
            } catch (const std::exception&) { throw std::invalid_argument(cause); }
            // Keep the report on the same terminal failure so old probe errors
            // and previous attempts cannot supply recommendations for this run.
            throw std::invalid_argument(cause + " | KVMEM_MEMORY_PLAN " + report);
        }
    }();
>>>>>>> b31807bcb3904bcdab6983ca9d15a71afe197795
    std::unique_ptr<models::qwen3_5::execution::NativeExpertRuntime> experts;
    if (!instance->model->expert_sources().layers.empty()) {
        // Price startup with the real allocations before the KV plan is finalized: the delivery
        // keeps free what the runtime reserves (expert_admission.h decides how much KV that is),
        // and automatic KV then resolves on what the cache left.
        std::vector<std::uint64_t> reserved{resolution.runtime_reservation_bytes};
        reserved.insert(reserved.end(), resolution.extra_rank_reservation_bytes.begin(),
                         resolution.extra_rank_reservation_bytes.end());
        const bool automatic_kv = options.kv_capacity.mode == KvCapacityMode::Automatic;
        const std::uint64_t headroom =
            automatic_kv ? options.kv_capacity.automatic_headroom_bytes : 0;
        const auto& expert_curve = planner->capacity_curve();
        reserved[0] = models::qwen3_5::native_expert_runtime_reservation(
            automatic_kv, options.expert_cache_bytes, reserved[0],
            expert_curve.minimum_device_reservation_bytes) + headroom;
        for (std::size_t rank = 1; rank < reserved.size(); ++rank) {
            reserved[rank] = models::qwen3_5::native_expert_runtime_reservation(
                automatic_kv, options.expert_cache_bytes, reserved[rank],
                expert_curve.extra_ranks[rank - 1].minimum_device_reservation_bytes) + headroom;
        }
        // The routing profile given, else the one recorded on this family's release.
        models::qwen3_5::execution::NativeExpertProfile profile;
        const auto widths = models::qwen3_5::execution::NativeExpertRuntime::widths(*instance->model);
        if (!options.hybrid_experts.routing_profile.empty()) {
            profile.counts = models::read_expert_profile(options.hybrid_experts.routing_profile,
                                                         instance->model->info().artifact_id, widths);
        } else {
            profile.counts = models::builtin_expert_profile("qwen3.5-moe", widths);
        }
        profile.record   = options.hybrid_experts.record_profile;
        profile.artifact = instance->model->info().artifact_id;
        experts          = std::make_unique<models::qwen3_5::execution::NativeExpertRuntime>(
            *instance->model, device, reserved, options.expert_cache_bytes, std::move(profile),
            models::qwen3_5::execution::NativeExpertCpu{options.hybrid_experts.dma_share,
                                                        options.hybrid_experts.cpu_threads},
            ExpertDiskReads{options.hybrid_experts.mirror, options.hybrid_experts.direct},
            options.cuda_graph_mode == CudaGraphMode::On);
        experts->set_route_bias(options.hybrid_experts.route_bias,
                                options.hybrid_experts.route_bias_prompts);
        if (const std::string cpu = experts->cpu_description(); !cpu.empty()) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "native experts: missing experts split between copies and %s (%s)",
                               cpu.c_str(), options.hybrid_experts.dma_share ? "fixed share"
                                                                             : "by measured speeds");
        }
        free_by_rank = free_bytes_by_rank(device, kernel_reserve(options),
                                          options.wddm_evictable_budget,
                                          instance->model->storage_stats().device_capacity_bytes);
        resolution = resolve_capacity();
    }
<<<<<<< HEAD
    auto sequence = std::move(*planner).finalize(resolution.main_page_groups, kv_host_pages);
    if (sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes ||
        sequence.kv_capacity() != resolution.resolved_tokens ||
        !std::ranges::equal(sequence.extra_rank_reservation_bytes(),
                            resolution.extra_rank_reservation_bytes)) {
        throw std::logic_error("resolved KV capacity does not match the finalized Program plan");
    }
    // The plan is the one authority for the resolved context-cache shape: its Host state slots,
    // Host KV bytes and long-anchor count may have been derived from the single host RAM budget.
    // Publishing that shape to the options the Engine keeps — and to the frontend grid built
    // before the plan existed — keeps the reported options, the ResourceManager and the Program
    // on the same capacity instead of a silently divergent default.
=======
    const auto& curve = planner->capacity_curve();
>>>>>>> b31807bcb3904bcdab6983ca9d15a71afe197795
    EngineOptions resolved = options;
    LoadSummary::PrefixCacheRestore restore;
    constexpr unsigned maximum_attempts = 8;
    for (unsigned attempt = 0; ; ++attempt) {
        auto planner = models::qwen3_5::make_sequence_planner(
            instance->parameters, device, planning_options(), graft_main_pages);
        auto sequence = std::move(planner).finalize(resolution.main_page_groups);
        if (sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes ||
            sequence.kv_capacity() != resolution.resolved_tokens ||
            !std::ranges::equal(sequence.extra_rank_reservation_bytes(),
                                resolution.extra_rank_reservation_bytes)) {
            throw std::logic_error("resolved KV capacity does not match the finalized Program plan");
        }
        resolved.context_cache = sequence.context_cache_options();
        if (!residency) {
            // Keep upstream's publication before startup graft preparation on the ordinary path.
            instance->frontend.publish_long_anchor_limit(
                resolved.context_cache.max_long_anchors_per_continuation.value_or(0));
        }
        if (attempt == 0) { planning->complete(); }
        StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
        const auto retry_capacity = [&](const std::runtime_error& error) {
            device.synchronize();
            instance->program.reset();
            if (!residency || capacity_policy.mode != KvCapacityMode::Automatic ||
                resolution.main_page_groups <= curve.minimum_main_page_groups ||
                attempt + 1 >= maximum_attempts) {
                throw core::VramCapacityError(
                    "strict could not admit max_context=" + std::to_string(options.max_context) +
                    " with the requested KV capacity and reserve; context was not reduced: " +
                    error.what());
            }
            // A poisoned CUDA context or displaced weight working set aborts recovery.
            residency->verify_working_set(false);
            const std::size_t stride = curve.bytes_per_additional_main_page_group;
            const std::size_t step_pages =
                1 + (options.cuda_memory_probe_step_bytes - 1) / stride;
            const std::size_t extra_pages =
                resolution.main_page_groups - curve.minimum_main_page_groups;
            const auto next_pages = attempt + 2 == maximum_attempts
                ? curve.minimum_main_page_groups
                : resolution.main_page_groups - static_cast<std::uint32_t>(
                      std::min(extra_pages, step_pages));
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "strict: candidate %u KV tokens failed (%s); retrying %u tokens "
                               "without reducing max_context %u",
                               resolution.resolved_tokens, error.what(),
                               curve.resolved_tokens(next_pages), options.max_context);
            const std::size_t next_budget = curve.reservation_bytes(next_pages) +
                                           capacity_policy.automatic_headroom_bytes;
            resolution = resolve_kv_capacity(capacity_policy, curve, next_budget);
            resolution.available_after_weights_bytes = free_by_rank.front();
            resolution.planned_slack_bytes = free_by_rank.front() -
                                             resolution.runtime_reservation_bytes;
        };
        try {
            instance->program = models::qwen3_5::create_program(
                instance->parameters, std::move(sequence), device, options.startup_observer, std::move(experts), instance->steering.get());
            if (const std::string routes = instance->program->tensor_parallel_routes(); !routes.empty()) {
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "%s", routes.c_str());
            }
            restore = {};
            if (resolved.context_cache.enabled &&
                resolved.context_cache.mode == ContextCacheMode::Hybrid) {
                instance->program->set_hybrid_cost(hybrid_cache_cost(context_cost.model));
                instance->program->set_hybrid_coalesce_wait_limit(
                    static_cast<double>(options.pending_timeout_ms) / 1000.0 / 2.0);
                const std::filesystem::path& file = resolved.context_cache.hybrid.persistent_file;
                if (!file.empty()) {
                    const auto loaded = instance->program->attach_hybrid_cache_file(
                        file, hybrid_cache_fingerprint(options, signature,
                            control_vectors_digest(instance->steering.get())), options.startup_observer);
                    restore = LoadSummary::PrefixCacheRestore{
                        .attempted = true, .restored = loaded.ok, .message = loaded.message,
                        .blocks = loaded.blocks, .snapshots = loaded.snapshots,
                        .bytes = loaded.bytes, .seconds = loaded.seconds,
                        .saved_blocks = loaded.saved_blocks,
                        .saved_snapshots = loaded.saved_snapshots,
                        .required_host_bytes = loaded.required_host_bytes,
                        .host_bytes = loaded.host_bytes,
                    };
                }
            }
            instance->inject_pinned_grafts();
            device.synchronize();
            if (residency) {
                // Include all KV backing and existing weights after Graph and Host cache setup.
                residency->verify_working_set(true);
                const auto memory = residency->stats();
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                   "strict: admitted %u KV tokens, %.1f MiB device allocations, "
                                   "Shared %.1f / baseline %.1f MiB, reserve %.1f MiB, %u retries",
                                   resolution.resolved_tokens,
                                   static_cast<double>(memory.device_allocated_bytes) / 1048576.0,
                                   static_cast<double>(memory.shared_bytes) / 1048576.0,
                                   static_cast<double>(memory.shared_baseline_bytes) / 1048576.0,
                                   static_cast<double>(memory.verified_reserve_bytes) / 1048576.0,
                                   attempt);
            }
            program.complete();
            break;
        } catch (const core::VramCapacityError& error) {
            retry_capacity(error);
        } catch (const CudaError& error) {
            if (!residency || error.status() != cudaErrorMemoryAllocation) { throw; }
            // Do not let a recoverable Graph allocation error leak through a later
            // kernel's cudaGetLastError. Any distinct pending execution fault is fatal.
            const auto pending = cudaGetLastError();
            if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) {
                CUDA_CHECK(pending);
            }
            retry_capacity(error);
        }
    }
    // Publish only the fully constructed and verified candidate's shape.
    if (residency) {
        instance->frontend.publish_long_anchor_limit(
            resolved.context_cache.max_long_anchors_per_continuation.value_or(0));
    }
    instance->kv_capacity_resolution = resolution;
    instance->kv_capacity_resolution.available_after_startup_bytes = current_free_device_bytes();
    const auto& stats = instance->model->storage_stats();
    if (const auto kvmem_mem = instance->program->memory_summary().kvmem;
        kvmem_mem.enabled && kvmem_mem.payload_page_bytes != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "KVMEM_HOST_CAPACITY budget_bytes=%llu page_bytes=%llu max_tokens=%u "
                           "max_context=%u full_context_bytes=%llu",
                           static_cast<unsigned long long>(kvmem_mem.retained_payload_budget_bytes),
                           static_cast<unsigned long long>(kvmem_mem.payload_page_bytes),
                           kvmem_mem.max_retained_tokens, resolved.max_context,
                           static_cast<unsigned long long>(kvmem_mem.full_context_payload_bytes));
        if (kvmem_mem.max_retained_tokens < resolved.max_context ||
            kvmem_mem.retained_payload_budget_bytes < kvmem_mem.full_context_payload_bytes) {
            constexpr std::uint64_t kMiB = 1ULL << 20;
            const auto budget_mib = kvmem_mem.retained_payload_budget_bytes / kMiB;
            const auto required_mib =
                (kvmem_mem.full_context_payload_bytes + kMiB - 1ULL) / kMiB;
            const bool token_shortfall = kvmem_mem.max_retained_tokens < resolved.max_context;
            publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Warning,
                token_shortfall
                    ? "KVMem retained payload budget (%llu MiB) holds at most %u tokens "
                      "(%llu B/64-token page), below max_context=%u (1 full session needs at least "
                      "%llu MiB); raise --kvmem-host-mib, enable --kvmem-disk-mib, or use a more "
                      "compact --kv-dtype"
                    : "KVMem retained payload budget (%llu MiB) holds %u tokens "
                      "(%llu B/64-token page), insufficient for full max_context=%u prefill "
                      "headroom (1 full session needs at least %llu MiB); raise --kvmem-host-mib, "
                      "enable --kvmem-disk-mib, or use a more compact --kv-dtype",
                static_cast<unsigned long long>(budget_mib), kvmem_mem.max_retained_tokens,
                static_cast<unsigned long long>(kvmem_mem.payload_page_bytes),
                resolved.max_context, static_cast<unsigned long long>(required_mib));
        }
    }
    if (stats.files_bytes > 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "host experts: %.0f MiB pinned, %.0f MiB read from the artifact's files%s",
                           double(stats.pinned_bytes) / 1048576, double(stats.files_bytes) / 1048576,
                           pinned_block_end_note(stats).c_str());
    }
    LoadSummary summary;
    summary.architecture = models::architecture_name(instance->model->config().text.architecture);
    summary.model_name   = instance->model->info().name;
    summary.prefill_signature = signature;
    summary.control_vectors_digest = control_vectors_digest(instance->steering.get());
    std::set<std::string> formats;
    for (const auto& weight : instance->model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    for (const auto& layer : instance->model->expert_sources().layers) {
        formats.emplace(artifact::format_name(layer.gate_up.format));
        formats.emplace(artifact::format_name(layer.down.format));
    }
    summary.weight_formats.assign(formats.begin(), formats.end());
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.pinned_weight_bytes  = stats.pinned_bytes;
    summary.overlay_window_bytes = overlay_window_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.context_cost         = std::move(context_cost.summary);
    summary.prefix_cache         = std::move(restore);
    summary.rope                 = runtime::resolve_rope_scaling(
                           options, instance->model->config().text.max_position_embeddings,
                           runtime::kQwen35RopeScaling)
                           .summary;

    // Static /v1/models metadata: the model identity and dimension facts come from the loaded
    // model; the parameters, weight bytes, and weights profile are pure functions of the
    // artifact's tensor inventory.
    const auto& text_config = instance->model->config().text;
    ModelMetadata metadata;
    metadata.model_id       = summary.model_name;
    metadata.vocab_size     = text_config.vocab_size;
    metadata.embedding_size = text_config.hidden_size;
    metadata.native_context = text_config.max_position_embeddings;
    std::uint64_t parameters   = 0;
    std::uint64_t weight_bytes = 0;
    std::set<std::string> tensor_formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (tensor == nullptr) { continue; } // Non-weight resources (tokenizer, templates).
        std::uint64_t elements = 1;
        for (const auto dimension : tensor->shape) { elements *= dimension; }
        parameters     += elements;
        weight_bytes   += tensor->bytes;
        tensor_formats.emplace(tensor->format);
    }
    metadata.parameters   = parameters;
    metadata.weight_bytes = weight_bytes;
    for (const auto& format : tensor_formats) {
        if (!metadata.weights_id.empty()) { metadata.weights_id += "+"; }
        metadata.weights_id += format;
    }
    return {std::move(instance), std::move(summary), std::move(metadata),
            std::move(context_cost.model), std::move(resolved)};
}

ConstructedModel construct_model(const EngineOptions& options, DeviceContext& device) {
    return construct_model_impl(options, device, nullptr);
}

KvmemBudgetPlan plan_model_budget(const EngineOptions& options, DeviceContext& device) {
    KvmemBudgetPlan result;
    (void)construct_model_impl(options, device, &result);
    return result;
}

} // namespace ninfer::runtime
