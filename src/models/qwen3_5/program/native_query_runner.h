#pragma once

#include "models/qwen3_5/program/context.h"
#include "kvmem/layerwise_request.hpp"
#include <filesystem>
#include <functional>
#include <memory>

namespace ninfer::models::qwen3_5::detail {

// Separate activation resources, never borrowed from the canonical KV account.
// Admission covers input + complete projection + output tapes simultaneously,
// and one bounded pinned transfer buffer. The selected tape tier is private to
// this execution; it cannot race another request's activation reservations.
struct NativeQueryActivationLimits {
    std::uint64_t device_bytes = 0;
    std::uint64_t host_bytes = 0;
    std::uint64_t disk_bytes = 0;
    std::filesystem::path disk_directory;
    std::uint64_t metadata_host_bytes = 128u<<20;
    // Public activation borrows its startup-planned stable slab. Focused
    // internal callers can instead supply a separately admitted device limit.
    DeviceSpan device_storage{};
    // Index r-1 is the startup-admitted slab of pipeline/tensor rank r.
    std::vector<DeviceSpan> extra_rank_storage;
    std::uint64_t staging_host_bytes = UINT64_MAX;
    // Optional upper bound on the internal Query projection/execution tile size
    // (0 uses the default decoupled tile cap <= prefill_chunk).
    std::uint32_t max_tile_tokens = 0;
};
std::uint64_t native_query_device_bound(const TextConfig&,std::uint32_t chunk);
std::uint64_t native_query_device_bound(const TextConfig&,std::uint32_t chunk,std::uint32_t rope_axes);
std::uint64_t native_query_mtp_device_bound(const TextConfig&,std::uint32_t chunk);
std::uint64_t native_query_mtp_device_bound(const TextConfig&,std::uint32_t chunk,std::uint32_t rope_axes);
std::uint64_t native_query_staging_bytes(const TextConfig&,std::uint32_t chunk);
std::uint64_t native_query_staging_bytes(const TextConfig&,std::uint32_t chunk,std::uint32_t rope_axes);
std::uint64_t native_query_tensor_staging_bytes(const TextConfig&,std::uint32_t chunk,
                                                std::uint32_t ranks);
std::uint64_t native_query_tensor_staging_bytes(const TextConfig&,std::uint32_t chunk,
                                                std::uint32_t ranks,std::uint32_t rope_axes);

struct NativeQueryPromptInput {
    // The RequestControl owns both objects for the whole execution. Complete
    // positions are required even when the current Query contains only text.
    const PreparedPromptData* prompt = nullptr;
    execution::VisionPrefillSession* vision = nullptr;
    bool retain_for_mtp = false;
};

struct NativeQueryRunnerBindings {
    std::uint32_t historical_tokens = 0;
    float attention_scale = 0;
    kvmem::LayerwiseQuerySelection::NativeScorer score;
    // The Program performs whole-page COW, then restores only this target
    // layer's native K/V/scale stripes. Return the real post-fence view. No
    // accepted frontier, session or checkpoint may be published by this hook.
    std::function<kvmem::ExecutionView(std::uint32_t, const kvmem::LayerWorkingSetPlan&)> restore;
    // Exact native FP32 token_sums, captured during this chunk's projection.
    // The span is chronological logical-page buckets, each containing the full
    // native KV width. Called only after attention/residual/FFN have fenced.
    // The selection's index must be a separately owned frozen mean prefix.
    std::function<void(std::uint32_t, std::uint64_t, std::uint32_t, std::span<const float>)> commit_mean;
    // Borrow the actual target final-normalized hidden chunk after its producer
    // fence. The final chunk also supplies completed target logits. The Program
    // may feed the existing MTP operation here using its independent auxiliary
    // map/positions; no target forward is repeated. These views must not escape
    // the callback. This execution fences again before yielding/reusing storage.
    std::function<void(std::uint64_t, const Tensor&, const Tensor*)> final_hidden;
    // Actual model-block residual after its mixer and FFN, before the next
    // block/final normalization. DFlash captures its configured target block
    // IDs from this seam, including GDN blocks. Borrowed storage cannot escape:
    // enqueue copies on producer_stream or finish their consumer before return.
    // The owning Program accounts any retained feature tapes separately.
    std::function<void(std::uint32_t, std::uint64_t, const Tensor&, cudaStream_t)> layer_output;
    // Optional eager all-target mass observer. It borrows post-RoPE Q only
    // inside native attention; no arena pointer survives its callback.
    const execution::CurrentLayerQueryBoundary* attention_boundary=nullptr;
};

enum class NativeQueryRunnerStage {
    Embedding, BeginLayer, Projection, Restore, Consumption, Gdn, FinalNorm, Complete, Aborted
};
struct NativeQueryRunnerStep {
    NativeQueryRunnerStage stage;
    std::uint32_t model_layer;
    std::uint64_t begin;
    std::uint32_t rows;
};

// Finite native Qwen3.5 execution, owned by Program. This initial execution
// owner uses original native positions (scalar text or complete three-axis
// prepared input) and an exactly restored, media-safe aligned prefix. It is not an advertised backend capability. The owning Program must
// supply complete immutable canonical history, a frozen Mean-K prefix and an
// exact native rollback checkpoint before constructing it.
//
// Each advance completes at most one native chunk (or one restore boundary),
// so no execution-workspace pointer survives a yield. The request transaction
// is not accepted here: the owner still completes auxiliary models, final
// Pressure and native publication, or drains and restores/invalidates on error.
// public_input must come from the same immutable owning PreparedPromptData for
// every advance; the Program validates that prompt/request identity. A matching
// extent alone does not prove token content or authorize a different prompt.
class NativeLayerwiseQueryExecution {
public:
    NativeLayerwiseQueryExecution(execution::PrefillContext&, kvmem::LayerwiseQueryRequest&,
        NativeQueryActivationLimits, NativeQueryRunnerBindings, std::int32_t rope_delta = 0);
    NativeLayerwiseQueryExecution(execution::PrefillContext&, kvmem::LayerwiseQueryRequest&,
        NativeQueryActivationLimits, NativeQueryRunnerBindings, std::int32_t rope_delta,
        NativeQueryPromptInput);
    ~NativeLayerwiseQueryExecution();
    NativeLayerwiseQueryExecution(const NativeLayerwiseQueryExecution&) = delete;
    NativeLayerwiseQueryExecution& operator=(const NativeLayerwiseQueryExecution&) = delete;
    NativeQueryRunnerStep advance(execution::PrefillContext&, std::span<const TokenId> public_input);
    NativeQueryRunnerStage stage() const noexcept;
    bool complete() const noexcept;
    bool input_ready() const noexcept;
    bool has_composed_input() const noexcept;
    bool composed_input_matches(const kvmem::LayerwiseQueryIdentity&,const PreparedPromptData&) const noexcept;
    std::uint32_t input_tile_rows(std::uint64_t begin) const;
    // Copies a bounded range from the sealed original composed embedding
    // source into stable rank-0 storage and fences that source consumption.
    // No original source is retained by the text-only execution.
    void copy_composed_embeddings(std::uint64_t begin,std::uint32_t rows,Tensor destination) const;
    Tensor composed_probe_embeddings(std::uint64_t begin,std::uint32_t rows) const;
    Tensor tail_hidden() const;
    Tensor logits() const;
    std::uint64_t activation_tape_peak_bytes() const noexcept;
    std::uint64_t staging_bytes() const noexcept;
    std::uint64_t device_bytes() const noexcept;
    bool disk_tapes() const noexcept;
    // Exclusive pre-forward scratch for the private target-only TP probe.
    // The Program must finish/rollback it before any target layer executes.
    // MM first seals its input-only Embedding phase; text can borrow directly.
    // These borrow already admitted rank-0 device/pinned storage; no second
    // transfer buffer or activation-account reservation is allocated.
    Tensor tensor_probe_query() const;
    std::span<std::byte> tensor_probe_staging() const;
    void abort() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::models::qwen3_5::detail
