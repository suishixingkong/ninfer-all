#pragma once

#include "core/graph_branch.h"
#include "ops/kv_cache/re_rope.h"


#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"
#include "ninfer/ops/rope.h"
#include "models/qwen3_5/execution/memory_statistics.h"

namespace ninfer::ops { struct PromptPageLse; }

namespace ninfer::models::qwen3_5::execution {

struct CurrentLayerQueryIdentity {
    std::uint32_t model_layer = 0;
    std::uint32_t attention_layer = 0; // global full-attention ordinal
    std::size_t rank = 0;
};

struct CurrentLayerQueryFrame {
    CurrentLayerQueryIdentity identity;
    const Tensor& query; // normalized represented BF16, before RoPE
    const Tensor& key;
    const Tensor& positions;
    cudaStream_t producer_stream;
};

struct CurrentLayerQueryCompletion {
    CurrentLayerQueryIdentity identity;
    std::uint32_t evaluated_rows = 0;
    cudaStream_t producer_stream = nullptr;
};

struct CurrentLayerAttentionFrame {
    CurrentLayerQueryIdentity identity;
    const Tensor& query; // represented BF16 after this layer's original-position RoPE
    const Tensor& cache_positions;
    const Tensor& table_rows;
    cudaStream_t producer_stream;
    const ops::PromptPageLse* page_lse = nullptr;
};

// Borrowed from the owning Program for eager Query execution only. A captured
// graph does not call this host boundary on replay. The owner must bypass it.
// Rows are workspace views: consume/copy them with producer-stream ordering
// before returning, or enqueue a dependency that prevents RoPE overwriting them.
// No pointer retained here owns tensors, state, buffers or a device allocation.
struct CurrentLayerQueryBoundary {
    void* owner = nullptr;
    void (*projected)(void* owner, const CurrentLayerQueryFrame&) = nullptr;
    // Called after attention, residual and FFN ops are enqueued. The owner must
    // fence producer_stream before reporting device completion or publishing.
    void (*completed)(void* owner, const CurrentLayerQueryCompletion&) = nullptr;
    // Runs while this layer's post-RoPE Q/workspace remains alive, after native
    // KV append/attention. A read-only native mass capture must drain before
    // returning; publication still waits for whole-model accepted completion.
    void (*attended)(void* owner, const CurrentLayerAttentionFrame&) = nullptr;
    // Optional eager prefill scratch, owned by this request; never on graph replay.
    bool (*prepare_page_lse)(void*, const CurrentLayerAttentionFrame&, ops::PromptPageLse&) = nullptr;
};

// Explicit target Output batch observer. This is not a projected Query hook
// and never changes auxiliary drafting mode by its mere presence.
struct LayerwiseOutputBatchObserver {
    void* owner=nullptr;
    std::uint32_t physical_rows=0,batch_size=0;
    void (*attended)(void*,const CurrentLayerAttentionFrame&)=nullptr;
};

struct PreparedLayerQueryStorage {
    Tensor query, key, value, gate, residual;
    Tensor cache_positions, rope_positions;
};

// The Program owns every backing buffer and any tape copies. These views must
// remain valid through consumption; they never refer to a released arena scope.
class PreparedLayerQuery {
public:
    PreparedLayerQuery(CurrentLayerQueryIdentity identity, PreparedLayerQueryStorage storage)
        : identity_(identity), storage_(storage) {}
    PreparedLayerQuery(const PreparedLayerQuery&) = delete;
    PreparedLayerQuery& operator=(const PreparedLayerQuery&) = delete;
    const CurrentLayerQueryIdentity& identity() const noexcept { return identity_; }
    const PreparedLayerQueryStorage& storage() const noexcept { return storage_; }
    cudaStream_t producer_stream() const noexcept { return stream_; }
    bool projected() const noexcept { return state_ == State::Projected; }
    bool consumed() const noexcept { return state_ == State::Consumed; }
    bool failed() const noexcept { return state_ == State::Failed; }
private:
    friend class TextContext;
    enum class State { Empty, Projecting, Projected, Consuming, Consumed, Failed };
    CurrentLayerQueryIdentity identity_;
    PreparedLayerQueryStorage storage_;
    cudaStream_t stream_ = nullptr;
    State state_ = State::Empty;
};

// Reject before issuing layer work; never run a host callback during capture.
void require_current_layer_query_eager(cudaStream_t);
void require_current_layer_query_eager(const CurrentLayerQueryBoundary&, cudaStream_t);

// The represented normalized values and reductions used by text_qk_norm_rope,
// with rotation deferred until the owning Query selects this layer's history.
void text_qk_norm(const AttentionConfig& attention, float rms_norm_eps,
                 const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                 const Tensor& query, const Tensor& key, Tensor& normalized_query,
                 Tensor& normalized_key, cudaStream_t stream,
                 const MemoryStatisticsShard* statistics = nullptr, std::int32_t layer = 0);

[[nodiscard]] std::size_t
attention_projection_workspace_bytes(const AttentionParameters& parameters, std::int32_t first,
                                     std::int32_t last);
// `vector_input`: hidden's GGUF q8_1 vector activation in the form vector_input_form names for the
// projection (ops::rmsnorm_quantize or rmsnorm_hadamard wrote it), read where `basis` leaves hidden
// as it is.
void attention_projection(const Tensor& hidden, const AttentionParameters& parameters,
                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                          WorkspaceArena& workspace, cudaStream_t stream,
                          InputBasis basis = InputBasis::Primal,
                          const void* vector_input = nullptr,
                          GraphBranch* gate_branch = nullptr);

void text_rope(const Tensor& positions, const RopeConfig& config, const ops::RopeYarn& yarn,
               Tensor& query, cudaStream_t stream);
void text_rope(const Tensor& positions, const RopeConfig& config, const ops::RopeYarn& yarn,
               Tensor& query, Tensor& key, cudaStream_t stream);

// Normalize q and k and rotate them. Where the fused Op covers the geometry and the constants
// (theta 1e7, epsilon 1e-6) this is one graph node
// instead of three; everywhere else it is the three calls it replaces, which are the same
// arithmetic bit for bit. It chooses a schedule, not a result.
void text_qk_norm_rope(const Tensor& positions, const RopeConfig& rope,
                       const AttentionConfig& attention, float rms_norm_eps,
                       const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                       const Tensor& query, const Tensor& key, Tensor& normalized_query,
                       Tensor& normalized_key, const ops::RopeYarn& yarn, cudaStream_t stream,
                       const MemoryStatisticsShard* statistics = nullptr, std::int32_t layer = 0);
void text_qk_norm_rope(const Tensor& positions, const RopeConfig& rope,
                       const AttentionConfig& attention, float rms_norm_eps,
                       const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                       const Tensor& query, const Tensor& key, Tensor& normalized_query,
                       Tensor& normalized_key, const ops::RopeYarn& yarn, cudaStream_t stream,
                       const MemoryStatisticsShard* statistics, std::int32_t layer,
                       const CurrentLayerQueryBoundary* boundary, CurrentLayerQueryIdentity identity,
                       const ops::RawKeyWrite& raw_key = {});

} // namespace ninfer::models::qwen3_5::execution
