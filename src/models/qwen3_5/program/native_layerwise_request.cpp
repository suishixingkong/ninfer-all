#include "models/qwen3_5/program/native_output_cohort.h"
#include "models/qwen3_5/program/native_feedback_workspace.h"
#include "models/qwen3_5/frontend/layerwise_query_policy.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/program/storage/layerwise_admission.h"
#include "models/qwen3_5/program/storage/layerwise_statistics_admission.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/program/storage/attention_feedback_mass.h"
#include "ninfer/ops/attention_page_mass.h"
#include "ninfer/ops/prompt_page_lse.h"
#include "kvmem/layerwise_import.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <limits>

namespace ninfer::models::qwen3_5::detail {
namespace {
bool same_options(const kvmem::LayerwisePrefillOptions& a,const kvmem::LayerwisePrefillOptions& b) {
    return a.block_tokens==b.block_tokens && a.select_tokens==b.select_tokens &&
        a.reserve_tokens==b.reserve_tokens && a.interval==b.interval && a.stride==b.stride && a.half_life==b.half_life && a.scorer==b.scorer;
}
bool same_options(const kvmem::LayerwiseOutputOptions& a,const kvmem::LayerwiseOutputOptions& b) {
    return a.scope==b.scope && a.interval==b.interval && a.decay==b.decay && a.commit_max_bytes==b.commit_max_bytes;
}
std::uint64_t checked_product(std::uint64_t a,std::uint64_t b) {
    if (b && a>UINT64_MAX/b) throw std::length_error("native layerwise feedback byte count overflows");return a*b;
}
std::uint64_t checked_sum(std::uint64_t a,std::uint64_t b) {
    if (b>UINT64_MAX-a) throw std::length_error("native layerwise feedback byte sum overflows");return a+b;
}
}

kvmem::LayerwisePrefillOptions native_layerwise_prefill_options(
    std::uint64_t selected_tokens,std::uint64_t reserve_tokens) {
    kvmem::LayerwisePrefillOptions options{64,selected_tokens,reserve_tokens};
    if (const char* mode=std::getenv("NINFER_LAYERWISE_PRESSURE_SCORER")) {
        if (std::strcmp(mode,"lift")==0) options.scorer=kvmem::LayerwisePrefillScorer::Lift;
        else if (std::strcmp(mode,"attention")!=0)
            throw std::invalid_argument("NINFER_LAYERWISE_PRESSURE_SCORER must be attention or lift");
    }
    if (options.scorer==kvmem::LayerwisePrefillScorer::Lift) options.half_life=32768.;
    if (const char* value=std::getenv("NINFER_LAYERWISE_PREFILL_HALF_LIFE")) {
        char* end=nullptr;const double half_life=std::strtod(value,&end);
        if (end==value || *end || !std::isfinite(half_life) || half_life<=0.)
            throw std::invalid_argument("NINFER_LAYERWISE_PREFILL_HALF_LIFE must be finite and positive");
        options.half_life=half_life;
    }
    return options;
}

// Insert after NativeRequest.cpp's checked_product/checked_sum anonymous namespace.
// Include the new private statistics header and storage/layerwise_admission.h.
std::uint64_t native_layerwise_mutable_metadata_bound(
    std::uint32_t logical_capacity,std::uint32_t compact_capacity,
    const kvmem::RawKvStore& statistics,std::uint32_t attention_layers,
    std::uint32_t existing_target_maps) {
    const auto& cfg=statistics.config();
    if (!logical_capacity || !compact_capacity || compact_capacity>logical_capacity ||
        !attention_layers || cfg.n_layer!=attention_layers || !cfg.n_embd_k ||
        (cfg.block_tokens!=64 && cfg.block_tokens!=32) || existing_target_maps>attention_layers)
        throw std::logic_error("native mutable statistics admission has inconsistent geometry");
    const auto blocks=(std::uint64_t(logical_capacity)+63)/64;
    const auto compact_blocks=(std::uint64_t(compact_capacity)+63)/64;
    const auto directories=checked_product(2*blocks,sizeof(kvmem::HostKvRecord)+
        sizeof(std::uint64_t)+sizeof(kvmem::KvMemBlock)+2*sizeof(std::uint64_t));
    const auto maps=checked_product(checked_sum(existing_target_maps,attention_layers),
        checked_sum(64,checked_product(2*compact_blocks,sizeof(std::uint32_t))));
    return checked_sum(checked_sum(sizeof(KvmemWindowState),statistics.capacity_bytes(logical_capacity)),
        checked_sum(directories,maps));
}

void prepare_native_layerwise_fresh_statistics_admission(
    NativeLayerwiseAdmission& admission,const KvmemWindowState* prospective,
    std::uint32_t logical_capacity,std::uint32_t compact_capacity,
    std::uint32_t attention_layers,std::uint32_t key_width,std::uint32_t mean_block_tokens) {
    const auto& account=admission.account();
    if (!account || !attention_layers || !key_width)
        throw std::logic_error("native fresh statistics admission lacks its Program account/geometry");
    if (prospective && prospective->statistics_metadata.account()) {
        // Its first activation already paid the complete mutable ceiling. A
        // restored map directory may be larger than the original empty one;
        // do not recalculate a different ceiling and charge the history twice.
        if (prospective->statistics_metadata.account()!=account ||
            (prospective->source_versions && prospective->source_versions!=account) ||
            admission.fresh_statistics_metadata.account() || admission.fresh_statistics_bound)
            throw std::logic_error("native existing statistics admission changed account or retained a duplicate ticket");
        return;
    }
    const auto maps=prospective?prospective->layer_views.target.size():0;
    if (maps>UINT32_MAX)
        throw std::logic_error("native fresh statistics has an invalid target map count");
    std::uint64_t bytes=0;
    const auto bound=[&](const kvmem::RawKvStore& statistics) {
        if (statistics.config().n_embd_k!=key_width || statistics.config().block_tokens!=mean_block_tokens)
            throw std::logic_error("native fresh statistics key width differs from its Program");
        return native_layerwise_mutable_metadata_bound(logical_capacity,compact_capacity,
            statistics,attention_layers,static_cast<std::uint32_t>(maps));
    };
    if (prospective && prospective->statistics) bytes=bound(*prospective->statistics);
    else {
        // Same exact mean-only config as prepare_memory_statistics; constructor
        // creates no blocks, canonical payload or Native/GPU allocation.
        kvmem::RawKvStore empty(kvmem::RawKvStoreConfig{
            .n_layer=attention_layers,.n_embd_k=key_width,.block_tokens=mean_block_tokens});
        bytes=bound(empty);
    }
    if (admission.fresh_statistics_metadata.account()) {
        if (admission.fresh_statistics_metadata.account()!=account ||
            admission.fresh_statistics_metadata.bytes()!=bytes || admission.fresh_statistics_bound!=bytes)
            throw std::logic_error("native fresh statistics Waiting ticket changed before publication");
        return;
    }
    if (admission.fresh_statistics_bound)
        throw std::logic_error("native fresh statistics Waiting ticket was already consumed");
    NativeSourceVersionCharge reserved;
    // Only the known finite-account refusal becomes an Overloaded admission.
    // Invalid geometry/bounds above remain invariant errors, never cold misses.
    try {reserved=account->reserve(bytes);}
    catch (const std::length_error&) {
        throw ContextCacheExhausted("native layerwise source metadata cannot admit its complete mutable history ceiling");
    }
    admission.fresh_statistics_metadata=std::move(reserved);
    admission.fresh_statistics_bound=bytes;
}

struct NativeLayerwiseRequest::Impl {
    ProgramImpl& p;SequenceState& sequence;RequestControl& request;
    const RequestControl::Prefill* input_owner;const PreparedPromptData* input;
    std::uint64_t request_id;NativeLayerwiseRequestOptions options;
    std::shared_ptr<NativeLayerwiseAdmission> admission;
    std::optional<KvmemQuerySpan> original_query;
    kvmem::LayerwiseWindowPlan window;
    const std::uint32_t prefill_turn_start;
    NativeSourceVersionCharge runtime_metadata,retained_feedback_credit;
    std::shared_ptr<NativeSourceVersionAccount> runtime_account;
    std::uint64_t runtime_budget=0,query_extra_bytes=0;
    bool query_extra_active=false,no_refresh_work=false;
    NativeQueryWorkIdentity no_refresh_identity{};
    std::unique_ptr<kvmem::LayerwisePrefillPressure> prefill;
    std::unique_ptr<kvmem::LayerwiseOutputPressure> output;
    execution::CurrentLayerQueryBoundary boundary;
    struct HeadShard {std::size_t rank;std::uint32_t first,count,model,ordinal;};
    std::vector<std::vector<HeadShard>> target_heads;
    std::uint64_t head_geometry_bytes=0;
    struct Capture {
        struct HeadTile {std::uint32_t physical=0,count=0,next_rank=0;};
        std::uint32_t begin=0,count=0,local_begin=0;
        bool query=false,output=false,no_refresh=false,split_prefill=false,deferred_output=false;
        std::optional<std::uint64_t> sampled_preview;
        std::array<std::uint32_t,64> consumed_preview{};
        std::size_t preview_size=0;
        std::uint32_t accepted_chunks=0;
        std::vector<std::uint32_t> rows,seen;
        std::vector<kvmem::LayerwisePrefillMass> layers;
        std::vector<HeadTile> head_tiles;
    };
    std::unique_ptr<NativeLayerwisePressure> pressure;
    std::optional<Capture> capture;
    std::optional<kvmem::MemoryStamp> credit;
    std::uint32_t credit_count=0;
    struct PhysicalGrant {
        NativeOutputPhysicalPlan plan;
        std::uint32_t logical_begin=0;
        NativeSourceVersionCharge metadata;
        bool control=false;
    };
    std::optional<PhysicalGrant> physical_grant;
    std::uint64_t graph_epoch=0;
    std::uint32_t graph_row=0;
    static bool flag(const char* name,bool default_value=false) {
        const char* value=std::getenv(name);
        return value ? std::strcmp(value,"1")==0 : default_value;
    }
    const bool batch_readback=flag("NINFER_BATCH_LAYER_FEEDBACK",true);
    const bool selective_readback=flag("NINFER_SELECT_LAYER_FEEDBACK",true);
    const bool trace_feedback=flag("NINFER_TIME_LAYER_FEEDBACK");
    const bool device_timing=flag("NINFER_CUDA_TIME_LAYER_FEEDBACK");
    const bool verify_feedback=flag("NINFER_HASH_LAYER_FEEDBACK");
    using FeedbackClock=std::chrono::steady_clock;
    static double milliseconds(FeedbackClock::time_point start) {
        return std::chrono::duration<double,std::milli>(FeedbackClock::now()-start).count();
    }
    struct FeedbackCounters {
        std::uint64_t bytes=0, tiles=0, waits=0, groups=0, verified=0, accepted=0, sampled=0;
        double submit_ms=0, wait_ms=0, reduce_ms=0, accept_ms=0, snapshot_ms=0;
        double kernel_ms=0,mass_copy_ms=0;
        std::uint64_t hash=14695981039346656037ULL;
        std::uint64_t candidate_hash=14695981039346656037ULL,snapshot_bytes=0,pinned_peak=0;
        std::uint64_t all_drafts=0,partial_drafts=0,no_drafts=0,control_bytes=0,graph_steps=0;
        std::uint32_t max_packed_row=0;
        double graph_body_ms=0;
    } counters;
    FeedbackClock::time_point graph_body_start;
    const bool verify_candidates=flag("NINFER_HASH_CANDIDATE_MASS");
    struct TimingEvents {
        cudaEvent_t begin=nullptr,kernel_done=nullptr,copy_done=nullptr;
        void initialize() {
            if (!begin) CUDA_CHECK(cudaEventCreate(&begin));
            if (!kernel_done) CUDA_CHECK(cudaEventCreate(&kernel_done));
            if (!copy_done) CUDA_CHECK(cudaEventCreate(&copy_done));
        }
        ~TimingEvents() {
            if (copy_done) (void)cudaEventDestroy(copy_done);
            if (kernel_done) (void)cudaEventDestroy(kernel_done);
            if (begin) (void)cudaEventDestroy(begin);
        }
    } events;
    // A graph cohort lends disjoint slices of the existing Program staging to
    // its owners. Device scratch is reused in stream order; each pinned slice
    // stays live until its owner's queued results have been consumed.
    struct Readback {
        std::size_t layer, columns, stride;
        std::uint32_t count, local_begin, table, sampled;
        const std::int32_t* actual;
        const float* mass;
        const std::int32_t* rows;
    };
    std::vector<Readback> readbacks;
    NativeSourceVersionCharge readback_metadata;
    std::size_t pinned_used=0;
    cudaStream_t readback_stream=nullptr;
    std::span<std::byte> graph_staging;
    std::span<std::byte> feedback_staging() const {
        if (graph_epoch) return graph_staging;
        return {static_cast<std::byte*>(p.memory_statistics_host->data()),p.memory_statistics_host->size()};
    }

    void prepare_sampled_preview(Capture& c) {
        // Graph collection follows DFlash verification and the egress fence,
        // while the original KV and row maps still belong to this capture.
        if (c.sampled_preview || !selective_readback || !graph_epoch || !c.deferred_output ||
            p.device.size()!=1 || !target_heads.empty() ||
            p.speculative_backend!=SpeculativeBackend::DFlash2 || !p.dflash_host_egress) return;
        const auto& egress=*p.dflash_host_egress;
        const auto count=egress.licensed_counts[graph_row];
        if (count<=0 || std::uint32_t(count)>c.count || c.count>64 ||
            egress.accepted_drafts[graph_row]!=count-1 || sequence.execution_frontier!=c.begin ||
            sequence.ledger.size()!=std::uint64_t(c.begin)+1 ||
            sequence.ledger_frontier!=sequence.ledger.size()) return;
        // Rawresolve consumes the previous anchor, then licensed output IDs.
        // Its last licensed token becomes the next anchor. Cancellation can
        // discard the entire capture, and a stop can shorten this prefix.
        c.preview_size=static_cast<std::size_t>(count);
        c.consumed_preview[0]=sequence.ledger.back();
        const auto stride=physical_grant->plan.physical_target_rows;
        std::copy_n(egress.licensed_tokens.begin()+graph_row*stride,count-1,c.consumed_preview.begin()+1);
        auto parser=*output;
        c.sampled_preview=parser.prepare(request_id,c.begin,
            {c.consumed_preview.begin(),c.consumed_preview.begin()+count});
    }

    void flush_readbacks() {
        if (readbacks.empty()) return;
        auto start=trace_feedback?FeedbackClock::now():FeedbackClock::time_point{};
        CUDA_CHECK(cudaStreamSynchronize(readback_stream));
        if (trace_feedback) {
            counters.wait_ms+=milliseconds(start);++counters.waits;++counters.groups;
            start=FeedbackClock::now();
        }
        for (const auto& item:readbacks) {
            if (item.actual[0]!=static_cast<std::int32_t>(item.table))
                throw std::logic_error("native feedback table ownership changed");
            auto& values=capture->layers.at(item.layer).masses;
            for (std::uint32_t j=0;j<item.count;++j) {
                if (item.actual[j+1]!=static_cast<std::int32_t>(item.local_begin+j))
                    throw std::logic_error("native feedback original/compact position mismatch");
            }
            for (std::uint32_t j=0;j<item.sampled;++j) {
                const auto row=item.rows[j];
                if (row<0 || std::uint32_t(row)>=item.count)
                    throw std::logic_error("native feedback sampled row is outside its current frame");
                for (std::size_t col=0;col<item.columns;++col) {
                    const auto value=item.mass[j*item.stride+col];
                    if (!std::isfinite(value) || value<0)
                        throw std::logic_error("native feedback contains invalid persistent-K mass");
                    values[std::size_t(row)*item.columns+col]=value;
                }
            }
        }
        if (trace_feedback) counters.reduce_ms+=milliseconds(start);
        readbacks.clear();pinned_used=0;
    }
    NativeLayerwiseOutputWork output_work;
    bool retired=false,failed=false,native_started=false;

    Impl(ProgramImpl& program,SequenceState& s,RequestControl& r,std::uint64_t id,
        kvmem::LayerwiseRequestEnvelope envelope,NativeLayerwiseRequestOptions opts,
        std::shared_ptr<NativeLayerwiseAdmission> admitted)
        :p(program),sequence(s),request(r),input_owner(r.prefill?&*r.prefill:nullptr),
         input(input_owner?&input_owner->prompt:nullptr),request_id(id),options(std::move(opts)),
         window(std::move(envelope),p.kvmem_window_tokens),prefill_turn_start(s.text_kv_valid),
         admission(std::move(admitted)) {
        owner();
        const auto& config=p.parameters.model.config().text;
        if (!id || !p.memory_statistics || !p.memory_statistics_host ||
            (p.device.size()>1 && !p.stage_runtime) ||
            !config.attention || config.attention->head_dim!=256 || r.branches ||
            p.hybrid_ ||
            (p.speculative_backend!=SpeculativeBackend::None && p.speculative_backend!=SpeculativeBackend::Mtp && p.speculative_backend!=SpeculativeBackend::DFlash2) ||
            (bool(p.backend_kv_pages)!=(p.speculative_backend==SpeculativeBackend::Mtp)) ||
            window.envelope().prompt_end!=input->token_ids.size() || window.envelope().prompt_end!=input_owner->prompt_tokens ||
            options.prefill.block_tokens!=64 || options.prefill.reserve_tokens<options.prefill.block_tokens ||
            options.prefill.select_tokens+options.prefill.reserve_tokens!=p.kvmem_window_tokens ||
            options.prefill.reserve_tokens!=window.envelope().generation_tokens || !options.feedback_host_bytes)
            throw std::logic_error("native layerwise request requires its complete eager native prompt/pipeline envelope");
        kvmem::validate_layerwise_mtp_history(p.kvmem_options.recall_strategy,
            p.speculative_backend==SpeculativeBackend::Mtp,p.kvmem_options.layerwise_mtp_history);
        if (!p.layerwise_source_account)
            p.layerwise_source_account=std::make_shared<NativeSourceVersionAccount>(options.query.source_versions_host_bytes);
        if (p.layerwise_source_account->limit()!=options.query.source_versions_host_bytes ||
            (sequence.window.source_versions && sequence.window.source_versions!=p.layerwise_source_account))
            throw std::logic_error("native history source-version account differs from its owning explicit resources");
        sequence.window.source_versions=p.layerwise_source_account;
        p.memory_checkpoint_pool->configure_metadata(p.layerwise_source_account);
        if (admission) {
            const auto query=window.envelope().query;
            if (admission->bound || admission->input_owner!=input ||
                admission->prompt_end!=input_owner->prompt_tokens ||
                admission->account()!=p.layerwise_source_account || admission->pool!=p.memory_checkpoint_pool ||
                admission->query_begin!=(query?query->begin:0) || admission->query_end!=(query?query->end:0))
                throw std::logic_error("native request differs from its exact Waiting input/resource owner");
            admission->bound=true;
        }
        if (!p.layerwise_feedback_account) p.layerwise_feedback_account=std::make_shared<NativeSourceVersionAccount>(options.feedback_host_bytes);
        if (p.layerwise_feedback_account->limit()!=options.feedback_host_bytes)
            throw std::logic_error("native feedback account differs from its Program's fixed metadata partition");
        if (p.layerwise_graph_feedback) {
            const auto transfers=checked_sum(options.query.activation.staging_host_bytes,
                options.query.transfer_staging_host_bytes);
            const auto fixed=p.layerwise_graph_feedback->staging_bytes();
            if (fixed>=p.kvmem_options.layerwise.staging_bytes ||
                transfers>p.kvmem_options.layerwise.staging_bytes-fixed)
                throw std::length_error("native request duplicated fixed graph control staging");
        }
        const auto entitlement=NativeLayerwiseRequest::feedback_plan(p,window.envelope(),options.prefill);
        // Protect one shared Query-only feedback supplement BEFORE reserving
        // this new owner's Active workspace. A later owner cannot steal an
        // existing owner's already admitted Query capacity.
        query_extra_bytes=entitlement.query_extra_bytes;runtime_budget=entitlement.workspace_bytes;
        const auto pool_bytes=checked_sum(query_extra_bytes,native_output_fixed_metadata_bytes);
        if (admission) {
            if (admission->feedback_workspace_bytes!=runtime_budget ||
                admission->feedback_query_extra_bytes!=query_extra_bytes ||
                admission->query_feedback_required!=pool_bytes || !admission->feedback_runtime_account ||
                admission->feedback_runtime_account->limit()!=checked_sum(runtime_budget,query_extra_bytes) ||
                admission->retained_feedback_credit.account()!=p.layerwise_source_account ||
                admission->retained_feedback_credit.bytes()!=entitlement.snapshot_bytes ||
                admission->query_feedback_growth.account()!=p.layerwise_feedback_account)
                throw std::logic_error("native feedback differs from its complete Waiting tickets");
            runtime_account=std::move(admission->feedback_runtime_account);
            retained_feedback_credit=std::move(admission->retained_feedback_credit);
        } else {
            if (pool_bytes>p.layerwise_query_feedback_pool.bytes()) {
                try {
                    if (p.layerwise_query_feedback_pool.account()) p.layerwise_query_feedback_pool.resize(pool_bytes);
                    else p.layerwise_query_feedback_pool=p.layerwise_feedback_account->reserve(pool_bytes);
                } catch (const std::length_error&) {throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                    "Program cannot reserve the complete shared Query feedback workspace");}
            }
            runtime_account=reserve_native_feedback_workspace(p.layerwise_feedback_account,runtime_budget,
                checked_sum(runtime_budget,query_extra_bytes));
            try {retained_feedback_credit=p.layerwise_source_account->reserve(entitlement.snapshot_bytes);}
            catch (const std::length_error&) {throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                "active request cannot reserve its retained accepted-feedback publication");}
        }
        runtime_metadata=runtime_account->reserve(0);reclaim_metadata();
        if (p.layerwise_graph_feedback && (batch_readback || selective_readback) && p.device.size()==1 &&
            p.speculative_backend==SpeculativeBackend::DFlash2) {
            const auto depth=std::min<std::size_t>(16,config.full_attention_layers);
            const auto bytes=depth*sizeof(Readback)+sizeof(Capture::consumed_preview)+128;
            readback_metadata=runtime_metadata.split(bytes);
            readbacks.reserve(depth);
            if (readbacks.capacity()!=depth) throw std::length_error("feedback queue exceeds its host allocation");
        }
        if (!sequence.window.statistics_metadata.account()) {
            const auto bytes=native_layerwise_mutable_metadata_bound(p.capacity,p.kvmem_window_tokens,
                *sequence.window.statistics,config.full_attention_layers,
                static_cast<std::uint32_t>(sequence.window.layer_views.target.size()));
            if (admission) {
                // Program/input/source identity is checked by the shared v2
                // constructor binding before this block. Consume the SAME
                // Waiting ticket; no second reserve or split is needed.
                if (admission->account()!=sequence.window.source_versions ||
                    admission->fresh_statistics_metadata.account()!=sequence.window.source_versions ||
                    admission->fresh_statistics_bound!=bytes ||
                    admission->fresh_statistics_metadata.bytes()!=bytes)
                    throw std::logic_error("native fresh statistics differs from its exact Waiting admission");
                sequence.window.statistics_metadata=std::move(admission->fresh_statistics_metadata);
                admission->fresh_statistics_bound=0;
            } else {
                // Preserve the existing lower-level constructor for direct
                // native fixtures. All public materialization passes admission.
                sequence.window.statistics_metadata=sequence.window.source_versions->reserve(bytes);
            }
        } else {
            if (sequence.window.statistics_metadata.account()!=sequence.window.source_versions ||
                (admission && (admission->account()!=sequence.window.source_versions ||
                    admission->fresh_statistics_metadata.account() || admission->fresh_statistics_bound)))
                throw std::logic_error("native funded statistics changed account or retained duplicate fresh admission");
        }
        const auto catalog=p.layerwise_catalog(sequence);std::vector<std::uint32_t> models;
        if (window.envelope().generation_tokens!=p.kvmem_options.reserve_tokens ||
            options.query.transfer_staging_host_bytes<catalog.descriptor().layout.record_bytes)
            throw std::logic_error("native request envelope/staging differs from its admitted physical window");
        for (const auto& layer:catalog.layers()) models.push_back(layer.model_layer);
        if (p.parameters.text.tensor_parallel()) {
            // The statistics layout is derived from native parameter shards.
            // It proves complete, disjoint global Q/K head coverage, including
            // ranks which own only recurrent/FFN work and no attention heads.
            head_geometry_bytes=checked_sum(checked_product(models.size()+1,64),
                checked_sum(checked_product(2*models.size(),sizeof(std::vector<HeadShard>)),
                    checked_product(checked_product(2*models.size(),p.device.size()),sizeof(HeadShard))));
            if (head_geometry_bytes>runtime_metadata.bytes())
                throw std::length_error("native tensor feedback head geometry exceeds its explicit host account");
            p.memory_statistics->validate_layout();
            if (p.memory_statistics->ranks.size()!=p.device.size() ||
                p.memory_statistics->query_width!=std::uint64_t(config.attention->num_attention_heads)*256)
                throw std::logic_error("native tensor feedback has no complete global head layout");
            target_heads.reserve(models.size());
            for (auto model:models) {
                const auto ordinal=config.compact_layer_indices.at(model);
                std::vector<HeadShard> heads;heads.reserve(p.device.size());
                std::uint32_t next=0;
                for (std::size_t rank=0;rank<p.device.size();++rank) {
                    const auto& shard=p.memory_statistics->ranks[rank];
                    if (!shard.key_sums.data || ordinal<shard.first_layer ||
                        std::uint64_t(ordinal)>=std::uint64_t(shard.first_layer)+shard.key_sums.ne[2]) continue;
                    if (shard.query_values.ne[0]<=0 || shard.query_values.ne[0]%256 || shard.query_offset%256)
                        throw std::logic_error("native tensor feedback head shard is not an exact native Q range");
                    const auto first=shard.query_offset/256;
                    const auto count=static_cast<std::uint32_t>(shard.query_values.ne[0]/256);
                    if (first!=next || count>config.attention->num_attention_heads-next)
                        throw std::logic_error("native tensor feedback ranks overlap or omit global heads");
                    heads.push_back({rank,first,count,model,ordinal});next+=count;
                }
                if (next!=config.attention->num_attention_heads || heads.empty() || heads.capacity()>2*p.device.size())
                    throw std::logic_error("native tensor feedback does not cover this model layer");
                target_heads.push_back(std::move(heads));
            }
            if (target_heads.capacity()>2*models.size())
                throw std::length_error("native tensor feedback head directory exceeds admission");
        }
        const auto initial_bytes=sizeof(NativeLayerwiseFeedbackSnapshot)+64+models.size()*
            (sizeof(kvmem::LayerwisePrefillState)+sizeof(kvmem::LayerwiseOutputState));
        const auto accepted_bytes=sequence.window.layer_views.feedback?sequence.window.layer_views.feedback->allocated_bytes():initial_bytes;
        const auto prompt_bytes=checked_product(input->token_ids.size(),sizeof(std::uint32_t));
        const auto available=runtime_metadata.bytes()-head_geometry_bytes;
        if (accepted_bytes>available/4 || prompt_bytes>available-4*accepted_bytes)
            throw std::length_error("native request feedback/parser admission exceeds its explicit host account");
        prefill=std::make_unique<kvmem::LayerwisePrefillPressure>(sequence.window.stamp.session,models,options.prefill);
        if (std::getenv("KVMEM_TRACE_LAYERWISE_SELECTION"))
            std::fprintf(stderr,"KVMEM_PREFILL_POLICY scorer=%s half_life=%.17g stride=%u block_tokens=%u\n",
                options.prefill.scorer==kvmem::LayerwisePrefillScorer::Lift?"lift":"attention",
                options.prefill.half_life,options.prefill.stride,options.prefill.block_tokens);
        const auto& tokenizer=p.parameters.model.resources().tokenizer;
        const std::array<std::string_view,5> names{"<tool_call>","</tool_call>","<think>","</think>","<|im_start|>"};
        if (!tokenizer) throw std::logic_error("native output policy requires its actual model tokenizer");
        for (std::size_t i=0;i<names.size();++i) {
            std::int32_t exact=-1;
            for (std::size_t id=0;id<tokenizer->vocab_size();++id) if (tokenizer->is_valid_token(static_cast<int>(id)) && tokenizer->decode_token_bytes(static_cast<int>(id))==names[i]) {
                if (exact>=0) throw std::logic_error("native output marker is ambiguous in its actual tokenizer");exact=static_cast<std::int32_t>(id);
            }
            if (exact<0 || (options.markers[i]>=0 && options.markers[i]!=exact))
                throw std::logic_error("native output marker differs from its exact model tokenizer");options.markers[i]=exact;
        }
        output=std::make_unique<kvmem::LayerwiseOutputPressure>(sequence.window.stamp.session,models,
            options.prefill,options.markers,options.output);
        if (const auto& saved=sequence.window.layer_views.feedback) {
            if (!same_options(saved->options,options.prefill) || bool(saved->output)!=bool(output) ||
                (output && (saved->markers!=options.markers || !same_options(saved->output_options,options.output))))
                throw std::logic_error("native accepted feedback belongs to a different policy configuration");
            prefill->restore(saved->prefill,sequence.text_kv_valid);
            if (output) {
                // A checkpoint can have been captured during the preceding
                // request's Prefill or accepted Output. Import begins a NEW
                // public action scope: reference action.restore clears N/mass
                // but preserves committed S/M. Finishing that old scope here
                // would incorrectly submit/decay its discarded pending mass.
                auto restored=*saved->output;restored.active=false;
                for (auto& layer:restored.layers) {layer.pending.clear();layer.samples=0;}
                output->restore(std::move(restored),sequence.text_kv_valid);
            }
        }
        if (sequence.window.layer_views.feedback)
            original_query=sequence.window.layer_views.feedback->original_query;
        if (const auto query=layerwise_original_query(*input)) original_query=query;
        // begin() parses the complete trusted prompt and resets this distinct
        // request's N before its first prefill; old accepted S remains available.
        if (output) output->begin(sequence.window.stamp,id,std::vector<std::uint32_t>(input->token_ids.begin(),input->token_ids.end()));
        if (ops::prefill_page_lse_reuse_enabled())
            boundary.prepare_page_lse=[](void* owner,const execution::CurrentLayerAttentionFrame& f,ops::PromptPageLse& dst) {
                return static_cast<Impl*>(owner)->prepare_page_lse(f,dst);
            };
        boundary.owner=this;boundary.attended=[](void* owner,const execution::CurrentLayerAttentionFrame& frame) {
            static_cast<Impl*>(owner)->attended(frame);
        };
        publish();
    }
    void owner() const {
        const bool input_live=input_owner && input && request.lifecycle==Lifecycle::Prefilling && request.prefill &&
            &*request.prefill==input_owner && &request.prefill->prompt==input;
        const bool detached=!input_owner && !input && (request.lifecycle==Lifecycle::Active || request.lifecycle==Lifecycle::Pending || request.lifecycle==Lifecycle::Finishable);
        if (retired || failed || (!input_live && !detached) || !sequence.window.stamp.valid ||
            sequence.lane>=p.max_concurrency || &p.requests[sequence.lane]!=&request)
            throw std::logic_error("native layerwise request lost its accepted input owner: live="+std::to_string(input_live)+
                " detached="+std::to_string(detached)+" retired="+std::to_string(retired)+" failed="+std::to_string(failed)+
                " valid="+std::to_string(sequence.window.stamp.valid)+" lifecycle="+std::to_string(static_cast<int>(request.lifecycle)));
    }
    kvmem::LayerwiseWindowState state() const {
        return {sequence.text_kv_valid,p.text_kv_addresses->committed_frontier(sequence.kv->text)};
    }
    std::uint32_t pressure_tail_blocks(const kvmem::LayerwiseMemoryCatalog& catalog,std::uint64_t budget) const {
        if (catalog.layers().empty() || budget<64) return 0;
        const std::size_t budget_blocks=static_cast<std::size_t>(budget/64);
        const std::size_t resident_blocks=catalog.snapshot(catalog.layers().front().model_layer).resident.size();
        const std::size_t excess_blocks=resident_blocks>budget_blocks?resident_blocks-budget_blocks:0;
        const std::uint64_t tail=std::max<std::uint64_t>(excess_blocks,options.recent_blocks);
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(tail,UINT32_MAX));
    }
    void reclaim_metadata() {
        const auto& account=runtime_account;
        const auto charged=account->charged_bytes();
        if (charged>runtime_budget) throw std::logic_error("feedback exceeded its active/shared-work entitlement");
        const auto free=runtime_budget-charged;
        runtime_metadata.resize(runtime_metadata.bytes()+free);
    }
    void bind_output_statistics_controls() {
        if (!p.memory_candidate_statistics ||
            p.memory_candidate_statistics->ranks.size()!=p.device.size() ||
            !p.memory_candidate_statistics->columns ||
            p.memory_candidate_statistics->columns>INT32_MAX)
            throw std::logic_error("native Output has no bounded candidate statistics layout");
        const auto& candidates=*p.memory_candidate_statistics;
        for (const auto& shard:candidates.ranks) {
            if (!shard.key_sums.data) continue;
            if (shard.block_tokens!=1 || shard.key_sums.ne[1]!=candidates.columns ||
                !shard.ranges.data || shard.ranges.dtype!=DType::I32 || shard.ranges.numel()!=4 ||
                !shard.candidate_origin.data || shard.candidate_origin.dtype!=DType::I32 ||
                shard.candidate_origin.numel()!=1)
                throw std::logic_error("native Output statistics controls differ from their candidate columns");
        }
        // Query and ordinary statistics deliberately borrow the same device
        // ranges. Output uses flattened candidate columns, not logical token
        // positions. Cover the allocated W*batch domain, including physical
        // verifier rows beyond its valid prefix; only Rawresolve accepts rows.
        // Program const backing never changes, including during per-owner
        // preparation in one cohort. A repeated equal-value CPU write would
        // still race another rank's pending H2D; this source has no such write.
        if (p.memory_candidate_ranges!=native_output_candidate_ranges(candidates.columns))
            throw std::logic_error("Output controls differ from their immutable Program source");
        for (std::size_t rank=0;rank<candidates.ranks.size();++rank) {
            const auto& shard=candidates.ranks[rank];
            if (!shard.key_sums.data) continue;
            DeviceBinding binding(p.device.rank(rank).device);
            const auto stream=p.device.stream_for_rank(rank);
            CUDA_CHECK(cudaMemcpyAsync(shard.ranges.data,p.memory_candidate_ranges.data(),
                sizeof(p.memory_candidate_ranges),cudaMemcpyHostToDevice,stream));
            CUDA_CHECK(cudaMemsetAsync(shard.candidate_origin.data,0,sizeof(std::int32_t),stream));
        }
    }
    void begin_query_workspace(bool no_refresh) {
        if (query_extra_active) throw std::logic_error("Query feedback workspace is already active");
        const NativeQueryWorkIdentity lease{sequence.lane,p.lane_epochs.at(sequence.lane),request_id};
        if (no_refresh && query_extra_bytes) {
            if (!p.layerwise_query_work.acquire(lease))
                throw kvmem::MemoryError(kvmem::MemoryErrorCode::Pending,"another owner holds Query feedback resources");
            no_refresh_work=true;no_refresh_identity=lease;
        }
        if (query_extra_bytes && (!p.layerwise_query_work.owns(lease) ||
            p.layerwise_query_feedback_pool.bytes()<checked_sum(query_extra_bytes,native_output_fixed_metadata_bytes)))
            throw std::logic_error("Query feedback has no complete Program work lease");
        runtime_budget=checked_sum(runtime_budget,query_extra_bytes);query_extra_active=true;reclaim_metadata();
    }
    void end_query_workspace() {
        if (!query_extra_active) return;
        if (!capture) reclaim_metadata();
        if (capture || runtime_metadata.bytes()<query_extra_bytes)
            throw std::logic_error("Query feedback release preceded private matrix retirement");
        runtime_metadata.shrink(runtime_metadata.bytes()-query_extra_bytes);
        runtime_budget-=query_extra_bytes;query_extra_active=false;
        if (no_refresh_work) {
            p.layerwise_query_work.release(no_refresh_identity);no_refresh_work=false;no_refresh_identity={};
        }
    }
    void close_physical_grant() {
        if (!physical_grant) return;
        const auto& grant=*physical_grant;
        if (sequence.text_kv_valid<grant.logical_begin ||
            sequence.text_kv_valid-grant.logical_begin>grant.plan.valid_rows)
            throw std::logic_error("native physical grant ended at an unrelated accepted history");
        // No cached proposal refers to these temporary K/V rows once native
        // Rawresolve has committed its real prefix and copied next draft IDs.
        // A new Query/checkpoint may see only accepted coverage and mappings.
        p.device.synchronize();
        const auto main_end=sequence.text_kv_valid-sequence.window.removed_tokens;
        if (p.text_kv_addresses->committed_frontier(sequence.kv->text)!=main_end)
            throw std::logic_error("native physical grant ended before Main raw resolution");
        p.text_kv_addresses->destructive_truncate(sequence.kv->text,main_end);
        if (p.speculative_backend==SpeculativeBackend::Mtp) {
            const auto removed=sequence.window.layer_views.has_auxiliary
                ?sequence.window.layer_views.auxiliary_removed_tokens:sequence.window.removed_tokens;
            if (!sequence.kv->backend || sequence.mtp_kv_valid<removed)
                throw std::logic_error("native physical grant lost its accepted auxiliary coverage");
            const auto end=sequence.mtp_kv_valid-removed;
            if (p.backend_kv_addresses->committed_frontier(*sequence.kv->backend)!=end)
                throw std::logic_error("native physical grant ended before auxiliary raw resolution");
            p.backend_kv_addresses->destructive_truncate(*sequence.kv->backend,end);
        }
        physical_grant.reset();
    }
    void publish() {
        reclaim_metadata();
        auto next=std::make_shared<NativeLayerwiseFeedbackSnapshot>();
        next->options=options.prefill;next->prefill=prefill->snapshot();next->output_options=options.output;next->markers=options.markers;next->original_query=original_query;
        if (output) next->output=output->snapshot();
        if (head_geometry_bytes>runtime_metadata.bytes() || next->allocated_bytes()>runtime_metadata.bytes()-head_geometry_bytes)
            throw std::length_error("native accepted feedback exceeds its explicit host account");
        next->metadata=runtime_metadata.split(next->allocated_bytes());
        sequence.window.layer_views.feedback=std::move(next);
    }
    void prepare(std::uint32_t begin,std::uint32_t count,std::uint32_t local,bool query,const std::vector<std::uint32_t>* output_tokens=nullptr,bool deferred_output=false) {
        owner();if (capture || !count || begin!=sequence.text_kv_valid ||
            (!output_tokens && !deferred_output && (!input_owner || begin>input_owner->prompt_tokens || count>input_owner->prompt_tokens-begin)))
            throw std::logic_error("native attention capture is outside its next complete accepted tile");
        reclaim_metadata();
        Capture next;next.begin=begin;next.count=count;next.local_begin=local;next.query=query;
        next.output=output_tokens!=nullptr || deferred_output;next.deferred_output=deferred_output;
        const auto accepted_bytes=sequence.window.layer_views.feedback?sequence.window.layer_views.feedback->allocated_bytes():sizeof(NativeLayerwiseFeedbackSnapshot)+64;
        if (accepted_bytes>runtime_metadata.bytes()/4)
            throw std::length_error("native retained feedback leaves no admitted private reducer space");
        auto prepared_output=output_tokens?std::make_unique<kvmem::LayerwiseOutputPressure>(*output):nullptr;
        // A fresh Query is the first public prefill, irrespective of causal
        // projection/consumption chunking. Only actual replay is excluded.
        if (output_tokens) {
            const auto mask=prepared_output->prepare(request_id,begin,*output_tokens);
            for (std::uint32_t i=0;i<count;++i) if (mask&(std::uint64_t(1)<<i)) next.rows.push_back(i);
        } else if (deferred_output) {
            for (std::uint32_t i=0;i<count;++i) next.rows.push_back(i);
        } else next.rows=prefill->rows(begin,count,local,false);
        const auto& maps=sequence.window.layer_views;
        const auto columns=(std::uint64_t(local)+count+63)/64;
        const auto matrices=checked_product(checked_product(next.rows.size(),columns),checked_product(maps.target.size(),sizeof(double)));
        const auto accepted=maps.feedback?maps.feedback->allocated_bytes():sizeof(NativeLayerwiseFeedbackSnapshot);
        // Runtime reducers, old immutable snapshot, private reducer copies and
        // the new snapshot coexist at acceptance. Include vector growth for
        // the next view and both pending/packet mass matrices before native work.
        const auto growth=checked_product(checked_product(columns,maps.target.size()),
            2*sizeof(kvmem::LayerwisePrefillValue)+4*sizeof(std::uint64_t));
        if (accepted>UINT64_MAX-growth) throw std::length_error("native feedback admission sum overflows");
        const auto reducers=checked_product(4,accepted+growth);
        const auto controls=checked_sum(checked_product(count+next.rows.size()*3,sizeof(std::int32_t)),
            options.prefill.scorer==kvmem::LayerwisePrefillScorer::Lift ?
                checked_product(next.rows.size(),kvmem::layerwise_lift_buckets*sizeof(std::uint32_t)) : 0);
        const bool tensor=!target_heads.empty();
        // The existing head accumulator owns dense GraphEdges for at most64
        // sampled rows during a rank callback. Account its complete transient
        // matrix, page IDs, row controls and one per-layer partial-head fence.
        std::uint64_t head_work=0;
        if (tensor) {
            head_work=checked_sum(checked_sum(head_geometry_bytes,128),checked_product(2*maps.target.size(),sizeof(Capture::HeadTile)));
            if (!next.rows.empty()) {
                const auto sampled=std::min<std::size_t>(64,next.rows.size());
                head_work=checked_sum(head_work,checked_product(2*sampled,
                    checked_sum(sizeof(kvmem::AcceptedAttentionRow)+64,checked_product(columns,sizeof(kvmem::GraphEdge)))));
                head_work=checked_sum(head_work,checked_sum(512,checked_product(2*columns,sizeof(std::uint32_t))));
                head_work=checked_sum(head_work,checked_product(count,2*sizeof(std::int32_t)));
                head_work=checked_sum(head_work,checked_product(2*next.rows.size(),4*sizeof(std::uint64_t)));
            }
        }
        if (head_work>runtime_metadata.bytes())
            throw std::length_error("native tensor feedback reducer exceeds its explicit host account");
        const auto available=runtime_metadata.bytes()-head_work;
        if (reducers>available || matrices>(available-reducers)/2 ||
            controls>available-reducers-2*matrices)
            throw std::length_error("native pending full-layer feedback exceeds its explicit host account");
        for (const auto& map:maps.target) {
            kvmem::LayerwisePrefillMass mass;mass.model_layer=map.model_layer;
            if (!query) {
                for (auto id:map.pages) mass.history.push_back(std::uint64_t(id)*64);
                for (auto id=begin/64;std::uint64_t(id)*64<std::uint64_t(begin)+count;++id)
                    if (mass.history.empty() || mass.history.back()!=std::uint64_t(id)*64) mass.history.push_back(std::uint64_t(id)*64);
                if (mass.history.size()!=columns) throw std::logic_error("native prefill physical extent differs from its layer map");
            }
            for (std::uint64_t i=0;i<columns;++i) mass.starts.push_back(i*64);
            mass.masses.resize(std::size_t(next.rows.size())*columns);
            next.layers.push_back(std::move(mass));next.seen.push_back(0);
        }
        if (tensor) {
            if (target_heads.size()!=next.layers.size()) throw std::logic_error("native tensor feedback target directory changed");
            for (std::size_t i=0;i<next.layers.size();++i)
                if (target_heads[i].front().model!=next.layers[i].model_layer)
                    throw std::logic_error("native tensor feedback target model order changed");
            next.head_tiles.resize(next.layers.size());
        }
        capture=std::move(next);if (prepared_output) output=std::move(prepared_output);
    }
    void restored(std::uint32_t model,const kvmem::ExecutionView& view) {
        if (!capture || !capture->query || view.visible_tokens!=capture->local_begin || view.stamp.frontier!=capture->begin)
            throw std::logic_error("native Query feedback restored a different historical extent");
        auto found=std::find_if(capture->layers.begin(),capture->layers.end(),[&](const auto& l){return l.model_layer==model;});
        if (found==capture->layers.end() || !found->history.empty()) throw std::logic_error("native Query feedback restored a foreign or repeated layer");
        for (const auto& item:view.blocks) found->history.push_back(item.block.original_start);
        for (auto id=capture->begin/64;std::uint64_t(id)*64<std::uint64_t(capture->begin)+capture->count;++id)
            found->history.push_back(std::uint64_t(id)*64);
        if (found->history.size()!=found->starts.size()) throw std::logic_error("native Query feedback lost restored layer identity");
    }
    bool prepare_page_lse(const execution::CurrentLayerAttentionFrame& frame,ops::PromptPageLse& dst) {
        if (!capture || capture->query || capture->output || graph_epoch || !target_heads.empty() ||
            p.device.size()!=1 || frame.identity.rank!=0 || frame.query.ne[2]<=64) return false;
        const auto& c=*capture;
        const auto l=std::find_if(c.layers.begin(),c.layers.end(),[&](const auto& x){return x.model_layer==frame.identity.model_layer;});
        if (l==c.layers.end()) return false;
        const auto seen=c.seen.at(l-c.layers.begin());
        const auto end=std::uint64_t(seen)+frame.query.ne[2];
        if (end>c.count) return false;
        const auto lo=std::lower_bound(c.rows.begin(),c.rows.end(),seen);
        const auto hi=std::lower_bound(lo,c.rows.end(),end);
        const auto& shard=p.memory_statistics->ranks.at(0);
        const auto samples=hi-lo;
        if (!samples || samples>shard.attention_scratch.ne[2]) return false;
        const auto n=static_cast<std::int32_t>(samples);
        dst.scratch=shard.attention_scratch.slice(2,0,n);
        dst.device_rows=shard.attention_rows.slice(0,0,n);
        dst.rows={lo,hi};
        dst.row_offset=seen;
        return true;
    }
    bool reported_page_reuse=false;
    void attended(const execution::CurrentLayerAttentionFrame& frame) {
        owner();const bool tensor=!target_heads.empty();
        if (!capture || frame.identity.model_layer>=p.parameters.text.layers.size() ||
            (!tensor && frame.identity.rank!=p.parameters.text.layers[frame.identity.model_layer].rank))
            throw std::logic_error("native feedback has no current owning-rank whole-model capture");
        native_started=true;
        auto& c=*capture;
        if (trace_feedback && graph_epoch && std::none_of(c.seen.begin(),c.seen.end(),[](auto n){return n!=0;}))
            graph_body_start=FeedbackClock::now();
        const auto found=std::find_if(c.layers.begin(),c.layers.end(),[&](const auto& l){return l.model_layer==frame.identity.model_layer;});
        if (found==c.layers.end() || found->history.size()!=found->starts.size() ||
            p.parameters.model.config().text.compact_layer_indices.at(frame.identity.model_layer)!=frame.identity.attention_layer)
            throw std::logic_error("native feedback layer map or full-attention ordinal is not restored");
        const auto index=std::size_t(found-c.layers.begin());auto& seen=c.seen[index];
        const HeadShard* head=nullptr;Capture::HeadTile* tile=nullptr;
        if (tensor) {
            auto& progress=c.head_tiles.at(index);const auto& shards=target_heads.at(index);
            if (progress.next_rank>=shards.size() || shards[progress.next_rank].rank!=frame.identity.rank)
                throw std::logic_error("native tensor feedback repeated, omitted or reordered a head shard");
            head=&shards[progress.next_rank];tile=&progress;
            const auto& actual=p.memory_statistics->ranks.at(frame.identity.rank);
            if (head->model!=frame.identity.model_layer || head->ordinal!=frame.identity.attention_layer ||
                actual.query_offset!=head->first*256 || actual.query_values.ne[0]!=head->count*256 ||
                frame.identity.attention_layer<actual.first_layer ||
                std::uint64_t(frame.identity.attention_layer)>=std::uint64_t(actual.first_layer)+actual.key_sums.ne[2])
                throw std::logic_error("native tensor feedback head geometry changed after admission");
        }
        const auto physical_count=static_cast<std::uint32_t>(frame.query.ne[2]);
        if (physical_grant && physical_count!=physical_grant->plan.physical_target_rows)
            throw std::logic_error("native verifier differs from its admitted physical target width");
        const bool padded_output=c.output && seen==0 && physical_count<=64 && physical_count>=c.count;
        const auto count=padded_output?c.count:physical_count;
        if (!count || count>c.count-seen || frame.query.ne[0]!=256 ||
            frame.query.ne[1]!=(head?head->count:p.parameters.model.config().text.attention->num_attention_heads) ||
            frame.cache_positions.dtype!=DType::I32 || frame.cache_positions.ne[0]!=physical_count || frame.table_rows.dtype!=DType::I32 || frame.table_rows.numel()!=1)
            throw std::logic_error("native feedback current Q/position geometry changed");
        if (tile) {
            if (!tile->next_rank) {tile->physical=physical_count;tile->count=count;}
            else if (tile->physical!=physical_count || tile->count!=count)
                throw std::logic_error("native tensor feedback ranks attended different row extents");
        }
        if (c.output && (!tile || !tile->next_rank)) {output_work.physical_attention_rows+=physical_count;output_work.valid_attention_rows+=count;}
        auto& shard=p.memory_statistics->ranks.at(frame.identity.rank);const auto columns=found->history.size();
        if (columns>std::size_t(shard.attention_output.ne[0])) throw std::length_error("native feedback exceeds admitted mass workspace");
        execution::require_current_layer_query_eager(frame.producer_stream);
        const auto table=p.text_kv_addresses->bound_row(sequence.kv->text);
        prepare_sampled_preview(c);
        std::vector<std::int32_t> selected,positions;std::vector<std::size_t> destinations;
        for (std::size_t i=0;i<c.rows.size();++i) if (c.rows[i]>=seen && c.rows[i]<seen+count) {
            if (c.sampled_preview && !(*c.sampled_preview & (std::uint64_t(1)<<c.rows[i]))) continue;
            selected.push_back(static_cast<std::int32_t>(c.rows[i]-seen));positions.push_back(static_cast<std::int32_t>(c.local_begin+c.rows[i]));destinations.push_back(i);
        }
        const auto* reused=frame.page_lse;
        if (reused && (reused->row_offset!=seen || reused->rows.size()!=selected.size() ||
                       reused->scratch.data!=shard.attention_scratch.data ||
                       !std::equal(reused->rows.begin(),reused->rows.end(),selected.begin(),
                           [seen](auto row,auto relative){return row==seen+std::uint32_t(relative);})))
            throw std::logic_error("prefill page capture changed its sample ownership");
        DeviceBinding binding(p.device.rank(frame.identity.rank).device);
        const auto staging=feedback_staging();
        try {
            // Keep native control validation even when this layer has no sampled mass.
            if (c.sampled_preview && selected.empty()) {
                const auto control_bytes=(std::size_t(count)+1)*sizeof(std::int32_t);
                const auto capacity=staging.size();
                if (control_bytes>capacity) throw std::length_error("feedback control exceeds pinned storage");
                if (control_bytes>capacity-pinned_used || readbacks.size()==readbacks.capacity() ||
                    (!readbacks.empty() && readback_stream!=frame.producer_stream))
                    flush_readbacks();
                auto* controls=reinterpret_cast<std::int32_t*>(
                    staging.data()+pinned_used);
                readback_stream=frame.producer_stream;
                readbacks.push_back({index,0,0,count,c.local_begin+seen,static_cast<std::uint32_t>(table),0,controls,nullptr,nullptr});
                pinned_used+=control_bytes;
                if (trace_feedback) {
                    counters.pinned_peak=std::max<std::uint64_t>(counters.pinned_peak,pinned_used);
                    counters.control_bytes+=control_bytes;
                }
                CUDA_CHECK(cudaMemcpyAsync(controls,frame.table_rows.data,sizeof(*controls),cudaMemcpyDeviceToHost,readback_stream));
                CUDA_CHECK(cudaMemcpyAsync(controls+1,frame.cache_positions.data,control_bytes-sizeof(*controls),cudaMemcpyDeviceToHost,readback_stream));
            }
            for (std::size_t first=0;first<selected.size();first+=64) {
                const auto n=static_cast<std::int32_t>(std::min<std::size_t>(64,selected.size()-first));
                auto rows=shard.attention_rows.slice(0,0,n),ends=shard.attention_positions.slice(0,0,n);
                auto scratch=reused?reused->scratch.slice(2,static_cast<std::int32_t>(first),n):
                    shard.attention_scratch.slice(2,0,n);
                auto norms=shard.attention_norms.slice(2,0,n),mass=shard.attention_output.slice(1,0,n);
                const auto bytes=mass.bytes();if (bytes>staging.size()) throw std::length_error("native feedback readback exceeds pinned account");
                auto timer=trace_feedback && c.output?FeedbackClock::now():FeedbackClock::time_point{};
                if (trace_feedback && c.output) { ++counters.tiles;counters.bytes+=bytes; }
                const std::size_t control_bytes=(2*std::size_t(n)+count+1)*sizeof(std::int32_t);
                const auto capacity=staging.size();
                // Deferred Output enumerates rows [0,count) before acceptance.
                // Preserve the sparse selected-row indices alongside mass, so
                // partial DFlash acceptance can use the same asynchronous path.
                const bool graph_rows=batch_readback && graph_epoch && c.deferred_output &&
                    p.device.size()==1 && !tensor &&
                    p.speculative_backend==SpeculativeBackend::DFlash2 && !seen && count==c.count &&
                    c.rows.size()==count && first==0;
                if (graph_rows && control_bytes<=capacity-bytes) {
                    const auto required=control_bytes+bytes;
                    if (required>capacity-pinned_used || readbacks.size()==readbacks.capacity() ||
                        (!readbacks.empty() && readback_stream!=frame.producer_stream))
                        flush_readbacks();
                    auto* base=staging.data()+pinned_used;
                    auto* ids=reinterpret_cast<std::int32_t*>(base);
                    auto* ends_host=ids+n;
                    auto* actual=ends_host+n;
                    auto* values=reinterpret_cast<float*>(base+control_bytes);
                    std::copy_n(selected.data(),n,ids);
                    std::copy_n(positions.data(),n,ends_host);
                    readback_stream=frame.producer_stream;
                    readbacks.push_back({index,columns,std::size_t(mass.ne[0]),count,c.local_begin,
                        static_cast<std::uint32_t>(table),static_cast<std::uint32_t>(n),actual,values,ids});
                    pinned_used+=required;
                    if (trace_feedback) {
                        counters.pinned_peak=std::max<std::uint64_t>(counters.pinned_peak,pinned_used);
                        counters.control_bytes+=(count+1)*sizeof(*actual);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(rows.data,ids,n*4,cudaMemcpyHostToDevice,readback_stream));
                    CUDA_CHECK(cudaMemcpyAsync(ends.data,ends_host,n*4,cudaMemcpyHostToDevice,readback_stream));
                    CUDA_CHECK(cudaMemcpyAsync(actual,frame.table_rows.data,4,cudaMemcpyDeviceToHost,readback_stream));
                    CUDA_CHECK(cudaMemcpyAsync(actual+1,frame.cache_positions.data,count*4,cudaMemcpyDeviceToHost,readback_stream));
                    auto cache=p.decoder->text_kv.batch_layer_view(frame.identity.attention_layer,0);
                    ops::attention_page_mass(frame.query,rows,ends,table,cache,scratch,norms,mass,readback_stream);
                    CUDA_CHECK(cudaMemcpyAsync(values,mass.data,bytes,cudaMemcpyDeviceToHost,readback_stream));
                    if (trace_feedback) counters.submit_ms+=milliseconds(timer);
                    continue;
                }
                if (!readbacks.empty()) flush_readbacks();
                if (trace_feedback && c.output) {
                    counters.pinned_peak=std::max<std::uint64_t>(counters.pinned_peak,bytes);
                    counters.control_bytes+=(count+1)*sizeof(std::int32_t);
                }
                if (!reused) {
                    CUDA_CHECK(cudaMemcpyAsync(rows.data,selected.data()+first,std::size_t(n)*4,cudaMemcpyHostToDevice,frame.producer_stream));
                    CUDA_CHECK(cudaMemcpyAsync(ends.data,positions.data()+first,std::size_t(n)*4,cudaMemcpyHostToDevice,frame.producer_stream));
                }
                // Check actual native cache positions/table before interpreting
                // dense page columns as the externally owned logical map.
                std::int32_t actual_table=-1;std::vector<std::int32_t> actual_positions(count);
                CUDA_CHECK(cudaMemcpyAsync(&actual_table,frame.table_rows.data,4,cudaMemcpyDeviceToHost,frame.producer_stream));
                CUDA_CHECK(cudaMemcpyAsync(actual_positions.data(),frame.cache_positions.data,std::size_t(count)*4,cudaMemcpyDeviceToHost,frame.producer_stream));
                auto cache=p.decoder->text_kv.batch_layer_view(frame.identity.attention_layer,tensor?frame.identity.rank:0);
                const bool sample_device=device_timing && c.output && p.device.size()==1;
                if (sample_device) {
                    events.initialize();
                    CUDA_CHECK(cudaEventRecord(events.begin,frame.producer_stream));
                }
                if (reused) {
                    ops::attention_page_mass_from_lse(scratch,norms,mass,frame.producer_stream);
                    if (!reported_page_reuse) {
                        std::fprintf(stderr,"[kvmem] reused prefill QK: model_layer=%u samples=%zu pages=%d width=%u\n",
                            frame.identity.model_layer,reused->rows.size(),int(scratch.ne[0]),physical_count);
                        reported_page_reuse=true;
                    }
                } else {
                    ops::attention_page_mass(frame.query,rows,ends,table,cache,scratch,norms,mass,frame.producer_stream);
                }
                if (sample_device) CUDA_CHECK(cudaEventRecord(events.kernel_done,frame.producer_stream));
                CUDA_CHECK(cudaMemcpyAsync(staging.data(),mass.data,bytes,cudaMemcpyDeviceToHost,frame.producer_stream));
                if (sample_device) CUDA_CHECK(cudaEventRecord(events.copy_done,frame.producer_stream));
                if (trace_feedback && c.output) { counters.submit_ms+=milliseconds(timer);timer=FeedbackClock::now(); }
                CUDA_CHECK(cudaStreamSynchronize(frame.producer_stream));
                if (sample_device) {
                    float kernel=0,copy=0;
                    CUDA_CHECK(cudaEventElapsedTime(&kernel,events.begin,events.kernel_done));
                    CUDA_CHECK(cudaEventElapsedTime(&copy,events.kernel_done,events.copy_done));
                    counters.kernel_ms+=kernel;counters.mass_copy_ms+=copy;
                }
                if (trace_feedback && c.output) { ++counters.waits;counters.wait_ms+=milliseconds(timer);timer=FeedbackClock::now(); }
                if (actual_table!=table) throw std::logic_error("native feedback table ownership changed");
                std::vector<kvmem::AcceptedAttentionRow> weighted;
                if (tensor) {
                    std::vector<std::uint32_t> pages;pages.reserve(columns);
                    for (auto start:found->history) {
                        if (start%64 || start/64>UINT32_MAX) throw std::logic_error("native tensor feedback has invalid logical page coordinates");
                        pages.push_back(static_cast<std::uint32_t>(start/64));
                    }
                    weighted.resize(n);
                    AttentionPageMassAccumulator sum(weighted,pages,1,p.parameters.model.config().text.attention->num_attention_heads);
                    sum.add({reinterpret_cast<const float*>(staging.data()),std::size_t(mass.ne[0])*n},
                        mass.ne[0],head->count);
                    // Keep dense zero columns. finish() sparsifies GraphEdges
                    // for legacy graph consumers, not per-layer core packets.
                }
                for (std::int32_t j=0;j<n;++j) {
                    if (actual_positions.at(selected[first+j])!=positions[first+j]) throw std::logic_error("native feedback original/compact position mismatch");
                    const auto* values=reinterpret_cast<const float*>(staging.data())+std::size_t(j)*mass.ne[0];
                    for (std::size_t col=0;col<columns;++col) {
                        if (!std::isfinite(values[col]) || values[col]<0) throw std::logic_error("native feedback contains invalid persistent-K mass");
                        auto& value=found->masses[destinations[first+j]*columns+col];
                        if (tensor) value+=weighted[j].mass[col].mass;else value=values[col];
                    }
                }
                if (trace_feedback && c.output) counters.reduce_ms+=milliseconds(timer);
            }
        } catch (...) { (void)cudaStreamSynchronize(frame.producer_stream);failed=true;sequence.window.stamp.valid=false;throw; }
        if (!tile || ++tile->next_rank==target_heads[index].size()) {
            seen+=count;if (tile) *tile={};
        }
    }
    void accept(const kvmem::MemoryStamp& stamp,std::optional<std::uint32_t> accepted_rows=std::nullopt,
                std::span<const TokenId> consumed={}) {
        owner();if (graph_epoch) throw std::logic_error("native graph feedback must collect before accepted publication");
        const auto accepted=accepted_rows.value_or(capture?capture->count:0);
        if (!capture || accepted>capture->count || stamp.frontier!=std::uint64_t(capture->begin)+accepted ||
            std::any_of(capture->seen.begin(),capture->seen.end(),[&](auto n){return n!=capture->count;}))
            throw std::logic_error("native feedback cannot publish before every target layer completes");
        const bool measure=trace_feedback && capture->output;
        auto clock=measure?FeedbackClock::now():FeedbackClock::time_point{};
        reclaim_metadata();
        auto next=*prefill;auto next_output=output?std::make_unique<kvmem::LayerwiseOutputPressure>(*output):nullptr;
        if (capture->output) {
            auto rows=capture->rows;
            if (capture->deferred_output) {
                if (consumed.size()!=accepted || std::any_of(consumed.begin(),consumed.end(),[](auto id){return id<0;}))
                    throw std::logic_error("deferred native Output lacks the exact accepted consumed token prefix");
                const std::vector<std::uint32_t> tokens(consumed.begin(),consumed.end());
                const auto mask=next_output->prepare(request_id,capture->begin,tokens);
                if (capture->sampled_preview) {
                    const auto prefix=accepted==64?UINT64_MAX:(std::uint64_t(1)<<accepted)-1;
                    if (accepted>capture->preview_size ||
                        !std::equal(tokens.begin(),tokens.end(),capture->consumed_preview.begin()) ||
                        mask!=(*capture->sampled_preview & prefix))
                        throw std::logic_error("accepted Output differs from its verified sampling preview");
                }
                rows.clear();for (std::uint32_t i=0;i<accepted;++i) if (mask&(std::uint64_t(1)<<i)) rows.push_back(i);
            } else if (!consumed.empty()) throw std::logic_error("native Output supplied deferred IDs to an already bound token frame");
            std::vector<kvmem::LayerwiseOutputMass> layers;
            for (const auto& layer:capture->layers) {
                if (!capture->deferred_output) layers.push_back({layer.model_layer,layer.history,layer.masses});
                else {
                    kvmem::LayerwiseOutputMass mass{layer.model_layer,layer.history,{}};
                    const auto values=rows.size()*layer.history.size();mass.masses.reserve(values);
                    if (mass.masses.capacity()>values) throw std::length_error("native deferred Output packet exceeded its admitted matrix");
                    for (auto row:rows) {
                        const auto first=std::size_t(row)*layer.history.size();
                        mass.masses.insert(mass.masses.end(),layer.masses.begin()+first,layer.masses.begin()+first+layer.history.size());
                    }
                    layers.push_back(std::move(mass));
                }
            }
            if (measure) {counters.verified+=capture->count;counters.accepted+=accepted;counters.sampled+=rows.size();}
            if (measure && capture->deferred_output && capture->count>1) {
                if (accepted==capture->count) ++counters.all_drafts;
                else if (accepted==1) ++counters.no_drafts;
                else ++counters.partial_drafts;
            }
            if (verify_candidates) {
                auto mix=[&](std::uint64_t v){counters.candidate_hash=(counters.candidate_hash^v)*1099511628211ULL;};
                mix(capture->begin);mix(capture->count);
                for (const auto& layer:capture->layers) {
                    mix(layer.model_layer);
                    for (auto page:layer.history) mix(page);
                    for (double value:layer.masses) {
                        std::uint64_t bits;std::memcpy(&bits,&value,sizeof(bits));mix(bits);
                    }
                }
            }
            if (verify_feedback) {
                auto mix=[&](std::uint64_t x){counters.hash=(counters.hash^x)*1099511628211ULL;};
                mix(stamp.frontier);mix(accepted);for (auto row:rows) mix(row);
                for (const auto& layer:layers) {
                    mix(layer.model_layer);
                    for (auto page:layer.history) mix(page);
                    for (double v:layer.masses) {std::uint64_t bits;std::memcpy(&bits,&v,sizeof(bits));mix(bits);}
                }
            }
            next_output->accept({stamp,request_id,accepted,rows,std::move(layers)});
        } else {
            next.accept({stamp,capture->count,capture->count,capture->local_begin,capture->rows,capture->layers});
            if (next_output && !capture->no_refresh && !capture->split_prefill) next_output->accept_prefill(stamp,request_id,capture->begin);
        }
        // Prepare the full immutable value before replacing the accepted owner.
        if (measure) {counters.accept_ms+=milliseconds(clock);clock=FeedbackClock::now();}
        auto saved=std::make_shared<NativeLayerwiseFeedbackSnapshot>();saved->options=options.prefill;
        saved->prefill=next.snapshot();saved->output_options=options.output;saved->markers=options.markers;saved->original_query=original_query;
        if (next_output) saved->output=next_output->snapshot();
        if (measure) {
            counters.snapshot_ms+=milliseconds(clock);
            counters.snapshot_bytes+=saved->allocated_bytes();
        }
        if (head_geometry_bytes>runtime_metadata.bytes() || saved->allocated_bytes()>runtime_metadata.bytes()-head_geometry_bytes)
            throw std::length_error("native accepted feedback exceeds its explicit host account");
        saved->metadata=runtime_metadata.split(saved->allocated_bytes());
        auto graph=kvmem::prepare_graph_accept(sequence.window.graph,sequence.window.graph.accepted_through,stamp.frontier,{},32u<<20);
        // Native Rawresolve has now established the accepted frontiers. Drain
        // future proposal rows before publishing any checkpointable feedback.
        close_physical_grant();
        *prefill=std::move(next);output=std::move(next_output);sequence.window.layer_views.feedback=std::move(saved);
        if (capture->output) output_work.accepted_consumed_tokens+=accepted;
        sequence.window.graph=std::move(graph);
        capture.reset();credit.reset();credit_count=0;native_started=false;
    }
};

NativeLayerwiseRequest::NativeLayerwiseRequest(ProgramImpl& p,SequenceState& s,RequestControl& r,std::uint64_t id,
    kvmem::LayerwiseRequestEnvelope e,NativeLayerwiseRequestOptions o)
    :NativeLayerwiseRequest(p,s,r,id,std::move(e),std::move(o),{}) {}
NativeLayerwiseRequest::NativeLayerwiseRequest(ProgramImpl& p,SequenceState& s,RequestControl& r,std::uint64_t id,
    kvmem::LayerwiseRequestEnvelope e,NativeLayerwiseRequestOptions o,std::shared_ptr<NativeLayerwiseAdmission> admitted)
    :impl_(std::make_unique<Impl>(p,s,r,id,std::move(e),std::move(o),std::move(admitted))) {}
std::uint64_t NativeLayerwiseRequest::checkpoint_metadata_reserved() const noexcept {
    if (!impl_->admission) return 0;
    std::uint64_t result=0;
    for (const auto& credit:impl_->admission->checkpoints) if (!credit.consumed) result+=credit.checkpoint_bound;
    return result;
}
std::unique_ptr<NativeLayerwiseCheckpointCredit> NativeLayerwiseRequest::take_checkpoint_admission(
    NativeLayerwiseCheckpointRole role,std::uint32_t frontier,std::uint64_t bytes) {
    auto& q=*impl_;q.owner();
    if (!q.admission) return {}; // Existing direct Native fixture interface.
    if (role==NativeLayerwiseCheckpointRole::General) {
        // Purpose names remain native/legacy metadata. The first required
        // aligned source snapshot can serve PromptTail/InputFallback aliases.
        if (q.admission->has(NativeLayerwiseCheckpointRole::QueryBoundary,frontier) && query_due())
            role=NativeLayerwiseCheckpointRole::QueryBoundary;
        else if (q.admission->has(NativeLayerwiseCheckpointRole::PrefillBoundary,frontier))
            role=NativeLayerwiseCheckpointRole::PrefillBoundary;
        else return {};
    }
    return std::make_unique<NativeLayerwiseCheckpointCredit>(q.admission->take(role,frontier,bytes));
}
NativeFeedbackWorkspacePlan NativeLayerwiseRequest::feedback_plan(const ProgramImpl& p,
    const kvmem::LayerwiseRequestEnvelope& envelope,const kvmem::LayerwisePrefillOptions& pf) {
    return plan_native_feedback_workspace(envelope,p.capacity,p.parameters.model.config().text.full_attention_layers,
        static_cast<std::uint32_t>(p.device.size()),64U,pf,sizeof(Impl));
}

void NativeLayerwiseRequest::prepare_feedback_admission(ProgramImpl& p,NativeLayerwiseAdmission& admission,
    const kvmem::LayerwiseRequestEnvelope& envelope,const kvmem::LayerwisePrefillOptions& pf) {
    const auto parent_limit=p.kvmem_options.layerwise.metadata_bytes/8;
    if (!parent_limit || admission.account()!=p.layerwise_source_account)
        throw std::logic_error("native Waiting feedback has no fixed Program metadata partitions");
    if (!p.layerwise_feedback_account)
        p.layerwise_feedback_account=std::make_shared<NativeSourceVersionAccount>(parent_limit);
    if (p.layerwise_feedback_account->limit()!=parent_limit || admission.feedback_runtime_account ||
        admission.retained_feedback_credit.account() || admission.query_feedback_growth.account())
        throw std::logic_error("native Waiting feedback duplicated or changed its Program account");
    const auto entitlement=feedback_plan(p,envelope,pf);
    admission.feedback_workspace_bytes=entitlement.workspace_bytes;
    admission.feedback_query_extra_bytes=entitlement.query_extra_bytes;
    admission.feedback_snapshot_bytes=entitlement.snapshot_bytes;
    admission.query_feedback_required=feedback_add(entitlement.query_extra_bytes,native_output_fixed_metadata_bytes);
    const auto existing=p.layerwise_query_feedback_pool.bytes();
    const auto missing=admission.query_feedback_required>existing?admission.query_feedback_required-existing:0;
    // Keep the growth private until successful physical publication. Peer
    // Waiting owners may reserve overlapping deltas; commit consumes only the
    // still missing bytes and releases the remainder, never shrinking oldpool.
    admission.query_feedback_growth=p.layerwise_feedback_account->reserve(missing);
    admission.feedback_runtime_account=reserve_native_feedback_workspace(p.layerwise_feedback_account,
        entitlement.workspace_bytes,feedback_add(entitlement.workspace_bytes,entitlement.query_extra_bytes));
    admission.retained_feedback_credit=p.layerwise_source_account->reserve(entitlement.snapshot_bytes);
}

NativeLayerwiseRequest::~NativeLayerwiseRequest() {abort();}
std::uint32_t NativeLayerwiseRequest::admit_prefill(std::uint32_t desired) {
    auto& q=*impl_;q.owner();if (q.credit) throw std::logic_error("native tile already owns a credit");
    if (!progress_pressure()) return 0;
    if (q.capture) {
        auto& c=*q.capture;
        if ((!c.no_refresh && !c.split_prefill) || q.sequence.text_kv_valid!=std::uint64_t(c.begin)+c.accepted_chunks)
            throw std::logic_error("native tile already owns a capture");
        const auto n=std::min(desired,c.count-c.accepted_chunks);
        if (n) {q.credit=q.sequence.window.stamp;q.credit_count=n;}return n;
    }
    auto state=q.state();const auto action=q.window.action(state);
    if (action==kvmem::LayerwiseWindowAction::Query) return 0;
    if (action==kvmem::LayerwiseWindowAction::Pressure) {
        const bool time_selection=Impl::flag("NINFER_TIME_LAYER_REFRESH");
        const auto selection_start=time_selection?Impl::FeedbackClock::now():Impl::FeedbackClock::time_point{};
        const auto catalog=q.p.layerwise_catalog(q.sequence);std::vector<std::uint64_t> mandatory;
        // Resident-only Pressure preserves newly appended gen/tail pages
        // (at least resident excess over budget and recent_blocks, clamped
        // within budget - sink) so evictions come from older budget blocks.
        const auto budget=q.window.selection_budget(state.history);
        kvmem::validate_layerwise_selection_bands({q.options.sink_blocks,q.options.recent_blocks},64,budget,true);
        const auto tail_blocks=q.pressure_tail_blocks(catalog,budget);
        const bool use_prefill_for_large_turn_prefill=
            state.history<q.window.envelope().prompt_end &&
            state.history>std::uint64_t(q.prefill_turn_start)+std::uint64_t(tail_blocks)*64 &&
            q.output && !q.output->snapshot().layers.empty() &&
            q.output->snapshot().layers.front().samples==0 &&
            !q.prefill->snapshot().layers.empty() &&
            q.prefill->snapshot().layers.front().end>q.prefill_turn_start;
        const auto choices=(q.output && !use_prefill_for_large_turn_prefill)
            ?q.output->select(catalog,*q.prefill,mandatory,budget,q.options.sink_blocks,tail_blocks)
            :q.prefill->select(catalog,mandatory,budget,q.options.sink_blocks,tail_blocks);
        if (std::getenv("KVMEM_TRACE_LAYERWISE_SELECTION") && !choices.empty()) {
            const auto& c0=choices.front();
            std::fprintf(stderr,"KVMEM_PRESSURE_SELECT lane=%u frontier=%u visible=%llu budget=%llu "
                "source=%s output_samples=%llu tail_blocks=%u candidates=%zu fixed=%zu selected=%zu prefill_override=%u\n",
                q.sequence.lane,q.sequence.text_kv_valid,static_cast<unsigned long long>(state.visible_tokens),
                static_cast<unsigned long long>(budget),
                c0.source==kvmem::LayerwisePressureSource::Output?"output":"prefill",
                static_cast<unsigned long long>(c0.output_samples),tail_blocks,
                c0.candidates.size(),c0.fixed.size(),c0.selected.size(),
                unsigned(use_prefill_for_large_turn_prefill));
        }
        if (time_selection) std::fprintf(stderr,"REFRESH_SELECT lane=%u frontier=%u select_ms=%.3f\n",
            q.sequence.lane,q.sequence.text_kv_valid,Impl::milliseconds(selection_start));
        q.reclaim_metadata();
        q.pressure=q.p.start_layerwise_pressure(q.sequence,choices,q.runtime_metadata);
        if (q.pressure) {
            if (!q.pressure->ready()) {
                if (Impl::flag("NINFER_ASYNC_LAYER_PRESSURE",true)) return 0;
                q.pressure->wait();
            }
            (void)progress_pressure();
        } else q.p.compact_layerwise_pressure(q.sequence,choices);
        state=q.state();
    } else if (action==kvmem::LayerwiseWindowAction::Chunk || action==kvmem::LayerwiseWindowAction::Exhausted)
        throw std::length_error("native layerwise request cannot admit this semantic/exhausted boundary");
    const auto n=q.window.admit(state,desired);if (n>UINT32_MAX) throw std::length_error("native tile exceeds native coordinates");
    if (n) {q.credit=q.sequence.window.stamp;q.credit_count=static_cast<std::uint32_t>(n);}return static_cast<std::uint32_t>(n);
}
void NativeLayerwiseRequest::prepare_prefill(std::uint32_t begin,std::uint32_t count) {
    prepare_prefill(begin,count,count);
}
void NativeLayerwiseRequest::prepare_prefill(std::uint32_t begin,std::uint32_t count,std::uint32_t native_rows) {
    auto& q=*impl_;q.owner();
    if (!q.credit || *q.credit!=q.sequence.window.stamp || count!=q.credit_count || begin!=q.credit->frontier)
        throw std::logic_error("native prefill does not match its untouched exact tile credit");
    if (!native_rows) native_rows=count;
    if (!native_rows || native_rows>count) throw std::logic_error("native prefill tile exceeds its semantic credit");
    if (q.capture && (q.capture->no_refresh || q.capture->split_prefill)) {
        if (begin!=std::uint64_t(q.capture->begin)+q.capture->accepted_chunks ||
            count>q.capture->count-q.capture->accepted_chunks)
            throw std::logic_error("native split prefill tile lost its whole-span reservation");
        q.credit_count=native_rows;return;
    }
    q.prepare(begin,count,static_cast<std::uint32_t>(q.state().visible_tokens),false);
    q.capture->split_prefill=native_rows<count;q.credit_count=native_rows;
}
const execution::CurrentLayerQueryBoundary& NativeLayerwiseRequest::boundary() const {return impl_->boundary;}
void NativeLayerwiseRequest::accept_prefill(std::uint32_t begin,std::uint32_t end) {
    auto& q=*impl_;
    if (q.capture && (q.capture->no_refresh || q.capture->split_prefill)) {
        auto& c=*q.capture;q.owner();
        if (!q.credit || begin!=q.credit->frontier || begin!=std::uint64_t(c.begin)+c.accepted_chunks ||
            end!=std::uint64_t(begin)+q.credit_count || end!=q.sequence.window.stamp.frontier ||
            std::any_of(c.seen.begin(),c.seen.end(),[&](auto n){return n!=end-c.begin;}))
            throw std::logic_error("native no-refresh Query tile has not completed every target layer");
        if (q.output) q.output->accept_prefill(q.sequence.window.stamp,q.request_id,begin);
        c.accepted_chunks=end-c.begin;q.credit.reset();q.credit_count=0;
        if (c.accepted_chunks==c.count) {q.accept(q.sequence.window.stamp);q.end_query_workspace();}
        else q.publish();
        return;
    }
    if (!q.capture || q.capture->query || q.capture->begin!=begin || end!=std::uint64_t(begin)+q.capture->count)
        throw std::logic_error("native accepted prefill differs from its captured tile");q.accept(q.sequence.window.stamp);
}
void NativeLayerwiseRequest::prepare_query(std::uint32_t begin,std::uint32_t count,std::uint32_t local) {
    impl_->begin_query_workspace(false);
    try {impl_->prepare(begin,count,local,true);}
    catch (...) {impl_->capture.reset();impl_->end_query_workspace();throw;}
}
void NativeLayerwiseRequest::restored_query_view(std::uint32_t model,const kvmem::ExecutionView& view) {impl_->restored(model,view);}
void NativeLayerwiseRequest::accept_query(const kvmem::MemoryStamp& accepted) {
    if (!impl_->capture || !impl_->capture->query) throw std::logic_error("native Query has no pending accepted matrix");impl_->accept(accepted);impl_->end_query_workspace();
}
bool NativeLayerwiseRequest::query_refresh_required() const {
    const auto& q=*impl_;q.owner();const auto state=q.state();
    if (q.window.action(state)!=kvmem::LayerwiseWindowAction::Query)
        throw std::logic_error("native Query refresh gate requires the exact aligned evaluation boundary");
    return state.history>=q.window.selection_budget(state.history);
}
bool NativeLayerwiseRequest::prepare_mtp_probe_window() {
    auto& q=*impl_;q.owner();const auto state=q.state();
    if (q.capture || q.credit || !query_refresh_required() ||
        q.p.speculative_backend!=SpeculativeBackend::Mtp ||
        q.p.kvmem_options.layerwise_mtp_history!=kvmem::LayerwiseMtpHistory::UpstreamGlobal)
        throw std::logic_error("native private probe preparation lacks its untouched explicit Query boundary");
    const auto evaluation=q.window.query_evaluation();
    if (!evaluation || evaluation->begin!=state.history)
        throw std::logic_error("native private probe has not reconstructed its aligned accepted source");
    const auto rows=evaluation->end-evaluation->begin;
    if (state.visible_tokens+rows<=q.window.capacity()-64) return false;
    const auto budget=std::min<std::uint64_t>(state.history,q.options.prefill.select_tokens);
    const auto catalog=q.p.layerwise_catalog(q.sequence);std::vector<std::uint64_t> mandatory;
    kvmem::validate_layerwise_selection_bands({q.options.sink_blocks,q.options.recent_blocks},64,budget,true);
    const auto tail_blocks=q.pressure_tail_blocks(catalog,budget);
    const auto choices=q.output?q.output->select(catalog,*q.prefill,mandatory,budget,q.options.sink_blocks,tail_blocks):
        q.prefill->select(catalog,mandatory,budget,q.options.sink_blocks,tail_blocks);
    q.p.compact_layerwise_pressure(q.sequence,choices);
    if (q.state().visible_tokens+rows>q.window.capacity()-64)
        throw std::length_error("native startup-K resident Pressure did not admit the complete private probe");
    q.publish();return true;
}
bool NativeLayerwiseRequest::prepare_import_start() {
    auto& q=*impl_;q.owner();
    if (q.capture || q.credit) throw std::logic_error("native import Pressure requires its untouched accepted source");
    const auto start=kvmem::plan_layerwise_import(q.window,q.state());
    if (!start.pressure()) return false;
    const auto catalog=q.p.layerwise_catalog(q.sequence);std::vector<std::uint64_t> mandatory;
    // The public import keeps its accepted partial append tail. This is the
    // reference preserve_tail geometry, separate from configured sink bands.
    if (q.sequence.text_kv_valid%64) mandatory.push_back(q.sequence.text_kv_valid/64);
    kvmem::validate_layerwise_selection_bands({q.options.sink_blocks,q.options.recent_blocks},64,start.selection_budget,true);
    const auto tail_blocks=q.pressure_tail_blocks(catalog,start.selection_budget);
    // begin() already reset the new request's N while preserving old S.
    // Never re-decay a closed old scope or infer scores from recency.
    const auto choices=q.output?q.output->select(catalog,*q.prefill,mandatory,start.selection_budget,q.options.sink_blocks,tail_blocks):
        q.prefill->select(catalog,mandatory,start.selection_budget,q.options.sink_blocks,tail_blocks);
    q.p.compact_layerwise_pressure(q.sequence,choices);
    if (q.state().visible_tokens!=start.restore_tokens)
        throw std::logic_error("native import Pressure differs from exact partial-tail restore extent");
    q.publish();return true;
}
void NativeLayerwiseRequest::prepare_no_refresh_query() {
    auto& q=*impl_;q.owner();const auto state=q.state();
    if (q.capture || q.credit || query_refresh_required())
        throw std::logic_error("native no-refresh Query is not an unstarted below-budget evaluation");
    const auto evaluation=q.window.query_evaluation();
    if (!evaluation || evaluation->begin!=state.history || evaluation->end-evaluation->begin>UINT32_MAX)
        throw std::logic_error("native no-refresh Query has not restored its aligned source");
    const auto count=static_cast<std::uint32_t>(evaluation->end-evaluation->begin);
    if (q.window.admit(state,count)!=count)
        throw std::length_error("native no-refresh Query has no complete physical reservation");
    // Existing native maps are the attention domain. No source freeze, current-Q
    // scorer, projection tape or canonical stripe restore belongs on this path.
    q.begin_query_workspace(true);
    try {
        q.prepare(static_cast<std::uint32_t>(state.history),count,static_cast<std::uint32_t>(state.visible_tokens),false);
        q.capture->query=true;q.capture->no_refresh=true;
        if (!q.p.prepare_window(q.sequence,static_cast<std::uint32_t>(evaluation->begin),
                static_cast<std::uint32_t>(evaluation->end),false,false))
            throw std::logic_error("native atomic no-refresh Query preparation did not finish");
    } catch (...) {q.capture.reset();q.end_query_workspace();throw;}
}
void NativeLayerwiseRequest::detach_prefill() {
    auto& q=*impl_;q.owner();if (q.pressure || q.capture || q.credit) throw std::logic_error("native input cannot retire pending Pressure/capture/credit");
    if (q.admission) {q.admission->finish_input();q.admission.reset();}
    q.input_owner=nullptr;q.input=nullptr;
}
std::uint32_t NativeLayerwiseRequest::admit_output(std::uint32_t desired) {
    if (impl_->input_owner || !desired || desired>64) throw std::logic_error("native Output requires a retired prefill and bounded candidate extent");
    if (impl_->credit) {
        impl_->owner();
        if (impl_->capture || impl_->native_started || *impl_->credit!=impl_->sequence.window.stamp)
            throw std::logic_error("Output preflight credit changed before cohort preparation");
        return std::min(desired,impl_->credit_count);
    }
    // Inspect the literal action at every accepted block boundary. Keeping a
    // native physical draft width does not authorize skipping H%BT==0 when a
    // variable accepted prefix crosses that boundary.
    if (!progress_pressure()) return 0;
    desired=std::min(desired,64u-static_cast<std::uint32_t>(impl_->state().history%64));
    return admit_prefill(desired);
}
NativeOutputPhysicalPlan NativeLayerwiseRequest::prepare_output_physical(
    std::uint32_t valid_rows,std::uint32_t physical_target_rows) {
    auto& q=*impl_;q.owner();
    if (q.physical_grant) {
        if (q.physical_grant->control || q.input_owner || q.capture || q.native_started || !q.credit || *q.credit!=q.sequence.window.stamp ||
            !valid_rows || valid_rows>q.physical_grant->plan.valid_rows ||
            physical_target_rows<valid_rows || physical_target_rows>q.physical_grant->plan.physical_target_rows)
            throw std::logic_error("cohort cannot widen its preadmitted physical Output grant");
        auto& grant=q.physical_grant->plan;
        const auto next=plan_native_output_physical(q.p.kvmem_window_tokens,grant.main_begin,
            grant.auxiliary_begin,valid_rows,physical_target_rows,q.p.speculative_backend,q.p.draft_window);
        // Keep the already admitted private mapping until Native Rawresolve.
        // destructive_truncate cannot extend committed coverage to an
        // unconsumed future AR end; close_physical_grant releases the surplus.
        grant=next;return grant;
    }
    if (q.input_owner || q.capture || !q.credit ||
        *q.credit!=q.sequence.window.stamp || !valid_rows || valid_rows>q.credit_count ||
        physical_target_rows>q.p.widest_verify_window()+1U)
        throw std::logic_error("native physical Output differs from its untouched exact credit");
    const auto state=q.state();
    const auto removed=q.sequence.window.layer_views.has_auxiliary
        ?q.sequence.window.layer_views.auxiliary_removed_tokens:q.sequence.window.removed_tokens;
    if (state.visible_tokens>UINT32_MAX ||
        (q.p.speculative_backend==SpeculativeBackend::Mtp && q.sequence.mtp_kv_valid<removed))
        throw std::logic_error("native physical Output has invalid accepted coverage");
    const auto auxiliary=q.p.speculative_backend==SpeculativeBackend::Mtp
        ?q.sequence.mtp_kv_valid-removed:0U;
    const auto plan=plan_native_output_physical(q.p.kvmem_window_tokens,
        static_cast<std::uint32_t>(state.visible_tokens),auxiliary,valid_rows,
        physical_target_rows,q.p.speculative_backend,q.p.draft_window);
    if (q.p.speculative_backend==SpeculativeBackend::Mtp) {
        if (!q.sequence.kv->backend || !q.p.backend_kv_cache() ||
            q.p.backend_kv_cache()->max_context()!=q.p.kvmem_window_tokens+64U ||
            q.p.backend_kv_addresses->entitlement(*q.sequence.kv->backend)<q.p.kvmem_window_tokens/64U+1U ||
            q.p.backend_kv_addresses->committed_frontier(*q.sequence.kv->backend)!=auxiliary ||
            auxiliary!=state.visible_tokens)
            throw std::logic_error("native MTP physical Output lacks its fixed independent scratch block");
    }
    q.reclaim_metadata();
    auto metadata=q.runtime_metadata.split(sizeof(Impl::PhysicalGrant)+64);
    // Only true verifier columns create canonical history slots. The extra
    // native MTP AR rows are private device mappings, never published records.
    try {
        if (!q.p.prepare_window(q.sequence,q.sequence.text_kv_valid,
                q.sequence.text_kv_valid+valid_rows,false,false,kvmem::SelectionReason::DecodePressure))
            throw std::logic_error("native physical Output did not finish accepted-row preparation");
        if (q.p.speculative_backend==SpeculativeBackend::Mtp)
            q.p.backend_kv_addresses->ensure_mapped_to_tokens(*q.sequence.kv->backend,
                plan.auxiliary_end,q.p.compute_streams);
        q.physical_grant.emplace(Impl::PhysicalGrant{plan,q.sequence.text_kv_valid,std::move(metadata)});
    } catch (...) {
        // No native model work was submitted. Preserve only original accepted
        // coverage; allocation failure cannot leave a future scratch mapping.
        q.p.device.synchronize();
        q.p.text_kv_addresses->destructive_truncate(q.sequence.kv->text,plan.main_begin);
        if (q.p.speculative_backend==SpeculativeBackend::Mtp)
            q.p.backend_kv_addresses->destructive_truncate(*q.sequence.kv->backend,auxiliary);
        throw;
    }
    return plan;
}
NativeOutputPhysicalPlan NativeLayerwiseRequest::prepare_dflash_output_physical(
    std::uint32_t valid_rows,std::uint32_t target_rows,std::uint32_t noise_rows) {
    auto& q=*impl_;q.owner();
    if (q.p.speculative_backend!=SpeculativeBackend::DFlash2 ||
        noise_rows>std::max(q.p.draft_window,q.p.ngram_draft_window)+1U || noise_rows==1)
        throw std::logic_error("DF2 physical noise differs from its explicit native round domain");
    (void)prepare_output_physical(valid_rows,target_rows);
    q.physical_grant->plan.noise_rows=noise_rows;return q.physical_grant->plan;
}
void NativeLayerwiseRequest::prepare_output_control(std::uint32_t rows) {
    auto& q=*impl_;q.owner();
    if (q.input_owner || q.capture || q.native_started || !q.credit || *q.credit!=q.sequence.window.stamp ||
        !rows || rows>q.credit_count) throw std::logic_error("forced control lost its exact untouched Output credit");
    const auto state=q.state();
    const auto removed=q.sequence.window.layer_views.has_auxiliary
        ?q.sequence.window.layer_views.auxiliary_removed_tokens:q.sequence.window.removed_tokens;
    if (state.visible_tokens>UINT32_MAX || (q.p.speculative_backend==SpeculativeBackend::Mtp && q.sequence.mtp_kv_valid<removed))
        throw std::logic_error("forced control has invalid accepted auxiliary coverage");
    const auto auxiliary=q.p.speculative_backend==SpeculativeBackend::Mtp?q.sequence.mtp_kv_valid-removed:0U;
    if (q.p.speculative_backend==SpeculativeBackend::Mtp &&
        (!q.sequence.kv->backend || !q.p.backend_kv_cache() ||
         q.p.backend_kv_cache()->max_context()!=q.p.kvmem_window_tokens+64U ||
         q.p.backend_kv_addresses->committed_frontier(*q.sequence.kv->backend)!=auxiliary ||
         auxiliary!=state.visible_tokens))
        throw std::logic_error("forced control lost its exact accepted MTP teacher-forced prefix");
    const auto plan=plan_native_output_control(q.p.kvmem_window_tokens,
        static_cast<std::uint32_t>(state.visible_tokens),auxiliary,rows,q.p.speculative_backend);
    if (q.physical_grant) {
        if (!q.physical_grant->control || rows>q.physical_grant->plan.valid_rows)
            throw std::logic_error("forced control cannot replace a neural verifier grant");
        q.physical_grant->plan=plan;return;
    }
    q.reclaim_metadata();auto metadata=q.runtime_metadata.split(sizeof(Impl::PhysicalGrant)+64);
    try {
        if (!q.p.prepare_window(q.sequence,q.sequence.text_kv_valid,q.sequence.text_kv_valid+rows,false,false,
                kvmem::SelectionReason::DecodePressure))
            throw std::logic_error("forced control did not finish exact accepted-row preparation");
        q.physical_grant.emplace(Impl::PhysicalGrant{plan,q.sequence.text_kv_valid,std::move(metadata),true});
    } catch (...) {
        q.p.device.synchronize();q.p.text_kv_addresses->destructive_truncate(q.sequence.kv->text,plan.main_begin);
        if (q.p.speculative_backend==SpeculativeBackend::Mtp)
            q.p.backend_kv_addresses->destructive_truncate(*q.sequence.kv->backend,auxiliary);
        throw;
    }
}
void NativeLayerwiseRequest::prepare_output(std::uint32_t begin,std::span<const TokenId> consumed) {
    auto& q=*impl_;q.owner();
    if (q.input_owner || !q.credit || *q.credit!=q.sequence.window.stamp || consumed.empty() ||
        consumed.size()>q.credit_count || begin!=q.credit->frontier ||
        (q.physical_grant && consumed.size()!=q.physical_grant->plan.valid_rows))
        throw std::logic_error("native consumed Output differs from its untouched exact tile credit");
    if (std::any_of(consumed.begin(),consumed.end(),[](auto id){return id<0;})) throw std::logic_error("native Output token domain is invalid");
    const std::vector<std::uint32_t> tokens(consumed.begin(),consumed.end());
    q.prepare(begin,static_cast<std::uint32_t>(tokens.size()),static_cast<std::uint32_t>(q.state().visible_tokens),false,&tokens);
    q.bind_output_statistics_controls();
    // Fixed native speculative profiles can carry fewer valid candidates than
    // their admitted maximum. Only this exact supplied prefix is forwarded.
    q.credit_count=static_cast<std::uint32_t>(tokens.size());
}
void NativeLayerwiseRequest::accept_output(const kvmem::MemoryStamp& stamp,std::uint32_t accepted) {
    if (!impl_->capture || !impl_->capture->output || impl_->capture->deferred_output) throw std::logic_error("native Output has no token-bound candidate matrix");impl_->accept(stamp,accepted);
}
void NativeLayerwiseRequest::prepare_output_candidates(std::uint32_t begin,std::uint32_t count) {
    auto& q=*impl_;q.owner();
    if (q.input_owner || !q.credit || *q.credit!=q.sequence.window.stamp || !count || count>q.credit_count || begin!=q.credit->frontier ||
        (q.physical_grant && count!=q.physical_grant->plan.valid_rows))
        throw std::logic_error("native candidate Output differs from its exact untouched credit");
    q.prepare(begin,count,static_cast<std::uint32_t>(q.state().visible_tokens),false,nullptr,true);
    q.bind_output_statistics_controls();q.credit_count=count;
}
void NativeLayerwiseRequest::accept_output_tokens(const kvmem::MemoryStamp& stamp,std::span<const TokenId> consumed) {
    if (!impl_->capture || !impl_->capture->deferred_output || consumed.empty())
        throw std::logic_error("native deferred Output has no resolved consumed prefix");
    impl_->accept(stamp,static_cast<std::uint32_t>(consumed.size()),consumed);
}
void NativeLayerwiseRequest::discard_output() {
    auto& q=*impl_;q.owner();
    if (q.graph_epoch || !q.capture || !q.capture->output || !q.credit || *q.credit!=q.sequence.window.stamp ||
        !q.sequence.window.layer_views.feedback || !q.sequence.window.layer_views.feedback->output)
        throw std::logic_error("native speculative discard differs from its untouched accepted source");
    const auto& saved=*q.sequence.window.layer_views.feedback;
    std::vector<std::uint32_t> models;
    for (const auto& layer:saved.prefill.layers) models.push_back(layer.model_layer);
    auto restored=std::make_unique<kvmem::LayerwiseOutputPressure>(q.sequence.window.stamp.session,models,
        q.options.prefill,q.options.markers,q.options.output);
    restored->restore(*saved.output,q.sequence.text_kv_valid);
    q.output_work.discarded_candidate_tokens+=q.capture->count;
    q.close_physical_grant();
    q.output=std::move(restored);q.capture.reset();q.credit.reset();q.credit_count=0;q.native_started=false;
}
bool NativeLayerwiseRequest::query_workspace_needed() const noexcept {return impl_->query_extra_bytes!=0;}
std::uint64_t NativeLayerwiseRequest::request_identity() const noexcept {return impl_->request_id;}
NativeLayerwiseBatchRow NativeLayerwiseRequest::output_row() const {
    auto& q=*impl_;q.owner();
    if (!q.capture || !q.capture->output || !q.physical_grant || !q.credit || *q.credit!=q.sequence.window.stamp)
        throw std::logic_error("Output cohort row has no exact prepared native owner");
    return {q.sequence.lane,q.capture->begin,q.capture->local_begin,q.capture->count,
        q.p.lane_epochs.at(q.sequence.lane),q.request_id,*q.credit,
        q.p.text_kv_addresses->bound_row(q.sequence.kv->text),const_cast<NativeLayerwiseRequest*>(this)};
}
void NativeLayerwiseRequest::observe_output_row(const NativeLayerwiseBatchRow& row,
    const execution::CurrentLayerAttentionFrame& frame) {
    const auto actual=output_row();
    if (!native_output_binding_matches(row,actual))
        throw std::logic_error("Output callback belongs to another lane/request/source generation");
    impl_->attended(frame);
}
void NativeLayerwiseRequest::withdraw_output_before_submit() {
    auto& q=*impl_;q.owner();
    if (q.native_started) throw std::logic_error("submitted Output requires Native Rawresolve before withdrawal");
    if (q.capture) {
        if (!q.capture->output) throw std::logic_error("cannot withdraw a Prefill/Query capture as Output");
        discard_output();return;
    }
    q.close_physical_grant();q.credit.reset();q.credit_count=0;
}
void NativeLayerwiseRequest::prepare_graph_output(std::uint64_t epoch,std::uint32_t physical,std::uint32_t packed_row) {
    auto& q=*impl_;q.owner();
    if (!epoch || packed_row>=q.p.max_concurrency || q.graph_epoch || !q.capture || !q.capture->output || !q.credit ||
        *q.credit!=q.sequence.window.stamp || !q.physical_grant ||
        physical!=q.physical_grant->plan.physical_target_rows ||
        q.capture->count!=q.physical_grant->plan.valid_rows ||
        std::any_of(q.capture->seen.begin(),q.capture->seen.end(),[](auto n){return n!=0;}))
        throw std::logic_error("native graph row lacks its untouched exact physical grant");
    q.graph_epoch=epoch;q.graph_row=packed_row;q.native_started=true;
}
std::size_t NativeLayerwiseRequest::graph_readback_bytes() {
    auto& q=*impl_;q.owner();
    if (!q.graph_epoch || !q.capture || !q.capture->deferred_output || !q.readbacks.empty())
        throw std::logic_error("native feedback staging has no untouched graph frame");
    const auto capacity=q.p.memory_statistics_host->size();
    if (!q.batch_readback || q.p.device.size()!=1 || !q.target_heads.empty() ||
        q.p.speculative_backend!=SpeculativeBackend::DFlash2) return capacity;
    auto& c=*q.capture;q.prepare_sampled_preview(c);
    std::size_t sampled=0;
    for (auto row:c.rows)
        sampled+=!c.sampled_preview || (*c.sampled_preview & (std::uint64_t(1)<<row))!=0;
    const auto columns=std::size_t(q.p.memory_statistics->ranks.at(0).attention_output.ne[0]);
    const auto frame=(2*sampled+c.count+1)*sizeof(std::int32_t)+sampled*columns*sizeof(float);
    const auto depth=std::min(q.readbacks.capacity(),c.layers.size());
    if (!depth || !frame) throw std::logic_error("native feedback staging has no bounded queue");
    // Fit one complete queue where possible, avoiding extra flushes merely
    // because a peer joined the cohort. The full Program capacity remains the
    // bound for a single large frame or a long queue.
    return frame>capacity/depth?capacity:frame*depth;
}
void NativeLayerwiseRequest::bind_graph_readback(std::span<std::byte> staging) {
    auto& q=*impl_;q.owner();
    const auto* base=static_cast<const std::byte*>(q.p.memory_statistics_host->data());
    const auto capacity=q.p.memory_statistics_host->size();
    if (!q.graph_epoch || staging.empty() || !q.readbacks.empty() || !q.capture ||
        std::any_of(q.capture->seen.begin(),q.capture->seen.end(),[](auto n){return n!=0;}) ||
        staging.data()<base || staging.data()>base+capacity ||
        staging.size()>std::size_t(base+capacity-staging.data()) ||
        (staging.data()-base)%alignof(float))
        throw std::logic_error("native graph readback slice is not an untouched Program allocation");
    q.graph_staging=staging;
}
void NativeLayerwiseRequest::validate_graph_output_complete(std::uint64_t epoch) const {
    auto& q=*impl_;q.owner();
    if (!epoch || q.graph_epoch!=epoch || !q.capture || !q.capture->output ||
        !q.credit || *q.credit!=q.sequence.window.stamp || !q.physical_grant ||
        std::any_of(q.capture->seen.begin(),q.capture->seen.end(),[&](auto n){return n!=q.capture->count;}))
        throw std::logic_error("native graph row omitted a current-layer/head/accepted sample frame");
    q.flush_readbacks();
    if (q.trace_feedback) {
        q.counters.graph_body_ms+=Impl::milliseconds(q.graph_body_start);
        ++q.counters.graph_steps;
        q.counters.max_packed_row=std::max(q.counters.max_packed_row,q.graph_row);
    }
}
void NativeLayerwiseRequest::complete_graph_output(std::uint64_t epoch) noexcept {
    if (impl_->graph_epoch==epoch) {impl_->graph_epoch=0;impl_->graph_staging={};}
}
void NativeLayerwiseRequest::abort_graph_output(std::uint64_t epoch) noexcept {
    auto& q=*impl_;if (q.graph_epoch!=epoch) return;
    if (!q.readbacks.empty()) {
        (void)cudaStreamSynchronize(q.readback_stream);
        q.readbacks.clear();q.pinned_used=0;
    }
    q.graph_epoch=0;q.graph_staging={};q.failed=true;q.sequence.window.stamp.valid=false;
}
NativeLayerwiseOutputWork NativeLayerwiseRequest::output_work() const noexcept {return impl_->output_work;}
bool NativeLayerwiseRequest::pressure_pending() const noexcept {return bool(impl_->pressure);}
bool NativeLayerwiseRequest::pressure_waiting() const noexcept {
    try {return impl_->pressure && !impl_->pressure->ready();} catch (...) {return false;}
}
bool NativeLayerwiseRequest::progress_pressure() {
    auto& q=*impl_;if (!q.pressure) return true;
    q.owner();if (!q.pressure->ready()) return false;
    q.pressure->finish();q.pressure.reset();return true;
}
bool NativeLayerwiseRequest::wait_pressure() {
    if (!impl_->pressure || impl_->pressure->ready()) return false;
    impl_->pressure->wait();return true;
}
bool NativeLayerwiseRequest::query_due() const {return !impl_->pressure && impl_->window.action(impl_->state())==kvmem::LayerwiseWindowAction::Query;}
bool NativeLayerwiseRequest::pending_native() const noexcept {return bool(impl_->pressure) || impl_->capture.has_value() || impl_->credit.has_value() || impl_->physical_grant.has_value();}
const kvmem::LayerwiseWindowPlan& NativeLayerwiseRequest::plan() const {return impl_->window;}
const NativeLayerwiseRequestOptions& NativeLayerwiseRequest::options() const {return impl_->options;}
void NativeLayerwiseRequest::retire() {
    auto& q=*impl_;if (q.pressure || q.capture || q.credit || q.physical_grant) throw std::logic_error("native layerwise request cannot retire pending native work");
    if (q.trace_feedback || q.verify_feedback) {
        const auto& c=q.counters;
        std::fprintf(stderr,"FEEDBACK_DETAIL req=%" PRIu64 " candidate_hash=%" PRIu64 " graph_steps=%" PRIu64 " max_packed_row=%u graph_body_ms=%.3f snapshot_bytes=%" PRIu64 " pinned_peak=%" PRIu64 " control_bytes=%" PRIu64 " full=%" PRIu64 " partial=%" PRIu64 " zero=%" PRIu64 "\n",
            static_cast<std::uint64_t>(q.request_id),c.candidate_hash,c.graph_steps,q.counters.max_packed_row,c.graph_body_ms,c.snapshot_bytes,c.pinned_peak,c.control_bytes,c.all_drafts,c.partial_drafts,c.no_drafts);
        std::fprintf(stderr,"FEEDBACK_PROFILE req=%" PRIu64 " tiles=%" PRIu64 " bytes=%" PRIu64 " waits=%" PRIu64 " groups=%" PRIu64 " verified=%" PRIu64 " accepted=%" PRIu64 " sampled=%" PRIu64 " submit_ms=%.3f wait_ms=%.3f reduce_ms=%.3f accept_ms=%.3f snapshot_ms=%.3f kernel_ms=%.3f mass_copy_ms=%.3f hash=%" PRIu64 "\n",
            static_cast<std::uint64_t>(q.request_id),c.tiles,c.bytes,c.waits,c.groups,c.verified,c.accepted,c.sampled,c.submit_ms,c.wait_ms,c.reduce_ms,c.accept_ms,c.snapshot_ms,c.kernel_ms,c.mass_copy_ms,c.hash);
    }
    if (q.output) {q.output->finish(q.request_id,q.p.layerwise_catalog(q.sequence));q.publish();}
    if (q.sequence.window.layer_views.feedback) {
        auto retained=q.sequence.window.layer_views.feedback->funded_copy(std::move(q.retained_feedback_credit));
        q.sequence.window.layer_views.feedback=std::move(retained);
    }
    q.retired=true;
}
void NativeLayerwiseRequest::abort() noexcept {if (impl_ && !impl_->retired) {
    // The private copy stream must drain before any physical grant or native
    // address can retire. A partially rewritten owner is never republished.
    impl_->pressure.reset();
    // Whole-cohort RAII owns the shared storage fence/release.
    if (impl_->graph_epoch) abort_graph_output(impl_->graph_epoch);
    // A grant can have submitted GDN work before the first attention observer
    // sets native_started. Failed ownership must not publish that state even
    // when no attention callback was reached.
    if (impl_->native_started || impl_->physical_grant) impl_->sequence.window.stamp.valid=false;
    try {
        if (impl_->physical_grant) {
            if (impl_->sequence.kv) impl_->close_physical_grant();
            else {
                // Defensive final destruction after a resource owner has
                // already released KV must never dereference the old handle.
                impl_->p.device.synchronize();impl_->sequence.window.stamp.valid=false;
            }
        }
    } catch (...) {impl_->sequence.window.stamp.valid=false;}
    impl_->physical_grant.reset();
    impl_->capture.reset();impl_->credit.reset();
    try {impl_->end_query_workspace();} catch (...) {}
    impl_->native_started=false;impl_->failed=true;
    impl_->admission.reset();
}}
} // namespace ninfer::models::qwen3_5::detail
