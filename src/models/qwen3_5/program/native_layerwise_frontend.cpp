#include "models/qwen3_5/program/native_layerwise_media.h"
#include "models/qwen3_5/program/native_layerwise_staging.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/frontend/layerwise_query_policy.h"
#include <cstdio>
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/native_mtp_boundary.h"
#include "models/qwen3_5/program/native_dflash_features.h"
#include "ninfer/request.h"
#include <atomic>
#include <limits>

namespace ninfer::models::qwen3_5::detail {
namespace {
std::atomic<std::uint64_t> next_request_identity{1};
std::uint64_t fresh_request_identity() {
    auto value=next_request_identity.load(std::memory_order_relaxed);
    for (;;) {
        if (value==UINT64_MAX) throw std::overflow_error("native layerwise request identities exhausted");
        if (next_request_identity.compare_exchange_weak(value,value+1,std::memory_order_relaxed)) return value;
    }
}
}
TokenSpan ProgramImpl::memory_query_span(const PreparedPromptData& prompt) const {
    if (kvmem_options.recall_strategy==kvmem::RecallStrategy::Layerwise)
        return layerwise_token_span(layerwise_effective_query(prompt));
    return bounded_memory_query(prompt,kvmem_options.query_max_tokens);
}

LayerwisePromptPolicy ProgramImpl::layerwise_policy_at_source(const PreparedPromptData& prompt,
    std::uint32_t /*output_tokens*/,const KvmemPrefixCheckpoint* checkpoint) const {
    std::uint64_t history=0,visible=0;std::optional<KvmemQuerySpan> previous;
    if (checkpoint) {
        history=checkpoint->prefix.size();
        if (!history || history>=prompt.token_ids.size() || !checkpoint->identity.stamp.valid ||
            checkpoint->identity.stamp.frontier!=history || checkpoint->state_bytes()!=state_images->host_layout().image_bytes ||
            !std::equal(checkpoint->prefix.begin(),checkpoint->prefix.end(),prompt.token_ids.begin()) ||
            !checkpoint->prefix_identity.matches(prompt,history))
            throw std::logic_error("layerwise request lacks its exact sealed native checkpoint prefix");
        if (!checkpoint->layer_views.active() ||
            checkpoint->layer_views.provenance_digest()!=checkpoint->layer_view_digest)
            throw std::logic_error("layerwise checkpoint has no complete immutable layer-view provenance");
        visible=checkpoint->layer_views.validate(static_cast<std::uint32_t>(history));
        if (checkpoint->layer_views.feedback) previous=checkpoint->layer_views.feedback->original_query;
    }
    // A rolling decode keeps output out of the resident append fit calculation.
    return finalize_layerwise_query_source(prompt,previous,history,visible,checkpoint!=nullptr,
        kvmem_window_tokens,64,0);
}

kvmem::LayerwiseRequestEnvelope ProgramImpl::layerwise_envelope(const PreparedPromptData& prompt,
    std::uint32_t output_tokens) const {
    const bool keep=prompt.layerwise_policy && prompt.layerwise_policy->bound && prompt.layerwise_policy->keep_selected;
    return layerwise_envelope(prompt,output_tokens,memory_query_span(prompt),keep);
}

kvmem::LayerwiseRequestEnvelope ProgramImpl::layerwise_envelope(const PreparedPromptData& prompt,
    std::uint32_t output_tokens,TokenSpan query,bool keep_selected) const {
    kvmem::LayerwiseRequestEnvelope result;
    result.prompt_end=prompt.token_ids.size();result.block_tokens=64;
    result.generation_tokens = kvmem_options.reserve_tokens;
    if (!result.prompt_end || result.prompt_end > capacity)
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "layerwise prompt exceeds the logical context");
    // The last sampled token can be returned without a KV write at the logical limit.
    result.output_tokens = std::min<std::uint64_t>(output_tokens, capacity - result.prompt_end);
    // The output span bounds logical feedback storage. Physical append uses
    // Gen and resident-only Pressure during prefill, import and decode.
    result.rolling_active_window = true;
    if (keep_selected) result.prefill_window=kvmem::LayerwiseWindowPolicy::KeepSelected;
    if (query.count) {
        if (query.begin>result.prompt_end || query.count>result.prompt_end-query.begin)
            throw std::invalid_argument("layerwise Query span is outside its complete native prompt");
        if (query.count>result.generation_tokens)
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                "complete explicit layerwise Query exceeds generation reserve");
        result.query=kvmem::QueryRange{query.begin,query.begin+query.count};
        validate_layerwise_media(prompt);
        result.replay=kvmem::QueryRange{layerwise_media_replay_begin(prompt,query.begin,64),result.prompt_end};
    }
    try {
        const kvmem::LayerwiseWindowPlan validate(result,kvmem_window_tokens);
        if (const auto evaluation=validate.query_evaluation()) {
            const auto budget=validate.selection_budget(evaluation->begin);
            if (evaluation->begin>=budget)
                kvmem::validate_layerwise_selection_bands(layerwise_keep_bands,64,budget);
        }
    } catch (const kvmem::MemoryError& error) {
        if (error.code()!=kvmem::MemoryErrorCode::BudgetExceeded &&
            error.code()!=kvmem::MemoryErrorCode::InvalidPlan) throw;
        throw RequestError(RequestErrorKind::ContextLengthExceeded,error.what());
    }
    return result;
}

void ProgramImpl::bind_layerwise_request_source(PreparedPromptData& prompt,std::uint32_t output_tokens,
    const KvmemPrefixCheckpoint* checkpoint) const {
    auto policy=layerwise_policy_at_source(prompt,output_tokens,checkpoint);
    (void)layerwise_envelope(prompt,output_tokens,layerwise_token_span(policy.effective_query),policy.keep_selected);
    bind_layerwise_query_source(prompt,std::move(policy));
}

void ProgramImpl::activate_layerwise_request(SequenceState& sequence,RequestControl& request,
    std::uint32_t output_tokens) {
    if (kvmem_options.recall_strategy!=kvmem::RecallStrategy::Layerwise) return;
    if (!request.prefill || request.lifecycle!=Lifecycle::Prefilling || !layerwise_query_storage)
        throw std::logic_error("native layerwise activation lacks its immutable input/startup storage");
    const auto& prompt=request.prefill->prompt;
    auto envelope=layerwise_envelope(prompt,output_tokens);
    const kvmem::LayerwiseWindowPlan window(envelope,kvmem_window_tokens);
    if (prompt.layerwise_policy && prompt.layerwise_policy->bound && prompt.layerwise_policy->exact_source &&
        (prompt.layerwise_policy->source_history!=sequence.text_kv_valid || !sequence.kv ||
         prompt.layerwise_policy->source_visible!=text_kv_addresses->committed_frontier(sequence.kv->text)))
        throw std::logic_error("native activation differs from its finalized actual checkpoint extent");
    if (const auto evaluation=window.query_evaluation();evaluation && sequence.text_kv_valid>evaluation->begin)
        throw std::logic_error("native Query admission retained history beyond its aligned source ceiling");
    const auto& limits=kvmem_options.layerwise;kvmem::validate_layerwise_options(limits);
    NativeLayerwiseRequestOptions options;
    options.prefill=native_layerwise_prefill_options(kvmem_options.selected_tokens,kvmem_options.reserve_tokens);
    options.output.scope=kvmem_options.layerwise_sample_thinking
        ?kvmem::LayerwiseOutputScope::All:kvmem::LayerwiseOutputScope::NonThinking;
    options.sink_blocks=layerwise_keep_bands.sink_blocks;options.recent_blocks=layerwise_keep_bands.recent_blocks;
    // The finite retained metadata envelope is partitioned explicitly: source
    // versions keep3/4, feedback/private reducers1/8, frozen request index1/8.
    // Canonical native records retain their original shared H/D charge.
    const auto transient=limits.metadata_bytes/8;
    if (!transient) throw std::length_error("native layerwise metadata budget is too small");
    options.feedback_host_bytes=transient;options.query.frozen_index_host_bytes=transient;
    options.query.source_versions_host_bytes=limits.metadata_bytes-2*transient;
    options.query.envelope=envelope;options.query.selected_tokens=kvmem_options.selected_tokens;
    options.query.sink_blocks=options.sink_blocks;options.query.recent_blocks=options.recent_blocks;
    options.query.borrow_program_buffers=true;
    options.query.activation.host_bytes=limits.activation_ram_bytes;
    options.query.activation.disk_bytes=limits.activation_disk_bytes;
    options.query.activation.disk_directory=kvmem_options.disk_path;
    options.query.activation.metadata_host_bytes=limits.activation_metadata_bytes;
    const auto effective_query_chunk = layerwise_query_chunk
        ? layerwise_query_chunk
        : native_query_tile_capacity(prefill_chunk);
    options.query.activation.max_tile_tokens = effective_query_chunk;
    auto projection_staging=std::uint64_t(0);
    if (const auto evaluation=window.query_evaluation()) {
        const auto chunk=native_layerwise_request_query_chunk(effective_query_chunk,evaluation->end-evaluation->begin);
        projection_staging=native_layerwise_query_projection_bytes(
            parameters.model.config().text,chunk,parameters.text.tensor_parallel(),
            static_cast<std::uint32_t>(device.size()),prompt.has_media()?3u:1u,
            speculative_backend==SpeculativeBackend::DFlash2);
    }
    const auto graph_staging=layerwise_graph_feedback?layerwise_graph_feedback->staging_bytes():0;
    if (graph_staging>=limits.staging_bytes)
        throw std::length_error("native graph control staging exhausts explicit transfer resources");
    const auto transfer_budget=limits.staging_bytes-graph_staging;
    if (projection_staging>=transfer_budget)
        throw std::length_error("native Query projection leaves no admitted KV/state staging space");
    options.query.activation.staging_host_bytes=projection_staging;
    options.query.transfer_staging_host_bytes=transfer_budget-projection_staging;
    const auto query=memory_query_span(prompt);
    prepare_memory_statistics(sequence,static_cast<std::uint32_t>(query.begin),
        static_cast<std::uint32_t>(query.begin+query.count),static_cast<std::uint32_t>(prompt.token_ids.size()));
    begin_layerwise_request(sequence,request,fresh_request_identity(),std::move(envelope),std::move(options));
    auto& native=*sequence.window.layerwise_request;
    (void)native.prepare_import_start();
    if (kvmem_options.verify_transfers) {
        const auto* policy=prompt.layerwise_policy.get();
        const auto raw=layerwise_original_query(prompt);
        const auto effective=layerwise_effective_query(prompt);
        const auto evaluation=window.query_evaluation();
        const auto mode=layerwise_reselect(prompt);
        const char* name=mode==KvmemReselect::Force?"force":mode==KvmemReselect::Off?"off":"auto";
        std::fprintf(stderr,"KVMEM_LAYERWISE_QUERY_POLICY raw=%u raw_begin=%llu raw_end=%llu effective=%u effective_begin=%llu effective_end=%llu eval_begin=%llu eval_end=%llu source_h=%llu source_l=%llu actual_h=%u actual_l=%u reselect=%s prefill=%s exact_native=%u previous_span_match=%u auto_skip=%u\n",
            unsigned(bool(raw)),(unsigned long long)(raw?raw->begin:0),(unsigned long long)(raw?raw->end:0),
            unsigned(bool(effective)),(unsigned long long)(effective?effective->begin:0),(unsigned long long)(effective?effective->end:0),
            (unsigned long long)(evaluation?evaluation->begin:0),(unsigned long long)(evaluation?evaluation->end:0),
            (unsigned long long)(policy?policy->source_history:0),(unsigned long long)(policy?policy->source_visible:0),
            unsigned(sequence.text_kv_valid),unsigned(sequence.kv?text_kv_addresses->committed_frontier(sequence.kv->text):0),
            name,policy && policy->keep_selected?"keep-selected":"pressure",unsigned(policy && policy->exact_source),
            unsigned(policy && policy->previous_query_match),unsigned(mode==KvmemReselect::Auto && raw && !effective));
    }
    if (speculative_backend==SpeculativeBackend::Mtp && sequence.text_kv_valid &&
        sequence.text_kv_valid<prompt.token_ids.size()) {
        const bool query_boundary=native.query_due() && native.query_refresh_required();
        if (!query_boundary) {
            const auto selectors=state_selectors(sequence);
            execution::PrefillContext bridge{
                {device,parameters,work,state_images->linear(0),replay_records?&*replay_records:nullptr,
                 io,prefill_hidden,prefill_chunk,proposal_head,stage_runtime.get(),rope_yarn,
                 fast_prefill_kernel,mtp_attention_window,experts.get()},
                text_kv_view(sequence),mtp_kv_view(sequence),decoder->text_kv,decoder->mtp_cache(),
                nullptr,sequence.text_kv_valid,nullptr,nullptr,selectors.source,selectors.destination};
            const auto last=sequence.text_kv_valid-1;const auto rows=prompt.token_ids.size();
            const std::array<std::int32_t,3> rope{prompt.positions.at(last),prompt.positions.at(rows+last),prompt.positions.at(2*rows+last)};
            mark_workspace_usage(workspace_plan.mtp_prefill);
            Tensor visual;const Tensor* next_embedding=nullptr;
            if (prompt.token_types.at(sequence.text_kv_valid)!=0) {
                if (!request.prefill->vision) throw std::logic_error("visual MTP boundary has no native Vision session");
                const auto chunk=request.prefill->vision->prepare_chunk(sequence.text_kv_valid,1);
                if (!chunk.control) throw std::logic_error("visual MTP boundary lost its native media control");
                const auto& indices=chunk.control->scatter_indices;
                const auto found=std::lower_bound(indices.begin(),indices.end(),static_cast<std::int32_t>(sequence.text_kv_valid));
                if (found==indices.end() || *found!=static_cast<std::int32_t>(sequence.text_kv_valid))
                    throw std::logic_error("visual MTP boundary has no matching native embedding column");
                visual=request.prefill->vision->bridge_column(chunk,static_cast<std::int32_t>(found-indices.begin()));
                next_embedding=&visual;
            }
            NativeLayerwiseMtpBoundary::rebuild(*this,sequence,bridge,prompt.token_ids[sequence.text_kv_valid],rope,false,next_embedding);
        }
        // Refresh owns its private COW boundary after whole-Query admission;
        // ordinary/no-refresh has just completed the original native bridge.
        request.prefill->mtp_bridge=MtpBridgeMode::None;
    }
}
} // namespace ninfer::models::qwen3_5::detail
