// Independent normalized-key producer vs committed Raw mean-index oracle.
// The isolated testflag observer reads actual operands without changing native
// phase/boundary behavior. Normal production attention has no observer hook.
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/execution/attention.h"
#include "cuda_availability.h"
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string_view>

// Defined only by the isolated test-flag attention.cpp object. No normal
// production object or public header exports this observer protocol.
namespace ninfer::models::qwen3_5::execution {
void test_set_normalized_key_observer(void*,void(*)(void*,const Tensor&,
    const MemoryStatisticsShard&,std::int32_t,cudaStream_t));
}

namespace ninfer::models::qwen3_5::detail {
class NativeLayerwiseQueryFixture {
    static void check(bool value,const char* message) {if (!value) throw std::runtime_error(message);}
    struct CapturedKeys {
        std::uint32_t layers,width;
        std::vector<float> values;
        std::vector<bool> seen;
        PinnedHostBuffer staging;
        explicit CapturedKeys(std::uint32_t n,std::uint32_t w)
            :layers(n),width(w),values(std::size_t(n)*w),seen(n),staging(64u<<10) {
            check(std::uint64_t(n)*w*sizeof(float)<=1u<<20,"producer fixture exceeded explicit1MiB expected-key bound");
        }
        void capture(const Tensor& key,const execution::MemoryStatisticsShard& statistics,
            std::int32_t layer,cudaStream_t stream) {
            check(statistics.block_tokens==1 && statistics.first_layer==0 && statistics.key_offset==0 &&
                layer>=0 && std::uint32_t(layer)<layers,"producer observer saw an unexpected native candidate/rank/layer");
            check(!seen[layer] && key.dtype==DType::BF16 && key.ne[2]>=1 && key.ne[2]<=16 &&
                std::uint64_t(key.ne[0])*key.ne[1]==width && key.bytes()<=staging.size(),
                "producer observer did not receive bounded represented normalized target K rows");
            check(key.nb[0]==sizeof(std::uint16_t) && key.nb[1]==key.ne[0]*sizeof(std::uint16_t),
                "producer fixture requires the actual native contiguous BF16 head row");
            CUDA_CHECK(cudaMemcpyAsync(staging.data(),key.data,width*sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto* represented=static_cast<const std::uint16_t*>(staging.data());
            for (std::uint32_t d=0;d<width;++d) {
                const auto bits=std::uint32_t(represented[d])<<16;float value;
                std::memcpy(&value,&bits,sizeof(value));check(std::isfinite(value),"native producer emitted a nonfinite normalized key");
                values[std::size_t(layer)*width+d]=value;
            }
            seen[layer]=true;
        }
    };
    struct NormalizedKeyObserver {
        explicit NormalizedKeyObserver(CapturedKeys& capture) {
            execution::test_set_normalized_key_observer(&capture,[](void* owner,const Tensor& key,
                const execution::MemoryStatisticsShard& statistics,std::int32_t layer,cudaStream_t stream) {
                static_cast<CapturedKeys*>(owner)->capture(key,statistics,layer,stream);
            });
        }
        ~NormalizedKeyObserver() noexcept {execution::test_set_normalized_key_observer(nullptr,nullptr);}
    };
public:
    static void run(const std::filesystem::path& artifact,std::string_view mode) {
        constexpr std::uint32_t A=640,Document=688,E=768,C=768,K=576,G=192;
        constexpr std::uint32_t D=15;
        const bool mtp=mode=="first-layer" || mode=="upstream-global";
        const auto backend=mtp?SpeculativeBackend::Mtp:mode=="dflash2"?SpeculativeBackend::DFlash2:SpeculativeBackend::None;
        check(mtp || mode=="dflash2" || mode=="ordinary","unknown independent-key fixture mode");
        DeviceContext device(0);ninfer::artifact::Reader reader(artifact);
        models::LoadOptions load;load.speculative=backend;
        auto model=materialize_model(plan_load(reader,load,{},rank_tiers(device)),device);
        const execution::Parameters parameters(*model);
        const auto& config=model->config().text;
        const auto layers=config.full_attention_layers;
        const auto width=config.attention->num_key_value_heads*config.attention->head_dim;
        check(layers>=2 && width>0,"key oracle requires a real multi-attention-layer model");
        EngineOptions options;options.max_context=1024;options.prefill_chunk=128;options.max_concurrency=1;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(C);options.cuda_graph_mode=CudaGraphMode::Off;
        options.speculative={};options.speculative.backend=backend;
        options.speculative.draft_tokens=backend==SpeculativeBackend::None?0:D;
        options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;
        if (mtp) options.kvmem.layerwise_mtp_history=mode=="first-layer"
            ?kvmem::LayerwiseMtpHistory::FirstLayer:kvmem::LayerwiseMtpHistory::UpstreamGlobal;
        options.kvmem.selected_tokens=K;options.kvmem.reserve_tokens=G;
        options.kvmem.layerwise_sink_tokens=0;options.kvmem.layerwise_recent_tokens=0;
        options.kvmem.host_bytes=2ull<<30;options.kvmem.layerwise.metadata_bytes=2ull<<30;
        options.context_cache.enabled=false;options.context_cache.device_state_slots=1;
        options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
        options.context_cache.max_private_continuations=1;options.context_cache.max_shared_prefixes=0;
        options.context_cache.max_long_anchors_per_continuation=0;
        auto planner=make_sequence_planner_impl(parameters,device,options,0);
        auto plan=finalize_sequence_plan_impl(std::move(planner),C/64);
        ProgramImpl p(parameters,*plan,device,{},{},nullptr);auto& sequence=p.continuation_states[0];sequence.lane=0;
        auto& request=p.requests[0];const auto state=p.state_store->reserve_reset(p.compute_streams);
        const auto address=p.text_kv_addresses->create_active(C/64,0,p.compute_streams);
        const auto auxiliary=mtp?p.backend_kv_addresses->create_active(C/64+1,0,p.compute_streams):
            decltype(p.backend_kv_addresses->create_active(C/64+1,0,p.compute_streams)){};
        check(bool(state)&&bool(address)&&(!mtp||bool(auxiliary)),"producer oracle cannot reserve native state/address");
        sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,auxiliary};p.refresh_state_views(sequence);
        p.active_continuations[0]=0;p.continuation_slots[0].role=ContinuationSlotRole::Active;p.arm_logprobs(false);
        std::vector<TokenId> ids(E);
        for (std::uint32_t i=0;i<Document;++i) ids[i]=static_cast<TokenId>(10+47*(i/64));
        std::fill(ids.begin()+Document,ids.end(),433);
        const auto setup=[&](std::uint32_t end,std::uint32_t begin,bool query) {
            request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;auto& in=*request.prefill;
            in.prompt_tokens=end;in.cursor=in.base=begin;in.prompt.token_ids.assign(ids.begin(),ids.begin()+end);
            in.initial_mtp_extent=query&&mtp?D:0;
            in.prompt.token_types.resize(end);in.prompt.positions.resize(3*end);
            for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<end;++i) in.prompt.positions[axis*end+i]=i;
            if (query) in.prompt.memory_query=TokenSpan{Document,E-Document};
            sequence.ledger=in.prompt.token_ids;sequence.ledger_frontier=end;
            sequence.prefix_identity.assign(in.prompt);sequence.prefix_digests.assign(in.prompt);
            auto& w=sequence.window;w.query_begin=query?Document:0;w.query_end=query?E:0;
            w.query_capture=w.query_replayed=w.query_replay_active=false;w.query_tokens=0;
            w.query_sums.clear();w.query_selected.clear();w.query_required.clear();for (auto& r:w.query_rows)r.clear();
            p.install_sampling(sequence,request,{});p.activate_layerwise_request(sequence,request,64);
        };
        const auto context=[&] {
            const auto slots=p.state_selectors(sequence);
            execution::ExecutionCore core{device,parameters,p.work,p.state_images->linear(0),
                p.replay_records?&*p.replay_records:nullptr,p.io,p.prefill_hidden,p.prefill_chunk,p.proposal_head,
                p.stage_runtime.get(),p.rope_yarn,p.fast_prefill_kernel,p.mtp_attention_window,p.experts.get()};
            core.memory_statistics=&*p.memory_statistics;
            execution::PrefillContext result{core,p.text_kv_view(sequence),mtp?p.mtp_kv_view(sequence):PagedKVCacheView{},p.decoder->text_kv,p.decoder->mtp_cache(),
                backend==SpeculativeBackend::DFlash2?&*p.dflash:nullptr,sequence.text_kv_valid,nullptr,nullptr,slots.source,slots.destination};
            result.sampling=static_cast<const ops::SamplingConfig*>(p.sampling_config.slice(1,0,1).data);
            result.cache_position_shift=sequence.window.removed_tokens;return result;
        };
        setup(Document,0,false);
        for (std::uint32_t begin=0;begin<A;begin+=64) {
            auto& owner=*sequence.window.layerwise_request;check(owner.admit_prefill(64)==64,"real prefix lost64 literal credit");
            owner.prepare_prefill(begin,64);check(p.prepare_window(sequence,begin,begin+64,false,false),"real prefix preparation failed");
            p.bind_sequence_kv(sequence);auto card=context();p.set_device_i32(p.io.rope_delta,sequence.window.removed_tokens);
            const auto result=execution::prefill_text_chunk(card,ids,64,{},false,&owner.boundary());
            check(result.processed_tokens==64,"real prefix omitted rows");p.commit_memory_statistics(sequence,begin,begin+64);
            sequence.text_kv_valid=sequence.execution_frontier=request.prefill->cursor=begin+64;
            if (mtp) sequence.mtp_kv_valid=begin+64;
            if (backend==SpeculativeBackend::DFlash2) sequence.dflash_context_frontier=begin+64;
            p.commit_sequence_kv(sequence,begin+64,mtp?begin+64:0);owner.accept_prefill(begin,begin+64);
            p.copy_tail(sequence,p.prefill_hidden.slice(1,63,1));p.settle_state_fork(sequence);device.synchronize();
        }
        std::shared_ptr<KvmemPrefixCheckpoint> source=p.capture_memory_checkpoint(sequence);
        sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();request.prefill.reset();
        setup(E,A,true);auto card=context();auto& owner=*sequence.window.layerwise_request;
        auto resources=owner.options().query;resources.envelope=owner.plan().envelope();
        p.begin_layerwise_query(sequence,request,card,sequence.window.layer_views.feedback->output->request,source,std::move(resources));
        auto& query=*request.prefill->layerwise_query;
        for (unsigned steps=0;!query.complete();++steps) {check(steps<4096,"real Query stopped progressing");query.advance(card);}
        check(query.work().projected_rows==std::uint64_t(E-A)*layers,"real Query projection domain changed");
        query.accept();request.prefill->layerwise_query.reset();sequence.execution_frontier=E;
        if (mtp) check(sequence.mtp_draft_count==D && !sequence.mtp_drafts_pending,
            "real Query did not publish the complete native MTP proposal");
        check(sequence.text_kv_valid==E && p.text_kv_addresses->committed_frontier(*address)<E,
            "producer oracle did not create genuine recalled H>L history");
        const auto print_ranges=[&](const char* phase) {
            for (std::size_t rank=0;rank<p.memory_statistics->ranks.size();++rank) {
                DeviceBinding binding(device.rank(rank).device);const auto stream=device.stream_for_rank(rank);
                auto& input=p.memory_statistics->ranks[rank];auto& candidate=p.memory_candidate_statistics->ranks[rank];
                std::array<std::int32_t,4> ranges{};std::int32_t origin=-1;
                CUDA_CHECK(cudaMemcpyAsync(ranges.data(),candidate.ranges.data,sizeof(ranges),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaMemcpyAsync(&origin,candidate.candidate_origin.data,sizeof(origin),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::cout<<"KEY_RANGE phase="<<phase<<" rank="<<rank<<" shared="<<(input.ranges.data==candidate.ranges.data)
                    <<" values="<<ranges[0]<<','<<ranges[1]<<','<<ranges[2]<<','<<ranges[3]
                    <<" origin="<<origin<<" block_tokens="<<candidate.block_tokens<<'\n';
            }
        };
        print_ranges("after-query");
        for (std::uint32_t layer=0;layer<layers;++layer)
            check(sequence.window.statistics->mean_k_tokens(E/64,layer)==0,"new aligned Output block already has accepted MeanK");
        p.copy_round_token();device.synchronize();const auto consumed=p.host_tokens[0];check(consumed>=0,"Query did not sample a real anchor");
        owner.detach_prefill();request.prefill.reset();request.lifecycle=Lifecycle::Active;
        sequence.ledger.push_back(consumed);sequence.ledger_frontier=E+1;
        sequence.prefix_identity.append_generated(1,sequence.rope_delta);sequence.prefix_digests.append_generated(std::span<const TokenId>(&consumed,1),sequence.rope_delta);
        sequence.rebuild_work=runtime::make_prefill_work(0,E,0,0,p.prefill_chunk);sequence.rebuild_tail_begin=0;
        CapturedKeys expected(layers,width);
        const std::array<std::uint32_t,1> lanes{0};const std::array<runtime::RoundBudget,1> budgets{runtime::RoundBudget{64}};
        {
            NormalizedKeyObserver observation(expected);
            const auto frame=mtp?p.decode_mtp_batch(lanes,budgets,nullptr):backend==SpeculativeBackend::DFlash2
                ?p.decode_dflash_batch(lanes,budgets,nullptr):p.decode_ordinary_batch(lanes,budgets,nullptr);
            if (backend==SpeculativeBackend::None)
                check(frame.tokens.size()==1 && sequence.text_kv_valid==E+1,
                    "ordinary native decode did not return one sample after committing its consumed input");
            else check(frame.row_stride==D+1 && frame.row_counts[0]>=1 && sequence.text_kv_valid==E,
                "speculative native verifier changed physical width or accepted rows before Rawresolve");
        }
        print_ranges("after-output-native");
        check(std::all_of(expected.seen.begin(),expected.seen.end(),[](bool seen){return seen;}),"normalized K producer missed an attention layer");
        const std::array<std::uint32_t,1> accepted{1};const std::array<std::uint8_t,1> terminal{1},cancel{0};
        const std::array<std::optional<std::uint32_t>,1> splits{};
        (void)p.resolve_pending_raw(lanes,accepted,terminal,cancel,splits,{},nullptr);
        std::vector<float> actual(width);std::uint64_t mismatches=0,producer_nonzero=0,actual_nonzero=0;float max_error=0;
        for (std::uint32_t layer=0;layer<layers;++layer) {
            check(sequence.window.statistics->mean_k_tokens(E/64,layer)==1,"accepted Output changed the MeanK count domain");
            sequence.window.statistics->mean_k(E/64,layer,actual.data());
            for (std::uint32_t d=0;d<width;++d) {
                const auto value=expected.values[std::size_t(layer)*width+d];producer_nonzero+=value!=0;actual_nonzero+=actual[d]!=0;
                if (actual[d]!=value)++mismatches;max_error=std::max(max_error,std::abs(actual[d]-value));
            }
        }
        std::cout<<"KEY_ORACLE H="<<E<<" A="<<A<<" layers="<<layers<<" width="<<width
            <<" producer_nonzero="<<producer_nonzero<<" raw_nonzero="<<actual_nonzero
            <<" count=1 mismatches="<<mismatches<<" max_abs="<<max_error<<'\n';
        check(producer_nonzero>0,"independent normalized-key producer was identically zero");
        check(mismatches==0,"accepted Raw FP32 MeanK differs from actual normalized preRoPE K producer after fresh Query");
        request.retire();check(p.text_kv_addresses->release_after_deactivate(*address) &&
            (!mtp || p.backend_kv_addresses->release_after_deactivate(*auxiliary)),"producer oracle leaked Native address");sequence.kv.reset();
        check(p.state_store->release(*state),"producer oracle leaked Native state");sequence.state={};
        std::cout<<"PASS real freshQuery128 trueQ80 A640/E768 H>L then actual "<<mode
            <<" physical"<<(backend==SpeculativeBackend::None?1:D+1)<<"/accepted1: represented normalized K row0 exact to accepted FP32/count\n";
    }
};
}
int main(int argc,char** argv) {
    if (argc<2 || argc>3)return 77;
    try {int count=0;const auto status=cudaGetDeviceCount(&count);if(ninfer::test::cuda_unavailable(status)||(status==cudaSuccess&&!count))return 77;
        CUDA_CHECK(status);ninfer::models::qwen3_5::detail::NativeLayerwiseQueryFixture::run(argv[1],argc==3?argv[2]:"ordinary");return 0;}
    catch(const std::exception& error){std::cerr<<"FAIL normalized-key producer oracle: "<<error.what()<<'\n';return 1;}
}
