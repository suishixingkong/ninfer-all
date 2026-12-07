// Actual native Program ownership oracle, separate from the public Engine and
// BF16 feature-transport fixtures. Uses the existing real artifact load path.
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context.h"
#include "kvmem/snapshot.hpp"
#include "cuda_availability.h"
#include "layerwise_pressure_wait.h"
#include <array>
#include <cstring>
#include <iostream>

namespace ninfer::models::qwen3_5::detail {
class NativeLayerwiseQueryFixture {
    static void check(bool ok,const char* text) {if (!ok) throw std::runtime_error(text);}
public:
    static void run(const std::filesystem::path& path,bool pipeline=false,bool multi_gpu=false,bool tensor=false,
        KvCacheStorage storage=KvCacheStorage::BFloat16,bool wrap=false) {
        const std::array<int,2> devices{0,multi_gpu?1:0};
        DeviceContext device(pipeline?std::span<const int>(devices):std::span<const int>(devices).first(1));
        ninfer::artifact::Reader reader(path);
        models::LoadOptions load;load.speculative=SpeculativeBackend::DFlash2;load.ranks=device.size();
        load.tensor_parallel=tensor;if (tensor) load.tensor_split={1.0,1.0};
        auto model=materialize_model(plan_load(reader,load,{},rank_tiers(device)),device);
        const auto native_window=model->config().draft->sliding_window.value_or(0);
        check(!wrap || (native_window && native_window<=3900),"wrap fixture native ring exceeds its explicit8192 context bound");
        const std::uint32_t aligned_tokens=wrap?2*native_window+256:640;
        const auto document_tokens=aligned_tokens+48,query_end=aligned_tokens+80;
        check(aligned_tokens%64==0 && (!wrap || aligned_tokens>2*native_window),
            "wrap fixture must use an aligned source beyond two actual native ring extents");
        const execution::Parameters parameters(*model);
        EngineOptions options;options.max_context=wrap?8192:1024;options.prefill_chunk=128;options.max_concurrency=1;
        options.kv_cache=storage;
        if (pipeline) options.devices={0,multi_gpu?1:0};
        options.tensor_parallel=tensor;options.tensor_split=load.tensor_split;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(768);options.cuda_graph_mode=CudaGraphMode::Off;
        options.speculative.backend=SpeculativeBackend::DFlash2;options.speculative.draft_tokens=1;
        options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;
        options.kvmem.selected_tokens=576;options.kvmem.reserve_tokens=192;
        options.kvmem.layerwise_sink_tokens=0;options.kvmem.layerwise_recent_tokens=0;
        // Explicit finite fixture stress budget, not a production default.
        options.kvmem.host_bytes=2ull<<30;options.kvmem.layerwise.metadata_bytes=2ull<<30;
        options.context_cache.enabled=false;options.context_cache.device_state_slots=1;
        options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
        options.context_cache.max_private_continuations=1;options.context_cache.max_shared_prefixes=0;
        options.context_cache.max_long_anchors_per_continuation=0;
        auto planner=make_sequence_planner_impl(parameters,device,options,0);
        auto plan=finalize_sequence_plan_impl(std::move(planner),12);
        ProgramImpl program(parameters,*plan,device,{},{},nullptr);auto& sequence=program.continuation_states[0];sequence.lane=0;
        const auto state=program.state_store->reserve_reset(program.compute_streams);
        const auto address=program.text_kv_addresses->create_active(12,0,program.compute_streams);
        check(bool(state)&&bool(address),"DFlash CP fixture could not reserve native state/address");
        sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,{}};program.refresh_state_views(sequence);
        auto& request=program.requests[0];program.arm_logprobs(false);
        const auto setup=[&](std::vector<TokenId> ids,std::optional<TokenSpan> query,std::uint32_t begin) {
            request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;auto& staged=*request.prefill;
            staged.prompt_tokens=static_cast<std::uint32_t>(ids.size());staged.cursor=staged.base=begin;
            staged.prompt.token_ids=std::move(ids);staged.prompt.token_types.resize(staged.prompt_tokens);
            staged.prompt.positions.resize(std::size_t(staged.prompt_tokens)*3);
            for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<staged.prompt_tokens;++i)
                staged.prompt.positions[axis*staged.prompt_tokens+i]=i;
            staged.prompt.memory_query=query;sequence.ledger=staged.prompt.token_ids;
            sequence.ledger_frontier=staged.prompt_tokens;sequence.prefix_identity.assign(staged.prompt);sequence.prefix_digests.assign(staged.prompt);
            // This private fixture replaces the request directly. Mirror the
            // real restore_memory_history request-local Query reset before
            // activate_layerwise_request; accepted CP feedback/index stay owned.
            const auto range=program.memory_query_span(staged.prompt);auto& window=sequence.window;
            window.query_begin=static_cast<std::uint32_t>(range.begin);window.query_end=static_cast<std::uint32_t>(range.begin+range.count);
            window.query_capture=false;window.query_replayed=false;window.query_replay_active=false;
            window.query_tokens=0;window.query_sums.clear();window.query_selected.clear();window.query_required.clear();
            for (auto& rows:window.query_rows) rows.clear();
            program.install_sampling(sequence,request,{});program.activate_layerwise_request(sequence,request,0);
        };
        const auto retire=[&] {
            if (sequence.window.layerwise_request) sequence.window.layerwise_request->retire();
            sequence.window.layerwise_request.reset();request.prefill.reset();request.lifecycle=Lifecycle::Empty;
        };
        const auto context=[&] {
            const auto slots=program.state_selectors(sequence);
            execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),
                program.replay_records?&*program.replay_records:nullptr,program.io,program.prefill_hidden,
                program.prefill_chunk,program.proposal_head,program.stage_runtime.get(),program.rope_yarn,
                program.fast_prefill_kernel,program.mtp_attention_window,program.experts.get()};
            core.memory_statistics=&*program.memory_statistics;
            execution::PrefillContext result{core,program.text_kv_view(sequence),{},program.decoder->text_kv,
                program.decoder->mtp_cache(),&*program.dflash,sequence.text_kv_valid,nullptr,nullptr,slots.source,slots.destination};
            result.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
            result.cache_position_shift=sequence.window.removed_tokens;return result;
        };
        const auto ordinary=[&](std::uint32_t begin,std::uint32_t count,bool final) {
            auto& owner=*sequence.window.layerwise_request;auto& staged=*request.prefill;
            check(ninfer::test::admit_layerwise_prefill(owner,count)==count,"DFlash ordinary prefix lost complete Window credit");owner.prepare_prefill(begin,count);
            check(program.prepare_window(sequence,begin,begin+count,false,false),"DFlash ordinary native preparation failed");
            program.bind_sequence_kv(sequence);auto card=context();card.text_kv_base=begin;
            program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            auto result=execution::prefill_text_chunk(card,staged.prompt.token_ids,count,{},final,&owner.boundary());
            check(result.processed_tokens==count,"DFlash ordinary prefix omitted native rows");
            program.commit_memory_statistics(sequence,begin,begin+count);
            sequence.text_kv_valid=sequence.execution_frontier=staged.cursor=begin+count;
            sequence.dflash_context_frontier=begin+count;
            program.commit_sequence_kv(sequence,sequence.text_kv_valid,0);owner.accept_prefill(begin,begin+count);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,execution::dimension(count)-1,1));
            program.settle_state_fork(sequence);device.synchronize();
            check(sequence.dflash_context_floor==0,"literal zero recent bands cropped the independent draft ring");
        };
        const auto raw=[&] {
            std::vector<std::uint8_t> bytes;kvmem::SnapshotWriter writer([&](const void* data,std::size_t n) {
                const auto* p=static_cast<const std::uint8_t*>(data);bytes.insert(bytes.end(),p,p+n);
            });sequence.window.statistics->snapshot_write(writer);return bytes;
        };
        const auto validate_state=[&](const KvmemPrefixCheckpoint& cp) {
            check(bool(cp.state),"strong DFlash CP unexpectedly demoted its explicit stress image");
            PinnedHostBuffer staging(std::min<std::size_t>(cp.state_bytes(),64u<<10));
            const auto slot=program.state_store->physical_slot(sequence.state.write);
            for (std::size_t begin=0;begin<cp.state_bytes();) {
                const auto n=std::min(staging.size(),cp.state_bytes()-begin);
                program.state_images->copy_to_host_range(slot,begin,{static_cast<std::byte*>(staging.data()),n},program.compute_streams);
                device.synchronize();check(std::memcmp(staging.data(),static_cast<const std::byte*>(cp.state->data())+begin,n)==0,
                    "old CP failed exact native GDN/hidden/OWN cyclic K/V restoration");begin+=n;
            }
        };
        const auto restore=[&](const std::shared_ptr<KvmemPrefixCheckpoint>& cp) {
            retire();PreparedPromptData original;original.token_ids=cp->prefix;original.token_types.resize(cp->prefix.size());
            original.positions.resize(cp->prefix.size()*3);
            for (std::size_t axis=0;axis<3;++axis) for (std::size_t i=0;i<cp->prefix.size();++i) original.positions[axis*cp->prefix.size()+i]=static_cast<std::int32_t>(i);
            sequence.ledger=cp->prefix;sequence.prefix_identity.assign(original);sequence.prefix_digests.assign(original);
            program.restore_memory_prefix(sequence,*cp,true,false);
            sequence.execution_frontier=sequence.text_kv_valid;sequence.ledger_frontier=sequence.ledger.size();
            check(sequence.dflash_context_frontier==cp->prefix.size() && sequence.dflash_context_floor==0,
                "restored native draft ring lost its exact independent logical frontier");validate_state(*cp);
            check(sequence.window.layer_views.provenance_digest()==cp->layer_view_digest,"old CP restored different target layer maps");
        };
        // Independent storage invariant at both real wrap boundaries. Native
        // CyclicKVCache assigns p to p%capacity; advancing64 from a multiple of
        // capacity may replace only physical rows[0,64), across every K/V
        // head/layer. This checks actual GPU bytes, not the manual frontier.
        const auto verify_wrap=[&](const KvmemPrefixCheckpoint& before) {
            const auto& layout=program.state_images->host_layout();
            check(layout.spec.dflash_local && layout.dflash_local_k && layout.dflash_local_v &&
                layout.spec.dflash_local->capacity==native_window && before.state,
                "native StateImage does not own the artifact's actual cyclic ring");
            const auto& spec=*layout.spec.dflash_local;
            const auto row_bytes=std::size_t(spec.head_dim)*sizeof(std::uint16_t);
            const auto padded=layout.dflash_local_layer_bytes/(std::size_t(spec.kv_heads)*row_bytes);
            check(padded>=native_window && before.prefix.size()%native_window==0,
                "independent wrap oracle has a wrong native plane/absolute-position extent");
            PinnedHostBuffer staging(64u<<10);const auto slot=program.state_store->physical_slot(sequence.state.write);
            std::cout<<"wrap oracle H="<<before.prefix.size()<<" native_window="<<native_window
                <<" retained_native_image_bytes="<<before.state_bytes()<<" readback_staging_bytes="<<staging.size()<<'\n';
            for (const auto& region:{*layout.dflash_local_k,*layout.dflash_local_v})
                for (std::uint32_t layer=0;layer<spec.layers;++layer) {
                    bool changed=false;
                    for (std::int32_t head=0;head<spec.kv_heads;++head) {
                        const auto base=region.offset+layer*layout.dflash_local_layer_bytes+
                            std::size_t(head)*padded*row_bytes;
                        for (std::size_t row=0;row<padded;) {
                            const auto rows=std::min(padded-row,staging.size()/row_bytes);
                            check(rows!=0,"native ring row exceeds explicit64KiB wrap readback bound");
                            program.state_images->copy_to_host_range(slot,base+row*row_bytes,
                                {static_cast<std::byte*>(staging.data()),rows*row_bytes},program.compute_streams);
                            device.synchronize();
                            for (std::size_t r=0;r<rows;++r) {
                                const bool same=std::memcmp(static_cast<const std::byte*>(staging.data())+r*row_bytes,
                                    static_cast<const std::byte*>(before.state->data())+base+(row+r)*row_bytes,row_bytes)==0;
                                if (row+r<64) changed|=!same;
                                else check(same,"native wrap modified an unaddressed cyclic physical row");
                            }
                            row+=rows;
                        }
                    }
                    check(changed,"actual native wrap did not overwrite any addressed K/V row in a layer");
                }
        };
        std::vector<TokenId> document(document_tokens);
        for (std::size_t i=0;i<document.size();++i) document[i]=static_cast<TokenId>(10+47*(i/64));
        setup(document,{},0);std::shared_ptr<KvmemPrefixCheckpoint> aligned;
        std::uint32_t wrap_checks=0;
        for (std::uint32_t begin=0;begin<document_tokens;) {
            std::shared_ptr<KvmemPrefixCheckpoint> wrap_before;
            if (wrap && (begin==native_window || begin==2*native_window))
                wrap_before=program.capture_memory_checkpoint(sequence);
            const auto count=std::min(64u,document_tokens-begin);ordinary(begin,count,false);begin+=count;
            if (wrap_before) {check(count==64,"wrap oracle requires the exact native64 append");verify_wrap(*wrap_before);++wrap_checks;}
            if (begin==aligned_tokens) aligned=program.capture_memory_checkpoint(sequence);
        }
        check(!wrap || wrap_checks==2,"real document did not traverse both actual native ring wrap boundaries");
        check(bool(aligned),"actual accepted document missed its exact aligned native source");retire();
        const auto query=[&](TokenId token)->std::shared_ptr<KvmemPrefixCheckpoint> {
            restore(aligned);auto input=document;input.resize(query_end,token);
            setup(std::move(input),TokenSpan{document_tokens,32},aligned_tokens);
            std::shared_ptr<KvmemPrefixCheckpoint> source=program.capture_memory_checkpoint(sequence);auto card=context();
            auto& native=*sequence.window.layerwise_request;auto resources=native.options().query;resources.envelope=native.plan().envelope();
            program.begin_layerwise_query(sequence,request,card,sequence.window.layer_views.feedback->output->request,source,std::move(resources));
            auto& execution=*request.prefill->layerwise_query;
            for (unsigned steps=0;!execution.complete();++steps) {check(steps<4096,"DFlash layer-major Query stopped making progress");execution.advance(card);}
            check(execution.work().projected_rows==80*model->config().text.full_attention_layers && execution.probe_work().evaluated_rows==0,
                "DFlash Query repeated target projection or ran an MTP probe");
            execution.accept();request.prefill->layerwise_query.reset();sequence.execution_frontier=query_end;
            check(sequence.dflash_context_frontier==query_end && sequence.dflash_context_floor==0,"fresh target taps did not finish their independent native ring");
            return std::shared_ptr<KvmemPrefixCheckpoint>(program.capture_memory_checkpoint(sequence));
        };
        auto old=query(10);const auto old_raw=raw();const auto old_maps=old->layer_view_digest;
        const auto next=[&] {
            auto ids=old->prefix;ids.push_back(911);retire();setup(std::move(ids),{},query_end);ordinary(query_end,1,true);
            std::vector<std::byte> logits(program.io.logits.slice(1,0,1).bytes());
            CUDA_CHECK(cudaMemcpyAsync(logits.data(),program.io.logits.data,logits.size(),cudaMemcpyDeviceToHost,device.stream));device.synchronize();
            return logits;
        };
        const auto control=next();check(std::any_of(control.begin(),control.end(),[](auto b){return b!=std::byte{};}),"native next-logits control was a constant zero buffer");
        auto branch=query(433);
        const auto host=plan_host_kv_page_layout(program.text_kv_pages->physical_pool().geometry());
        std::vector<std::byte> before(host.page_stride),after(host.page_stride);
        old->canonical_source->records.at(aligned_tokens/64).read(0,before.data(),before.size());
        branch->canonical_source->records.at(aligned_tokens/64).read(0,after.data(),after.size());
        std::uint32_t changed_old_upper=0;
        const auto& planes=old->canonical_source->descriptor.layout.planes;
        for (std::size_t p=0;p<planes.size();++p) if (planes[p].kind==kvmem::PayloadPlaneKind::Key && planes[p].layer>3) {
            bool changed=false;for (std::uint32_t h=0;h<planes[p].head_count;++h) {
                const auto offset=planes[p].offset+h*host.planes[p].head_payload_bytes;
                changed|=std::memcmp(before.data()+offset,after.data()+offset,48*(host.planes[p].head_payload_bytes/64))!=0;
            }
            changed_old_upper+=changed;
        }
        check(changed_old_upper>0,"new Query fixture did not rewrite any old-token upper-layer native K");
        restore(old);check(raw()==old_raw && sequence.window.layer_views.provenance_digest()==old_maps,
            "old postQuery CP lost exact Raw FP32 k_sum/count or complete layer maps");
        const auto& pool=program.text_kv_pages->physical_pool();PinnedHostBuffer readback(host.page_stride);
        for (std::size_t local=0;local<sequence.window.layer_views.target.front().pages.size();++local) {
            const std::array page{program.text_kv_addresses->physical_page(*address,static_cast<std::uint32_t>(local))};
            const std::array output{static_cast<std::byte*>(readback.data())};pool.copy_to_host_records(page,output,{},host,program.compute_streams);device.synchronize();
            for (std::size_t p=0;p<planes.size();++p) {
                const auto& map=sequence.window.layer_views.layer(planes[p].layer);const auto id=map.pages.at(local);
                old->canonical_source->records.at(id).read(0,before.data(),before.size());
                for (std::uint32_t h=0;h<planes[p].head_count;++h) {
                    const auto offset=planes[p].offset+h*host.planes[p].head_payload_bytes;
                    const auto n=old->canonical_source->valid_tokens.at(id)*(host.planes[p].head_payload_bytes/64);
                    check(std::memcmp(static_cast<const std::byte*>(readback.data())+offset,before.data()+offset,n)==0,
                        "old postQuery CP did not restore actual native target stripes");
                }
            }
        }
        check(next()==control,"restored postQuery native GDN/OWN-ring/target maps changed same-width next logits");
        std::cout<<"fixture Host logical_live_CP_native_image_bytes="
            <<aligned->state_bytes()+old->state_bytes()+branch->state_bytes()
            <<" raw_expected_bytes="<<old_raw.size()<<" native_plane_comparison_bytes="<<before.size()+after.size()
            <<" pinned_native_page_readback_bytes="<<readback.size()<<" logits_expected_bytes="<<control.size()
            <<" source_account_charged_bytes="<<program.layerwise_source_account->charged_bytes()<<'\n';
        retire();aligned.reset();old.reset();branch.reset();
        check(program.text_kv_addresses->release_after_deactivate(*address),"strong DFlash CP fixture leaked native address");sequence.kv.reset();
        check(program.state_store->release(*state),"strong DFlash CP fixture leaked native state");sequence.state={};
        std::cout<<"PASS real DFlash2 ranks="<<device.size()<<" target_storage="<<static_cast<unsigned>(storage)
            <<" native_window="<<native_window<<" wrap="<<wrap<<" wrap_byte_oracles="<<wrap_checks
            <<" CP"<<aligned_tokens<<" -> Query80/CP"<<query_end
            <<" -> changedQuery32/oldtail48 -> oldCP: "<<changed_old_upper
            <<" old upper-layer K blocks rewritten; native OWN ring/GDN/target stripes + RawFP32/maps exact; next logits bit-identical; finite2GiB explicit fixture resources\n";
    }
};
}
int main(int argc,char** argv) {
    const std::string_view mode=argc>=3?std::string_view(argv[2]):"single";
    if (argc<2 || argc>5 || (mode!="single" && mode!="pipeline" && mode!="multi-gpu" && mode!="tensor")) return 77;
    try {int count=0;const auto status=cudaGetDeviceCount(&count);if (ninfer::test::cuda_unavailable(status)||(status==cudaSuccess&&!count)) return 77;
        CUDA_CHECK(status);const bool tensor=mode=="tensor";
        auto storage=ninfer::KvCacheStorage::BFloat16;
        if (argc>=4) {
            const std::string_view format=argv[3];
            if (format=="k8v4") storage=ninfer::KvCacheStorage::Fp8KeyNvfp4Value;
            else if (format=="rk2v4-e8") storage=ninfer::KvCacheStorage::RotatedE8RootKeyInt4Value;
            else if (format!="bf16") throw std::invalid_argument("DFlash CP format must be bf16, k8v4 or rk2v4-e8");
        }
        const bool wrap=argc==5 && std::string_view(argv[4])=="--wrap";
        if (argc==5 && !wrap) return 77;
        ninfer::models::qwen3_5::detail::NativeLayerwiseQueryFixture::run(argv[1],mode!="single",
            mode=="multi-gpu" || tensor,tensor,storage,wrap);return 0;}
    catch (const std::exception& e) {std::cerr<<"FAIL DFlash2 native checkpoint: "<<e.what()<<'\n';return 1;}
}
