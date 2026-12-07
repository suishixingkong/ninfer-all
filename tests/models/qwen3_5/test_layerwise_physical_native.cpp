// Lower-level physical contract stress on a real loaded dense model. This is
// not a public nonrolling reachability, natural acceptance or quality test.
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/native_mtp_boundary.h"
#include "models/qwen3_5/program/planning/prefill_contract.h"
#include "runtime/engine/model_instance.h"
#include "kvmem/snapshot.hpp"
#include "cuda_availability.h"
#include "layerwise_pressure_wait.h"
#include <array>
#include <cstring>
#include <iostream>
#include <string_view>

namespace ninfer::models::qwen3_5::detail {
class NativeLayerwiseQueryFixture {
    static void check(bool value,const char* message) {if (!value) throw std::runtime_error(message);}
    struct Proof {
        std::shared_ptr<KvmemPrefixCheckpoint> checkpoint;
        std::vector<std::uint8_t> raw,feedback;
        std::vector<float> means;
        std::vector<std::byte> native_state;
        std::vector<std::vector<std::byte>> canonical;
        frontend::Sha256Digest digest{};
    };
public:
    static void run(const std::filesystem::path& artifact,std::string_view mode,std::string_view test) {
        constexpr std::uint32_t C=256,G=64,K=C-G,D=15,Prefix=64,Near=C-1;
        constexpr std::uint64_t FixtureReadbackLimit=1ull<<30;
        const bool mtp=mode!="dflash2";
        const auto backend=mtp?SpeculativeBackend::Mtp:SpeculativeBackend::DFlash2;
        const auto policy=mode=="upstream-global"?kvmem::LayerwiseMtpHistory::UpstreamGlobal:
            mtp?kvmem::LayerwiseMtpHistory::FirstLayer:kvmem::LayerwiseMtpHistory::Unspecified;
        DeviceContext device(0);ninfer::artifact::Reader reader(artifact);
        models::LoadOptions load;load.speculative=backend;
        auto model=materialize_model(plan_load(reader,load,{},rank_tiers(device)),device);
        const execution::Parameters parameters(*model);
        check(model->config().text.full_attention_layers>=2,"physical proof requires an actual multi-attention-layer model");
        EngineOptions options;options.max_context=1024;options.prefill_chunk=64;options.max_concurrency=1;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(C);options.cuda_graph_mode=CudaGraphMode::Off;
        options.speculative.backend=backend;options.speculative.draft_tokens=D;
        options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;options.kvmem.layerwise_mtp_history=policy;
        options.kvmem.selected_tokens=K;options.kvmem.reserve_tokens=G;
        options.kvmem.layerwise_sink_tokens=0;options.kvmem.layerwise_recent_tokens=0;
        options.kvmem.host_bytes=2ull<<30;options.kvmem.layerwise.metadata_bytes=2ull<<30;
        options.context_cache.enabled=false;options.context_cache.device_state_slots=1;
        options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
        options.context_cache.max_private_continuations=1;options.context_cache.max_shared_prefixes=0;
        options.context_cache.max_long_anchors_per_continuation=0;
        auto planner=make_sequence_planner_impl(parameters,device,options,0);
        // The native one-lane curve permits exactly Main C; retained canonical
        // Host records do not add native page references. Own has C+one block.
        auto plan=finalize_sequence_plan_impl(std::move(planner),C/64);
        ProgramImpl program(parameters,*plan,device,{},{},nullptr);
        if (test=="retention") {
            // Exercise the real Program directory and writer/restore guards. Two
            // fork descriptors refer to the same immutable origin and native image.
            auto& histories=program.memory_histories;
            const auto add=[&](std::size_t slot,std::uint64_t origin,std::uint64_t used) {
                histories[slot].emplace();
                histories[slot]->stamp.session={100+slot,1};
                auto cp=std::make_shared<KvmemPrefixCheckpoint>();
                cp->immutable_origin=origin; cp->last_used=used;
                cp->state=std::make_shared<PinnedHostBuffer>(64);
                program.memory_checkpoint_slot(*histories[slot],KvmemCheckpointKind::Endpoint)=cp;
                return cp;
            };
            auto a=add(0,1,10),alias=add(1,1,12),b=add(2,2,20),c=add(3,3,30);
            alias->state=a->state;
            kvmem::SpillFile spill(std::filesystem::temp_directory_path(),4096);
            auto cold=add(4,4,5);
            cold->cold_state=spill.reserve(64);
            cold->state.reset();
            check(!program.evict_retained_checkpoint(3),"fork alias or cold-only image counted as another hot point");
            check(program.evict_retained_checkpoint(std::nullopt) && !histories[4] && histories[0] && histories[3],
                "byte pressure discarded a newer hot point before an older cold manifest");
            program.requests[0].prefill.emplace();
            program.requests[0].prefill->memory_restore_generation=histories[1]->stamp.session.id;
            program.memory_idle_transfer=std::make_unique<KvmemIdleTransfer>();
            program.memory_idle_transfer->history=2;
            check(program.evict_retained_checkpoint(2) && !histories[3] && histories[0] && histories[1] && histories[2],
                "eviction lost a restore source, its alias, or an in-flight writer");
            check(!program.evict_retained_checkpoint(std::nullopt),"evicted an all-pinned directory");
            program.requests[0].prefill.reset();
            check(program.evict_retained_checkpoint(1) && !histories[0] && !histories[1] && histories[2],
                "released aliases did not leave together");
            program.memory_idle_transfer.reset();
            check(program.evict_retained_checkpoint(std::nullopt) && !histories[2],"released writer never became evictable");
            std::cout<<"PASS unique hot origins, restore and I/O pins, and oldest eligible eviction\n";
            return;
        }
        check(plan->prefill_chunk==64 && program.prefill_chunk==64 && program.prefill_hidden.ne[1]==64,
            "actual Native planner or allocated Prefill rows differ from semantic64; no hidden128 capacity is allowed");
        auto& sequence=program.continuation_states[0];sequence.lane=0;
        auto& request=program.requests[0];
        const auto state=program.state_store->reserve_reset(program.compute_streams);
        const auto address=program.text_kv_addresses->create_active(C/64,0,program.compute_streams);
        auto auxiliary=mtp?program.backend_kv_addresses->create_active(C/64+1,0,program.compute_streams):
            decltype(program.backend_kv_addresses->create_active(C/64+1,0,program.compute_streams)){};
        check(bool(state)&&bool(address)&&(!mtp||bool(auxiliary)),"physical fixture could not reserve actual native state/addresses");
        sequence.state.read=sequence.state.write=*state;
        sequence.kv=SequenceKVBundle{*address,auxiliary};program.refresh_state_views(sequence);
        program.active_continuations[0]=0;program.continuation_slots[0].role=ContinuationSlotRole::Active;
        program.arm_logprobs(false);
        std::vector<TokenId> ids(C+1);
        for (std::uint32_t i=0;i<ids.size();++i) ids[i]=static_cast<TokenId>(10+47*(i/64));
        std::uint64_t request_id=1001;
        kvmem::LayerwiseRequestEnvelope envelope;envelope.prompt_end=Prefix;envelope.block_tokens=64;
        envelope.generation_tokens=G;envelope.output_tokens=C;envelope.rolling_active_window=true;
        NativeLayerwiseRequestOptions owner_options;owner_options.prefill={64,K,G};
        // Match the Program's fixed total-metadata partitions exactly, as the
        // real frontend does; custom fixture accounts cannot enlarge them.
        const auto transient=program.kvmem_options.layerwise.metadata_bytes/8;
        owner_options.feedback_host_bytes=transient;
        owner_options.query.source_versions_host_bytes=program.kvmem_options.layerwise.metadata_bytes-2*transient;
        owner_options.query.frozen_index_host_bytes=transient;owner_options.query.transfer_staging_host_bytes=64ull<<20;
        owner_options.query.envelope=envelope;owner_options.query.selected_tokens=K;
        const auto attach=[&] {
            request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;auto& input=*request.prefill;
            input.prompt_tokens=Prefix;input.cursor=input.base=sequence.text_kv_valid;
            input.prompt.token_ids.assign(ids.begin(),ids.begin()+Prefix);input.prompt.token_types.resize(Prefix);
            input.prompt.positions.resize(3*Prefix);
            for (std::uint32_t a=0;a<3;++a) for (std::uint32_t i=0;i<Prefix;++i) input.prompt.positions[a*Prefix+i]=i;
            program.install_sampling(sequence,request,{});program.prepare_memory_statistics(sequence,0,0,Prefix);
            program.begin_layerwise_request(sequence,request,request_id,envelope,owner_options);
        };
        const auto context=[&] {
            const auto slots=program.state_selectors(sequence);
            execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),
                program.replay_records?&*program.replay_records:nullptr,program.io,program.prefill_hidden,
                program.prefill_chunk,program.proposal_head,program.stage_runtime.get(),program.rope_yarn,
                program.fast_prefill_kernel,program.mtp_attention_window,program.experts.get()};
            core.memory_statistics=&*program.memory_statistics;
            execution::PrefillContext card{core,program.text_kv_view(sequence),mtp?program.mtp_kv_view(sequence):PagedKVCacheView{},
                program.decoder->text_kv,program.decoder->mtp_cache(),mtp?nullptr:&*program.dflash,
                sequence.text_kv_valid,nullptr,nullptr,slots.source,slots.destination};
            card.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
            card.cache_position_shift=sequence.window.removed_tokens;card.mtp_proposal_extent=0;return card;
        };
        const auto raw=[&] {
            std::vector<std::uint8_t> out;kvmem::SnapshotWriter writer([&](const void* p,std::size_t n) {
                const auto* b=static_cast<const std::uint8_t*>(p);out.insert(out.end(),b,b+n);
            });sequence.window.statistics->snapshot_write(writer);return out;
        };
        const auto means=[](const kvmem::RawKvStore& store,std::uint32_t end) {
            std::vector<float> values;
            for (std::uint32_t block=0;std::uint64_t(block)*64<end;++block) {
                const auto expected=std::min(64u,end-block*64);
                for (std::uint32_t layer=0;layer<store.config().n_layer;++layer)
                    check(store.mean_k_tokens(block,layer)==expected,"accepted Mean-K count is wrong");
                const auto part=store.mean_checkpoint(block*64+1);
                check(!part.empty(),"FP32 sum/count oracle must not be an aligned empty checkpoint");
                values.insert(values.end(),part.begin(),part.end());
            }
            for (std::uint32_t layer=0;layer<store.config().n_layer;++layer)
                check(store.mean_k_tokens((end+63)/64,layer)==0,"rejected future block acquired accepted Mean-K");
            return values;
        };
        const auto capture=[&] {
            Proof value;value.raw=raw();value.means=means(*sequence.window.statistics,sequence.text_kv_valid);
            value.checkpoint=program.capture_memory_checkpoint(sequence);auto& cp=*value.checkpoint;
            check(bool(cp.state)&&bool(cp.canonical_source),"physical CP has no complete immutable native source");
            cp.canonical_source->validate();value.digest=cp.layer_view_digest;
            if (cp.layer_views.feedback) cp.layer_views.feedback->append_identity(value.feedback);
            std::uint64_t bytes=cp.state_bytes()+value.raw.size()+value.means.size()*sizeof(float);
            for (const auto& record:cp.canonical_source->records) bytes+=record.size();
            check(bytes<=FixtureReadbackLimit,"physical fixture expected-byte buffers exceed explicit1GiB bound");
            value.native_state.resize(cp.state_bytes());std::memcpy(value.native_state.data(),cp.state->data(),cp.state_bytes());
            for (const auto& record:cp.canonical_source->records) {
                value.canonical.emplace_back(record.size());record.read(0,value.canonical.back().data(),record.size());
            }
            return value;
        };
        const auto immutable=[&](const Proof& value) {
            const auto& cp=*value.checkpoint;cp.canonical_source->validate();
            check(cp.layer_view_digest==value.digest && cp.state_bytes()==value.native_state.size() &&
                std::memcmp(cp.state->data(),value.native_state.data(),value.native_state.size())==0,
                "physical candidate changed immutable CP native state/maps");
            check(means(*cp.canonical_source->mean_index,static_cast<std::uint32_t>(cp.prefix.size()))==value.means,
                "physical candidate changed immutable original FP32 sums/counts");
            std::vector<std::uint8_t> feedback;if (cp.layer_views.feedback) cp.layer_views.feedback->append_identity(feedback);
            check(feedback==value.feedback,"physical candidate changed immutable S/M/N/parser/query identity");
            for (std::size_t id=0;id<value.canonical.size();++id) {
                std::vector<std::byte> bytes(value.canonical[id].size());cp.canonical_source->records[id].read(0,bytes.data(),bytes.size());
                check(bytes==value.canonical[id],"physical candidate changed immutable packed K/V/code/scale record");
            }
        };
        const auto verify_native=[&](const Proof& value) {
            const auto& cp=*value.checkpoint;
            check(raw()==value.raw && sequence.window.layer_views.provenance_digest()==value.digest,
                "accepted/restored CP RawFP32 or layer maps differ");
            const auto slot=program.state_store->physical_slot(sequence.state.write);
            PinnedHostBuffer staging(64u<<10);
            for (std::size_t at=0;at<value.native_state.size();) {
                const auto n=std::min(staging.size(),value.native_state.size()-at);
                program.state_images->copy_to_host_range(slot,at,{static_cast<std::byte*>(staging.data()),n},program.compute_streams);
                device.synchronize();check(std::memcmp(staging.data(),value.native_state.data()+at,n)==0,
                    "actual native GDN/hidden/draft-ring state differs from complete CP");at+=n;
            }
            const auto verify_pool=[&](bool own) {
                auto& pool=own?program.backend_kv_pages->physical_pool():program.text_kv_pages->physical_pool();
                const auto layout=plan_host_kv_page_layout(pool.geometry());PinnedHostBuffer page(layout.page_stride);
                const auto offset=own?program.text_host_kv_page_stride:0;
                const auto plane_base=own?plan_host_kv_page_layout(program.text_kv_pages->physical_pool().geometry()).planes.size():0;
                const auto& pages=own?sequence.window.layer_views.auxiliary_pages:sequence.window.layer_views.target.front().pages;
                for (std::size_t local=0;local<pages.size();++local) {
                    const std::array physical{own?program.backend_kv_addresses->physical_page(*sequence.kv->backend,static_cast<std::uint32_t>(local)):
                        program.text_kv_addresses->physical_page(sequence.kv->text,static_cast<std::uint32_t>(local))};
                    const std::array outputs{static_cast<std::byte*>(page.data())};
                    pool.copy_to_host_records(physical,outputs,{},layout,program.compute_streams);device.synchronize();
                    for (std::size_t pi=0;pi<layout.planes.size();++pi) {
                        const auto& plane=cp.canonical_source->descriptor.layout.planes.at(plane_base+pi);
                        const auto id=own?pages[local]:sequence.window.layer_views.layer(plane.layer).pages.at(local);
                        const auto valid=cp.canonical_source->valid_tokens.at(id);
                        for (std::uint32_t head=0;head<plane.head_count;++head) {
                            const auto at=layout.planes[pi].offset+head*layout.planes[pi].head_payload_bytes;
                            const auto n=valid*(layout.planes[pi].head_payload_bytes/64);
                            check(std::memcmp(static_cast<const std::byte*>(page.data())+at,value.canonical.at(id).data()+offset+at,n)==0,
                                "actual accepted native packed K/V plane differs from original canonical rows");
                        }
                    }
                }
            };
            verify_pool(false);if (mtp) verify_pool(true);immutable(value);
        };
        const auto detach=[&] {
            sequence.window.layerwise_request->detach_prefill();request.prefill.reset();request.lifecycle=Lifecycle::Active;
        };
        attach();sequence.ledger.assign(ids.begin(),ids.begin()+Prefix);sequence.ledger_frontier=Prefix;
        sequence.prefix_identity.assign(request.prefill->prompt);sequence.prefix_digests.assign(request.prefill->prompt);
        {
            auto& owner=*sequence.window.layerwise_request;
            check(ninfer::test::admit_layerwise_prefill(owner,Prefix)==Prefix,"initial native PF64 lost literal credit");owner.prepare_prefill(0,Prefix);
            check(program.prepare_window(sequence,0,Prefix,false,false),"initial native PF64 prepare failed");program.bind_sequence_kv(sequence);
            auto card=context();program.set_device_i32(program.io.rope_delta,0);
            const auto result=execution::prefill_text_chunk(card,ids,Prefix,{},false,&owner.boundary());
            check(result.processed_tokens==Prefix,"initial actual native prefix omitted rows");
            program.commit_memory_statistics(sequence,0,Prefix);sequence.text_kv_valid=sequence.execution_frontier=Prefix;
            if (mtp) sequence.mtp_kv_valid=Prefix;else sequence.dflash_context_frontier=Prefix;
            program.commit_sequence_kv(sequence,Prefix,mtp?Prefix:0);owner.accept_prefill(0,Prefix);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,Prefix-1,1));program.settle_state_fork(sequence);device.synchronize();
        }
        detach();
        // Caller-chosen accepted input IDs provide a bounded functional path to
        // H=L=C-1. These are genuine native forwards and literal Output credits,
        // not natural samples or arbitrary injection of a resident length.
        while (sequence.text_kv_valid<Near) {
            const auto begin=sequence.text_kv_valid;auto& owner=*sequence.window.layerwise_request;
            // This lower-level setup uses the same flattened block1 producer
            // and accepted-column commit as real decode, even though native
            // math is invoked through the bounded text-chunk fixture helper.
            const auto n=ninfer::test::admit_layerwise_output(owner,std::min(program.memory_candidate_statistics->columns,Near-begin));
            check(n!=0,"literal rolling Output made no progress");
            std::vector<TokenId> consumed(ids.begin()+begin,ids.begin()+begin+n);owner.prepare_output(begin,consumed);
            check(program.prepare_window(sequence,begin,begin+n,false,false),"accepted native output prepare failed");
            program.bind_sequence_kv(sequence);auto card=context();card.text_kv_base=begin;
            auto candidate_statistics=*program.memory_candidate_statistics;
            check(candidate_statistics.ranks.size()==1,"manual rolling fixture requires one actual rank");
            auto& local=candidate_statistics.ranks.front();
            const auto& actual=program.memory_candidate_statistics->ranks.front();
            check(local.block_tokens==1 && local.key_sums.data==actual.key_sums.data &&
                local.ranges.data==actual.ranges.data && local.candidate_origin.data==actual.candidate_origin.data &&
                local.query_values.data==actual.query_values.data && local.key_offset==actual.key_offset &&
                local.query_offset==actual.query_offset && local.first_layer==actual.first_layer,
                "manual rolling wrapper changed actual candidate producer geometry");
            // The Prefill wrapper sets its logical origin even for block1.
            // Borrow its existing planned scalar only in this local descriptor;
            // token_sums(block1) still consumes the untouched candidate_origin0.
            local.prefill_origin=program.memory_statistics->ranks.front().prefill_origin;
            check(local.prefill_origin.data && local.prefill_origin.dtype==DType::I32 &&
                local.prefill_origin.numel()==1 && local.candidate_origin.data!=local.prefill_origin.data,
                "manual rolling wrapper has no separate borrowed Prefill origin");
            card.execution.memory_statistics=&candidate_statistics;
            program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            const bool final=begin+n==Near;
            const auto result=execution::prefill_text_chunk(card,ids,n,{},final,&owner.boundary());
            check(result.processed_tokens==n,"actual accepted native output omitted rows");
            std::array<std::int32_t,2> origins{-1,-1};
            CUDA_CHECK(cudaMemcpyAsync(&origins[0],local.candidate_origin.data,4,cudaMemcpyDeviceToHost,device.stream));
            CUDA_CHECK(cudaMemcpyAsync(&origins[1],local.prefill_origin.data,4,cudaMemcpyDeviceToHost,device.stream));
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            check(origins[0]==0 && origins[1]==static_cast<std::int32_t>(begin) &&
                !program.memory_candidate_statistics->ranks.front().prefill_origin.data,
                "manual rolling wrapper changed candidate0 or the Program candidate descriptor");
            std::cout<<"ROLLING_CONTROLS logical_origin="<<origins[1]<<" candidate_origin="<<origins[0]<<" block_tokens=1 local_descriptor=1\n";
            program.read_memory_candidates();program.commit_memory_candidates(sequence,begin,begin+n,0,n);
            sequence.ledger.insert(sequence.ledger.end(),consumed.begin(),consumed.end());
            sequence.prefix_identity.append_generated(n,sequence.rope_delta);sequence.prefix_digests.append_generated(consumed,sequence.rope_delta);
            sequence.text_kv_valid=sequence.execution_frontier=sequence.ledger_frontier=begin+n;
            if (mtp) sequence.mtp_kv_valid=begin+n;else sequence.dflash_context_frontier=begin+n;
            program.commit_sequence_kv(sequence,begin+n,mtp?begin+n:0);owner.accept_output(sequence.window.stamp,n);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,n-1,1));program.settle_state_fork(sequence);device.synchronize();
            std::cout<<"physical setup accepted H="<<sequence.text_kv_valid<<" actualL="<<program.text_kv_addresses->committed_frontier(*address)
                <<" count="<<n<<" rolling=1\n";
        }
        check(sequence.text_kv_valid==Near && program.text_kv_addresses->committed_frontier(*address)==Near,
            "literal rolling setup did not reach actual H=L=C-1");
        program.archive_memory_window(sequence);program.copy_round_token();device.synchronize();const auto anchor=program.host_tokens[0];
        check(anchor>=0,"actual native final target logits did not sample an anchor");
        if (mtp) {
            // Real BeforeSuffix/exact-hit entry restores a frozen source CP.
            // This direct manual-forward fixture must establish that same
            // full partial CP before the boundary's private COW fork. Keep its
            // source/state lease alive until the bridge's writes have fenced.
            auto source_checkpoint=capture();verify_native(source_checkpoint);
            auto card=context();card.mtp_proposal_extent=D;
            const std::array<std::int32_t,3> rope{static_cast<std::int32_t>(Near-1),static_cast<std::int32_t>(Near-1),static_cast<std::int32_t>(Near-1)};
            NativeLayerwiseMtpBoundary::rebuild(program,sequence,card,anchor,rope,true);
            CUDA_CHECK(cudaMemcpyAsync(sequence.mtp_drafts.data(),program.io.mtp->draft_tokens.data,D*sizeof(TokenId),cudaMemcpyDeviceToHost,device.stream));
            device.synchronize();sequence.mtp_draft_count=D;sequence.mtp_drafts_pending=false;
            immutable(source_checkpoint);
        }
        auto base=capture();verify_native(base);
        sequence.ledger.push_back(anchor);sequence.ledger_frontier=Near+1;
        sequence.prefix_identity.append_generated(1,sequence.rope_delta);sequence.prefix_digests.append_generated(std::span<const TokenId>(&anchor,1),sequence.rope_delta);
        sequence.rebuild_work=runtime::make_prefill_work(0,Near,0,0,program.prefill_chunk);sequence.rebuild_tail_begin=0;
        const std::array<std::uint32_t,1> lanes{0};const std::array<runtime::RoundBudget,1> budgets{runtime::RoundBudget{64}};
        const auto clear_fault=[&] {
            program.clear_execution_failure_lanes(lanes);device.synchronize();
            check(!sequence.kv && !sequence.window.layerwise_request && request.lifecycle==Lifecycle::Empty,
                "pending physical grant failure did not release its actual native owner before address destruction");
            immutable(base);
        };
        if (test=="pre-forward") {
            auto& owner=*sequence.window.layerwise_request;check(ninfer::test::admit_layerwise_output(owner,D+1)==1,"near-C grant did not cap accepted valid1");
            const auto grant=owner.prepare_output_physical(1,D+1);
            check(grant.main_end==C && grant.physical_target_rows==16 &&
                (!mtp || grant.auxiliary_end==Near+D),"near-C actual private scratch plan is wrong");
            bool rejected=false;const std::array<TokenId,1> invalid{-1};
            try {owner.prepare_output(Near,invalid);} catch (const std::logic_error&) {rejected=true;}
            check(rejected,"negative consumed token unexpectedly started native work");
            clear_fault();std::cout<<"PASS "<<mode<<" C256/K192/G64 H=L255 physical16/valid1 pre-forward grant rejection cleanup; immutable CP all native/canonical/FP32/feedback exact\n";return;
        }
        const auto work_before=sequence.window.layerwise_request->output_work();
        const auto frame=mtp?program.decode_mtp_batch(lanes,budgets,nullptr):program.decode_dflash_batch(lanes,budgets,nullptr);
        const auto valid=mtp?program.mtp_host_ingress->target_valid_columns[0]:program.dflash_host_ingress->target_valid_columns[0];
        const auto licensed=static_cast<std::uint32_t>(frame.row_counts[0]);
        check(frame.row_stride==16 && valid==1 && licensed==1,"near-C native verifier changed width or accepted a masked row");
        check(sequence.text_kv_valid==Near && sequence.window.layer_views.feedback->output->accepted_end==Near,
            "native candidates changed accepted H or Output clock before Rawresolve");
        const auto work=sequence.window.layerwise_request->output_work();const auto layers=model->config().text.full_attention_layers;
        check(work.physical_attention_rows-work_before.physical_attention_rows==16ull*layers &&
            work.valid_attention_rows-work_before.valid_attention_rows==layers,"native physical/valid work counted the wrong domain");
        immutable(base);
        if (test=="post-forward") {
            clear_fault();std::cout<<"PASS "<<mode<<" complete native W16/valid1 before Rawresolve failure cleanup; immutable full CP exact\n";return;
        }
        const std::array<std::uint32_t,1> accepted{test=="cancel"?0u:licensed};
        const std::array<std::uint8_t,1> terminal{1},cancel{std::uint8_t(test=="cancel")};
        const std::array<std::optional<std::uint32_t>,1> splits{};
        (void)program.resolve_pending_raw(lanes,accepted,terminal,cancel,splits,{},nullptr);
        immutable(base);
        if (test=="cancel") {
            check(!sequence.kv && !sequence.window.layerwise_request,"keep0 cancellation retained a native owner");
            std::cout<<"PASS "<<mode<<" actual native W16/valid1 Rawresolve keep0: accepted CP/S/N/native/canonical/FP32 immutable, owner released\n";return;
        }
        check(sequence.text_kv_valid==C && sequence.window.layer_views.feedback->output->accepted_end==C &&
            !sequence.window.layerwise_request->pending_native(),"Rawresolve did not commit exactly one consumed input and drain scratch");
        check(program.text_kv_addresses->mapped_pages(*address)==C/64 &&
            (!mtp || program.backend_kv_addresses->mapped_pages(*auxiliary)==C/64),"accepted native future scratch rows/pages survived closure");
        auto accepted_cp=capture();verify_native(accepted_cp);immutable(base);
        if (test=="pressure-control") {
            const auto handle=ContractAccess::make_sequence(&program,runtime::LaneId{0},program.lane_epochs[0]);
            while (!program.prepare_control_memory(handle,1)) {
                check(sequence.window.layerwise_request->pressure_pending(),"control wait has no private Pressure owner");
                sequence.window.layerwise_request->wait_pressure();
            }
            check(program.text_kv_addresses->committed_frontier(*address)==K,
                "control admission did not publish the complete Pressure view");
            immutable(accepted_cp);clear_fault();immutable(accepted_cp);
            std::cout<<"PASS pressure-control admitted after event, unpublished native owner never executed, immutable CP retained\n";
            return;
        }
        if (test=="pressure-cancel" || test=="pressure-stale") {
            check(!mtp,"resident Pressure lifecycle fixture requires target-only DFlash2");
            std::vector<kvmem::LayerwisePressureChoice> choices;
            const auto catalog=program.layerwise_catalog(sequence);
            for (const auto& layer:sequence.window.layer_views.target) {
                kvmem::LayerwisePressureChoice choice;choice.model_layer=layer.model_layer;
                choice.candidates=catalog.snapshot(layer.model_layer).resident;
                choice.selected={choice.candidates.front(),choice.candidates[2],choice.candidates.back()};
                choices.push_back(std::move(choice));
            }
            auto metadata=program.layerwise_feedback_account->reserve(1ull<<20);
            auto refresh=program.start_layerwise_pressure(sequence,choices,metadata);
            check(bool(refresh) && sequence.window.layerwise_rewrite_pending &&
                program.text_kv_addresses->committed_frontier(*address)==0,
                "resident Pressure published an in-flight private destination");
            if (test=="pressure-stale") {
                ++sequence.window.stamp.history_revision;refresh->wait();bool rejected=false;
                try {refresh->finish();} catch (const std::logic_error&) {rejected=true;}
                check(rejected,"stale resident Pressure completion published a changed owner");
            }
            refresh.reset();
            check(!sequence.window.stamp.valid && !sequence.window.layerwise_rewrite_pending,
                "cancelled resident Pressure retained a publishable owner");
            immutable(accepted_cp);clear_fault();immutable(accepted_cp);
            std::cout<<"PASS "<<test<<" private copy drained, stale owner rejected, native CP bytes unchanged, owner released\n";
            return;
        }
        // Literal next aligned action restores startupK; no final-Query budget
        // is substituted. Drain the unused credit before restoring old CP.
        check(ninfer::test::admit_layerwise_output(*sequence.window.layerwise_request,1)==1 &&
            program.text_kv_addresses->committed_frontier(*address)==K,"next aligned literal Pressure did not restore startupK");
        sequence.window.layerwise_request->abort();sequence.window.layerwise_request.reset();request.prefill.reset();
        sequence.ledger=accepted_cp.checkpoint->prefix;sequence.ledger_frontier=C;
        PreparedPromptData original;original.token_ids=sequence.ledger;original.token_types.resize(C);original.positions.resize(3*C);
        for (std::uint32_t a=0;a<3;++a) for (std::uint32_t i=0;i<C;++i) original.positions[a*C+i]=i;
        sequence.prefix_identity.assign(original);sequence.prefix_digests.assign(original);
        program.restore_memory_prefix(sequence,*accepted_cp.checkpoint,true,false);sequence.execution_frontier=C;
        verify_native(accepted_cp);immutable(base);
        // Also restore the old partial source: all accepted Native bytes,
        // exact raw sums/counts and maps must survive the new branch.
        sequence.ledger=base.checkpoint->prefix;sequence.ledger_frontier=Near;original.token_ids=sequence.ledger;
        original.token_types.resize(Near);original.positions.resize(3*Near);
        for (std::uint32_t a=0;a<3;++a) for (std::uint32_t i=0;i<Near;++i) original.positions[a*Near+i]=i;
        sequence.prefix_identity.assign(original);sequence.prefix_digests.assign(original);
        program.restore_memory_prefix(sequence,*base.checkpoint,true,false);sequence.execution_frontier=Near;verify_native(base);
        request.retire();check(program.text_kv_addresses->release_after_deactivate(*address),"physical fixture leaked Main address");
        if (mtp) check(program.backend_kv_addresses->release_after_deactivate(*auxiliary),"physical fixture leaked OWN address");
        sequence.kv.reset();check(program.state_store->release(*state),"physical fixture leaked native state");sequence.state={};
        std::cout<<"PASS "<<mode<<" internal rolling real-model H=L255/C256; actual physical16 valid1 licensed1 accepted1; "
            "scratch retired, H256 literalPressure->L192; CP256 and partial CP255 full native GDN/ring/target/OWN/RawFP32/canonical/maps restored exact\n";
    }
};
}
int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--cpu") {
        try {
            // Price real sharded decoder layouts, including each rank's table
            // padding, without allocating a GPU or loading an artifact.
            for (const auto storage : {ninfer::KvCacheStorage::BFloat16,ninfer::KvCacheStorage::Int8Group64}) {
                for (const auto capacity : {64u,256u,4096u}) {
                    using namespace ninfer::models::qwen3_5;
                    DecoderStateSpec spec{.full_attention_layers=1,.mtp_layers=1,.capacity=capacity,
                        .kv_heads=4,.attention_head_dim=256,.kv_storage=storage,.enable_mtp=true,
                        .kv_table_rows=1,.text_physical_page_groups=capacity/64,.mtp_physical_page_groups=capacity/64,
                        .text_kv_head_shares={1,3},.mtp_kv_head_shares={1,3}};
                    ninfer::LayoutBuilder nominal[2],expanded[2];
                    ninfer::LayoutBuilder* before[]={&nominal[0],&nominal[1]};
                    ninfer::LayoutBuilder* after[]={&expanded[0],&expanded[1]};
                    (void)plan_decoder_state(before,spec);
                    ++spec.mtp_physical_page_groups;
                    (void)plan_decoder_state_with_auxiliary_capacity(after,spec,layerwise_mtp_auxiliary_capacity(capacity));
                    for (std::size_t rank=0;rank<2;++rank) {
                        const auto actual=expanded[rank].finish(256)-nominal[rank].finish(256);
                        const auto priced=layerwise_mtp_scratch_device_bytes(capacity,rank?3:1,256,storage,1);
                        if (actual!=priced) throw std::runtime_error("MTP scratch pricing differs from native per-rank allocation");
                    }
                }
            }
            // Invoke the exact validation function used by the real planner,
            // independently from the public Engine's normalization tests.
            for (const auto strategy:{kvmem::RecallStrategy::Legacy,kvmem::RecallStrategy::Layerwise}) {
                for (const auto columns:{0u,32u,64u,96u,128u,192u,256u}) {
                    const bool expected=columns==128 || columns==256 ||
                        (strategy==kvmem::RecallStrategy::Layerwise && (columns==64 || columns==192));
                    bool accepted=true;
                    try {ninfer::models::qwen3_5::detail::validate_native_prefill_chunk(columns,strategy);}
                    catch (const std::invalid_argument&) {accepted=false;}
                    if (accepted!=expected) throw std::runtime_error("actual planner Prefill alignment contract differs from independent Legacy128/Layerwise64 table");
                }
            }
            const auto options=[] {
                ninfer::EngineOptions o;o.artifact_path="cpu-options-only.ninfer";
                o.max_context=1024;o.max_concurrency=1;o.cuda_graph_mode=ninfer::CudaGraphMode::Off;
                o.kv_capacity=ninfer::KvCapacityPolicy::explicit_capacity(256);
                o.context_cache.enabled=false;o.speculative={};
                o.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;
                o.kvmem.selected_tokens=192;o.kvmem.reserve_tokens=64;o.kvmem.host_bytes=512ull<<20;
                o.kvmem.layerwise_sink_tokens=0;o.kvmem.layerwise_recent_tokens=0;return o;
            };
            for (const auto requested:{0u,64u,128u,1024u}) {
                auto o=options();o.prefill_chunk=requested;
                const auto normalized=ninfer::runtime::normalize_engine_options(std::move(o));
                if (normalized.prefill_chunk!=64 || normalized.kvmem.reserve_tokens!=64)
                    throw std::runtime_error("DirectEngine maximum Prefill hint changed G or failed actual64 normalization");
            }
            for (const bool adapter : {false,true}) {
                auto edited=options();
                if (adapter) edited.lora_adapters.push_back({.path="unused-adapter.gguf"});
                else edited.control_vectors.push_back({.path="unused-control.gguf"});
                bool rejected=false;
                try {(void)ninfer::runtime::normalize_engine_options(std::move(edited));}
                catch (const std::invalid_argument& error) {
                    rejected=std::string_view(error.what()).find("layerwise recall does not yet support")!=std::string_view::npos;
                }
                if (!rejected) throw std::runtime_error("layer-major Query silently accepted unimplemented residual edits");
            }
            auto o=options();o.prefill_chunk=32;bool rejected=false;
            try {(void)ninfer::runtime::normalize_engine_options(std::move(o));}
            catch (const std::invalid_argument&) {rejected=true;}
            if (!rejected) throw std::runtime_error("DirectEngine expanded a below-native-granularity Prefill hint");
            o=options();o.kvmem.recall_strategy=kvmem::RecallStrategy::Legacy;o.prefill_chunk=128;rejected=false;
            try {(void)ninfer::runtime::normalize_engine_options(std::move(o));}
            catch (const std::invalid_argument&) {rejected=true;}
            if (!rejected) throw std::runtime_error("new maximum-hint normalization escaped into the Legacy path");
            std::cout<<"PASS DirectEngine CPU Prefill0/64/128/1024->64 at G64; below64 and existing Legacy overflow reject\n";
            return 0;
        } catch(const std::exception& error) {std::cerr<<"FAIL DirectEngine Prefill options: "<<error.what()<<'\n';return 1;}
    }
    if (argc!=4) return 77;
    const std::string_view mode=argv[2],test=argv[3];
    if ((mode!="first-layer"&&mode!="upstream-global"&&mode!="dflash2") ||
        (test!="positive"&&test!="cancel"&&test!="pre-forward"&&test!="post-forward"&&test!="retention"&&test!="pressure-cancel"&&test!="pressure-stale"&&test!="pressure-control")) return 77;
    try {int devices=0;const auto status=cudaGetDeviceCount(&devices);
        if (ninfer::test::cuda_unavailable(status)||(status==cudaSuccess&&!devices)) return 77;
        CUDA_CHECK(status);ninfer::models::qwen3_5::detail::NativeLayerwiseQueryFixture::run(argv[1],mode,test);return 0;
    } catch (const std::exception& error) {std::cerr<<"FAIL real native physical contract: "<<error.what()<<'\n';return 1;}
}
