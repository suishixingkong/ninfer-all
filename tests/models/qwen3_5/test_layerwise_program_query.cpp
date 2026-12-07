#include "models/qwen3_5/program/storage/unique_query_anchor.h"
#include "models/qwen3_5/layerwise_attention_fixture.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/native_mtp_boundary.h"
#include "models/qwen3_5/frontend/layerwise_query_policy.h"
#include "cuda_availability.h"
#include "layerwise_pressure_wait.h"
#include "kvmem/layerwise_import.hpp"
#include "kvmem/snapshot.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>

using namespace ninfer;
namespace qwen=ninfer::models::qwen3_5;
namespace fixture=ninfer::test::layerwise_fixture;
namespace {
constexpr std::uint32_t Prefix=320,QueryRows=3,End=Prefix+QueryRows;
void check(bool value,const char* message) {if (!value) throw std::runtime_error(message);}
double represented(double value) {return ninfer::test::bf16_to_f32(ninfer::test::f32_to_bf16(float(value)));}
std::vector<double> norm(std::vector<double> input) {
    double sum=0;for (auto x:input) sum+=x*x;
    const auto scale=1/std::sqrt(sum/input.size()+fixture::Epsilon);
    for (auto& x:input) x=represented(x*scale);return input;
}
std::vector<double> embedding(int token) {
    std::vector<double> values(fixture::H);for (int d=0;d<fixture::H;++d) values[d]=fixture::input(token,d);return values;
}
std::vector<double> operand(int token,bool key) {
    const auto hidden=norm(embedding(token));std::vector<double> values(fixture::D);
    for (int d=0;d<fixture::D;++d) values[d]=hidden[(d*(key?3:1))%fixture::H];return norm(std::move(values));
}
void rotate(std::vector<double>& values,std::uint32_t position) {
    for (int pair=0;pair<32;++pair) {
        const auto angle=position*std::pow(1e7,-2.*pair/64),x=values[pair],y=values[pair+32];
        values[pair]=represented(x*std::cos(angle)-y*std::sin(angle));
        values[pair+32]=represented(x*std::sin(angle)+y*std::cos(angle));
    }
}
// Independent FP64 attention over represented BF16 native operands, original
// positions and the selected cold history. The fixture's joined FFN is zero.
std::vector<double> reference_tail(const std::vector<TokenId>& input,const std::vector<std::uint32_t>& selected) {
    const auto position=End-1;auto query=operand(input[position],false);rotate(query,position);
    std::vector<std::uint32_t> positions;
    for (auto page:selected) if (page<Prefix/64)
        for (std::uint32_t row=0;row<64;++row) positions.push_back(page*64+row);
    for (std::uint32_t row=Prefix;row<End;++row) positions.push_back(row);
    std::vector<double> logits;std::vector<std::vector<double>> values;
    for (auto at:positions) {
        auto key=operand(input[at],true);rotate(key,at);double score=0;
        for (int d=0;d<fixture::D;++d) score+=query[d]*key[d]/std::sqrt(double(fixture::D));
        logits.push_back(score);const auto h=norm(embedding(input[at]));values.emplace_back(fixture::H);
        for (int d=0;d<fixture::H;++d) values.back()[d]=represented(.5*h[(d*5)%fixture::H]);
    }
    const auto maximum=*std::max_element(logits.begin(),logits.end());double denominator=0;
    for (auto& x:logits) denominator+=x=std::exp(x-maximum);
    auto output=embedding(input[position]);
    for (int d=0;d<fixture::H;++d) {
        double attention=0;for (std::size_t key=0;key<positions.size();++key) attention+=logits[key]/denominator*values[key][d];
        // Native attention and the zero-logit gate each have a BF16 boundary.
        output[d]=represented(output[d]+represented(.5*represented(attention)));
    }
    return norm(std::move(output));
}
void compare(const Tensor& native,const std::vector<double>& expected) {
    const auto actual=ninfer::test::from_device_bf16(native.data,expected.size());double worst=0;
    for (std::size_t i=0;i<actual.size();++i) {
        const auto step=expected[i]?std::ldexp(1.,std::ilogb(std::abs(expected[i]))-7):0.;
        worst=std::max(worst,std::abs(actual[i]-expected[i]));
        if (!std::isfinite(actual[i]) || std::abs(actual[i]-expected[i])>6*step+1e-3)
            throw std::runtime_error("Program cold Query final hidden differs from independent represented oracle");
    }
    std::cout<<"Program cold Query independent represented tail max_abs="<<worst<<'\n';
}
std::vector<double> reference_mass(const std::vector<TokenId>& input,const std::vector<std::uint32_t>& pages,std::uint32_t position) {
    auto query=operand(input[position],false);rotate(query,position);
    std::vector<double> logits;std::vector<std::size_t> columns;
    for (std::size_t col=0;col<pages.size();++col) for (std::uint32_t row=0;row<64 && pages[col]*64+row<=position;++row) {
        const auto at=pages[col]*64+row;auto key=operand(input[at],true);rotate(key,at);double score=0;
        for (int d=0;d<fixture::D;++d) score+=query[d]*key[d]/std::sqrt(double(fixture::D));
        logits.push_back(score);columns.push_back(col);
    }
    const auto maximum=*std::max_element(logits.begin(),logits.end());double denominator=0;
    for (auto& x:logits) denominator+=x=std::exp(x-maximum);
    std::vector<double> result(pages.size());for (std::size_t i=0;i<logits.size();++i) result[columns[i]]+=logits[i]/denominator;return result;
}
void compare_gdn_conv(const Tensor& native,int token) {
    const auto actual=ninfer::test::from_device_bf16(native.data,native.bytes()/2);
    const auto hidden=norm(embedding(token));
    bool nonzero=false;
    for (std::size_t i=0;i<actual.size();++i) {
        const auto expected=represented(.125*hidden[i%fixture::H]);
        check(std::isfinite(actual[i]) && std::abs(actual[i]-expected)<.002,
            "native GDN convolution state differs from represented sparse projection");
        nonzero|=actual[i]!=0;
    }
    check(nonzero,"native GDN state never advanced");
}
}

namespace ninfer::models::qwen3_5::detail {
// Accesses the same native request/state/checkpoint services as Program's
// scheduler. It adds no numerical implementation or mock execution owner.
class NativeLayerwiseQueryFixture {
public:
    static void run() {
        DeviceContext device(0);fixture::ModelFixture artifact(true);
        ninfer::artifact::Reader reader(artifact.file.entry);
        auto model=qwen::materialize_model(qwen::plan_load(reader,{}, {},qwen::rank_tiers(device)),device);
        const execution::Parameters parameters(*model);
        // Ordinary Program planning keeps its native128-token chunk contract.
        // The finite Query runner below independently uses1-token tape chunks.
        EngineOptions options;options.max_context=640;options.prefill_chunk=128;
        // Native planning bounds physical pages by lane count. Two lanes admit
        // eight physical groups; this fixture executes only lane0 and retains
        // the canonical aligned source independently of its private destination.
        options.max_concurrency=2;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(512);options.cuda_graph_mode=CudaGraphMode::Off;
        options.kvmem.selected_tokens=192;options.kvmem.reserve_tokens=192;options.kvmem.graph_alpha=0;
        options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;
        options.kvmem.layerwise_sink_tokens=64;options.kvmem.layerwise_recent_tokens=64;
        options.kvmem.host_bytes=16u<<20;options.kvmem.disk_bytes=16u<<20;options.kvmem.disk_path=artifact.file.directory;
        options.context_cache.device_state_slots=1;options.context_cache.host_state_slots=0;
        options.context_cache.host_kv_capacity_bytes=0;options.context_cache.max_private_continuations=2;
        options.context_cache.max_shared_prefixes=0;options.context_cache.max_long_anchors_per_continuation=0;
        auto planner=make_sequence_planner_impl(parameters,device,options,0);
        auto plan=finalize_sequence_plan_impl(std::move(planner),8);
        ProgramImpl program(parameters,*plan,device,{},{},nullptr);
        auto& sequence=program.continuation_states[0];sequence.lane=0;
        const auto state=program.state_store->reserve_reset(program.compute_streams);
        const auto address=program.text_kv_addresses->create_active(6,0,program.compute_streams);
        check(bool(state) && bool(address),"Program fixture could not admit native state/address");
        sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,{}};
        program.refresh_state_views(sequence);
        auto& request=program.requests[0];request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;
        auto& staged=*request.prefill;staged.prompt_tokens=End;
        const std::array<int,5> tags{2,0,1,2,1};
        staged.prompt.token_ids.resize(End);
        for (std::uint32_t i=0;i<Prefix;++i) staged.prompt.token_ids[i]=tags[i/64];
        std::fill(staged.prompt.token_ids.begin()+Prefix,staged.prompt.token_ids.end(),0);
        staged.prompt.token_types.resize(End);staged.prompt.positions.resize(3*End);
        for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<End;++i) staged.prompt.positions[axis*End+i]=i;
        staged.prompt.memory_query=TokenSpan{Prefix,QueryRows};
        sequence.ledger=staged.prompt.token_ids;sequence.prefix_identity.assign(staged.prompt);
        sequence.prefix_digests.assign(staged.prompt);
        // Seed canonical data with ordinary native Layerwise prefill.
        auto question=std::move(staged.prompt);staged.prompt={};
        staged.prompt.token_ids.assign(question.token_ids.begin(),question.token_ids.begin()+Prefix);
        staged.prompt.token_types.resize(Prefix);staged.prompt.positions.resize(3*Prefix);
        for (unsigned axis=0;axis<3;++axis) std::copy_n(question.positions.begin()+axis*End,Prefix,staged.prompt.positions.begin()+axis*Prefix);
        staged.prompt_tokens=Prefix;program.activate_layerwise_request(sequence,request,0);
        const auto slot=program.state_store->physical_slot(*state);
        execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),nullptr,
            program.io,program.prefill_hidden,program.prefill_chunk,ProposalHead::Full};
        core.memory_statistics=&*program.memory_statistics;
        execution::PrefillContext context{core,{}, {},program.decoder->text_kv,nullptr,nullptr,0,nullptr,nullptr,slot,slot};
        context.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
        // Ingest the prefix as ordinary native requests do, including real
        // append/Pressure, native statistics and native full-record archives.
        for (std::uint32_t begin=0;begin<Prefix;) {
            // Source setup uses64-token accepted tiles, independently of its
            //128-token workspace and the complete Query's192-token reserve.
            const auto count=std::min<std::uint32_t>(64,Prefix-begin);
            auto& seed=*sequence.window.layerwise_request;
            check(ninfer::test::admit_layerwise_prefill(seed,count)==count,"seed admission split source tile");
            seed.prepare_prefill(begin,count);
            check(program.prepare_window(sequence,begin,begin+count,false,false),"ordinary prefix preparation did not finish");
            program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);
            context.text_kv_base=begin;context.cache_position_shift=sequence.window.removed_tokens;
            program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            const auto result=execution::prefill_text_chunk(context,staged.prompt.token_ids,count,{},false,&seed.boundary());
            check(result.processed_tokens==count,"ordinary native prefix skipped rows");
            program.commit_memory_statistics(sequence,begin,begin+count);
            begin+=count;staged.cursor=begin;sequence.text_kv_valid=sequence.execution_frontier=begin;
            program.commit_sequence_kv(sequence,begin,0);seed.accept_prefill(begin-count,begin);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,static_cast<std::int32_t>(count)-1,1));
        }
        sequence.execution_frontier=Prefix;
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        compare_gdn_conv(program.state_images->linear(0).conv_slot(0,slot),tags.back());
        // A deterministic resident-only recency source makes page1 cold before
        // the new Query; no cached Query score is manufactured for this setup.
        (void)program.layerwise_catalog(sequence);
        kvmem::LayerwisePressureChoice choice;choice.model_layer=1;choice.candidates=program.layerwise_catalog(sequence).snapshot(1).resident;choice.selected={0,3,4};
        program.compact_layerwise_pressure(sequence,{choice});
        sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();
        // This isolated numerical oracle starts with zero previous feedback;
        // keep the real prefix's native KV, GDN and represented Mean-K.
        sequence.window.layer_views.feedback.reset();
        staged.prompt=std::move(question);staged.prompt_tokens=End;
        sequence.window.query_begin=Prefix;sequence.window.query_end=End;
        check(sequence.window.layer_views.layer(1).pages==std::vector<std::uint32_t>({0,3,4}),"source fixture failed to make the selected cold page absent");
        std::shared_ptr<KvmemPrefixCheckpoint> checkpoint=program.capture_memory_checkpoint(sequence);
        std::vector<float> mean(fixture::K*fixture::D);sequence.window.statistics->mean_k(1,0,mean.data());
        const auto expected_key=operand(tags[1],true);
        for (std::size_t i=0;i<mean.size();++i)
            check(std::abs(mean[i]-expected_key[i%fixture::D])<.016,"native frozen Mean-K differs from represented independent key norm");
        program.memory_payload_storage.trim(0);
        check(program.memory_payload_storage.charged_bytes()==0,"canonical prefix did not become cold before Query");
        context.text_kv=program.text_kv_view(sequence);context.text_kv_base=Prefix;
        context.cache_position_shift=sequence.window.removed_tokens;context.execution.prefill_chunk=1;
        NativeLayerwiseQueryResources resources;
        resources.envelope.prompt_end=End;resources.envelope.block_tokens=64;
        resources.envelope.generation_tokens=192;resources.envelope.output_tokens=80;
        resources.envelope.query=kvmem::QueryRange{Prefix,End};resources.envelope.reserve_query_output=true;
        resources.activation={8u<<20,32u<<10,1u<<20,artifact.file.directory};
        resources.frozen_index_host_bytes=1u<<20;resources.transfer_staging_host_bytes=4u<<20;
        resources.source_versions_host_bytes=program.layerwise_source_account->limit();
        resources.selected_tokens=192;resources.sink_blocks=resources.recent_blocks=1;
        for (bool wrong_endpoint:{false,true}) {
            auto refused=resources;
            if (wrong_endpoint) --refused.envelope.prompt_end;
            else refused.envelope.output_tokens=program.kvmem_window_tokens;
            bool rejected=false;
            try {program.begin_layerwise_query(sequence,request,context,43,checkpoint,refused);}
            catch (const std::exception&) {rejected=true;}
            check(rejected && !staged.layerwise_query && !sequence.window.layerwise_rewrite_pending &&
                program.text_kv_addresses->committed_frontier(*address)==192,
                "unproved full request/output envelope mutated the accepted native source");
        }
        NativeLayerwiseRequestOptions request_options;request_options.prefill={64,192,192};request_options.feedback_host_bytes=program.layerwise_feedback_account->limit();
        request_options.output.scope=kvmem::LayerwiseOutputScope::NonThinking;
        request_options.sink_blocks=request_options.recent_blocks=1;request_options.query=resources;
        program.begin_layerwise_request(sequence,request,44,resources.envelope,request_options);
        program.begin_layerwise_query(sequence,request,context,44,checkpoint,resources);
        auto& owner=*staged.layerwise_query;
        check(sequence.window.layerwise_rewrite_pending && program.text_kv_addresses->committed_frontier(*address)==0,
            "Program Query did not establish a private unpublished destination");
        bool capture_rejected=false;try { (void)program.capture_memory_checkpoint(sequence); } catch (const std::logic_error&) {capture_rejected=true;}
        check(capture_rejected,"Program Query exposed an intermediate checkpoint");
        std::uint32_t projected=0,attended=0,steps=0;
        while (!owner.complete()) {
            check(++steps<64,"Program native Query failed to make bounded progress");
            const auto step=owner.advance(context);
            if (step.stage==NativeQueryRunnerStage::Projection) projected+=step.rows;
            if (step.stage==NativeQueryRunnerStage::Consumption) {check(projected==QueryRows,"Program consumed before full Query selection");attended+=step.rows;}
            check(sequence.text_kv_valid==Prefix && sequence.window.stamp.frontier==Prefix,
                "Program published a partial target/FFN evaluation");
        }
        check(projected==QueryRows && attended==QueryRows && owner.work().projected_rows==QueryRows &&
            owner.work().attended_rows==QueryRows && owner.work().completed_layers==1,"Program Query projected or consumed rows more than once");
        owner.accept();
        const std::vector<std::uint32_t> expected_pages{0,1,4,5};
        check(sequence.window.layer_views.layer(1).pages==expected_pages &&
            !sequence.window.layerwise_rewrite_pending && sequence.text_kv_valid==End &&
            program.text_kv_addresses->committed_frontier(*address)==192+QueryRows,
            "Program current-layer selection did not recall the cold page or publish its real native extent");
        compare(sequence.tail_hidden,reference_tail(staged.prompt.token_ids,expected_pages));
        compare_gdn_conv(program.state_images->linear(0).conv_slot(0,slot),0);
        const auto feedback=sequence.window.layer_views.feedback;
        check(feedback && feedback->prefill.layers.size()==1 && feedback->prefill.layers[0].end==End &&
            feedback->prefill.layers[0].samples==1 && feedback->prefill.layers[0].chunks==1 &&
            feedback->output && feedback->output->accepted_end==End,"fresh Query did not publish exactly one complete accepted feedback matrix");
        const auto oracle_mass=reference_mass(staged.prompt.token_ids,expected_pages,End-1);
        const auto& values=feedback->prefill.layers[0].values;
        check(values.size()==expected_pages.size(),"fresh Query feedback lost cold logical page identities");
        for (std::size_t i=0;i<values.size();++i) check(values[i].original_start==expected_pages[i]*64 &&
            std::abs(values[i].mass-oracle_mass[i])<3e-3 && values[i].exposure==1,
            "native complete Query attention mass differs from independent represented FP64 oracle");
        program.archive_memory_window(sequence);
        auto next=program.capture_memory_checkpoint(sequence);
        check(next->layer_views.same_logical_views(sequence.window.layer_views) &&
            next->layer_view_digest==sequence.window.layer_views.provenance_digest(),"Program checkpoint omitted layerwise accepted provenance");
        staged.layerwise_query.reset();sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();
        context.execution.prefill_chunk=program.prefill_chunk;
        // A fresh ordinary tool continuation has no Query/cold-score input.
        // Its61 rows fill the accepted partial page; this particular complete
        // prefill is deliberately UNSAMPLED by the literal interval/near rule.
        for (std::uint32_t prompt_end:{384u,448u,512u}) {
            const auto begin=sequence.text_kv_valid;auto& prompt=staged.prompt;
            prompt.memory_query.reset();prompt.token_ids.resize(prompt_end,0);prompt.token_types.resize(prompt_end);
            prompt.positions.resize(3*prompt_end);for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t at=0;at<prompt_end;++at) prompt.positions[axis*prompt_end+at]=at;
            if (begin == End) {
                // End is an exact partial-page checkpoint. The suffix fits
                // without an eviction and the requested output extends past Gen.
                for (const auto output_tokens : {1U, 80U, 192U, 256U}) {
                    auto continuation = prompt;
                    program.bind_layerwise_request_source(continuation, output_tokens, next.get());
                    const kvmem::LayerwiseWindowPlan window(
                        program.layerwise_envelope(continuation, output_tokens), program.kvmem_window_tokens);
                    const auto& policy = *continuation.layerwise_policy;
                    check(policy.keep_selected && !window.query_evaluation(),
                        "output cap changed the exact tool continuation's resident append policy");
                    const auto imported = kvmem::plan_layerwise_import(window,
                        {policy.source_history, policy.source_visible});
                    check(!imported.pressure() && imported.restore_tokens == policy.source_visible,
                        "output cap compacted an exact partial-page checkpoint");
                    const auto visible_at_boundary = program.kvmem_window_tokens - 64;
                    check(window.action({448, visible_at_boundary}) == kvmem::LayerwiseWindowAction::Pressure &&
                        window.selection_budget(448) == options.kvmem.selected_tokens,
                        "retained views did not allow resident Pressure during rolling decode");
                }
            }
            if (begin == 384) {
                const kvmem::LayerwiseWindowPlan window(
                    program.layerwise_envelope(prompt, 80), program.kvmem_window_tokens);
                check(window.action({begin, options.kvmem.selected_tokens}) == kvmem::LayerwiseWindowAction::None &&
                    window.selection_budget(begin) == options.kvmem.selected_tokens,
                    "declared output cap forced terminal prefill Pressure or reduced the historical budget");
            }
            sequence.ledger=prompt.token_ids;sequence.prefix_identity.assign(prompt);sequence.prefix_digests.assign(prompt);
            staged.prompt_tokens=prompt_end;staged.cursor=begin;
            auto envelope=resources.envelope;envelope.prompt_end=prompt_end;envelope.query.reset();envelope.reserve_query_output=false;
            envelope.rolling_active_window=prompt_end==512;
            program.begin_layerwise_request(sequence,request,prompt_end,envelope,request_options);
            auto& ordinary=*sequence.window.layerwise_request;
            const auto candidates=sequence.window.layer_views.layer(1).pages;
            const auto old_swaps=sequence.window.swaps;
            const auto count=ninfer::test::admit_layerwise_prefill(ordinary,prompt_end-begin);
            check(count==prompt_end-begin,"ordinary tool continuation was truncated despite full exact tile credit");
            if (begin==384) {
                // C384 - fullremaining64 - output80 - headroom64 =176,
                // rounded down to128. The full request envelope, rather than
                // this tile's end or a hardcoded K192, determines this budget.
                check(ordinary.plan().selection_budget(begin)==128 && sequence.window.swaps==old_swaps+1 &&
                    program.text_kv_addresses->committed_frontier(*address)==128,
                    "exact native H/L Pressure did not execute before ordinary append");
                const auto& selected=sequence.window.layer_views.layer(1).pages;
                check(std::includes(candidates.begin(),candidates.end(),selected.begin(),selected.end()),"ordinary Pressure recalled a cold page");
            }
            bool rejected=false;try {ordinary.prepare_prefill(begin+1,count);} catch (const std::logic_error&) {rejected=true;}
            check(rejected && sequence.text_kv_valid==begin,"wrong native credit coordinate modified accepted history");
            ordinary.prepare_prefill(begin,count);
            check(program.prepare_window(sequence,begin,prompt_end,false,false),"ordinary layerwise append preparation failed");
            program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.text_kv_base=begin;
            context.cache_position_shift=sequence.window.removed_tokens;program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            const auto result=execution::prefill_text_chunk(context,prompt.token_ids,count,{},false,&ordinary.boundary());
            check(result.processed_tokens==count,"native ordinary layerwise forward skipped accepted rows");
            program.commit_memory_statistics(sequence,begin,prompt_end);sequence.text_kv_valid=staged.cursor=prompt_end;
            program.commit_sequence_kv(sequence,prompt_end,0);ordinary.accept_prefill(begin,prompt_end);
            check(sequence.window.layer_views.feedback->output->accepted_end==prompt_end,"unsampled native prefill skipped Output accepted frontier");
            if (prompt_end==384) check(sequence.window.layer_views.feedback->prefill.layers[0].end==End,
                "unsampled ordinary native prefill incorrectly published a new Prefill sample");
            program.copy_tail(sequence,program.prefill_hidden.slice(1,static_cast<std::int32_t>(count)-1,1));
            if (prompt_end==512) {ordinary.detach_prefill();request.lifecycle=Lifecycle::Active;}
            else {ordinary.retire();sequence.window.layerwise_request.reset();}
        }
        // Actual ordinary decode operations consume a synthetic, already
        // accepted stream. Its deterministic marker schedule is independent of
        // the model's newly predicted output, which is not this row's evidence.
        auto& output=*sequence.window.layerwise_request;std::map<std::uint64_t,double> expected_pending;
        const auto swaps_before=sequence.window.swaps;program.arm_logprobs(false);
        core.memory_statistics=&*program.memory_candidate_statistics;
        execution::OrdinaryBatchContext batch{core,program.decoder->text_kv,*program.io.ordinary,
            *program.ordinary_host_ingress,*program.ordinary_host_egress,program.state_images->continuation_hidden_store()};
        for (std::uint32_t row=0;row<80;++row) {
            const auto begin=sequence.text_kv_valid;
            const TokenId consumed=row==0?259:row==17?260:row==18?265:row==35?266:0;
            sequence.ledger.push_back(consumed);sequence.prefix_identity.append_generated(1,0);
            sequence.prefix_digests.append_generated(std::span<const TokenId>(&consumed,1),0);
            check(ninfer::test::admit_layerwise_output(output,1)==1,"native Output exact tile admission failed");
            output.prepare_output(begin,std::span<const TokenId>(&consumed,1));
            check(program.prepare_window(sequence,begin,begin+1,false,false),"native Output append preparation failed");
            program.bind_sequence_kv(sequence);auto& ingress=*program.ordinary_host_ingress;
            const auto local=program.compact_position(sequence,begin);
            ingress.tokens[0]=consumed;ingress.cache_positions[0]=static_cast<std::int32_t>(local);
            ingress.sample_positions[0]=static_cast<std::int32_t>(begin+1);ingress.rope_positions[0]=static_cast<std::int32_t>(begin);
            ingress.text_kv_table_rows[0]=program.text_kv_addresses->bound_row(*address);
            ingress.state_source_slots[0]=ingress.state_destination_slots[0]=slot;ingress.sampling[0]=request.sampling_host;
            execution::ordinary_decode_batch(batch,1,{local+1,local+1},nullptr,&output.boundary());
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            if (row==19 || row==36 || row==52 || row==68) {
                auto pages=sequence.window.layer_views.layer(1).pages;
                if (pages.empty() || pages.back()!=begin/64) pages.push_back(begin/64);
                const auto mass=reference_mass(sequence.ledger,pages,begin);
                for (std::size_t i=0;i<pages.size();++i) expected_pending[std::uint64_t(pages[i])*64]+=mass[i];
            }
            program.read_memory_candidates();program.commit_memory_candidates(sequence,begin,begin+1,0,1);
            sequence.text_kv_valid=begin+1;program.commit_sequence_kv(sequence,begin+1,0);
            output.accept_output(sequence.window.stamp,1);sequence.execution_frontier=begin+1;
            program.copy_tail(sequence,program.io.ordinary->hidden.slice(1,0,1));
        }
        const auto accepted_output=sequence.window.layer_views.feedback->output.value();
        check(accepted_output.accepted_end==592 && accepted_output.parser.tokens==60 && accepted_output.layers[0].samples==4 &&
            sequence.window.swaps==swaps_before+1,"native Output used wrong scope/N/accepted frontier or Pressure threshold");
        for (const auto& value:accepted_output.layers[0].pending) check(std::abs(value.second-expected_pending[value.first])<8e-3,
            "native accepted Output mass differs from independent represented FP64 reference");
        output.retire();sequence.window.layerwise_request.reset();
        const auto finished=sequence.window.layer_views.feedback->output.value();
        check(!finished.active && finished.layers[0].samples==4 && finished.layers[0].rounds==1 && finished.layers[0].pending.empty(),
            "native Output finish reset N or retained unpublished candidate mass");
        for (const auto& value:finished.layers[0].scores) check(std::abs(value.second-expected_pending[value.first]/4)<2e-3,
            "native Output finish did not publish literal sum/N");
        request.retire();
        check(program.text_kv_addresses->release_after_deactivate(*address),"Program fixture leaked its active KV address");sequence.kv.reset();
        check(program.state_store->release(*state),"Program fixture leaked native StateImage");sequence.state={};
        std::cout<<"PASS actual Program prefix320 + fresh Query3 + tool61/64/64 + Output80: cold page1, whole Query once, independent native mass, unsampled accepted frontier, nonrolling budget128, rolling Output Pressure and accepted scope60/N4\n";
    }
    static void run_thinking_tail_pressure(bool sample_thinking) {
        DeviceContext device(0);fixture::ModelFixture artifact(true,2,
            "{%- for message in messages -%}{{ message['content'] }}{%- endfor -%}");
        ninfer::artifact::Reader reader(artifact.file.entry);
        auto model=qwen::materialize_model(qwen::plan_load(reader,{},{},qwen::rank_tiers(device)),device);
        const execution::Parameters parameters(*model);
        constexpr std::uint32_t capacity=384,budget=192,reserve=192;
        EngineOptions options;options.max_context=1024;options.prefill_chunk=128;options.max_concurrency=1;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(capacity);options.cuda_graph_mode=CudaGraphMode::Off;
        options.kvmem.selected_tokens=budget;options.kvmem.reserve_tokens=reserve;
        options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;
        options.kvmem.layerwise_sample_thinking=sample_thinking;
        options.kvmem.layerwise_sink_tokens=64;options.kvmem.layerwise_recent_tokens=64;
        options.kvmem.layerwise.metadata_bytes=64u<<20;
        options.kvmem.host_bytes=16u<<20;options.kvmem.disk_bytes=0;
        options.context_cache.device_state_slots=1;options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
        options.context_cache.max_private_continuations=2;options.context_cache.max_shared_prefixes=0;options.context_cache.max_long_anchors_per_continuation=0;
        auto planner=make_sequence_planner_impl(parameters,device,options,0);
        auto plan=finalize_sequence_plan_impl(std::move(planner),capacity/64);
        ProgramImpl program(parameters,*plan,device,{},{},nullptr);
        auto& sequence=program.continuation_states[0];sequence.lane=0;
        const auto state=program.state_store->reserve_reset(program.compute_streams);
        const auto address=program.text_kv_addresses->create_active(capacity/64,0,program.compute_streams);
        check(bool(state)&&bool(address),"thinking-tail fixture could not admit state/address");
        sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,{}};
        program.refresh_state_views(sequence);
        const auto slot=program.state_store->physical_slot(*state);
        auto& request=program.requests[0];
        auto make_prompt=[](std::uint32_t n) {
            PreparedPromptData prompt;prompt.token_ids.assign(n,0);prompt.token_types.assign(n,0);
            prompt.positions.resize(3*n);
            for (std::uint32_t axis=0;axis<3;++axis)
                for (std::uint32_t at=0;at<n;++at) prompt.positions[axis*n+at]=static_cast<std::int32_t>(at);
            return prompt;
        };
        execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),nullptr,program.io,program.prefill_hidden,program.prefill_chunk,ProposalHead::Full};
        // Turn 1: prefill 256 tokens (pages 0..3) and decode 16 non-thinking tokens
        // so Turn 1 commits positive output scores on pages 0..3 and ends at history=272 (page 4 partial).
        request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;
        request.prefill->prompt=make_prompt(256);request.prefill->prompt_tokens=256;request.prefill->cursor=0;
        sequence.ledger=request.prefill->prompt.token_ids;
        sequence.prefix_identity.assign(request.prefill->prompt);sequence.prefix_digests.assign(request.prefill->prompt);
        program.activate_layerwise_request(sequence,request,32);
        const auto expected_scope=sample_thinking?kvmem::LayerwiseOutputScope::All:kvmem::LayerwiseOutputScope::NonThinking;
        check(sequence.window.layerwise_request->options().output.scope==expected_scope,
            "activate_layerwise_request did not wire layerwise_sample_thinking to output.scope");
        core.memory_statistics=&*program.memory_statistics;
        execution::PrefillContext pctx{core,{},{},program.decoder->text_kv,nullptr,nullptr,0,nullptr,nullptr,slot,slot};
        pctx.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
        for (std::uint32_t begin=0;begin<256;begin+=64) {
            auto& owner=*sequence.window.layerwise_request;
            check(ninfer::test::admit_layerwise_prefill(owner,64)==64,"turn1 prefill admission failed");
            owner.prepare_prefill(begin,64);
            check(program.prepare_window(sequence,begin,begin+64,false,false),"turn1 prepare_window failed");
            program.bind_sequence_kv(sequence);pctx.text_kv=program.text_kv_view(sequence);pctx.text_kv_base=begin;
            pctx.cache_position_shift=sequence.window.removed_tokens;program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            const auto res=execution::prefill_text_chunk(pctx,request.prefill->prompt.token_ids,64,{},false,&owner.boundary());
            check(res.processed_tokens==64,"turn1 prefill lost rows");
            program.commit_memory_statistics(sequence,begin,begin+64);
            sequence.text_kv_valid=sequence.execution_frontier=request.prefill->cursor=begin+64;
            program.commit_sequence_kv(sequence,begin+64,0);
            owner.accept_prefill(begin,begin+64);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,63,1));
        }
        sequence.window.layerwise_request->detach_prefill();request.prefill.reset();request.lifecycle=Lifecycle::Active;
        program.arm_logprobs(false);
        core.memory_statistics=&*program.memory_candidate_statistics;
        execution::OrdinaryBatchContext batch{core,program.decoder->text_kv,*program.io.ordinary,
            *program.ordinary_host_ingress,*program.ordinary_host_egress,program.state_images->continuation_hidden_store()};
        auto decode_tokens=[&](const std::vector<TokenId>& tokens) {
            auto& out=*sequence.window.layerwise_request;
            for (TokenId consumed:tokens) {
                const auto begin=sequence.text_kv_valid;
                sequence.ledger.push_back(consumed);sequence.prefix_identity.append_generated(1,0);
                sequence.prefix_digests.append_generated(std::span<const TokenId>(&consumed,1),0);
                check(ninfer::test::admit_layerwise_output(out,1)==1,"decode output admission failed");
                out.prepare_output(begin,std::span<const TokenId>(&consumed,1));
                check(program.prepare_window(sequence,begin,begin+1,false,false),"decode prepare_window failed");
                program.bind_sequence_kv(sequence);auto& ingress=*program.ordinary_host_ingress;
                const auto local=program.compact_position(sequence,begin);
                ingress.tokens[0]=consumed;ingress.cache_positions[0]=static_cast<std::int32_t>(local);
                ingress.sample_positions[0]=static_cast<std::int32_t>(begin+1);ingress.rope_positions[0]=static_cast<std::int32_t>(begin);
                ingress.text_kv_table_rows[0]=program.text_kv_addresses->bound_row(*address);
                ingress.state_source_slots[0]=ingress.state_destination_slots[0]=slot;ingress.sampling[0]=request.sampling_host;
                execution::ordinary_decode_batch(batch,1,{local+1,local+1},nullptr,&out.boundary());
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                program.read_memory_candidates();program.commit_memory_candidates(sequence,begin,begin+1,0,1);
                sequence.text_kv_valid=sequence.execution_frontier=begin+1;
                program.commit_sequence_kv(sequence,begin+1,0);
                out.accept_output(sequence.window.stamp,1);
                program.copy_tail(sequence,program.io.ordinary->hidden.slice(1,0,1));
            }
        };
        // 16 non-thinking tokens (row 0 is sampled -> positive output scores on pages 0..3).
        decode_tokens(std::vector<TokenId>(16,0));
        sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();
        const auto turn1_out=sequence.window.layer_views.feedback->output.value();
        check(turn1_out.layers[0].rounds==1 && !turn1_out.layers[0].scores.empty(),"turn1 did not commit prior output scores");

        // Turn 2: ordinary tool continuation (keep_selected=true, no Query span)
        // prefilling 48 new tokens (272..320, filling page 4) so resident pages are
        // {0,1,2,3,4} (visible=320 == capacity-64) with page 4 newly appended.
        request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;
        request.prefill->prompt=make_prompt(320);request.prefill->prompt_tokens=320;request.prefill->cursor=272;
        bind_layerwise_query_source(request.prefill->prompt,LayerwisePromptPolicy{.bound=true,.keep_selected=true});
        sequence.ledger=request.prefill->prompt.token_ids;
        sequence.prefix_identity.assign(request.prefill->prompt);sequence.prefix_digests.assign(request.prefill->prompt);
        program.activate_layerwise_request(sequence,request,256);
        core.memory_statistics=&*program.memory_statistics;
        {
            auto& owner=*sequence.window.layerwise_request;
            check(ninfer::test::admit_layerwise_prefill(owner,48)==48,"turn2 tool continuation prefill admission failed");
            owner.prepare_prefill(272,48);
            check(program.prepare_window(sequence,272,320,false,false),"turn2 prepare_window failed");
            program.bind_sequence_kv(sequence);pctx.text_kv=program.text_kv_view(sequence);pctx.text_kv_base=272;
            pctx.cache_position_shift=sequence.window.removed_tokens;program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            const auto res=execution::prefill_text_chunk(pctx,request.prefill->prompt.token_ids,48,{},false,&owner.boundary());
            check(res.processed_tokens==48,"turn2 prefill lost rows");
            program.commit_memory_statistics(sequence,272,320);
            sequence.text_kv_valid=sequence.execution_frontier=request.prefill->cursor=320;
            program.commit_sequence_kv(sequence,320,0);
            owner.accept_prefill(272,320);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,47,1));
        }
        sequence.window.layerwise_request->detach_prefill();request.prefill.reset();request.lifecycle=Lifecycle::Active;
        core.memory_statistics=&*program.memory_candidate_statistics;
        check(sequence.window.layer_views.layer(1).pages==std::vector<std::uint32_t>({0,1,2,3,4}),
            "turn2 prefill did not reach capacity-64 with new gen page 4");

        // Decode 1 token (<think> = 259): triggers rolling decode Pressure #1 (5 -> 3 pages).
        // Sink (0) + newly appended tail pages (3, 4) MUST survive; older pages (1, 2) evict.
        const auto swaps_before_p1=sequence.window.swaps;
        decode_tokens({259});
        check(sequence.window.swaps==swaps_before_p1+1,"rolling decode Pressure #1 did not fire at capacity-64");
        check(sequence.window.layer_views.layer(1).pages==std::vector<std::uint32_t>({0,3,4,5}),
            "Pressure #1 evicted newly appended gen page 4 instead of older budget pages");

        // Decode 128 pure <think> body tokens (321..449): crosses history=448 (visible=320 == capacity-64),
        // triggering rolling decode Pressure #2 mid-<think>!
        const auto swaps_before_p2=sequence.window.swaps;
        decode_tokens(std::vector<TokenId>(128,0));
        check(sequence.window.swaps==swaps_before_p2+1,"rolling decode Pressure #2 did not fire mid-<think>");
        check(sequence.window.layer_views.layer(1).pages==std::vector<std::uint32_t>({0,5,6,7}),
            "Pressure #2 evicted newly generated <think> pages (5,6) instead of older budget pages");
        const auto turn2_out=sequence.window.layer_views.feedback->output.value();
        check(turn2_out.parser.thinking,"output scope parser lost <think> state");
        if (sample_thinking) {
            check(turn2_out.layers[0].samples==8,"sample_thinking=true did not sample <think> decode rows");
        } else {
            check(turn2_out.layers[0].samples==0,"sample_thinking=false unexpectedly sampled <think> decode rows");
        }
        sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();
        request.retire();
        check(program.text_kv_addresses->release_after_deactivate(*address),"thinking-tail fixture leaked KV address");sequence.kv.reset();
        check(program.state_store->release(*state),"thinking-tail fixture leaked StateImage");sequence.state={};
        std::cout<<"PASS thinking-tail rolling Pressure (sample_thinking="<<(sample_thinking?"on":"off")
                 <<", samples="<<turn2_out.layers[0].samples<<"): preserved gen/tail pages {3,4}->{5,6} across two mid-<think> Pressure compactions\n";
    }
    static void run_public_owner(bool minimal_budget=false,std::uint32_t score_tokens=64) {
        DeviceContext device(0);fixture::ModelFixture artifact(true,2,
            "{%- for message in messages -%}{{ message['content'] }}{%- endfor -%}");
        ninfer::artifact::Reader reader(artifact.file.entry);
        auto model=qwen::materialize_model(qwen::plan_load(reader,{}, {},qwen::rank_tiers(device)),device);
        const execution::Parameters parameters(*model);
        const std::uint32_t prefix=minimal_budget?128:320,query_rows=minimal_budget?80:144,end=prefix+query_rows;
        const std::uint32_t capacity=minimal_budget?320:448;
        EngineOptions options;options.max_context=512;options.prefill_chunk=128;options.max_concurrency=1;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(capacity);options.cuda_graph_mode=CudaGraphMode::Off;
        options.kvmem.selected_tokens=minimal_budget?128:192;options.kvmem.reserve_tokens=minimal_budget?192:256;
        options.kvmem.layerwise_score_tokens=score_tokens;
        options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;
        options.kvmem.layerwise_sink_tokens=minimal_budget?0:64;options.kvmem.layerwise_recent_tokens=minimal_budget?0:64;
        // This quota-isolation fixture deliberately holds a 32 MiB source lease.
        // Automatic model-sized metadata can be smaller than that test allocation.
        options.kvmem.layerwise.metadata_bytes=64u<<20;
        options.kvmem.host_bytes=16u<<20;options.kvmem.disk_bytes=16u<<20;options.kvmem.disk_path=artifact.file.directory;
        options.context_cache.device_state_slots=1;options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
        options.context_cache.max_private_continuations=2;options.context_cache.max_shared_prefixes=0;options.context_cache.max_long_anchors_per_continuation=0;
        auto planner=make_sequence_planner_impl(parameters,device,options,0);auto plan=finalize_sequence_plan_impl(std::move(planner),capacity/64);
        ProgramImpl program(parameters,*plan,device,{},{},nullptr);auto& sequence=program.continuation_states[0];sequence.lane=0;
        auto frontend=qwen::make_frontend(model->resources(),{.vision_enabled=false,.max_context=512});
        const auto message=[](ChatRole role,std::string text) {
            ChatMessage value;value.role=role;value.parts.push_back({.text=std::move(text)});return value;
        };
        PromptInput document;document.messages.push_back(message(ChatRole::User,std::string(prefix-1,'D')));
        auto first=frontend.prepare(document);
        const auto& first_data=PreparedPromptAccess::view(first);
        check(first_data.memory_query_inferred && !first_data.memory_query_has_history &&
            !program.layerwise_envelope(first_data,0).query,"real first-document Frontend preparation inferred an atomic Query");
        PromptInput conversation=document;conversation.messages.push_back(message(ChatRole::Assistant,"!"));
        conversation.messages.push_back(message(ChatRole::User,std::string(query_rows,'Q')));
        auto prepared=frontend.prepare(conversation);const auto& prepared_data=PreparedPromptAccess::view(prepared);
        check(prepared_data.token_ids.size()==end && prepared_data.memory_query &&
            prepared_data.memory_query->begin==prefix && prepared_data.memory_query->count==query_rows &&
            prepared_data.memory_query_inferred && prepared_data.memory_query_has_history,
            "real chat tokenizer/template did not bind the complete final-user Query span");
        if (!minimal_budget) {
            PromptInput short_query;
            short_query.messages.push_back(message(ChatRole::User,std::string(191,'D')));
            short_query.messages.push_back(message(ChatRole::Assistant,"!"));
            short_query.messages.push_back(message(ChatRole::User,"QQQQ"));
            const auto input=frontend.prepare(short_query);
            const auto& data=PreparedPromptAccess::view(input);
            check(data.token_ids.size()==196 && data.memory_query && data.memory_query->begin==192,
                "unexpected public Query coordinates in output headroom fixture");
            for (const std::uint32_t output : {1U,256U,300U}) {
                const kvmem::LayerwiseWindowPlan window(program.layerwise_envelope(data,output),capacity);
                const auto evaluation=window.query_evaluation();
                check(evaluation && evaluation->begin==192 &&
                      window.selection_budget(evaluation->begin)==options.kvmem.selected_tokens,
                    "declared output cap consumed the public Query's historical KV budget");
                check(window.action({384,384})==kvmem::LayerwiseWindowAction::Pressure,
                    "rolling Query output missed its first accepted resident boundary");
            }
        }
        PromptInput continuation=conversation;continuation.messages.push_back(message(ChatRole::Assistant,"running tool"));
        continuation.messages.back().tool_calls.push_back({"call_1","lookup","{}"});
        continuation.messages.push_back(message(ChatRole::Tool,"tool result"));
        continuation.messages.back().tool_call_id="call_1";
        auto tool=frontend.prepare(continuation);
        check(!PreparedPromptAccess::view(tool).memory_query,"real tool continuation retained a historical user Query");
        check(program.layerwise_query_storage && program.layerwise_query_storage->bytes()>=
            native_query_device_bound(model->config().text,128),"public native strategy omitted startup GPU admission");
        const auto state=program.state_store->reserve_reset(program.compute_streams);
        const auto address=program.text_kv_addresses->create_active(capacity/64,0,program.compute_streams);
        check(bool(state)&&bool(address),"public native owner could not admit state/address");
        sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,{}};program.refresh_state_views(sequence);
        auto& request=program.requests[0];request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;auto& staged=*request.prefill;
        staged.prompt_tokens=end;staged.prompt=PreparedPromptAccess::take(std::move(prepared));sequence.ledger=staged.prompt.token_ids;
        sequence.prefix_identity.assign(staged.prompt);sequence.prefix_digests.assign(staged.prompt);
        staged.prompt.memory_query=TokenSpan{0,end};bool refused=false;
        try {(void)program.layerwise_envelope(staged.prompt,0);} catch (const RequestError& error) {refused=error.kind()==RequestErrorKind::ContextLengthExceeded;}
        check(refused && sequence.text_kv_valid==0,"explicit oversized public Query was truncated or changed native history");
        staged.prompt.memory_query_inferred=true;staged.prompt.memory_query_has_history=false;
        check(!program.layerwise_envelope(staged.prompt,0).query,"first document inference was treated as explicit oversized Query");
        staged.prompt.memory_query=TokenSpan{prefix,query_rows};staged.prompt.memory_query_has_history=true;
        // The seeded prefix is an ordinary (no-Query) layerwise forward. Its
        // accepted statistics must never enter the legacy three-layer reader.
        auto question_prompt=std::move(staged.prompt);staged.prompt={};
        staged.prompt.token_ids.assign(question_prompt.token_ids.begin(),question_prompt.token_ids.begin()+prefix);
        staged.prompt.token_types.resize(prefix);staged.prompt.positions.resize(3*prefix);
        for (unsigned axis=0;axis<3;++axis) std::copy_n(question_prompt.positions.begin()+axis*end,prefix,staged.prompt.positions.begin()+axis*prefix);
        staged.prompt_tokens=prefix;program.activate_layerwise_request(sequence,request,0);
        const auto slot=program.state_store->physical_slot(*state);
        execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),nullptr,program.io,program.prefill_hidden,program.prefill_chunk,ProposalHead::Full};
        core.memory_statistics=&*program.memory_statistics;
        execution::PrefillContext context{core,{}, {},program.decoder->text_kv,nullptr,nullptr,0,nullptr,nullptr,slot,slot};
        context.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
        for (std::uint32_t begin=0;begin<prefix;begin+=64) {
            auto& owner=*sequence.window.layerwise_request;
            check(ninfer::test::admit_layerwise_prefill(owner,64)==64,"prefix bootstrap did not admit a complete block");owner.prepare_prefill(begin,64);
            check(program.prepare_window(sequence,begin,begin+64,false,false),"public source native preparation failed");
            program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.text_kv_base=begin;
            context.cache_position_shift=sequence.window.removed_tokens;program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            const auto result=execution::prefill_text_chunk(context,staged.prompt.token_ids,64,{},false,&owner.boundary());
            check(result.processed_tokens==64,"public native source lost rows");program.commit_memory_statistics(sequence,begin,begin+64);
            sequence.text_kv_valid=sequence.execution_frontier=staged.cursor=begin+64;program.commit_sequence_kv(sequence,begin+64,0);
            owner.accept_prefill(begin,begin+64);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,63,1));
        }
        (void)program.layerwise_catalog(sequence);std::vector<kvmem::LayerwisePressureChoice> choices;
        for (const auto& layer:sequence.window.layer_views.target) {kvmem::LayerwisePressureChoice choice;choice.model_layer=layer.model_layer;
            for (std::uint32_t id=0;id<prefix/64;++id) choice.candidates.push_back(id);
            choice.selected=minimal_budget?std::vector<std::uint64_t>{1}:std::vector<std::uint64_t>{0,3,4};choices.push_back(std::move(choice));}
        program.compact_layerwise_pressure(sequence,choices);sequence.execution_frontier=prefix;staged.base=prefix;
        std::shared_ptr<KvmemPrefixCheckpoint> checkpoint=program.capture_memory_checkpoint(sequence);
        program.memory_checkpoint_slot(sequence.window,KvmemCheckpointKind::PromptTail)=checkpoint;
        sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();
        staged.prompt=std::move(question_prompt);staged.prompt_tokens=end;
        // This in-lane fixture retains the address. As at history activation,
        // bind the next request's native Query span before enabling its owner.
        const auto bound_query=program.memory_query_span(staged.prompt);
        sequence.window.query_begin=bound_query.begin;sequence.window.query_end=bound_query.begin+bound_query.count;
        const auto prefix_chunks=sequence.window.layer_views.feedback->prefill.layers[0].chunks;
        const auto prefix_samples=sequence.window.layer_views.feedback->prefill.layers[0].samples;
        program.memory_payload_storage.trim(0);program.activate_layerwise_request(sequence,request,0);
        check(sequence.window.layerwise_request->options().query.borrow_program_buffers && !sequence.window.query_capture,
            "public layerwise activation used legacy probe or request-local GPU allocation");
        std::uint64_t projected=0,attended=0,scored=0;std::uint32_t calls=0;
        while (request.prefill) {
            check(++calls<80,"actual Program public prefill failed finite progress");
            if (request.prefill->layerwise_query) {const auto& query=*request.prefill->layerwise_query;
                projected=std::max(projected,query.work().projected_rows);attended=std::max(attended,query.work().attended_rows);
                scored=std::max(scored,query.scored_rows());}
            (void)program.advance_prefill(sequence,request,nullptr);
        }
        check(projected==2*query_rows && attended==2*query_rows && scored==2*query_rows,
            "public Program did not evaluate the Query exactly once per target layer");
        check(sequence.text_kv_valid==end && sequence.window.layer_views.feedback->output->accepted_end==end &&
            !sequence.window.query_tokens,"public Program lost the accepted frontier or retained legacy Q");
        for (const auto& layer:sequence.window.layer_views.feedback->prefill.layers)
            check(layer.chunks==prefix_chunks+1 && layer.samples==prefix_samples+(query_rows+31)/32 &&
                layer.end==end,"public Program did not publish exactly one complete Query feedback frame");
        std::cout<<"metadata phase: public forward accepted\n"<<std::flush;
        {
            auto policy=sequence.window.coverage.policy();policy.enabled=true;policy.host_bytes=16u<<20;
            sequence.window.coverage=kvmem::CheckpointArchive<KvmemCheckpointRecord>(policy);
            auto independent=sequence.window.source_versions->reserve(32u<<20);
            check(program.memory_summary().kvmem.checkpoint_bytes>policy.host_bytes,
                "metadata quota fixture did not exceed the separate checkpoint Host allowance");
            auto accepted=program.capture_memory_checkpoint(sequence);
            check(accepted->prefix.size()==end && accepted->canonical_source && accepted->state,
                "independently admitted source metadata consumed the native checkpoint Host quota");
            policy.host_bytes=1;sequence.window.coverage=kvmem::CheckpointArchive<KvmemCheckpointRecord>(policy);
            bool rejected=false;try {program.checkpoint_memory_room(sequence.window,1,true);}
            catch (const std::runtime_error&) {rejected=true;}
            check(rejected && sequence.text_kv_valid==end && sequence.window.stamp.valid,
                "separate source metadata bypassed actual native checkpoint Host admission");
            policy.host_bytes=16u<<20;sequence.window.coverage=kvmem::CheckpointArchive<KvmemCheckpointRecord>(policy);
        }
        sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();request.retire();
        if (minimal_budget) {
            // The fixture drives prefill directly. Complete the scheduler's
            // transition at the independently verified accepted KV/state frontier.
            check(sequence.text_kv_valid==end && sequence.window.stamp.frontier==end &&
                sequence.tail_hidden_valid,"endpoint fixture did not reach the accepted boundary");
            sequence.execution_frontier=end;
            for (auto kind:checkpoint_kinds(sequence.window))
                if (auto& cp=program.memory_checkpoint_slot(sequence.window,kind);cp && cp->prefix.size()==end)
                    cp.reset(); // Exercise capture rather than the same-frontier fast path.
            request.lifecycle=Lifecycle::Finishable;
            request.allow_memory_reuse=true;
            auto& account=program.layerwise_source_account;
            program.memory_checkpoint_pool->trim();
            auto& idle=program.memory_histories[0];
            idle.emplace();
            idle->stamp.session.id=901;
            idle->source_versions=account;
            idle->statistics_metadata=account->reserve(4u<<20);
            // Reclamation selects retained checkpoints, not an empty history.
            program.memory_checkpoint_slot(*idle,KvmemCheckpointKind::PromptTail)=checkpoint;
            auto held=account->reserve(account->limit()-account->charged_bytes());
            request.prefill.emplace();
            request.prefill->memory_restore_generation=idle->stamp.session.id;
            // A retained directory is borrowed by an actual materialization
            // transaction. A detached Prefill field alone is not a restore.
            auto& restoring=program.context_transaction_.emplace<ProgramImpl::MaterializationTransaction>();
            restoring.destination=runtime::LaneId{sequence.lane};
            check(program.borrowed_memory_history()==idle->stamp.session.id,
                "endpoint fixture did not establish its active restore borrow");
            const auto count=program.memory_history_evictions;
            program.capture_memory_endpoint(sequence,request);
            check(idle && program.memory_history_evictions==count &&
                !program.memory_checkpoint(sequence.window,KvmemCheckpointKind::Endpoint),
                "endpoint evicted a protected restore or published a partial checkpoint");
            program.context_transaction_.emplace<std::monostate>();
            check(!program.borrowed_memory_history(),"retired restore retained its directory borrow");
            request.prefill.reset();
            program.capture_memory_endpoint(sequence,request);
            const auto* endpoint=program.memory_checkpoint(sequence.window,KvmemCheckpointKind::Endpoint);
            check(!idle && program.memory_history_evictions==count+1 && endpoint &&
                endpoint->prefix.size()==end && endpoint->state && endpoint->canonical_source &&
                sequence.window.stamp.valid,"endpoint did not reclaim an idle history and publish the accepted state");
            request.retire();
        }
        check(program.text_kv_addresses->release_after_deactivate(*address),"public owner leaked native address");sequence.kv.reset();
        check(program.state_store->release(*state),"public owner leaked native StateImage");sequence.state={};
        if (!minimal_budget) {
            std::cout<<"metadata phase: retained history fork\n"<<std::flush;
            const auto source_account=program.layerwise_source_account;
            const auto feedback_account=program.layerwise_feedback_account;
            check(source_account && feedback_account && sequence.window.source_versions==source_account,
                "native history did not bind its Program's fixed metadata partitions");
            const auto source_before=source_account->charged_bytes();
            {check(checkpoint && checkpoint->prefix.size()==prefix,"fork fixture lost its exact prefix checkpoint");
                auto fork=program.fork_memory_history(sequence.window,*checkpoint);
                check(fork->source_versions==source_account && source_account->charged_bytes()>source_before,
                    "native fork acquired an independent full metadata allowance");}
            check(source_account->charged_bytes()==source_before,"native fork retained its private index/CP metadata after release");
            const auto saved_feedback=sequence.window.layer_views.feedback;
            check(saved_feedback->metadata.account()==source_account,"retirement left immutable feedback on the runtime account");
            const auto feedback_before=feedback_account->charged_bytes();
            {auto alias=saved_feedback;check(source_account->charged_bytes()==source_before && feedback_account->charged_bytes()==feedback_before,
                "native feedback alias multiplied its shared metadata charge");}
            auto retained_feedback=saved_feedback->fork({saved_feedback->prefill.session.id+1000,1});
            check(source_account->charged_bytes()==source_before+retained_feedback->metadata.bytes() &&
                feedback_account->charged_bytes()==feedback_before,"native feedback deep fork escaped retained metadata accounting");
            auto retained_cp=program.memory_checkpoint_slot(sequence.window,KvmemCheckpointKind::PromptTail);
            check(retained_cp && retained_cp->metadata_charge,"native checkpoint omitted its retained metadata lease");
            program.memory_histories[0]=std::move(sequence.window);sequence.window={};
            std::cout<<"metadata phase: new history admission\n"<<std::flush;
            sequence.text_kv_valid=sequence.execution_frontier=0;sequence.tail_hidden_valid=false;
            request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;
            auto& fresh=*request.prefill;fresh.prompt_tokens=80;
            fresh.prompt=PreparedPromptAccess::take(frontend.prepare_tokens(std::vector<TokenId>(80,0)));
            fresh.prompt.memory_query=TokenSpan{0,80};fresh.prompt.memory_query_inferred=false;
            sequence.ledger=fresh.prompt.token_ids;sequence.prefix_identity.assign(fresh.prompt);sequence.prefix_digests.assign(fresh.prompt);
            const auto fresh_state=program.state_store->reserve_reset(program.compute_streams);
            const auto fresh_address=program.text_kv_addresses->create_active(capacity/64,0,program.compute_streams);
            check(bool(fresh_state)&&bool(fresh_address),"new history quota fixture could not reserve native state/address");
            sequence.state.read=sequence.state.write=*fresh_state;sequence.kv=SequenceKVBundle{*fresh_address,{}};program.refresh_state_views(sequence);
            {
                auto full=source_account->reserve(source_account->limit()-source_account->charged_bytes());
                bool rejected=false;try {program.activate_layerwise_request(sequence,request,0);}
                catch (const kvmem::MemoryError& error) {rejected=error.code()==kvmem::MemoryErrorCode::BudgetExceeded;}
                check(rejected && !sequence.window.layerwise_request && sequence.text_kv_valid==0 &&
                    source_account->charged_bytes()==source_account->limit() && retained_cp->state,
                    "fresh history escaped the Program's exhausted source quota or damaged its retained CP");
            }
            program.activate_layerwise_request(sequence,request,0);
            std::cout<<"metadata phase: new history owner active\n"<<std::flush;
            check(sequence.window.source_versions==source_account && program.layerwise_feedback_account==feedback_account,
                "new history multiplied the Program metadata envelope");
            {
                auto full=source_account->reserve(source_account->limit()-source_account->charged_bytes());
                const auto runtime_charge=feedback_account->charged_bytes();bool rejected=false;
                try {(void)saved_feedback->fork({saved_feedback->prefill.session.id+2000,1});}
                catch (const std::length_error&) {rejected=true;}
                check(rejected && source_account->charged_bytes()==source_account->limit() &&
                    feedback_account->charged_bytes()==runtime_charge,"retained fork escaped its exhausted source quota");
            }
            auto retry=saved_feedback->fork({saved_feedback->prefill.session.id+2000,1});
            check(retry->metadata.account()==source_account,"released retained capacity could not fund a feedback copy");
            sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();request.retire();
            program.memory_histories[0].reset();
            check(retained_cp->state && retained_feedback->metadata.account()==source_account &&
                source_account->charged_bytes()>=retained_cp->metadata_charge->bytes()+retained_feedback->metadata.bytes()+retry->metadata.bytes(),
                "clearing a history released metadata still held by native CP/feedback leases");
            check(program.text_kv_addresses->release_after_deactivate(*fresh_address),"quota retry leaked its fresh native address");sequence.kv.reset();
            check(program.state_store->release(*fresh_state),"quota retry leaked its fresh StateImage");sequence.state={};
        }
        std::cout<<"PASS real Frontend tokenizer/chat binding: first document ordinary, final-user complete Query"<<query_rows
            <<", K"<<options.kvmem.selected_tokens<<"/G"<<options.kvmem.reserve_tokens
            <<", tool continuation no Query, startup GPU slab, actual GDN+2Attention once, independent metadata/CP quotas\n";
    }
    static void run_mtp(const std::filesystem::path& artifact,int output_case=0,bool pipeline=false,bool multi_gpu=false,bool tensor=false,std::uint32_t tensor_ranks=2,
        KvCacheStorage storage=KvCacheStorage::BFloat16) {
        // Use a previously converted, native-qualified model. A synthetic BF16
        // MTP K/V bank is outside the native paired projection contract.
        const bool import_case=output_case==3;
        const bool public_case=output_case==4;
        const bool output_run=output_case==1 || output_case==2;
        const std::uint32_t A=import_case?640:(public_case?384:256),T=import_case?81:(public_case?144:50),E=A+T;
        const std::uint32_t source_end=import_case?635:A,capacity=import_case?768:(public_case?512:320);
        const std::uint32_t generation=public_case?256:192;
        for (const auto strategy:{kvmem::LayerwiseMtpHistory::FirstLayer,kvmem::LayerwiseMtpHistory::UpstreamGlobal}) {
            check(!tensor || (tensor_ranks>=2 && tensor_ranks<=8),"tensor fixture rank count is outside its finite scope");
            std::vector<int> devices(tensor?tensor_ranks:2);
            for (std::size_t rank=0;rank<devices.size();++rank) devices[rank]=multi_gpu?static_cast<int>(rank%2):0;
            DeviceContext device(pipeline?std::span<const int>(devices):std::span<const int>(devices).first(1));
            ninfer::artifact::Reader reader(artifact);
            ninfer::models::LoadOptions load;load.speculative=SpeculativeBackend::Mtp;load.ranks=device.size();
            load.tensor_parallel=tensor;if (tensor) load.tensor_split.assign(tensor_ranks,1.0);
            auto model=qwen::materialize_model(qwen::plan_load(reader,load,{},qwen::rank_tiers(device)),device);
            const execution::Parameters parameters(*model);
            const auto full_layers=model->config().text.full_attention_layers;
            check(full_layers>=2,"MTP branch proof needs at least two actual target attention layers");
            if (tensor) {
                const auto keys=model->config().text.attention->num_key_value_heads;
                std::uint32_t owners=0,first=UINT32_MAX;bool unequal=false;
                std::cout<<"TP native partition ranks="<<device.size()<<" local_kv_heads=";
                for (const auto& share:parameters.text.tensor_shares) {
                    const auto n=share.kv_head_end-share.kv_head_begin;owners+=n!=0;
                    if (first==UINT32_MAX) first=n;else unequal|=n!=first;
                    std::cout<<n<<',';
                }
                std::cout<<" attention_owners="<<owners<<'\n';
                if (tensor_ranks>keys) check(owners==keys && owners<tensor_ranks,
                    "tensor edge fixture did not create an actual FFN/GDN-only rank");
                if (tensor_ranks<=keys && keys%tensor_ranks) check(unequal,
                    "tensor edge fixture did not create actual unequal attention head ranges");
            }
            EngineOptions options;options.max_context=import_case?1024:(public_case?768:512);options.prefill_chunk=128;options.max_concurrency=1;
            options.kv_cache=storage;
            if (pipeline) options.devices=devices;
            options.tensor_parallel=tensor;options.tensor_split=load.tensor_split;
            options.kv_capacity=KvCapacityPolicy::explicit_capacity(capacity);options.cuda_graph_mode=CudaGraphMode::Off;
            options.speculative.backend=SpeculativeBackend::Mtp;options.speculative.draft_tokens=1;
            options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;options.kvmem.layerwise_mtp_history=strategy;
            options.kvmem.selected_tokens=capacity-generation;options.kvmem.reserve_tokens=generation;
            options.kvmem.layerwise_sink_tokens=0;options.kvmem.layerwise_recent_tokens=0;
            options.kvmem.host_bytes=512u<<20;options.kvmem.layerwise.metadata_bytes=512u<<20;
            options.context_cache.device_state_slots=1;options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
            options.context_cache.max_private_continuations=1;options.context_cache.max_shared_prefixes=0;options.context_cache.max_long_anchors_per_continuation=0;
            auto planner=make_sequence_planner_impl(parameters,device,options,0);auto plan=finalize_sequence_plan_impl(std::move(planner),capacity/64);
            ProgramImpl program(parameters,*plan,device,{},{},nullptr);auto& sequence=program.continuation_states[0];sequence.lane=0;
            const auto state=program.state_store->reserve_reset(program.compute_streams);
            const auto address=program.text_kv_addresses->create_active(capacity/64,0,program.compute_streams);
            // MTP's physical verifier owns one private scratch page beyond
            // the logical window, matching the public Engine's entitlement.
            const auto auxiliary=program.backend_kv_addresses->create_active(capacity/64+1,0,program.compute_streams);
            check(bool(state)&&bool(address)&&bool(auxiliary),"MTP fixture could not reserve native state and both pools");
            sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,*auxiliary};program.refresh_state_views(sequence);
            auto& request=program.requests[0];request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;auto& staged=*request.prefill;
            program.install_sampling(sequence,request,{});
            staged.prompt_tokens=E;staged.prompt.token_ids.resize(E,0);staged.prompt.token_types.resize(E);staged.prompt.positions.resize(3*E);
            for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<E;++i) staged.prompt.positions[axis*E+i]=i;
            if (import_case) {
                // The nonaligned635 prefix is the COMPLETE first public
                // request, not an intermediate tile of the later721 request.
                staged.prompt_tokens=source_end;staged.prompt.token_ids.resize(source_end);
                staged.prompt.token_types.resize(source_end);staged.prompt.positions.resize(3*source_end);
                for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<source_end;++i)
                    staged.prompt.positions[axis*source_end+i]=i;
            }
            sequence.ledger=staged.prompt.token_ids;
            sequence.prefix_identity.assign(staged.prompt);sequence.prefix_digests.assign(staged.prompt);
            const auto slot=program.state_store->physical_slot(*state);
            execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),nullptr,
                program.io,program.prefill_hidden,program.prefill_chunk,ProposalHead::Full};core.memory_statistics=&*program.memory_statistics;
            core.stages=program.stage_runtime.get();
            execution::PrefillContext context{core,{}, {},program.decoder->text_kv,program.decoder->mtp_cache(),nullptr,0,nullptr,nullptr,slot,slot};
            context.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
            program.arm_logprobs(false);
            // Native accepted source Prefill supplies the literal Pressure
            // seed. The shared selector deliberately has no recency fallback.
            program.activate_layerwise_request(sequence,request,0);
            auto& source_owner=*sequence.window.layerwise_request;
            for (std::uint32_t begin=0;begin<source_end;begin+=64) {
                const auto count=std::min(64u,source_end-begin);
                check(ninfer::test::admit_layerwise_prefill(source_owner,count)==count,"MTP source Prefill lost exact tile credit");
                source_owner.prepare_prefill(begin,count);
                check(program.prepare_window(sequence,begin,begin+count,false,false),"MTP native prefix preparation failed");
                program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.mtp_kv=program.mtp_kv_view(sequence);
                context.text_kv_base=begin;context.cache_position_shift=sequence.window.removed_tokens;
                program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
                const auto result=execution::prefill_text_chunk(context,staged.prompt.token_ids,count,{},false,&source_owner.boundary());
                check(result.processed_tokens==count,"MTP source prefix skipped native rows");
                program.commit_memory_statistics(sequence,begin,begin+count);sequence.text_kv_valid=sequence.mtp_kv_valid=staged.cursor=begin+count;
                program.commit_sequence_kv(sequence,begin+count,begin+count);source_owner.accept_prefill(begin,begin+count);
                program.copy_tail(sequence,program.prefill_hidden.slice(1,count-1,1));
            }
            source_owner.retire();sequence.window.layerwise_request.reset();
            sequence.execution_frontier=source_end;staged.base=source_end;
            // This direct native-prefix fixture bypasses public request
            // activation. Bind the already startup-admitted Program account,
            // as the public owner does before its first accepted forward.
            check(bool(program.layerwise_source_account),"MTP fixture lacks its fixed Program metadata account");
            sequence.window.source_versions=program.layerwise_source_account;
            (void)program.layerwise_catalog(sequence);program.archive_memory_window(sequence);
            std::shared_ptr<KvmemPrefixCheckpoint> old=program.capture_memory_checkpoint(sequence);
            check(old->canonical_source!=nullptr,"MTP source CP lacks canonical own-KV ownership");
            const auto record_bytes=old->canonical_source->records.back().size();std::vector<std::byte> original(record_bytes),saved(record_bytes);
            old->canonical_source->records.back().read(0,original.data(),original.size());
            const auto serialize=[&] {
                std::vector<std::uint8_t> bytes;kvmem::SnapshotWriter writer([&](const void* data,std::size_t count) {
                    const auto* p=static_cast<const std::uint8_t*>(data);bytes.insert(bytes.end(),p,p+count);
                });sequence.window.statistics->snapshot_write(writer);return bytes;
            };
            const auto original_index=serialize();
            const auto offset=plan_host_kv_page_layout(program.text_kv_pages->physical_pool().geometry()).page_stride;
            const auto layout=plan_host_kv_page_layout(program.backend_kv_pages->physical_pool().geometry());
            const auto source_last=std::find(old->layer_views.auxiliary_pages.begin(),old->layer_views.auxiliary_pages.end(),(source_end-1)/64);
            check(source_last!=old->layer_views.auxiliary_pages.end(),"MTP source CP lost its accepted last auxiliary block");
            const auto source_last_slot=static_cast<std::uint32_t>(source_last-old->layer_views.auxiliary_pages.begin());
            PinnedHostBuffer readback(layout.page_stride);
            const auto read_auxiliary=[&](std::uint32_t local_page) {
                const std::array pages{program.backend_kv_addresses->physical_page(*sequence.kv->backend,local_page)};
                const std::array outputs{static_cast<std::byte*>(readback.data())};
                std::memset(readback.data(),0,readback.size());program.backend_kv_pages->physical_pool().copy_to_host_records(pages,outputs,{},layout,program.compute_streams);device.synchronize();
            };
            const auto old_extent=program.backend_kv_addresses->committed_frontier(*sequence.kv->backend);
            std::vector<std::vector<std::byte>> old_native;
            for (std::uint32_t local=0;local<old->layer_views.auxiliary_pages.size();++local) {
                read_auxiliary(local);old_native.emplace_back(readback.size());
                std::memcpy(old_native.back().data(),readback.data(),readback.size());
            }
            if (import_case) {
                staged.prompt_tokens=E;staged.prompt.token_ids.resize(E,0);staged.prompt.token_types.resize(E);
                staged.prompt.positions.resize(3*E);
                for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<E;++i) staged.prompt.positions[axis*E+i]=i;
            }
            // A separate native BeforeSuffix control produces this request's
            // row A-1 from the accepted hidden and DIFFERENT next token_A.
            // This is a state/coordinate oracle, not an independent arithmetic
            // oracle; represented FP64 target/selector tests remain separate.
            staged.prompt.token_ids[source_end]=2;context.text_kv_base=source_end;
            auto bridge_token=program.io.mtp->target_input_ids.slice(0,0,1);const TokenId next=2;
            CUDA_CHECK(cudaMemcpyAsync(bridge_token.data,&next,sizeof(next),cudaMemcpyHostToDevice,device.stream));
            const std::array<std::int32_t,3> rope{static_cast<std::int32_t>(source_end-1),static_cast<std::int32_t>(source_end-1),static_cast<std::int32_t>(source_end-1)};
            execution::mtp_bridge_and_propose(context,bridge_token,sequence.tail_hidden,source_end-1,rope,false);
            read_auxiliary(source_last_slot);std::vector<std::byte> control(layout.page_stride);
            std::memcpy(control.data(),readback.data(),control.size());
            program.restore_memory_prefix(sequence,*old,true,false);
            check(serialize()==original_index,"native MTP control did not restore exact accepted Mean-K");
            sequence.ledger=staged.prompt.token_ids;sequence.prefix_identity.assign(staged.prompt);sequence.prefix_digests.assign(staged.prompt);
            if (output_case==5) {
                const auto verify_boundary_record=[&] {
                    std::vector<std::byte> value(record_bytes);sequence.window.archive[(source_end-1)/64].read(0,value.data(),value.size());
                    check(std::equal(original.begin(),original.begin()+offset,value.begin()),"boundary owner changed target canonical planes");
                    const auto& shapes=program.backend_kv_pages->physical_pool().geometry().planes;
                    for (std::size_t pi=0;pi<layout.planes.size();++pi) for (std::int32_t head=0;head<shapes[pi].head_extent;++head) {
                        const auto bytes=std::size_t(shapes[pi].leading_extent)*dtype_size(shapes[pi].dtype);
                        for (std::uint32_t row=0;row<64;++row) {
                            const auto at=layout.planes[pi].offset+bytes*(row+64*head);
                            check(std::memcmp(value.data()+offset+at,(row==63?control.data():original.data()+offset)+at,bytes)==0,
                                "boundary canonical native code/scale row differs from serial control or changed another row");
                        }
                    }
                };
                NativeLayerwiseMtpBoundary::rebuild(program,sequence,context,2,rope);verify_boundary_record();
                check(program.backend_kv_addresses->committed_frontier(*auxiliary)==old_extent,
                    "resident boundary changed accepted own extent");
                program.restore_memory_prefix(sequence,*old,true,false);
                const auto catalog=program.layerwise_catalog(sequence);std::vector<kvmem::LayerwisePressureChoice> choices;
                for (const auto& layer:sequence.window.layer_views.target) {
                    kvmem::LayerwisePressureChoice choice;choice.model_layer=layer.model_layer;
                    choice.candidates=catalog.snapshot(layer.model_layer).resident;
                    check(!choice.candidates.empty() && choice.candidates.front()<(A-1)/64,"cold boundary fixture lacks an earlier resident block");
                    choice.selected={choice.candidates.front()};choices.push_back(std::move(choice));
                }
                program.compact_layerwise_pressure(sequence,choices);
                const auto maps=sequence.window.layer_views;read_auxiliary(0);std::vector<std::byte> resident_bytes(readback.size());
                std::memcpy(resident_bytes.data(),readback.data(),readback.size());
                program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.mtp_kv=program.mtp_kv_view(sequence);
                NativeLayerwiseMtpBoundary::rebuild(program,sequence,context,2,rope);verify_boundary_record();
                check(sequence.window.layer_views.same_logical_views(maps) && program.backend_kv_addresses->committed_frontier(*auxiliary)==64,
                    "cold boundary silently retained the absent last historical block");
                read_auxiliary(0);for (const auto& plane:layout.planes)
                    check(std::memcmp(static_cast<const std::byte*>(readback.data())+plane.offset,resident_bytes.data()+plane.offset,plane.page_payload_bytes)==0,
                        "cold boundary modified an accepted resident own stripe");
                // Independent native transport control: selected history64
                // followed by ONE current shifted row at cache64 / RoPE255.
                // It is visible to its own causal attention, but never added
                // to selected historical IDs. This terminal reuse extension
                // is not claimed as an upstream HTTP zero-suffix callpath.
                program.backend_kv_addresses->ensure_mapped_to_tokens(*auxiliary,128,program.compute_streams);
                context.cache_position_shift=sequence.window.layer_views.auxiliary_removed_tokens;context.mtp_proposal_extent=1;
                program.set_device_i32(program.io.rope_delta,sequence.rope_delta+context.cache_position_shift-1);
                program.set_device_i32(bridge_token,2);
                execution::mtp_bridge_and_propose(context,bridge_token,sequence.tail_hidden,A,rope,true);
                const auto hidden_bytes=program.io.mtp->ar_hidden.bytes();const auto logits_bytes=program.io.logits.slice(1,0,1).bytes();
                check(hidden_bytes<(8u<<20) && logits_bytes<(8u<<20),"native boundary control exceeds finite fixture readback");
                std::vector<std::byte> expected_hidden(hidden_bytes),expected_logits(logits_bytes),actual_hidden(hidden_bytes),actual_logits(logits_bytes);
                CUDA_CHECK(cudaMemcpyAsync(expected_hidden.data(),program.io.mtp->ar_hidden.data,hidden_bytes,cudaMemcpyDeviceToHost,device.stream));
                CUDA_CHECK(cudaMemcpyAsync(expected_logits.data(),program.io.logits.data,logits_bytes,cudaMemcpyDeviceToHost,device.stream));device.synchronize();
                program.backend_kv_addresses->destructive_truncate(*auxiliary,64);
                NativeLayerwiseMtpBoundary::rebuild(program,sequence,context,2,rope,true);verify_boundary_record();
                CUDA_CHECK(cudaMemcpyAsync(actual_hidden.data(),program.io.mtp->ar_hidden.data,hidden_bytes,cudaMemcpyDeviceToHost,device.stream));
                CUDA_CHECK(cudaMemcpyAsync(actual_logits.data(),program.io.logits.data,logits_bytes,cudaMemcpyDeviceToHost,device.stream));device.synchronize();
                check(expected_hidden==actual_hidden && expected_logits==actual_logits &&
                    sequence.window.layer_views.same_logical_views(maps) && program.backend_kv_addresses->committed_frontier(*auxiliary)==64 &&
                    program.backend_kv_addresses->mapped_pages(*auxiliary)==1 && serialize()==original_index,
                    "cold zero-suffix native current-row self-attention/proposal or accepted history extent differs from control");
                old->canonical_source->records.back().read(0,saved.data(),saved.size());check(saved==original,"boundary owner changed immutable old CP bytes");
                program.restore_memory_prefix(sequence,*old,true,false);
                for (std::uint32_t local=0;local<old_native.size();++local) {
                    read_auxiliary(local);for (const auto& plane:layout.planes)
                        check(std::memcmp(static_cast<const std::byte*>(readback.data())+plane.offset,old_native[local].data()+plane.offset,plane.page_payload_bytes)==0,
                            "boundary CP failed complete native own page restore");
                }
                request.retire();check(program.text_kv_addresses->release_after_deactivate(*address)&&program.backend_kv_addresses->release_after_deactivate(*auxiliary),"boundary fixture leaked native addresses");sequence.kv.reset();
                check(program.state_store->release(*state),"boundary fixture leaked native state");sequence.state={};
                std::cout<<"PASS real native MTP "<<kvmem::layerwise_mtp_history_name(strategy)
                    <<" boundary: resident/cold row255 exact, literal recent0 L64 preserved, zero-suffix CURRENT own row64/RoPE255 causal hidden+logits exact, temporary native page retired, oldCP entire own bytes restored\n";
                continue;
            }
            if (import_case) {
                staged.cursor=staged.base=source_end;staged.prompt.memory_query=TokenSpan{A,T};
                sequence.window.query_begin=A;sequence.window.query_end=E;
                const auto epoch=sequence.window.layer_views.source_epoch;
                program.activate_layerwise_request(sequence,request,0);auto& imported=*sequence.window.layerwise_request;
                check(sequence.text_kv_valid==635 && program.text_kv_addresses->committed_frontier(*address)==571 &&
                    program.backend_kv_addresses->committed_frontier(*auxiliary)==571 &&
                    !imported.query_due(),"partial import did not apply startupK576 Pressure635->571 before QueryA640");
                check(sequence.window.layer_views.source_epoch!=epoch && !sequence.window.canonical_source &&
                    std::all_of(sequence.window.layer_views.feedback->output->layers.begin(),sequence.window.layer_views.feedback->output->layers.end(),
                        [](const auto& layer){return layer.rounds==0 && layer.pending.empty();}),
                    "ordinary MTP boundary rewrite failed source revision or fresh-request feedback ownership");
                std::vector<std::byte> rewritten(record_bytes);sequence.window.archive[(source_end-1)/64].read(0,rewritten.data(),rewritten.size());
                check(std::equal(original.begin(),original.begin()+offset,rewritten.begin()),"partial MTP bridge changed target canonical planes");
                const auto& shapes=program.backend_kv_pages->physical_pool().geometry().planes;
                for (std::size_t pi=0;pi<layout.planes.size();++pi) for (std::int32_t head=0;head<shapes[pi].head_extent;++head) {
                    const auto bytes=std::size_t(shapes[pi].leading_extent)*dtype_size(shapes[pi].dtype);
                    for (std::uint32_t row=0;row<64;++row) {
                        const auto at=layout.planes[pi].offset+bytes*(row+64*head);
                        check(std::memcmp(rewritten.data()+offset+at,(row==58?control.data():original.data()+offset)+at,bytes)==0,
                            "partial BeforeSuffix canonical row differs from native control or changes another row");
                    }
                }
                program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.mtp_kv=program.mtp_kv_view(sequence);
                context.text_kv_base=source_end;context.cache_position_shift=sequence.window.removed_tokens;
                check(ninfer::test::admit_layerwise_prefill(imported,5)==5,"partial import failed the exact five-token ordinary prefix credit");
                imported.prepare_prefill(source_end,5);check(program.prepare_window(sequence,source_end,A,false,false),"partial import append preparation failed");
                program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
                const auto result=execution::prefill_text_chunk(context,staged.prompt.token_ids,5,{},false,&imported.boundary());
                check(result.processed_tokens==5,"partial import skipped native prefix completion");
                program.commit_memory_statistics(sequence,source_end,A);sequence.text_kv_valid=sequence.mtp_kv_valid=staged.cursor=A;
                program.commit_sequence_kv(sequence,A,A);imported.accept_prefill(source_end,A);program.copy_tail(sequence,program.prefill_hidden.slice(1,4,1));
                check(program.text_kv_addresses->committed_frontier(*address)==576 && imported.query_due(),
                    "partial import did not reach actualL576 exactly at QueryA640");
                imported.retire();sequence.window.layerwise_request.reset();program.restore_memory_prefix(sequence,*old,true,false);
                check(sequence.text_kv_valid==source_end && serialize()==original_index &&
                    program.backend_kv_addresses->committed_frontier(*auxiliary)==old_extent,
                    "partial import CP failed exact accepted history/index/own extent restore");
                for (std::uint32_t local=0;local<old_native.size();++local) {
                    read_auxiliary(local);for (const auto& plane:layout.planes)
                        check(std::memcmp(static_cast<const std::byte*>(readback.data())+plane.offset,old_native[local].data()+plane.offset,plane.page_payload_bytes)==0,
                            "partial import CP lost actual native own cells/bytes");
                }
                old->canonical_source->records.back().read(0,saved.data(),saved.size());check(saved==original,"partial import changed old CP canonical record");
                request.retire();check(program.text_kv_addresses->release_after_deactivate(*address)&&program.backend_kv_addresses->release_after_deactivate(*auxiliary),"partial import leaked native addresses");sequence.kv.reset();
                check(program.state_store->release(*state),"partial import leaked native state");sequence.state={};
                std::cout<<"PASS real native MTP "<<kvmem::layerwise_mtp_history_name(strategy)
                    <<" import: acceptedH635/L635->startupK576 actualL571, bridge row634 native exact/COW, ordinary5->A640/L576, old CP entire native own extent/planes and RawFP32 index exact\n";
                continue;
            }
            staged.cursor=staged.base=A;staged.initial_mtp_extent=1;staged.prompt.memory_query=TokenSpan{A,T};
            // New request materialization resets this request-local range;
            // the direct fixture keeps the accepted source objects in place.
            sequence.window.query_begin=A;sequence.window.query_end=E;
            program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.mtp_kv=program.mtp_kv_view(sequence);
            program.activate_layerwise_request(sequence,request,output_run?80:0);auto& native=*sequence.window.layerwise_request;auto source=old;
            std::uint64_t projected=0,attended=0,scored=0,probe_rows=0,probe_projected=0;
            if (public_case) {
                // Use the actual ordinary Program scheduler, including native
                // final sampling, proposal handoff and input-owner retirement.
                staged.prepare_mtp=true;
                program.memory_checkpoint_slot(sequence.window,KvmemCheckpointKind::PromptTail)=program.capture_memory_checkpoint(sequence);
                unsigned calls=0;
                while (request.prefill) {
                    check(++calls<4096,"public MTP Program prefill failed finite progress");
                    if (request.prefill->layerwise_query) {
                        const auto& query=*request.prefill->layerwise_query;
                        projected=std::max(projected,query.work().projected_rows);attended=std::max(attended,query.work().attended_rows);
                        scored=std::max(scored,query.scored_rows());const auto probe=query.probe_work();
                        probe_rows=std::max(probe_rows,probe.evaluated_rows);probe_projected=std::max(probe_projected,probe.projected_target_rows);
                    }
                    (void)program.advance_prefill(sequence,request,nullptr);
                }
                check(sequence.text_kv_valid==E && sequence.mtp_kv_valid==E && sequence.mtp_draft_count==1 &&
                    request.lifecycle==Lifecycle::Pending && sequence.window.layer_views.feedback->output->accepted_end==E,
                    "public MTP Program missed final accepted frontier/proposal/input-owner handoff");
            } else {
                if (strategy==kvmem::LayerwiseMtpHistory::UpstreamGlobal && native.prepare_mtp_probe_window()) {
                    source=program.capture_memory_checkpoint(sequence);program.bind_sequence_kv(sequence);
                    context.text_kv=program.text_kv_view(sequence);context.mtp_kv=program.mtp_kv_view(sequence);
                }
                auto resources=native.options().query;context.execution.prefill_chunk=7;
                program.begin_layerwise_query(sequence,request,context,sequence.window.layer_views.feedback->output->request,source,std::move(resources));
                auto& query=*staged.layerwise_query;unsigned steps=0;
                while (!query.complete()) {check(++steps<4096,"MTP layer-major Query failed finite progress");(void)query.advance(context);}
                projected=query.work().projected_rows;attended=query.work().attended_rows;scored=query.scored_rows();
                const auto probe=query.probe_work();probe_rows=probe.evaluated_rows;probe_projected=probe.projected_target_rows;
                query.accept();staged.layerwise_query.reset();
            }
            // Experimental early-layer selectors still project and attend
            // every real row, but deliberately omit independent Q scoring.
            const auto enabled=[](const char* name) {
                const auto* value=std::getenv(name);return value && std::strcmp(value,"1")==0;
            };
            const bool shared=enabled("NINFER_LAYERWISE_GLOBAL_QUERY") && A>capacity-generation;
            const bool hybrid=enabled("NINFER_LAYERWISE_HYBRID_QUERY");
            std::uint64_t independent_layers=full_layers;
            for (const auto& layer:sequence.window.layer_views.target) {
                const auto id=layer.model_layer;
                if ((shared && id<=15) || (hybrid && (id==3 || id==7 || id==11 || id==15)))
                    --independent_layers;
            }
            const bool needs_probe=shared || strategy==kvmem::LayerwiseMtpHistory::UpstreamGlobal;
            std::cout<<"MTP Query counters: projected="<<projected<<" attended="<<attended
                <<" scored="<<scored<<" independent_layers="<<independent_layers
                <<" probe_rows="<<probe_rows<<" probe_projected="<<probe_projected<<'\n';
            check(projected==full_layers*T && attended==full_layers*T && scored==independent_layers*T,
                "MTP auxiliary execution repeated real target Query projection/scoring");
            check(probe_rows==(needs_probe?T:0) && probe_projected==(needs_probe?full_layers*T:0),
                "MTP and target Query selectors did not share exactly one required private probe");
            if (strategy==kvmem::LayerwiseMtpHistory::FirstLayer)
                check(sequence.window.layer_views.auxiliary_pages==sequence.window.layer_views.target.front().pages,
                    "first-layer MTP did not restore its own K/V for first-target historical IDs");
            old->canonical_source->records.back().read(0,saved.data(),saved.size());
            check(saved==original,"new next-token MTP boundary rewrite changed an immutable old CP record");
            std::vector<std::byte> changed(record_bytes);sequence.window.archive[A/64-1].read(0,changed.data(),changed.size());
            check(std::equal(original.begin(),original.begin()+offset,changed.begin()),"MTP boundary rewrite modified accepted target native planes");
            bool any_changed=false;const auto& geometry=program.backend_kv_pages->physical_pool().geometry();
            check(geometry.planes.size()==layout.planes.size(),"MTP native plane inventory differs from host layout");
            for (std::size_t pi=0;pi<layout.planes.size();++pi) {
                const auto& plane=layout.planes[pi];const auto& shape=geometry.planes[pi];
                for (std::int32_t head=0;head<shape.head_extent;++head) for (std::uint32_t row=0;row<64;++row) {
                    // Compare the stored native code/scale planes directly.
                    // Packed leading extents and scalar dtypes come from the
                    // actual native pool, never decoded/reencoded test data.
                    const auto bytes=std::size_t(dtype_size(shape.dtype))*shape.leading_extent;
                    const auto at=plane.offset+bytes*(row+64*head);
                    if (row!=63) check(std::memcmp(original.data()+offset+at,changed.data()+offset+at,bytes)==0,
                        "MTP boundary rewrite changed another draft row");
                    else {
                        any_changed=any_changed||std::memcmp(original.data()+offset+at,changed.data()+offset+at,bytes)!=0;
                        check(std::memcmp(changed.data()+offset+at,control.data()+at,bytes)==0,
                            "MTP boundary original-position native K/V differs from BeforeSuffix control");
                    }
                }
            }
            check(any_changed,"new first Query token did not rebuild the next-token-dependent native MTP boundary row");
            // Every selected historical own-KV stripe must equal its canonical
            // record, regardless of which target layer supplied the IDs.
            std::vector<std::byte> canonical(record_bytes);
            for (std::uint32_t local=0;local<sequence.window.layer_views.auxiliary_pages.size();++local) {
                const auto logical=sequence.window.layer_views.auxiliary_pages[local];if (logical>=A/64) continue;
                sequence.window.archive[logical].read(0,canonical.data(),canonical.size());read_auxiliary(local);
                for (const auto& plane:layout.planes)
                    check(std::memcmp(static_cast<const std::byte*>(readback.data())+plane.offset,canonical.data()+offset+plane.offset,plane.page_payload_bytes)==0,
                        "selected MTP own-KV native stripe differs from its exact canonical source");
            }
            if (output_run) {
                // Follow the real Program boundary: the first predicted token
                // is an unconsumed ledger anchor. Only raw resolution can
                // accept native verification's consumed input prefix.
                native.detach_prefill();program.copy_round_token();device.synchronize();
                const TokenId anchor=program.host_tokens[0];sequence.ledger.push_back(anchor);
                sequence.prefix_identity.append_generated(1,sequence.rope_delta);
                sequence.prefix_digests.append_generated(std::span<const TokenId>(&anchor,1),sequence.rope_delta);
                sequence.execution_frontier=E;sequence.ledger_frontier=E+1;
                sequence.rebuild_work=runtime::make_prefill_work(0,E,0,0,program.prefill_chunk);
                sequence.rebuild_tail_begin=0;
                CUDA_CHECK(cudaMemcpyAsync(sequence.mtp_drafts.data(),program.io.mtp->draft_tokens.data,
                    sizeof(TokenId),cudaMemcpyDeviceToHost,device.stream));device.synchronize();
                // A real native rejection makes the accepted frontier odd.
                // The final round must then keep physical width2 while its
                // valid prefix stops at the exact H320 action boundary.
                sequence.mtp_drafts[0]=static_cast<TokenId>((std::uint32_t(sequence.mtp_drafts[0])+1)%
                    parameters.model.resources().public_token_count);
                sequence.mtp_draft_count=1;sequence.mtp_drafts_pending=false;
                request.prefill.reset();request.lifecycle=Lifecycle::Active;
                program.active_continuations[0]=0;program.continuation_slots[0].role=ContinuationSlotRole::Active;
                const std::array<std::uint32_t,1> lanes{0};
                const std::array<runtime::RoundBudget,1> budgets{runtime::RoundBudget{64}};
                const std::array<std::optional<std::uint32_t>,1> splits{};
                const std::array<std::optional<std::uint32_t>,1> stop_holds{};
                const auto resolve=[&](std::uint32_t keep,bool terminal,bool cancelled) {
                    const std::array<std::uint32_t,1> accepted{keep};
                    const std::array<std::uint8_t,1> terminals{std::uint8_t(terminal)},cancels{std::uint8_t(cancelled)};
                    (void)program.resolve_pending_raw(lanes,accepted,terminals,cancels,splits,stop_holds,nullptr);
                };
                std::uint32_t rounds=0,valid_total=0,maximum_licensed=0;
                bool rejected_draft=false,clipped_boundary=false;
                while (sequence.execution_frontier<320) {
                    check(++rounds<32,"MTP Output failed finite progress to the next accepted block boundary");
                    const auto begin=sequence.execution_frontier;
                    // Rejections can change parity again. A genuine native
                    // no-draft fallback at318 deterministically reaches319;
                    // its next proposal is available when the owner caps319.
                    if (begin==318) sequence.mtp_draft_count=0;
                    const auto available=sequence.mtp_draft_count;
                    const auto frame=program.decode_mtp_batch(lanes,budgets,nullptr);
                    const auto licensed=static_cast<std::uint32_t>(frame.row_counts[0]);
                    const auto valid=static_cast<std::uint32_t>(program.mtp_host_ingress->target_valid_columns[0]);
                    if (rounds==1) {
                        check(licensed==1 && program.mtp_host_egress->accepted_drafts[0]==0,
                            "fault-injected MTP draft was not rejected by actual native target verification");
                        rejected_draft=true;
                    }
                    if (begin==319) {
                        check(available>0 && valid==1,"native available draft did not clip at the exact block boundary");
                        clipped_boundary=true;
                    }
                    check(frame.row_stride==2 && valid<=320-begin && licensed<=valid,
                        "MTP valid/accepted columns crossed the exact block boundary or changed physical width");
                    check(sequence.window.layer_views.feedback->output->accepted_end==begin && sequence.text_kv_valid==begin,
                        "MTP verification published accepted feedback before raw resolution");
                    valid_total+=valid;maximum_licensed=std::max(maximum_licensed,licensed);resolve(licensed,false,false);
                    check(sequence.execution_frontier==begin+licensed &&
                        sequence.window.layer_views.feedback->output->accepted_end==begin+licensed,
                        "MTP raw resolve did not accept exactly its consumed input prefix");
                }
                const auto work=native.output_work();
                std::cout<<"MTP Output counters: H="<<sequence.execution_frontier<<" rounds="<<rounds
                    <<" physical="<<work.physical_attention_rows<<" valid="<<work.valid_attention_rows
                    <<" valid_total="<<valid_total<<" accepted="<<work.accepted_consumed_tokens
                    <<" rejected="<<rejected_draft<<" boundary_valid1="<<clipped_boundary<<'\n'<<std::flush;
                check(rejected_draft && clipped_boundary && sequence.execution_frontier==320 && work.accepted_consumed_tokens==14 &&
                    work.physical_attention_rows==std::uint64_t(rounds)*2*full_layers &&
                    work.valid_attention_rows==std::uint64_t(valid_total)*full_layers,
                    "MTP physical/valid/accepted work counters lost their separate domains");
                const auto accepted_feedback=sequence.window.layer_views.feedback;
                const auto pending=program.decode_mtp_batch(lanes,budgets,nullptr);
                check(pending.row_stride==2 && sequence.window.layer_views.feedback==accepted_feedback &&
                    accepted_feedback->output->accepted_end==320,"new MTP candidates changed accepted feedback");
                const auto licensed=static_cast<std::uint32_t>(pending.row_counts[0]);
                if (output_case==2) {
                    resolve(0,true,true);
                    check(!sequence.kv && !sequence.window.layerwise_request &&
                        accepted_feedback->output->accepted_end==320,
                        "cancelled MTP candidates retained native ownership or advanced accepted feedback");
                    old->canonical_source->records.back().read(0,saved.data(),saved.size());
                    check(saved==original,"MTP cancelled verification changed immutable source CP bytes");
                    std::cout<<"PASS real native MTP "<<kvmem::layerwise_mtp_history_name(strategy)
                        <<" Output: physical2/valid-prefix, H306->320 accepted14, full-prefix rounds="<<rounds
                        <<", max licensed="<<maximum_licensed<<", pending licensed="<<licensed
                        <<", cancel keep0 after native raw resolve; accepted feedback unchanged\n";
                    continue;
                }
                resolve(1,true,false);
                check(sequence.execution_frontier==321 && native.output_work().accepted_consumed_tokens==15 &&
                    sequence.window.layer_views.feedback->output->accepted_end==321,
                    "terminal MTP keep1 accepted a rejected/bonus/unconsumed candidate");
                std::cout<<"PASS real native MTP "<<kvmem::layerwise_mtp_history_name(strategy)
                    <<" Output: physical2/valid-prefix, H306->320 accepted14, full-prefix rounds="<<rounds
                    <<", max licensed="<<maximum_licensed<<", terminal licensed="<<licensed<<"/keep1\n";
            }
            native.retire();sequence.window.layerwise_request.reset();program.memory_payload_storage.trim(0);
            program.restore_memory_prefix(sequence,*old,true,false);
            check(serialize()==original_index,"old MTP branch restore lost exact target Mean-K sums/counts");
            check(program.backend_kv_addresses->committed_frontier(*auxiliary)==old_extent,
                "old CP restore lost actual committed native own cells");
            for (std::uint32_t local=0;local<old_native.size();++local) {
                read_auxiliary(local);for (const auto& plane:layout.planes)
                    check(std::memcmp(static_cast<const std::byte*>(readback.data())+plane.offset,old_native[local].data()+plane.offset,plane.page_payload_bytes)==0,
                        "old CP restore lost actual native own page bytes");
            }
            read_auxiliary(source_last_slot);
            for (const auto& plane:layout.planes)
                check(std::memcmp(static_cast<const std::byte*>(readback.data())+plane.offset,original.data()+offset+plane.offset,plane.page_payload_bytes)==0,
                    "old CP restore retained a new-branch MTP own-KV native plane");
            request.retire();check(program.text_kv_addresses->release_after_deactivate(*address)&&program.backend_kv_addresses->release_after_deactivate(*auxiliary),"MTP fixture leaked native addresses");sequence.kv.reset();
            check(program.state_store->release(*state),"MTP fixture leaked StateImage");sequence.state={};
            std::cout<<"PASS real native MTP "<<kvmem::layerwise_mtp_history_name(strategy)<<": "<<full_layers
                <<" target attention layers, real Query"<<T<<" once"<<(public_case?" through actual Program.advance_prefill128+16":"")
                <<", private probe separate, original-position next-token boundary native control, exact own-KV selected stripes and immutable CP/index restore\n";
        }
    }
    static void run_mtp_lifecycle(const std::filesystem::path& artifact,bool real_chat=false) {
        for (const auto policy:{kvmem::LayerwiseMtpHistory::FirstLayer,kvmem::LayerwiseMtpHistory::UpstreamGlobal}) {
            DeviceContext device(0);ninfer::artifact::Reader reader(artifact);
            ninfer::models::LoadOptions load;load.speculative=SpeculativeBackend::Mtp;
            auto model=qwen::materialize_model(qwen::plan_load(reader,load,{},qwen::rank_tiers(device)),device);
            const execution::Parameters parameters(*model);
            EngineOptions options;options.max_context=2048;options.prefill_chunk=128;options.max_concurrency=1;
            options.kv_capacity=KvCapacityPolicy::explicit_capacity(768);options.cuda_graph_mode=CudaGraphMode::Off;
            options.speculative.backend=SpeculativeBackend::Mtp;options.speculative.draft_tokens=1;
            options.kvmem.recall_strategy=kvmem::RecallStrategy::Layerwise;options.kvmem.layerwise_mtp_history=policy;
            options.kvmem.selected_tokens=576;options.kvmem.reserve_tokens=192;
            options.kvmem.layerwise_sink_tokens=0;options.kvmem.layerwise_recent_tokens=0;
            options.kvmem.host_bytes=512u<<20;options.kvmem.layerwise.metadata_bytes=512u<<20;
            // Public KVMem owns durable source versions independently of the
            // generic context cache, which native Engine validation disables.
            options.context_cache.enabled=false;
            options.context_cache.device_state_slots=1;options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
            options.context_cache.max_private_continuations=2;options.context_cache.max_shared_prefixes=0;options.context_cache.max_long_anchors_per_continuation=0;
            auto planner=make_sequence_planner_impl(parameters,device,options,0);auto plan=finalize_sequence_plan_impl(std::move(planner),12);
            ProgramImpl program(parameters,*plan,device,{},{},nullptr);
            auto frontend=qwen::make_frontend(model->resources(),{.vision_enabled=false,.max_context=2048});
            std::vector<TokenId> next_prompt(635,0);
            const auto message=[](ChatRole role,std::string body) {ChatMessage value;value.role=role;value.parts.push_back({.text=std::move(body)});return value;};
            PromptInput dialog;
            std::string document="Keep this reference for my next request. Reply only OK.\n";
            for (unsigned i=0;i<125;++i) document+=" The marker is quartz.";
            dialog.messages.push_back(message(ChatRole::User,std::move(document)));
            std::uint64_t prior_request=0;
            for (std::uint32_t turn=0;turn<3;++turn) {
                auto prepared=real_chat?frontend.prepare(dialog):frontend.prepare_tokens(next_prompt,true,false,true);
                auto prompt=PreparedPromptAccess::take(std::move(prepared));
                if (!real_chat) check(prompt.memory_query_inferred && !prompt.memory_query_has_history &&
                    !program.layerwise_envelope(prompt,0).query && bounded_memory_query(prompt,512).count==512,
                    "raw builder lost ordinary layerwise provenance or changed legacy whole-prompt bounded seed");
                if (!real_chat && turn==1) {
                    prompt.memory_query=TokenSpan{640,81};prompt.memory_query_inferred=false;
                    auto oversized=prompt;oversized.memory_query=TokenSpan{0,next_prompt.size()};bool refused=false;
                    try {(void)program.layerwise_envelope(oversized,0);}catch(const RequestError& e) {refused=e.kind()==RequestErrorKind::ContextLengthExceeded;}
                    check(refused,"explicit raw Query overG was silently treated as inferred ordinary input");
                }
                const auto expected=program.layerwise_envelope(prompt,0);
                check(bool(expected.query)==(turn==1),"real frontend lost independent Question or inferred Query for document/tool");
                const auto evaluation=expected.replay?expected.replay->end-expected.replay->begin:0;
                const auto query_rows=expected.query?expected.query->end-expected.query->begin:0;
                runtime::ResolvedExecutionOptions resolved;resolved.requested_output_tokens=turn==1?16:1;
                resolved.allow_prefix_reuse=true;resolved.speculative_drafting=true;
                auto base=program.plan_request(prompt,resolved);
                auto admission=program.inspect_admission(prompt,base,runtime::LaneId{0},nullptr,nullptr,{},false);
                check(bool(admission),"native lifecycle admission could not quote its root/retained KVMem source");
                auto sealed=program.seal_materialization(*admission,prompt,{},{},{},{},{},{});
                check(bool(sealed),"native lifecycle admission could not seal exact finite resources");
                check(program.reserve_materialization(std::move(*sealed),std::move(prompt),{})==runtime::ContextTransactionReserveStatus::Reserved,
                    "native lifecycle materialization did not reserve");
                std::optional<SequenceHandle> sequence;
                for (unsigned n=0;!sequence;++n) {
                    check(n<4096,"native lifecycle materialization failed finite progress");
                    auto progress=program.progress_context_transaction({});
                    if (auto* result=std::get_if<MaterializationResult>(&progress)) {
                        if (result->status!=runtime::ContextTransactionStatus::Published || !result->published)
                            throw std::runtime_error("native lifecycle materialization failed: "+result->failure);
                        sequence=result->published->sequence;program.finalize_context_transaction();
                    }
                }
                auto& state=program.active_sequence(0);
                const auto request_id=state.window.layer_views.feedback->output->request;
                check(request_id!=prior_request,"native lifecycle reused a closed request ID");prior_request=request_id;
                std::optional<PendingBatch> pending;std::uint64_t projected=0,scored=0,probe_rows=0;
                std::uint32_t reused=0;
                for (unsigned n=0;!pending;++n) {
                    check(n<4096,"native lifecycle prefill failed finite progress");
                    if (program.requests[0].prefill && program.requests[0].prefill->layerwise_query) {
                        const auto& q=*program.requests[0].prefill->layerwise_query;
                        projected=std::max(projected,q.work().projected_rows);scored=std::max(scored,q.scored_rows());
                        probe_rows=std::max(probe_rows,q.probe_work().evaluated_rows);
                    }
                    auto progress=program.advance_prefill(*sequence,nullptr);
                    if (progress.capture) program.skip_capture(std::move(*progress.capture));
                    if (progress.actual_reused_prompt_tokens) reused=*progress.actual_reused_prompt_tokens;
                    if (progress.pending) pending.emplace(std::move(*progress.pending));
                }
                const auto full=model->config().text.full_attention_layers;
                check(projected==evaluation*full && scored==query_rows*full &&
                    probe_rows==(turn==1 && policy==kvmem::LayerwiseMtpHistory::UpstreamGlobal?evaluation:0),
                    "native ordinary/tool lifecycle ran cached-old-Q recall or repeated target Query");
                if (turn) check(reused>0,"native lifecycle failed actual prefix reuse from the prior completed request");
                std::uint32_t produced=0;
                while (produced<resolved.requested_output_tokens) {
                    check(pending && pending->row_count()==1,"native lifecycle lost its one-row pending owner");
                    const auto licensed=pending->row_counts().empty()?1u:static_cast<std::uint32_t>(pending->row_counts()[0]);
                    const auto keep=std::min(licensed,resolved.requested_output_tokens-produced);
                    check(keep>0,"native lifecycle emitted no accepted candidate");produced+=keep;
                    const std::array decisions{runtime::CommitDecision{keep,produced==resolved.requested_output_tokens,false,{}}};
                    auto committed=program.commit(std::move(*pending),decisions,runtime::CommitObservation::AllRows,nullptr);pending.reset();
                    if (committed.captures[0]) program.skip_capture(std::move(*committed.captures[0]));
                    check(state.window.layer_views.feedback->output->accepted_end==state.text_kv_valid,
                        "native lifecycle accepted Output before its native consumed frontier");
                    if (produced<resolved.requested_output_tokens) {
                        const std::array handles{*sequence};const std::array budgets{runtime::RoundBudget{resolved.requested_output_tokens-produced}};
                        pending.emplace(program.decode(handles,budgets,nullptr));
                    }
                }
                // Keep the complete native ledger, including its next-token
                // anchor, for an ordinary tool continuation. Its request has
                // no Query range, and may only apply resident Pressure.
                if (turn==0) {next_prompt.resize(721,0);for (std::size_t i=640;i<721;++i) next_prompt[i]=2;}
                else if (turn==1) {next_prompt=state.ledger;next_prompt.insert(next_prompt.end(),17,3);}
                if (real_chat && turn==0) {
                    dialog.messages.push_back(message(ChatRole::Assistant,"OK"));
                    dialog.messages.push_back(message(ChatRole::User,"Which marker was recorded?"));
                } else if (real_chat && turn==1) {
                    auto assistant=message(ChatRole::Assistant,"running tool");assistant.tool_calls.push_back({"call_1","lookup","{}"});
                    dialog.messages.push_back(std::move(assistant));auto tool=message(ChatRole::Tool,"the marker lookup completed");
                    tool.tool_call_id="call_1";dialog.messages.push_back(std::move(tool));
                }
                const auto accepted=state.text_kv_valid;
                auto finished=program.finish(*sequence);
                check(finished.status==runtime::ConsumeStatus::Consumed && program.requests[0].lifecycle==Lifecycle::Empty,
                    "native lifecycle finish failed to retire/park its request owner");
                std::cout<<"PASS actual native "<<(real_chat?"chat-template ":"")<<"request lifecycle "<<kvmem::layerwise_mtp_history_name(policy)
                    <<" turn"<<turn<<" reused"<<reused<<" acceptedH"<<accepted<<" QueryRows"<<projected
                    <<" probe"<<probe_rows<<" outputs"<<produced<<" materialize/Prefill/commit/decode/finish\n";
            }
        }
    }
    static void run_no_refresh(bool lift=false) {
        for (const std::uint32_t prefix:{0u,128u}) {
            DeviceContext device(0);fixture::ModelFixture artifact(true);
            ninfer::artifact::Reader reader(artifact.file.entry);
            auto model=qwen::materialize_model(qwen::plan_load(reader,{}, {},qwen::rank_tiers(device)),device);
            const execution::Parameters parameters(*model);
            EngineOptions options;options.max_context=384;options.prefill_chunk=128;options.max_concurrency=2;
            options.kv_capacity=KvCapacityPolicy::explicit_capacity(512);options.cuda_graph_mode=CudaGraphMode::Off;
            options.kvmem.selected_tokens=192;options.kvmem.reserve_tokens=192;options.kvmem.graph_alpha=0;
            options.kvmem.host_bytes=16u<<20;options.kvmem.disk_bytes=16u<<20;options.kvmem.disk_path=artifact.file.directory;
            options.context_cache.device_state_slots=1;options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
            options.context_cache.max_private_continuations=2;options.context_cache.max_shared_prefixes=0;options.context_cache.max_long_anchors_per_continuation=0;
            auto planner=make_sequence_planner_impl(parameters,device,options,0);auto plan=finalize_sequence_plan_impl(std::move(planner),8);
            ProgramImpl program(parameters,*plan,device,{},{},nullptr);auto& sequence=program.continuation_states[0];sequence.lane=0;
            const auto state=program.state_store->reserve_reset(program.compute_streams);
            const auto address=program.text_kv_addresses->create_active(6,0,program.compute_streams);
            check(bool(state)&&bool(address),"no-refresh fixture could not admit native state/address");
            sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,{}};program.refresh_state_views(sequence);
            auto& request=program.requests[0];request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;auto& staged=*request.prefill;
            const auto end=prefix+80;staged.prompt_tokens=end;staged.prompt.token_ids.resize(end,0);
            for (std::uint32_t i=0;i<prefix;++i) staged.prompt.token_ids[i]=i/64?1:2;
            staged.prompt.token_types.resize(end);staged.prompt.positions.resize(3*end);
            for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<end;++i) staged.prompt.positions[axis*end+i]=i;
            staged.prompt.memory_query=TokenSpan{prefix,80};sequence.ledger=staged.prompt.token_ids;
            sequence.prefix_identity.assign(staged.prompt);sequence.prefix_digests.assign(staged.prompt);
            program.prepare_memory_statistics(sequence,prefix,end,end);const auto slot=program.state_store->physical_slot(*state);
            execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),nullptr,program.io,program.prefill_hidden,program.prefill_chunk,ProposalHead::Full};
            core.memory_statistics=&*program.memory_statistics;
            execution::PrefillContext context{core,{}, {},program.decoder->text_kv,nullptr,nullptr,0,nullptr,nullptr,slot,slot};
            context.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
            for (std::uint32_t begin=0;begin<prefix;begin+=64) {
                check(program.prepare_window(sequence,begin,begin+64,false,false),"no-refresh native prefix preparation failed");
                program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.text_kv_base=begin;
                context.cache_position_shift=sequence.window.removed_tokens;program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
                const auto result=execution::prefill_text_chunk(context,staged.prompt.token_ids,64,{},false);
                check(result.processed_tokens==64,"no-refresh native prefix lost rows");program.commit_memory_statistics(sequence,begin,begin+64);
                sequence.text_kv_valid=staged.cursor=begin+64;program.commit_sequence_kv(sequence,begin+64,0);
            }
            (void)program.layerwise_catalog(sequence);
            if (prefix) {
                // Deliberately compress below K with an explicit native resident
                // setup. The fresh Query must not resurrect canonical page0.
                kvmem::LayerwisePressureChoice choice;choice.model_layer=1;choice.candidates={0,1};choice.selected={1};
                program.compact_layerwise_pressure(sequence,{choice});
            }
            const auto visible=program.text_kv_addresses->committed_frontier(*address);
            check(visible==(prefix?64u:0u),"no-refresh fixture did not establish its physical resident extent");
            NativeLayerwiseRequestOptions opts;opts.prefill={64,192,192};opts.output.scope=kvmem::LayerwiseOutputScope::NonThinking;
            if (lift) {opts.prefill.scorer=kvmem::LayerwisePrefillScorer::Lift;opts.prefill.half_life=32768.;}
            opts.query.transfer_staging_host_bytes=4u<<20;
            const kvmem::LayerwiseRequestEnvelope envelope{end,64,192,0,false,kvmem::LayerwiseWindowPolicy::Pressure,
                kvmem::QueryRange{prefix,end}};
            program.begin_layerwise_request(sequence,request,900+prefix,envelope,opts);auto& native=*sequence.window.layerwise_request;
            check(native.query_due() && !native.query_refresh_required(),"reference H<K Query gate was changed");
            const auto swaps=sequence.window.swaps;native.prepare_no_refresh_query();
            check(!staged.layerwise_query && !sequence.window.layerwise_rewrite_pending &&
                program.text_kv_addresses->mapped_pages(*address)>=(visible+80+63)/64,
                "no-refresh Query used a recall runner or did not reserve its complete native suffix");
            context.execution.prefill_chunk=64;
            for (std::uint32_t done=0;done<80;) {
                const auto begin=prefix+done,count=ninfer::test::admit_layerwise_prefill(native,std::min(64u,80-done));
                native.prepare_prefill(begin,count);
                check(program.prepare_window(sequence,begin,begin+count,false,false),"no-refresh native chunk preparation failed");
                program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.text_kv_base=begin;
                context.cache_position_shift=sequence.window.removed_tokens;program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
                const auto result=execution::prefill_text_chunk(context,staged.prompt.token_ids,count,{},false,&native.boundary());
                check(result.processed_tokens==count,"no-refresh ordinary native Query skipped rows");
                program.commit_memory_statistics(sequence,begin,begin+count);sequence.text_kv_valid=staged.cursor=begin+count;
                program.commit_sequence_kv(sequence,begin+count,0);native.accept_prefill(begin,begin+count);done+=count;
                const auto& feedback=*sequence.window.layer_views.feedback;
                check(feedback.output->accepted_end==prefix+done,"no-refresh chunk lost accepted Output frontier");
                if (done<80) check(feedback.prefill.layers[0].chunks==0 && native.pending_native(),
                    "no-refresh Query published a tile-local Prefill frame");
            }
            const auto& feedback=*sequence.window.layer_views.feedback;const auto& pf=feedback.prefill.layers[0];
            const auto expected_pages=prefix?std::vector<std::uint32_t>{1,2,3}:std::vector<std::uint32_t>{0,1};
            check(pf.end==end && pf.samples==3 && pf.chunks==1 && !native.pending_native() &&
                sequence.window.layer_views.layer(1).pages==expected_pages && sequence.window.swaps==swaps &&
                program.text_kv_addresses->committed_frontier(*address)==visible+80,
                "no-refresh Query changed resident history or used chunk-local sample boundaries");
            std::vector<double> mass(expected_pages.size()),exposure(expected_pages.size());
            for (const auto row:{15u,47u,79u}) {
                const auto oracle=reference_mass(staged.prompt.token_ids,expected_pages,prefix+row);
                for (std::size_t i=0;i<mass.size();++i) if (i*64<=visible+row) {mass[i]+=oracle[i]/3;exposure[i]+=1./3;}
            }
            for (std::size_t i=0;i<mass.size();++i) check(pf.values[i].original_start==std::uint64_t(expected_pages[i])*64 &&
                std::abs(pf.values[i].mass-mass[i])<3e-3 && std::abs(pf.values[i].exposure-exposure[i])<1e-12,
                "atomic no-refresh Prefill differs from independent global rows15/47/79 FP64 mass");
            if (lift) {
                // Independent FP64 attention, original logical distances and a
                // naive matrix normalization; do not reuse the host policy.
                std::array<double,14> bucket_mass{},bucket_pairs{};
                std::array<std::vector<double>,3> raw;
                const std::array<std::uint32_t,3> rows{15,47,79};
                const auto bucket=[&](std::uint32_t row,std::uint32_t page) {
                    const auto distance=std::max(0,static_cast<int>(prefix+row)-static_cast<int>((page+1)*64));
                    const std::array<int,13> ends{32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536,131072};
                    return std::size_t(std::upper_bound(ends.begin(),ends.end(),distance)-ends.begin());
                };
                for (std::size_t row=0;row<rows.size();++row) {
                    raw[row]=reference_mass(staged.prompt.token_ids,expected_pages,prefix+rows[row]);
                    for (std::size_t col=0;col<expected_pages.size();++col) if (col*64<=visible+rows[row]) {
                        const auto b=bucket(rows[row],expected_pages[col]);
                        bucket_mass[b]+=raw[row][col];bucket_pairs[b]+=1;
                    }
                }
                std::vector<double> expected(expected_pages.size());
                for (auto row:rows) {
                    std::vector<double> weights(expected_pages.size());double total=0;
                    for (std::size_t col=0;col<weights.size();++col) if (col*64<=visible+row) {
                        const auto b=bucket(row,expected_pages[col]);
                        weights[col]=bucket_mass[b]/bucket_pairs[b];total+=weights[col];
                    }
                    for (std::size_t col=0;col<weights.size();++col) expected[col]+=weights[col]/total/3;
                }
                check(feedback.prefill.scorer==kvmem::LayerwisePrefillScorer::Lift,"native lift lost its scoring mode");
                for (std::size_t i=0;i<expected.size();++i)
                    check(std::abs(pf.values[i].expected-expected[i])<3e-3,"native lift expected mass differs from independent FP64 attention");
                for (std::size_t b=0;b<14;++b)
                    check(pf.bucket_pairs[b]==bucket_pairs[b] && std::abs(pf.bucket_mass[b]-bucket_mass[b])<1e-2,
                        "native lift profile differs from original-coordinate FP64 attention");
            }
            native.retire();sequence.window.layerwise_request.reset();request.retire();
            if (lift) {
                program.copy_tail(sequence,program.prefill_hidden.slice(1,15,1));
                auto checkpoint=program.capture_memory_checkpoint(sequence);
                check(checkpoint && checkpoint->layer_views.feedback,"lift checkpoint omitted accepted policy state");
                std::vector<std::uint8_t> before,after;
                checkpoint->layer_views.feedback->append_identity(before);
                sequence.window.layer_views.feedback.reset();
                program.restore_memory_prefix(sequence,*checkpoint,true,false);
                check(bool(sequence.window.layer_views.feedback),"lift checkpoint restore lost accepted policy state");
                sequence.window.layer_views.feedback->append_identity(after);
                check(before==after,"lift checkpoint restore changed expected attention or distance profile");
            }
            check(program.text_kv_addresses->release_after_deactivate(*address),"no-refresh fixture leaked native address");sequence.kv.reset();
            check(program.state_store->release(*state),"no-refresh fixture leaked native StateImage");sequence.state={};
        }
        std::cout<<"PASS no-refresh atomic Query80: A0 and compressed H128/L64, ordinary native64+16, global rows15/47/79, Prefill once, accepted Output each tile, no cold recall or resident resurrection\n";
    }
    static void run_branch() {
        // Resource leases remain charged independently of catalog reachability.
        auto tiny=std::make_shared<NativeSourceVersionAccount>(64);
        {auto first=tiny->reserve(40);bool rejected=false;try {(void)tiny->reserve(25);} catch (const std::length_error&) {rejected=true;}
            check(rejected && tiny->charged_bytes()==40,"immutable source quota rejected non-atomically");
            auto moved=std::move(first);moved.shrink(16);check(tiny->charged_bytes()==16,"source lease shrink/move lost its charge");
            auto published=moved.split(8);check(tiny->charged_bytes()==16 && moved.bytes()==8 && published.bytes()==8,
                "metadata publication charged the same bytes twice");
            moved.resize(56);check(tiny->charged_bytes()==64,"metadata growth failed to reserve its actual delta");
            rejected=false;try {moved.resize(57);} catch (const std::length_error&) {rejected=true;}
            check(rejected && tiny->charged_bytes()==64 && moved.bytes()==56,"metadata growth rejected non-atomically");}
        check(tiny->charged_bytes()==0,"source lease outlived its accounting release");
        DeviceContext device(0);fixture::ModelFixture artifact(true,2);
        ninfer::artifact::Reader reader(artifact.file.entry);
        auto model=qwen::materialize_model(qwen::plan_load(reader,{}, {},qwen::rank_tiers(device)),device);
        const execution::Parameters parameters(*model);
        EngineOptions options;options.max_context=512;options.prefill_chunk=128;options.max_concurrency=2;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(512);options.cuda_graph_mode=CudaGraphMode::Off;
        options.kvmem.selected_tokens=192;options.kvmem.reserve_tokens=192;options.kvmem.graph_alpha=0;
        options.kvmem.host_bytes=16u<<20;options.kvmem.disk_bytes=16u<<20;options.kvmem.disk_path=artifact.file.directory;
        options.context_cache.device_state_slots=1;options.context_cache.host_state_slots=0;options.context_cache.host_kv_capacity_bytes=0;
        options.context_cache.max_private_continuations=2;options.context_cache.max_shared_prefixes=0;options.context_cache.max_long_anchors_per_continuation=0;
        auto planner=make_sequence_planner_impl(parameters,device,options,0);auto plan=finalize_sequence_plan_impl(std::move(planner),8);
        ProgramImpl program(parameters,*plan,device,{},{},nullptr);auto& sequence=program.continuation_states[0];sequence.lane=0;
        const auto state=program.state_store->reserve_reset(program.compute_streams);
        const auto address=program.text_kv_addresses->create_active(6,0,program.compute_streams);
        check(bool(state)&&bool(address),"two-layer branch fixture could not admit native state/address");
        sequence.state.read=sequence.state.write=*state;sequence.kv=SequenceKVBundle{*address,{}};program.refresh_state_views(sequence);
        auto& request=program.requests[0];request.prefill.emplace();request.lifecycle=Lifecycle::Prefilling;auto& staged=*request.prefill;
        constexpr std::uint32_t Old=327,New=330;staged.prompt_tokens=New;staged.prompt.token_ids.resize(New,0);
        const std::array<int,5> tags{2,0,1,2,1};for (std::uint32_t i=0;i<320;++i) staged.prompt.token_ids[i]=tags[i/64];
        staged.prompt.token_types.resize(New);staged.prompt.positions.resize(3*New);
        for (std::uint32_t axis=0;axis<3;++axis) for (std::uint32_t i=0;i<New;++i) staged.prompt.positions[axis*New+i]=i;
        staged.prompt.memory_query=TokenSpan{Old,New-Old};sequence.ledger=staged.prompt.token_ids;
        sequence.prefix_identity.assign(staged.prompt);sequence.prefix_digests.assign(staged.prompt);
        program.prepare_memory_statistics(sequence,Old,New,New);const auto slot=program.state_store->physical_slot(*state);
        execution::ExecutionCore core{device,parameters,program.work,program.state_images->linear(0),nullptr,program.io,program.prefill_hidden,program.prefill_chunk,ProposalHead::Full};
        core.memory_statistics=&*program.memory_statistics;
        execution::PrefillContext context{core,{}, {},program.decoder->text_kv,nullptr,nullptr,0,nullptr,nullptr,slot,slot};
        context.sampling=static_cast<const ops::SamplingConfig*>(program.sampling_config.slice(1,0,1).data);
        const auto append=[&](std::uint32_t begin,std::uint32_t count) {
            check(program.prepare_window(sequence,begin,begin+count,false,false),"branch fixture native append preparation failed");
            program.bind_sequence_kv(sequence);context.text_kv=program.text_kv_view(sequence);context.text_kv_base=begin;
            context.cache_position_shift=sequence.window.removed_tokens;program.set_device_i32(program.io.rope_delta,sequence.window.removed_tokens);
            const auto result=execution::prefill_text_chunk(context,staged.prompt.token_ids,count,{},false);
            check(result.processed_tokens==count,"branch fixture native append lost rows");program.commit_memory_statistics(sequence,begin,begin+count);
            sequence.text_kv_valid=staged.cursor=begin+count;program.commit_sequence_kv(sequence,begin+count,0);
            program.copy_tail(sequence,program.prefill_hidden.slice(1,static_cast<std::int32_t>(count)-1,1));
        };
        for (std::uint32_t begin=0;begin<320;begin+=64) append(begin,64);
        sequence.window.feedback.restore({});check(program.prepare_window(sequence,320,320,true,false),"branch source resident setup failed");
        check(sequence.window.pages==std::vector<std::uint32_t>({0,3,4}),"branch fixture did not make canonical page1 cold");
        program.layerwise_source_account=std::make_shared<NativeSourceVersionAccount>(64u<<20);
        program.memory_checkpoint_pool->configure_metadata(program.layerwise_source_account);
        sequence.window.source_versions=program.layerwise_source_account;
        std::shared_ptr<KvmemPrefixCheckpoint> aligned=program.capture_memory_checkpoint(sequence);
        append(320,7);std::shared_ptr<KvmemPrefixCheckpoint> old=program.capture_memory_checkpoint(sequence);
        check(old->canonical_source && aligned->canonical_source,"native checkpoint did not own its original canonical/index version");
        const auto old_sum=old->canonical_source->mean_index->mean_checkpoint(Old);
        const auto serialized=[&] {
            std::vector<std::uint8_t> bytes;kvmem::SnapshotWriter writer([&](const void* data,std::size_t count) {
                const auto* p=static_cast<const std::uint8_t*>(data);bytes.insert(bytes.end(),p,p+count);
            });sequence.window.statistics->snapshot_write(writer);return bytes;
        };
        const auto old_raw=serialized();
        std::vector<std::byte> before(old->canonical_source->records.at(5).size());old->canonical_source->records[5].read(0,before.data(),before.size());
        const auto charge=sequence.window.source_versions->charged_bytes();{auto alias=old->canonical_source;auto alias2=alias;
            check(sequence.window.source_versions->charged_bytes()==charge,"shared CP source multiplied index or canonical accounting");}
        append(Old,1);const auto control_hidden=ninfer::test::from_device_bf16(sequence.tail_hidden.data,fixture::H);
        const auto control_raw=serialized();check(std::any_of(control_hidden.begin(),control_hidden.end(),[](auto x){return x!=0;}),
            "branch continuation control was a constant zero oracle");
        program.restore_memory_prefix(sequence,*aligned,true,false);
        context.text_kv=program.text_kv_view(sequence);context.text_kv_base=320;context.cache_position_shift=sequence.window.removed_tokens;
        context.execution.prefill_chunk=1;staged.cursor=320;
        NativeLayerwiseQueryResources resources;resources.envelope={New,64,192,80,false,kvmem::LayerwiseWindowPolicy::Pressure,
            kvmem::QueryRange{Old,New},std::nullopt,true};resources.activation={8u<<20,32u<<10,1u<<20,artifact.file.directory};
        resources.frozen_index_host_bytes=1u<<20;resources.transfer_staging_host_bytes=4u<<20;
        resources.selected_tokens=192;resources.sink_blocks=resources.recent_blocks=1;
        NativeLayerwiseRequestOptions request_options;request_options.prefill={64,192,192};request_options.query=resources;
        request_options.sink_blocks=request_options.recent_blocks=1;
        program.begin_layerwise_request(sequence,request,700,resources.envelope,request_options);
        program.begin_layerwise_query(sequence,request,context,700,aligned,resources);auto& query=*staged.layerwise_query;
        std::array<std::uint32_t,3> projected{};while (!query.complete()) {const auto step=query.advance(context);
            if (step.stage==NativeQueryRunnerStage::Projection) projected[step.model_layer]+=step.rows;
            if (step.stage==NativeQueryRunnerStage::Consumption) check(projected[step.model_layer]==10,"branch Query consumed a layer before its complete current Q");}
        check(query.work().completed_layers==2 && query.work().projected_rows==20 && query.work().attended_rows==20 && query.scored_rows()==6,
            "two-layer branch repeated/omitted native rows or scored recomputed old tail instead of only the real Query");
        query.accept();staged.layerwise_query.reset();sequence.window.layerwise_request->retire();sequence.window.layerwise_request.reset();
        const auto new_epoch=sequence.window.layer_views.source_epoch;
        check(new_epoch!=old->canonical_source->epoch && sequence.window.layer_views.layer(1).pages[1]==1,"new Query did not create a distinct cold-recall branch");
        // Force the precise metadata/index account rejection before any new
        // immutable source can publish; the accepted native window survives.
        {auto held=sequence.window.source_versions->reserve(sequence.window.source_versions->limit()-sequence.window.source_versions->charged_bytes());
            bool refused=false;try {(void)program.capture_memory_checkpoint(sequence);} catch (const kvmem::MemoryError& e) {refused=e.code()==kvmem::MemoryErrorCode::BudgetExceeded;}
            check(refused && sequence.window.stamp.valid && sequence.text_kv_valid==New,"source quota failure changed accepted native history");}
        auto branch=program.capture_memory_checkpoint(sequence);std::vector<std::byte> after(before.size());branch->canonical_source->records[5].read(0,after.data(),after.size());
        const auto& descriptor=old->canonical_source->descriptor;
        const auto upper=std::find_if(descriptor.layout.planes.begin(),descriptor.layout.planes.end(),[](const auto& p){return p.layer==2 && p.kind==kvmem::PayloadPlaneKind::Key;});
        check(upper!=descriptor.layout.planes.end() && upper->bytes==fixture::K*fixture::D*64*2,"upper native BF16 K plane geometry differs");
        bool changed=false;for (int head=0;head<fixture::K;++head) changed|=std::memcmp(before.data()+upper->offset+head*fixture::D*64*2,
            after.data()+upper->offset+head*fixture::D*64*2,7*fixture::D*2)!=0;
        check(changed,"new Query did not really overwrite previously accepted upper-layer tail KV");
        program.memory_payload_storage.trim(0);program.restore_memory_prefix(sequence,*old,true,false);
        check(sequence.text_kv_valid==Old && sequence.window.canonical_source.get()==old->canonical_source.get() &&
            sequence.window.layer_views.source_epoch==old->canonical_source->epoch && sequence.window.layer_views.source_epoch!=new_epoch,
            "old CP restoration retained new Query canonical/index lineage");
        check(sequence.window.statistics->mean_checkpoint(Old)==old_sum,"old CP restore lost original FP32 k_sum/count");
        check(serialized()==old_raw,"old CP restore did not preserve the complete original RawKvStore snapshot");
        auto& pool=program.text_kv_pages->physical_pool();const auto layout=plan_host_kv_page_layout(pool.geometry());
        PinnedHostBuffer readback(layout.page_stride);std::vector<DeviceKVPageHandle> handles{program.text_kv_addresses->physical_page(*address,3)};
        std::vector<std::byte*> destinations{static_cast<std::byte*>(readback.data())};pool.copy_to_host_records(handles,destinations,{},layout,program.compute_streams);device.synchronize();
        for (const auto& plane:descriptor.layout.planes) check(std::memcmp(static_cast<const std::byte*>(readback.data())+plane.offset,before.data()+plane.offset,plane.bytes)==0,
            "actual restored native K/V plane differs from old immutable CP bytes");
        PinnedHostBuffer state_readback(old->state_bytes());std::array<std::byte*,1> state_dest{static_cast<std::byte*>(state_readback.data())};
        program.state_images->copy_to_host_segments(slot,state_dest,old->state_bytes(),program.compute_streams);device.synchronize();
        check(std::memcmp(state_readback.data(),old->state->data(),old->state_bytes())==0,"old CP restore retained new Query GDN/hidden state");
        // Exercise arbitrary component/padding intersections with a staging
        // allocation smaller than the image. The original complete checkpoint
        // is an independent native byte oracle, including canonical zero gaps.
        PinnedHostBuffer bounded_state(257);
        for (std::size_t offset=0;offset<old->state_bytes();) {
            const auto count=std::min<std::size_t>(bounded_state.size(),old->state_bytes()-offset);
            auto destination=std::span(static_cast<std::byte*>(bounded_state.data()),count);
            std::memset(destination.data(),0xa5,count);
            program.state_images->copy_to_host_range(slot,offset,destination,program.compute_streams);device.synchronize();
            check(std::memcmp(destination.data(),static_cast<const std::byte*>(old->state->data())+offset,count)==0,
                "bounded StateImage read differs at a native component or padding boundary");
            offset+=count;
        }
        std::memset(bounded_state.data(),0xa5,bounded_state.size());
        bool bad_range=false;try {program.state_images->copy_to_host_range(slot,old->state_bytes(),
            std::span(static_cast<std::byte*>(bounded_state.data()),std::size_t{1}),program.compute_streams);}
        catch(const std::invalid_argument&) {bad_range=true;}
        check(bad_range && *static_cast<const unsigned char*>(bounded_state.data())==0xa5,
            "invalid StateImage range was not rejected before staging mutation");
        program.state_images->copy_to_host_range(slot,old->state_bytes(),{},program.compute_streams);
        // Additional native continuation evidence; the source byte/index/state
        // invariants above are the independent restore contract, so matching an
        // old output is not the sole correctness oracle.
        context.execution.prefill_chunk=program.prefill_chunk;append(Old,1);
        const auto resumed_hidden=ninfer::test::from_device_bf16(sequence.tail_hidden.data,fixture::H);
        check(resumed_hidden==control_hidden,
            "restored old branch's next native hidden differs from its exact accepted continuation");
        check(serialized()==control_raw,
            "restored old branch's native index/bytes differ from its exact accepted continuation");
        request.retire();check(program.text_kv_addresses->release_after_deactivate(*address),"branch fixture leaked native address");sequence.kv.reset();
        check(program.state_store->release(*state),"branch fixture leaked native StateImage");sequence.state={};
        std::cout<<"PASS true new Query branch: GDN+2 attention layers, old partial327 upper-K overwritten after source320/(oldtail7+freshQuery3), SSD old native K/V+complete Raw snapshot+State/lineage restored, next hidden exact\n";
    }
};
} // namespace ninfer::models::qwen3_5::detail

void check_unique_text_query_pages() {
    using ninfer::models::qwen3_5::detail::unique_query_anchor;
    std::vector<std::int32_t> q(41);
    for (std::size_t i=0;i<q.size();++i) q[i]=static_cast<std::int32_t>(1000+i);
    std::vector<std::int32_t> history(640,-1);
    std::copy(q.begin()+2,q.end()-2,history.begin()+124);
    auto selected=unique_query_anchor(history,q,64,5,1,0);
    check(selected.count==2 && selected.pages[0]==1 && selected.pages[1]==2,
        "unique cross-page text match was not retained");
    check(!unique_query_anchor(history,q,64,2,1,0).count,
        "exact text match exceeded remaining physical budget");
    check(!unique_query_anchor(history,std::span(q).first(31),64,5,1,0).count,
        "short Query unexpectedly pinned a history page");
    std::copy(q.begin()+2,q.end()-2,history.begin()+410);
    check(!unique_query_anchor(history,q,64,5,1,0).count,
        "repeated history match was arbitrarily resolved");
}
int main(int argc,char** argv) {
    check_unique_text_query_pages();
    if (ninfer::test::cuda_unavailable()) return 77;
    if ((argc==4 || argc==5) && std::string_view(argv[1])=="--mtp-kv") {
        try {
            const std::array<std::pair<std::string_view,ninfer::KvCacheStorage>,9> formats{{
                {"bf16",ninfer::KvCacheStorage::BFloat16},{"int8",ninfer::KvCacheStorage::Int8Group64},
                {"fp8",ninfer::KvCacheStorage::Fp8E4M3Row256},{"rk8v4",ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64},
                {"rk4v4",ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value},{"rk4v4-e8",ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueE8},
                {"rk2v4-e8",ninfer::KvCacheStorage::RotatedE8RootKeyInt4Value},{"nvfp4",ninfer::KvCacheStorage::Nvfp4Group16},
                {"k8v4",ninfer::KvCacheStorage::Fp8KeyNvfp4Value}}};
            const auto found=std::find_if(formats.begin(),formats.end(),[&](const auto& f){return f.first==argv[2];});
            if (found==formats.end() || (argc==5 && std::string_view(argv[4])!="tensor" && std::string_view(argv[4])!="pipeline"))
                throw std::invalid_argument("usage: --mtp-kv native-format artifact [pipeline|tensor]");
            const bool multi=argc==5,tensor=multi && std::string_view(argv[4])=="tensor";
            std::cout<<"Native code/scale format="<<found->first<<" tensor="<<tensor<<" ranks="<<(multi?2:1)<<'\n';
            qwen::detail::NativeLayerwiseQueryFixture::run_mtp(argv[3],0,multi,multi,tensor,2,found->second);return 0;
        } catch(const std::exception& error) {std::cerr<<"FAIL MTP native format "<<error.what()<<'\n';return 1;}
    }
    if ((argc==3 || argc==4) && (std::string_view(argv[1])=="--mtp-pipeline" || std::string_view(argv[1])=="--mtp-multi-gpu" ||
        std::string_view(argv[1])=="--mtp-tensor" || std::string_view(argv[1])=="--mtp-tensor-output" ||
        std::string_view(argv[1])=="--mtp-tensor-cancel" || std::string_view(argv[1])=="--mtp-tensor-import")) {
        try {const std::string_view mode=argv[1];const bool tensor=mode.starts_with("--mtp-tensor");
            const auto ranks=argc==4?static_cast<std::uint32_t>(std::stoul(argv[3])):2;
            const auto output=mode=="--mtp-tensor-output"?1:mode=="--mtp-tensor-cancel"?2:mode=="--mtp-tensor-import"?3:0;
            qwen::detail::NativeLayerwiseQueryFixture::run_mtp(argv[2],output,true,mode=="--mtp-multi-gpu" || tensor,tensor,ranks);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP pipeline "<<error.what()<<'\n';return 1;}
    }
    if (argc==3 && std::string_view(argv[1])=="--mtp-chat") {
        try {qwen::detail::NativeLayerwiseQueryFixture::run_mtp_lifecycle(argv[2],true);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP chat "<<error.what()<<'\n';return 1;}
    }
    if (argc==3 && std::string_view(argv[1])=="--mtp-lifecycle") {
        try {qwen::detail::NativeLayerwiseQueryFixture::run_mtp_lifecycle(argv[2]);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP lifecycle "<<error.what()<<'\n';return 1;}
    }
    if (argc==3 && std::string_view(argv[1])=="--mtp-boundary") {
        try {qwen::detail::NativeLayerwiseQueryFixture::run_mtp(argv[2],5);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP boundary "<<error.what()<<'\n';return 1;}
    }
    if (argc==3 && std::string_view(argv[1])=="--mtp-public") {
        try {qwen::detail::NativeLayerwiseQueryFixture::run_mtp(argv[2],4);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP Program "<<error.what()<<'\n';return 1;}
    }
    if (argc==3 && std::string_view(argv[1])=="--mtp-import") {
        try {qwen::detail::NativeLayerwiseQueryFixture::run_mtp(argv[2],3);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP import "<<error.what()<<'\n';return 1;}
    }
    if (argc==3 && std::string_view(argv[1])=="--mtp-real") {
        try {qwen::detail::NativeLayerwiseQueryFixture::run_mtp(argv[2]);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP "<<error.what()<<'\n';return 1;}
    }
    if (argc==4 && std::string_view(argv[1])=="--mtp-output") {
        try {const std::string_view mode=argv[3];check(mode=="partial"||mode=="cancel","unknown MTP Output fixture mode");
            qwen::detail::NativeLayerwiseQueryFixture::run_mtp(argv[2],mode=="cancel"?2:1);return 0;}
        catch(const std::exception& error) {std::cerr<<"FAIL MTP Output "<<error.what()<<'\n';return 1;}
    }
    if (argc==2 && std::string_view(argv[1])=="--thinking-tail") {
        try {
            qwen::detail::NativeLayerwiseQueryFixture::run_thinking_tail_pressure(true);
            qwen::detail::NativeLayerwiseQueryFixture::run_thinking_tail_pressure(false);
            return 0;
        } catch (const std::exception& error) {std::cerr<<"FAIL thinking-tail "<<error.what()<<'\n';return 1;}
    }
    try {qwen::detail::NativeLayerwiseQueryFixture::run_public_owner();qwen::detail::NativeLayerwiseQueryFixture::run_public_owner(true);qwen::detail::NativeLayerwiseQueryFixture::run_public_owner(false,32);qwen::detail::NativeLayerwiseQueryFixture::run();qwen::detail::NativeLayerwiseQueryFixture::run_thinking_tail_pressure(true);qwen::detail::NativeLayerwiseQueryFixture::run_thinking_tail_pressure(false);qwen::detail::NativeLayerwiseQueryFixture::run_branch();qwen::detail::NativeLayerwiseQueryFixture::run_no_refresh();qwen::detail::NativeLayerwiseQueryFixture::run_no_refresh(true);return 0;}
    catch (const std::exception& error) {std::cerr<<"FAIL "<<error.what()<<'\n';return 1;}
}
