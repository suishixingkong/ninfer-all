#include "ninfer/kv_cache_storage.h"
#include "ninfer/ops/softmax_attention.h"
#include "models/qwen3_5/execution/layerwise_graph_capture.h"
#include "models/qwen3_5/program/native_graph_frame.h"
#include "models/qwen3_5/program/planning/memory_statistics_layout.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/storage/layerwise_source.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <source_location>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen3_5;
using namespace ninfer::models::qwen3_5::detail;
static void require(bool value,std::source_location at=std::source_location::current()) {if (!value) throw std::runtime_error("graph feedback Host contract failed at line "+std::to_string(at.line()));}
template<class F> void rejects(F&& f) {bool threw=false;try {f();} catch(const std::exception&) {threw=true;} require(threw);}

int main() try {
    // Native layout recipe, with exact payload sizes independently counted.
    MemoryStatisticsPlanning plan{.capacity=4096,.window_tokens=384,.prefill_chunk=128,
        .verify_window=63,.max_concurrency=1,.layerwise_graph_capture=true};
    MemoryStatisticsLayout layout;layout.layers=2;
    LayoutBuilder arena;
    plan_memory_statistics_shard(layout,plan,256,512,2,[&](MemoryStatisticsOwner,DType type,
        std::initializer_list<std::int32_t> shape,const char* label) {return arena.add_tensor(type,shape,256,label);});
    require(layout.graph_queries.region.bytes==512ULL*64*2*2);
    require(layout.graph_positions.region.bytes==64ULL*2*4);
    require(layout.graph_tables.region.bytes==2*4);
    require(layout.graph_epochs.region.bytes==2*8 && layout.graph_ingress_epoch.region.bytes==8);
    const auto graph_bytes=layout.graph_queries.region.bytes+layout.graph_positions.region.bytes+
        layout.graph_tables.region.bytes+layout.graph_epochs.region.bytes+layout.graph_ingress_epoch.region.bytes;
    require(graph_bytes>0 && arena.finish(256)>=graph_bytes);
    plan.layerwise_graph_capture=false;MemoryStatisticsLayout eager;eager.layers=2;LayoutBuilder old;
    plan_memory_statistics_shard(eager,plan,256,512,2,[&](MemoryStatisticsOwner,DType type,
        std::initializer_list<std::int32_t> shape,const char* label) {return old.add_tensor(type,shape,256,label);});
    require(eager.graph_queries.region.bytes==0 && eager.graph_epochs.region.bytes==0);
    // Physical width stays64 even when exactly one accepted candidate is valid.
    NativeGraphOutputIdentity id;id.physical=64;id.batch=1;
    auto& first_row=id.rows[0];first_row.request=17;first_row.lane_epoch=1;first_row.begin=640;
    first_row.valid=1;first_row.table=7;first_row.source.session={9,2};
    first_row.source.frontier=640;first_row.source.valid=true;
    NativeGraphOutputFrame frame;const auto first=frame.arm(id);require(first==1);
    rejects([&]{frame.arm(id);});rejects([&]{frame.release(first);});
    auto foreign=id;foreign.rows[0].request++;rejects([&]{frame.verify(first,foreign);});
    foreign=id;foreign.rows[0].source.session.incarnation++;rejects([&]{frame.verify(first,foreign);});
    foreign=id;foreign.rows[0].valid=2;rejects([&]{frame.verify(first,foreign);});
    frame.verify(first,id);frame.mark_fenced(first);frame.release(first);
    id.rows[0].request++;const auto second=frame.arm(id);require(second==2);
    rejects([&]{frame.verify(first,id);});frame.discard_after_drain(first);require(frame.epoch()==second);
    frame.discard_after_drain(second);require(!frame.epoch());
    NativeGraphOutputFrame exhausted(UINT64_MAX);rejects([&]{exhausted.arm(id);});
    auto invalid=id;invalid.rows[0].valid=65;rejects([&]{frame.arm(invalid);});
    invalid=id;invalid.rows[0].source.frontier++;rejects([&]{frame.arm(invalid);});
    for (std::uint32_t physical=1;physical<=64;++physical) for (std::uint32_t valid=1;valid<=physical;++valid) {
        NativeGraphOutputFrame each;auto next=id;next.physical=physical;next.rows[0].valid=valid;
        const auto e=each.arm(next);each.verify(e,next);each.mark_fenced(e);each.release(e);
        auto stale=next;stale.rows[0].source.history_revision++;const auto e2=each.arm(next);
        rejects([&]{each.verify(e2,stale);});each.discard_after_drain(e2);
    }
    for (std::uint32_t batch=1;batch<=kMaximumConcurrency;++batch) for (std::uint32_t width=1;width<=64;++width) {
        NativeGraphOutputIdentity cohort;cohort.batch=batch;cohort.physical=width;
        for (std::uint32_t row=0;row<batch;++row) {
            auto& r=cohort.rows[row];r.request=100+row;r.lane_epoch=3;r.lane=row;
            r.begin=640+64*row;r.local=64*row;r.valid=1+(row%width);r.table=static_cast<std::int32_t>(row);
            r.source.session={1000+row,1};r.source.valid=true;r.source.frontier=r.begin;
        }
        NativeGraphOutputFrame f;const auto e=f.arm(cohort);f.verify(e,cohort);
        auto changed=cohort;changed.rows[batch-1].lane_epoch++;rejects([&]{f.verify(e,changed);});
        changed=cohort;changed.rows[batch-1].valid=width+1;rejects([&]{changed.validate();});
        if (batch>1) {changed=cohort;changed.rows[1].table=changed.rows[0].table;rejects([&]{changed.validate();});}
        changed=cohort;if (batch<kMaximumConcurrency) {changed.rows[batch].request=9;rejects([&]{changed.validate();});}
        rejects([&]{f.release(e);});f.mark_fenced(e);f.release(e);
    }
    // Long-lived descriptor charge cannot be reclaimed by a new owner.
    auto account=std::make_shared<NativeSourceVersionAccount>(1024);
    auto graph_charge=account->reserve(128);auto owner=account->reserve(896);
    rejects([&]{account->reserve(1);});owner.shrink(0);require(account->charged_bytes()==128);
    // Validate all target layers and unequal native head shards, no GPU access.
    std::vector<std::uint16_t> q0(256*1*64),q1(256*2*64),q2(256*3*64);
    std::array<std::int32_t,64> positions{};std::int32_t table=7;std::int64_t epoch=0,ingress=0;
    const auto slot=[&](std::uint32_t model,std::size_t rank,std::uint32_t begin,std::uint32_t heads,void* q) {
        return execution::LayerwiseGraphAttentionSlot{model,model==2?0U:1U,rank,begin,heads,3,
            Tensor(q,DType::BF16,{256,static_cast<std::int32_t>(heads),64}),
            Tensor(positions.data(),DType::I32,{64}),Tensor(&table,DType::I32,{1}),
            Tensor(&epoch,DType::I64,{1}),Tensor(&ingress,DType::I64,{1})};
    };
    std::vector<execution::LayerwiseGraphAttentionSlot> slots{slot(2,0,0,1,q0.data()),slot(2,1,1,2,q1.data()),slot(7,0,0,3,q2.data())};
    execution::LayerwiseGraphCaptureView view{slots,64,1};view.validate();
    slots[1].first_query_head=0;rejects([&]{view.validate();});slots[1].first_query_head=1;
    slots[1].global_query_heads=4;rejects([&]{view.validate();});slots[1].global_query_heads=3;
    view.max_batch_size=UINT32_MAX;rejects([&]{view.validate();});view.max_batch_size=1;
    // Dual-capacity and unequal-head routes cover every Main frontier, without
    // pretending that Own is bounded by Main C at a final AR step.
    const std::array<ops::AttentionHeadGeometry,2> heads{{{256,4,1},{256,8,2}}};
    for (auto storage:{KvCacheStorage::BFloat16,KvCacheStorage::Int8Group64}) for (std::uint32_t batch=1;batch<=8;++batch) {
        const auto ordinary=layerwise_ordinary_graph_profiles(384,batch,heads,storage);
        require(!ordinary.empty() && ordinary.front().min==0 && ordinary.back().max==383);
        const auto ordinary_signature=[&](std::uint32_t frontier) {
            std::vector<int> result;
            const ops::CausalAttentionExecutionEnvelope envelope{1U,frontier+1U};
            for (const auto a:heads) {
                result.push_back(ops::causal_softmax_attention_route_family(a,storage,envelope,static_cast<std::int32_t>(batch),1));
                result.push_back(ops::causal_softmax_attention_small_t_launches(a,storage,envelope,static_cast<std::int32_t>(batch),1));
            }
            return result;
        };
        for (std::size_t i=0;i<ordinary.size();++i) {
            if (i) require(ordinary[i-1].max+1U==ordinary[i].min);
            const auto expected=ordinary_signature(ordinary[i].max);
            for (auto pos=ordinary[i].min;pos<=ordinary[i].max;++pos) require(ordinary_signature(pos)==expected);
            for (std::size_t j=0;j<i;++j) if (ordinary[j].topology_class==ordinary[i].topology_class)
                require(ordinary_signature(ordinary[j].max)==expected);
        }
        const auto profiles=layerwise_mtp_graph_profiles({384,448},63,15,heads,{256,12,3},storage,batch);
        require(!profiles.empty() && profiles.front().min==0 && profiles.back().max==383);
        const auto signature=[&](std::uint32_t frontier) {
            std::vector<int> result;
            const auto call=[&](ops::AttentionHeadGeometry a,std::uint32_t width,std::uint32_t end) {
                const ops::CausalAttentionExecutionEnvelope e{1,end,false,width>16};
                result.push_back(ops::causal_softmax_attention_route_family(a,storage,e,static_cast<std::int32_t>(batch),width));
                result.push_back(ops::causal_softmax_attention_small_t_launches(a,storage,e,static_cast<std::int32_t>(batch),width));
            };
            for (const auto a:heads) call(a,64,std::min(384U,frontier+64));
            call({256,12,3},64,std::min(448U,frontier+64));
            for (std::uint32_t step=0;step<14;++step) call({256,12,3},1,std::min(448U,frontier+65+step));
            return result;
        };
        for (std::size_t i=0;i<profiles.size();++i) {
            require(profiles[i].min<=profiles[i].max);
            if (i) require(profiles[i-1].max+1==profiles[i].min);
            const auto expected=signature(profiles[i].max);
            for (auto pos=profiles[i].min;pos<=profiles[i].max;++pos) require(signature(pos)==expected);
            for (std::size_t j=0;j<i;++j) if (profiles[j].topology_class==profiles[i].topology_class)
                require(signature(profiles[j].max)==expected);
        }
    }
    rejects([&]{layerwise_mtp_graph_profiles({384,320},3,3,heads,{256,12,3},KvCacheStorage::BFloat16);});
    std::cout<<"layerwise graph descriptor/layout/frame plan passed (Host only; no graph execution)\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';return 1;
}
