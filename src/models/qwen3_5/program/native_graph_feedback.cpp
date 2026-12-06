#include "models/qwen3_5/program/native_graph_feedback.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/execution/attention.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen3_5::detail {
namespace {
std::uint64_t graph_add(std::uint64_t a,std::uint64_t b) {
    if (b>UINT64_MAX-a) throw std::length_error("graph feedback byte sum overflows");return a+b;
}
std::uint64_t graph_mul(std::uint64_t a,std::uint64_t b) {
    if (b && a>UINT64_MAX/b) throw std::length_error("graph feedback byte count overflows");return a*b;
}
}
NativeLayerwiseGraphFeedbackStorage::NativeLayerwiseGraphFeedbackStorage(
    ProgramImpl& p,const SequencePlanImpl& plan,std::span<const DeviceSpan> backing):p_(p) {
    const auto& config=p.parameters.model.config().text;
    if (!plan.use_cuda_graph || plan.kvmem.recall_strategy!=kvmem::RecallStrategy::Layerwise ||
        !p.layerwise_feedback_account || !p.memory_statistics || backing.size()!=p.device.size())
        throw std::logic_error("graph feedback requires its own admitted native Program");
    const auto physical=widest_verify_window(plan)+1U;
    if (!physical || physical>64 || !plan.max_concurrency)
        throw std::logic_error("graph feedback has invalid full physical width");
    std::uint64_t count=0;
    for (const auto& rank:plan.persistent.memory_statistics) count=graph_add(count,rank.layers);
    const auto meta=graph_add(graph_add(sizeof(*this)+64,graph_mul(graph_mul(2,count),sizeof(execution::LayerwiseGraphAttentionSlot))),
        graph_mul(graph_mul(2,p.device.size()),sizeof(CudaCompletionEvent)));
    // This reservation precedes any NativeLayerwiseRequest::reclaim_metadata().
    metadata_=p.layerwise_feedback_account->reserve(meta);
    slots_.reserve(static_cast<std::size_t>(count));
    epoch_ready_.reserve(p.device.size());
    if (epoch_ready_.capacity()>2*p.device.size()) throw std::length_error("graph epoch event directory exceeded admission");
    for (std::size_t rank=0;rank<p.device.size();++rank) epoch_ready_.emplace_back(p.device.rank(rank));
    if (slots_.capacity()>2*count) throw std::length_error("graph feedback descriptor capacity exceeded admission");
    for (std::uint32_t model=0;model<config.layer_types.size();++model) {
        if (config.layer_types[model]!=MixerKind::FullAttention) continue;
        const auto ordinal=config.compact_layer_indices.at(model);
        for (std::size_t rank=0;rank<p.device.size();++rank) {
            const auto& l=plan.persistent.memory_statistics.at(rank);
            if (!l.layers || ordinal<l.first_layer || ordinal>=l.first_layer+l.layers ||
                (!p.parameters.text.tensor_parallel() && p.parameters.text.layers.at(model).rank!=rank)) continue;
            const auto local=static_cast<std::int32_t>(ordinal-l.first_layer);
            const auto& stats=p.memory_statistics->ranks.at(rank);
            const auto heads=static_cast<std::uint32_t>(stats.query_values.ne[0]/config.attention->head_dim);
            slots_.push_back({model,ordinal,rank,
                static_cast<std::uint32_t>(stats.query_offset/config.attention->head_dim),heads,static_cast<std::uint32_t>(config.attention->num_attention_heads),
                l.graph_queries.bind(backing[rank]).slice(2,local,1).view({static_cast<std::int32_t>(config.attention->head_dim),static_cast<std::int32_t>(heads),static_cast<std::int32_t>(physical*plan.max_concurrency)}),
                l.graph_positions.bind(backing[rank]).slice(1,local,1).view({static_cast<std::int32_t>(physical*plan.max_concurrency)}),
                l.graph_tables.bind(backing[rank]).slice(1,local,1).view({static_cast<std::int32_t>(plan.max_concurrency)}),
                l.graph_epochs.bind(backing[rank]).slice(0,local,1),l.graph_ingress_epoch.bind(backing[rank])});
        }
    }
    if (slots_.size()!=count) throw std::logic_error("graph feedback omitted native target/head slots");
    view_={slots_,physical,plan.max_concurrency};view_.validate();
    // Stable H2D epoch inputs and readback are charged to the ONE public staging limit.
    const auto bytes=graph_mul(graph_add(p.device.size(),count),sizeof(std::uint64_t));
    if (!bytes || bytes>=p.kvmem_options.layerwise.staging_bytes || bytes>SIZE_MAX)
        throw std::length_error("graph feedback control staging exceeds explicit resources");
    staging_=std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(bytes));
    for (std::size_t rank=0;rank<p.device.size();++rank) {
        const auto& l=plan.persistent.memory_statistics.at(rank);if (!l.layers) continue;
        DeviceBinding binding(p.device.rank(rank).device);const auto stream=p.device.stream_for_rank(rank);
        CUDA_CHECK(cudaMemsetAsync(l.graph_ingress_epoch.bind(backing[rank]).data,0,sizeof(std::uint64_t),stream));
        CUDA_CHECK(cudaMemsetAsync(l.graph_epochs.bind(backing[rank]).data,0,l.graph_epochs.region.bytes,stream));
    }
}
NativeLayerwiseGraphFeedbackStorage::~NativeLayerwiseGraphFeedbackStorage() {abort(frame_.epoch());}
std::uint64_t NativeLayerwiseGraphFeedbackStorage::arm(const NativeGraphOutputIdentity& identity,
    const DecodeGraphProfile& profile) {
    identity.validate();const auto physical=identity.physical;
    if (frame_.epoch() || physical>view_.max_physical_rows || identity.batch>view_.max_batch_size || p_.device.active_rank()!=0)
        throw std::logic_error("graph feedback cannot arm a foreign or pending native round");
    const auto belongs=[&](const DecodeGraphFamily& family) {
        return std::any_of(family.profiles.begin(),family.profiles.end(),[&](const auto& p){return &p==&profile;});
    };
    const auto backend=p_.speculative_backend;
    const bool family=backend==SpeculativeBackend::None?belongs(p_.ordinary_graphs):
        backend==SpeculativeBackend::Mtp?(belongs(p_.mtp_graphs)||belongs(p_.ngram_graphs)):
        backend==SpeculativeBackend::DFlash2?(belongs(p_.dflash_graphs)||belongs(p_.ngram_graphs)):false;
    std::uint32_t maximum_local=0;
    for (std::uint32_t row=0;row<identity.batch;++row) maximum_local=std::max(maximum_local,identity.rows[row].local);
    // Native selects a compact cohort profile using its maximum actual row L.
    // A shorter row is legal below the profile's minimum frontier.
    if (!family || profile.batch_size!=identity.batch || maximum_local<profile.min_execution_frontier || maximum_local>profile.max_execution_frontier ||
        (profile.verify_window && profile.verify_window+1U!=physical) ||
        (backend==SpeculativeBackend::None && physical!=1) ||
        (backend==SpeculativeBackend::Mtp && !profile.verify_window) ||
        (backend==SpeculativeBackend::DFlash2 && !profile.verify_window && physical!=p_.draft_window+1U))
        throw std::logic_error("native graph Output selected a foreign family/profile/physical width");
    profile_=&profile;profile_min_=profile.min_execution_frontier;profile_max_=profile.max_execution_frontier;profile_class_=profile.topology_class;
    const auto epoch=frame_.arm(identity);
    auto* host=static_cast<std::uint64_t*>(staging_->data());
    try {
        // Each actual producer stream sees its ingress before the graph can execute
        // work on that stream. Native PP/TP capture joins these same streams.
        for (std::size_t rank=0;rank<p_.device.size();++rank) {
            const auto found=std::find_if(slots_.begin(),slots_.end(),[&](const auto& s){return s.rank==rank;});
            if (found==slots_.end()) continue;
            DeviceBinding binding(p_.device.rank(rank).device);const auto stream=p_.device.stream_for_rank(rank);
            execution::require_current_layer_query_eager(stream);host[rank]=epoch;
            CUDA_CHECK(cudaMemcpyAsync(found->ingress_epoch.data,host+rank,sizeof(std::uint64_t),cudaMemcpyHostToDevice,stream));
            epoch_ready_[rank].record(stream);
        }
        // A replay may schedule captured work on internal graph streams rather
        // than the original secondary stream. Make ENTRY launch depend on all
        // secondary epoch uploads, not merely on native per-stream FIFO order.
        {
            DeviceBinding binding(p_.device.rank(0).device);
            for (std::size_t rank=1;rank<p_.device.size();++rank) {
                const bool attention=std::any_of(slots_.begin(),slots_.end(),[&](const auto& s){return s.rank==rank;});
                if (attention) epoch_ready_[rank].wait(p_.device.stream_for_rank(0));
            }
        }
    } catch (...) {abort(epoch);throw;}
    return epoch;
}
void NativeLayerwiseGraphFeedbackStorage::fence(std::uint64_t epoch,const NativeGraphOutputIdentity& identity) {
    frame_.verify(epoch,identity);
    if (!profile_ ||
        profile_->min_execution_frontier!=profile_min_ || profile_->max_execution_frontier!=profile_max_ ||
        profile_->topology_class!=profile_class_)
        throw std::logic_error("graph feedback frame identity changed before collection");
    p_.device.synchronize();
    auto* epochs=static_cast<std::uint64_t*>(staging_->data())+p_.device.size();
    for (std::size_t i=0;i<slots_.size();++i) {
        const auto& slot=slots_[i];DeviceBinding binding(p_.device.rank(slot.rank).device);
        CUDA_CHECK(cudaMemcpyAsync(epochs+i,slot.completed_epoch.data,sizeof(std::uint64_t),cudaMemcpyDeviceToHost,p_.device.stream_for_rank(slot.rank)));
    }
    p_.device.synchronize();
    for (std::size_t i=0;i<slots_.size();++i) if (epochs[i]!=epoch)
        throw std::logic_error("native graph omitted or reused a target/head capture epoch");
    frame_.mark_fenced(epoch);
}
execution::LayerwiseGraphExecutionPermit NativeLayerwiseGraphFeedbackStorage::capture_permit(
    std::uint32_t physical,std::uint32_t batch) const {
    if (frame_.epoch() || !physical || physical>view_.max_physical_rows || !batch || batch>view_.max_batch_size)
        throw std::logic_error("startup capture cannot borrow an active graph cohort");
    return {&view_,physical,batch,0,false};
}
execution::LayerwiseGraphExecutionPermit NativeLayerwiseGraphFeedbackStorage::replay_permit(
    std::uint64_t epoch,const NativeGraphOutputIdentity& identity) const {
    frame_.verify(epoch,identity);
    return {&view_,identity.physical,identity.batch,epoch,true};
}
void NativeLayerwiseGraphFeedbackStorage::release(std::uint64_t epoch) {
    frame_.release(epoch);profile_=nullptr;
}
void NativeLayerwiseGraphFeedbackStorage::abort(std::uint64_t epoch) noexcept {
    if (!epoch || frame_.epoch()!=epoch) return;
    try {p_.device.synchronize();} catch (...) {}
    frame_.discard_after_drain(epoch);profile_=nullptr;
}
} // namespace ninfer::models::qwen3_5::detail
