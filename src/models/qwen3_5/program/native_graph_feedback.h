#pragma once
#include "core/device.h"
#include "models/qwen3_5/program/native_graph_frame.h"
#include "models/qwen3_5/execution/layerwise_graph_capture.h"
#include "models/qwen3_5/program/storage/layerwise_source.h"
#include "core/arena.h"
#include "core/pinned_memory.h"
#include "kvmem/memory_contract.hpp"
#include <memory>
#include <vector>

namespace ninfer::models::qwen3_5::detail {
class ProgramImpl;
struct SequencePlanImpl;
struct DecodeGraphProfile;
// One stable Program-owned capture area; never moved/resized after graph capture.
// Program declares it before graph caches, while its persistent arenas precede it.
class NativeLayerwiseGraphFeedbackStorage {
public:
    NativeLayerwiseGraphFeedbackStorage(ProgramImpl&,const SequencePlanImpl&,std::span<const DeviceSpan>);
    ~NativeLayerwiseGraphFeedbackStorage();
    NativeLayerwiseGraphFeedbackStorage(const NativeLayerwiseGraphFeedbackStorage&)=delete;
    NativeLayerwiseGraphFeedbackStorage& operator=(const NativeLayerwiseGraphFeedbackStorage&)=delete;
    const execution::LayerwiseGraphCaptureView& view() const noexcept {return view_;}
    std::uint64_t staging_bytes() const noexcept {return staging_?staging_->size():0;}
    std::uint64_t arm(const NativeGraphOutputIdentity&,const DecodeGraphProfile&);
    void fence(std::uint64_t epoch,const NativeGraphOutputIdentity&);
    execution::LayerwiseGraphExecutionPermit capture_permit(std::uint32_t physical,std::uint32_t batch) const;
    execution::LayerwiseGraphExecutionPermit replay_permit(std::uint64_t epoch,const NativeGraphOutputIdentity&) const;
    void release(std::uint64_t epoch);
    void abort(std::uint64_t epoch) noexcept;
private:
    ProgramImpl& p_;
    NativeSourceVersionCharge metadata_;
    std::vector<execution::LayerwiseGraphAttentionSlot> slots_;
    execution::LayerwiseGraphCaptureView view_;
    std::unique_ptr<PinnedHostBuffer> staging_;
    NativeGraphOutputFrame frame_;
    std::vector<CudaCompletionEvent> epoch_ready_;
    const DecodeGraphProfile* profile_=nullptr;
    std::uint32_t profile_min_=0,profile_max_=0,profile_class_=0;
};
} // namespace ninfer::models::qwen3_5::detail
