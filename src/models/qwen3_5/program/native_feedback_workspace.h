#pragma once
#include "models/qwen3_5/program/storage/layerwise_feedback.h"
#include "kvmem/layerwise_window.hpp"
#include "ninfer/base.h"
#include <algorithm>
#include <array>
#include <limits>
#include <memory>

namespace ninfer::models::qwen3_5::detail {
inline std::uint64_t feedback_add(std::uint64_t a,std::uint64_t b) {
    if (b>UINT64_MAX-a) throw std::length_error("feedback workspace byte sum overflows");return a+b;
}
inline std::uint64_t feedback_mul(std::uint64_t a,std::uint64_t b) {
    if (b && a>UINT64_MAX/b) throw std::length_error("feedback workspace byte count overflows");return a*b;
}
// Only dimensions enter this value. The owning Program const member is
// constructed once from the actual startup candidate tensor layout; PF/Query
// controls never borrow or mutate this Output upload source.
inline std::array<std::int32_t,4> native_output_candidate_ranges(std::uint64_t columns) {
    if (!columns || columns>std::uint64_t(INT32_MAX))
        throw std::length_error("native candidate range exceeds its actual int32 layout");
    return {0,static_cast<std::int32_t>(columns),0,0};
}
struct NativeFeedbackWorkspacePlan {
    std::uint64_t workspace_bytes=0,snapshot_bytes=0,query_extra_bytes=0;
};
// Engineering storage bound, not a sampling or ranking rule. The row bound
// counts at most the existing stride schedule and the full physical verifier.
inline NativeFeedbackWorkspacePlan plan_native_feedback_workspace(
    const kvmem::LayerwiseRequestEnvelope& e,std::uint64_t capacity,
    std::uint32_t layers,std::uint32_t ranks,std::uint32_t physical_rows,
    const kvmem::LayerwisePrefillOptions& pf,std::uint64_t owner_bytes) {
    const auto end=feedback_add(e.prompt_end,e.output_tokens);
    if (!layers || !ranks || !physical_rows || physical_rows>64 || !pf.block_tokens || end>capacity)
        throw std::logic_error("active feedback entitlement lacks a complete native request envelope");
    const auto pages=feedback_add(end,pf.block_tokens-1)/pf.block_tokens;
    const auto visible=feedback_add(std::min<std::uint64_t>(feedback_add(pf.select_tokens,pf.reserve_tokens),end),pf.block_tokens-1)/pf.block_tokens;
    // Core vectors are checked against actual capacity before publication;
    // reserve two capacities for each public logical-domain vector.
    const auto state=feedback_mul(feedback_mul(2,layers),sizeof(kvmem::LayerwisePrefillState)+sizeof(kvmem::LayerwiseOutputState));
    const auto values=feedback_mul(feedback_mul(feedback_mul(2,layers),pages),
        sizeof(kvmem::LayerwisePrefillValue)+2*sizeof(std::pair<std::uint64_t,double>));
    const auto snapshot=feedback_add(sizeof(NativeLayerwiseFeedbackSnapshot)+128,feedback_add(state,values));
    const auto pf_rows=pf.stride?feedback_add(pf.reserve_tokens,pf.stride-1)/pf.stride:1;
    const auto rows=std::uint64_t(physical_rows);
    const auto query_rows=std::max<std::uint64_t>(physical_rows,pf_rows);
    const auto matrix=feedback_mul(feedback_mul(feedback_mul(rows,visible),layers),sizeof(double));
    const auto maps=feedback_mul(feedback_mul(visible,layers),64);
    const auto heads=feedback_mul(feedback_mul(layers,ranks),256);
    const auto parser=feedback_mul(e.prompt_end,sizeof(std::uint32_t));
    const auto control=feedback_mul(feedback_add(pf.reserve_tokens,feedback_mul(rows,8)),64);
    // Live/core-private/next/packet state coexist at commit. Accepted CPs have
    // their OWN source-account funding and cannot pin this reusable credit.
    auto bytes=feedback_add(feedback_add(owner_bytes,2048),feedback_add(feedback_mul(snapshot,8),feedback_mul(matrix,6)));
    bytes=feedback_add(bytes,feedback_add(parser,feedback_add(heads,feedback_add(maps,control))));
    const auto lift_row_bytes=pf.scorer==kvmem::LayerwisePrefillScorer::Lift ?
        kvmem::layerwise_lift_buckets*sizeof(std::uint32_t) : 0;
    bytes=feedback_add(bytes,feedback_mul(rows,lift_row_bytes));
    const auto extra_rows=query_rows-rows;
    const auto extra_matrix=feedback_mul(feedback_mul(feedback_mul(extra_rows,visible),layers),sizeof(double));
    const auto extra=feedback_add(feedback_mul(extra_matrix,6),feedback_mul(extra_rows,512+lift_row_bytes));
    return {bytes,snapshot,extra};
}
inline std::shared_ptr<NativeSourceVersionAccount> reserve_native_feedback_workspace(
    const std::shared_ptr<NativeSourceVersionAccount>& parent,std::uint64_t bytes,std::uint64_t capacity=0) {
    if (!parent || !bytes || (capacity && capacity<bytes)) throw std::logic_error("active feedback workspace has no valid Program account/capacity");
    NativeSourceVersionCharge charge;
    try {charge=parent->reserve(bytes);}
    catch (const std::length_error&) {throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
        "active request feedback entitlement exceeds the shared metadata limit");}
    // A retained live snapshot must keep the parent reservation valid even
    // during exceptional owner retirement. Normal CP/retained boundaries copy
    // it into the source account and release the complete active entitlement.
    auto funding=std::make_shared<NativeSourceVersionCharge>(std::move(charge));
    return std::shared_ptr<NativeSourceVersionAccount>(new NativeSourceVersionAccount(capacity?capacity:bytes),
        [funding=std::move(funding)](NativeSourceVersionAccount* account){delete account;});
}
inline NativeSourceVersionCharge reserve_native_source_feedback(
    const std::shared_ptr<NativeSourceVersionAccount>& account,std::uint64_t bytes) {
    if (!account || !bytes) throw std::logic_error("immutable feedback has no complete source funding account");
    try {return account->reserve(bytes);}
    catch (const std::length_error&) {throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
        "immutable accepted-feedback publication exceeds its independent source limit");}
}
struct NativeQueryWorkIdentity {
    std::uint32_t lane=0;
    std::uint64_t lane_epoch=0,request=0;
    bool operator==(const NativeQueryWorkIdentity&) const=default;
};
class NativeLayerwiseQueryWorkSlot {
public:
    bool occupied() const noexcept {return active_;}
    bool owns(NativeQueryWorkIdentity id) const noexcept {return active_ && id==owner_;}
    bool acquire(NativeQueryWorkIdentity id) {
        if (!id.request || !id.lane_epoch || id.lane>=kMaximumConcurrency) throw std::logic_error("Query work slot has no actual native lane/request generation");
        if (active_) return false;owner_=id;active_=true;return true;
    }
    void release(NativeQueryWorkIdentity id) {
        if (!owns(id)) throw std::logic_error("Query work slot released by a foreign generation");active_=false;
    }
private:
    NativeQueryWorkIdentity owner_;
    bool active_=false;
};
} // namespace ninfer::models::qwen3_5::detail
