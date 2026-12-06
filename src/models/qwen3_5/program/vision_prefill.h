#pragma once
#include "models/qwen3_5/program/internal.h"

#include "models/qwen3_5/program/vision_control.h"

#include <algorithm>
#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

struct VisionUseSpan {
    std::uint32_t begin               = 0;
    std::uint32_t end                 = 0;
    std::uint32_t prepared_item_index = 0;
    std::uint32_t control_index       = 0;
};

struct VisionPrefillPlan {
    std::shared_ptr<const qwen3_5::VisionControlPlan> control_plan;
    std::shared_ptr<const qwen3_5::VisionControl> control;
    std::vector<VisionUseSpan> uses;
    std::size_t max_merged_count = 0;
};

// Native physical text-unit geometry, independent of session/encode state.
// An item may span units; the next item may cap this one at an unaligned row.
inline std::uint32_t planned_vision_chunk_length(const VisionPrefillPlan& plan,
    std::uint32_t prompt_tokens,std::uint32_t begin,std::uint32_t nominal) {
    if (!nominal || begin>=prompt_tokens)
        throw std::invalid_argument("Vision chunk range is empty or outside the prompt");
    auto end=static_cast<std::uint32_t>(std::min<std::uint64_t>(std::uint64_t(begin)+nominal,prompt_tokens));
    const auto use=std::lower_bound(plan.uses.begin(),plan.uses.end(),begin,
        [](const VisionUseSpan& item,std::uint32_t value){return item.end<=value;});
    if (use!=plan.uses.end() && use->begin<end && use+1!=plan.uses.end()) end=std::min(end,(use+1)->begin);
    if (end<=begin) throw std::logic_error("Vision chunk cap made no forward progress");
    return end-begin;
}
} // namespace ninfer::models::qwen3_5::detail
