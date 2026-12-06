#pragma once
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen3_5::detail {
inline void validate_layerwise_media(const PreparedPromptData& prompt) {
    if (prompt.positions.size()!=3*prompt.token_ids.size() || prompt.token_types.size()!=prompt.token_ids.size())
        throw std::invalid_argument("layerwise native prompt requires complete three-axis input metadata");
    for (const auto& item:prompt.vision_items) {
        if (item.token_spans.empty()) throw std::invalid_argument("native media item has no token consumers");
        std::size_t end=0;
        for (const auto span:item.token_spans) {
            if (!span.count || span.begin<end || span.begin>prompt.token_ids.size() ||
                span.count>prompt.token_ids.size()-span.begin)
                throw std::invalid_argument("native media token consumers are invalid");
            end=span.begin+span.count;
        }
    }
}
inline std::uint64_t layerwise_media_replay_begin(const PreparedPromptData& prompt,
                                                 std::uint64_t limit,std::uint64_t block) {
    if (!block || limit>prompt.token_ids.size()) throw std::invalid_argument("invalid native replay source ceiling");
    validate_layerwise_media(prompt);
    auto begin=limit/block*block;
    // Alignment itself can step back into an earlier media item. Iterate to a
    // fixed point; every change strictly decreases the candidate.
    bool moved;
    do {
        moved=false;
        for (const auto& item:prompt.vision_items) {
            if (item.token_spans.empty()) continue;
            const auto first=item.token_spans.front().begin;
            const auto& last=item.token_spans.back();const auto end=last.begin+last.count;
            if (first<begin && begin<end) {begin=first/block*block;moved=true;}
        }
    } while (moved);
    return begin;
}
} // namespace ninfer::models::qwen3_5::detail
