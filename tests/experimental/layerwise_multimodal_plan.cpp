// CPU reference cases for the actual native input geometry APIs. Unbuilt MM
// candidate: this test is not a model/stream/tape/owner qualification claim.
#include "models/qwen3_5/program/native_layerwise_media.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "kvmem/layerwise_window.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ninfer::models::qwen3_5;
using namespace ninfer::models::qwen3_5::detail;
static void require(bool value,const char* message) {if (!value) throw std::runtime_error(message);}
template<class F> static void rejects(F&& f) {
    bool rejected=false;try {f();} catch (const std::exception&) {rejected=true;}
    require(rejected,"expected invalid native geometry/envelope refusal");
}
int main() {
    PreparedPromptData prompt;prompt.token_ids.resize(300);prompt.token_types.resize(300);
    prompt.positions.resize(900);
    for (std::size_t axis=0;axis<3;++axis) for (std::size_t row=0;row<300;++row)
        prompt.positions[axis*300+row]=static_cast<std::int32_t>(1000*axis+2*row);
    VisionItem first;first.token_spans.push_back({100,50});
    VisionItem second;second.token_spans.push_back({170,30});
    prompt.vision_items={first,second};validate_layerwise_media(prompt);
    require(layerwise_media_replay_begin(prompt,155,64)==64,"alignment divided first image");
    require(layerwise_media_replay_begin(prompt,210,64)==64,"alignment did not recheck earlier image");
    require(layerwise_media_replay_begin(prompt,260,64)==256,"safe aligned text prefix changed");
    require(layerwise_media_replay_begin(prompt,0,64)==0,"cold prefix changed");
    rejects([&]{layerwise_media_replay_begin(prompt,301,64);});
    rejects([&]{layerwise_media_replay_begin(prompt,155,0);});
    auto malformed=prompt;malformed.vision_items[0].token_spans[0]={299,2};
    rejects([&]{validate_layerwise_media(malformed);});
    malformed=prompt;malformed.positions.pop_back();rejects([&]{validate_layerwise_media(malformed);});

    VisionPrefillPlan plan;plan.uses={{100,150,0,0},{170,200,1,1}};
    require(planned_vision_chunk_length(plan,300,64,128)==106,"native next-item cap changed");
    require(planned_vision_chunk_length(plan,300,170,128)==128,"native second item cap changed");
    require(planned_vision_chunk_length(plan,300,298,128)==2,"native terminal cap changed");
    require(planned_vision_chunk_length(plan,300,140,8)==8,"native image cannot span physical units");
    rejects([&]{planned_vision_chunk_length(plan,300,300,1);});
    rejects([&]{planned_vision_chunk_length(plan,300,0,0);});

    // One semantic Window frame can contain an unaligned item cap. It is
    // admitted as64, then physically run as8+56 with no intermediate action.
    VisionPrefillPlan adjacent;adjacent.uses={{100,200,0,0},{200,260,1,1}};
    kvmem::LayerwiseRequestEnvelope ordinary;ordinary.prompt_end=300;
    ordinary.block_tokens=64;ordinary.generation_tokens=256;
    kvmem::LayerwiseWindowPlan ordinary_window(ordinary,512);
    const auto credit=ordinary_window.admit({192,192},64);
    require(credit==64,"literal semantic credit changed");
    require(planned_vision_chunk_length(adjacent,300,192,credit)==8,"first physical tile is not8");
    require(planned_vision_chunk_length(adjacent,300,200,56)==56,"remaining physical tile is not56");

    // Expanded evaluation is charged in full. TrueQ coordinates do not move.
    kvmem::LayerwiseRequestEnvelope query;query.prompt_end=300;query.block_tokens=64;
    query.generation_tokens=256;query.query=kvmem::QueryRange{155,170};
    query.replay=kvmem::QueryRange{layerwise_media_replay_begin(prompt,155,64),300};
    rejects([&]{kvmem::LayerwiseWindowPlan invalid(query,512);}); // P236+64>G256
    query.generation_tokens=320;
    kvmem::LayerwiseWindowPlan valid(query,576);
    require(valid.query_evaluation()->begin==64 && valid.envelope().query->begin==155,
        "native-safe expanded evaluation changed trueQ");
    std::cout<<"native multimodal input geometry reference passed\n";
}
