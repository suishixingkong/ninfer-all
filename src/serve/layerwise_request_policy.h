#pragma once

#include "ninfer/layerwise_request.h"
#include <cstdint>
#include <optional>

namespace ninfer { class PreparedPrompt; }
namespace ninfer::serve {

struct RequestedKvmemQueryPolicy {
    KvmemReselect reselect = KvmemReselect::Auto;
    std::optional<std::uint64_t> begin, end;
};

void apply_layerwise_query_policy(PreparedPrompt&,const RequestedKvmemQueryPolicy&);

} // namespace ninfer::serve
