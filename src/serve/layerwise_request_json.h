#pragma once

#include "serve/layerwise_request_policy.h"
#include "serve/request_json.h"

namespace ninfer::serve {
std::optional<RequestedKvmemQueryPolicy> parse_layerwise_query_policy(const RequestJson&);
}
