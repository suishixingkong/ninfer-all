#pragma once

#include "core/weight_view.h"

#include <cstddef>

struct CUstream_st;
using cudaStream_t = CUstream_st*;

namespace ninfer::artifact {

// NVFP4 (BlockScaleK16M128x4) and row-scaled FP8 planes permuted in place into
// QuantLayout::VoltaQpnPrepacked, the slot order the sm_70 small-T kernels read: the same bytes,
// same size, so the device arena and artifact layout are unchanged and only the device placement
// carries the layout. It is applied after upload, before any graph captures the arena.
[[nodiscard]] bool volta_prepack_supported(const WeightGeometry& geometry) noexcept;

void prepack_volta_weight(const WeightGeometry& geometry, std::byte* data, cudaStream_t stream);

} // namespace ninfer::artifact
