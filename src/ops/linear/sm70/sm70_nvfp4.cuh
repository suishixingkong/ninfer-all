#pragma once

// NVFP4 (E2M1 codes times E4M3 K16 group scales) decode on sm_70, which has no native FP4
// conversion: a 32-bit word of eight 4-bit codes shifts straight into four FP16 pairs (j, j + 4)
// -- the P8 pairing of sm70_small.cuh -- as code * 2^-14, one hmul2 by 2^14 restores the exact
// code 0..6, and a second shift decodes the E4M3 group scale as scale * 2^-8. The caller folds the
// 2^8 through kValueScale (or a multiply) so no factor leaves FP16's range on the way.

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail::sm70 {

// The eight E2M1 codes of `q` as half2 (code j, code j + 4), exact values 0..6.
__device__ __forceinline__ void nvfp4_decode_e2m1_quad(std::uint32_t q, const __half2 rebias16384,
                                                        __half2 (&out)[4]) {
    constexpr std::uint32_t kSign = 0x80008000u;
    constexpr std::uint32_t kExpM = 0x0e000e00u;
    const std::uint32_t v0        = ((q << 12) & kSign) | ((q << 9) & kExpM);
    const std::uint32_t v1        = ((q << 8) & kSign) | ((q << 5) & kExpM);
    const std::uint32_t v2        = ((q << 4) & kSign) | ((q << 1) & kExpM);
    const std::uint32_t v3        = (q & kSign) | ((q >> 3) & kExpM);
    out[0] = __hmul2(*reinterpret_cast<const __half2*>(&v0), rebias16384);
    out[1] = __hmul2(*reinterpret_cast<const __half2*>(&v1), rebias16384);
    out[2] = __hmul2(*reinterpret_cast<const __half2*>(&v2), rebias16384);
    out[3] = __hmul2(*reinterpret_cast<const __half2*>(&v3), rebias16384);
}

// One E4M3 group scale in both lanes, scaled by 2^-8: exact for every finite code, subnormals
// included.
__device__ __forceinline__ __half2 nvfp4_decode_e4m3_scale(std::uint8_t b) {
    const std::uint16_t hb = static_cast<std::uint16_t>((b & 0x80u) << 8) |
                             static_cast<std::uint16_t>((b & 0x7fu) << 7);
    return __half2half2(__ushort_as_half(hb));
}

} // namespace ninfer::ops::detail::sm70
