#include "artifact/prepack_volta.h"

#include "artifact/schema.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace ninfer::artifact {
namespace {

constexpr int kThreads = 256;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw ArtifactError(std::string("failed to ") + operation + ": " +
                            cudaGetErrorString(status));
    }
}

unsigned grid_for(std::int64_t count) {
    const std::int64_t blocks = (count + kThreads - 1) / kThreads;
    return static_cast<unsigned>(std::min<std::int64_t>(blocks, 1 << 20));
}

// One thread per 16-byte half record: source row-major, destination
// [tile16][chunk][half][slot][16 B].
__global__ void prepack_nvfp4_codes_kernel(const std::uint8_t* __restrict__ source,
                                           std::uint8_t* __restrict__ destination, int n, int k) {
    const std::int64_t chunks  = k / 64;
    const std::int64_t per_row = chunks * 2;
    const std::int64_t count   = static_cast<std::int64_t>(n) * per_row;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row = i / per_row;
        const int rem          = static_cast<int>(i - row * per_row);
        const int chunk        = rem >> 1;
        const int half         = rem & 1;
        const int slot         = volta_prepack_slot(static_cast<int>(row & 15));
        const std::int64_t at =
            ((row >> 4) * chunks + chunk) * 2 * 256 + half * 256 + slot * 16;
        *reinterpret_cast<uint4*>(destination + at) = *reinterpret_cast<const uint4*>(
            source + row * (k / 2) + chunk * 32 + half * 16);
    }
}

// One thread per (row, 64-k chunk): the swizzled BlockScaleK16M128x4 four-byte scale word into
// [tile16][chunk][slot][4 B].
__global__ void prepack_nvfp4_scales_kernel(const std::uint8_t* __restrict__ source,
                                            std::uint8_t* __restrict__ destination, int n, int k) {
    const std::int64_t chunks = k / 64;
    const std::int64_t count  = static_cast<std::int64_t>(n) * chunks;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row = i / chunks;
        const std::int64_t chunk = i - row * chunks;
        const std::int64_t inner = row & 127;
        const std::int64_t from =
            ((row >> 7) * chunks + chunk) * 512 + (inner & 31) * 16 + (inner >> 5) * 4;
        const int slot = volta_prepack_slot(static_cast<int>(row & 15));
        const std::int64_t to = ((row >> 4) * chunks + chunk) * 64 + slot * 4;
        *reinterpret_cast<std::uint32_t*>(destination + to) =
            *reinterpret_cast<const std::uint32_t*>(source + from);
    }
}

// One thread per 16-byte block: source row-major, destination
// [tile16][chunk][q][slot][16 B].
__global__ void prepack_fp8_codes_kernel(const std::uint8_t* __restrict__ source,
                                         std::uint8_t* __restrict__ destination, int n, int k) {
    const std::int64_t chunks   = k / 64;
    const std::int64_t per_row  = chunks * 4;
    const std::int64_t count    = static_cast<std::int64_t>(n) * per_row;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row = i / per_row;
        const int rem          = static_cast<int>(i - row * per_row);
        const int chunk        = rem >> 2;
        const int q            = rem & 3;
        const int slot         = volta_prepack_slot(static_cast<int>(row & 15));
        const std::int64_t at = ((row >> 4) * chunks + chunk) * 4 * 256 + q * 256 + slot * 16;
        *reinterpret_cast<uint4*>(destination + at) =
            *reinterpret_cast<const uint4*>(source + row * k + chunk * 64 + q * 16);
    }
}

void wait_for(cudaStream_t stream, const char* operation) {
    if (stream == nullptr) {
        check_cuda(ninfer::wait_for_device(), operation);
    } else {
        check_cuda(ninfer::wait_for_stream(stream), operation);
    }
}

} // namespace

bool volta_prepack_supported(const WeightGeometry& geometry) noexcept {
    if (geometry.shape.size() != 2 || geometry.shape[0] == 0 || geometry.shape[1] == 0) {
        return false;
    }
    if (geometry.shape[0] % kVoltaPrepackRows != 0 || geometry.shape[1] % 64 != 0) { return false; }
    if (geometry.format == QType::NVFP4 && geometry.layout == QuantLayout::BlockScaleK16M128x4) {
        return geometry.shape[0] % 128 == 0;
    }
    if (geometry.format == QType::FP8_E4M3FN_ROW_BF16 &&
        geometry.layout == QuantLayout::RowScale) {
        return true;
    }
    return false;
}

void prepack_volta_weight(const WeightGeometry& geometry, std::byte* data, cudaStream_t stream) {
    if (!volta_prepack_supported(geometry)) {
        throw ArtifactError("weight cannot take the Volta prepacked layout");
    }
    const auto n = static_cast<int>(geometry.shape[0]);
    const auto k = static_cast<int>(geometry.shape[1]);
    const std::int64_t code_bytes  = static_cast<std::int64_t>(geometry.code_bytes);
    const std::int64_t scale_bytes = static_cast<std::int64_t>(geometry.scale_bytes);
    DeviceBuffer scratch(static_cast<std::size_t>(code_bytes + scale_bytes));
    auto* packed = static_cast<std::uint8_t*>(scratch.p);
    auto* packed_scales = packed + code_bytes;
    if (geometry.format == QType::NVFP4) {
        const std::int64_t chunks = k / 64;
        const std::int64_t code_count = static_cast<std::int64_t>(n) * chunks * 2;
        prepack_nvfp4_codes_kernel<<<grid_for(code_count), kThreads, 0, stream>>>(
            reinterpret_cast<const std::uint8_t*>(data), packed, n, k);
        check_cuda(cudaGetLastError(), "launch the NVFP4 code prepack");
        const std::int64_t scale_count = static_cast<std::int64_t>(n) * chunks;
        prepack_nvfp4_scales_kernel<<<grid_for(scale_count), kThreads, 0, stream>>>(
            reinterpret_cast<const std::uint8_t*>(data) + geometry.scale_offset, packed_scales,
            n, k);
        check_cuda(cudaGetLastError(), "launch the NVFP4 scale prepack");
    } else {
        const std::int64_t chunks = k / 64;
        const std::int64_t code_count = static_cast<std::int64_t>(n) * chunks * 4;
        prepack_fp8_codes_kernel<<<grid_for(code_count), kThreads, 0, stream>>>(
            reinterpret_cast<const std::uint8_t*>(data), packed, n, k);
        check_cuda(cudaGetLastError(), "launch the FP8 code prepack");
    }
    check_cuda(cudaMemcpyAsync(data, packed, static_cast<std::size_t>(code_bytes),
                               cudaMemcpyDeviceToDevice, stream),
               "copy the prepacked codes back");
    // FP8's row scales stay row-major in place; only NVFP4's swizzled scale plane is repacked.
    if (geometry.format == QType::NVFP4 && scale_bytes > 0) {
        check_cuda(cudaMemcpyAsync(data + geometry.scale_offset, packed_scales,
                                   static_cast<std::size_t>(scale_bytes), cudaMemcpyDeviceToDevice,
                                   stream),
                   "copy the prepacked scales back");
    }
    wait_for(stream, "complete the Volta prepack");
}

} // namespace ninfer::artifact
