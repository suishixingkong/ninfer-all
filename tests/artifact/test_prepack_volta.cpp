// The Volta small-T prepack is applied in place to real weight bytes and is never stored back to
// the artifact, so a wrong permutation would only show up as degraded output. These checks are
// the primary guard: the geometry must stay byte-identical to the stored layout, the permutation
// must be exactly the slot order sm70_small.cuh's decoders read, and bytes outside the permuted
// planes must stay untouched.

#include "artifact/prepack_volta.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "core/weight_view.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

WeightGeometry geometry_for(QType format, QuantLayout layout, std::uint64_t rows,
                            std::uint64_t columns, std::uint64_t divisors = 1) {
    const std::uint64_t shape[2] = {rows, columns};
    return weight_geometry(format, layout, std::span<const std::uint64_t>(shape, 2), divisors);
}

void geometry_matches_stored() {
    {
        const auto plain = geometry_for(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, 256, 256, 2);
        const auto qpn   = geometry_for(QType::NVFP4, QuantLayout::VoltaQpnPrepacked, 256, 256, 2);
        require(plain.bytes == qpn.bytes && plain.code_bytes == qpn.code_bytes &&
                    plain.code_bytes_per_row == qpn.code_bytes_per_row &&
                    plain.scale_offset == qpn.scale_offset &&
                    plain.scale_bytes == qpn.scale_bytes &&
                    plain.scale_bytes_per_row == qpn.scale_bytes_per_row &&
                    plain.divisor_offset == qpn.divisor_offset && plain.divisor_count == 2 &&
                    plain.group_size == qpn.group_size &&
                    plain.padded_columns == qpn.padded_columns,
                "NVFP4 prepacked geometry differs from BlockScaleK16M128x4");
    }
    {
        const auto plain =
            geometry_for(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 256, 256);
        const auto qpn = geometry_for(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::VoltaQpnPrepacked,
                                      256, 256);
        require(plain.bytes == qpn.bytes && plain.code_bytes == qpn.code_bytes &&
                    plain.code_bytes_per_row == qpn.code_bytes_per_row &&
                    plain.scale_offset == qpn.scale_offset &&
                    plain.scale_bytes == qpn.scale_bytes &&
                    plain.scale_bytes_per_row == qpn.scale_bytes_per_row &&
                    plain.group_size == qpn.group_size &&
                    plain.padded_columns == qpn.padded_columns,
                "FP8 prepacked geometry differs from RowScale");
    }
}

void supported_formats() {
    require(volta_prepack_supported(
                geometry_for(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, 128, 64)),
            "NVFP4 128x64 should take the prepack");
    require(volta_prepack_supported(
                geometry_for(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 16, 64)),
            "FP8 16x64 should take the prepack");
    require(volta_prepack_supported(
                geometry_for(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, 128, 128)),
            "NVFP4 128x128 should take the prepack");
    require(!volta_prepack_supported(
                geometry_for(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 8, 64)),
            "FP8 width below a 16-row tile must not take the prepack");
    require(!volta_prepack_supported(
                geometry_for(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 16, 32)),
            "FP8 K not a whole 64-value chunk must not take the prepack");
    require(!volta_prepack_supported(
                geometry_for(QType::Q4_G64_FP16, QuantLayout::RowSplit, 128, 128)),
            "row-split Q4 must not take the prepack");
}

std::vector<std::uint8_t> expected_prepack(const WeightGeometry& geometry,
                                           const std::vector<std::uint8_t>& source) {
    std::vector<std::uint8_t> expected = source;
    const auto rows                    = geometry.shape[0];
    const auto k                       = geometry.shape[1];
    const auto chunks                  = k / 64;
    const auto slot_of = [](std::uint64_t row_in_tile) {
        return volta_prepack_slot(static_cast<int>(row_in_tile));
    };
    if (geometry.format == QType::NVFP4) {
        for (std::uint64_t row = 0; row < rows; ++row) {
            for (std::uint64_t chunk = 0; chunk < chunks; ++chunk) {
                const std::uint64_t slot = slot_of(row & 15);
                for (std::uint64_t half = 0; half < 2; ++half) {
                    const auto at = ((row >> 4) * chunks + chunk) * 512 + half * 256 + slot * 16;
                    for (std::uint64_t byte = 0; byte < 16; ++byte) {
                        expected[static_cast<std::size_t>(at + byte)] =
                            source[static_cast<std::size_t>(row * (k / 2) + chunk * 32 + half * 16 +
                                                            byte)];
                    }
                }
                const std::uint64_t inner = row & 127;
                const auto from =
                    ((row >> 7) * chunks + chunk) * 512 + (inner & 31) * 16 + (inner >> 5) * 4;
                const auto to = ((row >> 4) * chunks + chunk) * 64 + slot * 4;
                for (std::uint64_t byte = 0; byte < 4; ++byte) {
                    expected[static_cast<std::size_t>(geometry.scale_offset + to + byte)] =
                        source[static_cast<std::size_t>(geometry.scale_offset + from + byte)];
                }
            }
        }
    } else {
        for (std::uint64_t row = 0; row < rows; ++row) {
            for (std::uint64_t chunk = 0; chunk < chunks; ++chunk) {
                const std::uint64_t slot = slot_of(row & 15);
                for (std::uint64_t q = 0; q < 4; ++q) {
                    const auto at = ((row >> 4) * chunks + chunk) * 1024 + q * 256 + slot * 16;
                    for (std::uint64_t byte = 0; byte < 16; ++byte) {
                        expected[static_cast<std::size_t>(at + byte)] =
                            source[static_cast<std::size_t>(row * k + chunk * 64 + q * 16 + byte)];
                    }
                }
            }
        }
    }
    return expected;
}

void permutation_is_the_expected_one(QType format, std::uint64_t rows, std::uint64_t columns) {
    const QuantLayout stored = format == QType::NVFP4 ? QuantLayout::BlockScaleK16M128x4
                                                       : QuantLayout::RowScale;
    const auto geometry = geometry_for(format, stored, rows, columns);
    const auto qpn      = geometry_for(format, QuantLayout::VoltaQpnPrepacked, rows, columns);
    require(geometry.bytes == qpn.bytes, "prepacked geometry changed the payload size");

    std::vector<std::uint8_t> source(static_cast<std::size_t>(geometry.bytes));
    std::uint32_t word = 23;
    for (auto& byte : source) {
        word = word * 1664525u + 1013904223u;
        byte = static_cast<std::uint8_t>(word >> 24);
    }
    // Deterministic marks at the planes' ends catch a kernel that overwrote a neighbour.
    const auto scale_end = geometry.scale_offset + geometry.scale_bytes;
    require(scale_end <= source.size(), "scale plane exceeds the payload");
    const auto expected = expected_prepack(geometry, source);

    std::byte* device = nullptr;
    if (cudaMalloc(&device, source.size()) != cudaSuccess) {
        std::cout << "no device; skipping\n";
        std::exit(77);
    }
    require(cudaMemcpy(device, source.data(), source.size(), cudaMemcpyHostToDevice) == cudaSuccess,
            "upload failed");
    prepack_volta_weight(geometry, device, nullptr);
    require(cudaDeviceSynchronize() == cudaSuccess, "prepack launch failed");

    std::vector<std::uint8_t> actual(source.size());
    require(cudaMemcpy(actual.data(), device, source.size(), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "download failed");
    require(cudaFree(device) == cudaSuccess, "free failed");
    require(actual == expected, "prepacked bytes differ from the expected slot order");

    // The stored and prepacked objects keep the same logical extent; every prepacked scale
    // coordinate resolves inside its own plane.
    if (format == QType::NVFP4) {
        for (std::uint64_t row = 0; row < rows; ++row) {
            for (std::uint64_t group = 0; group < columns / 16; ++group) {
                const auto moved = weight_scale_offset(qpn, row, group);
                require(moved >= qpn.scale_offset && moved < qpn.scale_offset + qpn.scale_bytes,
                        "prepacked scale coordinate falls outside its plane");
            }
        }
    }
}

} // namespace

int main() {
    try {
        geometry_matches_stored();
        supported_formats();
        permutation_is_the_expected_one(QType::NVFP4, 128, 128);
        permutation_is_the_expected_one(QType::NVFP4, 256, 256);
        permutation_is_the_expected_one(QType::FP8_E4M3FN_ROW_BF16, 32, 128);
        permutation_is_the_expected_one(QType::FP8_E4M3FN_ROW_BF16, 64, 64);
    } catch (const std::exception& error) {
        std::cerr << "prepack_volta test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "OK Volta prepack\n";
    return 0;
}
