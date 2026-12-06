#include "artifact/formats.h"
#include "core/weight_view.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace ninfer;
    const auto format = artifact::parse_format("ptq1_g128_fp16");
    if (format != QType::PTQ1_G128_FP16 || artifact::format_name(format) != "ptq1_g128_fp16") return 1;
    const auto gguf = artifact::parse_format("gguf_ptq1_0");
    const auto t5 = artifact::parse_format("t5_g128_fp16");
    const auto nvfp4 = artifact::parse_format("gguf_nvfp4");
    if (artifact::format_name(gguf) != "gguf_ptq1_0" || !is_gguf(gguf) || is_ternary(gguf) ||
        artifact::format_name(nvfp4) != "gguf_nvfp4" || !is_gguf(nvfp4) || is_ternary(nvfp4) ||
        artifact::format_name(t5) != "t5_g128_fp16" || is_gguf(t5) || !is_ternary(t5) ||
        is_gguf(format) || !is_ternary(format)) return 1;

    const std::array<std::uint64_t, 2> block_shape{2, 128};
    const auto gguf_geometry = weight_geometry(gguf, QuantLayout::GgufBlocks, block_shape);
    const auto t5_geometry = weight_geometry(t5, QuantLayout::RowSplit, block_shape);
    if (gguf_geometry.code_bytes_per_row != 28 || gguf_geometry.scale_bytes_per_row != 0 ||
        t5_geometry.code_bytes_per_row != 26 || t5_geometry.scale_bytes_per_row != 2) return 1;

    const auto geometry = weight_geometry(format, QuantLayout::RowSplit,
                                          std::array<std::uint64_t, 2>{7, 5120});
    // Three independently aligned planes: 6720 base bytes, 560 tail bytes and 560 scale bytes.
    if (geometry.code_bytes != 6720 || geometry.high_offset != 6912 || geometry.high_bytes != 560 ||
        geometry.scale_offset != 7680 || geometry.bytes != 8240) return 1;
    std::vector<std::byte> payload(geometry.bytes);
    const WeightParent parent{geometry, payload.data()};
    const WeightView rows{{2, 5120}, {{&parent, 3 * 5120, 5 * 5120}}};
    const Weight weight = native_weight(rows);
    if (weight.n != 2 || weight.k != 5120 || weight.group != 128 ||
        weight.qdata != payload.data() + 3 * 960 ||
        weight.qhigh != payload.data() + 6912 + 3 * 80 ||
        weight.scales != payload.data() + 7680 + 3 * 80 || weight.high_plane_bytes != 560) return 1;
    for (auto layout : {QuantLayout::RowSplit, QuantLayout::RowSplitPanel}) {
        bool rejected = false;
        try {
            (void)weight_geometry(format, layout, std::array<std::uint64_t, 2>{7, 129});
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) return 1;
    }
    bool rejected_panel = false;
    try {
        (void)weight_geometry(format, QuantLayout::RowSplitPanel,
                              std::array<std::uint64_t, 2>{7, 5120});
    } catch (const std::invalid_argument&) { rejected_panel = true; }
    if (!rejected_panel) return 1;
    std::cout << "OK PTQ1 format, geometry and native row binding\n";
    return 0;
}
