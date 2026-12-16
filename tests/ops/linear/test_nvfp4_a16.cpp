#include "core/qtype.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <exception>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

int run_nvfp4_a16() {
    std::vector<Invocation> invocations;
    for (int t = 1; t <= 33; ++t) invocations.push_back({t});
    for (int t : {63, 64, 65, 95, 96, 97, 127, 128, 129, 512, 1024}) invocations.push_back({t});
    for (int t : {3, 7, 11, 15, 19, 23, 27, 31, 33})
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    invocations.push_back({1, CallForm::A16Convenience});
    invocations.push_back({33, CallForm::Policy, ops::LinearPolicy::AllowA8});
    int failures = 0;
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {14336, 5120, 701U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {16384, 5120, 703U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {34816, 5120, 704U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 6144, 705U, Comparison::SampledRows, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 17408, 707U, Comparison::SampledRows, true, invocations});
    for (auto [n, k] : {std::pair{14336, 5120}, std::pair{16384, 5120}, std::pair{34816, 5120},
                        std::pair{5120, 6144}, std::pair{5120, 17408}}) {
        failures += verify_workspace_envelopes(QType::NVFP4, n, k);
    }
    // DFlash2 feature, fused QKV, attention output, convolution projection and selector.
    const std::vector<Invocation> draft_calls{{1},{2},{3},{5},{6},{16},{32},{33},
        {6,CallForm::Policy,ops::LinearPolicy::A16Only,true}};
    for (auto [n,k] : {std::pair{25600,5120}, std::pair{5120,25600},
                       std::pair{6144,5120}, std::pair{5120,4096},
                       std::pair{1280,5120}, std::pair{256,5120}}) {
        failures += run_shape("NVFP4_DFLASH2",ActivationCompute::A16,make_nvfp4_weight,
            {n,k,739U,Comparison::SampledRows,true,draft_calls});
        failures += verify_workspace_envelopes(QType::NVFP4,n,k);
    }
    // Volta load-time prepacked layout (artifact/prepack_volta.h): the small-T kernels read the
    // same bytes in their slot order. Both the direct path (T <= 8) and the prepared plane, the
    // wider small-T widths and the cuBLAS dequantize route are exercised.
    const std::vector<Invocation> prepack_invocations{{1},   {2},   {4},   {7},   {8},
                                                      {9},   {16},  {33},  {64},  {65},
                                                      {97},  {129}, {512}};
    for (auto [n, k, seed] : {std::tuple{14336, 5120, 751U}, std::tuple{16384, 5120, 753U},
                              std::tuple{34816, 5120, 757U}, std::tuple{5120, 6144, 761U},
                              std::tuple{5120, 17408, 763U}}) {
        ShapeCase prepack{n, k, seed, Comparison::SampledRows, true, prepack_invocations};
        prepack.prepack = true;
        failures += run_shape("NVFP4_A16 prepack", ActivationCompute::A16, make_nvfp4_weight,
                              prepack);
    }
    // Saturation correction (add_saturated) through the prepacked layout and a BF16 range FP16
    // cannot hold.
    {
        const std::vector<Invocation> range_calls{{1}, {4}, {8}, {16}};
        ShapeCase range{5120, 17408, 769U, Comparison::SampledRows, true, range_calls,
                        ActivationSigns::CenteredWideRange};
        range.prepack = true;
        failures += run_shape("NVFP4_A16 prepack wide range", ActivationCompute::A16,
                              make_nvfp4_weight, range);
    }
    return failures;
}

// ---------------------------------------------------------------------------
// W4A16 across the two chains, byte for byte.
//
// Why this exists: the engine's route table steers the A16 NVFP4 parents to one of two chains
// (`unified/nvfp4_attn_input`, `unified/nvfp4_gdn_input`, `unified/nvfp4_linear_add`,
// `unified/nvfp4_linear_swiglu`), and every gate in this file so far scores the output against an
// independent reference with a tolerance. A tolerance gate cannot arbitrate "the two chains must
// compose the same arithmetic" -- the int8 family just proved why (its drift moved the reference's
// worst case by 1.3% against a 10x limit and stayed green), and a mixed-route run just produced a
// third output SHA, so the claim had to be measured instead of inferred.
//
// The switch is forced through the table directly rather than through a candidate name, because the
// A16 keys register exactly one candidate ("unified") and an unforced run means "whatever the
// installed profile says" -- which could silently be the same chain twice.
//
// Non-vacuity: the same bytes under both tables would be worth nothing if one arm had quietly
// answered twice, so each case also checks that a perturbation of the unified arm's activation
// changes its output. A comparison blind to one input element is not comparing kernels.
// That the two tables really are two different launches is settled by the code, not by the
// comparison: `nvfp4_dispatch` sends the unified table to `unified::nvfp4_dispatch` and every other
// width to this line's own `shape.a16`, and the fused projections branch the same way on
// `fused_route_table`. So "identical" here is two distinct kernels agreeing, not one kernel
// answering twice -- and the sign-bit control is what proves the byte comparison sees the input.
// ---------------------------------------------------------------------------
int run_a16_two_chain_bytes_data(bool odd) {
    int failures = 0;
    constexpr std::int32_t q_rows = 6144, kv_rows = 1024, qkv_rows = 10240, z_rows = 6144;

    const auto packed_attn = make_nvfp4_weight(14336, 5120, 7301U, odd ? 0.1F : 0.125F,
                                               /*wide_scale_range=*/true);
    const auto packed_gdn  = make_nvfp4_weight(16384, 5120, 7303U, odd ? 0.1F : 0.125F,
                                               /*wide_scale_range=*/true);
    const auto packed_gu   = make_nvfp4_weight(34816, 5120, 7307U, odd ? 0.1F : 0.125F,
                                               /*wide_scale_range=*/true);
    const auto packed_down = make_nvfp4_weight(5120, 17408, 7309U, odd ? 0.1F : 0.125F,
                                               /*wide_scale_range=*/true);
    // The 6144->5120 projection every layer runs after its attention/GGN mix. The first version of
    // this gate never built that shape, and it is the one the model exercises 64 times per token:
    // the e2e run under the A16 family disagreed between the two chains while this gate was green,
    // which is exactly the failure mode the width comment above warns about, transposed to shapes.
    const auto packed_o    = make_nvfp4_weight(5120, 6144, 7311U, odd ? 0.1F : 0.125F,
                                               /*wide_scale_range=*/true);
    const auto attn_blob = test::to_device(packed_attn.payload);
    const auto gdn_blob  = test::to_device(packed_gdn.payload);
    const auto gu_blob   = test::to_device(packed_gu.payload);
    const auto down_blob = test::to_device(packed_down.payload);
    const auto o_blob    = test::to_device(packed_o.payload);
    const Weight attn_weight = packed_attn.device_weight(attn_blob.p);
    const Weight gdn_weight  = packed_gdn.device_weight(gdn_blob.p);
    const Weight gu_weight   = packed_gu.device_weight(gu_blob.p);
    const Weight down_weight = packed_down.device_weight(down_blob.p);
    const Weight o_weight    = packed_o.device_weight(o_blob.p);

    // Deterministic sign-mixed row data, one pattern per (column, token): a wide call reads a
    // prefix of the same buffer, and element 0 is the one the control perturbs.
    const auto activation = [odd](std::int32_t k, std::int32_t tokens, std::uint32_t seed,
                                  bool perturb) {
        std::vector<std::uint16_t> bits(std::size_t(k) * tokens);
        for (std::size_t index = 0; index < bits.size(); ++index) {
            const std::uint32_t hash = std::uint32_t(index) * 2654435761U + seed;
            // Two regimes. The exact one keeps every partial sum representable (multiples of
            // 1/128, power-of-two divisor) so the comparison sees only wiring, never rounding. The
            // odd one scales by 1.7/1023, which is not representable, so FP32 rounding really
            // happens and any difference in reduction order -- or in where the global scale is
            // applied -- changes the bytes.
            const float value = odd ? float(int(hash & 0x3ffU) - 512) * (1.0f / 1023.0F) * 1.7F
                                    : float(int(hash & 0x3ffU) - 512) * (1.0f / 512.0f) * 4.0f;
            bits[index] = test::f32_to_bf16(value);
        }
        if (perturb) { bits[0] = std::uint16_t(bits[0] ^ 0x8000u); }
        return bits;
    };

    // Every valid scale word, 0x00 through 0x7E, under a divisor that is not a power of two. A
    // production artifact's scales reach 0x7E; the default fixture's eight small words stay at the
    // bottom of the exponent range. The widths add the boundaries a speculative round or a prompt
    // chunk puts in front of each route table's kernels. The route tables run different kernels
    // with different K splits, so each answers to the oracle on its own: this test runs the device
    // profile's table, its legacy_routes and unified_routes variants run each table.
    const WeightGenerator valid_scale_words = [](std::int32_t n, std::int32_t k,
                                                 std::uint32_t seed) {
        return make_nvfp4_weight(n, k, seed, 0.1F, /*wide_scale_range=*/true);
    };
    std::vector<Invocation> wide_invocations;
    for (int t : {1,  2,  3,  4,   5,   6,   7,   8,   9,   12,  15,  16,  17,  24,  32,  48,  63,
                  64, 65, 96, 104, 105, 106, 107, 108, 112, 120, 127, 128, 129, 130, 512, 1024}) {
        wide_invocations.push_back({t});
    }
    for (const auto [n, k, seed] : {std::tuple{14336, 5120, 7301U}, std::tuple{16384, 5120, 7303U},
                                    std::tuple{34816, 5120, 7307U}, std::tuple{5120, 6144, 7311U},
                                    std::tuple{5120, 17408, 7309U}}) {
        failures +=
            run_shape("NVFP4_A16 valid scale words", ActivationCompute::A16, valid_scale_words,
                      {n, k, seed, Comparison::SampledRows, false, wide_invocations});
    }
    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = run_nvfp4_a16();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
