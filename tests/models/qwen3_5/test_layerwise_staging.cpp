#include "models/qwen3_5/program/native_layerwise_staging.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace ninfer::models::qwen3_5;
using namespace ninfer::models::qwen3_5::detail;

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

TextConfig bonsai27b_geometry() {
    TextConfig config;
    config.hidden_size = 5120;
    config.attention.emplace();
    config.attention->num_attention_heads = 24;
    config.attention->num_key_value_heads = 4;
    config.attention->head_dim = 256;
    return config;
}

void test_auto_and_manual_staging_resolution() {
    constexpr std::uint64_t kMiB = 1ULL << 20;
    const auto config = bonsai27b_geometry();
    constexpr std::uint64_t kGraph = 136;
    constexpr std::uint64_t kMinTransfer = 64ULL << 10;

    // Auto mode at prefill=256 (media, axes=3): 256 * 43024 = 11,014,144 B (~10.50 MiB)
    // + 16 MiB headroom + 136 B => 27 MiB.
    const auto auto_256 = resolve_native_layerwise_staging(
        config, 256, false, 1, 3, false, kGraph, kMinTransfer, 0);
    check(auto_256.automatic, "auto_256 must report automatic mode");
    check(auto_256.query_chunk == 256, "auto_256 must preserve 256-token Query tile");
    check(auto_256.staging_bytes == 27 * kMiB, "auto_256 staging must round up to 27 MiB");
    check(auto_256.transfer_budget_bytes >= 16 * kMiB, "auto_256 must keep >=16 MiB transfer headroom");

    // Auto mode at prefill=512 (media, axes=3): 512 * 43024 = 22,028,288 B (~21.01 MiB)
    // + 16 MiB headroom + 136 B => 38 MiB.
    const auto auto_512 = resolve_native_layerwise_staging(
        config, 512, false, 1, 3, false, kGraph, kMinTransfer, 0);
    check(auto_512.automatic, "auto_512 must report automatic mode");
    check(auto_512.query_chunk == 512, "auto_512 must keep 512-token Query tile");
    check(auto_512.projection_bytes == 512ULL * 43024ULL, "auto_512 projection bytes mismatch");
    check(auto_512.staging_bytes == 38 * kMiB, "auto_512 staging must round up to 38 MiB");
    check(auto_512.transfer_budget_bytes >= 16 * kMiB, "auto_512 must keep >=16 MiB transfer headroom");

    // Auto mode at prefill=4096 decouples Query tile to 512 rather than exploding to ~185 MiB.
    const auto auto_4096 = resolve_native_layerwise_staging(
        config, 4096, false, 1, 3, false, kGraph, kMinTransfer, 0);
    check(auto_4096.automatic, "auto_4096 must report automatic mode");
    check(auto_4096.query_chunk == kMaxNativeQueryTileTokens, "auto_4096 must cap Query tile at 512");
    check(auto_4096.staging_bytes == auto_512.staging_bytes, "auto_4096 staging must match 512-tile bound");

    // Manual 16 MiB at prefill=512 or 4096 shrinks Query tile safely instead of failing at request time.
    for (const std::uint32_t prefill : {512u, 4096u}) {
        const auto manual_16 = resolve_native_layerwise_staging(
            config, prefill, false, 1, 3, false, kGraph, kMinTransfer, 16 * kMiB);
        check(!manual_16.automatic, "manual 16 MiB must report manual mode");
        check(manual_16.staging_bytes == 16 * kMiB, "manual 16 MiB must honor explicit byte cap");
        check(manual_16.query_chunk == 384, "manual 16 MiB (64 KiB floor) on Bonsai 27B must shrink tile to 384");
        check(manual_16.projection_bytes == 384ULL * 43024ULL, "manual 16 MiB projection size mismatch");
        check(manual_16.transfer_budget_bytes >= kMinTransfer, "manual 16 MiB must preserve min transfer floor");
        const auto manual_16_big_floor = resolve_native_layerwise_staging(
            config, prefill, false, 1, 3, false, kGraph, 2 * kMiB, 16 * kMiB);
        check(manual_16_big_floor.query_chunk == 320, "manual 16 MiB (2 MiB floor) must shrink tile to 320");
        check(manual_16_big_floor.transfer_budget_bytes >= 2 * kMiB, "manual 16 MiB must preserve 2 MiB floor");
    }

    // Manual cap smaller than 64 tokens still fits the exact feasible sub-64 tile.
    const auto tiny_budget = kGraph + kMinTransfer + 20ULL * 43024ULL;
    const auto manual_sub64 = resolve_native_layerwise_staging(
        config, 512, false, 1, 3, false, kGraph, kMinTransfer, tiny_budget);
    check(manual_sub64.query_chunk == 20, "sub-64 manual cap must fit exact 20-token tile");
    check(manual_sub64.transfer_budget_bytes == kMinTransfer, "sub-64 manual cap must preserve floor");

    // Impossibly small manual cap fails fast at startup with an actionable MiB message.
    bool rejected = false;
    try {
        (void)resolve_native_layerwise_staging(
            config, 512, false, 1, 3, false, kGraph, 2 * kMiB, 1 * kMiB);
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        rejected = text.find("at least 3") != std::string::npos &&
                   text.find("or use auto") != std::string::npos;
    }
    check(rejected, "impossibly small manual staging must throw actionable invalid_argument");

    // Auto mode with DFlash2 includes feature staging (512 * 10244 = 5,244,928 B -> 43 MiB).
    const auto auto_dflash = resolve_native_layerwise_staging(
        config, 4096, false, 1, 3, true, kGraph, kMinTransfer, 0);
    check(auto_dflash.query_chunk == 512, "DFlash2 auto must cap tile at 512");
    check(auto_dflash.projection_bytes == 512ULL * (43024ULL + 10244ULL), "DFlash2 projection bytes mismatch");
    check(auto_dflash.staging_bytes == 43 * kMiB, "DFlash2 auto staging must round up to 43 MiB");

    // Auto mode with TP=2 uses tensor staging bytes and keeps >=16 MiB headroom.
    const auto auto_tp2 = resolve_native_layerwise_staging(
        config, 4096, true, 2, 3, false, 272, kMinTransfer, 0);
    check(auto_tp2.query_chunk == 512, "TP=2 auto must cap tile at 512");
    check(auto_tp2.projection_bytes == native_query_tensor_staging_bytes(config, 512, 2, 3),
          "TP=2 auto projection bytes mismatch");
    check(auto_tp2.transfer_budget_bytes >= 16 * kMiB, "TP=2 auto must preserve 16 MiB transfer headroom");

    // Large min_transfer_bytes (>16 MiB) dominates headroom in auto mode.
    const auto auto_large_floor = resolve_native_layerwise_staging(
        config, 512, false, 1, 1, false, kGraph, 24 * kMiB, 0);
    check(auto_large_floor.transfer_budget_bytes >= 24 * kMiB,
          "auto mode must respect transfer floors larger than 16 MiB");
}

void test_waiting_query_resource_precheck() {
    constexpr std::uint64_t kMiB = 1ULL << 20;
    const auto config = bonsai27b_geometry();
    constexpr std::uint64_t kGraph = 136;
    constexpr std::uint64_t kMinTransfer = 64ULL << 10;

    // Zero evaluation rows always passes.
    const auto empty = check_native_layerwise_query_resources(
        config, 512, 0, false, 1, 1, true, true, false, 0, kGraph, kMinTransfer, 16 * kMiB, 16 * kMiB, 0, false);
    check(empty.ok, "zero evaluation rows must pass precheck");

    // Auto staging (38 MiB) + 256 MiB activation RAM admits a 1984-token multimodal MTP Query.
    const auto ok_mm = check_native_layerwise_query_resources(
        config, 512, 1984, false, 1, 1, true, true, false, 0, kGraph, kMinTransfer, 38 * kMiB, 256 * kMiB, 0, false);
    check(ok_mm.ok, "Bonsai 27B 1984-token multimodal MTP Query should fit in 38 MiB staging + 256 MiB RAM");

    // Insufficient activation RAM without SSD rejects cleanly (for Waiting fault isolation).
    const auto low_ram = check_native_layerwise_query_resources(
        config, 512, 1984, false, 1, 1, true, true, false, 0, kGraph, kMinTransfer, 38 * kMiB, 64 * kMiB, 0, false);
    check(!low_ram.ok && !low_ram.reason.empty(), "insufficient activation RAM without SSD must be rejected");

    // Same low RAM passes when activation SSD has enough quota and a disk directory exists.
    const auto ssd_spill = check_native_layerwise_query_resources(
        config, 512, 1984, false, 1, 1, true, true, false, 0, kGraph, kMinTransfer, 38 * kMiB, 64 * kMiB, 256 * kMiB, true);
    check(ssd_spill.ok, "activation SSD spill with disk directory must be admitted");

    // Without a disk directory, SSD quota cannot rescue low RAM.
    const auto ssd_no_dir = check_native_layerwise_query_resources(
        config, 512, 1984, false, 1, 1, true, true, false, 0, kGraph, kMinTransfer, 38 * kMiB, 64 * kMiB, 256 * kMiB, false);
    check(!ssd_no_dir.ok, "activation SSD spill without disk directory must be rejected");

    // RAM smaller than pinned runner staging cannot be rescued by SSD.
    const auto too_small_pin_ram = check_native_layerwise_query_resources(
        config, 512, 1984, false, 1, 1, true, true, false, 0, kGraph, kMinTransfer, 38 * kMiB, 16 * kMiB, 1024 * kMiB, true);
    check(!too_small_pin_ram.ok, "RAM smaller than pinned Query staging must be rejected even with SSD");

    // Misconfigured unshrunk 512-tile with 16 MiB staging is rejected in Waiting before activation.
    const auto bad_staging = check_native_layerwise_query_resources(
        config, 512, 512, false, 1, 1, true, false, false, 0, kGraph, kMinTransfer, 16 * kMiB, 256 * kMiB, 0, false);
    check(!bad_staging.ok, "512-tile exceeding 16 MiB staging must be rejected in precheck");

    // Manual 16 MiB with shrunk 320-tile passes precheck cleanly.
    const auto shrunk_ok = check_native_layerwise_query_resources(
        config, 320, 1984, false, 1, 1, true, true, false, 0, kGraph, kMinTransfer, 16 * kMiB, 256 * kMiB, 0, false);
    check(shrunk_ok.ok, "manual 16 MiB with shrunk 320-tile must pass precheck");

    // DFlash2 with 5 taps: fits in 256 MiB RAM for 1024 rows (~50 MiB features + ~86 MiB tapes + ~27 MiB pin).
    const auto dflash_ok = check_native_layerwise_query_resources(
        config, 512, 1024, false, 1, 1, false, false, true, 5, kGraph, kMinTransfer, 43 * kMiB, 256 * kMiB, 0, false);
    check(dflash_ok.ok, "DFlash2 1024-row Query should fit in 43 MiB staging + 256 MiB RAM");

    // DFlash2 with tiny RAM (20 MiB < dflash_pin + runner_pin) must reject even with SSD.
    const auto dflash_pin_fail = check_native_layerwise_query_resources(
        config, 512, 1024, false, 1, 1, false, false, true, 5, kGraph, kMinTransfer, 43 * kMiB, 20 * kMiB, 1024 * kMiB, true);
    check(!dflash_pin_fail.ok, "DFlash2 RAM below pinned staging must reject");

    // TP=2 check: admits 1024 rows with auto TP=2 staging and 256 MiB RAM.
    const auto auto_tp2 = resolve_native_layerwise_staging(
        config, 4096, true, 2, 3, false, 272, kMinTransfer, 0);
    const auto tp2_ok = check_native_layerwise_query_resources(
        config, auto_tp2.query_chunk, 1024, true, 2, 2, true, false, false, 0, 272, kMinTransfer,
        auto_tp2.staging_bytes, 256 * kMiB, 0, false);
    check(tp2_ok.ok, "TP=2 1024-row multimodal Query should pass precheck");
}

} // namespace

int main() {
    try {
        test_auto_and_manual_staging_resolution();
        test_waiting_query_resource_precheck();
        std::cout << "ninfer_layerwise_staging_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ninfer_layerwise_staging_test: FAIL: " << error.what() << '\n';
        return 1;
    }
}
