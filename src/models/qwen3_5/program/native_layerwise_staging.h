#pragma once

#include "models/qwen3_5/program/native_dflash_features.h"
#include "models/qwen3_5/program/native_query_runner.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::detail {

// Decouple internal layerwise Query projection tiling from large external
// prefill_chunk values (e.g. 2K/4K): ordinary prefill still uses full
// prefill_chunk, while per-layer Query projection caps its tile at 512 tokens
// so pinned staging, GPU Query slabs and activation RAM remain bounded.
inline constexpr std::uint32_t kMaxNativeQueryTileTokens = 512;
inline constexpr std::uint64_t kDefaultLayerwiseTransferHeadroomBytes = 16ULL << 20;

inline std::uint32_t native_query_tile_capacity(std::uint32_t prefill_chunk) noexcept {
    return std::min(prefill_chunk, kMaxNativeQueryTileTokens);
}

inline std::uint32_t native_layerwise_request_query_chunk(std::uint32_t resolved_query_chunk,
                                                          std::uint64_t evaluation_rows) noexcept {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(resolved_query_chunk, evaluation_rows));
}

inline std::uint64_t native_layerwise_checked_add(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b > UINT64_MAX - a) throw std::length_error(what);
    return a + b;
}

inline std::uint64_t native_layerwise_checked_mul(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b && a > UINT64_MAX / b) throw std::length_error(what);
    return a * b;
}

inline std::uint64_t native_layerwise_round_up_mib(std::uint64_t bytes) {
    constexpr std::uint64_t mib = 1ULL << 20;
    const auto rounded = native_layerwise_checked_add(bytes, mib - 1, "layerwise staging MiB rounding overflows");
    return (rounded / mib) * mib;
}

inline std::uint64_t native_layerwise_query_projection_bytes(
    const TextConfig& config, std::uint32_t chunk, bool tensor_parallel, std::uint32_t ranks,
    std::uint32_t rope_axes, bool dflash2) {
    auto bytes = tensor_parallel
        ? native_query_tensor_staging_bytes(config, chunk, ranks, rope_axes)
        : native_query_staging_bytes(config, chunk, rope_axes);
    if (dflash2) {
        const auto extra = native_dflash_feature_staging_bytes(config, chunk);
        bytes = native_layerwise_checked_add(bytes, extra, "native DFlash feature staging overflows");
    }
    return bytes;
}

struct NativeLayerwiseStagingPlan {
    bool automatic = false;
    std::uint64_t staging_bytes = 0;
    std::uint32_t query_chunk = 0;
    std::uint64_t graph_bytes = 0;
    std::uint64_t projection_bytes = 0;
    std::uint64_t min_transfer_bytes = 0;
    std::uint64_t transfer_budget_bytes = 0;
};

inline NativeLayerwiseStagingPlan resolve_native_layerwise_staging(
    const TextConfig& config, std::uint32_t prefill_chunk, bool tensor_parallel, std::uint32_t ranks,
    std::uint32_t rope_axes, bool dflash2, std::uint64_t graph_bytes, std::uint64_t min_transfer_bytes,
    std::uint64_t requested_staging_bytes) {
    if (!config.attention || !prefill_chunk || !ranks || !min_transfer_bytes || requested_staging_bytes == UINT64_MAX)
        throw std::invalid_argument("layerwise staging resolution requires valid geometry and finite bounds");
    const auto nominal_chunk = native_query_tile_capacity(prefill_chunk);
    const auto per_token = native_layerwise_query_projection_bytes(
        config, 1u, tensor_parallel, ranks, rope_axes, dflash2);
    if (!per_token)
        throw std::invalid_argument("layerwise Query projection staging per token must be positive");
    const auto full_projection = native_layerwise_query_projection_bytes(
        config, nominal_chunk, tensor_parallel, ranks, rope_axes, dflash2);
    const auto fixed_floor = native_layerwise_checked_add(
        graph_bytes, min_transfer_bytes, "layerwise fixed staging floor overflows");

    if (requested_staging_bytes == 0) {
        const auto headroom = std::max(kDefaultLayerwiseTransferHeadroomBytes, min_transfer_bytes);
        const auto required = native_layerwise_checked_add(
            native_layerwise_checked_add(graph_bytes, full_projection, "layerwise auto staging sum overflows"),
            headroom, "layerwise auto staging sum overflows");
        const auto resolved = native_layerwise_round_up_mib(required);
        return {true, resolved, nominal_chunk, graph_bytes, full_projection, min_transfer_bytes,
                resolved - graph_bytes - full_projection};
    }

    const auto hard_minimum = native_layerwise_checked_add(
        fixed_floor, per_token, "layerwise minimum staging bound overflows");
    if (requested_staging_bytes < hard_minimum) {
        const auto min_mib = native_layerwise_round_up_mib(hard_minimum) >> 20;
        const auto req_mib = requested_staging_bytes >> 20;
        throw std::invalid_argument(
            "layerwise staging budget (" + std::to_string(req_mib) +
            " MiB) cannot fit graph control, one KV/state transfer page and a Query projection tile; "
            "raise --kvmem-layerwise-staging-mib to at least " + std::to_string(min_mib) + " or use auto");
    }

    const auto available_for_projection = requested_staging_bytes - fixed_floor;
    const auto max_fit = std::min<std::uint64_t>(nominal_chunk, available_for_projection / per_token);
    const auto fitted = static_cast<std::uint32_t>(max_fit >= 64u ? (max_fit / 64u) * 64u : max_fit);
    const auto active_projection = native_layerwise_query_projection_bytes(
        config, fitted, tensor_parallel, ranks, rope_axes, dflash2);
    return {false, requested_staging_bytes, fitted, graph_bytes, active_projection, min_transfer_bytes,
            requested_staging_bytes - graph_bytes - active_projection};
}

struct NativeLayerwiseQueryResourceCheck {
    bool ok = true;
    std::string reason;
};

inline NativeLayerwiseQueryResourceCheck check_native_layerwise_query_resources(
    const TextConfig& config, std::uint32_t resolved_query_chunk, std::uint64_t evaluation_rows,
    bool tensor_parallel, std::uint32_t ranks, std::uint32_t attention_ranks, bool has_media,
    bool retain_for_mtp, bool dflash2, std::uint32_t dflash_taps, std::uint64_t graph_bytes,
    std::uint64_t min_transfer_bytes, std::uint64_t staging_bytes, std::uint64_t activation_ram_bytes,
    std::uint64_t activation_disk_bytes, bool has_disk_directory) {
    if (!evaluation_rows) return {true, {}};
    if (!config.attention || !resolved_query_chunk || !ranks)
        return {false, "native Query resource check lacks valid model geometry"};
    const auto rope_axes = has_media ? 3u : 1u;
    const auto chunk = native_layerwise_request_query_chunk(resolved_query_chunk, evaluation_rows);
    try {
        const auto projection_staging = native_layerwise_query_projection_bytes(
            config, chunk, tensor_parallel, ranks, rope_axes, dflash2);
        if (graph_bytes >= staging_bytes)
            return {false, "native graph control staging exhausts explicit transfer resources"};
        const auto transfer_budget = staging_bytes - graph_bytes;
        if (projection_staging >= transfer_budget ||
            transfer_budget - projection_staging < min_transfer_bytes)
            return {false, "native Query projection leaves insufficient KV/state transfer staging space"};

        auto host_bytes = activation_ram_bytes;
        auto disk_bytes = activation_disk_bytes;
        const auto h = std::uint64_t(config.hidden_size);
        const auto q = std::uint64_t(config.attention->query_width());
        const auto k = std::uint64_t(config.attention->key_width());
        const auto residual_row = native_layerwise_checked_mul(h, 2, "residual row overflows");

        if (dflash2) {
            const auto dflash_pin = native_dflash_feature_staging_bytes(config, chunk);
            const auto dflash_runner_pin = native_query_staging_bytes(config, chunk);
            if (dflash_pin > host_bytes || dflash_runner_pin > host_bytes - dflash_pin)
                return {false, "DFlash whole-Query staging exceeds activation RAM"};
            const auto dflash_payload = native_layerwise_checked_mul(
                native_layerwise_checked_mul(evaluation_rows, residual_row, "DFlash payload overflows"),
                dflash_taps, "DFlash payload overflows");
            const bool use_ram = dflash_payload <= host_bytes - dflash_pin - dflash_runner_pin;
            if (!use_ram && (dflash_payload > disk_bytes || !has_disk_directory))
                return {false, "DFlash whole-Query feature payload exceeds configured activation RAM/SSD"};
            host_bytes -= dflash_pin + (use_ram ? dflash_payload : 0);
            if (!use_ram) disk_bytes -= dflash_payload;
        }

        const auto runner_pin = tensor_parallel
            ? native_query_tensor_staging_bytes(config, chunk, ranks, rope_axes)
            : native_query_staging_bytes(config, chunk, rope_axes);
        if (host_bytes < runner_pin)
            return {false, "native Query activation RAM cannot admit its bounded transfer staging"};
        const auto ram_tapes = host_bytes - runner_pin;

        const auto active_ranks = tensor_parallel ? std::uint64_t(std::max<std::uint32_t>(1u, attention_ranks)) : 1ULL;
        const auto per_rank_ctrl = native_layerwise_checked_add(residual_row, 4ULL + 4ULL * rope_axes, "projection row overflows");
        const auto projection_rows = native_layerwise_checked_add(
            native_layerwise_checked_add(
                native_layerwise_checked_mul(4, q, "projection row overflows"),
                native_layerwise_checked_mul(8, k, "projection row overflows"),
                "projection row overflows"),
            native_layerwise_checked_mul(active_ranks, per_rank_ctrl, "projection row overflows"),
            "projection row overflows");
        const auto residual_tapes = (has_media && retain_for_mtp) ? 3ULL : 2ULL;
        const auto tape_peak = native_layerwise_checked_mul(
            evaluation_rows,
            native_layerwise_checked_add(
                native_layerwise_checked_mul(residual_row, residual_tapes, "tape peak overflows"),
                projection_rows, "tape peak overflows"),
            "tape peak overflows");
        if (tape_peak > ram_tapes && (tape_peak > disk_bytes || !has_disk_directory))
            return {false, "native Query activation peak exceeds configured RAM/SSD resources"};
        return {true, {}};
    } catch (const std::exception& error) {
        return {false, error.what()};
    }
}

} // namespace ninfer::models::qwen3_5::detail
