// qsa_indexer_append/select against an FP64 oracle of Qwen3.8-Flash-Next's block indexer: a
// sequence long enough for the selection to bind (650 blocks), fed as a prefill chunk that starts
// mid-block, decode steps across block boundaries and a verify-width chunk; the pooled keys
// pointwise and every selection as a set, up to near-ties of the 512th score. The decode steps
// replay one captured CUDA graph, the position advancing only in the device word the ops read.
#include "core/arena.h"
#include "core/device_launch.h"
#include "ninfer/ops/qsa_indexer.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDim = 128, kHeads = 4, kProjection = 640, kTop = 512;
constexpr float kEps = 1e-6f;

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

// YaRN over a native window (factor above one), as Hugging Face's `yarn` rope type gives it with
// beta_fast 32 and beta_slow 1; factor one leaves the rotation unscaled.
struct Yarn {
    double factor = 1.0;
    double native = 0.0;
    [[nodiscard]] ops::RopeYarn op() const {
        return {static_cast<float>(factor), static_cast<std::uint32_t>(native)};
    }
};

// Pair i's frequency of 64 rotated dims at theta 1e7, rounded to FP32 as the contract states.
float pair_frequency(int i, const Yarn& yarn) {
    if (!(yarn.factor > 1.0)) return static_cast<float>(std::exp(-(2.0 * i / 64.0) * std::log(1e7)));
    constexpr double kPi = 3.14159265358979323846;
    const auto correction = [&](double rotations) {
        return 64.0 * std::log(yarn.native / (rotations * 2.0 * kPi)) / (2.0 * std::log(1e7));
    };
    const double lo = std::max(std::floor(correction(32.0)), 0.0);
    double hi       = std::min(std::ceil(correction(1.0)), 63.0);
    if (hi == lo) hi += 0.001;
    const double ramp = std::clamp((i - lo) / (hi - lo), 0.0, 1.0);
    return static_cast<float>(std::pow(1e7, -2.0 * i / 64.0) * ((1.0 - ramp) + ramp / yarn.factor));
}

std::vector<double> norm_rope(std::vector<double> x, const std::vector<float>& w, int position,
                              const Yarn& yarn, bool unit_offset) {
    double sum = 0;
    for (double v : x) sum += v * v;
    const double scale = 1.0 / std::sqrt(sum / kDim + double(kEps));
    for (int d = 0; d < kDim; ++d) x[d] = x[d] * scale * ((unit_offset ? 1.0 : 0.0) + w[d]);
    const double attention = yarn.factor > 1.0 ? 0.1 * std::log(yarn.factor) + 1.0 : 1.0;
    for (int i = 0; i < 32; ++i) {
        const float frequency = pair_frequency(i, yarn);
        const float angle     = static_cast<float>(position) * frequency;
        const double c = std::cos(double(angle)) * attention, s = std::sin(double(angle)) * attention;
        const double x1 = x[i], x2 = x[i + 32];
        x[i]      = x1 * c - x2 * s;
        x[i + 32] = x2 * c + x1 * s;
    }
    return x;
}

struct Sequence {
    int length;
    std::vector<float> projection; // [length][640]
    std::vector<float> query_norm, key_norm;
    bool unit_offset = true;
};

std::vector<double> pooled_oracle(const Sequence& seq, int block, const Yarn& yarn) {
    std::vector<double> mean(kDim, 0.0);
    for (int i = 0; i < 4; ++i) {
        for (int d = 0; d < kDim; ++d) {
            mean[d] += seq.projection[static_cast<std::size_t>(block * 4 + i) * kProjection + kHeads * kDim + d];
        }
    }
    for (double& v : mean) v /= 4.0;
    return norm_rope(mean, seq.key_norm, block * 4, yarn, seq.unit_offset);
}

int check_selection(const std::string& label, const Sequence& seq, const std::vector<std::vector<double>>& pooled,
                    int position, const int* got, int got_count, const Yarn& yarn, int column = -1) {
    const int blocks = std::min((position + 1) / 4, static_cast<int>(pooled.size()));
    std::vector<int> expected;
    std::vector<double> score(blocks);
    if (blocks <= kTop) {
        expected.resize(blocks);
        std::iota(expected.begin(), expected.end(), 0);
    } else {
        std::vector<std::vector<double>> q(kHeads);
        for (int h = 0; h < kHeads; ++h) {
            std::vector<double> raw(kDim);
            for (int d = 0; d < kDim; ++d) raw[d] = seq.projection[
                static_cast<std::size_t>(column < 0 ? position : column) * kProjection + h * kDim + d];
            q[h] = norm_rope(raw, seq.query_norm, position, yarn, seq.unit_offset);
        }
        for (int b = 0; b < blocks; ++b) {
            double s = 0;
            for (int h = 0; h < kHeads; ++h) {
                double dot = 0;
                for (int d = 0; d < kDim; ++d) dot += q[h][d] * pooled[b][d];
                s += std::max(dot, 0.0);
            }
            score[b] = s;
        }
        std::vector<int> order(blocks);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
        expected.assign(order.begin(), order.begin() + kTop);
        std::sort(expected.begin(), expected.end());
    }
    if (got_count != static_cast<int>(expected.size())) {
        std::cerr << label << ": selected " << got_count << " blocks, expected " << expected.size() << '\n';
        return 1;
    }
    std::vector<int> actual(got, got + got_count);
    if (!std::is_sorted(actual.begin(), actual.end()) ||
        std::adjacent_find(actual.begin(), actual.end()) != actual.end() ||
        (!actual.empty() && (actual.front() < 0 || actual.back() >= blocks))) {
        std::cerr << label << ": selection not in increasing block order\n";
        return 1;
    }
    if (actual == expected) return 0;
    // Only blocks tied with the 512th score within 1e-5 relative may differ.
    std::vector<double> sorted(score);
    std::sort(sorted.begin(), sorted.end(), std::greater<>());
    const double edge = sorted[kTop - 1];
    std::set<int> a(actual.begin(), actual.end()), e(expected.begin(), expected.end());
    for (int b = 0; b < blocks; ++b) {
        if (a.count(b) != e.count(b) && std::abs(score[b] - edge) > 1e-5 * std::abs(edge)) {
            std::cerr << label << ": block " << b << " (score " << score[b] << ", 512th " << edge
                      << ") selected=" << a.count(b) << " expected=" << e.count(b) << '\n';
            return 1;
        }
    }
    return 0;
}

int run(std::uint32_t seed, const Yarn& yarn = {}, bool fp32_norm = false) {
    Sequence seq{2600, std::vector<float>(static_cast<std::size_t>(2600) * kProjection), std::vector<float>(kDim), std::vector<float>(kDim)};
    fill_uniform(seq.projection, seed, -2.0f, 2.0f);
    fill_uniform(seq.query_norm, seed + 1, -0.5f, 0.5f);
    fill_uniform(seq.key_norm, seed + 2, -0.5f, 0.5f);
    round_to_bf16(seq.projection);
    seq.unit_offset = !fp32_norm;
    if (fp32_norm) {
        for (auto* v : {&seq.query_norm, &seq.key_norm})
            for (auto& value : *v) value += 1.0f;
    } else {
        round_to_bf16(seq.query_norm);
        round_to_bf16(seq.key_norm);
    }
    std::vector<std::vector<double>> pooled(seq.length / 4);
    for (int b = 0; b < seq.length / 4; ++b) pooled[b] = pooled_oracle(seq, b, yarn);

    const int capacity = 700;
    GuardedDeviceBuffer d_projection(seq.projection.size() * 2), d_qn(kDim * (fp32_norm ? 4 : 2)),
        d_kn(kDim * (fp32_norm ? 4 : 2)), d_pooled(static_cast<std::size_t>(capacity) * kDim * 4),
        d_tail(3 * kDim * 4), d_selected(kProjection * 2 + static_cast<std::size_t>(kTop) * 64 * 4),
        d_counts(64 * 4);
    const auto bits = encode_bf16(seq.projection);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    const auto qn = encode_bf16(seq.query_norm), kn = encode_bf16(seq.key_norm);
    d_qn.copy_from_host(fp32_norm ? static_cast<const void*>(seq.query_norm.data()) : qn.data(),
                        d_qn.bytes());
    d_kn.copy_from_host(fp32_norm ? static_cast<const void*>(seq.key_norm.data()) : kn.data(),
                        d_kn.bytes());
    CUDA_CHECK(cudaMemset(d_pooled.data(), 0, d_pooled.bytes()));
    CUDA_CHECK(cudaMemset(d_tail.data(), 0, d_tail.bytes()));
    const auto dtype = fp32_norm ? DType::FP32 : DType::BF16;
    Tensor t_qn(d_qn.data(), dtype, {kDim}), t_kn(d_kn.data(), dtype, {kDim});
    Tensor t_pooled(d_pooled.data(), DType::FP32, {kDim, capacity});
    Tensor t_tail(d_tail.data(), DType::FP32, {kDim, 3});
    GuardedDeviceBuffer d_first(4);
    const Tensor t_first(d_first.data(), DType::I32, {1});
    const ops::QsaIndexerWeights weights{&t_qn, &t_kn, seq.unit_offset};
    WorkspaceArena workspace(ops::qsa_indexer_select_workspace_bytes(64, capacity));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraphExec_t decode = nullptr;

    int failures = 0;
    // Chunks: a prefill that ends mid-block, decode steps across block edges, a verify width, the
    // rest as chunks that start and end mid-block.
    std::vector<int> chunks{2050, 1, 1, 1, 1, 1, 9, 37, 64, 64, 64, 64, 64, 64, 64, 64, 2};
    int begin = 0;
    for (const int count : chunks) {
        if (begin + count > seq.length) break;
        // Decode steps read their projection column from one fixed place, as a graph replay does.
        auto* column = static_cast<std::uint16_t*>(d_projection.data()) + static_cast<std::size_t>(begin) * kProjection;
        if (count == 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_selected.data(), column, kProjection * 2, cudaMemcpyDeviceToDevice, stream));
            column = static_cast<std::uint16_t*>(d_selected.data());
        }
        CUDA_CHECK(cudaMemcpyAsync(d_first.data(), &begin, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        Tensor t_projection(column, DType::BF16, {kProjection, count});
        Tensor t_selected(static_cast<std::byte*>(d_selected.data()) + (count == 1 ? kProjection * 2 : 0), DType::I32, {kTop, count});
        Tensor t_counts(d_counts.data(), DType::I32, {count});
        const auto step = [&] {
            ops::qsa_indexer_append(t_projection, t_first, weights, kEps, yarn.op(), t_pooled, t_tail, stream);
            if (count <= 64) {
                ops::qsa_indexer_select(t_projection, t_first, weights, kEps, yarn.op(), t_pooled, workspace, t_selected, t_counts, stream);
            }
        };
        if (count == 1) {
            if (decode == nullptr) {
                cudaGraph_t graph = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                step();
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&decode, graph, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
            }
            CUDA_CHECK(cudaGraphLaunch(decode, stream));
        } else {
            step();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (count <= 64) {
            const std::byte* selected_base = static_cast<const std::byte*>(t_selected.data);
            const auto selected = from_device<int>(selected_base, static_cast<std::size_t>(kTop) * count);
            const auto counts   = from_device<int>(d_counts.data(), count);
            for (int t = 0; t < count; ++t) {
                failures += check_selection("qsa select p=" + std::to_string(begin + t), seq, pooled, begin + t,
                                            selected.data() + static_cast<std::size_t>(t) * kTop, counts[t], yarn);
            }
        }
        begin += count;
    }
    if (decode != nullptr) CUDA_CHECK(cudaGraphExecDestroy(decode));
    CUDA_CHECK(cudaStreamDestroy(stream));
    const int complete = begin / 4;
    const auto got = from_device<float>(d_pooled.data(), static_cast<std::size_t>(complete) * kDim);
    std::vector<double> expected;
    for (int b = 0; b < complete; ++b) expected.insert(expected.end(), pooled[b].begin(), pooled[b].end());
    failures += verify_pointwise(yarn.factor > 1.0 ? "qsa pooled keys yarn" : "qsa pooled keys",
                                 std::vector<double>(got.begin(), got.end()), expected, {2e-5, 2e-5});
    for (auto* buffer : {&d_projection, &d_qn, &d_kn, &d_pooled, &d_tail, &d_selected, &d_counts, &d_first}) {
        failures += buffer->verify_guards("qsa_indexer");
    }
    return failures;
}

// A windowed selection (docs §12.32): the pool is a ring of `capacity_pages` 64-token pages, one
// row a block, and a query may read the rows `KvWindow::readable` admits -- which after the ring
// wraps is not a prefix of the row numbers. The oracle scores every readable row in FP64 and keeps
// the best 512, then names each as the block its row holds now; the selection returns blocks.
int window_case(int tokens, int capacity_pages, int sink_pages, int first, const Yarn& yarn = {}) {
    const int rows = capacity_pages * 16;
    Sequence seq{tokens, std::vector<float>(std::size_t(tokens) * kProjection),
                 std::vector<float>(kDim), std::vector<float>(kDim)};
    fill_uniform(seq.projection, 9300 + tokens + capacity_pages, -2.0f, 2.0f);
    fill_uniform(seq.query_norm, 9310, -0.5f, 0.5f);
    round_to_bf16(seq.projection);
    round_to_bf16(seq.query_norm);
    std::vector<float> keys(std::size_t(rows) * kDim);
    fill_uniform(keys, 9311, -2.0f, 2.0f);
    std::vector<std::vector<double>> pooled(rows, std::vector<double>(kDim));
    for (int b = 0; b < rows; ++b) {
        std::copy_n(keys.data() + std::size_t(b) * kDim, kDim, pooled[b].begin());
    }
    GuardedDeviceBuffer d_projection(seq.projection.size() * 2), d_qn(kDim * 2),
        d_pooled(keys.size() * 4), d_first(4), d_selected(std::size_t(tokens) * kTop * 4),
        d_counts(tokens * 4);
    const auto bits = encode_bf16(seq.projection), norms = encode_bf16(seq.query_norm);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    d_qn.copy_from_host(norms.data(), d_qn.bytes());
    d_pooled.copy_from_host(keys.data(), d_pooled.bytes());
    d_first.copy_from_host(&first, 4);
    Tensor projection(d_projection.data(), DType::BF16, {kProjection, tokens});
    Tensor norm(d_qn.data(), DType::BF16, {kDim});
    Tensor positions(d_first.data(), DType::I32, {1});
    Tensor pool(d_pooled.data(), DType::FP32, {kDim, rows});
    Tensor selected(d_selected.data(), DType::I32, {kTop, tokens});
    Tensor counts(d_counts.data(), DType::I32, {tokens});
    const ops::QsaIndexerWeights weights{&norm, nullptr};
    WorkspaceArena workspace(ops::qsa_indexer_select_workspace_bytes(tokens, rows));
    const KvWindow window{sink_pages, capacity_pages};
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ops::qsa_indexer_select(projection, positions, weights, kEps, yarn.op(), pool, workspace,
                            selected, counts, stream, 0, window, {}, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got    = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
    const auto sizes  = from_device<int>(d_counts.data(), tokens);
    const int written = (first + tokens) / 4;
    int failures      = 0;
    for (int t = 0; t < tokens; ++t) {
        const std::string label = "qsa window T=" + std::to_string(tokens) + " pages=" +
                                  std::to_string(capacity_pages) + " sink=" +
                                  std::to_string(sink_pages) + " p=" + std::to_string(first + t);
        const int p = first + t, own = (p + 1) / 4;
        std::vector<int> usable;
        for (int b = 0; b < rows; ++b) {
            if (window.readable(b, own, written, 16)) { usable.push_back(b); }
        }
        std::vector<double> score(rows, 0.0);
        std::vector<std::vector<double>> q(kHeads);
        for (int h = 0; h < kHeads; ++h) {
            std::vector<double> raw(kDim);
            for (int d = 0; d < kDim; ++d) {
                raw[d] = seq.projection[static_cast<std::size_t>(t) * kProjection + h * kDim + d];
            }
            q[h] = norm_rope(raw, seq.query_norm, p, yarn, seq.unit_offset);
        }
        for (int b : usable) {
            double s = 0;
            for (int h = 0; h < kHeads; ++h) {
                double dot = 0;
                for (int d = 0; d < kDim; ++d) dot += q[h][d] * pooled[b][d];
                s += std::max(dot, 0.0);
            }
            score[b] = s;
        }
        std::vector<int> order(usable);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return score[a] > score[b]; });
        if (static_cast<int>(order.size()) > kTop) { order.resize(kTop); }
        const int used = p / 64 + 1;
        std::vector<int> expected;
        for (int b : order) { expected.push_back(window.absolute_block(b, used, 16)); }
        std::sort(expected.begin(), expected.end());
        if (sizes[t] != static_cast<int>(expected.size())) {
            std::cerr << label << ": selected " << sizes[t] << " blocks, expected "
                      << expected.size() << '\n';
            ++failures;
            continue;
        }
        std::vector<int> actual(got.begin() + std::size_t(t) * kTop,
                               got.begin() + std::size_t(t) * kTop + sizes[t]);
        if (!std::is_sorted(actual.begin(), actual.end())) {
            std::cerr << label << ": selection not in increasing block order\n";
            ++failures;
            continue;
        }
        if (actual == expected) { continue; }
        // Only rows tied with the 512th score within 1e-5 relative may differ.
        double edge = 0.0;
        if (static_cast<int>(usable.size()) > kTop) {
            std::vector<double> sorted;
            for (int b : usable) { sorted.push_back(score[b]); }
            std::sort(sorted.begin(), sorted.end(), std::greater<>());
            edge = sorted[kTop - 1];
        }
        const std::set<int> a(actual.begin(), actual.end()), e(expected.begin(), expected.end());
        for (int b : usable) {
            const int block = window.absolute_block(b, used, 16);
            if (a.count(block) == e.count(block)) { continue; }
            if (std::abs(score[b] - edge) > 1e-5 * std::abs(edge)) {
                std::cerr << label << ": row " << b << " (score " << score[b] << ", 512th " << edge
                          << ") selected=" << a.count(block) << " expected=" << e.count(block)
                          << '\n';
                ++failures;
                break;
            }
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (auto* buffer : {&d_projection, &d_qn, &d_pooled, &d_first, &d_selected, &d_counts}) {
        failures += buffer->verify_guards("qsa window selection");
    }
    return failures;
}

// A verification-width selection with a window, an archive and a recall pool: the graph-safe
// device mask marks the written ring prefix plus resident held archive pages, a fixed compact row
// capacity covers every replay, and the compact selection must equal the whole-domain selection
// row for row while the device first position advances from replay to replay.
int active_compact_case() {
    constexpr int kRingPages = 24, kPoolPages = 12, kArchivePages = 32, kPageRows = 16;
    constexpr int kPages = kRingPages + kArchivePages;
    constexpr int kRows = kPages * kPageRows, kRingRows = kRingPages * kPageRows;
    constexpr int kTokens = 3;
    constexpr int kStableRows = (kRingPages + kPoolPages) * kPageRows;
    const KvWindow window{2, kRingPages};
    const KvArchive archive{kArchivePages, window.sink_pages};
    std::vector<float> projection(kTokens * kProjection), qnorm(kDim);
    std::vector<float> keys(std::size_t(kRows) * kDim);
    fill_uniform(projection, 9650u, -2.0f, 2.0f);
    fill_uniform(qnorm, 9651u, -0.5f, 0.5f);
    fill_uniform(keys, 9652u, -2.0f, 2.0f);
    round_to_bf16(projection);
    round_to_bf16(qnorm);
    const auto bits = encode_bf16(projection), norms = encode_bf16(qnorm);
    // Absolute archive pages currently resident in the recall pool. Every boundary below holds at
    // most kPoolPages of them, matching the pool's slot count.
    const std::vector<int> resident{30, 35, 40, 42, 44, 45, 46, 48, 50, 60, 65, 70,
                                    90, 100, 110, 115, 140, 145, 150, 155, 160, 161, 162, 163,
                                    164, 165};
    std::vector<int> table_pages(200, 0);
    for (const int page : resident) { table_pages[page] = kRingPages + page % kPoolPages; }
    GuardedDeviceBuffer d_projection(projection.size() * 2), d_qn(kDim * 2),
        d_pooled(keys.size() * 4), d_first(4), d_table(table_pages.size() * 4),
        d_keep(kPages), d_selected_full(std::size_t(kTokens) * kTop * 4),
        d_counts_full(kTokens * 4), d_selected_compact(std::size_t(kTokens) * kTop * 4),
        d_counts_compact(kTokens * 4);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    d_qn.copy_from_host(norms.data(), d_qn.bytes());
    d_pooled.copy_from_host(keys.data(), d_pooled.bytes());
    d_table.copy_from_host(table_pages.data(), d_table.bytes());
    Tensor t_projection(d_projection.data(), DType::BF16, {kProjection, kTokens});
    Tensor t_qn(d_qn.data(), DType::BF16, {kDim});
    Tensor t_pool(d_pooled.data(), DType::FP32, {kDim, kRows});
    Tensor t_first(d_first.data(), DType::I32, {1});
    Tensor t_selected_full(d_selected_full.data(), DType::I32, {kTop, kTokens});
    Tensor t_counts_full(d_counts_full.data(), DType::I32, {kTokens});
    Tensor t_selected_compact(d_selected_compact.data(), DType::I32, {kTop, kTokens});
    Tensor t_counts_compact(d_counts_compact.data(), DType::I32, {kTokens});
    const ops::QsaIndexerWeights weights{&t_qn, nullptr};
    WorkspaceArena workspace(ops::qsa_indexer_select_workspace_bytes(kTokens, kRows));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto* table = static_cast<const std::int32_t*>(d_table.data());
    auto* keep        = static_cast<std::uint8_t*>(d_keep.data());
    const auto full = [&] {
        ops::qsa_indexer_select_rows(t_projection, t_first, weights, kEps, {}, t_pool, workspace,
                                     t_selected_full, t_counts_full, stream, 0, window, archive,
                                     table, kRingRows);
    };
    const auto compact = [&] {
        ops::qsa_indexer_pool_active_mask(t_first, kTokens, kPages, kRingPages, window, archive,
                                          table, keep, stream);
        ops::qsa_indexer_select_rows(t_projection, t_first, weights, kEps, {}, t_pool, workspace,
                                     t_selected_compact, t_counts_compact, stream, 0, window,
                                     archive, table, kRingRows, nullptr, false, keep, kStableRows);
    };
    int first = 0;
    d_first.copy_from_host(&first, 4);
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    compact();
    cudaGraph_t captured = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    cudaGraphExec_t graph = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&graph, captured, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(captured));
    int failures = 0;
    for (const int position : {0, 100, 1500, 4000, 5000, 6000, 9000, 12000}) {
        d_first.copy_from_host(&position, 4);
        full();
        CUDA_CHECK(cudaGraphLaunch(graph, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int used          = (position + kTokens + 63) / 64;
        const int boundary      = window.first_recent_page(used);
        const int active_ring   = std::min(kRingPages, std::max(0, used));
        const auto got_keep     = from_device<std::uint8_t>(d_keep.data(), kPages);
        for (int p = 0; p < kPages; ++p) {
            bool want = p < active_ring;
            if (!want && p >= kRingPages) {
                const int page = archive.absolute_page(p - kRingPages, boundary);
                want = page >= 0 && page < static_cast<int>(table_pages.size()) &&
                       table_pages[page] >= window.capacity_pages;
            }
            if ((got_keep[p] != 0) != want) {
                std::cerr << "qsa active compact: mask p=" << p << " position=" << position
                          << " got=" << int(got_keep[p]) << " expected=" << int(want) << '\n';
                ++failures;
                break;
            }
        }
        const auto full_sel = from_device<int>(d_selected_full.data(), std::size_t(kTokens) * kTop);
        const auto full_cnt = from_device<int>(d_counts_full.data(), kTokens);
        const auto cmp_sel  = from_device<int>(d_selected_compact.data(), std::size_t(kTokens) * kTop);
        const auto cmp_cnt  = from_device<int>(d_counts_compact.data(), kTokens);
        if (full_cnt != cmp_cnt) {
            std::cerr << "qsa active compact: counts differ at position " << position << '\n';
            ++failures;
        }
        for (int t = 0; t < kTokens; ++t) {
            const std::size_t base = std::size_t(t) * kTop;
            if (full_cnt[t] != cmp_cnt[t] || full_cnt[t] < 0 || full_cnt[t] > kTop ||
                !std::equal(full_sel.begin() + base, full_sel.begin() + base + full_cnt[t],
                            cmp_sel.begin() + base)) {
                std::cerr << "qsa active compact: selection differs at position " << position
                          << " token " << t << " full=" << full_cnt[t]
                          << " compact=" << cmp_cnt[t] << '\n';
                ++failures;
                break;
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (auto* buffer : {&d_projection, &d_qn, &d_pooled, &d_first, &d_table, &d_keep,
                         &d_selected_full, &d_counts_full, &d_selected_compact, &d_counts_compact}) {
        failures += buffer->verify_guards("qsa active compact");
    }
    return failures;
}

// The graph-safe archive page shortlist: its boundary is derived from the device first position,
// so a captured node keeps selecting valid pages as the archive fills and wraps. The live mask
// equals the host-boundary selection when the active set exceeds keep, and marks every held page
// when it is smaller than keep.
int live_page_select_case() {
    constexpr int kPages = 1024, kTokens = 3, kKeep = 256;
    const KvWindow window{2, 24};
    const KvArchive archive{kPages, window.sink_pages};
    std::vector<float> projection(kTokens * kProjection), qnorm(kDim);
    std::vector<float> page_keys(std::size_t(kPages) * kDim);
    fill_uniform(projection, 9800u, -2.0f, 2.0f);
    fill_uniform(qnorm, 9801u, -0.5f, 0.5f);
    fill_uniform(page_keys, 9802u, -2.0f, 2.0f);
    round_to_bf16(projection);
    round_to_bf16(qnorm);
    const auto bits = encode_bf16(projection), norms = encode_bf16(qnorm);
    GuardedDeviceBuffer d_projection(projection.size() * 2), d_qn(kDim * 2),
        d_page_keys(page_keys.size() * 4), d_first(4), d_keep_live(kPages),
        d_keep_host(kPages);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    d_qn.copy_from_host(norms.data(), d_qn.bytes());
    d_page_keys.copy_from_host(page_keys.data(), d_page_keys.bytes());
    Tensor t_projection(d_projection.data(), DType::BF16, {kProjection, kTokens});
    Tensor t_qn(d_qn.data(), DType::BF16, {kDim});
    Tensor t_page_keys(d_page_keys.data(), DType::FP32, {kDim, kPages});
    Tensor t_first(d_first.data(), DType::I32, {1});
    const ops::QsaIndexerWeights weights{&t_qn, nullptr};
    WorkspaceArena workspace(1u << 20);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto* const keep_live = static_cast<std::uint8_t*>(d_keep_live.data());
    auto* const keep_host = static_cast<std::uint8_t*>(d_keep_host.data());
    const auto live = [&] {
        ops::qsa_indexer_page_select(t_projection, t_first, weights, kEps, {}, t_page_keys,
                                     workspace, keep_live, kKeep, stream, archive, 0, true,
                                     window, true);
    };
    int first = 10000;
    d_first.copy_from_host(&first, 4);
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    live();
    cudaGraph_t captured = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    cudaGraphExec_t graph = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&graph, captured, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(captured));
    int failures = 0;
    for (const int position : {1000, 3000, 10000, 30000, 70000, 90000}) {
        d_first.copy_from_host(&position, 4);
        const int used     = (position + kTokens + 63) / 64;
        const int boundary = window.first_recent_page(used);
        const int held     = boundary - archive.first_held(boundary);
        const int expected_keep = std::min(held, std::max(64, held / 4));
        CUDA_CHECK(cudaGraphLaunch(graph, stream));
        if (expected_keep < held) {
            ops::qsa_indexer_page_select(t_projection, t_first, weights, kEps, {}, t_page_keys,
                                         workspace, keep_host, expected_keep, stream, archive,
                                         boundary, true, window, false);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto live_mask = from_device<std::uint8_t>(d_keep_live.data(), kPages);
        if (expected_keep < held) {
            const auto host_mask = from_device<std::uint8_t>(d_keep_host.data(), kPages);
            if (live_mask != host_mask) {
                std::cerr << "qsa live page select: mask differs from host boundary at position "
                          << position << '\n';
                ++failures;
            }
        } else {
            for (int p = 0; p < kPages; ++p) {
                const bool want = archive.absolute_page(p, boundary) >= 0;
                if ((live_mask[p] != 0) != want) {
                    std::cerr << "qsa live page select: small held mask p=" << p
                              << " position=" << position << '\n';
                    ++failures;
                    break;
                }
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (auto* buffer : {&d_projection, &d_qn, &d_page_keys, &d_first, &d_keep_live, &d_keep_host}) {
        failures += buffer->verify_guards("qsa live page select");
    }
    return failures;
}

// Short multi-token appends (2..8 tokens): the fused pool+tail kernel reads the committed tail and
// writes a separate scratch tail in one launch; both the pooled keys and the copied/updated tail
// must match the oracle at every chunk boundary.
int small_append_case() {
    constexpr int kCapacity = 8;
    const std::vector<int> chunks{3, 5, 4, 2, 8, 3, 3};
    int length = 0;
    for (const int count : chunks) length += count;
    Sequence seq{length, std::vector<float>(std::size_t(length) * kProjection),
                 std::vector<float>(kDim), std::vector<float>(kDim)};
    fill_uniform(seq.projection, 9900u, -2.0f, 2.0f);
    fill_uniform(seq.query_norm, 9901u, -0.5f, 0.5f);
    fill_uniform(seq.key_norm, 9902u, -0.5f, 0.5f);
    round_to_bf16(seq.projection);
    round_to_bf16(seq.query_norm);
    round_to_bf16(seq.key_norm);
    const auto pbits = encode_bf16(seq.projection), qn = encode_bf16(seq.query_norm),
               kn = encode_bf16(seq.key_norm);
    GuardedDeviceBuffer d_projection(pbits.size() * 2), d_qn(qn.size() * 2), d_kn(kn.size() * 2),
        d_pooled(std::size_t(kCapacity) * kDim * 4), d_state(kDim * 3 * 4),
        d_scratch(kDim * 3 * 4), d_first(4);
    d_projection.copy_from_host(pbits.data(), d_projection.bytes());
    d_qn.copy_from_host(qn.data(), d_qn.bytes());
    d_kn.copy_from_host(kn.data(), d_kn.bytes());
    CUDA_CHECK(cudaMemset(d_state.data(), 0, d_state.bytes()));
    CUDA_CHECK(cudaMemset(d_scratch.data(), 0x5a, d_scratch.bytes()));
    Tensor t_qn(d_qn.data(), DType::BF16, {kDim}), t_kn(d_kn.data(), DType::BF16, {kDim});
    Tensor t_pooled(d_pooled.data(), DType::FP32, {kDim, kCapacity});
    Tensor t_state(d_state.data(), DType::FP32, {kDim, 3});
    Tensor t_scratch(d_scratch.data(), DType::FP32, {kDim, 3});
    const Tensor t_first(d_first.data(), DType::I32, {1});
    const ops::QsaIndexerWeights weights{&t_qn, &t_kn, seq.unit_offset};
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<float> expected_tail(kDim * 3, 0.0f);
    int failures = 0, begin = 0;
    for (const int count : chunks) {
        d_first.copy_from_host(&begin, 4);
        Tensor t_projection(static_cast<std::uint16_t*>(d_projection.data()) +
                                std::size_t(begin) * kProjection,
                            DType::BF16, {kProjection, count});
        ops::qsa_indexer_append(t_projection, t_first, weights, kEps, {}, t_pooled, t_state, stream,
                                {}, &t_scratch);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int last  = begin + count - 1;
        const int start = (last + 1) / 4 * 4;
        for (int position = std::max(start, begin); position <= last; ++position) {
            const int slot = position % 4;
            for (int d = 0; d < kDim; ++d) {
                expected_tail[slot * kDim + d] =
                    seq.projection[std::size_t(position) * kProjection + kHeads * kDim + d];
            }
        }
        const auto got_tail = from_device<float>(d_scratch.data(), kDim * 3);
        if (got_tail != expected_tail) {
            std::cerr << "qsa small append: tail differs at begin=" << begin
                      << " count=" << count << '\n';
            ++failures;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_state.data(), d_scratch.data(), d_state.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        begin += count;
    }
    const int complete = begin / 4;
    const auto got = from_device<float>(d_pooled.data(), std::size_t(complete) * kDim);
    std::vector<double> expected;
    for (int b = 0; b < complete; ++b) {
        const auto one = pooled_oracle(seq, b, {});
        expected.insert(expected.end(), one.begin(), one.end());
    }
    failures += verify_pointwise("qsa small append pooled keys", std::vector<double>(got.begin(), got.end()),
                                 expected, {2e-5, 2e-5});
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (auto* buffer : {&d_projection, &d_qn, &d_kn, &d_pooled, &d_state, &d_scratch, &d_first}) {
        failures += buffer->verify_guards("qsa small append");
    }
    return failures;
}

int selection_case(int tokens, int capacity, int first, bool ties = false, const Yarn& yarn = {},
                   int workspace_tokens = 0, std::size_t key_bytes = 0) {
    Sequence seq{tokens, std::vector<float>(std::size_t(tokens) * kProjection),
                 std::vector<float>(kDim), std::vector<float>(kDim)};
    fill_uniform(seq.projection, 9100 + tokens, -2.0f, 2.0f);
    fill_uniform(seq.query_norm, 9110, -0.5f, 0.5f);
    round_to_bf16(seq.projection);
    round_to_bf16(seq.query_norm);
    if (ties) { std::fill(seq.projection.begin(), seq.projection.end(), 0.0f); }
    std::vector<float> keys(std::size_t(capacity) * kDim);
    fill_uniform(keys, 9111, -2.0f, 2.0f);
    // Public pooled keys are FP32 inputs to select; the oracle uses those exact values.
    std::vector<std::vector<double>> pooled(capacity, std::vector<double>(kDim));
    for (int b = 0; b < capacity; ++b) {
        std::copy_n(keys.data() + std::size_t(b) * kDim, kDim, pooled[b].begin());
    }
    GuardedDeviceBuffer d_projection(seq.projection.size() * 2), d_qn(kDim * 2),
        d_pooled(keys.size() * 4), d_first(4), d_selected(std::size_t(tokens) * kTop * 4),
        d_counts(tokens * 4);
    const auto bits = encode_bf16(seq.projection), norms = encode_bf16(seq.query_norm);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    d_qn.copy_from_host(norms.data(), d_qn.bytes());
    d_pooled.copy_from_host(keys.data(), d_pooled.bytes());
    Tensor projection(d_projection.data(), DType::BF16, {kProjection, tokens});
    Tensor norm(d_qn.data(), DType::BF16, {kDim});
    Tensor positions(d_first.data(), DType::I32, {1});
    Tensor pool(d_pooled.data(), DType::FP32, {kDim, capacity});
    Tensor selected(d_selected.data(), DType::I32, {kTop, tokens});
    Tensor counts(d_counts.data(), DType::I32, {tokens});
    const ops::QsaIndexerWeights weights{&norm, nullptr};
    WorkspaceArena workspace(ops::qsa_indexer_select_workspace_bytes(
        workspace_tokens > 0 ? workspace_tokens : tokens, capacity, key_bytes));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int failures = 0;
    {
        const auto step = [&] {
            ops::qsa_indexer_select(projection, positions, weights, kEps, yarn.op(), pool, workspace,
                                   selected, counts, stream, key_bytes);
        };
        cudaGraphExec_t graph = nullptr;
        for (int replay = 0; replay < 2; ++replay) {
            const int position = first + replay * 3;
            d_first.copy_from_host(&position, 4);
            if (replay == 0) {
                step();
            } else {
                cudaGraph_t captured = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                step();
                CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
                CUDA_CHECK(cudaGraphInstantiate(&graph, captured, 0));
                CUDA_CHECK(cudaGraphDestroy(captured));
                CUDA_CHECK(cudaGraphLaunch(graph, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto got = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
            const auto sizes = from_device<int>(d_counts.data(), tokens);
            for (int t = 0; t < tokens; ++t) {
                failures += check_selection("qsa T=" + std::to_string(tokens) +
                    " p=" + std::to_string(position + t) + (yarn.factor > 1.0 ? " yarn" : ""),
                    seq, pooled, position + t, got.data() + std::size_t(t) * kTop, sizes[t], yarn, t);
                if (ties) {
                    for (int i = 0; i < sizes[t]; ++i) {
                        if (got[std::size_t(t) * kTop + i] != i) { ++failures; break; }
                    }
                }
            }
            if (replay == 1) {
                CUDA_CHECK(cudaGraphLaunch(graph, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto same = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
                const auto same_sizes = from_device<int>(d_counts.data(), tokens);
                if (same_sizes != sizes) { ++failures; }
                for (int t = 0; t < tokens; ++t) {
                    if (sizes[t] >= 0 && sizes[t] <= kTop &&
                        !std::equal(got.begin() + std::size_t(t) * kTop,
                                    got.begin() + std::size_t(t) * kTop + sizes[t],
                                    same.begin() + std::size_t(t) * kTop)) { ++failures; }
                }
                // Changed device position after capture must change causal visibility and RoPE.
                const int next = position + 2;
                d_first.copy_from_host(&next, 4);
                CUDA_CHECK(cudaGraphLaunch(graph, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto repeated = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
                const auto repeated_sizes = from_device<int>(d_counts.data(), tokens);
                for (int t = 0; t < tokens; ++t) {
                    failures += check_selection("qsa changed-position graph", seq, pooled, next + t,
                        repeated.data() + std::size_t(t) * kTop, repeated_sizes[t], yarn, t);
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(graph));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (auto* buffer : {&d_projection, &d_qn, &d_pooled, &d_first, &d_selected, &d_counts}) {
        failures += buffer->verify_guards("qsa selection routes");
    }
    return failures;
}

// docs §12.34: a recall batch applies every page copy and every block-table entry in one launch
// -- an aligned span, a span with a non-multiple-of-16 tail, and entries applied in order so a
// repeated write ends at its last value.
int recall_batch_case() {
    const std::size_t big = 64 * 1024, odd = 7000;
    std::vector<std::uint8_t> src_a(big), src_b(odd);
    for (std::size_t i = 0; i < big; ++i) { src_a[i] = static_cast<std::uint8_t>(i * 37 + 11); }
    for (std::size_t i = 0; i < odd; ++i) { src_b[i] = static_cast<std::uint8_t>(i * 13 + 5); }
    std::vector<std::int32_t> table_host(8, 0);
    DeviceBuffer d_src_a(big), d_src_b(odd), d_dst_a(big), d_dst_b(odd), d_table(8 * 4);
    d_src_a.copy_from_host(src_a.data(), big);
    d_src_b.copy_from_host(src_b.data(), odd);
    d_table.copy_from_host(table_host.data(), 8 * 4);
    const ops::QsaRecallCopy copies[2] = {{d_dst_a.p, d_src_a.p, big},
                                          {d_dst_b.p, d_src_b.p, odd}};
    auto* const table = static_cast<std::int32_t*>(d_table.p);
    const ops::QsaRecallEntry entries[3] = {{table, 3, 7}, {table, 1, 5}, {table, 3, 9}};
    DeviceBuffer d_copies(sizeof(copies)), d_entries(sizeof(entries));
    CUDA_CHECK(cudaMemcpy(d_copies.p, copies, sizeof(copies), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_entries.p, entries, sizeof(entries), cudaMemcpyHostToDevice));
    ops::qsa_recall_batch(static_cast<const ops::QsaRecallCopy*>(d_copies.p), 2,
                          static_cast<const ops::QsaRecallEntry*>(d_entries.p), 3, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint8_t> got_a(big), got_b(odd);
    std::vector<std::int32_t> got_table(8);
    d_dst_a.copy_to_host(got_a.data(), big);
    d_dst_b.copy_to_host(got_b.data(), odd);
    d_table.copy_to_host(got_table.data(), 8 * 4);
    int failures = 0;
    if (got_a != src_a || got_b != src_b) {
        std::cerr << "qsa_recall_batch: a page copy came back wrong\n";
        ++failures;
    }
    const std::vector<std::int32_t> want{0, 5, 0, 9, 0, 0, 0, 0};
    if (got_table != want) {
        std::cerr << "qsa_recall_batch: entries did not apply in order\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = recall_batch_case();
    failures += active_compact_case();
    failures += live_page_select_case();
    failures += small_append_case();
    failures += run(8100u);
    failures += run(8101u, {}, true);
    // Scalar below 64 tokens (80 on an A100), narrow and wide SIMT tiles or the A100's tensor tile
    // above, by the device's SM count: each card meets the routes it selects.
    for (int tokens : {1, 3, 4, 5, 8, 9, 15, 16, 17, 37, 63, 64, 79, 80, 127, 128, 129, 512}) {
        failures += selection_case(tokens, 700, 2050);
    }
    // Nine 64-block columns: narrow tiles on a card of 19 or more SMs (on an A100 at 80 tokens).
    failures += selection_case(64, 576, 2200);
    failures += selection_case(80, 576, 2200);
    failures += selection_case(5, 512, 2047);
    failures += selection_case(5, 700, 2400, true);
    failures += selection_case(128, 700, 2400, true);
    // Ties kept across the selection's per-warp segments, and a row that ends mid-warp.
    failures += selection_case(5, 2048, 9000, true);
    failures += selection_case(1, 8191, 40000);
    // Split selections of a few queries past 4,096 blocks: a second part of one block, then of 100
    // (all its blocks candidates), and ties across three parts.
    failures += selection_case(1, 4200, 16387);
    failures += selection_case(2, 4300, 16784);
    failures += selection_case(3, 12000, 47990, true);
    // A split call of 63 queries in the workspace of 64 (which select unsplit).
    failures += selection_case(63, 8300, 32700, false, {}, 64);
    failures += selection_case(128, 8192, 32700);
    // A windowed pool: the ring's rows are not a prefix once it wraps, so the gate travels with the
    // keys -- five queries on the scalar route, 128 on the tiles, identity-mapped and wrapped, with
    // and without a kept sink prefix (docs §12.32).
    failures += window_case(5, 80, 0, 6000);
    failures += window_case(128, 80, 0, 6000);
    failures += window_case(128, 96, 32, 3000);
    failures += window_case(128, 96, 32, 7000);
    failures += window_case(64, 120, 8, 12000);
    failures += selection_case(129, 32768, 130970);
    failures += selection_case(512, 32768, 0);
    failures += selection_case(512, 32768, 1800);
    // Within a key budget (the executor's, short of memory: the scores of 1,024 queries over 65,537
    // blocks) a call selects at once if its scores fit, else span by span: 768 + 256 queries one
    // block past the budget; 256 + 256 + 88 and 256 + 1 (a span of one query that selects split)
    // over a 1,048,576-token context's blocks.
    const std::size_t budget = std::size_t(1024) * 65537 * 4;
    failures += selection_case(1024, 16385, 61000, true, {}, 0, budget);
    failures += selection_case(1024, 65538, 0, false, {}, 0, budget);
    failures += selection_case(600, 262145, 2050, false, {}, 0, budget);
    failures += selection_case(257, 262145, 32700, false, {}, 0, budget);
    if (ops::qsa_indexer_select_workspace_bytes(1024, 65537, budget) < budget ||
        ops::qsa_indexer_select_workspace_bytes(1024, 262145) < std::size_t(1024) * 262145 * 4) {
        std::cout << "FAIL: a call within its key budget, or without one, selects span by span\n";
        ++failures;
    }
    if (ops::qsa_indexer_select_workspace_bytes(1024, 262145, budget) >
        ops::qsa_indexer_select_workspace_bytes(256, 262145) + 4096) {
        std::cout << "FAIL: a 1,024-query call takes more workspace than its spans\n";
        ++failures;
    }
    // YaRN at the factor of Flash-Next's 589,824-token window: the whole prefill / decode / verify
    // flow, the scalar and tiled scoring routes, and queries near that window's end.
    const Yarn yarn{2.25, 262144.0};
    failures += run(8200u, yarn);
    failures += selection_case(5, 700, 2050, false, yarn);
    failures += selection_case(129, 32768, 130970, false, yarn);
    failures += selection_case(5, 147500, 589000, false, yarn);
    failures += selection_case(128, 147500, 589000, false, yarn);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " qsa_indexer\n";
    return failures == 0 ? 0 : 1;
}
