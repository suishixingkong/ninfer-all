// Cold-cache benchmark for the T5_G128_FP16 (base-3 ternary) projection route.
//
// Nothing timed this route's kernels directly before: Bonsai 2.5's prefill was only ever read
// end to end, where the attention, norms and the MTP head move the number too. The kernels that
// do the work are `gemm_tall_kernel` / `gemm_kernel` (T > 32), `small_t_kernel` (T <= 32) and a
// dp4a `gemv_kernel` (T <= 4), and every one of them issues `mma_s8`, which on a Volta build is
// `sm70::mma_m16n8k32_s8`: 32 `__shfl_sync` and 32 `__dp4a` per warp per m16n8k32 product. The
// question this harness answers is which of those two dominates, so a rewrite knows what it is
// buying before it exists.
//
// TOP/s is reported against the card's measured integer rate where one is known, because that is
// the number with a ceiling: the m16n8k32 shape is the throughput contract, not the clock.
//
// Cold timing is not optional here. A 5120 x 5120 ternary row is 0.203 bytes per element, so one
// projection streams 5.3 MB of codes against 6 MB of L2: a warm loop would measure a residency
// production never has.

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/t5/t5_project.h"

#include "ninfer_bench_common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::size_t kFlushBytes = 256ULL << 20;

// The Bonsai 2.5 27B geometry: hidden 5120, so each projection is n x 5120.
constexpr std::int32_t kDefaultK = 5120;

struct Options {
    std::int32_t n = 5120;
    std::int32_t k = kDefaultK;
    std::vector<std::int32_t> t_sweep{1, 4, 8, 32, 64, 128, 1024, 4096};
    int warmup = 2;
    int repeat = 8;
    std::string dump; // write the last T's output here, for a bitwise A/B
};

// A format-correct base-3 RowSplit weight, built the way the converter writes it: byte i < 12 of
// unit u holds the codes of columns 20 (i / 4) + 4 m + (i % 4), byte 12 those of 60 + m, and the
// unit is q = ceil(256 v / 243) for v = sum_m t_m 3^(4 - m). Codes are drawn, not patterned: a
// constant code compresses and caches differently from a checkpoint.
struct TernaryWeight {
    DeviceBuffer device;
    Weight weight{};
    std::int64_t codes_bytes = 0;
    std::int64_t scale_bytes = 0;

    TernaryWeight(std::int32_t n, std::int32_t k, std::uint32_t seed) {
        if (n <= 0 || k <= 0 || k % 1024 != 0) {
            throw std::invalid_argument("t5 bench weight needs positive n and k % 1024 == 0");
        }
        std::mt19937 rng(seed);
        std::vector<std::uint8_t> code(static_cast<std::size_t>(n) * k);
        for (auto& c : code) { c = static_cast<std::uint8_t>(rng() % 3); }

        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(n),
                                                static_cast<std::uint64_t>(k)};
        const WeightGeometry geometry =
            weight_geometry(QType::T5_G128_FP16, QuantLayout::RowSplit, shape);
        std::vector<std::byte> payload(geometry.bytes, std::byte{0});
        const std::int32_t row_stride = k / 64 * 13;
        for (std::int32_t row = 0; row < n; ++row) {
            const std::uint8_t* c = &code[static_cast<std::size_t>(row) * k];
            for (std::int32_t unit = 0; unit < k / 64; ++unit) {
                for (int i = 0; i < 13; ++i) {
                    int v = 0;
                    for (int m = 0; m < 5; ++m) {
                        const int column = i < 12 ? 20 * (i / 4) + 4 * m + i % 4 : 60 + m;
                        v = 3 * v + (i < 12 || m < 4 ? c[64 * unit + column] : 0);
                    }
                    payload[static_cast<std::size_t>(row) * row_stride + unit * 13 + i] =
                        std::byte((256 * v + 242) / 243);
                }
            }
            // Scales are FP16 and positive, spanning the magnitudes a checkpoint carries.
            for (std::int32_t group = 0; group < k / 128; ++group) {
                const float magnitude =
                    0.002F + 0.048F * static_cast<float>(rng() >> 8) / 16777216.0F;
                const __half h = __float2half_rn(magnitude);
                std::memcpy(&payload[geometry.scale_offset +
                                     (static_cast<std::size_t>(row) * (k / 128) + group) * 2],
                            &h, 2);
            }
        }
        device = DeviceBuffer(payload.size());
        device.copy_from_host(payload.data(), payload.size());

        const WeightParent parent{geometry, static_cast<const std::byte*>(device.p)};
        weight = native_weight(WeightView{
            {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)},
            {{&parent, 0, static_cast<std::uint64_t>(n) * k}}});
        codes_bytes = geometry.bytes - static_cast<std::int64_t>(n) * (k / 128) * 2;
        scale_bytes = static_cast<std::int64_t>(n) * (k / 128) * 2;
    }
};

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const auto next             = [&]() -> std::string_view {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value after --"); }
            return argv[++i];
        };
        if (arg == "--n") {
            opt.n = std::stoi(std::string(next()));
        } else if (arg == "--k") {
            opt.k = std::stoi(std::string(next()));
        } else if (arg == "--t") {
            opt.t_sweep = {std::stoi(std::string(next()))};
        } else if (arg == "--sweep") {
            opt.t_sweep.clear();
            const std::string text(next());
            const auto first = text.find(':');
            const auto last  = text.rfind(':');
            const int start  = std::stoi(text.substr(0, first));
            const int end    = std::stoi(text.substr(first + 1, last - first - 1));
            const int step   = first == last ? 1 : std::stoi(text.substr(last + 1));
            for (int t = start; t <= end; t += step) { opt.t_sweep.push_back(t); }
        } else if (arg == "--warmup") {
            opt.warmup = std::stoi(std::string(next()));
        } else if (arg == "--repeat") {
            opt.repeat = std::stoi(std::string(next()));
        } else if (arg == "--dump") {
            opt.dump = std::string(next());
        } else if (arg == "-h" || arg == "--help") {
            std::printf(
                "Usage: t5_project_bench [--n ROWS] [--k K] [--t T | --sweep START:END[:STEP]]\n"
                "                       [--warmup N] [--repeat N]\n"
                "  Times the public T5_G128_FP16 projection under AllowA8 at each token count.\n"
                "  Work is 2*N*K*T; TOP/s is printed beside the card's measured int8 rate.\n");
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + std::string(arg));
        }
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse(argc, argv);
        const bench::DeviceSpecs& specs = bench::device_specs();
        TernaryWeight w(opt.n, opt.k, 0x51u);
        DeviceBuffer flush(kFlushBytes);

        std::printf("t5_project  n=%d k=%d  weight %.2f MiB (codes %.2f + scales %.2f)  "
                    "int8 rate %.1f TOPS (%s)\n",
                    opt.n, opt.k,
                    static_cast<double>(w.device.bytes) / (1 << 20),
                    static_cast<double>(w.codes_bytes) / (1 << 20),
                    static_cast<double>(w.scale_bytes) / (1 << 20), specs.int8_tops,
                    specs.reference);
        std::printf("%8s %12s %10s %8s %8s %10s\n", "T", "us", "TOP/s", "%int8", "TC/s",
                    "calls/s");

        DeviceArena workspace(ops::linear_workspace_capacity_bytes(
            QType::T5_G128_FP16, opt.n, opt.k, ops::LinearPolicy::AllowA8, 1,
            *std::max_element(opt.t_sweep.begin(), opt.t_sweep.end())));

        for (const std::int32_t& t : opt.t_sweep) {
            DeviceBuffer x = bench::make_bf16(static_cast<std::size_t>(opt.k) * t);
            DeviceBuffer out =
                bench::make_zeros(static_cast<std::size_t>(opt.n) * t * sizeof(__nv_bfloat16));
            Tensor tx(x.p, DType::BF16, {opt.k, t});
            Tensor to(out.p, DType::BF16, {opt.n, t});

            const auto launch = [&](cudaStream_t stream) {
                Tensor* outputs[]{&to};
                ops::detail::t5_project(tx, w.weight, outputs, false,
                                        ops::LinearPolicy::AllowA8, &workspace, stream);
            };
            const bench::ColdTiming timing =
                bench::measure_cold_launch(launch, flush, nullptr, opt.warmup, opt.repeat);

            const double work = 2.0 * static_cast<double>(opt.n) * opt.k * t;
            const double toks =
                static_cast<double>(t) / (timing.median_us * 1e-6);
            std::printf("%8d %12.1f %10.2f %8.1f %8.1f %10.1f\n", t, timing.median_us,
                        work / (timing.median_us * 1e-6) / 1e12,
                        specs.int8_tops > 0.0 ? 100.0 * work / (timing.median_us * 1e-6) / 1e12 /
                                                    specs.int8_tops
                                              : 0.0,
                        toks, 1e6 / timing.median_us);
            if (!opt.dump.empty() && &t == &opt.t_sweep.back()) {
                // The A/B's other half: the same inputs through the other form of the product must
                // land byte for byte, because the int32 accumulation order is the only difference.
                std::vector<__nv_bfloat16> host(static_cast<std::size_t>(opt.n) * t);
                CUDA_CHECK(cudaMemcpy(host.data(), out.p, host.size() * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToHost));
                std::FILE* file = std::fopen(opt.dump.c_str(), "wb");
                if (file == nullptr) { throw std::runtime_error("cannot open " + opt.dump); }
                std::fwrite(host.data(), sizeof(__nv_bfloat16), host.size(), file);
                std::fclose(file);
                std::printf("        dumped %zu bytes to %s\n", host.size() * sizeof(__nv_bfloat16),
                            opt.dump.c_str());
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "t5_project_bench: %s\n", error.what());
        return 1;
    }
}
