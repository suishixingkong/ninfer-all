#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "core/device.h"
#include "core/host_kv_arena.h"
#include "core/linear_attention_state.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/native_query_runner.h"
#include "kvmem/page_softmax_cuda.hpp"
#include "kvmem/raw_kv_store.hpp"
#include "ops/op_tester.h"

#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>

using namespace ninfer;
namespace qwen = ninfer::models::qwen3_5;
namespace execution = qwen::execution;
namespace fixture = ninfer::test::artifact_fixture;
using ninfer::test::bf16_to_f32;
using ninfer::test::f32_to_bf16;
using fixture::Json;

namespace {
constexpr int H = 128, D = 256, Q = 16, K = 2, I = 512, T = 3, Position = 2000;
constexpr double Epsilon = 1e-6;
void check(bool value, const char* what) { if (!value) throw std::runtime_error(what); }
template<class F> void rejects(F&& action, const char* what) {
    try { action(); } catch (const std::invalid_argument&) { return; }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error(what);
}
double bf16(double value) { return bf16_to_f32(f32_to_bf16(float(value))); }
double input(int token, int dim) { return double((token * 7 + dim * 3) % 17 - 8) / 16; }
std::vector<double> fetch(const Tensor& t) {
    if (t.dtype==DType::FP32) {
        const auto f=ninfer::test::from_device<float>(t.data,size_t(t.numel()));
        return {f.begin(),f.end()};
    }
    check(t.dtype==DType::BF16,"oracle expected BF16 or FP32 native output");
    return ninfer::test::from_device_bf16(t.data,size_t(t.numel()));
}
void check_near(const char* label, const std::vector<double>& got, const std::vector<double>& expected,
           int ulps = 3, double absolute = 1e-5) {
    check(got.size() == expected.size(), "oracle extent mismatch");
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double value = expected[i];
        const double step = value ? std::ldexp(1., std::ilogb(std::abs(value)) - 7) : 0.;
        const double error = std::abs(got[i] - value);
        worst = std::max(worst, error);
        if (!std::isfinite(got[i]) || error > ulps * step + absolute)
            throw std::runtime_error(std::string(label) + " exceeds represented BF16 oracle at " + std::to_string(i) +
                ": got=" + std::to_string(got[i]) + " expected=" + std::to_string(value));
    }
    std::cout << label << " max_abs=" << worst << " bf16_ulps=" << ulps << '\n';
}

struct ModelFixture {
    fixture::Fixture file;
    void tensor(const std::string& id, std::vector<uint64_t> shape,
                const std::function<double(size_t)>& value, const std::string& use = {},
                QType format = QType::BF16) {
        const auto layout = format == QType::BF16 ? QuantLayout::Contiguous : QuantLayout::RowSplit;
        const auto geometry = weight_geometry(format, layout, shape);
        const auto offset = (file.payload.size() + 255) / 256 * 256;
        file.payload.resize(offset + geometry.bytes);
        if (format == QType::BF16) {
            for (size_t i = 0; i < geometry.bytes / 2; ++i)
                fixture::put_word(file.payload, offset + 2 * i, f32_to_bf16(float(value(i))), 2);
        } else {
            check((format == QType::T2_G128_FP16 || format == QType::Q6_G64_FP16) && shape.size() == 2,
                  "invalid fixture row-split format");
            for (size_t row = 0; row < shape[0]; ++row) {
                for (size_t column = 0; column < shape[1]; ++column) {
                    const double scalar = value(row * shape[1] + column);
                    if (format == QType::Q6_G64_FP16) {
                        check(scalar == 0, "fixture Q6 supports exact signed-code zero only");
                        continue;
                    }
                    check(scalar == -1 || scalar == 0 || scalar == 1, "fixture ternary coefficient is not exact");
                    const unsigned code = scalar < 0 ? 3 : unsigned(scalar);
                    file.payload[offset + row * geometry.code_bytes_per_row + column / 4] |=
                        std::byte(code << (2 * (column % 4)));
                }
            }
            for (size_t i = 0; i < geometry.scale_bytes / 2; ++i)
                fixture::put_word(file.payload, offset + geometry.scale_offset + 2 * i, 0x3c00, 2);
        }
        file.root["objects"].push_back({{"id", id}, {"kind", "tensor"}, {"shape", shape},
            {"format", artifact::format_name(format)},
            {"layout", artifact::layout_name(layout)}, {"offset", offset}, {"bytes", geometry.bytes}});
        file.root["bindings"][id] = {{"object", id}};
        if (!use.empty()) file.root["uses"].push_back({{"parameter", id}, {"input", use}, {"activation_policy", "A16Only"}});
    }
    void resource(const std::string& role, const std::string& bytes) {
        const auto offset = file.payload.size();
        for (char c : bytes) file.payload.push_back(std::byte(c));
        file.root["objects"].push_back({{"id", role}, {"kind", "resource"}, {"encoding", "raw_bytes_v1"},
                                      {"offset", offset}, {"bytes", bytes.size()}});
        file.root["components"]["text"]["resources"][role] = role;
    }
    ModelFixture() {
        file.payload.clear();
        const Json config{
            {"architectures", {"Qwen3_5ForCausalLM"}}, {"model_type", "qwen3_5_text"},
            {"hidden_size", H}, {"vocab_size", 272}, {"num_hidden_layers", 1},
            {"max_position_embeddings", 4096}, {"tie_word_embeddings", false}, {"rms_norm_eps", Epsilon},
            {"layer_types", {"full_attention"}}, {"num_attention_heads", Q}, {"num_key_value_heads", K},
            {"head_dim", D}, {"intermediate_size", I}, {"rope_parameters", {
                {"rope_theta", 1e7}, {"partial_rotary_factor", .25}, {"mrope_section", {11, 11, 10}}}}};
        file.root = {{"components", {{"text", {{"config", config}}}}},
            {"objects", Json::array()}, {"bindings", Json::object()}, {"uses", Json::array()}};
        const auto zero = [](size_t) { return 0.; };
        tensor("text/token_embedding", {272, H}, [](size_t i) { return input(int(i / H), int(i % H)); });
        tensor("text/output_head", {272, H}, zero, "text/final_hidden");
        // Qwen's native unit-offset norm uses gain = 1 + stored weight.
        tensor("text/final_norm", {H}, zero);
        const std::string p = "text/layers/0/";
        tensor(p + "input_norm", {H}, zero);
        tensor(p + "post_attention_norm", {H}, zero);
        tensor(p + "attention/query", {D * Q, H}, [](size_t i) { return int(i % H) == int((i / H) % H) ? 1. : 0.; }, p + "mixer_input");
        tensor(p + "attention/key", {D * K, H}, [](size_t i) { return int(i % H) == int((i / H * 3) % H) ? 1. : 0.; }, p + "mixer_input");
        tensor(p + "attention/gate", {D * Q, H}, zero, p + "mixer_input");
        tensor(p + "attention/value", {D * K, H}, [](size_t i) { return int(i % H) == int((i / H * 5) % H) ? .5 : 0.; }, p + "mixer_input");
        tensor(p + "attention/query_norm", {D}, zero);
        tensor(p + "attention/key_norm", {D}, zero);
        // Tiny BF16 LinearAdd is outside the native finite registry. An exact
        // ternary identity admits its existing generic A16 Linear+residual path.
        tensor(p + "attention/output", {H, D * Q}, [](size_t i) { return i % (D * Q) == i / (D * Q) ? 1. : 0.; }, p + "attention/gated_output", QType::T2_G128_FP16);
        // The native Q6 FFN uses generic Linear+SiLU, admitting a small zero
        // block without asking a registered fused SwiGLU for an invalid shape.
        const auto combined = p + "mlp/combined";
        tensor(combined, {2 * I, H}, zero, {}, QType::Q6_G64_FP16);
        for (int half = 0; half < 2; ++half) {
            const auto id = p + (half ? "mlp/up" : "mlp/gate");
            file.root["bindings"][id] = {{"parts", Json::array({{{"object", combined},
                {"range", {half * I * H, (half + 1) * I * H}}}})}};
            file.root["uses"].push_back({{"parameter", id}, {"input", p + "ffn_input"},
                                        {"activation_policy", "A16Only"}});
        }
        tensor(p + "mlp/down", {H, I}, zero, p + "mlp/product", QType::T2_G128_FP16);
        Json vocab = Json::object(), added = Json::array(), decoder = Json::object();
        unsigned next = 256;
        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const unsigned cp = visible ? byte : next++;
            std::string token;
            if (cp < 128) token.push_back(char(cp));
            else { token.push_back(char(0xc0 | cp >> 6)); token.push_back(char(0x80 | (cp & 63))); }
            vocab[token] = byte;
        }
        const std::array specials{"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
                                  "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"};
        for (size_t i = 0; i < specials.size(); ++i) {
            Json token{{"id", 256 + i}, {"content", specials[i]}, {"special", true},
                       {"single_word", false}, {"lstrip", false}, {"rstrip", false}, {"normalized", false}};
            added.push_back(token); decoder[std::to_string(256 + i)] = token;
        }
        resource("tokenizer.json", Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}, {"added_tokens", added}}.dump());
        resource("tokenizer_config.json", Json{{"added_tokens_decoder", decoder}}.dump());
        resource("generation_config.json", Json{{"eos_token_id", {256, 258}}}.dump());
        resource("chat_template.jinja", "{{ messages }}");
        file.root["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}});
        file.write();
    }
};

std::vector<double> normalized(std::vector<double> values, int width) {
    for (size_t begin = 0; begin < values.size(); begin += width) {
        double sum = 0;
        for (int d = 0; d < width; ++d) sum += values[begin + d] * values[begin + d];
        const double scale = 1 / std::sqrt(sum / width + Epsilon);
        for (int d = 0; d < width; ++d) values[begin + d] = bf16(values[begin + d] * scale);
    }
    return values;
}
struct Oracle {
    std::vector<double> residual, q, k, v, rotated_q, rotated_k, output;
    Oracle() : residual(T * H), q(T * D * Q), k(T * D * K), v(T * D * K) {
        for (int t = 0; t < T; ++t) for (int d = 0; d < H; ++d) residual[t * H + d] = input(t, d);
        const auto h = normalized(residual, H);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < D * Q; ++i) q[t * D * Q + i] = h[t * H + i % H];
            for (int i = 0; i < D * K; ++i) {
                k[t * D * K + i] = h[t * H + i * 3 % H];
                v[t * D * K + i] = bf16(.5 * h[t * H + i * 5 % H]);
            }
        }
        q = normalized(q, D); k = normalized(k, D);
        rotated_q = rotate(q, Q); rotated_k = rotate(k, K);
        output = residual;
        // Output projection selects dimensions 0..H-1 of query head zero. Its
        // gate is exactly sigmoid(0)=1/2. Every accumulator below is FP64.
        for (int t = 0; t < T; ++t) {
            std::vector<double> logits(t + 1);
            for (int key = 0; key <= t; ++key)
                for (int d = 0; d < D; ++d)
                    logits[key] += rotated_q[t * D * Q + d] * rotated_k[key * D * K + d] / std::sqrt(double(D));
            const auto maximum = *std::max_element(logits.begin(), logits.end());
            double denominator = 0;
            for (auto& x : logits) denominator += x = std::exp(x - maximum);
            for (int d = 0; d < H; ++d) {
                double attention = 0;
                for (int key = 0; key <= t; ++key) attention += logits[key] / denominator * v[key * D * K + d];
                output[t * H + d] = bf16(output[t * H + d] + bf16(.5 * attention));
            }
        }
    }
    static std::vector<double> rotate(std::vector<double> values, int heads) {
        for (int t = 0; t < T; ++t) for (int h = 0; h < heads; ++h)
            for (int pair = 0; pair < 32; ++pair) {
                const double angle = (Position + t) * std::pow(1e7, -2. * pair / 64);
                const size_t a = size_t(t * heads + h) * D + pair, b = a + 32;
                const auto x = values[a], y = values[b];
                values[a] = bf16(x * std::cos(angle) - y * std::sin(angle));
                values[b] = bf16(x * std::sin(angle) + y * std::cos(angle));
            }
        return values;
    }
};

struct BundleStorage {
    DeviceArena arena{size_t(256) << 10};
    execution::PreparedLayerQueryStorage storage;
    explicit BundleStorage(int rows) {
        storage.query = arena.alloc(DType::BF16, {D, Q, rows});
        storage.key = arena.alloc(DType::BF16, {D, K, rows});
        storage.value = arena.alloc(DType::BF16, {D, K, rows});
        storage.gate = arena.alloc(DType::BF16, {D, Q, rows});
        storage.residual = arena.alloc(DType::BF16, {H, rows});
        storage.cache_positions = arena.alloc(DType::I32, {rows});
        storage.rope_positions = arena.alloc(DType::I32, {rows});
    }
};
struct Counters {
    unsigned projections = 0, projected_rows = 0, completions = 0;
    bool fail = false;
    static void projected(void* owner, const execution::CurrentLayerQueryFrame& frame) {
        auto& c = *static_cast<Counters*>(owner);
        check(frame.identity.model_layer == 0 && frame.identity.attention_layer == 0 && frame.identity.rank == 0,
              "projection hook reported a foreign native layer");
        ++c.projections; c.projected_rows += frame.query.ne[2];
        if (c.fail) throw std::runtime_error("injected projection-owner failure");
    }
    static void completed(void* owner, const execution::CurrentLayerQueryCompletion& frame) {
        auto& c = *static_cast<Counters*>(owner);
        check(frame.identity.model_layer == 0 && frame.evaluated_rows == T, "native completion missed full layer rows");
        ++c.completions;
    }
};

void run() {
    DeviceContext device(0);
    ModelFixture fixture;
    artifact::Reader reader(fixture.file.entry);
    auto model = qwen::materialize_model(qwen::plan_load(reader, {}, {}, qwen::rank_tiers(device)), device);
    const execution::Parameters parameters(*model);
    LayoutBuilder state_layout;
    qwen::DecoderStateSpec spec;
    spec.full_attention_layers = 1; spec.capacity = 64; spec.kv_heads = K; spec.attention_head_dim = D;
    spec.text_physical_page_groups = 1;
    const auto decoder_layout = qwen::plan_decoder_state(state_layout, spec);
    const auto linear_layout = plan_linear_attention_state_pool(state_layout, {1, 1, 1, 1, 1, 1, 1});
    DeviceArena state_arena(state_layout.finish(256));
    const DeviceSpan backing{state_arena.base(), state_arena.capacity()};
    qwen::DecoderState decoder(backing, decoder_layout);
    LinearAttentionStatePool unused_linear(backing, linear_layout);
    auto& pool = decoder.text_kv.page_pool();
    auto reservation = pool.reserve(1);
    check(reservation.has_value(), "fixture native page reservation failed");
    auto page = pool.materialize_one(*reservation);
    auto row = decoder.text_kv.execution_tables().acquire(0);
    const std::array pages{page.handle()};
    decoder.text_kv.execution_tables().publish(row.handle(), 0, pages, device.stream);
    pool.zero_pages(pages, device.stream);
    DeviceArena work(size_t(16) << 20);
    DeviceArena io_arena(4096);
    qwen::RoundState io;
    io.rope_delta = io_arena.alloc(DType::I32, {1});
    io.text_kv_table_row = io_arena.alloc(DType::I32, {1});
    const int zero = 0;
    CUDA_CHECK(cudaMemcpyAsync(io.text_kv_table_row.data, &zero, sizeof(zero), cudaMemcpyHostToDevice, device.stream));
    CUDA_CHECK(cudaMemcpyAsync(io.rope_delta.data, &zero, sizeof(zero), cudaMemcpyHostToDevice, device.stream));
    auto hidden_buffer = ninfer::test::to_device_bf16(std::vector<float>(H * T));
    Tensor hidden(hidden_buffer.p, DType::BF16, {H, T});
    execution::TextContext context(device, parameters, work, decoder.text_kv.execution_view(row),
        unused_linear, io, hidden, T, Position, {}, &decoder.text_kv);
    context.set_cache_position_shift(Position);
    Oracle oracle;
    std::vector<float> input_values(oracle.residual.begin(), oracle.residual.end());
    auto residual_buffer = ninfer::test::to_device_bf16(input_values);
    auto cache_buffer = ninfer::test::to_device_i32({0, 1, 2});
    auto rope_buffer = ninfer::test::to_device_i32({Position, Position + 1, Position + 2});
    const Tensor residual(residual_buffer.p, DType::BF16, {H, T});
    const Tensor cache(cache_buffer.p, DType::I32, {T}), rope(rope_buffer.p, DType::I32, {T});
    Counters counters;
    const execution::CurrentLayerQueryBoundary boundary{&counters, Counters::projected, Counters::completed};
    context.set_current_layer_query_boundary(&boundary);
    BundleStorage owned(T);
    execution::PreparedLayerQuery prepared({0, 0, 0}, owned.storage);
    context.project_query_attention(residual, cache, rope, prepared);
    device.synchronize();
    check(prepared.projected() && counters.projections == 1 && counters.projected_rows == T, "Query rows projected more than once");
    check_near("normalized Q", fetch(owned.storage.query), oracle.q);
    check_near("normalized K", fetch(owned.storage.key), oracle.k);
    check_near("native V", fetch(owned.storage.value), oracle.v);
    check_near("saved residual", fetch(owned.storage.residual), oracle.residual, 0);
    const auto cache_before = ninfer::test::from_device<uint8_t>(pool.plane(0).data, pool.plane(0).bytes());
    check(std::all_of(cache_before.begin(), cache_before.end(), [](uint8_t b) { return b == 0; }), "projection appended KV before selection");
    rejects([&] { context.project_query_attention(residual, cache, rope, prepared); }, "second projection accepted");
    context.consume_query_attention(prepared, io.text_kv_table_row, {T, T, false, false, true});
    device.synchronize();
    check(prepared.consumed() && counters.projections == 1 && counters.completions == 0, "consume projected again or claimed FFN completion");
    // FP64 sin/cos is the independent oracle. The absolute allowance covers
    // FP32 frequency/phase formation at positions around 2000 near cancellation.
    check_near("original-position Q", fetch(owned.storage.query), oracle.rotated_q, 3, 1e-3);
    check_near("original-position K", fetch(owned.storage.key), oracle.rotated_k, 3, 1e-3);
    check_near("causal attention residual", fetch(owned.storage.residual), oracle.output, 4);
    const auto consumed_q = fetch(owned.storage.query);
    const auto consumed_cache = ninfer::test::from_device<uint8_t>(pool.plane(0).data, pool.plane(0).bytes());
    rejects([&] { context.consume_query_attention(prepared, io.text_kv_table_row, {T, T}); }, "second attention consumption accepted");
    device.synchronize();
    check(fetch(owned.storage.query) == consumed_q, "second consumption rotated Q again");
    check(ninfer::test::from_device<uint8_t>(pool.plane(0).data, pool.plane(0).bytes()) == consumed_cache, "second consumption mutated KV");
    const auto physical = ninfer::test::from_device<int>(
        decoder.text_kv.execution_tables().row(row.handle()).data, 1).front();
    for (int kind = 0; kind < 2; ++kind) {
        const auto& plane = pool.plane(kind);
        const auto raw = ninfer::test::from_device<uint16_t>(plane.data, plane.bytes() / 2);
        std::vector<double> got(T * D * K);
        for (int t = 0; t < T; ++t) for (int h = 0; h < K; ++h) for (int d = 0; d < D; ++d) {
            const bool page_major = pool.geometry().device_plane_order == PagedKVPlaneOrder::PageMajor;
            const auto at = d * plane.nb[0] + t * plane.nb[1] +
                physical * plane.nb[page_major ? 3 : 2] + h * plane.nb[page_major ? 2 : 3];
            got[(t * K + h) * D + d] = bf16_to_f32(raw[size_t(at) / 2]);
        }
        check_near(kind ? "native stored V" : "native stored original-position K", got,
             kind ? oracle.v : oracle.rotated_k, 3, kind ? 1e-5 : 1e-3);
    }
    auto alias = owned.storage; alias.key = Tensor(alias.query.data, DType::BF16, {D, K, T});
    execution::PreparedLayerQuery bad_alias({0, 0, 0}, alias);
    rejects([&] { context.project_query_attention(residual, cache, rope, bad_alias); }, "aliased native bundle accepted");
    auto transient = owned.storage; transient.query = Tensor(work.base(), DType::BF16, {D, Q, T});
    execution::PreparedLayerQuery bad_workspace({0, 0, 0}, transient);
    rejects([&] { context.project_query_attention(residual, cache, rope, bad_workspace); }, "released workspace bundle accepted");
    execution::PreparedLayerQuery bad_rank({0, 0, 1}, owned.storage);
    rejects([&] { context.project_query_attention(residual, cache, rope, bad_rank); }, "foreign rank accepted");
    execution::PreparedLayerQuery bad_layer({1, 0, 0}, owned.storage);
    rejects([&] { context.project_query_attention(residual, cache, rope, bad_layer); }, "foreign model layer accepted");
    counters.fail = true;
    execution::PreparedLayerQuery failed({0, 0, 0}, owned.storage);
    bool injected = false;
    try { context.project_query_attention(residual, cache, rope, failed); }
    catch (const std::runtime_error& e) { injected = std::string(e.what()) == "injected projection-owner failure"; }
    device.synchronize(); counters.fail = false;
    check(injected && failed.failed(), "op-owner exception left bundle usable");
    rejects([&] { context.consume_query_attention(failed, io.text_kv_table_row, {T, T}); }, "failed bundle consumed");
    // All three projection chunks finish before any attention consumes them.
    // The native arena scopes may be reused; only Program-owned planes survive.
    pool.zero_pages(pages, device.stream); counters = {};
    std::vector<std::unique_ptr<BundleStorage>> chunks;
    std::vector<std::unique_ptr<execution::PreparedLayerQuery>> projected;
    for (int t = 0; t < T; ++t) {
        chunks.push_back(std::make_unique<BundleStorage>(1));
        projected.push_back(std::make_unique<execution::PreparedLayerQuery>(
            execution::CurrentLayerQueryIdentity{0, 0, 0}, chunks.back()->storage));
        context.project_query_attention(residual.slice(1, t, 1), cache.slice(0, t, 1),
            rope.slice(0, t, 1), *projected.back());
    }
    device.synchronize();
    const auto untouched = ninfer::test::from_device<uint8_t>(pool.plane(0).data, pool.plane(0).bytes());
    check(std::all_of(untouched.begin(), untouched.end(), [](uint8_t b) { return b == 0; }),
          "a projection chunk consumed attention before full Query preparation");
    for (int t = 0; t < T; ++t)
        context.consume_query_attention(*projected[t], io.text_kv_table_row,
            {uint32_t(t + 1), uint32_t(t + 1), false, false, true});
    device.synchronize();
    std::vector<double> partitioned;
    for (const auto& chunk : chunks) {
        const auto values = fetch(chunk->storage.residual);
        partitioned.insert(partitioned.end(), values.begin(), values.end());
    }
    check_near("partitioned native attention residual", partitioned, oracle.output, 4);
    check(counters.projections == T && counters.projected_rows == T && counters.completions == 0,
          "chunked Query reprojected rows or claimed premature layer completion");
    // A secondary native ordinary-path control, including the zero FFN and final
    // normalization, never substitutes for the independent oracle above.
    pool.zero_pages(pages, device.stream); counters = {};
    std::vector<int> ids(Position + T);
    ids[Position] = 0; ids[Position + 1] = 1; ids[Position + 2] = 2;
    (void)context.prefill_chunk(ids, Position, T, false);
    device.synchronize();
    check_near("ordinary native final hidden", fetch(hidden), normalized(oracle.output, H), 5);
    check(counters.projections == 1 && counters.projected_rows == T && counters.completions == 1,
          "ordinary native completion did not cover attention and FFN once");
    context.set_current_layer_query_boundary(nullptr);
    // Actual layer-major model primitives surround the saved projection path;
    // a native FFN/final norm does not require replaying the whole layer stack.
    pool.zero_pages(pages,device.stream);
    auto query_ids_buffer=ninfer::test::to_device_i32({0,1,2});
    const Tensor query_ids(query_ids_buffer.p,DType::I32,{T});
    auto staged_residual_buffer=ninfer::test::to_device_bf16(std::vector<float>(H*T));
    Tensor staged_residual(staged_residual_buffer.p,DType::BF16,{H,T});
    context.query_embed(query_ids,staged_residual);
    context.query_statistics(query_ids,Position);
    device.synchronize();
    check_near("layer-major native embedding",fetch(staged_residual),oracle.residual,0);
    BundleStorage staged(T);
    execution::PreparedLayerQuery staged_query({0,0,0},staged.storage);
    context.project_query_attention(staged_residual,cache,rope,staged_query);
    context.consume_query_attention(staged_query,io.text_kv_table_row,{T,T,false,false,true});
    context.query_post_mixer(0,staged.storage.residual);
    context.query_final_norm(staged.storage.residual,hidden);
    device.synchronize();
    check_near("layer-major native post-mixer/final hidden",fetch(hidden),normalized(oracle.output,H),5);
    auto logits_buffer=ninfer::test::to_device_f32(std::vector<float>(272*T));
    Tensor staged_logits(logits_buffer.p,DType::FP32,{272,T});
    context.query_head(hidden,staged_logits);
    device.synchronize();
    check_near("layer-major native head",fetch(staged_logits),std::vector<double>(272*T),0);
    rejects([&] { context.query_gdn_mixer(0,staged_residual); },"GDN primitive accepted full-attention layer");
    rejects([&] { context.query_statistics(query_ids,UINT32_MAX); },"overflowing Query statistics range accepted");
    // The finite Program execution owner exercises real whole-Query projection
    // before any consumption, with one-row native chunks and both tape tiers.
    // This P=0 fixture has no cold historical candidates and no GDN layer.
    const auto host_layout=plan_host_kv_page_layout(pool.geometry());
    kvmem::MemoryDescriptor descriptor;
    descriptor.identity={"ninfer","native-page-fixture-v1","small-qwen35","native-state-v1"};
    descriptor.layout={"ninfer.bf16.page.v1",1,64,host_layout.page_stride,256,{}};
    const std::array kinds{kvmem::PayloadPlaneKind::Key,kvmem::PayloadPlaneKind::Value};
    for (size_t i=0;i<kinds.size();++i) {
        const auto& plane=host_layout.planes.at(i);
        descriptor.layout.planes.push_back({0,kinds[i],plane.offset,plane.page_payload_bytes,1,0,0,0,K});
    }
    descriptor.capabilities={64,64,true,true,true,false,false,false};
    descriptor.validate();
    qwen::detail::NativeQueryActivationLimits limits{1u<<20,1u<<20,1u<<20,fixture.file.directory};
    execution::ExecutionCore core{device,parameters,work,unused_linear,nullptr,io,hidden,1,ProposalHead::Full};
    execution::PrefillContext native_context{core,decoder.text_kv.execution_view(row),{},decoder.text_kv,nullptr,nullptr,0,nullptr,nullptr};
    kvmem::PageSoftmaxCuda native_scorer(0);
    for (bool disk:{false,true}) {
        pool.zero_pages(pages,device.stream);
        kvmem::KvMemStoreConfig policy_config;
        policy_config.block_tokens=64;policy_config.select_budget=64;
        policy_config.sink_blocks=policy_config.recent_blocks=0;
        kvmem::KvMemStore policy(policy_config);
        kvmem::RawKvStore frozen({1,K*D,0,64});
        const kvmem::LayerwiseQueryIdentity identity{{true,{77,1},1,0,0,1},99,{0,T},{0,T}};
        kvmem::MemorySnapshot snapshot;snapshot.stamp=identity.history;
        kvmem::LayerwiseQueryRequest transaction(identity,kvmem::LayerwiseMemoryCatalog(descriptor,{{0,snapshot}}),
            policy,frozen,{{0,{0,Q,K,D,0.f},{64,64,64,0},{}}},0,[&]{return identity.history;});
        unsigned restores=0,tapped_rows=0;
        qwen::detail::NativeQueryRunnerBindings hooks;
        hooks.score=[&](const kvmem::RawKvStore& keys,kvmem::NativeCurrentLayerQuery q,const kvmem::QueryScoreFrame& frame) {
            return native_scorer.score_current_layer(keys,q,frame,device.stream);
        };
        hooks.restore=[&](uint32_t layer,const kvmem::LayerWorkingSetPlan& plan) {
            check(layer==0 && plan.plan.next.visible_tokens==0,"P=0 fixture invented historical restore rows");
            ++restores;return plan.plan.next;
        };
        hooks.layer_output=[&](uint32_t layer,uint64_t begin,const Tensor& residual,cudaStream_t producer) {
            check(layer==0 && begin==tapped_rows && residual.ne[1]==1 && restores==1,
                "native target block tap differs from actual completed chronological chunks");
            CUDA_CHECK(cudaStreamSynchronize(producer));
            const auto first=oracle.output.begin()+begin*H;
            check_near("native post-FFN target feature tap",fetch(residual),
                std::vector<double>(first,first+H),5);
            ++tapped_rows;
        };
        limits.host_bytes=disk?32u<<10:1u<<20;
        auto refused=limits;refused.host_bytes=1;
        rejects([&] { qwen::detail::NativeLayerwiseQueryExecution invalid(native_context,transaction,refused,hooks,Position); },
                "native runner exceeded explicit activation admission");
        qwen::detail::NativeLayerwiseQueryExecution runner(native_context,transaction,limits,hooks,Position);
        check(runner.disk_tapes()==disk,"native runner selected the wrong admitted tape tier");
        uint32_t projected=0,attended=0,steps=0;
        const std::array<TokenId,T> public_input{0,1,2};
        while (!runner.complete()) {
            check(++steps<64,"native finite runner failed to make bounded progress");
            const auto step=runner.advance(native_context,public_input);
            if (step.stage==qwen::detail::NativeQueryRunnerStage::Projection) projected+=step.rows;
            if (step.stage==qwen::detail::NativeQueryRunnerStage::Consumption) {
                check(projected==T && restores==1,"native runner consumed before whole-Query selection/restore");
                attended+=step.rows;
            }
        }
        check(projected==T && attended==T && tapped_rows==T && transaction.work().projected_rows==T &&
            transaction.work().attended_rows==T && transaction.work().completed_layers==1 &&
            transaction.phase()==kvmem::LayerwiseRequestPhase::AwaitingAcceptance,
            "native runner duplicated Query work or claimed owner publication");
        auto final_hidden=normalized(oracle.output,H);
        final_hidden.erase(final_hidden.begin(),final_hidden.end()-H);
        check_near(disk?"SSD native runner final hidden":"RAM native runner final hidden",fetch(runner.tail_hidden()),final_hidden,5);
        check_near(disk?"SSD native runner head":"RAM native runner head",fetch(runner.logits()),std::vector<double>(272),0);
        std::cout<<"native runner disk="<<disk<<" steps="<<steps<<" tape_peak="<<runner.activation_tape_peak_bytes()
                 <<" staging="<<runner.staging_bytes()<<" device="<<runner.device_bytes()<<'\n';
    }
    std::cout << "PASS prepared native attention: independent represented oracle, original positions, one-use and failures\n";
}
} // namespace

int main() {
    if (ninfer::test::cuda_unavailable()) return 77;
    try { run(); return 0; }
    catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
