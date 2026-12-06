#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/gguf/gguf_mxfp8.h"
#include "ops/linear/gguf/gguf_nvfp4.h"
#include "ops/linear/gguf/gguf_prefill_route.h"
#include "ops/common/device_route.h"
#include "core/device.h"
#include <cstdlib>
#include <string_view>

#include "core/graph_branch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "ops/linear/sm70/sm70_gemm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::gguf::mxfp8 {
bool enabled() {
    static const bool value=[] {
        const char* raw=std::getenv("NINFER_GGUF_PREFILL_MXFP8");
        if(raw==nullptr || std::string_view(raw)=="0")return false;
        if(std::string_view(raw)=="1")return true;
        throw std::invalid_argument("NINFER_GGUF_PREFILL_MXFP8 must be 0 or 1");
    }();
    return value;
}

std::size_t weight_image_bytes() {
    const auto schedule=device_route_schedule("gguf_prefill_mxfp8/weight-image",1);
    if (schedule=="10.5mib") return 21ULL<<19;
    if (schedule=="16mib") return 16ULL<<20;
    if (schedule=="32mib") return 32ULL<<20;
    return 64ULL<<20;
}

std::string prefill_route_key(GgmlType type, std::int32_t n, std::int32_t k,
                              PrefillEpilogue epilogue) {
    std::string_view format;
    for (const auto& f : kPrefillFormats) { if (f.type == type) { format = f.name; break; } }
    std::string_view suffix;
    switch (epilogue) {
    case PrefillEpilogue::F32: suffix = "f32"; break;
    case PrefillEpilogue::BF16: suffix = "bf16"; break;
    case PrefillEpilogue::Add: suffix = "bf16-add"; break;
    case PrefillEpilogue::Silu: suffix = "bf16-silu"; break;
    default: return {};
    }
    if (format.empty()) { return {}; }
    return std::string(kPrefillRoutePrefix) + std::string(format) + '/' +
           std::to_string(n) + 'x' + std::to_string(k) + '/' + std::string(suffix);
}

PrefillRoute prefill_route(GgmlType type, std::int32_t n, std::int32_t k,
                           std::int32_t tokens, PrefillEpilogue epilogue) {
    if (!enabled() || tokens < kMinColumns || !supported(type, k)) { return PrefillRoute::Q8; }
    if (!takes_tile(type, k, tokens)) { return PrefillRoute::Lt; }
    // Lt entries are measured exact-width choices; other devices and widths
    // retain their existing tile/Q8 routes.
    if (tokens == 512 && n > 0) {
        const auto key = prefill_route_key(type, n, k, epilogue);
        if (!key.empty() && device_route_schedule(key, tokens) == "lt") {
            return PrefillRoute::Lt;
        }
    }
    // The alternate integer matrix route requires whole output-row tiles. Never
    // let a profile extend a candidate's mathematical or implementation domain.
    if (n > 0 && n % 128 == 0 && has_matrix_kernel(type)) {
        const std::string key = prefill_route_key(type, n, k, epilogue);
        if (!key.empty() && device_route_schedule(key, tokens) == "q8") {
            return PrefillRoute::Q8;
        }
    }
    return PrefillRoute::Tile;
}

std::string prefill_profile_signature(std::span<const int> devices) {
    if (!enabled()) { return {}; }
    std::string result = "mxfp8-e4m3-e8m0-bf16-store-add-profile-v3\n";
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        const DeviceBinding binding(devices[rank]);
        result += "rank=" + std::to_string(rank) + '\n';
        const auto profile = installed_device_route_profile();
        if (!profile) { continue; }
        for (const auto& [key, bands] : profile->routes) {
            if (!key.starts_with(kPrefillRoutePrefix)) { continue; }
            result += std::to_string(key.size()) + ':' + key + '=';
            for (const auto& band : bands) {
                result += std::to_string(band.last) + ':' +
                          std::to_string(band.schedule.size()) + ':' + band.schedule + ';';
            }
            result += '\n';
        }
    }
    return result;
}
} // namespace ninfer::ops::gguf::mxfp8

namespace ninfer::ops::detail {
namespace {

// Rows the dequantize-and-GEMM route converts per pass for a type with no integer kernel.
constexpr std::size_t kDequantizedScratchBytes = std::size_t{16} << 20;
// Up to this many columns such a type loops the vector kernel instead: those are decode and verify
// batches, captured in graphs, where a cuBLAS call is best avoided.
constexpr std::int32_t kDequantizedVectorColumns = 64;
// The widest stream-k fixup plane any launch can ask for: one 128 x 128 FP32 tile per SM.
constexpr std::size_t kFixupTileBytes = 128 * 128 * sizeof(float);

std::int64_t row_bytes(const Weight& w) {
    const auto block = gguf_block_shape(w.qtype);
    return std::int64_t(w.k / block.elements) * block.bytes;
}

// Whether a product of `rows` rows takes the integer matrix kernel. The kernel runs whole 128-row
// tiles; a matrix of fewer or other rows (Qwen4-35B-A3B's Gated DeltaNet a and b projections, 32
// value heads) takes the route of a type without the kernel, as does IQ1_M.
bool matrix_kernel(QType qtype, std::int32_t rows) {
    return gguf::has_matrix_kernel(gguf_type(qtype)) && rows % 128 == 0;
}

bool matrix_kernel(const Weight& w) { return matrix_kernel(w.qtype, w.n); }

void check_capture(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("gguf vector branches: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

// Whether the current device is sm_90 or newer. Graph branches of the vector products pay there
// (an RTX 5090: Qwen3.8-27B IQ3_S +1.5%, Inkling 2 +1.2% decode) and cost below it (an RTX 3090:
// Inkling 2 -2.6% and -4.0% in the two orders).
bool branches_pay() {
    int device = 0, major = 0;
    check_capture(cudaGetDevice(&device), "cudaGetDevice");
    check_capture(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                  "cudaDeviceGetAttribute");
    return major >= 9;
}

// Launches on a capturing stream of an sm_90+ device as parallel branches of its graph: each
// branch starts from the nodes the stream's next node would have depended on, and after join() the
// stream's next node depends on the last nodes of every branch. Elsewhere the branches run in
// order.
class CaptureBranches {
public:
    explicit CaptureBranches(cudaStream_t stream) : stream_(stream) {
        active_ = capturing(stream) && branches_pay();
        if (active_) { base_ = capture_dependencies(stream); }
    }
    [[nodiscard]] bool active() const noexcept { return active_; }
    // Before each branch after the first.
    void next() {
        if (!active_) { return; }
        keep_leaves();
        set_capture_dependencies(stream_, base_);
    }
    void join() {
        if (!active_) { return; }
        keep_leaves();
        std::sort(leaves_.nodes.begin(), leaves_.nodes.end());
        leaves_.nodes.erase(std::unique(leaves_.nodes.begin(), leaves_.nodes.end()),
                            leaves_.nodes.end());
        set_capture_dependencies(stream_, leaves_);
    }

private:
    void keep_leaves() {
        const CaptureDependencies last = capture_dependencies(stream_);
        leaves_.nodes.insert(leaves_.nodes.end(), last.nodes.begin(), last.nodes.end());
    }

    cudaStream_t stream_;
    bool active_ = false;
    CaptureDependencies base_, leaves_;
};

// Columns up to which a call of these products takes the vector kernels: the narrowest type's.
std::int32_t vector_columns(std::span<const GgufProduct> products) {
    int columns = gguf::kMaxTypeVectorColumns;
    for (const auto& p : products) {
        columns = std::min(columns, gguf::vector_columns(gguf_type(p.weight->qtype)));
    }
    return columns;
}

// A matrix product refused for its geometry (rows not whole 128-row tiles, for instance) names
// the problem, so a report shows which projection it was.
[[noreturn]] void refuse_matrix(const std::invalid_argument& e, const Weight& w, std::int32_t t) {
    throw std::invalid_argument(std::string(e.what()) + ": [" + std::to_string(w.n) + ", " +
                                std::to_string(w.k) + "] at T=" + std::to_string(t));
}

gguf::Epilogue bridge_epilogue(GgufEpilogue epilogue) {
    switch (epilogue) {
    case GgufEpilogue::Store: return gguf::Epilogue::Store;
    case GgufEpilogue::Accumulate: return gguf::Epilogue::Accumulate;
    case GgufEpilogue::GateProduct: return gguf::Epilogue::GateProduct;
    }
    throw std::invalid_argument("gguf: invalid epilogue");
}

// The destination of columns [first, ...) of a product.
gguf::VectorOutput output(const GgufProduct& p, std::int32_t first) {
    gguf::VectorOutput out;
    out.epilogue = bridge_epilogue(p.epilogue);
    if (p.f32 != nullptr) {
        out.f32           = p.f32 + std::int64_t(first) * p.f32_rows + p.row;
        out.column_stride = p.f32_rows;
    } else {
        out.bf16 = static_cast<__nv_bfloat16*>(p.out->data) + std::int64_t(first) * p.out->ne[0] +
                   p.row;
        out.column_stride = p.out->ne[0];
    }
    if (p.epilogue == GgufEpilogue::GateProduct) {
        out.gate               = p.gate + std::int64_t(first) * p.weight->n;
        out.gate_column_stride = p.weight->n;
        out.activation         = p.activation;
    }
    return out;
}

void require_activation(const Tensor& x, const char* label) {
    if (x.dtype != DType::BF16 || x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || x.data == nullptr) {
        throw std::invalid_argument(std::string(label) + ": x must be contiguous BF16 [K,T]");
    }
}

void require_product(const Tensor& x, const GgufProduct& p) {
    require_gguf(*p.weight, "gguf product");
    if (p.weight->k != x.ne[0]) { throw std::invalid_argument("gguf product: K differs from x"); }
    if (p.f32 != nullptr) {
        if (p.row < 0 || p.row + p.weight->n > p.f32_rows) {
            throw std::invalid_argument("gguf product: rows exceed the FP32 plane");
        }
        return;
    }
    if (p.out == nullptr || p.out->dtype != DType::BF16 || !p.out->is_contiguous() ||
        p.out->ne[1] != x.ne[1] || p.row < 0 || p.row + p.weight->n > p.out->ne[0]) {
        throw std::invalid_argument("gguf product: rows exceed the BF16 destination");
    }
    if (p.epilogue == GgufEpilogue::GateProduct && p.gate == nullptr) {
        throw std::invalid_argument("gguf product: the gate product needs its gate plane");
    }
}

std::size_t fixup_bound() {
    return std::size_t(gguf::multiprocessor_count()) * kFixupTileBytes;
}

// The destination of rows [first, ...) of an output.
gguf::VectorOutput from_row(gguf::VectorOutput out, std::int32_t first) {
    if (out.bf16 != nullptr) { out.bf16 += first; }
    if (out.f32 != nullptr) { out.f32 += first; }
    if (out.gate != nullptr) { out.gate += first; }
    return out;
}

// Workspace of sm70_project for `products` products of up to `rows` rows over `t` columns.
std::size_t sm70_project_bytes(std::size_t products, std::int32_t rows, std::int32_t k,
                               std::int32_t t) {
    const std::size_t slab = static_cast<std::size_t>(detail::sm70::slab_rows(rows, k));
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(slab * t * sizeof(float));
    (void)layout.alloc_bytes(slab * k * sizeof(__half));
    for (std::size_t i = 0; i < products; ++i) {
        (void)layout.alloc_bytes(std::size_t(k) * t * 2);
        (void)layout.alloc_bytes(detail::sm70::activation_bytes(k, t));
    }
    return layout.peak_bytes(1);
}

// sm_70 (ops/linear/sm70): every product converts its activation to FP16 once per input gather,
// dequantizes its weight to FP16 a slab of rows at a time and multiplies each slab through cuBLAS
// into an FP32 plane of the slab's rows, which the product's epilogue then stores.
void sm70_project(const Tensor& x, std::span<const GgufProduct> products, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    const std::int32_t k    = x.ne[0];
    const std::int32_t t    = x.ne[1];
    const auto* xb          = static_cast<const __nv_bfloat16*>(x.data);
    std::int32_t widest = 0;
    for (const auto& p : products) { widest = std::max(widest, p.weight->n); }
    const std::size_t widest_slab = static_cast<std::size_t>(detail::sm70::slab_rows(widest, k));
    auto* plane =
        static_cast<float*>(workspace.alloc_bytes(widest_slab * t * sizeof(float)).data);
    auto* weights =
        static_cast<__half*>(workspace.alloc_bytes(widest_slab * k * sizeof(__half)).data);

    struct Activation {
        const std::int32_t* columns;
        const __half* data;
    };

    std::vector<Activation> activations;
    for (const auto& p : products) {
        const Weight& w = *p.weight;
        auto found = std::find_if(activations.begin(), activations.end(), [&](const Activation& a) {
            return a.columns == w.input_columns;
        });
        if (found == activations.end()) {
            const __nv_bfloat16* source = xb;
            if (w.input_columns != nullptr) {
                auto* gathered =
                    static_cast<__nv_bfloat16*>(workspace.alloc_bytes(std::size_t(k) * t * 2).data);
                gguf::gather_columns(xb, k, t, w.input_columns, gathered, stream);
                source = gathered;
            }
            auto* converted = static_cast<__half*>(
                workspace.alloc_bytes(detail::sm70::activation_bytes(k, t)).data);
            detail::sm70::convert_activation(source, k, t, converted, stream);
            activations.push_back({w.input_columns, converted});
            found = activations.end() - 1;
        }
        const auto type         = gguf_type(w.qtype);
        const bool direct       = p.f32 != nullptr && p.epilogue == GgufEpilogue::Store;
        const std::int32_t slab = detail::sm70::slab_rows(w.n, k);
        for (std::int32_t first = 0; first < w.n; first += slab) {
            const std::int32_t count = std::min(slab, w.n - first);
            gguf::dequantize_rows(type, static_cast<const char*>(w.qdata) + first * row_bytes(w),
                                  row_bytes(w), k, nullptr, count, weights, k, stream);
            if (direct) {
                detail::sm70::gemm(weights, count, k, found->data, t, p.f32 + p.row + first,
                                   p.f32_rows, stream);
            } else {
                detail::sm70::gemm(weights, count, k, found->data, t, plane, count, stream);
                gguf::store_plane(plane, count, count, t, from_row(output(p, 0), first), stream);
            }
        }
    }
}

// Whether the product's vector kernel at t columns reads the transposed activation (PTQ1_0's lane
// kernel).
bool transposed(const Weight& w, std::int32_t t) {
    return gguf::vector_activation_transposed(gguf_type(w.qtype), t);
}

} // namespace

gguf::GgmlType gguf_type(QType format) {
    switch (format) {
    case QType::GGUF_Q8_0: return gguf::GgmlType::Q8_0;
    case QType::GGUF_Q2_K: return gguf::GgmlType::Q2_K;
    case QType::GGUF_Q3_K: return gguf::GgmlType::Q3_K;
    case QType::GGUF_Q4_K: return gguf::GgmlType::Q4_K;
    case QType::GGUF_Q5_K: return gguf::GgmlType::Q5_K;
    case QType::GGUF_Q6_K: return gguf::GgmlType::Q6_K;
    case QType::GGUF_IQ2_XXS: return gguf::GgmlType::IQ2_XXS;
    case QType::GGUF_IQ2_XS: return gguf::GgmlType::IQ2_XS;
    case QType::GGUF_IQ2_S: return gguf::GgmlType::IQ2_S;
    case QType::GGUF_IQ3_XXS: return gguf::GgmlType::IQ3_XXS;
    case QType::GGUF_IQ3_S: return gguf::GgmlType::IQ3_S;
    case QType::GGUF_IQ1_S: return gguf::GgmlType::IQ1_S;
    case QType::GGUF_IQ1_M: return gguf::GgmlType::IQ1_M;
    case QType::GGUF_IQ4_NL: return gguf::GgmlType::IQ4_NL;
    case QType::GGUF_IQ4_XS: return gguf::GgmlType::IQ4_XS;
    case QType::GGUF_Q4_0:
        return gguf::GgmlType::Q4_0;
    case QType::GGUF_Q5_0:
        return gguf::GgmlType::Q5_0;
    case QType::GGUF_Q2_0:
        return gguf::GgmlType::Q2_0;
    case QType::GGUF_MXFP4: return gguf::GgmlType::MXFP4;
    case QType::GGUF_NVFP4: return gguf::GgmlType::NVFP4;
    case QType::GGUF_PTQ1_0: return gguf::GgmlType::PTQ1_0;
    default: break;
    }
    throw std::invalid_argument("gguf: not a GGUF block format");
}

void require_gguf(const Weight& w, const char* label) {
    const auto block = gguf_block_shape(w.qtype);
    if (!is_gguf(w.qtype) || w.layout != QuantLayout::GgufBlocks || w.qdata == nullptr ||
        w.n <= 0 || w.k <= 0 || w.k % block.elements != 0 || w.k % 32 != 0) {
        throw std::invalid_argument(std::string(label) +
                                    ": expected a resident GGUF matrix over whole blocks");
    }
}

static std::size_t gguf_project_workspace_impl(std::span<const GgufShape> shapes,
                                         std::int32_t min_tokens, std::int32_t max_tokens,
                                         bool add_only) {
    if (shapes.empty() || min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("gguf workspace: invalid products or token interval");
    }
    const std::int32_t k = shapes.front().k;
    std::vector<int> layouts;
    std::size_t rows = 0;
    bool dequantized = false;
    for (const GgufShape& shape : shapes) {
        const auto block = gguf_block_shape(shape.qtype);
        if (!is_gguf(shape.qtype) || shape.rows <= 0 || shape.k != k || k <= 0 ||
            k % block.elements != 0 || k % 32 != 0) {
            throw std::invalid_argument("gguf workspace: unsupported product geometry");
        }
        const auto type = gguf_type(shape.qtype);
        if (matrix_kernel(shape.qtype, shape.rows)) {
            const int layout = gguf::matrix_activation_layout(type);
            if (std::find(layouts.begin(), layouts.end(), layout) == layouts.end()) {
                layouts.push_back(layout);
            }
        } else {
            dequantized = true;
        }
        rows = std::max<std::size_t>(rows, shape.rows);
    }
    if (gguf::mxfp8::enabled() && !gguf::nvfp4_enabled() &&
        !detail::sm70::takes(max_tokens)) {
        std::size_t widest = 0;
        for (int t = min_tokens; t <= max_tokens; ++t) {
            WorkspaceLayoutBuilder layout;
            if (t <= gguf::kMaxVectorColumns) {
                for (const auto& shape : shapes) {
                    (void)shape;
                    (void)layout.alloc_bytes(gguf::vector_activation_bytes(k,t));
                }
            } else {
                struct Routes { bool q8=false, tile=false, lt=false; };
                std::vector<Routes> choices;
                std::size_t plane_rows=0, mx_bytes=0;
                bool fixup=false, decode=false;
                for (const auto& shape : shapes) {
                    Routes r;
                    // Shapes do not describe the output. Bound every supported
                    // epilogue, including generic FP32/GELU products (Other).
                    for (auto epi : {gguf::mxfp8::PrefillEpilogue::F32,
                                     gguf::mxfp8::PrefillEpilogue::BF16,
                                     gguf::mxfp8::PrefillEpilogue::Add,
                                     gguf::mxfp8::PrefillEpilogue::Silu,
                                     gguf::mxfp8::PrefillEpilogue::Other}) {
                        if (add_only && epi!=gguf::mxfp8::PrefillEpilogue::Add) continue;
                        const auto route=gguf::mxfp8::prefill_route(
                            gguf_type(shape.qtype),shape.rows,k,t,epi);
                        r.q8 |= route==gguf::mxfp8::PrefillRoute::Q8;
                        r.tile |= route==gguf::mxfp8::PrefillRoute::Tile;
                        r.lt |= route==gguf::mxfp8::PrefillRoute::Lt;
                    }
                    choices.push_back(r);
                    if (r.q8 || r.lt) plane_rows=std::max(plane_rows,std::size_t(shape.rows));
                    if (r.q8) {
                        fixup |= gguf::has_matrix_kernel(gguf_type(shape.qtype));
                        decode |= !gguf::has_matrix_kernel(gguf_type(shape.qtype));
                    }
                    // The public capacity query has no output pointer. Even a
                    // whole-BF16 shape needs the FP32 fallback when its base
                    // address is not 16-byte aligned.
                    if (r.lt) mx_bytes=std::max(mx_bytes,
                        gguf::mxfp8::scratch_bytes(k,shape.rows,t));
                }
                if (plane_rows) (void)layout.alloc_bytes(plane_rows*t*sizeof(float));
                if (fixup) (void)layout.alloc_bytes(fixup_bound());
                if (mx_bytes) (void)layout.alloc_bytes(mx_bytes);
                if (decode) {
                    (void)layout.alloc_bytes(gguf::vector_activation_bytes(k,gguf::kMaxVectorColumns));
                    (void)layout.alloc_bytes(kDequantizedScratchBytes);
                }
                for (std::size_t i=0;i<shapes.size();++i) {
                    const auto type=gguf_type(shapes[i].qtype);
                    const auto r=choices[i];
                    if (r.tile) (void)layout.alloc_bytes(gguf::mxfp8::tile_activation_bytes(k,t));
                    if (r.lt) (void)layout.alloc_bytes(gguf::mxfp8::activation_bytes(k,t));
                    if (r.q8 && gguf::has_matrix_kernel(type))
                        (void)layout.alloc_bytes(gguf::matrix_activation_bytes(gguf::matrix_padded_k(k),t));
                    if (r.q8 && !gguf::has_matrix_kernel(type) && t>kDequantizedVectorColumns)
                        (void)layout.alloc_bytes(std::size_t(k)*t*2);
                }
            }
            widest=std::max(widest,layout.peak_bytes(1));
        }
        return widest;
    }
    // Every product may carry its own input gather, so each may quantize its own activation.
    const std::size_t activations = shapes.size();
    std::size_t widest            = 0;
    if (detail::sm70::takes(max_tokens)) {
        widest = sm70_project_bytes(activations, static_cast<std::int32_t>(rows), k, max_tokens);
    }
    std::int32_t vector = gguf::kMaxTypeVectorColumns;
    for (const GgufShape& shape : shapes) {
        vector = std::min(vector, gguf::vector_columns(gguf_type(shape.qtype)));
    }
    if (min_tokens <= vector) {
        const std::int32_t t = std::min(max_tokens, vector);
        WorkspaceLayoutBuilder layout;
        for (std::size_t i = 0; i < activations; ++i) {
            (void)layout.alloc_bytes(gguf::vector_activation_bytes(k, t));
        }
        widest = std::max(widest, layout.peak_bytes(1));
    }
    if (max_tokens > vector) {
        const std::int32_t t = max_tokens;
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc_bytes(rows * t * sizeof(float));
        (void)layout.alloc_bytes(fixup_bound());
        if (dequantized) {
            (void)layout.alloc_bytes(gguf::vector_activation_bytes(k, gguf::kMaxVectorColumns));
            (void)layout.alloc_bytes(kDequantizedScratchBytes);
        }
        for (std::size_t i = 0; i < std::max<std::size_t>(layouts.size(), 1) * activations; ++i) {
            (void)layout.alloc_bytes(gguf::matrix_activation_bytes(gguf::matrix_padded_k(k), t));
        }
        if (dequantized) { (void)layout.alloc_bytes(std::size_t(k) * t * 2); }
        widest = std::max(widest, layout.peak_bytes(1));
    }
    // The old capacity remains the bound for mixed supported/fallback products. Add the
    // caller-owned MXFP8 activations and one reusable slab, including arena alignment.
    if (gguf::mxfp8::enabled() && max_tokens >= gguf::mxfp8::kMinColumns) {
        std::size_t scratch=0, count=0;
        for(const auto& shape:shapes) {
            if(gguf::mxfp8::supported(gguf_type(shape.qtype),shape.k)) {
                ++count;
                bool lt512 = false;
                if (min_tokens <= 512 && max_tokens >= 512) {
                    for (auto epi : gguf::mxfp8::kPrefillEpilogues) {
                        lt512 |= gguf::mxfp8::prefill_route(gguf_type(shape.qtype),
                            shape.rows, shape.k, 512, epi) == gguf::mxfp8::PrefillRoute::Lt;
                    }
                }
                if(max_tokens>=1024 || lt512)scratch=std::max(scratch,gguf::mxfp8::scratch_bytes(k,shape.rows,max_tokens));
            }
        }
        std::size_t activation=gguf::mxfp8::activation_bytes(k,max_tokens);
        if(min_tokens<1024)activation=std::max(activation,gguf::mxfp8::tile_activation_bytes(k,std::min(max_tokens,1023)));
        if(count)widest+=scratch+count*activation+(count+1)*256;
    }
    if (gguf::nvfp4_enabled() && max_tokens >= 129) {
        constexpr auto form = gguf::LtForm::Nvfp4;
        std::size_t scratch = 0, count = 0;
        for (const auto& shape : shapes) {
            if (gguf::has_lt_product(gguf_type(shape.qtype), shape.k, form)) {
                ++count;
                scratch = std::max(scratch, gguf::lt_planned_scratch_bytes(k, shape.rows, max_tokens, false, form));
            }
        }
        if (count) widest += scratch + count * gguf::lt_activation_bytes(k, max_tokens, form) + (count+1)*256;
    }
    return widest;
}

std::size_t gguf_project_workspace_bytes(std::span<const GgufShape> shapes,
                                         std::int32_t min_tokens,std::int32_t max_tokens) {
    return gguf_project_workspace_impl(shapes,min_tokens,max_tokens,false);
}
std::size_t gguf_linear_add_workspace_bytes(const GgufShape& shape,
                                           std::int32_t first,std::int32_t last) {
    // LinearAdd fixes the epilogue, but not the residual's base alignment.
    return gguf_project_workspace_impl({&shape,1},first,last,true);
}

void gguf_vector_project(std::span<const GgufVectorProduct> products, std::int32_t t,
                         cudaStream_t stream) {
    for (const auto& p : products) {
        require_gguf(*p.weight, "gguf vector product");
        if (p.branch != nullptr && p.out.epilogue != gguf::Epilogue::Store) {
            throw std::invalid_argument("gguf vector product: a branch takes Store products only");
        }
    }
    if (std::any_of(products.begin(), products.end(),
                    [](const GgufVectorProduct& p) { return p.branch != nullptr; })) {
        const CaptureDependencies from =
            capturing(stream) ? capture_dependencies(stream) : CaptureDependencies{};
        std::vector<GgufVectorProduct> line, forked;
        for (const auto& p : products) { (p.branch == nullptr ? line : forked).push_back(p); }
        gguf_vector_project(line, t, stream);
        while (!forked.empty()) {
            GraphBranch* branch = forked.front().branch;
            std::vector<GgufVectorProduct> mine, rest;
            for (const auto& p : forked) { (p.branch == branch ? mine : rest).push_back(p); }
            for (auto& p : mine) { p.branch = nullptr; }
            branch->fork(stream, from, [&] { gguf_vector_project(mine, t, stream); });
            forked.swap(rest);
        }
        return;
    }
    const auto same = [](const Weight& a, const Weight& b) {
        return a.qtype == b.qtype && a.k == b.k && row_bytes(a) == row_bytes(b);
    };
    const auto launch = [&](const Weight& w, std::span<const gguf::VectorJob> jobs) {
        for (std::size_t i = 0; i < jobs.size(); i += gguf::kMaxVectorJobs) {
            const std::size_t n = std::min<std::size_t>(gguf::kMaxVectorJobs, jobs.size() - i);
            gguf::vector_products(gguf_type(w.qtype), row_bytes(w), w.k, jobs.subspan(i, n), t,
                                  stream);
        }
    };
    struct Group {
        const Weight* weight;
        std::vector<gguf::VectorJob> jobs;
        std::int64_t rows = 0;
    };
    std::vector<bool> taken(products.size(), false);
    for (std::size_t begin = 0; begin < products.size();) {
        // A product whose epilogue reads an output launches alone, in its place.
        if (products[begin].out.epilogue != gguf::Epilogue::Store) {
            const Weight& w = *products[begin].weight;
            const gguf::VectorJob job{w.qdata, w.n, products[begin].activation, products[begin].out};
            launch(w, {&job, 1});
            ++begin;
            continue;
        }
        // The Store products up to the next one write disjoint outputs and read only activations,
        // so their order is free: those of one block type, K and row size share launches, and in a
        // graph captured on an sm_90+ device the groups run as parallel branches, the fewest rows
        // first.
        std::size_t end = begin;
        while (end < products.size() && products[end].out.epilogue == gguf::Epilogue::Store) {
            ++end;
        }
        std::vector<Group> groups;
        for (std::size_t first = begin; first < end; ++first) {
            if (taken[first]) { continue; }
            Group& group = groups.emplace_back(Group{products[first].weight, {}});
            for (std::size_t i = first; i < end; ++i) {
                const auto& p = products[i];
                if (taken[i] || !same(*group.weight, *p.weight)) { continue; }
                taken[i] = true;
                group.jobs.push_back({p.weight->qdata, p.weight->n, p.activation, p.out});
                group.rows += p.weight->n;
            }
        }
        if (groups.size() == 1) {
            launch(*groups.front().weight, groups.front().jobs);
        } else {
            // Branches start with the fewest rows; elsewhere the groups keep their order.
            CaptureBranches branches(stream);
            if (branches.active()) {
                std::stable_sort(groups.begin(), groups.end(),
                                 [](const Group& a, const Group& b) { return a.rows < b.rows; });
            }
            for (std::size_t g = 0; g < groups.size(); ++g) {
                if (g > 0) { branches.next(); }
                launch(*groups[g].weight, groups[g].jobs);
            }
            branches.join();
        }
        begin = end;
    }
}

void gguf_project(const Tensor& x, std::span<const GgufProduct> products,
                  WorkspaceArena& workspace, cudaStream_t stream, const void* quantized_x,
                  LinearPolicy policy) {
    require_activation(x, "gguf product");
    if (products.empty()) { return; }
    for (const auto& p : products) { require_product(x, p); }
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];
    const auto* xb       = static_cast<const __nv_bfloat16*>(x.data);
    auto scope           = workspace.scope();

    if (detail::sm70::takes(t)) {
        sm70_project(x, products, workspace, stream);
        return;
    }

    if (t <= vector_columns(products)) {
        struct Activation {
            const std::int32_t* columns;
            bool transposed;
            const void* data;
        };
        std::vector<Activation> activations;
        if (quantized_x != nullptr) {
            activations.push_back({nullptr, transposed(*products.front().weight, t), quantized_x});
        }
        std::vector<GgufVectorProduct> queued;
        queued.reserve(products.size());
        for (const auto& p : products) {
            const Weight& w  = *p.weight;
            const bool lanes = transposed(w, t);
            auto found       = std::find_if(activations.begin(), activations.end(),
                                            [&](const Activation& a) {
                                                return a.columns == w.input_columns &&
                                                       a.transposed == lanes;
                                            });
            if (found == activations.end()) {
                void* data = workspace.alloc_bytes(gguf::vector_activation_bytes(k, t)).data;
                gguf::quantize_vector_activation(xb, k, t, w.input_columns, data, stream, lanes);
                activations.push_back({w.input_columns, lanes, data});
                found = activations.end() - 1;
            }
            // Only the caller's activation outlives this call, as a branch needs it to.
            GraphBranch* branch = found->data == quantized_x && p.f32 == nullptr &&
                                          p.epilogue == GgufEpilogue::Store
                                      ? p.branch
                                      : nullptr;
            queued.push_back({&w, found->data, output(p, 0), branch});
        }
        gguf_vector_project(queued, t, stream);
        return;
    }

    struct Activation {
        int layout;
        const std::int32_t* columns;
        void* data;
    };
    std::vector<Activation> activations;
    // Compute a product's route once, and use the same decision for workspace
    // planning and execution. Q8 is a complete fallback, not a request for Lt.
    std::vector<gguf::mxfp8::PrefillRoute> mx_routes;
    std::size_t mx_bytes=0;
    if (gguf::mxfp8::enabled() && t >= gguf::mxfp8::kMinColumns) {
      mx_routes.reserve(products.size());
      for (const auto& p : products) {
        using E = gguf::mxfp8::PrefillEpilogue;
        E epilogue = E::Other;
        if (p.epilogue == GgufEpilogue::Store) { epilogue = p.f32 ? E::F32 : E::BF16; }
        else if (!p.f32 && p.epilogue == GgufEpilogue::Accumulate) { epilogue = E::Add; }
        else if (!p.f32 && p.epilogue == GgufEpilogue::GateProduct &&
                 p.activation == gguf::GateActivation::Silu) { epilogue = E::Silu; }
        const auto route = gguf::mxfp8::prefill_route(gguf_type(p.weight->qtype),p.weight->n,k,t,epilogue);
        mx_routes.push_back(route);
        if (route == gguf::mxfp8::PrefillRoute::Lt) {
            mx_bytes=std::max(mx_bytes,gguf::mxfp8::takes_bf16_output(output(p,0))
                ?gguf::mxfp8::bf16_scratch_bytes(k,p.weight->n)
                :gguf::mxfp8::scratch_bytes(k,p.weight->n,t));
        }
      }
    }
    std::int32_t plane_rows=0;
    bool needs_fixup=false, dequantized=false;
    for (std::size_t i=0;i<products.size();++i) {
        const auto& p=products[i];
        const auto route=mx_routes.empty()?gguf::mxfp8::PrefillRoute::Q8:mx_routes[i];
        if (route==gguf::mxfp8::PrefillRoute::Tile ||
            (route==gguf::mxfp8::PrefillRoute::Lt && gguf::mxfp8::takes_bf16_output(output(p,0)))) continue;
        const bool direct=p.f32!=nullptr && p.epilogue==GgufEpilogue::Store;
        if (!direct) plane_rows=std::max(plane_rows,p.weight->n);
        if (route==gguf::mxfp8::PrefillRoute::Q8) {
            needs_fixup |= matrix_kernel(*p.weight);
            dequantized |= !matrix_kernel(*p.weight);
            // matrix_product_bf16 uses plane as its stream-k output scratch.
            if (p.f32==nullptr && matrix_kernel(*p.weight))
                plane_rows=std::max(plane_rows,p.weight->n);
        }
    }
    auto* plane=plane_rows?static_cast<float*>(workspace.alloc_bytes(std::size_t(plane_rows)*t*sizeof(float)).data):nullptr;
    void* fixup=needs_fixup?workspace.alloc_bytes(fixup_bound()).data:nullptr;
    void* mx_scratch=mx_bytes?workspace.alloc_bytes(mx_bytes).data:nullptr;
    constexpr auto fp4_form = gguf::LtForm::Nvfp4;
    std::size_t fp4_bytes = 0;
    const bool fp4 = gguf::nvfp4_enabled() && allows_a4(policy) && t >= 129;
    if (fp4) {
        for (const auto& p : products) {
            if (gguf::lt_takes_output(output(p,0)) && gguf::has_lt_product(gguf_type(p.weight->qtype),k,fp4_form))
                fp4_bytes = std::max(fp4_bytes, gguf::lt_planned_scratch_bytes(k,p.weight->n,t,false,fp4_form));
        }
    }
    void* fp4_scratch = fp4_bytes ? workspace.alloc_bytes(fp4_bytes).data : nullptr;
    void* vector_activation = nullptr;
    void* scratch           = nullptr;
    if (dequantized) {
        vector_activation =
            workspace.alloc_bytes(gguf::vector_activation_bytes(k, gguf::kMaxVectorColumns)).data;
        scratch = workspace.alloc_bytes(kDequantizedScratchBytes).data;
    }

    std::size_t product_index = 0;
    for (const auto& p : products) {
        const auto mx_route = mx_routes.empty() ? gguf::mxfp8::PrefillRoute::Q8
                                                : mx_routes[product_index++];
        const Weight& w  = *p.weight;
        const auto type  = gguf_type(w.qtype);
        const bool direct = p.f32 != nullptr && p.epilogue == GgufEpilogue::Store;
        float* out        = direct ? p.f32 + p.row : plane;
        const std::int64_t stride = direct ? p.f32_rows : w.n;
        if (fp4_scratch && w.gguf_amax > 0 && gguf::lt_takes_output(output(p,0)) && gguf::has_lt_product(type,k,fp4_form)) {
            constexpr int fp4_layout = -2;
            auto found=std::find_if(activations.begin(),activations.end(),[&](const Activation& a){return a.layout==fp4_layout && a.columns==w.input_columns;});
            if (found==activations.end()) {
                void* data=workspace.alloc_bytes(gguf::lt_activation_bytes(k,t,fp4_form)).data;
                gguf::quantize_lt_activation(xb,k,t,w.input_columns,fp4_form,data,stream);
                activations.push_back({fp4_layout,w.input_columns,data}); found=activations.end()-1;
            }
            gguf::lt_product(type,w.qdata,row_bytes(w),w.n,k,fp4_form,w.gguf_amax,
                             {w.fp4_choices,w.fp4_choices_amax},found->data,t,output(p,0),fp4_scratch,fp4_bytes,stream);
            continue;
        }
        if(mx_route == gguf::mxfp8::PrefillRoute::Tile) {
            constexpr int tile_layout=-3;
            auto found=std::find_if(activations.begin(),activations.end(),[&](const Activation& a){return a.layout==tile_layout&&a.columns==w.input_columns;});
            if(found==activations.end()) {
                void* data=workspace.alloc_bytes(gguf::mxfp8::tile_activation_bytes(k,t)).data;
                gguf::mxfp8::quantize_tile(xb,k,t,w.input_columns,data,stream);
                activations.push_back({tile_layout,w.input_columns,data});found=activations.end()-1;
            }
            gguf::mxfp8::tile_product(type,w.qdata,row_bytes(w),w.n,k,found->data,t,output(p,0),stream);
            continue;
        }
        if(mx_route == gguf::mxfp8::PrefillRoute::Lt) {
            constexpr int mx_layout=-1;
            auto found=std::find_if(activations.begin(),activations.end(),[&](const Activation& a){return a.layout==mx_layout&&a.columns==w.input_columns;});
            if(found==activations.end()) {
                void* data=workspace.alloc_bytes(gguf::mxfp8::activation_bytes(k,t)).data;
                gguf::mxfp8::quantize(xb,k,t,w.input_columns,data,stream);
                activations.push_back({mx_layout,w.input_columns,data});found=activations.end()-1;
            }
            if (gguf::mxfp8::takes_bf16_output(output(p,0))) {
                gguf::mxfp8::bf16_product(type,w.qdata,row_bytes(w),w.n,k,found->data,t,
                                         output(p,0),mx_scratch,mx_bytes,stream);
                continue;
            }
            gguf::mxfp8::product(type,w.qdata,row_bytes(w),w.n,k,found->data,t,out,stride,mx_scratch,mx_bytes,stream);
            if(!direct)gguf::store_plane(plane,w.n,w.n,t,output(p,0),stream);
            continue;
        }
        if (gguf::has_matrix_kernel(type)) {
            const int layout = gguf::matrix_activation_layout(type);
            auto found = std::find_if(activations.begin(), activations.end(), [&](const Activation& a) {
                return a.layout == layout && a.columns == w.input_columns;
            });
            // Rows that are not whole 256-value steps (Gemma 4's 2112- and 704-wide inputs) read
            // past their end into the next row and the zeros the loader places after the last
            // one, against an activation that is zero there.
            const bool padded = k % 512 != 0;
            if (found == activations.end()) {
                void* data = workspace.alloc_bytes(
                    gguf::matrix_activation_bytes(gguf::matrix_padded_k(k), t)).data;
                if (padded) {
                    gguf::quantize_matrix_activation_padded(type, xb, k, t, w.input_columns, data,
                                                            stream);
                } else {
                    gguf::quantize_matrix_activation(type, xb, k, t, w.input_columns, data, stream);
                }
                activations.push_back({layout, w.input_columns, data});
                found = activations.end() - 1;
            }
            try {
                if (p.f32 == nullptr &&
                    (p.epilogue == GgufEpilogue::Store || p.epilogue == GgufEpilogue::Accumulate)) {
                    const gguf::VectorOutput destination = output(p, 0);
                    gguf::matrix_product_bf16(type, w.qdata, row_bytes(w), w.n, k, found->data, t,
                                              destination.bf16, destination.column_stride, plane,
                                              fixup, stream,
                                              p.epilogue == GgufEpilogue::Accumulate,
                                              k % 256 != 0);
                    continue;
                }
                gguf::matrix_product(type, w.qdata, row_bytes(w), w.n, k, found->data, t, out,
                                     stride, fixup, stream, k % 256 != 0);
            } catch (const std::invalid_argument& e) { refuse_matrix(e, w, t); }
        } else if (t <= kDequantizedVectorColumns) {
            for (std::int32_t first = 0; first < t; first += gguf::kMaxVectorColumns) {
                const std::int32_t columns = std::min(gguf::kMaxVectorColumns, t - first);
                // A pass that PTQ1_0's lane kernel takes (one column on sm_80 and newer, up to
                // eight before) reads the transposed form.
                gguf::quantize_vector_activation(xb + std::int64_t(first) * k, k, columns,
                                                 w.input_columns, vector_activation, stream,
                                                 transposed(w, columns));
                gguf::vector_product(type, w.qdata, row_bytes(w), w.n, k, vector_activation,
                                     columns, output(p, first), stream);
            }
            continue;
        } else {
            const __nv_bfloat16* source = xb;
            if (w.input_columns != nullptr) {
                auto* gathered = static_cast<__nv_bfloat16*>(
                    workspace.alloc_bytes(std::size_t(k) * t * 2).data);
                gguf::gather_columns(xb, k, t, w.input_columns, gathered, stream);
                source = gathered;
            }
            gguf::dequantized_product(type, w.qdata, row_bytes(w), w.n, k, source, t, out, stride,
                                      scratch, kDequantizedScratchBytes, stream);
        }
        if (!direct) { gguf::store_plane(plane, w.n, w.n, t, output(p, 0), stream); }
    }
}

void gguf_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                 cudaStream_t stream, LinearPolicy policy, const void* quantized_x) {
    GgufProduct product{&w, &out, 0, GgufEpilogue::Store};
    if (out.dtype == DType::FP32) {
        if (!out.is_contiguous() || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
            throw std::invalid_argument("gguf linear: an FP32 out must be contiguous [N,T]");
        }
        product.f32      = static_cast<float*>(out.data);
        product.f32_rows = out.ne[0];
    }
    gguf_project(x, {&product, 1}, workspace, stream, quantized_x, policy);
}

void gguf_linear_add(const Tensor& x, const Weight& w, Tensor& residual,
                     WorkspaceArena& workspace, cudaStream_t stream, LinearPolicy policy,
                     const void* quantized_x) {
    const GgufProduct product{&w, &residual, 0, GgufEpilogue::Accumulate};
    gguf_project(x, {&product, 1}, workspace, stream, quantized_x, policy);
}

std::size_t gguf_swiglu_workspace_bytes(const GgufShape& gate, const GgufShape* up,
                                        std::int32_t min_tokens, std::int32_t max_tokens) {
    if (gguf::nvfp4_enabled() && max_tokens >= 129 &&
        gguf::has_lt_product(gguf_type(gate.qtype),gate.k,gguf::LtForm::Nvfp4) &&
        (up == nullptr || gguf::has_lt_product(gguf_type(up->qtype),up->k,gguf::LtForm::Nvfp4))) {
        const int rows = up ? gate.rows : gate.rows/2;
        const auto fp4 = gguf::LtForm::Nvfp4;
        // The fallback can coexist within this interval. Sum is a conservative capacity bound.
        const GgufShape shapes[]={{gate.qtype,rows,gate.k},{up?up->qtype:gate.qtype,rows,gate.k}};
        return gguf_project_workspace_bytes(shapes,min_tokens,max_tokens) +
               std::size_t(rows)*max_tokens*sizeof(float)+
               2*gguf::lt_activation_bytes(gate.k,max_tokens,fp4)+
               gguf::lt_planned_scratch_bytes(gate.k,rows,max_tokens,true,fp4)+1024;
    }
    if (up == nullptr) {
        const GgufShape halves[] = {{gate.qtype, gate.rows / 2, gate.k},
                                    {gate.qtype, gate.rows / 2, gate.k}};
        return gguf_project_workspace_bytes(halves, min_tokens, max_tokens) +
               std::size_t(gate.rows / 2) * max_tokens * sizeof(float) + 256;
    }
    const GgufShape parents[] = {gate, *up};
    return gguf_project_workspace_bytes(parents, min_tokens, max_tokens) +
           std::size_t(gate.rows) * max_tokens * sizeof(float) + 256;
}

void gguf_swiglu(const Tensor& x, const Weight& gate, const Weight* up, Tensor& out,
                 WorkspaceArena& workspace, cudaStream_t stream,
                 gguf::GateActivation activation, LinearPolicy policy, const void* quantized_x,
                 void* output_activation) {
    require_activation(x, "gguf swiglu");
    require_gguf(gate, "gguf swiglu gate");
    const std::int32_t t    = x.ne[1];
    const std::int32_t rows = out.ne[0];
    if (out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[1] != t) {
        throw std::invalid_argument("gguf swiglu: out must be contiguous BF16 [N,T]");
    }
    auto scope = workspace.scope();
    Weight gate_rows = gate;
    Weight up_rows;
    if (up == nullptr) {
        if (gate.n != 2 * rows) { throw std::invalid_argument("gguf swiglu: parent is not [gate; up]"); }
        if (t <= gguf::vector_columns(gguf_type(gate.qtype))) {
            const void* vector_input = quantized_x;
            if (vector_input == nullptr || gate.input_columns != nullptr) {
                void* own = workspace.alloc_bytes(gguf::vector_activation_bytes(gate.k, t)).data;
                gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.data), gate.k,
                                                 t, gate.input_columns, own, stream,
                                                 transposed(gate, t));
                vector_input = own;
            }
            gguf::vector_swiglu(gguf_type(gate.qtype), gate.qdata, row_bytes(gate), rows, gate.k,
                                vector_input, t, static_cast<__nv_bfloat16*>(out.data), rows,
                                stream, activation);
            return;
        }
        gate_rows.n = rows;
        up_rows     = gate;
        up_rows.n   = rows;
        up_rows.qdata = static_cast<const std::byte*>(gate.qdata) + std::int64_t(rows) * row_bytes(gate);
        up_rows.fp4_choices = gguf::fp4_choice_rows(gate.fp4_choices,rows,gate.k);
    } else {
        require_gguf(*up, "gguf swiglu up");
        if (gate.n != rows || up->n != rows || up->k != gate.k) {
            throw std::invalid_argument("gguf swiglu: gate and up must both be [N,K]");
        }
        up_rows = *up;
    }
    constexpr auto fp4_form = gguf::LtForm::Nvfp4;
    if (gguf::nvfp4_enabled() && allows_a4(policy) && t >= 129 && rows % 8 == 0 &&
        gate_rows.gguf_amax > 0 && up_rows.gguf_amax > 0 &&
        gguf::has_lt_product(gguf_type(gate_rows.qtype),gate.k,fp4_form) &&
        gguf::has_lt_product(gguf_type(up_rows.qtype),gate.k,fp4_form)) {
        void* gx=workspace.alloc_bytes(gguf::lt_activation_bytes(gate.k,t,fp4_form)).data;
        gguf::quantize_lt_activation(static_cast<const __nv_bfloat16*>(x.data),gate.k,t,gate_rows.input_columns,fp4_form,gx,stream);
        void* ux=nullptr;
        if (gate_rows.input_columns != up_rows.input_columns) {
            ux=workspace.alloc_bytes(gguf::lt_activation_bytes(gate.k,t,fp4_form)).data;
            gguf::quantize_lt_activation(static_cast<const __nv_bfloat16*>(x.data),gate.k,t,up_rows.input_columns,fp4_form,ux,stream);
        }
        const auto bytes=gguf::lt_planned_scratch_bytes(gate.k,rows,t,true,fp4_form);
        void* scratch=workspace.alloc_bytes(bytes).data;
        gguf::lt_gated_product(gguf_type(gate_rows.qtype),gate_rows.qdata,row_bytes(gate_rows),
                              gguf_type(up_rows.qtype),up_rows.qdata,row_bytes(up_rows),rows,gate.k,
                              fp4_form,std::max(gate_rows.gguf_amax,up_rows.gguf_amax),
                              {gate_rows.fp4_choices,gate_rows.fp4_choices_amax},
                              {up_rows.fp4_choices,up_rows.fp4_choices_amax},gx,ux,t,
                              static_cast<__nv_bfloat16*>(out.data),rows,activation,output_activation,scratch,bytes,stream);
        return;
    }
    auto* gate_plane =
        static_cast<float*>(workspace.alloc_bytes(std::size_t(rows) * t * sizeof(float)).data);
    GgufProduct products[2];
    products[0].weight   = &gate_rows;
    products[0].f32      = gate_plane;
    products[0].f32_rows = rows;
    products[1].weight   = &up_rows;
    products[1].out      = &out;
    products[1].epilogue   = GgufEpilogue::GateProduct;
    products[1].gate       = gate_plane;
    products[1].activation = activation;
    gguf_project(x, products, workspace, stream, quantized_x, policy);
}

void gguf_embedding(const Weight& table, const Tensor& ids, Tensor& out, cudaStream_t stream) {
    require_gguf(table, "gguf embedding");
    if (ids.dtype != DType::I32 || !ids.is_contiguous() || out.dtype != DType::BF16 ||
        !out.is_contiguous() || out.ne[0] != table.k || out.numel() != std::int64_t(table.k) * ids.numel()) {
        throw std::invalid_argument("gguf embedding: expected I32 ids and BF16 [K, ids]");
    }
    gguf::dequantize_rows(gguf_type(table.qtype), table.qdata, row_bytes(table), table.k,
                          static_cast<const std::int32_t*>(ids.data),
                          static_cast<int>(ids.numel()), static_cast<__nv_bfloat16*>(out.data),
                          table.k, stream);
}

} // namespace ninfer::ops::detail
