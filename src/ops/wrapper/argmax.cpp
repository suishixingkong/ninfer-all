// ninfer::ops - argmax wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/argmax.h"

#include "ops/launcher/argmax.h" // detail::argmax_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("argmax: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("argmax: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

bool validate(const Tensor& logits, const Tensor& out, std::int32_t valid_rows) {
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument("argmax: logits must be BF16 or FP32");
    }
    if (out.dtype != DType::I32) { throw std::invalid_argument("argmax: out must be I32"); }

    const std::int64_t logits_n = numel_allow_zero(logits, "logits");
    (void)numel_allow_zero(out, "out");

    if (logits.ne[2] != 1 || logits.ne[3] != 1) {
        throw std::invalid_argument("argmax: logits must be rank-2 [vocab,T]");
    }
    if (out.ne[1] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("argmax: out must be rank-1 [T]");
    }
    if (logits.ne[0] <= 0) {
        throw std::invalid_argument("argmax: physical rows must be positive");
    }
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("argmax: valid_rows must be in [1, logits.ne[0]]");
    }
    if (out.ne[0] != logits.ne[1]) {
        throw std::invalid_argument("argmax: out shape must be [logits.ne[1]]");
    }
    if (logits_n == 0) { return false; }

    if (!logits.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("argmax: logits/out must be contiguous");
    }
    if (logits.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("argmax: logits/out data must be non-null");
    }

    return true;
}

} // namespace

void argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream) {
    if (validate(logits, out, valid_rows)) {
        detail::argmax_launch(logits, out, valid_rows, stream);
    }
}

std::size_t argmax_top2_remap_workspace_bytes(std::int32_t valid_rows, std::int32_t tokens) {
    if (valid_rows <= 0 || tokens <= 0) {
        throw std::invalid_argument("argmax_top2_remap: valid_rows and tokens must be positive");
    }
    constexpr std::int64_t kTileRows = 1024; // matches the launcher's 256 threads x 4 rows
    const std::int64_t tiles = (static_cast<std::int64_t>(valid_rows) + kTileRows - 1) / kTileRows;
    return static_cast<std::size_t>(tiles) * static_cast<std::size_t>(tokens) * 16;
}

void argmax_top2_remap(const Tensor& logits, Tensor& first, Tensor* second,
                       const std::int32_t* id_map, std::int32_t valid_rows,
                       WorkspaceArena& workspace, cudaStream_t stream) {
    if (valid_rows < 1) { throw std::invalid_argument("argmax_top2_remap needs at least one token"); }
    if (second != nullptr && valid_rows < 2) {
        throw std::invalid_argument("argmax_top2_remap needs at least two tokens for a second");
    }
    if (logits.dtype != DType::BF16) {
        throw std::invalid_argument("argmax_top2_remap: logits must be BF16");
    }
    const bool populated = validate(logits, first, valid_rows);
    if (second != nullptr) { (void)validate(logits, *second, valid_rows); }
    if (!populated) { return; }
    if (second != nullptr && first.data == second->data) {
        throw std::invalid_argument("argmax_top2_remap outputs must not overlap");
    }
    void* partial = workspace
                        .alloc_bytes(argmax_top2_remap_workspace_bytes(valid_rows, logits.ne[1]))
                        .data;
    detail::argmax_top2_remap_launch(logits, first, second, id_map, valid_rows, partial, stream);
}

void argmax_top2(const Tensor& logits, Tensor& first, Tensor& second,
                 std::int32_t valid_rows, cudaStream_t stream) {
    if (valid_rows < 2) { throw std::invalid_argument("argmax_top2 needs at least two tokens"); }
    if (logits.dtype != DType::BF16) { throw std::invalid_argument("argmax_top2: logits must be BF16"); }
    const bool populated = validate(logits, first, valid_rows);
    (void)validate(logits, second, valid_rows);
    if (!populated) { return; }
    if (first.data == second.data) {
        throw std::invalid_argument("argmax_top2 outputs must not overlap");
    }
    detail::argmax_launch(logits, first, valid_rows, stream);
    detail::argmax_second_launch(logits, first, second, valid_rows, stream);
}

} // namespace ninfer::ops
