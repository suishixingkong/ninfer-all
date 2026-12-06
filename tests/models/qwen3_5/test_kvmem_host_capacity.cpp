#include "models/qwen3_5/program/storage/kvmem_payload_budget.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>

using namespace ninfer::models::qwen3_5::detail;

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void test_bonsai_27b_256k_capacity() {
    constexpr std::uint64_t kMiB = 1ULL << 20;
    constexpr std::uint32_t kCtx = 262144;
    constexpr std::uint32_t kPage = 64;
    constexpr std::uint64_t kInt8MtpPage = 2297856;
    constexpr std::uint64_t kRk4v4MtpPage = 1218560;

    // Exact live 18590 scenario: int8 + MTP with HostMiB = 8193 MiB.
    const auto int8_8g = compute_kvmem_host_capacity(8193ULL * kMiB, kInt8MtpPage, kCtx, kPage, 2U);
    check(int8_8g.page_bytes == kInt8MtpPage, "page_bytes mismatch");
    check(int8_8g.max_retained_tokens == 239232U, "8193 MiB int8+MTP must hold 239,232 tokens");
    check(int8_8g.full_context_bytes == 4098ULL * kInt8MtpPage, "256K int8+MTP full_context_bytes mismatch");
    check(((int8_8g.full_context_bytes + kMiB - 1ULL) / kMiB) == 8981ULL,
          "256K int8+MTP minimum MiB must be 8981");
    check(!int8_8g.covers_full_context, "8193 MiB int8+MTP must report insufficient for 256K");

    // Boundary: 8980 MiB fits 4096 pages (262,144 tokens) but misses the 2-page MTP prefill headroom.
    const auto int8_8980 = compute_kvmem_host_capacity(8980ULL * kMiB, kInt8MtpPage, kCtx, kPage, 2U);
    check(int8_8980.max_retained_tokens >= kCtx, "8980 MiB holds 4096 pages");
    check(!int8_8980.covers_full_context, "8980 MiB lacks 2-page MTP execution_private headroom");

    // 8981 MiB covers full 256K + 2 MTP pages cleanly.
    const auto int8_8981 = compute_kvmem_host_capacity(8981ULL * kMiB, kInt8MtpPage, kCtx, kPage, 2U);
    check(int8_8981.covers_full_context, "8981 MiB must cover 256K int8+MTP");

    // Without MTP (execution_private_pages=0), 8976 MiB covers exact 4096 pages.
    const auto no_mtp = compute_kvmem_host_capacity(8976ULL * kMiB, kInt8MtpPage, kCtx, kPage, 0U);
    check(no_mtp.full_context_bytes == 4096ULL * kInt8MtpPage, "no-MTP full_context_bytes mismatch");
    check(no_mtp.covers_full_context, "8976 MiB must cover exact 4096 pages without MTP private overhead");

    // rk4v4 + MTP with 8193 MiB easily covers 256K (holds 451,200 tokens, needs 4763 MiB).
    const auto rk4_8g = compute_kvmem_host_capacity(8193ULL * kMiB, kRk4v4MtpPage, kCtx, kPage, 2U);
    check(rk4_8g.max_retained_tokens == 451200U, "8193 MiB rk4v4+MTP must hold 451,200 tokens");
    check(((rk4_8g.full_context_bytes + kMiB - 1ULL) / kMiB) == 4763ULL,
          "256K rk4v4+MTP minimum MiB must be 4763");
    check(rk4_8g.covers_full_context, "8193 MiB rk4v4+MTP must cover 256K");

    // Degenerate zero inputs stay safe.
    const auto zero = compute_kvmem_host_capacity(0, 0, kCtx, kPage, 2U);
    check(zero.max_retained_tokens == 0 && zero.covers_full_context, "zero page_bytes must not divide by zero");
}

} // namespace

int main() {
    try {
        test_bonsai_27b_256k_capacity();
        std::cout << "ninfer_kvmem_host_capacity_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ninfer_kvmem_host_capacity_test: FAIL: " << error.what() << '\n';
        return 1;
    }
}
