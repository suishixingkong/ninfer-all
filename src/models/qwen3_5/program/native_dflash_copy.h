#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace ninfer::models::qwen3_5::detail {
struct NativeDFlashCopyPlan {
    std::uint32_t target_drafts=0,noise_drafts=0,batch=0;
    bool pack_leading_prefix=false;
    std::size_t source_pitch=0,target_pitch=0,sparse_source_pitch=0,sparse_target_pitch=0;
};
// Pure geometry for the explicit new owner path. No proposal/acceptance math.
inline NativeDFlashCopyPlan plan_native_dflash_copy(std::uint32_t neural,std::uint32_t copy,
    std::uint32_t batch,std::uint32_t maximum_batch,std::uint32_t candidates) {
    if (!neural || neural>15 || !copy || copy>63 || !batch || batch>maximum_batch ||
        (batch>1 && copy>15) || !candidates || candidates>UINT32_MAX/sizeof(std::uint32_t))
        throw std::invalid_argument("layerwise DF2 copy geometry is outside native width domains");
    const auto sparse=std::size_t(candidates)*sizeof(std::uint32_t);
    if (sparse>std::numeric_limits<std::size_t>::max()/63)
        throw std::length_error("DF2 sparse row pitch overflows");
    const auto noise=batch==1?0U:(neural>copy?neural:copy);
    return {copy,noise,batch,batch>1 && neural>copy,
        std::size_t(neural)*sizeof(std::uint32_t),std::size_t(copy)*sizeof(std::uint32_t),
        std::size_t(neural)*sparse,std::size_t(copy)*sparse};
}
} // namespace ninfer::models::qwen3_5::detail
