#pragma once
#include "models/qwen3_5/program/native_query_runner.h"

namespace ninfer::models::qwen3_5::detail {
// Retains exactly the model's configured BF16 target residual taps across the
// layer-major Query. This owns no GPU allocation or model operation: append()
// restores the native feature concatenation and invokes the existing draft
// context projection/materialization at original logical token positions.
class NativeLayerwiseDFlashFeatures {
public:
    NativeLayerwiseDFlashFeatures(const TextConfig&,const DraftConfig&,
        kvmem::LayerwiseQueryIdentity,std::uint32_t chunk,NativeQueryActivationLimits&);
    ~NativeLayerwiseDFlashFeatures();
    NativeLayerwiseDFlashFeatures(const NativeLayerwiseDFlashFeatures&)=delete;
    NativeLayerwiseDFlashFeatures& operator=(const NativeLayerwiseDFlashFeatures&)=delete;
    void capture(std::uint32_t model_layer,std::uint64_t begin,const Tensor&,cudaStream_t);
    // Pure bounded native staging. Does not project, append or publish a draft
    // frontier; callers may inspect the same bytes before native consumption.
    void restore(std::uint64_t begin,std::uint32_t rows,const Tensor& features,
        const Tensor& positions,cudaStream_t);
    void append(execution::PrefillContext&,std::uint64_t begin,std::uint32_t rows);
    bool complete() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
std::uint64_t native_dflash_feature_staging_bytes(const TextConfig&,std::uint32_t chunk);
}
