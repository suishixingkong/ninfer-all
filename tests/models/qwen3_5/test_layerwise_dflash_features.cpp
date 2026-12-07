#include "cuda_availability.h"
#include "models/qwen3_5/program/native_dflash_features.h"
#include "core/layout.h"
#include <array>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>
using namespace ninfer;
namespace model=ninfer::models::qwen3_5;
namespace owner=model::detail;
using model::execution::dimension;
namespace {
void check(bool ok,const char* text) {if (!ok) throw std::runtime_error(text);}
template<class F> void rejects(F&& f,const char* text) {bool rejected=false;try {f();} catch (const std::exception&) {rejected=true;}check(rejected,text);}
std::uint16_t represented(std::uint32_t layer,std::uint64_t token,std::uint32_t column) {
    return static_cast<std::uint16_t>(0x3000+layer*97+(token-128)*31+column*7);
}
void exercise(DeviceContext& device,bool disk) {
    model::TextConfig text;text.hidden_size=8;text.layer_types.resize(8,model::MixerKind::FullAttention);
    text.attention.emplace();text.attention->head_dim=4;text.attention->num_attention_heads=2;text.attention->num_key_value_heads=1;
    model::DraftConfig draft;draft.dflash2.emplace();draft.target_layer_ids={4,1,6};
    kvmem::LayerwiseQueryIdentity id{{true,{19,2},7,4,128,11},12,{128,133},{130,133}};
    owner::NativeQueryActivationLimits limits;limits.host_bytes=64<<10;limits.disk_bytes=64<<10;
    limits.disk_directory=std::filesystem::current_path();limits.metadata_host_bytes=1<<20;limits.staging_host_bytes=64<<10;
    if (disk) limits.host_bytes=owner::native_dflash_feature_staging_bytes(text,3)+owner::native_query_staging_bytes(text,3);
    const auto before=limits;
    auto short_metadata=limits;short_metadata.metadata_host_bytes=1;
    rejects([&]{owner::NativeLayerwiseDFlashFeatures denied(text,draft,id,3,short_metadata);},"unbounded feature metadata accepted");
    check(short_metadata.host_bytes==before.host_bytes && short_metadata.disk_bytes==before.disk_bytes,"failed admission consumed another account");
    owner::NativeLayerwiseDFlashFeatures features(text,draft,id,3,limits);
    check(limits.host_bytes<before.host_bytes && limits.metadata_host_bytes<before.metadata_host_bytes,"feature resources were not separately admitted");
    if (disk) check(limits.disk_bytes==before.disk_bytes-3*5*8*2,"feature disk budget did not reserve the complete native payload");
    LayoutBuilder builder;const auto input_layout=builder.add_tensor(DType::BF16,{12,3},256,"padded source tap");
    const auto output_layout=builder.add_tensor(DType::BF16,{28,3},256,"padded concatenated taps");
    const auto positions_layout=builder.add_tensor(DType::I32,{3},256,"logical positions");
    DeviceArena arena(builder.finish(256));DeviceSpan backing{arena.base(),arena.capacity()};
    const auto input=input_layout.bind(backing),output=output_layout.bind(backing),positions=positions_layout.bind(backing);
    rejects([&]{features.restore(128,3,output.slice(0,0,24),positions,device.stream);},"incomplete configured target taps restored");
    for (auto layer:std::array<std::uint32_t,3>{1,4,6}) for (auto begin:std::array<std::uint64_t,2>{128,131}) {
        const auto rows=begin==128?3u:2u;std::vector<std::uint16_t> host(12*3,0xdead);
        for (std::uint32_t r=0;r<rows;++r) for (std::uint32_t c=0;c<8;++c) host[r*12+c]=represented(layer,begin+r,c);
        CUDA_CHECK(cudaMemcpyAsync(input.data,host.data(),host.size()*2,cudaMemcpyHostToDevice,device.stream));
        features.capture(layer,begin,input.slice(0,0,8).slice(1,0,dimension(rows)),device.stream);
        CUDA_CHECK(cudaMemsetAsync(input.data,0,input.bytes(),device.stream));device.synchronize();
    }
    rejects([&]{features.restore(128,3,output.slice(0,0,23),positions,device.stream);},"wrong configured feature width restored");
    for (auto begin:std::array<std::uint64_t,2>{128,131}) {
        const auto rows=begin==128?3u:2u;
        CUDA_CHECK(cudaMemsetAsync(output.data,0xa5,output.bytes(),device.stream));
        features.restore(begin,rows,output.slice(0,0,24),positions,device.stream);
        std::vector<std::uint16_t> actual(28*3);std::array<std::int32_t,3> actual_positions{};
        CUDA_CHECK(cudaMemcpyAsync(actual.data(),output.data,output.bytes(),cudaMemcpyDeviceToHost,device.stream));
        CUDA_CHECK(cudaMemcpyAsync(actual_positions.data(),positions.data,positions.bytes(),cudaMemcpyDeviceToHost,device.stream));device.synchronize();
        for (std::uint32_t r=0;r<rows;++r) {
            check(actual_positions[r]==begin+r,"draft ring positions followed compact target addresses");
            for (std::uint32_t tap=0;tap<draft.target_layer_ids.size();++tap) for (std::uint32_t c=0;c<8;++c)
                check(actual[r*28+tap*8+c]==represented(draft.target_layer_ids[tap],begin+r,c),"BF16 tap bits/order/row stride changed");
            for (std::uint32_t c=24;c<28;++c) check(actual[r*28+c]==0xa5a5,"feature staging overwrote output row padding");
        }
    }
    check(!features.complete(),"pure feature staging falsely published native draft consumption");
    std::cout<<"PASS DFlash2 exact configured BF16 taps, logical positions, padded strides, "<<(disk?"SSD":"RAM")<<" and finite rejection\n";
}
}
int main() {
    try {
        int count=0;const auto status=cudaGetDeviceCount(&count);
        if (ninfer::test::cuda_unavailable(status) || (status==cudaSuccess && !count)) return 77;
        CUDA_CHECK(status);DeviceContext device(0);exercise(device,false);exercise(device,true);return 0;
    }
    catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
