#include "core/arena.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/gguf/gguf_mxfp8.h"
#include "ops/linear/gguf/gguf_prefill_route.h"
#include "ops/common/device_route.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>
extern "C" void gguf_cpu_decode(int, const void*, float*, int);

namespace {
using namespace ninfer;
namespace mx=ops::gguf::mxfp8;
bool check_unaligned=false;
void checked(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
double fp8_value(unsigned c){
    const int e=(c>>3)&15,m=c&7;
    const double a=e==0?std::ldexp(double(m),-9):std::ldexp(1.0+double(m)/8,e-7);
    return c&128?-a:a;
}
unsigned fp8_code(double v){
    const bool neg=std::signbit(v);v=std::abs(v);
    static const auto table=[] {std::array<double,127>a{};for(unsigned i=0;i<127;++i)a[i]=fp8_value(i);return a;}();
    auto hi=std::lower_bound(table.begin(),table.end(),v);
    unsigned c=unsigned(hi-table.begin());
    if(c>=127)c=126;
    else if(c&&((v-table[c-1]<table[c]-v)||(v-table[c-1]==table[c]-v&&((c-1)&1)==0)))--c;
    return c|(neg?128:0);
}
int scale_exponent(const float* x){
    double a=0;for(int i=0;i<32;++i)a=std::max(a,std::abs(double(x[i])));
    if(a==0)return 0;
    return std::clamp(int(std::ceil(std::log2(a/448.0))),-127,127);
}
std::size_t scale_at(int r,int g,int groups){
    const int tile_r=r/128,tile_g=g/4;
    return std::size_t(tile_r*((groups+3)/4)+tile_g)*512+(r%32)*16+(r%128/32)*4+g%4;
}
void quantize_reference(std::vector<float>& x,int rows,int k){
    for(int r=0;r<rows;++r)for(int g=0;g<k;g+=32){
        float* p=x.data()+std::size_t(r)*k+g;const int e=scale_exponent(p);
        for(int j=0;j<32;++j)p[j]=float(std::ldexp(fp8_value(fp8_code(std::ldexp(double(p[j]),-e))),e));
    }
}
double error(const std::vector<float>& got,const std::vector<double>& ref,double max_bound,double rms_bound,const char* label){
    double d=0,s=0,peak=0,worst=0;
    for(std::size_t i=0;i<got.size();++i){
        if(!std::isfinite(got[i])||!std::isfinite(ref[i]))throw std::runtime_error(std::string(label)+" nonfinite");
        const double delta=got[i]-ref[i];d+=delta*delta;s+=ref[i]*ref[i];peak=std::max(peak,std::abs(ref[i]));worst=std::max(worst,std::abs(delta));
    }
    const double rms=std::sqrt(d/std::max(s,1e-30)),rel=worst/std::max(peak,1e-30);
    std::cout<<label<<" rms="<<rms<<" peak="<<rel<<"\n";
    if(rms>rms_bound||rel>max_bound)throw std::runtime_error(std::string(label)+" numerical bound");
    return rms;
}
void activation_codec(){
    constexpr int k=256,t=5,padded=128;
    std::vector<__nv_bfloat16> x(k*t);
    for(std::size_t i=0;i<x.size();++i)x[i]=__float2bfloat16(float(int(i%139)-69)*.03125f);
    for(int i=0;i<32;++i)x[i]=__float2bfloat16(0);
    for(int i=32;i<64;++i)x[i]=__float2bfloat16((i&1?-1:1)*1e-38f);
    for(int i=64;i<96;++i)x[i]=__float2bfloat16((i&1?-1:1)*1e30f);
    std::vector<int> gather(k);std::iota(gather.begin(),gather.end(),0);std::reverse(gather.begin(),gather.end());
    DeviceBuffer dx(x.size()*2),dg(k*4),encoded(std::max(mx::activation_bytes(k,t),mx::tile_activation_bytes(k,t)));
    dx.copy_from_host(x.data(),x.size()*2);dg.copy_from_host(gather.data(),k*4);
    for(bool permute:{false,true}){
      for(bool tile:{false,true}){
        if(tile)mx::quantize_tile(static_cast<const __nv_bfloat16*>(dx.p),k,t,permute?static_cast<int*>(dg.p):nullptr,encoded.p,nullptr);
        else
        mx::quantize(static_cast<const __nv_bfloat16*>(dx.p),k,t,permute?static_cast<int*>(dg.p):nullptr,encoded.p,nullptr);
        std::vector<unsigned char> data(encoded.bytes);encoded.copy_to_host(data.data(),data.size());
        for(int r=0;r<padded;++r)for(int g=0;g<k/32;++g){
            float v[32]{};if(r<t)for(int i=0;i<32;++i)v[i]=__bfloat162float(x[r*k+(permute?gather[32*g+i]:32*g+i)]);
            const int e=scale_exponent(v);
            if(tile) {
                // Tile scales are exponent carriers, consumed as bits >> 23 by MMA.
                // Biased exponent zero encodes 2^-127, although its carrier is float zero.
                std::uint32_t scale;std::memcpy(&scale,data.data()+k*padded+4*(g*padded+r),4);
                if(scale!=(unsigned(e+127)<<23))throw std::runtime_error("tile activation scale mismatch");
            } else if(data[k*padded+scale_at(r,g,k/32)]!=e+127)throw std::runtime_error("activation scale code mismatch");
            for(int i=0;i<32;++i)if(data[r*k+32*g+i]!=fp8_code(std::ldexp(double(v[i]),-e)))throw std::runtime_error("activation FP8 code mismatch");
        }
      }
    }
    std::cout<<"MXFP8 codec exact: zero/tiny/large/negative/gather/padding passed\n";
}
struct Format{QType q;const char* name;std::vector<int> scales;};
void weight_codec(const Format& f,int n,int k) {
    // Observe the image in caller-owned scratch after a one-slab production
    // product. The oracle independently decodes GGUF and enumerates E4M3.
    constexpr int t=1024,padded=128;
    const auto block=gguf_block_shape(f.q); const auto rb=k/block.elements*block.bytes;
    std::mt19937 rng(51037+k+n); std::vector<unsigned char>raw(std::size_t(n)*rb);
    for(auto&v:raw)v=static_cast<unsigned char>(rng());
    constexpr unsigned short scales[]={0,0x8000,1,0x8001,0x7bff,0xfbff,0x3c00,0xbc00,0x3555,0xb555,0x0400,0x8400};
    for(std::size_t at=0,index=0;at<raw.size();at+=block.bytes,++index)
        for(int off:f.scales)std::memcpy(raw.data()+at+off,&scales[index%std::size(scales)],2);
    std::vector<float>decoded(std::size_t(n)*k);
    const auto type=ops::detail::gguf_type(f.q); gguf_cpu_decode(int(type),raw.data(),decoded.data(),n*k);
    DeviceBuffer dw(raw.size()),dx(std::size_t(k)*t*2),dy(std::size_t(n)*t*4),
        activation(mx::activation_bytes(k,t)),scratch(mx::scratch_bytes(k,n,t)+32);
    dw.copy_from_host(raw.data(),raw.size());dx.fill(0);scratch.fill(0x42);
    mx::quantize(static_cast<const __nv_bfloat16*>(dx.p),k,t,nullptr,activation.p,nullptr);
    mx::product(type,dw.p,rb,n,k,activation.p,t,static_cast<float*>(dy.p),n,scratch.p,scratch.bytes-32,nullptr);
    std::vector<unsigned char>got(scratch.bytes);scratch.copy_to_host(got.data(),got.size());
    for(int r=0;r<padded;++r)for(int group=0;group<k/32;++group) {
        float values[32]{};
        if(r<n)std::copy_n(decoded.data()+std::size_t(r)*k+32*group,32,values);
        const int e=scale_exponent(values);
        if(got[std::size_t(padded)*k+scale_at(r,group,k/32)]!=e+127)
            throw std::runtime_error(std::string(f.name)+" weight scale mismatch");
        for(int i=0;i<32;++i)
            if(got[std::size_t(r)*k+32*group+i]!=fp8_code(std::ldexp(double(values[i]),-e)))
                throw std::runtime_error(std::string(f.name)+" weight FP8 byte mismatch");
    }
    for(std::size_t i=got.size()-32;i<got.size();++i)
        if(got[i]!=0x42)throw std::runtime_error("weight image workspace canary");
    std::cout<<"MXFP8 weight codec exact "<<f.name<<" N="<<n<<" K="<<k<<" mixed finite scales/sign/zero/padding passed\n";
}
void run(const Format& f,int n,int k,int t,bool fusion,int scale_case=0){
    std::mt19937 rng(9017+k+t);const auto block=gguf_block_shape(f.q);const auto rb=std::int64_t(k/block.elements)*block.bytes;
    const int weight_rows=2*n;
    std::vector<unsigned char> raw(std::size_t(weight_rows)*rb);
    for(auto&v:raw)v=static_cast<unsigned char>(rng()%256);
    const auto h=__float2half(.0125f);unsigned short hs;std::memcpy(&hs,&h,2);
    if(scale_case==1)hs=1; // smallest positive FP16 subnormal
    if(scale_case==2)hs=0xfbff; // negative largest finite FP16
    if(scale_case==3)hs=0;
    for(std::size_t b=0;b<raw.size();b+=block.bytes)for(int off:f.scales)std::memcpy(raw.data()+b+off,&hs,2);
    DeviceBuffer dw(raw.size()+256);dw.fill(0);
    dw.copy_from_host(raw.data(),raw.size());
    const auto type=ops::detail::gguf_type(f.q);
    std::vector<float> exact(std::size_t(weight_rows)*k);
    gguf_cpu_decode(int(type),raw.data(),exact.data(),weight_rows*k);
    auto qw=exact;quantize_reference(qw,weight_rows,k);
    std::normal_distribution<float> normal(0,1);std::vector<__nv_bfloat16> x(k*t);
    for(auto&v:x)v=__float2bfloat16(normal(rng));
    DeviceBuffer dx(x.size()*2);dx.copy_from_host(x.data(),x.size()*2);
    Tensor tx(dx.p,DType::BF16,{k,t});
    Weight w;w.qtype=f.q;w.layout=QuantLayout::GgufBlocks;w.scale_dtype=DType::FP16;w.n=n;w.k=k;w.qdata=dw.p;
    Weight parent=w;parent.n=2*n;
    const auto capacity=std::max(ops::linear_workspace_capacity_bytes(f.q,n,k,ops::LinearPolicy::A16Only,1,t),ops::linear_swiglu_workspace_capacity_bytes(f.q,2*n,k,ops::LinearPolicy::A16Only,1,t));
    WorkspaceArena gated_workspace(capacity);
    const auto product_capacity=ops::linear_workspace_capacity_bytes(
        f.q,n,k,ops::LinearPolicy::A16Only,t,t);
    WorkspaceArena workspace(product_capacity);
    WorkspaceArena add_workspace(ops::linear_add_workspace_capacity_bytes(f.q,n,k,ops::LinearPolicy::A16Only,t,t));
    DeviceBuffer out(std::size_t(n)*t*4+32);out.fill(0x42);
    auto* fp=static_cast<float*>(out.p)+4;Tensor ty(fp,DType::FP32,{n,t});
    std::vector<float> got(std::size_t(n)*t);
    std::vector<int> columns(k);std::iota(columns.begin(),columns.end(),0);std::shuffle(columns.begin(),columns.end(),rng);
    DeviceBuffer dg(k*4);dg.copy_from_host(columns.data(),k*4);
    for(bool gather:{false,true}){
        w.input_columns=gather?static_cast<int*>(dg.p):nullptr;
        std::vector<float> qx(x.size());for(int c=0;c<t;++c)for(int j=0;j<k;++j)qx[c*k+j]=__bfloat162float(x[c*k+(gather?columns[j]:j)]);
        quantize_reference(qx,t,k);
        std::vector<double> ref(std::size_t(n)*t),original(ref.size()),upper(ref.size());
        for(int c=0;c<t;++c)for(int r=0;r<n;++r){
            double sum=0,old=0,up=0;
            for(int j=0;j<k;++j){sum+=double(qw[r*k+j])*qx[c*k+j];up+=double(qw[(r+n)*k+j])*qx[c*k+j];old+=double(exact[r*k+j])*__bfloat162float(x[c*k+(gather?columns[j]:j)]);}
            ref[c*n+r]=sum;original[c*n+r]=old;upper[c*n+r]=up;
        }
        ops::linear(tx,w,ty,ops::LinearPolicy::A16Only,workspace,nullptr);checked(cudaDeviceSynchronize());
        checked(cudaMemcpy(got.data(),fp,got.size()*4,cudaMemcpyDeviceToHost));
        std::cout<<f.name<<" N="<<n<<" K="<<k<<" T="<<t<<" gather="<<gather<<" ";
        error(got,ref,1e-4,3e-5,"MXFP8 FP64 encoded-product oracle");
        error(got,original,.20,.08,"MXFP8 vs original-weight FP64 diagnostic");
        if(fusion) {
            // Generic fused epilogues also admit FP32 outputs and GELU gates.
            // Use the public product boundary, with independently computed gate values.
            std::vector<float> gate(ref.size());for(std::size_t i=0;i<gate.size();++i)gate[i]=float(int(i%17)-8)*.25f;
            DeviceBuffer dgates(gate.size()*4);dgates.copy_from_host(gate.data(),gate.size()*4);
            ops::detail::GgufProduct product{&w,nullptr,0,ops::detail::GgufEpilogue::Accumulate};
            product.f32=fp;product.f32_rows=n;
            std::vector<float> initial(got.size(),.25f);checked(cudaMemcpy(fp,initial.data(),initial.size()*4,cudaMemcpyHostToDevice));
            ops::detail::gguf_project(tx,std::span(&product,1),workspace,nullptr);
            checked(cudaMemcpy(got.data(),fp,got.size()*4,cudaMemcpyDeviceToHost));
            auto add=ref;for(auto&v:add)v+=.25;error(got,add,1e-4,3e-5,"MXFP8 FP32 residual");
            product.epilogue=ops::detail::GgufEpilogue::GateProduct;product.gate=static_cast<const float*>(dgates.p);
            product.activation=ops::gguf::GateActivation::GeluTanh;
            ops::detail::gguf_project(tx,std::span(&product,1),workspace,nullptr);
            checked(cudaMemcpy(got.data(),fp,got.size()*4,cudaMemcpyDeviceToHost));
            auto gated=ref;for(std::size_t i=0;i<gated.size();++i){double g=gate[i];gated[i]*=.5*g*(1+std::tanh(.7978845608028654*(g+.044715*g*g*g)));}
            error(got,gated,1e-4,3e-5,"MXFP8 FP32 GeGLU");
        }
        std::vector<unsigned char> guards(out.bytes);out.copy_to_host(guards.data(),guards.size());
        for(int i=0;i<16;++i)if(guards[i]!=0x42||guards[guards.size()-1-i]!=0x42)throw std::runtime_error("output guard overwritten");
        DeviceBuffer bf(std::size_t(n)*t*2);Tensor by(bf.p,DType::BF16,{n,t});
        ops::linear(tx,w,by,ops::LinearPolicy::A16Only,workspace,nullptr);
        std::vector<__nv_bfloat16> bh(n*t);bf.copy_to_host(bh.data(),bh.size()*2);
        for(std::size_t i=0;i<got.size();++i)got[i]=__bfloat162float(bh[i]);
        error(got,ref,.004,.003,"MXFP8 BF16 store");
        std::fill(bh.begin(),bh.end(),__float2bfloat16(.25f));bf.copy_from_host(bh.data(),bh.size()*2);
        ops::linear_add(tx,w,by,ops::LinearPolicy::A16Only,add_workspace,nullptr);
        bf.copy_to_host(bh.data(),bh.size()*2);auto add=ref;for(auto&v:add)v+=.25;
        for(std::size_t i=0;i<got.size();++i)got[i]=__bfloat162float(bh[i]);error(got,add,.004,.003,"MXFP8 residual");
        {
            std::fill(bh.begin(),bh.end(),__float2bfloat16(.25f));bf.copy_from_host(bh.data(),bh.size()*2);
            cudaStream_t cs;checked(cudaStreamCreateWithFlags(&cs,cudaStreamNonBlocking));
            checked(cudaStreamBeginCapture(cs,cudaStreamCaptureModeGlobal));
            ops::linear_add(tx,w,by,ops::LinearPolicy::A16Only,add_workspace,cs);
            cudaGraph_t cg;checked(cudaStreamEndCapture(cs,&cg));cudaGraphExec_t ce;
            checked(cudaGraphInstantiate(&ce,cg,nullptr,nullptr,0));checked(cudaGraphLaunch(ce,cs));checked(cudaStreamSynchronize(cs));
            bf.copy_to_host(bh.data(),bh.size()*2);
            for(std::size_t i=0;i<got.size();++i)got[i]=__bfloat162float(bh[i]);
            error(got,add,.004,.003,"MXFP8 BF16 Add graph");
            checked(cudaGraphExecDestroy(ce));checked(cudaGraphDestroy(cg));checked(cudaStreamDestroy(cs));
        }
        if (check_unaligned) {
            // The public GGUF LinearAdd contract accepts contiguous BF16
            // residuals without requiring a 16-byte base address.
            DeviceBuffer shifted(std::size_t(n)*t*2+32);shifted.fill(0x42);
            auto* destination=static_cast<__nv_bfloat16*>(shifted.p)+1;
            Tensor unaligned(destination,DType::BF16,{n,t});
            std::fill(bh.begin(),bh.end(),__float2bfloat16(.25f));
            checked(cudaMemcpy(destination,bh.data(),bh.size()*2,cudaMemcpyHostToDevice));
            ops::linear_add(tx,w,unaligned,ops::LinearPolicy::A16Only,add_workspace,nullptr);
            checked(cudaMemcpy(bh.data(),destination,bh.size()*2,cudaMemcpyDeviceToHost));
            for(std::size_t i=0;i<got.size();++i)got[i]=__bfloat162float(bh[i]);
            error(got,add,.004,.003,"MXFP8 unaligned BF16 Add exact-capacity oracle");
            std::vector<unsigned char> guard(shifted.bytes);shifted.copy_to_host(guard.data(),guard.size());
            for(std::size_t i=0;i<guard.size();++i)
                if ((i<2 || i>=2+std::size_t(n)*t*2) && guard[i]!=0x42)
                    throw std::runtime_error("unaligned BF16 output guard");
        }
        if(fusion){
            parent.input_columns=w.input_columns;
            ops::linear_swiglu(tx,parent,by,ops::LinearPolicy::A16Only,gated_workspace,nullptr);bf.copy_to_host(bh.data(),bh.size()*2);
            auto fused=ref;for(std::size_t i=0;i<fused.size();++i){fused[i]=ref[i]/(1+std::exp(-ref[i]))*upper[i];got[i]=__bfloat162float(bh[i]);}
            error(got,fused,.005,.003,"MXFP8 SwiGLU");
        }
        // A prewarmed captured public call must reproduce the same encoded product.
        cudaStream_t stream;checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        ops::linear(tx,w,ty,ops::LinearPolicy::A16Only,workspace,stream);
        cudaGraph_t graph;checked(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t exe;
        checked(cudaGraphInstantiate(&exe,graph,nullptr,nullptr,0));checked(cudaGraphLaunch(exe,stream));checked(cudaStreamSynchronize(stream));
        checked(cudaMemcpy(got.data(),fp,got.size()*4,cudaMemcpyDeviceToHost));error(got,ref,1e-4,3e-5,"MXFP8 graph");
        checked(cudaGraphExecDestroy(exe));checked(cudaGraphDestroy(graph));checked(cudaStreamDestroy(stream));
    }
    if(workspace.peak_used()>product_capacity || gated_workspace.peak_used()>capacity || add_workspace.peak_used()>add_workspace.capacity())throw std::runtime_error("workspace exceeds capacity query");
}
void route_boundaries() {
    using R=mx::PrefillRoute;using E=mx::PrefillEpilogue;
    const auto type=ops::gguf::GgmlType::IQ3_S;
    const auto key=mx::prefill_route_key(type,5120,5120,E::F32);
    const auto saved=ops::installed_device_route_profile();
    int device=0;checked(cudaGetDevice(&device));const std::array devices{device};
    ops::install_device_route_profile(nullptr);
    const auto plain=mx::prefill_profile_signature(devices);
    auto profile=std::make_shared<ops::DeviceRouteProfile>();
    profile->routes[key]={{256,"q8"}};
    ops::install_device_route_profile(profile);
    const auto routed=mx::prefill_profile_signature(devices);
    const auto expect=[](bool value){if(!value)throw std::runtime_error("prefill route boundary/signature");};
    expect(plain!=routed);
    expect(mx::prefill_route(type,5120,5120,255,E::F32)==R::Q8);
    expect(mx::prefill_route(type,5120,5120,256,E::F32)==R::Q8);
    expect(mx::prefill_route(type,5120,5120,257,E::F32)==R::Tile);
    expect(mx::prefill_route(type,5120,5120,1023,E::F32)==R::Tile);
    expect(mx::prefill_route(type,5120,5120,1024,E::F32)==R::Lt);
    expect(mx::prefill_route(type,5120,5120,256,E::BF16)==R::Tile);
    expect(mx::prefill_route(type,5120,5120,256,E::Other)==R::Tile);
    expect(mx::prefill_route(type,5120,255,256,E::F32)==R::Q8);
    expect(mx::prefill_route(ops::gguf::GgmlType::Q6_K,5120,5120,256,E::F32)==R::Q8);
    {
        const ops::DeviceRouteForce force(mx::prefill_route_key(type,129,5120,E::F32),"q8");
        expect(mx::prefill_route(type,129,5120,256,E::F32)==R::Tile);
    }
    {
        const ops::DeviceRouteForce force(key,"invalid");
        expect(mx::prefill_route(type,5120,5120,256,E::F32)==R::Tile);
    }
    profile->routes["unrelated"]={{1024,"test"}};
    expect(mx::prefill_profile_signature(devices)==routed);
    ops::install_device_route_profile(saved);
    std::cout<<"MXFP8 profile width/format/epilogue/tail/signature checks passed\n";
}

void routed_oracle(const Format& f,int n=128,int k=256,bool sampled=false) {
    // Q8 is checked against independently decoded original weights and FP64
    // dots, not against the numerically different FP8 encoded-product oracle.
    constexpr int t=256;
    const auto b=gguf_block_shape(f.q);const auto rb=k/b.elements*b.bytes;
    std::mt19937 rng(7712);std::vector<unsigned char> raw(n*rb+256);
    for(auto&v:raw)v=static_cast<unsigned char>(rng()%256);
    const auto h=__float2half(.0125f);unsigned short hs;std::memcpy(&hs,&h,2);
    for(int at=0;at<n*rb;at+=b.bytes)for(int off:f.scales)std::memcpy(raw.data()+at+off,&hs,2);
    std::vector<float>w(n*k);gguf_cpu_decode(int(ops::detail::gguf_type(f.q)),raw.data(),w.data(),n*k);
    std::normal_distribution<float>normal(0,1);std::vector<__nv_bfloat16>x(k*t);
    for(auto&v:x)v=__float2bfloat16(normal(rng));
    std::vector<int>gather(k);std::iota(gather.begin(),gather.end(),0);std::shuffle(gather.begin(),gather.end(),rng);
    DeviceBuffer dw(raw.size()),dx(x.size()*2),dg(k*4),dy(n*t*4+32),gate(n*t*4);
    dw.copy_from_host(raw.data(),raw.size());dx.copy_from_host(x.data(),x.size()*2);dg.copy_from_host(gather.data(),k*4);
    std::vector<float>g(n*t);for(std::size_t i=0;i<g.size();++i)g[i]=float(int(i%17)-8)*.25f;gate.copy_from_host(g.data(),g.size()*4);
    Weight weight;weight.qtype=f.q;weight.layout=QuantLayout::GgufBlocks;weight.scale_dtype=DType::FP16;
    weight.n=n;weight.k=k;weight.qdata=dw.p;
    const ops::detail::GgufShape shapes[]={{f.q,n,k},{f.q,n,k}};
    WorkspaceArena work(ops::detail::gguf_project_workspace_bytes(shapes,1,t));
    DeviceBuffer mixed_output(std::size_t(n)*t*2);
    const Tensor tx(dx.p,DType::BF16,{k,t});
    std::vector<int> rows,columns;
    if(sampled){rows={0,1,127,128,n/2,n-129,n-128,n-1};columns={0,1,127,128,255};}
    else{rows.resize(n);columns.resize(t);std::iota(rows.begin(),rows.end(),0);std::iota(columns.begin(),columns.end(),0);}
    for(bool permute:{false,true}) {
        weight.input_columns=permute?static_cast<int*>(dg.p):nullptr;
        std::vector<double>ref(n*t);
        for(int c:columns)for(int r:rows){double sum=0;for(int j=0;j<k;++j)sum+=double(w[r*k+j])*__bfloat162float(x[c*k+(permute?gather[j]:j)]);ref[c*n+r]=sum;}
        for(const auto epi:mx::kPrefillEpilogues) {
            const bool fp32=epi==mx::PrefillEpilogue::F32;
            const ops::DeviceRouteForce force(mx::prefill_route_key(ops::detail::gguf_type(f.q),n,k,epi),"q8");
            dy.fill(0x42);auto* result=static_cast<unsigned char*>(dy.p)+16;
            Tensor y(result,fp32?DType::FP32:DType::BF16,{n,t});
            ops::detail::GgufProduct product{&weight,&y};
            auto expected=ref;
            if(fp32){product.f32=reinterpret_cast<float*>(result);product.f32_rows=n;}
            if(epi==mx::PrefillEpilogue::Add){
                product.epilogue=ops::detail::GgufEpilogue::Accumulate;
                std::vector<__nv_bfloat16>initial(n*t,__float2bfloat16(.25f));checked(cudaMemcpy(result,initial.data(),n*t*2,cudaMemcpyHostToDevice));
                for(auto&v:expected)v+=.25;
            } else if(epi==mx::PrefillEpilogue::Silu){
                product.epilogue=ops::detail::GgufEpilogue::GateProduct;product.gate=static_cast<const float*>(gate.p);
                for(std::size_t i=0;i<expected.size();++i)expected[i]*=double(g[i])/(1+std::exp(-double(g[i])));
            }
            Tensor mixed_y(mixed_output.p,DType::BF16,{n,t});
            const std::array products{product,ops::detail::GgufProduct{&weight,&mixed_y}};
            const auto count=fp32&&!sampled?2u:1u;
            ops::detail::gguf_project(tx,std::span(products.data(),count),work,nullptr);checked(cudaDeviceSynchronize());
            if(count==2) {
                // One shared activation is needed in both Q8 and tile layouts.
                // Capture/replay the actual mixed product boundary and check it
                // against original-weight FP64, not the other GPU route.
                cudaStream_t stream;checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
                checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
                ops::detail::gguf_project(tx,std::span(products.data(),count),work,stream);
                cudaGraph_t graph;checked(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t exe;
                checked(cudaGraphInstantiate(&exe,graph,nullptr,nullptr,0));checked(cudaGraphLaunch(exe,stream));checked(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16>bits(n*t);mixed_output.copy_to_host(bits.data(),bits.size()*2);
                std::vector<float>mixed(n*t);for(int i=0;i<n*t;++i)mixed[i]=__bfloat162float(bits[i]);
                error(mixed,ref,.20,.08,"mixed FP8 original-weight FP64 oracle");
                checked(cudaGraphExecDestroy(exe));checked(cudaGraphDestroy(graph));checked(cudaStreamDestroy(stream));
            }
            std::vector<float>got(n*t);
            if(fp32)checked(cudaMemcpy(got.data(),result,n*t*4,cudaMemcpyDeviceToHost));
            else{std::vector<__nv_bfloat16>bits(n*t);checked(cudaMemcpy(bits.data(),result,n*t*2,cudaMemcpyDeviceToHost));for(int i=0;i<n*t;++i)got[i]=__bfloat162float(bits[i]);}
            std::vector<float>selected;std::vector<double>reference;
            for(int c:columns)for(int r:rows){selected.push_back(got[c*n+r]);reference.push_back(expected[c*n+r]);}
            error(selected,reference,.03,.015,"routed Q8 original-weight FP64 oracle");
            std::vector<unsigned char>guards(dy.bytes);dy.copy_to_host(guards.data(),guards.size());
            const auto end=16+std::size_t(n)*t*(fp32?4:2);
            for(int i=0;i<16;++i)if(guards[i]!=0x42||guards[end+i]!=0x42)throw std::runtime_error("routed output guard");
        }
    }
    if(work.peak_used()>work.capacity())throw std::runtime_error("routed workspace capacity");
}

void bench(const Format& f,int n,int k,int t) {
    const auto b=gguf_block_shape(f.q);const auto rb=std::int64_t(k/b.elements)*b.bytes;
    std::mt19937 rng(5526);std::vector<unsigned char> raw(n*rb+256);for(auto&v:raw)v=static_cast<unsigned char>(rng()%256);
    const auto h=__float2half(.0125f);unsigned short hs;std::memcpy(&hs,&h,2);
    for(std::size_t at=0;at<std::size_t(n)*rb;at+=b.bytes)for(int off:f.scales)std::memcpy(raw.data()+at+off,&hs,2);
    std::vector<__nv_bfloat16>x(k*t);for(std::size_t i=0;i<x.size();++i)x[i]=__float2bfloat16(float(int(i%131)-65)*.015625f);
    DeviceBuffer dw(raw.size()),dx(x.size()*2),dy(std::size_t(n)*t*4);
    dw.copy_from_host(raw.data(),raw.size());dx.copy_from_host(x.data(),x.size()*2);
    Weight w;w.qtype=f.q;w.layout=QuantLayout::GgufBlocks;w.scale_dtype=DType::FP16;w.n=n;w.k=k;w.qdata=dw.p;
    Tensor tx(dx.p,DType::BF16,{k,t}),ty(dy.p,DType::FP32,{n,t});
    WorkspaceArena public_work(ops::linear_workspace_capacity_bytes(f.q,n,k,ops::LinearPolicy::A16Only,1,t));
    DeviceBuffer activation(mx::tile_activation_bytes(k,t));
    mx::quantize_tile(static_cast<const __nv_bfloat16*>(dx.p),k,t,nullptr,activation.p,nullptr);checked(cudaDeviceSynchronize());
    ops::gguf::VectorOutput out;out.f32=static_cast<float*>(dy.p);out.column_stride=n;
    const auto execute=[&](cudaStream_t stream) {
        if(t>=1024)ops::linear(tx,w,ty,ops::LinearPolicy::A16Only,public_work,stream);
        else mx::tile_product(ops::detail::gguf_type(f.q),dw.p,rb,n,k,activation.p,t,out,stream);
    };
    for(int trial=0;trial<4;++trial) {
    cudaStream_t stream;checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(int i=0;i<3;++i)execute(stream);
    checked(cudaStreamSynchronize(stream));
    const int batch=t>=1024?4:16,repeats=t>=1024?8:32;
    checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for(int i=0;i<batch;++i)execute(stream);
    cudaGraph_t graph;checked(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t exe;
    checked(cudaGraphInstantiate(&exe,graph,nullptr,nullptr,0));checked(cudaGraphLaunch(exe,stream));checked(cudaStreamSynchronize(stream));
    cudaEvent_t start,end;checked(cudaEventCreate(&start));checked(cudaEventCreate(&end));
    checked(cudaEventRecord(start,stream));for(int i=0;i<repeats;++i)checked(cudaGraphLaunch(exe,stream));checked(cudaEventRecord(end,stream));checked(cudaEventSynchronize(end));
    float ms;checked(cudaEventElapsedTime(&ms,start,end));
    std::cout<<"MXFP8_BENCH type="<<f.name<<" n="<<n<<" k="<<k<<" t="<<t<<" trial="<<trial<<" milliseconds="<<ms/(batch*repeats)<<" graph=1\n";
    checked(cudaEventDestroy(start));checked(cudaEventDestroy(end));checked(cudaGraphExecDestroy(exe));checked(cudaGraphDestroy(graph));checked(cudaStreamDestroy(stream));
    }
}
void large_slab(const Format& f) {
    // Cross the former 1536-row / 8 MiB boundary at K=5120. Independently decode
    // every packed value, then evaluate FP64 dots at both sides of that boundary
    // and the actual/padded row and column tile tails.
    constexpr int n=2177,k=5120,t=1024;
    const auto b=gguf_block_shape(f.q);const auto rb=std::int64_t(k/b.elements)*b.bytes;
    std::mt19937 rng(8826);std::vector<unsigned char> raw(n*rb+256);
    for(std::size_t i=0;i<std::size_t(n)*rb;++i)raw[i]=static_cast<unsigned char>(rng()%256);
    const auto h=__float2half(.0125f);unsigned short hs;std::memcpy(&hs,&h,2);
    for(std::size_t i=0;i<std::size_t(n)*rb;i+=b.bytes)for(int off:f.scales)std::memcpy(raw.data()+i+off,&hs,2);
    std::vector<float> qw(n*k);gguf_cpu_decode(int(ops::detail::gguf_type(f.q)),raw.data(),qw.data(),n*k);
    quantize_reference(qw,n,k);
    std::vector<__nv_bfloat16>x(k*t);for(auto&v:x)v=__float2bfloat16(float(int(rng()%131)-65)*.015625f);
    std::vector<float> qx(x.size());for(std::size_t i=0;i<x.size();++i)qx[i]=__bfloat162float(x[i]);quantize_reference(qx,t,k);
    DeviceBuffer dw(raw.size()),dx(x.size()*2),dy(std::size_t(n)*t*4+32);dy.fill(0x42);
    dw.copy_from_host(raw.data(),raw.size());dx.copy_from_host(x.data(),x.size()*2);
    auto* result=static_cast<float*>(dy.p)+4;Tensor tx(dx.p,DType::BF16,{k,t}),ty(result,DType::FP32,{n,t});
    Weight w;w.qtype=f.q;w.layout=QuantLayout::GgufBlocks;w.scale_dtype=DType::FP16;w.n=n;w.k=k;w.qdata=dw.p;
    WorkspaceArena work(ops::linear_workspace_capacity_bytes(f.q,n,k,ops::LinearPolicy::A16Only,1,t));
    ops::linear(tx,w,ty,ops::LinearPolicy::A16Only,work,nullptr);checked(cudaDeviceSynchronize());
    cudaStream_t stream;checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    ops::linear(tx,w,ty,ops::LinearPolicy::A16Only,work,stream);
    cudaGraph_t graph;checked(cudaStreamEndCapture(stream,&graph));cudaGraphExec_t exe;checked(cudaGraphInstantiate(&exe,graph,nullptr,nullptr,0));checked(cudaGraphLaunch(exe,stream));checked(cudaStreamSynchronize(stream));
    std::vector<float> all(n*t);checked(cudaMemcpy(all.data(),result,all.size()*4,cudaMemcpyDeviceToHost));
    std::vector<float> got;std::vector<double> ref;
    for(int c:{0,1,127,128,1023})for(int r:{0,127,128,1535,1536,2047,2048,2176}) {
        double sum=0;for(int j=0;j<k;++j)sum+=double(qw[r*k+j])*qx[c*k+j];
        ref.push_back(sum);got.push_back(all[c*n+r]);
    }
    error(got,ref,1e-4,3e-5,"MXFP8 larger slab FP64 boundary samples");
    std::vector<unsigned char> guards(dy.bytes);dy.copy_to_host(guards.data(),guards.size());
    for(int i=0;i<16;++i)if(guards[i]!=0x42 || guards[guards.size()-1-i]!=0x42)throw std::runtime_error("large slab output guard");
    if(work.peak_used()>work.capacity())throw std::runtime_error("large slab workspace bound");
    checked(cudaGraphExecDestroy(exe));checked(cudaGraphDestroy(graph));checked(cudaStreamDestroy(stream));
}
} // namespace
int main(int argc,char** argv){try{
    if(!mx::enabled())throw std::runtime_error("test requires NINFER_GGUF_PREFILL_MXFP8=1");
    if(!mx::supported(ops::gguf::GgmlType::IQ3_S,256)){std::cout<<"SKIP MXFP8 requires sm120\n";return 77;}
    std::unique_ptr<ops::DeviceRouteForce> image_force;
    if (argc==2 && (std::string_view(argv[1])=="--compact" || std::string_view(argv[1])=="--image32"))
        image_force=std::make_unique<ops::DeviceRouteForce>("gguf_prefill_mxfp8/weight-image",std::string_view(argv[1])=="--image32"?"32mib":"10.5mib");
    activation_codec();
    std::vector<Format> formats={{QType::GGUF_IQ3_XXS,"iq3_xxs",{0}},{QType::GGUF_IQ3_S,"iq3_s",{0}},{QType::GGUF_IQ2_XXS,"iq2_xxs",{0}},{QType::GGUF_IQ2_XS,"iq2_xs",{0}},{QType::GGUF_IQ2_S,"iq2_s",{0}},{QType::GGUF_IQ4_XS,"iq4_xs",{0}},{QType::GGUF_Q2_K,"q2_k",{80,82}},{QType::GGUF_Q4_K,"q4_k",{0,2}}};
    if (argc==2 && std::string_view(argv[1])=="--unaligned") {
        check_unaligned=true;
        const auto saved=ops::installed_device_route_profile();
        auto profile=std::make_shared<ops::DeviceRouteProfile>();
        const auto type=ops::detail::gguf_type(formats[1].q);
        profile->routes[mx::prefill_route_key(type,128,256,mx::PrefillEpilogue::Add)]={{511,"tile"},{512,"lt"}};
        ops::install_device_route_profile(profile);
        for (int t:{512,1024}) run(formats[1],128,256,t,false);
        ops::install_device_route_profile(saved);
        std::cout<<"Unaligned BF16 Add public exact-capacity regression passed\n";
        return 0;
    }
    for(const auto& format:formats) {
        weight_codec(format,17,256);
        weight_codec(format,128,5120);
        weight_codec(format,128,17408);
    }
    for (const auto& format:formats) for (const auto shape:mx::kPrefillShapes) {
        const ops::detail::GgufShape problem{format.q,shape.n,shape.k};
        const auto bound=ops::detail::gguf_project_workspace_bytes({&problem,1},1,1024);
        for (int t=1;t<=1024;++t) {
            const auto exact=ops::detail::gguf_project_workspace_bytes({&problem,1},t,t);
            if (exact>bound) throw std::runtime_error("workspace interval misses an interior width");
        }
        if (format.q==QType::GGUF_IQ3_S && shape.n==17408 && shape.k==5120)
            for (int t:{256,512,1024}) std::cout<<"WORKSPACE IQ3_S 17408x5120 T="<<t<<" bytes="
                <<ops::detail::gguf_project_workspace_bytes({&problem,1},1,t)<<"\n";
    }
    for (const auto& format:formats) for(int t:{512,1024}) run(format,128,256,t,true);
    route_boundaries();
    if(argc==2 && std::string_view(argv[1])=="--lt512") {
        const auto saved=ops::installed_device_route_profile();
        auto measured=std::make_shared<ops::DeviceRouteProfile>();
        for(const auto& format:formats)for(const auto shape:std::array<mx::PrefillShape,4>{{{17,256},{17,5120},{3,17408},{128,256}}})
            for(auto epi:mx::kPrefillEpilogues)
                measured->routes[mx::prefill_route_key(ops::detail::gguf_type(format.q),shape.n,shape.k,epi)]={{511,"tile"},{512,"lt"}};
        ops::install_device_route_profile(measured);
        for(const auto& format:formats) {
            const auto type=ops::detail::gguf_type(format.q);
            if(mx::prefill_route(type,17,256,511,mx::PrefillEpilogue::F32)!=mx::PrefillRoute::Tile ||
               mx::prefill_route(type,17,256,512,mx::PrefillEpilogue::F32)!=mx::PrefillRoute::Lt ||
               mx::prefill_route(type,17,256,513,mx::PrefillEpilogue::F32)!=mx::PrefillRoute::Tile)
                throw std::runtime_error("Lt512 exact-width profile route");
            for(int t:{511,512,513})run(format,17,256,t,true);
            run(format,128,256,512,true);
        }
        for(int i:{1,5}){run(formats[i],17,5120,512,true);run(formats[i],3,17408,512,true);}
        ops::install_device_route_profile(saved);
        std::cout<<"Lt512 measured-route, workspace, fusion, Graph and FP64 qualification passed\n";return 0;
    }
    if(argc==2 && std::string_view(argv[1])=="--image-bench") {
        for(int index:{0,1,5}) {
            bench(formats[index],5120,5120,1024);
            bench(formats[index],17408,5120,1024);
            bench(formats[index],5120,17408,1024);
        }
        return 0;
    }
    if(argc==2 && std::string_view(argv[1])=="--routes") {
        for(const auto& f:formats)routed_oracle(f);
        for(int index:{0,1,2,5,7})routed_oracle(formats[index],1024,5120,true);
        for(int k:{5120,6144,17408})routed_oracle(formats[5],5120,k,true);
        std::cout<<"MXFP8/Q8 route independent qualification passed\n";return 0;
    }
    if(argc==2 && std::string_view(argv[1])=="--two-device") {
        int count=0;checked(cudaGetDeviceCount(&count));if(count<2)return 77;
        checked(cudaSetDevice(0));const auto saved0=ops::installed_device_route_profile();
        checked(cudaSetDevice(1));const auto saved1=ops::installed_device_route_profile();
        auto profile=std::make_shared<ops::DeviceRouteProfile>();
        const auto type=ops::gguf::GgmlType::IQ3_S;
        profile->routes[mx::prefill_route_key(type,5120,5120,mx::PrefillEpilogue::F32)]={{256,"q8"}};
        ops::install_device_route_profile(0,profile);ops::install_device_route_profile(1,nullptr);
        const std::array forward{0,1},reverse{1,0};
        const auto signature=mx::prefill_profile_signature(forward);
        if(signature==mx::prefill_profile_signature(reverse))throw std::runtime_error("rank profile signature ordering");
        int restored=-1;checked(cudaGetDevice(&restored));if(restored!=1)throw std::runtime_error("signature device binding restore");
        for(int device=0;device<2;++device) {
            checked(cudaSetDevice(device));activation_codec();
            const auto expected=device==0?mx::PrefillRoute::Q8:mx::PrefillRoute::Tile;
            if(mx::prefill_route(type,5120,5120,256,mx::PrefillEpilogue::F32)!=expected)
                throw std::runtime_error("a device inherited another device's FP8 route");
            for(const auto& f:formats)run(f,17,256,257,true);
            std::cout<<"MXFP8 device "<<device<<" independent qualification passed\n";
        }
        ops::install_device_route_profile(0,saved0);ops::install_device_route_profile(1,saved1);
        return 0;
    }
    if(argc==2 && std::string_view(argv[1])=="--bench") {
        for(int i=0;i<5;++i)bench(formats[i],5120,5120,256);
        bench(formats[1],17408,5120,256);bench(formats[1],5120,17408,256);
        bench(formats[1],8192,5120,256);return 0;
    }
    for(const auto& f:formats)run(f,17,256,257,true);
    for(const auto& f:formats)routed_oracle(f);
    for(int index:{0,1,2,5,7})routed_oracle(formats[index],1024,5120,true);
    for(int k:{5120,6144,17408})routed_oracle(formats[5],5120,k,true);
    run(formats[1],128,5120,256,false);run(formats[2],33,6144,1024,false);run(formats[5],17,17408,256,false);
    run(formats[7],129,512,1023,true);
    for(const auto& f:formats)for(int scale_case=1;scale_case<=3;++scale_case)run(f,3,256,257,false,scale_case);
    large_slab(formats[1]);
    std::cout<<"MXFP8 independent codec/FP64/public-Op qualification passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
