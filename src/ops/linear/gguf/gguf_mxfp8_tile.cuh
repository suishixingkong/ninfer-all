#pragma once
// Pipeline adapted from 2-com-org/ninfer-5060-qwen at 08c4fb70bec11063cae42eafe1c1b0dc3a7f993e.
// FP8-only private implementation. The local decoder, exact amax and direct FP32 -> E4M3
// conversion preserve this branch's numerical boundaries. No q8_1 route changes.
#include "ggml_bridge_vec.cuh"
#include <mutex>
#include <set>
namespace ninfer::ops::gguf::detail::mxfp8_tile {
struct TileArgs {
    const std::uint8_t* weight;
    std::int64_t row_bytes;
    int rows;
    int k;
    int columns;
    int columns_pad;       // columns rounded up to the 128-column tile
    const std::int8_t* qs; // [columns][k]: int8, or e4m3 bytes in the MXFP8 form
    const float* d;        // [k/32][columns_pad]: carrier bits = UE8M0 exponent << 23
    VecStore out;
    bool mxfp8; // the MXFP8 form (a 120a build): e4m3 weights and activations, UE8M0 scales
};
enum Epi : int {
    kEpiF32      = 0, // FP32 Store
    kEpiBf16     = 1, // BF16 Store
    kEpiBf16Add  = 2, // BF16 Accumulate
    kEpiBf16Silu = 3, // BF16 GateProduct with SiLU
    kEpiGeneric  = 4, // vec_store
};

// What the epilogue reads at (row, column): the gate of a gated product, the output it accumulates
// into, nothing for a store.
template <int EPI>
__device__ __forceinline__ float epi_operand(const VecStore& out, int row, int column) {
    const std::int64_t at = std::int64_t(column) * out.column_stride + row;
    if constexpr (EPI == kEpiBf16Add) {
        return __bfloat162float(out.bf16[at]);
    } else if constexpr (EPI == kEpiBf16Silu) {
        return out.gate[std::int64_t(column) * out.gate_column_stride + row];
    } else if constexpr (EPI == kEpiGeneric) {
        if (out.epilogue == Epilogue::GateProduct) {
            return out.gate[std::int64_t(column) * out.gate_column_stride + row];
        }
        if (out.epilogue == Epilogue::Accumulate) {
            return out.f32 != nullptr ? out.f32[at] : __bfloat162float(out.bf16[at]);
        }
        return 0.0f;
    } else {
        return 0.0f;
    }
}

// vec_store's arithmetic given the operand epi_operand read.
template <int EPI>
__device__ __forceinline__ void epi_finish(const VecStore& out, int row, int column, float value,
                                           float operand) {
    const std::int64_t at = std::int64_t(column) * out.column_stride + row;
    if constexpr (EPI == kEpiF32) {
        out.f32[at] = value;
    } else if constexpr (EPI == kEpiBf16) {
        out.bf16[at] = __float2bfloat16(value);
    } else if constexpr (EPI == kEpiBf16Add) {
        out.bf16[at] = __float2bfloat16(value + operand);
    } else if constexpr (EPI == kEpiBf16Silu) {
        out.bf16[at] = __float2bfloat16(value * vec_silu(operand));
    } else {
        if (out.epilogue == Epilogue::GateProduct) { value *= vec_gate(operand, out.activation); }
        if (out.epilogue == Epilogue::Accumulate) { value = operand + value; }
        if (out.f32 != nullptr) {
            out.f32[at] = value;
        } else {
            out.bf16[at] = __float2bfloat16(value);
        }
    }
}

// The compiled epilogue of a destination.
[[nodiscard]] inline int store_epi(const VecStore& o) {
    if (o.epilogue == Epilogue::Store) { return o.f32 != nullptr ? kEpiF32 : kEpiBf16; }
    if (o.f32 != nullptr) { return kEpiGeneric; }
    if (o.epilogue == Epilogue::Accumulate) { return kEpiBf16Add; }
    if (o.epilogue == Epilogue::GateProduct && o.activation == 0) { return kEpiBf16Silu; }
    return kEpiGeneric;
}
constexpr int kBM = 128, kBN = 128, kStepK = 64, kSubs = kStepK / 32;
constexpr int kConsumers = 256, kProducers = 128, kThreads = kConsumers + kProducers;
constexpr int kASlots = 3, kQSlots = 4;
constexpr int kActSlotQ = kBN * kStepK;
constexpr int kActSlot  = kActSlotQ + kSubs * kBN * 4;
constexpr int kAPlane   = kBM * 32;
constexpr int kFull = 1, kEmpty = 1 + kASlots, kProducerBar = 1 + 2 * kASlots;

template <ggml_type type>
inline constexpr int kScales =
    type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_Q2_K ? 2 : 1;

// The K-quants (minimum terms, Q2_K's per-16 scales) have only the MXFP8 form. Q6_K's 210-byte
// blocks overflow the raw ring's shared memory and stay on the matrix kernel.
template <ggml_type type>
inline constexpr bool kFp8Only = type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K;

// Raw-ring copy unit and the guaranteed alignment of a block's first byte: IQ4_XS decodes with
// 8-byte loads (its 136-byte blocks are 8-byte aligned), every other type with 2-byte ones. A copy
// covers the block's unit-aligned superset; 8-byte units halve the producers' copy instructions
// against 4-byte ones (+4-7% kernel rate); 16-byte ones gain less outside Q4_K (bank conflicts
// in the decode at 16-byte row strides). The over-read stays inside the 256-byte payload padding.
template <ggml_type type>
inline constexpr int kCopy = type == GGML_TYPE_Q4_K ? 16 : 8;
// How the producers copy a block from each of their rows. A row per thread puts 32 rows behind
// every copy instruction. In the MXFP8 form, blocks of 98 bytes and more go a row at a time across
// 16 lanes (32 for IQ4_XS's 17 units), so an instruction covers two rows' contiguous bytes; on the
// RTX 5060 Ti that measured IQ3_XXS +2-4%, IQ3_S +4-6%, IQ4_XS 0-3% and Q4_K +4-10%. The two-bit
// types (66-84 bytes, half those lanes idle) lost about 2% that way and the q8_1 form 1-7%.
template <ggml_type type>
inline constexpr bool kRowCopies = vec::Decoder<type>::kBlockBytes >= 98;
template <ggml_type type>
inline constexpr int kAlign = type == GGML_TYPE_Q4_K    ? 16
                              : type == GGML_TYPE_IQ4_XS ? 8
                              : type == GGML_TYPE_Q2_K   ? 4
                                                         : 2;

// One-scale types visit token tiles fastest, so the token tiles of a row block share its weights
// in L2 (the 27B's large matrices exceed it); the two-scale ones keep row tiles fastest, which
// measured faster for them (their 2.3-2.5 bits per weight matrices mostly fit L2).
template <ggml_type type>
inline constexpr bool kTokensFastest = kScales<type> == 1;

template <ggml_type type>
struct Layout {
    using D                     = vec::Decoder<type>;
    static constexpr int kTable = D::kTableWords; // Q4_K's layout fills 101376 bytes exactly
    // A block's copy-unit-aligned superset at an odd unit stride: a row stride of a 16-byte
    // multiple puts the producers' same-offset decode loads from 32 rows into one bank.
    static constexpr int kUnits =
        ((D::kBlockBytes + kCopy<type> - kAlign<type> + kCopy<type> - 1) / kCopy<type>) | 1;
    static constexpr int kRawRow  = kUnits * kCopy<type>;
    static constexpr int kRawSlot = kBM * kRawRow;
    static constexpr int kASlot   = kSubs * kAPlane + kSubs * kBM * kScales<type> * 4;
    static constexpr int kRawOff  = kTable * 4;
    static constexpr int kAOff    = kRawOff + 2 * kRawSlot;
    static constexpr int kActOff  = kAOff + kASlots * kASlot;
    static constexpr int kBytes   = kActOff + kQSlots * kActSlot;
};

__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void bar_sync(int id, int n) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(int (&a)[4], const void* smem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(s));
}

__device__ __forceinline__ void mma_k32(int (&c)[4], const int (&a)[4], int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                 "{%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&c)[4], int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                 "{%7,%7,%7,%7};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

// The MXFP8 product, block-scaled e4m3: lane 4g supplies A row g's scale, lane 4g + 1 A row g + 8's
// and lane 4g B column g's (thread and byte selector 0).
__device__ __forceinline__ void mma_e4m3_k32(float (&c)[4], const int (&a)[4], int b0, int b1,
                                             unsigned sa, unsigned sb) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
                 "{%13}, {%14,%15};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa),
                   "h"((unsigned short)0), "h"((unsigned short)0), "r"(sb),
                   "h"((unsigned short)0), "h"((unsigned short)0));
}


// Decode grid indices directly to E4M3. The table carries the actual maximum
// selector of each entry, so this retains actual amax rather than a grid bound.
template <ggml_type type>
inline constexpr bool kRawLookup=type==GGML_TYPE_IQ3_XXS || type==GGML_TYPE_IQ3_S ||
    type==GGML_TYPE_IQ2_XXS || type==GGML_TYPE_IQ2_XS || type==GGML_TYPE_IQ2_S;
namespace raw_lookup {
__device__ __forceinline__ unsigned selectors(unsigned w,int shift) {
    return ((w>>shift)&7u)|(((w>>(8+shift))&7u)<<4)|
           (((w>>(16+shift))&7u)<<8)|(((w>>(24+shift))&7u)<<12);
}
__device__ __forceinline__ unsigned selector_max(unsigned s) {
    return max(max(s&7u,(s>>4)&7u),max((s>>8)&7u,(s>>12)&7u));
}
template <ggml_type type>
__device__ __forceinline__ unsigned table_word(const std::uint32_t* grid,int i) {
    if constexpr(type==GGML_TYPE_IQ3_S || type==GGML_TYPE_IQ3_XXS) {
        const unsigned s=selectors(grid[i],type==GGML_TYPE_IQ3_S?1:3);
        return s|(selector_max(s)<<16);
    } else {
        const unsigned a=selectors(grid[2*i],4),b=selectors(grid[2*i+1],4);
        return a|(b<<16)|(max(selector_max(a),selector_max(b))<<30);
    }
}
__device__ __forceinline__ unsigned pair(float hi,float lo) {
    unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(hi),"f"(lo));return r;
}
template <ggml_type type>
__device__ __forceinline__ float magnitude(unsigned i) {
    if constexpr(type==GGML_TYPE_IQ3_S)return float(1+2*i);
    if constexpr(type==GGML_TYPE_IQ3_XXS)return i==7?62.0f:float(4+8*i);
    return i==0?8.0f:i==1?25.0f:43.0f;
}
template <ggml_type type>
__device__ __forceinline__ unsigned decode(const std::uint8_t* b,int u,const std::uint32_t* table,int (&v)[8]) {
    constexpr bool iq3=type==GGML_TYPE_IQ3_S || type==GGML_TYPE_IQ3_XXS;
    constexpr bool two=type==GGML_TYPE_IQ2_S || type==GGML_TYPE_IQ2_XS;
    const float d=vec::half_at(b);float f0,f1;
    unsigned sel[8],sign[8],maximum[2]={0,0};
    if constexpr(type==GGML_TYPE_IQ3_XXS) {
        const unsigned q0=vec::u32_a2(b+2+8*u),q1=vec::u32_a2(b+6+8*u),aux=vec::u32_a2(b+66+4*u);
        f0=d*(.5f+float(aux>>28))*.5f;f1=f0;
#pragma unroll
        for(int l=0;l<4;++l) {
            const unsigned q=(l<2?q0:q1)>>(16*(l&1)),sg=vec::ksigns((aux>>(7*l))&127u);
            sel[2*l]=table[q&255u];sel[2*l+1]=table[(q>>8)&255u];
            sign[2*l]=sg;sign[2*l+1]=sg>>4;
        }
    } else if constexpr(type==GGML_TYPE_IQ3_S) {
        const unsigned q0=vec::u32_a2(b+2+8*u),q1=vec::u32_a2(b+6+8*u),qh=b[66+u],sg=vec::u32_a2(b+74+4*u);
        f0=d*float(1+2*((b[106+u/2]>>(4*(u&1)))&15u));f1=f0;
#pragma unroll
        for(int w=0;w<8;++w) {
            const unsigned index=(((w<4?q0:q1)>>(8*(w&3)))&255u)|((qh<<(8-w))&256u);
            sel[w]=table[index];sign[w]=sg>>(4*w);
        }
    } else {
        unsigned ids[4],sg[4];
        if constexpr(type==GGML_TYPE_IQ2_XXS) {
            const unsigned idx=vec::u32_a2(b+2+8*u),aux=vec::u32_a2(b+6+8*u);
            f0=d*(.5f+float(aux>>28))*.25f;f1=f0;
#pragma unroll
            for(int l=0;l<4;++l){ids[l]=(idx>>(8*l))&255u;sg[l]=vec::ksigns((aux>>(7*l))&127u);}
        } else if constexpr(type==GGML_TYPE_IQ2_XS) {
            const unsigned sc=b[66+u],q0=vec::u32_a2(b+2+8*u),q1=vec::u32_a2(b+6+8*u);
            f0=d*(.5f+float(sc&15u))*.25f;f1=d*(.5f+float(sc>>4))*.25f;
#pragma unroll
            for(int l=0;l<4;++l){unsigned q=(l<2?q0:q1)>>(16*(l&1));ids[l]=q&511u;sg[l]=vec::ksigns((q&65535u)>>9);}
        } else {
            static_assert(type==GGML_TYPE_IQ2_S);
            const unsigned sc=b[74+u],qs=vec::u32_a2(b+2+4*u),signs=vec::u32_a2(b+34+4*u),qh=b[66+u];
            f0=d*(.5f+float(sc&15u))*.25f;f1=d*(.5f+float(sc>>4))*.25f;
#pragma unroll
            for(int l=0;l<4;++l){ids[l]=((qs>>(8*l))&255u)|((qh<<(8-2*l))&768u);sg[l]=signs>>(8*l);}
        }
#pragma unroll
        for(int l=0;l<4;++l) {
            const unsigned word=table[ids[l]];const int h=two?l/2:0;
            maximum[h]=max(maximum[h],word>>30);
            sel[2*l]=word&0x3333u;sel[2*l+1]=(word>>16)&0x3333u;
            sign[2*l]=sg[l];sign[2*l+1]=sg[l]>>4;
        }
    }
    if constexpr(iq3) {
#pragma unroll
        for(int j=0;j<8;++j){maximum[0]=max(maximum[0],sel[j]>>16);sel[j]&=65535u;}
    }
    float amax=fabsf(f0*magnitude<type>(maximum[0]));
    if constexpr(two)amax=fmaxf(amax,fabsf(f1*magnitude<type>(maximum[1])));
    int e=0;const float fraction=frexpf(amax,&e);e-=9;if(fraction>.875f)++e;
    const unsigned exponent=amax==0?127u:unsigned(max(-127,min(127,e))+127);
    const float inv=ldexpf(1.0f,127-int(exponent));unsigned lo[2],hi[2];
#pragma unroll
    for(int h=0;h<(two?2:1);++h) {
        const float f=h?f1:f0;
        if constexpr(iq3) {
            float m[8];
#pragma unroll
            for(int j=0;j<8;++j)m[j]=(magnitude<type>(j)*f)*inv;
            lo[h]=pair(m[1],m[0])|(pair(m[3],m[2])<<16);
            hi[h]=pair(m[5],m[4])|(pair(m[7],m[6])<<16);
        } else {lo[h]=pair((25.f*f)*inv,(8.f*f)*inv)|(pair(0,(43.f*f)*inv)<<16);hi[h]=0;}
    }
#pragma unroll
    for(int j=0;j<8;++j) {
        const int h=two?j/4:0;
        const unsigned flips=(((sign[j]&15u)*0x10204080u)&0x80808080u);
        // XOR also handles a negative or signed-zero stored block scale.
        v[j]=int(__byte_perm(lo[h],hi[h],sel[j])^flips);
    }
    return exponent;
}
} // namespace raw_lookup

// Match the existing cuBLASLt path: decode stored blocks in FP32, actual per-32 amax,
// round directly to E4M3 under a power-of-two scale; no FP16 intermediate or range bound.
template <ggml_type type>
__device__ __forceinline__ unsigned fp8_decode(const std::uint8_t* b, int u,
                                               const std::uint32_t* tab, int (&out)[8]) {
    if constexpr(kRawLookup<type>)return raw_lookup::decode<type>(b,u,tab,out);
    vec::Slice sl;
    vec::Decoder<type>::decode(b,u,tab,sl);
    float v[32]; float amax=0.0f;
#pragma unroll
    for(int j=0;j<32;++j) {
        const unsigned byte=(unsigned(sl.w[j/4])>>(8*(j%4)))&255u;
        if constexpr(type==GGML_TYPE_Q2_K) {
            v[j]=j<16? sl.f[0]*float(byte)-sl.f[2] : sl.f[1]*float(byte)-sl.f[3];
        } else if constexpr(type==GGML_TYPE_Q4_K) {
            v[j]=sl.f[0]*float(byte)-sl.f[1];
        } else {
            const float c=float(static_cast<signed char>(byte));
            if constexpr(type==GGML_TYPE_IQ2_XS || type==GGML_TYPE_IQ2_S) {
                v[j]=(j<16?sl.f[0]:sl.f[1])*c;
            } else v[j]=sl.f[0]*c;
        }
        amax=fmaxf(amax,fabsf(v[j]));
    }
    int e=0;const float f=frexpf(amax,&e);
    e-=9;if(f>0.875f)++e;
    const unsigned exponent=amax==0.0f?127u:unsigned(max(-127,min(127,e))+127);
    const float inv=ldexpf(1.0f,127-int(exponent));
#pragma unroll
    for(int j=0;j<8;++j) {
        unsigned short lo,hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(lo):"f"(v[4*j+1]*inv),"f"(v[4*j]*inv));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(hi):"f"(v[4*j+3]*inv),"f"(v[4*j+2]*inv));
        out[j]=int(unsigned(lo)|(unsigned(hi)<<16));
    }
    return exponent;
}

// Byte offset of half h (16 bytes) of weight row r in a 32-value plane, swizzled for ldmatrix.
__device__ __forceinline__ int a_offset(int r, int h) { return r * 32 + ((h ^ ((r >> 2) & 1)) << 4); }

// Chunk c (16 bytes) of token r in an activation stage (64 values per token), swizzled for ldmatrix.
__device__ __forceinline__ int act_offset(int r, int c) {
    return r * kStepK + ((c ^ ((r >> 1) & 3)) << 4);
}

// Row-scale slot of row r: rows r and r + 8 of a 16-row tile are adjacent (one load per tile).
__device__ __forceinline__ int scale_index(int r) {
    return (r & ~15) | ((r & 7) << 1) | ((r >> 3) & 1);
}

// Stages before the end at which the producers pull the epilogue's reads into L2.
constexpr int kPrefetchStages = 16;

template <ggml_type type, int KS, int EPI, bool FP8 = false>
__launch_bounds__(kThreads, 1) __global__ void kernel(TileArgs p) {
#if !defined(NINFER_SM120_FP8) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200)
    __trap(); // dispatched on sm_120 only
#else
    using D                       = vec::Decoder<type>;
    using L                       = Layout<type>;
    constexpr int kS              = kScales<type>;
    constexpr int kStagesPerBlock = D::kBlockElems / kStepK;
    static_assert(kSubs == 2, "tile kernel: two 32-value sub-blocks per stage");
    extern __shared__ __align__(16) std::uint8_t smem[];
    auto* table = reinterpret_cast<std::uint32_t*>(smem);
    if constexpr (D::kTableWords > 0) {
        // Keep global table loads independent before the shared stores.
        constexpr int count=kRawLookup<type> && type!=GGML_TYPE_IQ3_XXS && type!=GGML_TYPE_IQ3_S ? D::kTableWords/2 : D::kTableWords;
        constexpr int n=(count+kThreads-1)/kThreads;
        std::uint32_t words[n];
#pragma unroll
        for(int j=0;j<n;++j) {
            int i=int(threadIdx.x)+j*kThreads;
            if(i<count) {
                if constexpr(kRawLookup<type>)words[j]=raw_lookup::table_word<type>(D::table(),i);
                else words[j]=D::table()[i];
            }
        }
#pragma unroll
        for(int j=0;j<n;++j) {int i=int(threadIdx.x)+j*kThreads;if(i<count)table[i]=words[j];}
    }
    __syncthreads();
    const int tid   = threadIdx.x;
    const int k     = KS != 0 ? KS : p.k;
    const int iters = k / kStepK;
    const int nb    = k / D::kBlockElems;
    const int row0  = (kTokensFastest<type> ? blockIdx.y : blockIdx.x) * kBM;
    const int tok0  = (kTokensFastest<type> ? blockIdx.x : blockIdx.y) * kBN;

    if (tid >= kConsumers) {
        // Producers: thread pt owns weight row pt (raw copies and decode) and a share of the
        // activation copies.
        const int pt             = tid - kConsumers;
        const int row            = min(row0 + pt, p.rows - 1);
        const std::uint8_t* wrow = p.weight + std::int64_t(row) * p.row_bytes;
        const auto issue_raw     = [&](int b) {
            if constexpr (FP8 && kRowCopies<type>) {
                constexpr int kLanes = L::kUnits <= 16 ? 16 : 32; // per row
                static_assert(L::kUnits <= 32);
                std::uint8_t* slot = smem + L::kRawOff + (b & 1) * L::kRawSlot;
                const int lane = pt & 31, unit = lane % kLanes;
#pragma unroll 4
                for (int j = 0; j < kLanes; ++j) {
                    const int r = (pt & ~31) + j * (32 / kLanes) + lane / kLanes;
                    const std::uint8_t* src =
                        p.weight + std::int64_t(min(row0 + r, p.rows - 1)) * p.row_bytes +
                        std::int64_t(b) * D::kBlockBytes;
                    const auto* base = reinterpret_cast<const std::uint8_t*>(
                        reinterpret_cast<std::uintptr_t>(src) & ~std::uintptr_t(kCopy<type> - 1));
                    const int n =
                        int((src + D::kBlockBytes - base + kCopy<type> - 1) / kCopy<type>);
                    if (unit < n) {
                        std::uint8_t* dst = slot + r * L::kRawRow + kCopy<type> * unit;
                        if constexpr (kCopy<type> == 16) {
                            cp_async16(dst, base + 16 * unit);
                        } else {
                            cp_async8(dst, base + 8 * unit);
                        }
                    }
                }
                return;
            }
            const std::uint8_t* src = wrow + std::int64_t(b) * D::kBlockBytes;
            const auto* base        = reinterpret_cast<const std::uint8_t*>(
                reinterpret_cast<std::uintptr_t>(src) & ~std::uintptr_t(kCopy<type> - 1));
            const int n       = int((src + D::kBlockBytes - base + kCopy<type> - 1) / kCopy<type>);
            std::uint8_t* dst = smem + L::kRawOff + (b & 1) * L::kRawSlot + pt * L::kRawRow;
            for (int j = 0; j < n; ++j) {
                if constexpr (kCopy<type> == 16) {
                    cp_async16(dst + 16 * j, base + 16 * j);
                } else if constexpr (kCopy<type> == 8) {
                    cp_async8(dst + 8 * j, base + 8 * j);
                } else {
                    cp_async4(dst + 4 * j, base + 4 * j);
                }
            }
        };
        const auto issue_act = [&](int i) {
            std::uint8_t* q = smem + L::kActOff + (i % kQSlots) * kActSlot;
#pragma unroll
            for (int j = 0; j < kActSlotQ / 16 / kProducers; ++j) {
                const int c = pt + j * kProducers;
                const int r = c >> 2, part = c & 3;
                const int source = min(tok0 + r, p.columns - 1);
                cp_async16(q + act_offset(r, part),
                           p.qs + std::int64_t(source) * k + i * kStepK + part * 16);
            }
            if (pt < kSubs * kBN / 4) {
                const int u = pt / (kBN / 4), c = pt % (kBN / 4);
                cp_async16(q + kActSlotQ + (u * kBN + 4 * c) * 4,
                           p.d + std::int64_t(i * kSubs + u) * p.columns_pad + tok0 + 4 * c);
            }
        };
        // The epilogue's reads (the residual it accumulates into, the gate it multiplies by) are
        // pulled into L2 some stages before the consumers need them: with one CTA per SM nothing
        // else hides their DRAM latency.
        const auto prefetch_epilogue = [&] {
            const bool gated = p.out.epilogue == Epilogue::GateProduct;
            if (!gated && p.out.epilogue != Epilogue::Accumulate) { return; }
            const int bytes         = gated || p.out.f32 != nullptr ? 4 : 2;
            const int rows_per_line = 128 / bytes;
            const int lines         = kBM / rows_per_line;
            for (int j = pt; j < kBN * lines; j += kProducers) {
                const int col = tok0 + j / lines, r = row0 + (j % lines) * rows_per_line;
                if (col >= p.columns || r >= p.rows) { continue; }
                const void* at =
                    gated ? static_cast<const void*>(p.out.gate + std::int64_t(col) * p.out.gate_column_stride + r)
                    : p.out.f32 != nullptr
                        ? static_cast<const void*>(p.out.f32 + std::int64_t(col) * p.out.column_stride + r)
                        : static_cast<const void*>(p.out.bf16 + std::int64_t(col) * p.out.column_stride + r);
                asm volatile("prefetch.global.L2 [%0];" ::"l"(at));
            }
        };
        const int prefetch_at = max(0, iters - kPrefetchStages);
        issue_raw(0);
        issue_act(0);
        cp_async_commit();
        for (int i = 0; i < iters; ++i) {
            const int s = i % kASlots;
            if (i >= kASlots) { bar_sync(kEmpty + s, kThreads); } // consumers are done with i - 3
            if constexpr (EPI == kEpiBf16Add || EPI == kEpiBf16Silu || EPI == kEpiGeneric) {
                if (i == prefetch_at) { prefetch_epilogue(); }
            }
            if (i + 1 < iters) { issue_act(i + 1); }
            if (i % kStagesPerBlock == 0 && i / kStagesPerBlock + 1 < nb) {
                issue_raw(i / kStagesPerBlock + 1);
            }
            cp_async_commit();
            cp_async_wait<1>();
            bar_sync(kProducerBar, kProducers);
            const int b  = i / kStagesPerBlock;
            const int ph = int((reinterpret_cast<std::uintptr_t>(wrow) +
                                std::uint64_t(b) * D::kBlockBytes) & (kCopy<type> - 1));
            const std::uint8_t* blk =
                smem + L::kRawOff + (b & 1) * L::kRawSlot + pt * L::kRawRow + ph;
            std::uint8_t* as = smem + L::kAOff + s * L::kASlot;
            auto* sc         = reinterpret_cast<float*>(as + kSubs * kAPlane);
#pragma unroll
            for (int us = 0; us < kSubs; ++us) {
                std::uint8_t* a = as + us * kAPlane;
                if constexpr (FP8) {
                    int v[8];
                    const unsigned e =
                        fp8_decode<type>(blk, (i % kStagesPerBlock) * kSubs + us, table, v);
                    *reinterpret_cast<int4*>(a + a_offset(pt, 0)) =
                        make_int4(v[0], v[1], v[2], v[3]);
                    *reinterpret_cast<int4*>(a + a_offset(pt, 1)) =
                        make_int4(v[4], v[5], v[6], v[7]);
                    reinterpret_cast<unsigned*>(sc)[us * kBM + scale_index(pt)] = e;
                    continue;
                }
                vec::Slice sl;
                D::decode(blk, (i % kStagesPerBlock) * kSubs + us, table, sl);
                *reinterpret_cast<int4*>(a + a_offset(pt, 0)) =
                    make_int4(sl.w[0], sl.w[1], sl.w[2], sl.w[3]);
                *reinterpret_cast<int4*>(a + a_offset(pt, 1)) =
                    make_int4(sl.w[4], sl.w[5], sl.w[6], sl.w[7]);
                if constexpr (kS == 1) {
                    sc[us * kBM + scale_index(pt)] = sl.f[0];
                } else {
                    *reinterpret_cast<float2*>(sc + (us * kBM + scale_index(pt)) * 2) =
                        make_float2(sl.f[0], sl.f[1]);
                }
            }
            bar_arrive(kFull + s, kThreads);
        }
        cp_async_wait<0>();
        return;
    }

    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int lm_row = (lane & 7) + 8 * ((lane >> 3) & 1), lm_half = lane >> 4;
    float acc[4][4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { acc[m][n][j] = 0.0f; }
        }
    }
    // Fragments of one 32-value sub-block: A for the warp's 4 row tiles, B for its 4 token tiles.
    struct Frag {
        int a[4][4];
        int b[2][4];
    };
    const auto load_frag = [&](Frag& f, int i, int su) {
        const std::uint8_t* as = smem + L::kAOff + (i % kASlots) * L::kASlot + su * kAPlane;
        const std::uint8_t* q  = smem + L::kActOff + (i % kQSlots) * kActSlot;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            ldmatrix_x4(f.a[m], as + a_offset(wm * 64 + m * 16 + lm_row, lm_half));
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int j   = lane >> 3;
            const int tok = wn * 32 + (2 * np + (j >> 1)) * 8 + (lane & 7);
            ldmatrix_x4(f.b[np], q + act_offset(tok, 2 * su + (j & 1)));
        }
    };
    const auto compute = [&](const Frag& f, int i, int su) {
        const float* rsc = reinterpret_cast<const float*>(smem + L::kAOff +
                                                          (i % kASlots) * L::kASlot +
                                                          kSubs * kAPlane);
        const float* dsm = reinterpret_cast<const float*>(smem + L::kActOff +
                                                          (i % kQSlots) * kActSlot + kActSlotQ);
        if constexpr (FP8) {
            const auto* rsu = reinterpret_cast<const unsigned*>(rsc);
            unsigned sb[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                sb[n] = __float_as_uint(dsm[su * kBN + wn * 32 + n * 8 + g]) >> 23;
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const unsigned sa = rsu[su * kBM + wm * 64 + m * 16 + 2 * g + (t & 1)];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_e4m3_k32(acc[m][n], f.a[m], f.b[n >> 1][2 * (n & 1)],
                                 f.b[n >> 1][2 * (n & 1) + 1], sa, sb[n]);
                }
            }
        } else {
            float2 dv[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                dv[n] = *reinterpret_cast<const float2*>(dsm + su * kBN + wn * 32 + n * 8 + 2 * t);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                // Rows g and g + 8 (scale_index).
                const int rs = su * kBM + wm * 64 + m * 16 + 2 * g;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int b0 = f.b[n >> 1][2 * (n & 1)], b1 = f.b[n >> 1][2 * (n & 1) + 1];
                    if constexpr (kS == 1) {
                        const float2 sr = *reinterpret_cast<const float2*>(rsc + rs);
                        int c[4];
                        mma_k32(c, f.a[m], b0, b1);
                        acc[m][n][0] = fmaf(float(c[0]), sr.x * dv[n].x, acc[m][n][0]);
                        acc[m][n][1] = fmaf(float(c[1]), sr.x * dv[n].y, acc[m][n][1]);
                        acc[m][n][2] = fmaf(float(c[2]), sr.y * dv[n].x, acc[m][n][2]);
                        acc[m][n][3] = fmaf(float(c[3]), sr.y * dv[n].y, acc[m][n][3]);
                    } else {
                        const float4 sr = *reinterpret_cast<const float4*>(rsc + rs * 2);
                        int c0[4], c1[4];
                        mma_k16(c0, f.a[m][0], f.a[m][1], b0);
                        mma_k16(c1, f.a[m][2], f.a[m][3], b1);
                        acc[m][n][0] = fmaf(fmaf(float(c0[0]), sr.x, float(c1[0]) * sr.y), dv[n].x,
                                            acc[m][n][0]);
                        acc[m][n][1] = fmaf(fmaf(float(c0[1]), sr.x, float(c1[1]) * sr.y), dv[n].y,
                                            acc[m][n][1]);
                        acc[m][n][2] = fmaf(fmaf(float(c0[2]), sr.z, float(c1[2]) * sr.w), dv[n].x,
                                            acc[m][n][2]);
                        acc[m][n][3] = fmaf(fmaf(float(c0[3]), sr.z, float(c1[3]) * sr.w), dv[n].y,
                                            acc[m][n][3]);
                    }
                }
            }
        }
    };
    Frag f0, f1;
    bar_sync(kFull, kThreads);
    if constexpr (kS == 2 && !FP8) {
        // Two-scale types run twice the MMAs per value; their fragments are not double-buffered
        // (registers).
        for (int i = 0; i < iters; ++i) {
            if (i > 0) { bar_sync(kFull + i % kASlots, kThreads); }
#pragma unroll
            for (int su = 0; su < kSubs; ++su) {
                load_frag(f0, i, su);
                compute(f0, i, su);
            }
            bar_arrive(kEmpty + i % kASlots, kThreads);
        }
    } else {
        // The next sub-block's fragments load while this one multiplies.
        load_frag(f0, 0, 0);
        for (int i = 0; i < iters; ++i) {
            load_frag(f1, i, 1);
            compute(f0, i, 0);
            if (i + 1 < iters) {
                bar_sync(kFull + (i + 1) % kASlots, kThreads);
                load_frag(f0, i + 1, 0);
            }
            compute(f1, i, 1);
            bar_arrive(kEmpty + i % kASlots, kThreads);
        }
    }
    (void)f1;
    // Per 16-row tile, every operand the epilogue reads (the residual, the gate) is loaded before
    // any store, so the loads overlap instead of each waiting behind the stores it might alias.
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float operand[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = row0 + wm * 64 + m * 16 + g + 8 * (j >> 1);
                const int c = tok0 + wn * 32 + n * 8 + 2 * t + (j & 1);
                operand[n][j] = r < p.rows && c < p.columns ? epi_operand<EPI>(p.out, r, c) : 0.0f;
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = row0 + wm * 64 + m * 16 + g + 8 * (j >> 1);
                const int c = tok0 + wn * 32 + n * 8 + 2 * t + (j & 1);
                if (r < p.rows && c < p.columns) {
                    epi_finish<EPI>(p.out, r, c, acc[m][n][j], operand[n][j]);
                }
            }
        }
    }
#endif
}

template <ggml_type type, int KS, int EPI, bool FP8>
void launch_k(const TileArgs& args, cudaStream_t stream) {
    auto* kern = kernel<type, KS, EPI, FP8>;
    int device=0;
    check(cudaGetDevice(&device),"tile current device");
    static std::mutex attribute_mutex;
    static std::set<int> raised;
    {
        std::lock_guard lock(attribute_mutex);
        if(!raised.contains(device)) {
            check(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       Layout<type>::kBytes),"tile shared memory");
            raised.insert(device);
        }
    }
    const unsigned row_tiles   = (args.rows + kBM - 1) / kBM;
    const unsigned token_tiles = (args.columns + kBN - 1) / kBN;
    const dim3 grid = kTokensFastest<type> ? dim3(token_tiles, row_tiles) : dim3(row_tiles, token_tiles);
    kern<<<grid, kThreads, Layout<type>::kBytes, stream>>>(args);
    check(cudaGetLastError(), "tile product launch");
}


template <ggml_type type>
void launch(const TileArgs& args,cudaStream_t stream) {
    switch(store_epi(args.out)) {
    case kEpiF32:return launch_k<type,0,kEpiF32,true>(args,stream);
    case kEpiBf16:return launch_k<type,0,kEpiBf16,true>(args,stream);
    case kEpiBf16Add:return launch_k<type,0,kEpiBf16Add,true>(args,stream);
    case kEpiBf16Silu:return launch_k<type,0,kEpiBf16Silu,true>(args,stream);
    default:return launch_k<type,0,kEpiGeneric,true>(args,stream);
    }
}

} // namespace ninfer::ops::gguf::detail::mxfp8_tile
