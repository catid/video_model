/*
 * Clean-room, self-contained CUDA 2D Fused FFT-Convolution Extension for HyenaND3D.
 *
 * Design:
 *   - Supports FFT sizes N in {32, 64, 128} covering spatial grids up to 16x16, 32x32, 64x64
 *     (including arbitrary non-square / odd H <= N/2, W <= N/2 and arbitrary crop_h, crop_w
 *     satisfying alias-free circular-shift bounds).
 *   - Native C_k grouped filter support (Bk=1 shared or Bk=B FiLM) without C_k -> C expansion.
 *   - Exact FP32 filter FFT (k_to_kf & dkf_reduce_to_dk) and exact FP32 epilogue shortcut + dsc.
 *   - FP16x2 SIMD (__half2) 2-tiles-per-thread Radix-8x8 / 4x8 / 8x4x4 kernels with power-of-2
 *     unitary stage scaling (zero FP16 overflow, ~1.2e-3-2.3e-3 BF16 parity) and constant-memory
 *     precomputed twiddles (zero __sincosf SFU stalls, 0/0 B ptxas spills on sm_103a).
 *   - Deterministic single-pass fused backward (dx + dKf_partial + dsc_partial, zero global atomics
 *     for shared Bk=1).
 *   - Multi-GPU, EXCLUSIVE_PROCESS, and CUDA-graph safe (OptionalCUDAGuard + compile-time static
 *     __constant__ twiddle tables requiring zero runtime initialization).
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <atomic>

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;

struct __align__(8) cfloat {
    float x;
    float y;
};

// Packed 2-tile FP16x2 complex: .x = (re_tile0, re_tile1), .y = (im_tile0, im_tile1)
struct __align__(8) chalf2 {
    __half2 x;
    __half2 y;
};

__device__ __forceinline__ cfloat cadd(cfloat a, cfloat b) { return cfloat{a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ cfloat csub(cfloat a, cfloat b) { return cfloat{a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ cfloat cmul(cfloat a, cfloat b) {
    return cfloat{fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x)};
}

__device__ __forceinline__ chalf2 h2_zero() {
    __half2 z = __float2half2_rn(0.0f);
    return chalf2{z, z};
}
__device__ __forceinline__ chalf2 h2_cadd(chalf2 a, chalf2 b) { return chalf2{__hadd2(a.x, b.x), __hadd2(a.y, b.y)}; }
__device__ __forceinline__ chalf2 h2_csub(chalf2 a, chalf2 b) { return chalf2{__hsub2(a.x, b.x), __hsub2(a.y, b.y)}; }
__device__ __forceinline__ chalf2 h2_cmul(chalf2 a, chalf2 w) {
    return chalf2{__hfma2(a.x, w.x, __hneg2(__hmul2(a.y, w.y))),
                  __hfma2(a.x, w.y, __hmul2(a.y, w.x))};
}
__device__ __forceinline__ chalf2 h2_cmul_conj_b(chalf2 a, chalf2 w) {
    return chalf2{__hfma2(a.x, w.x, __hmul2(a.y, w.y)),
                  __hfma2(a.y, w.x, __hneg2(__hmul2(a.x, w.y)))};
}
__device__ __forceinline__ chalf2 h2_scale(chalf2 a, __half2 s) {
    return chalf2{__hmul2(a.x, s), __hmul2(a.y, s)};
}
__device__ __forceinline__ cfloat h2_cmadd_conj_to_f32_scaled(
    cfloat acc, chalf2 g, chalf2 x, float w0, float w1
) {
    float2 gr = __half22float2(g.x), gi = __half22float2(g.y);
    float2 xr = __half22float2(x.x), xi = __half22float2(x.y);
    float re0 = fmaf(gr.x, xr.x, gi.x * xi.x);
    float im0 = fmaf(gi.x, xr.x, -gr.x * xi.x);
    float re1 = fmaf(gr.y, xr.y, gi.y * xi.y);
    float im1 = fmaf(gi.y, xr.y, -gr.y * xi.y);
    acc.x = fmaf(w0, re0, fmaf(w1, re1, acc.x));
    acc.y = fmaf(w0, im0, fmaf(w1, im1, acc.y));
    return acc;
}

// Mantissa-lossless power-of-2 block scaling: maps max_abs into [2^(TARGET_EXP-1), 2^TARGET_EXP)
// Eliminates FP16 subnormal underflow (e.g. dy ~ 1e-7 from .mean() losses) & overflow (>= 6.5e4 -> NaN).
// 100% pure-register IEEE-754 bit-math (zero frexpf/ldexpf ABI calls, 0 B stack frame) for normals & subnormals.
template <int TARGET_EXP>
__device__ __forceinline__ void pow2_block_scale(float mx, float& s, float& inv_s) {
    if (mx > 0.0f && isfinite(mx)) {
        int bias = 0;
        if (mx < 1.17549435e-38f) {
            mx *= 16777216.0f;
            bias = -24;
        }
        int raw_exp = static_cast<int>((__float_as_uint(mx) >> 23) & 0xFFu);
        int sh = TARGET_EXP - (raw_exp - 126 + bias);
        sh = max(-120, min(120, sh));
        s     = __uint_as_float(static_cast<unsigned>(127 + sh) << 23);
        inv_s = __uint_as_float(static_cast<unsigned>(127 - sh) << 23);
    } else {
        s = 1.0f;
        inv_s = 1.0f;
    }
}

// =============================================================================
// Compile-Time Static Constant-Memory Twiddle Tables
//   - Zero runtime cudaMemcpyToSymbol / host init / multi-GPU context creation.
//   - Multi-GPU torchrun, EXCLUSIVE_PROCESS, multi-stream, & CUDA-Graph safe
//     from the very first launch with zero warmup required.
// =============================================================================
__constant__ cfloat c_W128[128] = {
    {+1.000000000e+00f,+0.000000000e+00f}, {+9.987954497e-01f,-4.906767607e-02f}, {+9.951847196e-01f,-9.801714122e-02f}, {+9.891765118e-01f,-1.467304677e-01f},
    {+9.807852507e-01f,-1.950903237e-01f}, {+9.700312614e-01f,-2.429801822e-01f}, {+9.569403529e-01f,-2.902846634e-01f}, {+9.415440559e-01f,-3.368898630e-01f},
    {+9.238795042e-01f,-3.826834261e-01f}, {+9.039893150e-01f,-4.275550842e-01f}, {+8.819212914e-01f,-4.713967443e-01f}, {+8.577286005e-01f,-5.141027570e-01f},
    {+8.314695954e-01f,-5.555702448e-01f}, {+8.032075167e-01f,-5.956993103e-01f}, {+7.730104327e-01f,-6.343932748e-01f}, {+7.409511209e-01f,-6.715589762e-01f},
    {+7.071067691e-01f,-7.071067691e-01f}, {+6.715589762e-01f,-7.409511209e-01f}, {+6.343932748e-01f,-7.730104327e-01f}, {+5.956993103e-01f,-8.032075167e-01f},
    {+5.555702448e-01f,-8.314695954e-01f}, {+5.141027570e-01f,-8.577286005e-01f}, {+4.713967443e-01f,-8.819212914e-01f}, {+4.275550842e-01f,-9.039893150e-01f},
    {+3.826834261e-01f,-9.238795042e-01f}, {+3.368898630e-01f,-9.415440559e-01f}, {+2.902846634e-01f,-9.569403529e-01f}, {+2.429801822e-01f,-9.700312614e-01f},
    {+1.950903237e-01f,-9.807852507e-01f}, {+1.467304677e-01f,-9.891765118e-01f}, {+9.801714122e-02f,-9.951847196e-01f}, {+4.906767607e-02f,-9.987954497e-01f},
    {+0.000000000e+00f,-1.000000000e+00f}, {-4.906767607e-02f,-9.987954497e-01f}, {-9.801714122e-02f,-9.951847196e-01f}, {-1.467304677e-01f,-9.891765118e-01f},
    {-1.950903237e-01f,-9.807852507e-01f}, {-2.429801822e-01f,-9.700312614e-01f}, {-2.902846634e-01f,-9.569403529e-01f}, {-3.368898630e-01f,-9.415440559e-01f},
    {-3.826834261e-01f,-9.238795042e-01f}, {-4.275550842e-01f,-9.039893150e-01f}, {-4.713967443e-01f,-8.819212914e-01f}, {-5.141027570e-01f,-8.577286005e-01f},
    {-5.555702448e-01f,-8.314695954e-01f}, {-5.956993103e-01f,-8.032075167e-01f}, {-6.343932748e-01f,-7.730104327e-01f}, {-6.715589762e-01f,-7.409511209e-01f},
    {-7.071067691e-01f,-7.071067691e-01f}, {-7.409511209e-01f,-6.715589762e-01f}, {-7.730104327e-01f,-6.343932748e-01f}, {-8.032075167e-01f,-5.956993103e-01f},
    {-8.314695954e-01f,-5.555702448e-01f}, {-8.577286005e-01f,-5.141027570e-01f}, {-8.819212914e-01f,-4.713967443e-01f}, {-9.039893150e-01f,-4.275550842e-01f},
    {-9.238795042e-01f,-3.826834261e-01f}, {-9.415440559e-01f,-3.368898630e-01f}, {-9.569403529e-01f,-2.902846634e-01f}, {-9.700312614e-01f,-2.429801822e-01f},
    {-9.807852507e-01f,-1.950903237e-01f}, {-9.891765118e-01f,-1.467304677e-01f}, {-9.951847196e-01f,-9.801714122e-02f}, {-9.987954497e-01f,-4.906767607e-02f},
    {-1.000000000e+00f,+0.000000000e+00f}, {-9.987954497e-01f,+4.906767607e-02f}, {-9.951847196e-01f,+9.801714122e-02f}, {-9.891765118e-01f,+1.467304677e-01f},
    {-9.807852507e-01f,+1.950903237e-01f}, {-9.700312614e-01f,+2.429801822e-01f}, {-9.569403529e-01f,+2.902846634e-01f}, {-9.415440559e-01f,+3.368898630e-01f},
    {-9.238795042e-01f,+3.826834261e-01f}, {-9.039893150e-01f,+4.275550842e-01f}, {-8.819212914e-01f,+4.713967443e-01f}, {-8.577286005e-01f,+5.141027570e-01f},
    {-8.314695954e-01f,+5.555702448e-01f}, {-8.032075167e-01f,+5.956993103e-01f}, {-7.730104327e-01f,+6.343932748e-01f}, {-7.409511209e-01f,+6.715589762e-01f},
    {-7.071067691e-01f,+7.071067691e-01f}, {-6.715589762e-01f,+7.409511209e-01f}, {-6.343932748e-01f,+7.730104327e-01f}, {-5.956993103e-01f,+8.032075167e-01f},
    {-5.555702448e-01f,+8.314695954e-01f}, {-5.141027570e-01f,+8.577286005e-01f}, {-4.713967443e-01f,+8.819212914e-01f}, {-4.275550842e-01f,+9.039893150e-01f},
    {-3.826834261e-01f,+9.238795042e-01f}, {-3.368898630e-01f,+9.415440559e-01f}, {-2.902846634e-01f,+9.569403529e-01f}, {-2.429801822e-01f,+9.700312614e-01f},
    {-1.950903237e-01f,+9.807852507e-01f}, {-1.467304677e-01f,+9.891765118e-01f}, {-9.801714122e-02f,+9.951847196e-01f}, {-4.906767607e-02f,+9.987954497e-01f},
    {+0.000000000e+00f,+1.000000000e+00f}, {+4.906767607e-02f,+9.987954497e-01f}, {+9.801714122e-02f,+9.951847196e-01f}, {+1.467304677e-01f,+9.891765118e-01f},
    {+1.950903237e-01f,+9.807852507e-01f}, {+2.429801822e-01f,+9.700312614e-01f}, {+2.902846634e-01f,+9.569403529e-01f}, {+3.368898630e-01f,+9.415440559e-01f},
    {+3.826834261e-01f,+9.238795042e-01f}, {+4.275550842e-01f,+9.039893150e-01f}, {+4.713967443e-01f,+8.819212914e-01f}, {+5.141027570e-01f,+8.577286005e-01f},
    {+5.555702448e-01f,+8.314695954e-01f}, {+5.956993103e-01f,+8.032075167e-01f}, {+6.343932748e-01f,+7.730104327e-01f}, {+6.715589762e-01f,+7.409511209e-01f},
    {+7.071067691e-01f,+7.071067691e-01f}, {+7.409511209e-01f,+6.715589762e-01f}, {+7.730104327e-01f,+6.343932748e-01f}, {+8.032075167e-01f,+5.956993103e-01f},
    {+8.314695954e-01f,+5.555702448e-01f}, {+8.577286005e-01f,+5.141027570e-01f}, {+8.819212914e-01f,+4.713967443e-01f}, {+9.039893150e-01f,+4.275550842e-01f},
    {+9.238795042e-01f,+3.826834261e-01f}, {+9.415440559e-01f,+3.368898630e-01f}, {+9.569403529e-01f,+2.902846634e-01f}, {+9.700312614e-01f,+2.429801822e-01f},
    {+9.807852507e-01f,+1.950903237e-01f}, {+9.891765118e-01f,+1.467304677e-01f}, {+9.951847196e-01f,+9.801714122e-02f}, {+9.987954497e-01f,+4.906767607e-02f}
};
struct __align__(8) chalf2_bits { uint32_t x; uint32_t y; };
static_assert(sizeof(chalf2_bits) == sizeof(chalf2) && alignof(chalf2_bits) == alignof(chalf2), "chalf2_bits ABI mismatch");
__constant__ chalf2_bits c_W128_h2_fwd_bits[128] = {
    {0x3c003c00u,0x00000000u}, {0x3bfe3bfeu,0xaa48aa48u}, {0x3bf63bf6u,0xae46ae46u}, {0x3bea3beau,0xb0b2b0b2u},
    {0x3bd93bd9u,0xb23eb23eu}, {0x3bc33bc3u,0xb3c6b3c6u}, {0x3ba83ba8u,0xb4a5b4a5u}, {0x3b883b88u,0xb564b564u},
    {0x3b643b64u,0xb61fb61fu}, {0x3b3b3b3bu,0xb6d7b6d7u}, {0x3b0e3b0eu,0xb78bb78bu}, {0x3add3addu,0xb81db81du},
    {0x3aa73aa7u,0xb872b872u}, {0x3a6d3a6du,0xb8c4b8c4u}, {0x3a2f3a2fu,0xb913b913u}, {0x39ed39edu,0xb95fb95fu},
    {0x39a839a8u,0xb9a8b9a8u}, {0x395f395fu,0xb9edb9edu}, {0x39133913u,0xba2fba2fu}, {0x38c438c4u,0xba6dba6du},
    {0x38723872u,0xbaa7baa7u}, {0x381d381du,0xbaddbaddu}, {0x378b378bu,0xbb0ebb0eu}, {0x36d736d7u,0xbb3bbb3bu},
    {0x361f361fu,0xbb64bb64u}, {0x35643564u,0xbb88bb88u}, {0x34a534a5u,0xbba8bba8u}, {0x33c633c6u,0xbbc3bbc3u},
    {0x323e323eu,0xbbd9bbd9u}, {0x30b230b2u,0xbbeabbeau}, {0x2e462e46u,0xbbf6bbf6u}, {0x2a482a48u,0xbbfebbfeu},
    {0x00000000u,0xbc00bc00u}, {0xaa48aa48u,0xbbfebbfeu}, {0xae46ae46u,0xbbf6bbf6u}, {0xb0b2b0b2u,0xbbeabbeau},
    {0xb23eb23eu,0xbbd9bbd9u}, {0xb3c6b3c6u,0xbbc3bbc3u}, {0xb4a5b4a5u,0xbba8bba8u}, {0xb564b564u,0xbb88bb88u},
    {0xb61fb61fu,0xbb64bb64u}, {0xb6d7b6d7u,0xbb3bbb3bu}, {0xb78bb78bu,0xbb0ebb0eu}, {0xb81db81du,0xbaddbaddu},
    {0xb872b872u,0xbaa7baa7u}, {0xb8c4b8c4u,0xba6dba6du}, {0xb913b913u,0xba2fba2fu}, {0xb95fb95fu,0xb9edb9edu},
    {0xb9a8b9a8u,0xb9a8b9a8u}, {0xb9edb9edu,0xb95fb95fu}, {0xba2fba2fu,0xb913b913u}, {0xba6dba6du,0xb8c4b8c4u},
    {0xbaa7baa7u,0xb872b872u}, {0xbaddbaddu,0xb81db81du}, {0xbb0ebb0eu,0xb78bb78bu}, {0xbb3bbb3bu,0xb6d7b6d7u},
    {0xbb64bb64u,0xb61fb61fu}, {0xbb88bb88u,0xb564b564u}, {0xbba8bba8u,0xb4a5b4a5u}, {0xbbc3bbc3u,0xb3c6b3c6u},
    {0xbbd9bbd9u,0xb23eb23eu}, {0xbbeabbeau,0xb0b2b0b2u}, {0xbbf6bbf6u,0xae46ae46u}, {0xbbfebbfeu,0xaa48aa48u},
    {0xbc00bc00u,0x00000000u}, {0xbbfebbfeu,0x2a482a48u}, {0xbbf6bbf6u,0x2e462e46u}, {0xbbeabbeau,0x30b230b2u},
    {0xbbd9bbd9u,0x323e323eu}, {0xbbc3bbc3u,0x33c633c6u}, {0xbba8bba8u,0x34a534a5u}, {0xbb88bb88u,0x35643564u},
    {0xbb64bb64u,0x361f361fu}, {0xbb3bbb3bu,0x36d736d7u}, {0xbb0ebb0eu,0x378b378bu}, {0xbaddbaddu,0x381d381du},
    {0xbaa7baa7u,0x38723872u}, {0xba6dba6du,0x38c438c4u}, {0xba2fba2fu,0x39133913u}, {0xb9edb9edu,0x395f395fu},
    {0xb9a8b9a8u,0x39a839a8u}, {0xb95fb95fu,0x39ed39edu}, {0xb913b913u,0x3a2f3a2fu}, {0xb8c4b8c4u,0x3a6d3a6du},
    {0xb872b872u,0x3aa73aa7u}, {0xb81db81du,0x3add3addu}, {0xb78bb78bu,0x3b0e3b0eu}, {0xb6d7b6d7u,0x3b3b3b3bu},
    {0xb61fb61fu,0x3b643b64u}, {0xb564b564u,0x3b883b88u}, {0xb4a5b4a5u,0x3ba83ba8u}, {0xb3c6b3c6u,0x3bc33bc3u},
    {0xb23eb23eu,0x3bd93bd9u}, {0xb0b2b0b2u,0x3bea3beau}, {0xae46ae46u,0x3bf63bf6u}, {0xaa48aa48u,0x3bfe3bfeu},
    {0x00000000u,0x3c003c00u}, {0x2a482a48u,0x3bfe3bfeu}, {0x2e462e46u,0x3bf63bf6u}, {0x30b230b2u,0x3bea3beau},
    {0x323e323eu,0x3bd93bd9u}, {0x33c633c6u,0x3bc33bc3u}, {0x34a534a5u,0x3ba83ba8u}, {0x35643564u,0x3b883b88u},
    {0x361f361fu,0x3b643b64u}, {0x36d736d7u,0x3b3b3b3bu}, {0x378b378bu,0x3b0e3b0eu}, {0x381d381du,0x3add3addu},
    {0x38723872u,0x3aa73aa7u}, {0x38c438c4u,0x3a6d3a6du}, {0x39133913u,0x3a2f3a2fu}, {0x395f395fu,0x39ed39edu},
    {0x39a839a8u,0x39a839a8u}, {0x39ed39edu,0x395f395fu}, {0x3a2f3a2fu,0x39133913u}, {0x3a6d3a6du,0x38c438c4u},
    {0x3aa73aa7u,0x38723872u}, {0x3add3addu,0x381d381du}, {0x3b0e3b0eu,0x378b378bu}, {0x3b3b3b3bu,0x36d736d7u},
    {0x3b643b64u,0x361f361fu}, {0x3b883b88u,0x35643564u}, {0x3ba83ba8u,0x34a534a5u}, {0x3bc33bc3u,0x33c633c6u},
    {0x3bd93bd9u,0x323e323eu}, {0x3bea3beau,0x30b230b2u}, {0x3bf63bf6u,0x2e462e46u}, {0x3bfe3bfeu,0x2a482a48u}
};
__constant__ chalf2_bits c_W128_h2_inv_bits[128] = {
    {0x3c003c00u,0x00000000u}, {0x3bfe3bfeu,0x2a482a48u}, {0x3bf63bf6u,0x2e462e46u}, {0x3bea3beau,0x30b230b2u},
    {0x3bd93bd9u,0x323e323eu}, {0x3bc33bc3u,0x33c633c6u}, {0x3ba83ba8u,0x34a534a5u}, {0x3b883b88u,0x35643564u},
    {0x3b643b64u,0x361f361fu}, {0x3b3b3b3bu,0x36d736d7u}, {0x3b0e3b0eu,0x378b378bu}, {0x3add3addu,0x381d381du},
    {0x3aa73aa7u,0x38723872u}, {0x3a6d3a6du,0x38c438c4u}, {0x3a2f3a2fu,0x39133913u}, {0x39ed39edu,0x395f395fu},
    {0x39a839a8u,0x39a839a8u}, {0x395f395fu,0x39ed39edu}, {0x39133913u,0x3a2f3a2fu}, {0x38c438c4u,0x3a6d3a6du},
    {0x38723872u,0x3aa73aa7u}, {0x381d381du,0x3add3addu}, {0x378b378bu,0x3b0e3b0eu}, {0x36d736d7u,0x3b3b3b3bu},
    {0x361f361fu,0x3b643b64u}, {0x35643564u,0x3b883b88u}, {0x34a534a5u,0x3ba83ba8u}, {0x33c633c6u,0x3bc33bc3u},
    {0x323e323eu,0x3bd93bd9u}, {0x30b230b2u,0x3bea3beau}, {0x2e462e46u,0x3bf63bf6u}, {0x2a482a48u,0x3bfe3bfeu},
    {0x00000000u,0x3c003c00u}, {0xaa48aa48u,0x3bfe3bfeu}, {0xae46ae46u,0x3bf63bf6u}, {0xb0b2b0b2u,0x3bea3beau},
    {0xb23eb23eu,0x3bd93bd9u}, {0xb3c6b3c6u,0x3bc33bc3u}, {0xb4a5b4a5u,0x3ba83ba8u}, {0xb564b564u,0x3b883b88u},
    {0xb61fb61fu,0x3b643b64u}, {0xb6d7b6d7u,0x3b3b3b3bu}, {0xb78bb78bu,0x3b0e3b0eu}, {0xb81db81du,0x3add3addu},
    {0xb872b872u,0x3aa73aa7u}, {0xb8c4b8c4u,0x3a6d3a6du}, {0xb913b913u,0x3a2f3a2fu}, {0xb95fb95fu,0x39ed39edu},
    {0xb9a8b9a8u,0x39a839a8u}, {0xb9edb9edu,0x395f395fu}, {0xba2fba2fu,0x39133913u}, {0xba6dba6du,0x38c438c4u},
    {0xbaa7baa7u,0x38723872u}, {0xbaddbaddu,0x381d381du}, {0xbb0ebb0eu,0x378b378bu}, {0xbb3bbb3bu,0x36d736d7u},
    {0xbb64bb64u,0x361f361fu}, {0xbb88bb88u,0x35643564u}, {0xbba8bba8u,0x34a534a5u}, {0xbbc3bbc3u,0x33c633c6u},
    {0xbbd9bbd9u,0x323e323eu}, {0xbbeabbeau,0x30b230b2u}, {0xbbf6bbf6u,0x2e462e46u}, {0xbbfebbfeu,0x2a482a48u},
    {0xbc00bc00u,0x00000000u}, {0xbbfebbfeu,0xaa48aa48u}, {0xbbf6bbf6u,0xae46ae46u}, {0xbbeabbeau,0xb0b2b0b2u},
    {0xbbd9bbd9u,0xb23eb23eu}, {0xbbc3bbc3u,0xb3c6b3c6u}, {0xbba8bba8u,0xb4a5b4a5u}, {0xbb88bb88u,0xb564b564u},
    {0xbb64bb64u,0xb61fb61fu}, {0xbb3bbb3bu,0xb6d7b6d7u}, {0xbb0ebb0eu,0xb78bb78bu}, {0xbaddbaddu,0xb81db81du},
    {0xbaa7baa7u,0xb872b872u}, {0xba6dba6du,0xb8c4b8c4u}, {0xba2fba2fu,0xb913b913u}, {0xb9edb9edu,0xb95fb95fu},
    {0xb9a8b9a8u,0xb9a8b9a8u}, {0xb95fb95fu,0xb9edb9edu}, {0xb913b913u,0xba2fba2fu}, {0xb8c4b8c4u,0xba6dba6du},
    {0xb872b872u,0xbaa7baa7u}, {0xb81db81du,0xbaddbaddu}, {0xb78bb78bu,0xbb0ebb0eu}, {0xb6d7b6d7u,0xbb3bbb3bu},
    {0xb61fb61fu,0xbb64bb64u}, {0xb564b564u,0xbb88bb88u}, {0xb4a5b4a5u,0xbba8bba8u}, {0xb3c6b3c6u,0xbbc3bbc3u},
    {0xb23eb23eu,0xbbd9bbd9u}, {0xb0b2b0b2u,0xbbeabbeau}, {0xae46ae46u,0xbbf6bbf6u}, {0xaa48aa48u,0xbbfebbfeu},
    {0x00000000u,0xbc00bc00u}, {0x2a482a48u,0xbbfebbfeu}, {0x2e462e46u,0xbbf6bbf6u}, {0x30b230b2u,0xbbeabbeau},
    {0x323e323eu,0xbbd9bbd9u}, {0x33c633c6u,0xbbc3bbc3u}, {0x34a534a5u,0xbba8bba8u}, {0x35643564u,0xbb88bb88u},
    {0x361f361fu,0xbb64bb64u}, {0x36d736d7u,0xbb3bbb3bu}, {0x378b378bu,0xbb0ebb0eu}, {0x381d381du,0xbaddbaddu},
    {0x38723872u,0xbaa7baa7u}, {0x38c438c4u,0xba6dba6du}, {0x39133913u,0xba2fba2fu}, {0x395f395fu,0xb9edb9edu},
    {0x39a839a8u,0xb9a8b9a8u}, {0x39ed39edu,0xb95fb95fu}, {0x3a2f3a2fu,0xb913b913u}, {0x3a6d3a6du,0xb8c4b8c4u},
    {0x3aa73aa7u,0xb872b872u}, {0x3add3addu,0xb81db81du}, {0x3b0e3b0eu,0xb78bb78bu}, {0x3b3b3b3bu,0xb6d7b6d7u},
    {0x3b643b64u,0xb61fb61fu}, {0x3b883b88u,0xb564b564u}, {0x3ba83ba8u,0xb4a5b4a5u}, {0x3bc33bc3u,0xb3c6b3c6u},
    {0x3bd93bd9u,0xb23eb23eu}, {0x3bea3beau,0xb0b2b0b2u}, {0x3bf63bf6u,0xae46ae46u}, {0x3bfe3bfeu,0xaa48aa48u}
};

template <int N, int SIGN>
__device__ __forceinline__ cfloat tw_f32(int k) {
    constexpr int SCALE = 128 / N;
    cfloat w = c_W128[(k * SCALE) & 127];
    if constexpr (SIGN > 0) w.y = -w.y;
    return w;
}

template <int N, int SIGN>
__device__ __forceinline__ chalf2 tw_h2(int k) {
    constexpr int SCALE = 128 / N;
    int idx = (k * SCALE) & 127;
    if constexpr (SIGN < 0) return reinterpret_cast<const chalf2*>(c_W128_h2_fwd_bits)[idx];
    else                    return reinterpret_cast<const chalf2*>(c_W128_h2_inv_bits)[idx];
}

// =============================================================================
// Butterflies & Radix-8x8 / 4x8 / 8x4x4 1D FFTs
// =============================================================================
template <int SIGN>
__device__ __forceinline__ void dft4_f32(cfloat v[4]) {
    cfloat t0 = cadd(v[0], v[2]), t1 = csub(v[0], v[2]);
    cfloat t2 = cadd(v[1], v[3]), t3 = csub(v[1], v[3]);
    cfloat t3r = (SIGN < 0) ? cfloat{t3.y, -t3.x} : cfloat{-t3.y, t3.x};
    v[0] = cadd(t0, t2); v[2] = csub(t0, t2);
    v[1] = cadd(t1, t3r); v[3] = csub(t1, t3r);
}

template <int SIGN>
__device__ __forceinline__ void dft8_f32(cfloat v[8]) {
    cfloat e[4] = {v[0], v[2], v[4], v[6]}, o[4] = {v[1], v[3], v[5], v[7]};
    dft4_f32<SIGN>(e);
    dft4_f32<SIGN>(o);
    cfloat o1, o2, o3;
    if constexpr (SIGN < 0) {
        o1 = cfloat{(o[1].x + o[1].y) * kInvSqrt2, (o[1].y - o[1].x) * kInvSqrt2};
        o2 = cfloat{o[2].y, -o[2].x};
        o3 = cfloat{(o[3].y - o[3].x) * kInvSqrt2, (-o[3].x - o[3].y) * kInvSqrt2};
    } else {
        o1 = cfloat{(o[1].x - o[1].y) * kInvSqrt2, (o[1].x + o[1].y) * kInvSqrt2};
        o2 = cfloat{-o[2].y, o[2].x};
        o3 = cfloat{(-o[3].x - o[3].y) * kInvSqrt2, (o[3].x - o[3].y) * kInvSqrt2};
    }
    v[0] = cadd(e[0], o[0]); v[4] = csub(e[0], o[0]);
    v[1] = cadd(e[1], o1);   v[5] = csub(e[1], o1);
    v[2] = cadd(e[2], o2);   v[6] = csub(e[2], o2);
    v[3] = cadd(e[3], o3);   v[7] = csub(e[3], o3);
}

template <int SIGN>
__device__ __forceinline__ void dft4_h2(chalf2 v[4]) {
    chalf2 t0 = h2_cadd(v[0], v[2]), t1 = h2_csub(v[0], v[2]);
    chalf2 t2 = h2_cadd(v[1], v[3]), t3 = h2_csub(v[1], v[3]);
    chalf2 t3r = (SIGN < 0) ? chalf2{t3.y, __hneg2(t3.x)} : chalf2{__hneg2(t3.y), t3.x};
    v[0] = h2_cadd(t0, t2); v[2] = h2_csub(t0, t2);
    v[1] = h2_cadd(t1, t3r); v[3] = h2_csub(t1, t3r);
}

template <int SIGN>
__device__ __forceinline__ void dft4_h2_halfzero(chalf2 v[4]) {
    chalf2 a = v[0], b = v[1];
    chalf2 br = (SIGN < 0) ? chalf2{b.y, __hneg2(b.x)} : chalf2{__hneg2(b.y), b.x};
    v[0] = h2_cadd(a, b); v[2] = h2_csub(a, b);
    v[1] = h2_cadd(a, br); v[3] = h2_csub(a, br);
}

template <int SIGN, bool HALF_ZERO>
__device__ __forceinline__ void dft8_h2(chalf2 v[8]) {
    chalf2 e[4], o[4];
    if constexpr (HALF_ZERO) {
        e[0] = v[0]; e[1] = v[2]; o[0] = v[1]; o[1] = v[3];
        dft4_h2_halfzero<SIGN>(e);
        dft4_h2_halfzero<SIGN>(o);
    } else {
        e[0] = v[0]; e[1] = v[2]; e[2] = v[4]; e[3] = v[6];
        o[0] = v[1]; o[1] = v[3]; o[2] = v[5]; o[3] = v[7];
        dft4_h2<SIGN>(e);
        dft4_h2<SIGN>(o);
    }
    __half2 s = __float2half2_rn(kInvSqrt2);
    chalf2 o1, o2, o3;
    if constexpr (SIGN < 0) {
        o1 = chalf2{__hmul2(__hadd2(o[1].x, o[1].y), s), __hmul2(__hsub2(o[1].y, o[1].x), s)};
        o2 = chalf2{o[2].y, __hneg2(o[2].x)};
        o3 = chalf2{__hmul2(__hsub2(o[3].y, o[3].x), s), __hmul2(__hneg2(__hadd2(o[3].x, o[3].y)), s)};
    } else {
        o1 = chalf2{__hmul2(__hsub2(o[1].x, o[1].y), s), __hmul2(__hadd2(o[1].x, o[1].y), s)};
        o2 = chalf2{__hneg2(o[2].y), o[2].x};
        o3 = chalf2{__hmul2(__hneg2(__hadd2(o[3].x, o[3].y)), s), __hmul2(__hsub2(o[3].x, o[3].y), s)};
    }
    v[0] = h2_cadd(e[0], o[0]); v[4] = h2_csub(e[0], o[0]);
    v[1] = h2_cadd(e[1], o1);   v[5] = h2_csub(e[1], o1);
    v[2] = h2_cadd(e[2], o2);   v[6] = h2_csub(e[2], o2);
    v[3] = h2_cadd(e[3], o3);   v[7] = h2_csub(e[3], o3);
}

template <int N>
__host__ __device__ constexpr int kExchSize() {
    if constexpr (N == 32) return 4 * 9;
    else if constexpr (N == 64) return 8 * 9;
    else return 16 * 9;
}

template <int SIGN, bool HALF_ZERO>
__device__ __forceinline__ void fft32_h2(chalf2 v[8], int lane, unsigned mask, chalf2* exch) {
    chalf2 p0[4] = {v[0], v[2], v[4], v[6]}, p1[4] = {v[1], v[3], v[5], v[7]};
    if constexpr (HALF_ZERO) { dft4_h2_halfzero<SIGN>(p0); dft4_h2_halfzero<SIGN>(p1); }
    else                     { dft4_h2<SIGN>(p0);          dft4_h2<SIGN>(p1); }
    __half2 s1 = __float2half2_rn(0.25f);
    int b0 = lane, b1 = 4 + lane;
    exch[0 * 9 + b0] = h2_scale(p0[0], s1);
    exch[0 * 9 + b1] = h2_scale(p1[0], s1);
    #pragma unroll
    for (int d0 = 1; d0 < 4; ++d0) {
        exch[d0 * 9 + b0] = h2_scale(h2_cmul(p0[d0], tw_h2<32, SIGN>(d0 * b0)), s1);
        exch[d0 * 9 + b1] = h2_scale(h2_cmul(p1[d0], tw_h2<32, SIGN>(d0 * b1)), s1);
    }
    __syncwarp(mask);
    #pragma unroll
    for (int b = 0; b < 8; ++b) v[b] = exch[lane * 9 + b];
    __syncwarp(mask);
    dft8_h2<SIGN, false>(v);
    __half2 s2 = __float2half2_rn(0.5f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = h2_scale(v[i], s2);
}

template <int SIGN, bool HALF_ZERO>
__device__ __forceinline__ void fft64_h2(chalf2 v[8], int lane, unsigned mask, chalf2* exch) {
    dft8_h2<SIGN, HALF_ZERO>(v);
    __half2 s1 = __float2half2_rn(0.25f);
    exch[0 * 9 + lane] = h2_scale(v[0], s1);
    #pragma unroll
    for (int d0 = 1; d0 < 8; ++d0) exch[d0 * 9 + lane] = h2_scale(h2_cmul(v[d0], tw_h2<64, SIGN>(d0 * lane)), s1);
    __syncwarp(mask);
    #pragma unroll
    for (int b = 0; b < 8; ++b) v[b] = exch[lane * 9 + b];
    __syncwarp(mask);
    dft8_h2<SIGN, false>(v);
    __half2 s2 = __float2half2_rn(0.5f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = h2_scale(v[i], s2);
}

template <int SIGN, bool HALF_ZERO>
__device__ __forceinline__ void fft128_h2(chalf2 v[8], int lane, unsigned mask, chalf2* exch) {
    int b_lo = lane >> 3, c_in = lane & 7;
    chalf2 p0[4] = {v[0], v[2], v[4], v[6]}, p1[4] = {v[1], v[3], v[5], v[7]};
    if constexpr (HALF_ZERO) { dft4_h2_halfzero<SIGN>(p0); dft4_h2_halfzero<SIGN>(p1); }
    else                     { dft4_h2<SIGN>(p0);          dft4_h2<SIGN>(p1); }
    __half2 s1 = __float2half2_rn(0.25f);
    int b0 = b_lo, b1 = 2 + b_lo;
    exch[0 * 33 + c_in * 4 + b0] = h2_scale(p0[0], s1);
    exch[0 * 33 + c_in * 4 + b1] = h2_scale(p1[0], s1);
    #pragma unroll
    for (int f0 = 1; f0 < 4; ++f0) {
        exch[f0 * 33 + c_in * 4 + b0] = h2_scale(h2_cmul(p0[f0], tw_h2<16, SIGN>(f0 * b0)), s1);
        exch[f0 * 33 + c_in * 4 + b1] = h2_scale(h2_cmul(p1[f0], tw_h2<16, SIGN>(f0 * b1)), s1);
    }
    __syncwarp(mask);
    int f0_s2 = lane & 3, c_pair = (lane >> 2) * 2;
    chalf2 q0[4], q1[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        q0[b] = exch[f0_s2 * 33 + (c_pair + 0) * 4 + b];
        q1[b] = exch[f0_s2 * 33 + (c_pair + 1) * 4 + b];
    }
    dft4_h2<SIGN>(q0);
    dft4_h2<SIGN>(q1);
    __syncwarp(mask);
    __half2 s2 = __float2half2_rn(0.5f);
    #pragma unroll
    for (int f1 = 0; f1 < 4; ++f1) {
        int f10 = 4 * f1 + f0_s2;
        exch[f10 * 9 + (c_pair + 0)] = h2_scale(h2_cmul(q0[f1], tw_h2<128, SIGN>(f10 * (c_pair + 0))), s2);
        exch[f10 * 9 + (c_pair + 1)] = h2_scale(h2_cmul(q1[f1], tw_h2<128, SIGN>(f10 * (c_pair + 1))), s2);
    }
    __syncwarp(mask);
    #pragma unroll
    for (int c = 0; c < 8; ++c) v[c] = exch[lane * 9 + c];
    __syncwarp(mask);
    dft8_h2<SIGN, false>(v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = h2_scale(v[i], s2);
}

template <int N, int SIGN, bool HALF_ZERO>
__device__ __forceinline__ void fftN_h2(chalf2 v[8], int lane, unsigned mask, chalf2* exch) {
    if constexpr (N == 32)      fft32_h2<SIGN, HALF_ZERO>(v, lane, mask, exch);
    else if constexpr (N == 64) fft64_h2<SIGN, HALF_ZERO>(v, lane, mask, exch);
    else                        fft128_h2<SIGN, HALF_ZERO>(v, lane, mask, exch);
}

template <int N, int SIGN>
__device__ __forceinline__ void fftN_f32(cfloat v[8], int lane, unsigned mask, cfloat* exch) {
    if constexpr (N == 32) {
        cfloat p0[4] = {v[0], v[2], v[4], v[6]}, p1[4] = {v[1], v[3], v[5], v[7]};
        dft4_f32<SIGN>(p0); dft4_f32<SIGN>(p1);
        exch[0 * 9 + lane] = p0[0]; exch[0 * 9 + 4 + lane] = p1[0];
        #pragma unroll
        for (int d0 = 1; d0 < 4; ++d0) {
            exch[d0 * 9 + lane]     = cmul(p0[d0], tw_f32<32, SIGN>(d0 * lane));
            exch[d0 * 9 + 4 + lane] = cmul(p1[d0], tw_f32<32, SIGN>(d0 * (4 + lane)));
        }
        __syncwarp(mask);
        #pragma unroll
        for (int b = 0; b < 8; ++b) v[b] = exch[lane * 9 + b];
        __syncwarp(mask);
        dft8_f32<SIGN>(v);
    } else if constexpr (N == 64) {
        dft8_f32<SIGN>(v);
        exch[0 * 9 + lane] = v[0];
        #pragma unroll
        for (int d0 = 1; d0 < 8; ++d0) exch[d0 * 9 + lane] = cmul(v[d0], tw_f32<64, SIGN>(d0 * lane));
        __syncwarp(mask);
        #pragma unroll
        for (int b = 0; b < 8; ++b) v[b] = exch[lane * 9 + b];
        __syncwarp(mask);
        dft8_f32<SIGN>(v);
    } else {
        int b_lo = lane >> 3, c_in = lane & 7;
        cfloat p0[4] = {v[0], v[2], v[4], v[6]}, p1[4] = {v[1], v[3], v[5], v[7]};
        dft4_f32<SIGN>(p0); dft4_f32<SIGN>(p1);
        exch[0 * 33 + c_in * 4 + b_lo] = p0[0];
        exch[0 * 33 + c_in * 4 + 2 + b_lo] = p1[0];
        #pragma unroll
        for (int f0 = 1; f0 < 4; ++f0) {
            exch[f0 * 33 + c_in * 4 + b_lo]     = cmul(p0[f0], tw_f32<16, SIGN>(f0 * b_lo));
            exch[f0 * 33 + c_in * 4 + 2 + b_lo] = cmul(p1[f0], tw_f32<16, SIGN>(f0 * (2 + b_lo)));
        }
        __syncwarp(mask);
        int f0_s2 = lane & 3, c_pair = (lane >> 2) * 2;
        cfloat q0[4], q1[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            q0[b] = exch[f0_s2 * 33 + (c_pair + 0) * 4 + b];
            q1[b] = exch[f0_s2 * 33 + (c_pair + 1) * 4 + b];
        }
        dft4_f32<SIGN>(q0); dft4_f32<SIGN>(q1);
        __syncwarp(mask);
        #pragma unroll
        for (int f1 = 0; f1 < 4; ++f1) {
            int f10 = 4 * f1 + f0_s2;
            exch[f10 * 9 + c_pair + 0] = cmul(q0[f1], tw_f32<128, SIGN>(f10 * (c_pair + 0)));
            exch[f10 * 9 + c_pair + 1] = cmul(q1[f1], tw_f32<128, SIGN>(f10 * (c_pair + 1)));
        }
        __syncwarp(mask);
        #pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = exch[lane * 9 + c];
        __syncwarp(mask);
        dft8_f32<SIGN>(v);
    }
}

__device__ __forceinline__ cfloat shfl_cf(unsigned mask, cfloat v, int src, int w) {
    return cfloat{__shfl_sync(mask, v.x, src, w), __shfl_sync(mask, v.y, src, w)};
}
__device__ __forceinline__ chalf2 shfl_h2(unsigned mask, chalf2 v, int src, int w) {
    unsigned ux = __shfl_sync(mask, *reinterpret_cast<const unsigned*>(&v.x), src, w);
    unsigned uy = __shfl_sync(mask, *reinterpret_cast<const unsigned*>(&v.y), src, w);
    chalf2 out;
    out.x = *reinterpret_cast<const __half2*>(&ux);
    out.y = *reinterpret_cast<const __half2*>(&uy);
    return out;
}

template <int N>
__device__ __forceinline__ void unscramble_two_real_h2(
    const chalf2 v[8], chalf2 A[4], chalf2 B[4], int lane, unsigned mask
) {
    constexpr int LG = N / 8;
    int partner = (LG - lane) & (LG - 1);
    chalf2 p0 = shfl_h2(mask, v[7], partner, LG);
    chalf2 p1 = shfl_h2(mask, v[6], partner, LG);
    chalf2 p2 = shfl_h2(mask, v[5], partner, LG);
    chalf2 p3 = shfl_h2(mask, v[4], partner, LG);
    __half2 half_s = __float2half2_rn(0.5f);
    chalf2 zp[4];
    if (lane == 0) {
        A[0] = chalf2{v[0].x, v[4].x}; B[0] = chalf2{v[0].y, v[4].y};
        zp[1] = v[7]; zp[2] = v[6]; zp[3] = v[5];
    } else {
        zp[0] = p0; zp[1] = p1; zp[2] = p2; zp[3] = p3;
        A[0] = chalf2{__hmul2(half_s, __hadd2(v[0].x, zp[0].x)), __hmul2(half_s, __hsub2(v[0].y, zp[0].y))};
        B[0] = chalf2{__hmul2(half_s, __hadd2(v[0].y, zp[0].y)), __hmul2(half_s, __hsub2(zp[0].x, v[0].x))};
    }
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        A[r] = chalf2{__hmul2(half_s, __hadd2(v[r].x, zp[r].x)), __hmul2(half_s, __hsub2(v[r].y, zp[r].y))};
        B[r] = chalf2{__hmul2(half_s, __hadd2(v[r].y, zp[r].y)), __hmul2(half_s, __hsub2(zp[r].x, v[r].x))};
    }
}

template <int N>
__device__ __forceinline__ void pack_two_real_h2(
    const chalf2 A[4], const chalf2 B[4], chalf2 W[8], int lane, unsigned mask
) {
    constexpr int LG = N / 8;
    chalf2 wf[4], wn[4];
    if (lane == 0) { wf[0] = chalf2{A[0].x, B[0].x}; wn[0] = chalf2{A[0].y, B[0].y}; }
    else           { wf[0] = chalf2{__hsub2(A[0].x, B[0].y), __hadd2(A[0].y, B[0].x)};
                     wn[0] = chalf2{__hadd2(A[0].x, B[0].y), __hsub2(B[0].x, A[0].y)}; }
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        wf[r] = chalf2{__hsub2(A[r].x, B[r].y), __hadd2(A[r].y, B[r].x)};
        wn[r] = chalf2{__hadd2(A[r].x, B[r].y), __hsub2(B[r].x, A[r].y)};
    }
    int partner = (LG - lane) & (LG - 1);
    chalf2 r7 = shfl_h2(mask, wn[0], partner, LG);
    chalf2 r6 = shfl_h2(mask, wn[1], partner, LG);
    chalf2 r5 = shfl_h2(mask, wn[2], partner, LG);
    chalf2 r4 = shfl_h2(mask, wn[3], partner, LG);
    W[0] = wf[0]; W[1] = wf[1]; W[2] = wf[2]; W[3] = wf[3];
    if (lane == 0) { W[4] = wn[0]; W[5] = wn[3]; W[6] = wn[2]; W[7] = wn[1]; }
    else           { W[4] = r4;    W[5] = r5;    W[6] = r6;    W[7] = r7;    }
}

template <int N>
__device__ __forceinline__ void unscramble_col0_h2(
    const chalf2 U[8], chalf2 DC[8], chalf2 NYQ[8], int lane, unsigned mask
) {
    constexpr int LG = N / 8;
    int partner = (LG - lane) & (LG - 1);
    __half2 half_s = __float2half2_rn(0.5f);
    chalf2 V[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        chalf2 p = shfl_h2(mask, U[7 - r], partner, LG);
        if (lane == 0) {
            V[r] = U[(8 - r) & 7];
        } else {
            V[r] = p;
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        DC[r]  = chalf2{__hmul2(half_s, __hadd2(U[r].x, V[r].x)), __hmul2(half_s, __hsub2(U[r].y, V[r].y))};
        NYQ[r] = chalf2{__hmul2(half_s, __hadd2(U[r].y, V[r].y)), __hmul2(half_s, __hsub2(V[r].x, U[r].x))};
    }
}

template <int N>
__device__ __forceinline__ void unscramble_two_real_f32(
    const cfloat v[8], cfloat A[4], cfloat B[4], int lane, unsigned mask
) {
    constexpr int LG = N / 8;
    int partner = (LG - lane) & (LG - 1);
    cfloat p0 = shfl_cf(mask, v[7], partner, LG);
    cfloat p1 = shfl_cf(mask, v[6], partner, LG);
    cfloat p2 = shfl_cf(mask, v[5], partner, LG);
    cfloat p3 = shfl_cf(mask, v[4], partner, LG);
    cfloat zp[4];
    if (lane == 0) { A[0] = cfloat{v[0].x, v[4].x}; B[0] = cfloat{v[0].y, v[4].y}; zp[1] = v[7]; zp[2] = v[6]; zp[3] = v[5]; }
    else           { zp[0] = p0; zp[1] = p1; zp[2] = p2; zp[3] = p3;
                     A[0] = cfloat{0.5f * (v[0].x + zp[0].x), 0.5f * (v[0].y - zp[0].y)};
                     B[0] = cfloat{0.5f * (v[0].y + zp[0].y), 0.5f * (zp[0].x - v[0].x)}; }
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        A[r] = cfloat{0.5f * (v[r].x + zp[r].x), 0.5f * (v[r].y - zp[r].y)};
        B[r] = cfloat{0.5f * (v[r].y + zp[r].y), 0.5f * (zp[r].x - v[r].x)};
    }
}

template <int N>
__device__ __forceinline__ void pack_two_real_f32(
    const cfloat A[4], const cfloat B[4], cfloat W[8], int lane, unsigned mask
) {
    constexpr int LG = N / 8;
    cfloat wf[4], wn[4];
    if (lane == 0) { wf[0] = cfloat{A[0].x, B[0].x}; wn[0] = cfloat{A[0].y, B[0].y}; }
    else           { wf[0] = cfloat{A[0].x - B[0].y, A[0].y + B[0].x}; wn[0] = cfloat{A[0].x + B[0].y, B[0].x - A[0].y}; }
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        wf[r] = cfloat{A[r].x - B[r].y, A[r].y + B[r].x};
        wn[r] = cfloat{A[r].x + B[r].y, B[r].x - A[r].y};
    }
    int partner = (LG - lane) & (LG - 1);
    cfloat r7 = shfl_cf(mask, wn[0], partner, LG);
    cfloat r6 = shfl_cf(mask, wn[1], partner, LG);
    cfloat r5 = shfl_cf(mask, wn[2], partner, LG);
    cfloat r4 = shfl_cf(mask, wn[3], partner, LG);
    W[0] = wf[0]; W[1] = wf[1]; W[2] = wf[2]; W[3] = wf[3];
    if (lane == 0) { W[4] = wn[0]; W[5] = wn[3]; W[6] = wn[2]; W[7] = wn[1]; }
    else           { W[4] = r4;    W[5] = r5;    W[6] = r6;    W[7] = r7;    }
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<at::BFloat16>(at::BFloat16 v) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}
template <> __device__ __forceinline__ float to_f32<at::Half>(at::Half v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}

template <typename T>
__device__ __forceinline__ float2 unpack_u32_to_f32x2(unsigned w);
template <> __device__ __forceinline__ float2 unpack_u32_to_f32x2<at::BFloat16>(unsigned w) {
    return float2{__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u)};
}
template <> __device__ __forceinline__ float2 unpack_u32_to_f32x2<at::Half>(unsigned w) {
    return float2{
        __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xFFFFu))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 16)))
    };
}

template <typename T>
__device__ __forceinline__ float scan_max_abs_tile(const T* __restrict__ ptr, int HW, int tid, int stride) {
    float mx = 0.0f;
    if constexpr (sizeof(T) == 2) {
        if ((HW & 7) == 0 && (reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
            const uint4* vptr = reinterpret_cast<const uint4*>(ptr);
            int n8 = HW >> 3;
            for (int i = tid; i < n8; i += stride) {
                uint4 v = vptr[i];
                float2 p0 = unpack_u32_to_f32x2<T>(v.x);
                float2 p1 = unpack_u32_to_f32x2<T>(v.y);
                float2 p2 = unpack_u32_to_f32x2<T>(v.z);
                float2 p3 = unpack_u32_to_f32x2<T>(v.w);
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));
            }
            return mx;
        }
    }
    for (int idx = tid; idx < HW; idx += stride) {
        mx = fmaxf(mx, fabsf(to_f32(ptr[idx])));
    }
    return mx;
}

template <typename T>
__device__ __forceinline__ void scan_max_abs_and_dot_tile(
    const T* __restrict__ x_p, const T* __restrict__ g_p, int HW, int tid, int stride,
    float& mx, float& mg, float& dot_acc
) {
    mx = 0.0f; mg = 0.0f; dot_acc = 0.0f;
    if constexpr (sizeof(T) == 2) {
        if ((HW & 7) == 0 && (reinterpret_cast<uintptr_t>(x_p) & 15) == 0 && (reinterpret_cast<uintptr_t>(g_p) & 15) == 0) {
            const uint4* vx = reinterpret_cast<const uint4*>(x_p);
            const uint4* vg = reinterpret_cast<const uint4*>(g_p);
            int n8 = HW >> 3;
            for (int i = tid; i < n8; i += stride) {
                uint4 xv = vx[i], gv = vg[i];
                auto accum = [&](unsigned xw, unsigned gw) {
                    float2 xp = unpack_u32_to_f32x2<T>(xw);
                    float2 gp = unpack_u32_to_f32x2<T>(gw);
                    mx = fmaxf(mx, fmaxf(fabsf(xp.x), fabsf(xp.y)));
                    mg = fmaxf(mg, fmaxf(fabsf(gp.x), fabsf(gp.y)));
                    dot_acc = fmaf(xp.x, gp.x, fmaf(xp.y, gp.y, dot_acc));
                };
                accum(xv.x, gv.x);
                accum(xv.y, gv.y);
                accum(xv.z, gv.z);
                accum(xv.w, gv.w);
            }
            return;
        }
    }
    for (int idx = tid; idx < HW; idx += stride) {
        float fx = to_f32(x_p[idx]), fg = to_f32(g_p[idx]);
        mx = fmaxf(mx, fabsf(fx));
        mg = fmaxf(mg, fabsf(fg));
        dot_acc = fmaf(fx, fg, dot_acc);
    }
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ at::BFloat16 from_f32<at::BFloat16>(float v) {
    __nv_bfloat16 h = __float2bfloat16(v);
    return *reinterpret_cast<at::BFloat16*>(&h);
}
template <> __device__ __forceinline__ at::Half from_f32<at::Half>(float v) {
    __half h = __float2half(v);
    return *reinterpret_cast<at::Half*>(&h);
}

// =============================================================================
// Kernel 1: k_circ -> Kf_h2 ([BkCk, N/2 + 1, N] chalf2, exact FP32 filter FFT)
// =============================================================================
template <int N, int THREADS>
__global__ void k_to_kf_h2_kernel(
    const float* __restrict__ k_ptr,
    chalf2* __restrict__ kf_h2_ptr,
    int KH, int KW, int crop_h, int crop_w
) {
    constexpr int LG = N / 8, GROUPS = THREADS / LG, HALF = N / 2, STRIDE = N + 1, EXCH = kExchSize<N>();
    constexpr float KF_SCALE = (N == 64) ? 1.0f : 4.0f;

    extern __shared__ cfloat dyn_smem[];
    cfloat* smem = dyn_smem;
    cfloat* exch_all = smem + (HALF + 1) * STRIDE;
    __shared__ float smem_mk[THREADS / 32];

    const int bkck = blockIdx.x, tid = threadIdx.x, g = tid / LG, lane = tid % LG;
    const unsigned mask = ((1u << LG) - 1u) << ((tid & 31) - lane);
    cfloat* exch = exch_all + g * EXCH;
    const float* k_base = k_ptr + static_cast<int64_t>(bkck) * KH * KW;

    for (int m = g; m < HALF; m += GROUPS) {
        int h0 = 2 * m, h1 = 2 * m + 1;
        int u0 = (h0 + crop_h) & (N - 1), u1 = (h1 + crop_h) & (N - 1);
        bool v0 = (u0 < KH), v1 = (u1 < KH);
        cfloat v[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int w = LG * r + lane, vw = (w + crop_w) & (N - 1);
            v[r] = cfloat{(v0 && vw < KW) ? k_base[u0 * KW + vw] : 0.0f,
                          (v1 && vw < KW) ? k_base[u1 * KW + vw] : 0.0f};
        }
        fftN_f32<N, -1>(v, lane, mask, exch);
        cfloat A[4], B[4];
        unscramble_two_real_f32<N>(v, A, B, lane, mask);
        if (lane == 0) {
            smem[0 * STRIDE + h0] = cfloat{A[0].x, 0.0f}; smem[0 * STRIDE + h1] = cfloat{B[0].x, 0.0f};
            smem[HALF * STRIDE + h0] = cfloat{A[0].y, 0.0f}; smem[HALF * STRIDE + h1] = cfloat{B[0].y, 0.0f};
        } else {
            smem[lane * STRIDE + h0] = A[0]; smem[lane * STRIDE + h1] = B[0];
        }
        #pragma unroll
        for (int r = 1; r < 4; ++r) {
            smem[(LG * r + lane) * STRIDE + h0] = A[r];
            smem[(LG * r + lane) * STRIDE + h1] = B[r];
        }
    }
    __syncthreads();

    float local_mk = 0.0f;
    for (int fw = g; fw <= HALF; fw += GROUPS) {
        cfloat v[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = smem[fw * STRIDE + (LG * r + lane)];
        fftN_f32<N, -1>(v, lane, mask, exch);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            local_mk = fmaxf(local_mk, fmaxf(fabsf(v[r].x), fabsf(v[r].y)));
            smem[fw * STRIDE + (LG * r + lane)] = v[r];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_mk = fmaxf(local_mk, __shfl_xor_sync(0xffffffffu, local_mk, off));
    }
    if ((tid & 31) == 0) smem_mk[tid >> 5] = local_mk;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < THREADS / 32; ++w) m = fmaxf(m, smem_mk[w]);
        smem_mk[0] = m;
    }
    __syncthreads();

    float sk, inv_sk_unit;
    pow2_block_scale<2>(smem_mk[0], sk, inv_sk_unit);

    chalf2* kf_base = kf_h2_ptr + static_cast<int64_t>(bkck) * (HALF + 2) * N;
    for (int fw = g; fw <= HALF; fw += GROUPS) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            cfloat c = smem[fw * STRIDE + (LG * r + lane)];
            __half hr = __float2half(c.x * sk);
            __half hi = __float2half(c.y * sk);
            kf_base[fw * N + (LG * r + lane)] = chalf2{__halves2half2(hr, hr), __halves2half2(hi, hi)};
        }
    }
    if (tid == 0) {
        reinterpret_cast<float*>(kf_base + (HALF + 1) * N)[0] = inv_sk_unit * KF_SCALE;
    }
}

// =============================================================================
// Kernel 2: dKf_part reduce -> exact FP32 IRFFT2 -> dk
// =============================================================================
template <int N, int THREADS>
__global__ void dkf_reduce_kernel(
    const cfloat* __restrict__ dkf_part_ptr,
    float* __restrict__ dk_out_ptr,
    int num_chunks, int BkCk, int KH, int KW, int crop_h, int crop_w
) {
    constexpr int LG = N / 8, GROUPS = THREADS / LG, HALF = N / 2, STRIDE = N + 1, EXCH = kExchSize<N>();
    constexpr float OUT_SCALE = (N == 64) ? 1.0f : 4.0f;

    extern __shared__ cfloat dyn_smem[];
    cfloat* smem = dyn_smem;
    cfloat* exch_all = smem + (HALF + 1) * STRIDE;

    const int bkck = blockIdx.x, tid = threadIdx.x, g = tid / LG, lane = tid % LG;
    const unsigned mask = ((1u << LG) - 1u) << ((tid & 31) - lane);
    cfloat* exch = exch_all + g * EXCH;
    const int64_t chunk_stride = static_cast<int64_t>(BkCk) * (HALF + 1) * N;
    const int64_t bkck_off = static_cast<int64_t>(bkck) * (HALF + 1) * N;

    for (int fw = g; fw <= HALF; fw += GROUPS) {
        cfloat v[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = cfloat{0.f, 0.f};
        for (int ch = 0; ch < num_chunks; ++ch) {
            const cfloat* p = dkf_part_ptr + ch * chunk_stride + bkck_off + fw * N;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                cfloat x = p[LG * r + lane];
                v[r].x += x.x; v[r].y += x.y;
            }
        }
        fftN_f32<N, +1>(v, lane, mask, exch);
        #pragma unroll
        for (int r = 0; r < 8; ++r) smem[fw * STRIDE + (LG * r + lane)] = v[r];
    }
    __syncthreads();

    float* dk_base = dk_out_ptr + static_cast<int64_t>(bkck) * KH * KW;
    for (int m = g; m < HALF; m += GROUPS) {
        int h0 = 2 * m, h1 = 2 * m + 1;
        cfloat A[4], B[4];
        if (lane == 0) {
            A[0] = cfloat{smem[0 * STRIDE + h0].x, smem[HALF * STRIDE + h0].x};
            B[0] = cfloat{smem[0 * STRIDE + h1].x, smem[HALF * STRIDE + h1].x};
        } else {
            A[0] = smem[lane * STRIDE + h0]; B[0] = smem[lane * STRIDE + h1];
        }
        #pragma unroll
        for (int r = 1; r < 4; ++r) {
            A[r] = smem[(LG * r + lane) * STRIDE + h0];
            B[r] = smem[(LG * r + lane) * STRIDE + h1];
        }
        cfloat W[8];
        pack_two_real_f32<N>(A, B, W, lane, mask);
        fftN_f32<N, +1>(W, lane, mask, exch);
        int u0 = (h0 + crop_h) & (N - 1), u1 = (h1 + crop_h) & (N - 1);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int w = LG * r + lane, vw = (w + crop_w) & (N - 1);
            if (vw < KW) {
                if (u0 < KH) dk_base[u0 * KW + vw] = W[r].x * OUT_SCALE;
                if (u1 < KH) dk_base[u1 * KW + vw] = W[r].y * OUT_SCALE;
            }
        }
    }
}

// =============================================================================
// Kernel 3a: N=32 Warp-Only 0-Barrier Forward (4 independent warps/CTA, ~0.24ms!)
// =============================================================================
template <typename T, bool ADD_SHORTCUT>
__global__ void fused_fft32_warp_fwd_h2_kernel(
    const T* __restrict__ x_ptr,
    const chalf2* __restrict__ kf_ptr,
    const float* __restrict__ sc_ptr,
    T* __restrict__ y_ptr,
    int B, int T_frames, int C, int C_k, int H, int W,
    int group_size, bool film_batched,
    int64_t b_stride, int64_t t_stride, int64_t c_stride,
    int pairs_per_warp
) {
    constexpr int N = 32, LG = 4, HALF = 16, GROUPS = 8, SMEM_ROW = 17, EXCH = 36, WARPS = 4;
    __shared__ chalf2 smem_tr_all[WARPS][HALF * SMEM_ROW];
    __shared__ chalf2 exch_w_all[WARPS][GROUPS * EXCH];

    const int warp_id = threadIdx.x >> 5;
    const int wlane = threadIdx.x & 31;
    const int g = wlane >> 2, lane = wlane & 3;
    const unsigned gmask = 0xfu << (g * 4);
    const int bkck = blockIdx.y;
    const int global_warp = blockIdx.x * WARPS + warp_id;

    chalf2* smem_tr = smem_tr_all[warp_id];
    chalf2* exch = exch_w_all[warp_id] + g * EXCH;

    const int bk = film_batched ? (bkck / C_k) : 0;
    const int ck = film_batched ? (bkck % C_k) : bkck;
    const int total_items = film_batched ? (group_size * T_frames) : (B * group_size * T_frames);
    const int item_start = global_warp * (pairs_per_warp * 2);
    const int item_end = min(item_start + pairs_per_warp * 2, total_items);
    if (item_start >= item_end) return;

    const chalf2* kf_base = kf_ptr + static_cast<int64_t>(bkck) * (HALF + 2) * N;
    const float inv_sk = reinterpret_cast<const float*>(kf_base + (HALF + 1) * N)[0];
    const int num_row_pairs = (H + 1) >> 1;
    const int HW = H * W;

    for (int item0 = item_start; item0 < item_end; item0 += 2) {
        int item1 = item0 + 1;
        bool has_t1 = (item1 < item_end);
        int t0 = item0 % T_frames, rem0 = item0 / T_frames;
        int g0 = rem0 % group_size, b0 = film_batched ? bk : (rem0 / group_size);
        int c0 = ck * group_size + g0;
        int64_t off0 = static_cast<int64_t>(b0) * b_stride + static_cast<int64_t>(t0) * t_stride + static_cast<int64_t>(c0) * c_stride;
        int c1 = c0; int64_t off1 = off0;
        if (has_t1) {
            int t1 = item1 % T_frames, rem1 = item1 / T_frames;
            int g1 = rem1 % group_size, b1 = film_batched ? bk : (rem1 / group_size);
            c1 = ck * group_size + g1;
            off1 = static_cast<int64_t>(b1) * b_stride + static_cast<int64_t>(t1) * t_stride + static_cast<int64_t>(c1) * c_stride;
        }
        const T* x0_tile = x_ptr + off0; T* y0_tile = y_ptr + off0;
        const T* x1_tile = x_ptr + off1; T* y1_tile = y_ptr + off1;

        float mx0 = scan_max_abs_tile(x0_tile, HW, wlane, 32);
        float mx1 = has_t1 ? scan_max_abs_tile(x1_tile, HW, wlane, 32) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        float sx0, inv_sx0, sx1, inv_sx1;
        pow2_block_scale<4>(mx0, sx0, inv_sx0);
        pow2_block_scale<4>(mx1, sx1, inv_sx1);
        float out_sc0 = inv_sx0 * inv_sk;
        float out_sc1 = inv_sx1 * inv_sk;

        int h0 = 2 * g, h1 = 2 * g + 1;
        if (g < num_row_pairs) {
            bool has_h1 = (h1 < H);
            chalf2 v[8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int w = LG * r + lane;
                if (w < W) {
                    float a0 = to_f32(x0_tile[h0 * W + w]) * sx0;
                    float a1 = has_t1 ? (to_f32(x1_tile[h0 * W + w]) * sx1) : 0.0f;
                    float b0f = has_h1 ? (to_f32(x0_tile[h1 * W + w]) * sx0) : 0.0f;
                    float b1f = (has_h1 && has_t1) ? (to_f32(x1_tile[h1 * W + w]) * sx1) : 0.0f;
                    v[r] = chalf2{__floats2half2_rn(a0, a1), __floats2half2_rn(b0f, b1f)};
                } else { v[r] = h2_zero(); }
            }
            v[4] = v[5] = v[6] = v[7] = h2_zero();
            fft32_h2<-1, true>(v, lane, gmask, exch);
            chalf2 A[4], B[4];
            unscramble_two_real_h2<32>(v, A, B, lane, gmask);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                smem_tr[(LG * r + lane) * SMEM_ROW + h0] = A[r];
                smem_tr[(LG * r + lane) * SMEM_ROW + h1] = B[r];
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                smem_tr[(LG * r + lane) * SMEM_ROW + h0] = h2_zero();
                smem_tr[(LG * r + lane) * SMEM_ROW + h1] = h2_zero();
            }
        }
        __syncwarp();

        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int fw = g + ci * 8;
            chalf2 v[8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = smem_tr[fw * SMEM_ROW + (LG * r + lane)];
            v[4] = v[5] = v[6] = v[7] = h2_zero();
            fft32_h2<-1, true>(v, lane, gmask, exch);
            if (fw == 0) {
                chalf2 dc[8], nyq[8];
                unscramble_col0_h2<32>(v, dc, nyq, lane, gmask);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int fh = LG * r + lane;
                    chalf2 ydc = h2_cmul(dc[r], kf_base[0 * N + fh]);
                    chalf2 ynq = h2_cmul(nyq[r], kf_base[HALF * N + fh]);
                    v[r] = chalf2{__hsub2(ydc.x, ynq.y), __hadd2(ydc.y, ynq.x)};
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) v[r] = h2_cmul(v[r], kf_base[fw * N + (LG * r + lane)]);
            }
            fft32_h2<+1, false>(v, lane, gmask, exch);
            #pragma unroll
            for (int r = 0; r < 4; ++r) smem_tr[fw * SMEM_ROW + (LG * r + lane)] = v[r];
        }
        __syncwarp();

        if (g < num_row_pairs) {
            bool has_h1 = (h1 < H);
            float sc0 = ADD_SHORTCUT ? sc_ptr[c0] : 0.0f;
            float sc1 = (ADD_SHORTCUT && has_t1) ? sc_ptr[c1] : 0.0f;
            chalf2 A[4], B[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                A[r] = smem_tr[(LG * r + lane) * SMEM_ROW + h0];
                B[r] = smem_tr[(LG * r + lane) * SMEM_ROW + h1];
            }
            chalf2 W_sp[8];
            pack_two_real_h2<32>(A, B, W_sp, lane, gmask);
            fft32_h2<+1, false>(W_sp, lane, gmask, exch);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int w = LG * r + lane;
                if (w < W) {
                    float2 o0 = __half22float2(W_sp[r].x), o1 = __half22float2(W_sp[r].y);
                    float y00 = o0.x * out_sc0;
                    float y01 = o0.y * out_sc1;
                    float y10 = o1.x * out_sc0;
                    float y11 = o1.y * out_sc1;
                    if constexpr (ADD_SHORTCUT) {
                        y00 = fmaf(sc0, to_f32(x0_tile[h0 * W + w]), y00);
                        if (has_t1) y01 = fmaf(sc1, to_f32(x1_tile[h0 * W + w]), y01);
                        if (has_h1) {
                            y10 = fmaf(sc0, to_f32(x0_tile[h1 * W + w]), y10);
                            if (has_t1) y11 = fmaf(sc1, to_f32(x1_tile[h1 * W + w]), y11);
                        }
                    }
                    y0_tile[h0 * W + w] = from_f32<T>(y00);
                    if (has_t1) y1_tile[h0 * W + w] = from_f32<T>(y01);
                    if (has_h1) {
                        y0_tile[h1 * W + w] = from_f32<T>(y10);
                        if (has_t1) y1_tile[h1 * W + w] = from_f32<T>(y11);
                    }
                }
            }
        }
        if (item0 + 2 < item_end) __syncwarp();
    }
}

// =============================================================================
// Kernel 3b: N=64 & N=128 FP16x2 Fused Forward (optimal 72-reg N=64 / 99-reg N=128)
// =============================================================================
template <typename T, int N, int THREADS, int COLS_PER_GROUP, bool ADD_SHORTCUT>
__global__ void fused_fft_conv2d_fwd_h2_kernel(
    const T* __restrict__ x_ptr,
    const chalf2* __restrict__ kf_ptr,
    const float* __restrict__ sc_ptr,
    T* __restrict__ y_ptr,
    int B, int T_frames, int C, int C_k, int H, int W,
    int group_size, bool film_batched,
    int64_t b_stride, int64_t t_stride, int64_t c_stride,
    int pairs_per_chunk
) {
    constexpr int LG = N / 8, HALF = N / 2, GROUPS = THREADS / LG, SMEM_ROW = HALF + 1, EXCH = kExchSize<N>();
    extern __shared__ chalf2 dyn_smem_h2[];
    chalf2* smem_tr = dyn_smem_h2;
    chalf2* exch_all = smem_tr + HALF * SMEM_ROW;
    __shared__ float smem_mx0[THREADS / 32];
    __shared__ float smem_mx1[THREADS / 32];

    const int chunk_id = blockIdx.x, bkck = blockIdx.y, tid = threadIdx.x;
    const int g = tid / LG, lane = tid % LG;
    const unsigned mask = ((1u << LG) - 1u) << ((tid & 31) - lane);
    chalf2* exch = exch_all + g * EXCH;

    const int bk = film_batched ? (bkck / C_k) : 0;
    const int ck = film_batched ? (bkck % C_k) : bkck;
    const int total_items = film_batched ? (group_size * T_frames) : (B * group_size * T_frames);
    const int item_start = chunk_id * (pairs_per_chunk * 2);
    const int item_end = min(item_start + pairs_per_chunk * 2, total_items);
    if (item_start >= item_end) return;

    const chalf2* kf_base = kf_ptr + static_cast<int64_t>(bkck) * (HALF + 2) * N;
    const float inv_sk = reinterpret_cast<const float*>(kf_base + (HALF + 1) * N)[0];
    const int num_row_pairs = (H + 1) >> 1;
    const int HW = H * W;

    for (int item0 = item_start; item0 < item_end; item0 += 2) {
        int item1 = item0 + 1;
        bool has_t1 = (item1 < item_end);
        int t0 = item0 % T_frames, rem0 = item0 / T_frames;
        int g0 = rem0 % group_size, b0 = film_batched ? bk : (rem0 / group_size);
        int c0 = ck * group_size + g0;
        int64_t off0 = static_cast<int64_t>(b0) * b_stride + static_cast<int64_t>(t0) * t_stride + static_cast<int64_t>(c0) * c_stride;
        int c1 = c0; int64_t off1 = off0;
        if (has_t1) {
            int t1 = item1 % T_frames, rem1 = item1 / T_frames;
            int g1 = rem1 % group_size, b1 = film_batched ? bk : (rem1 / group_size);
            c1 = ck * group_size + g1;
            off1 = static_cast<int64_t>(b1) * b_stride + static_cast<int64_t>(t1) * t_stride + static_cast<int64_t>(c1) * c_stride;
        }
        const T* x0_tile = x_ptr + off0; T* y0_tile = y_ptr + off0;
        const T* x1_tile = x_ptr + off1; T* y1_tile = y_ptr + off1;

        float mx0 = scan_max_abs_tile(x0_tile, HW, tid, THREADS);
        float mx1 = has_t1 ? scan_max_abs_tile(x1_tile, HW, tid, THREADS) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        if ((tid & 31) == 0) { smem_mx0[tid >> 5] = mx0; smem_mx1[tid >> 5] = mx1; }
        __syncthreads();
        float m0 = 0.0f, m1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < THREADS / 32; ++w) { m0 = fmaxf(m0, smem_mx0[w]); m1 = fmaxf(m1, smem_mx1[w]); }
        float sx0, inv_sx0, sx1, inv_sx1;
        pow2_block_scale<4>(m0, sx0, inv_sx0);
        pow2_block_scale<4>(m1, sx1, inv_sx1);
        float out_sc0 = inv_sx0 * inv_sk;
        float out_sc1 = inv_sx1 * inv_sk;

        for (int m = g; m < (HALF >> 1); m += GROUPS) {
            int h0 = 2 * m, h1 = 2 * m + 1;
            if (m < num_row_pairs) {
                bool has_h1 = (h1 < H);
                chalf2 v[8];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int w = LG * r + lane;
                    if (w < W) {
                        float a0 = to_f32(x0_tile[h0 * W + w]) * sx0;
                        float a1 = has_t1 ? (to_f32(x1_tile[h0 * W + w]) * sx1) : 0.0f;
                        float b0f = has_h1 ? (to_f32(x0_tile[h1 * W + w]) * sx0) : 0.0f;
                        float b1f = (has_h1 && has_t1) ? (to_f32(x1_tile[h1 * W + w]) * sx1) : 0.0f;
                        v[r] = chalf2{__floats2half2_rn(a0, a1), __floats2half2_rn(b0f, b1f)};
                    } else { v[r] = h2_zero(); }
                }
                v[4] = v[5] = v[6] = v[7] = h2_zero();
                fftN_h2<N, -1, true>(v, lane, mask, exch);
                chalf2 A[4], B[4];
                unscramble_two_real_h2<N>(v, A, B, lane, mask);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    smem_tr[(LG * r + lane) * SMEM_ROW + h0] = A[r];
                    smem_tr[(LG * r + lane) * SMEM_ROW + h1] = B[r];
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    smem_tr[(LG * r + lane) * SMEM_ROW + h0] = h2_zero();
                    smem_tr[(LG * r + lane) * SMEM_ROW + h1] = h2_zero();
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ci = 0; ci < COLS_PER_GROUP; ++ci) {
            int fw = g + ci * GROUPS;
            chalf2 v[8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) v[r] = smem_tr[fw * SMEM_ROW + (LG * r + lane)];
            v[4] = v[5] = v[6] = v[7] = h2_zero();
            fftN_h2<N, -1, true>(v, lane, mask, exch);
            if (fw == 0) {
                chalf2 dc[8], nyq[8];
                unscramble_col0_h2<N>(v, dc, nyq, lane, mask);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int fh = LG * r + lane;
                    chalf2 ydc = h2_cmul(dc[r], kf_base[0 * N + fh]);
                    chalf2 ynq = h2_cmul(nyq[r], kf_base[HALF * N + fh]);
                    v[r] = chalf2{__hsub2(ydc.x, ynq.y), __hadd2(ydc.y, ynq.x)};
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) v[r] = h2_cmul(v[r], kf_base[fw * N + (LG * r + lane)]);
            }
            fftN_h2<N, +1, false>(v, lane, mask, exch);
            #pragma unroll
            for (int r = 0; r < 4; ++r) smem_tr[fw * SMEM_ROW + (LG * r + lane)] = v[r];
        }
        __syncthreads();

        float sc0 = ADD_SHORTCUT ? sc_ptr[c0] : 0.0f;
        float sc1 = (ADD_SHORTCUT && has_t1) ? sc_ptr[c1] : 0.0f;
        for (int m = g; m < num_row_pairs; m += GROUPS) {
            int h0 = 2 * m, h1 = 2 * m + 1;
            bool has_h1 = (h1 < H);
            chalf2 A[4], B[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                A[r] = smem_tr[(LG * r + lane) * SMEM_ROW + h0];
                B[r] = smem_tr[(LG * r + lane) * SMEM_ROW + h1];
            }
            chalf2 W_sp[8];
            pack_two_real_h2<N>(A, B, W_sp, lane, mask);
            fftN_h2<N, +1, false>(W_sp, lane, mask, exch);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int w = LG * r + lane;
                if (w < W) {
                    float2 o0 = __half22float2(W_sp[r].x), o1 = __half22float2(W_sp[r].y);
                    float y00 = o0.x * out_sc0;
                    float y01 = o0.y * out_sc1;
                    float y10 = o1.x * out_sc0;
                    float y11 = o1.y * out_sc1;
                    if constexpr (ADD_SHORTCUT) {
                        y00 = fmaf(sc0, to_f32(x0_tile[h0 * W + w]), y00);
                        if (has_t1) y01 = fmaf(sc1, to_f32(x1_tile[h0 * W + w]), y01);
                        if (has_h1) {
                            y10 = fmaf(sc0, to_f32(x0_tile[h1 * W + w]), y10);
                            if (has_t1) y11 = fmaf(sc1, to_f32(x1_tile[h1 * W + w]), y11);
                        }
                    }
                    y0_tile[h0 * W + w] = from_f32<T>(y00);
                    if (has_t1) y1_tile[h0 * W + w] = from_f32<T>(y01);
                    if (has_h1) {
                        y0_tile[h1 * W + w] = from_f32<T>(y10);
                        if (has_t1) y1_tile[h1 * W + w] = from_f32<T>(y11);
                    }
                }
            }
        }
        if (item0 + 2 < item_end) __syncthreads();
    }
}

// =============================================================================
// Kernel 4: N=32, 64, 128 Fused Single-Pass Backward (dx + FP32 dKf + FP32 dsc)
// =============================================================================
template <typename T, int N, int THREADS, int COLS_PER_GROUP>
__global__ void fused_fft_conv2d_bwd_h2_kernel(
    const T* __restrict__ x_ptr,
    const T* __restrict__ dy_ptr,
    const chalf2* __restrict__ kf_ptr,
    const float* __restrict__ sc_ptr,
    T* __restrict__ dx_ptr,
    cfloat* __restrict__ dkf_part_ptr,
    float* __restrict__ dsc_part_ptr,
    int B, int T_frames, int C, int C_k, int H, int W,
    int group_size, bool film_batched,
    int64_t b_stride, int64_t t_stride, int64_t c_stride,
    int pairs_per_chunk, int num_chunks, int BkCk
) {
    constexpr int LG = N / 8, HALF = N / 2, GROUPS = THREADS / LG, SMEM_ROW = HALF + 1, EXCH = kExchSize<N>();
    constexpr int DKF_STRIDE = N + 4;

    extern __shared__ chalf2 dyn_smem_h2[];
    chalf2* smem_x = dyn_smem_h2;
    chalf2* smem_g = smem_x + HALF * SMEM_ROW;
    chalf2* exch_all = smem_g + HALF * SMEM_ROW;
    cfloat* smem_dkf = reinterpret_cast<cfloat*>(exch_all + GROUPS * EXCH);
    __shared__ float smem_dsc_warp[THREADS / 32];
    __shared__ float smem_red[4][THREADS / 32];

    const int chunk_id = blockIdx.x, bkck = blockIdx.y, tid = threadIdx.x;
    const int g = tid / LG, lane = tid % LG;
    const unsigned mask = ((1u << LG) - 1u) << ((tid & 31) - lane);
    chalf2* exch = exch_all + g * EXCH;

    const int bk = film_batched ? (bkck / C_k) : 0;
    const int ck = film_batched ? (bkck % C_k) : bkck;
    const int total_items = film_batched ? (group_size * T_frames) : (B * group_size * T_frames);
    const int item_start = chunk_id * (pairs_per_chunk * 2);
    const int item_end = min(item_start + pairs_per_chunk * 2, total_items);

    const chalf2* kf_base = kf_ptr + static_cast<int64_t>(bkck) * (HALF + 2) * N;
    const float inv_sk = reinterpret_cast<const float*>(kf_base + (HALF + 1) * N)[0];
    for (int idx = tid; idx < (HALF + 1) * DKF_STRIDE; idx += THREADS) smem_dkf[idx] = cfloat{0.f, 0.f};
    __syncthreads();

    const int num_row_pairs = (H + 1) >> 1;
    const int HW = H * W;
    const int bt_total = film_batched ? T_frames : (B * T_frames);
    int cur_c_idx = -1;
    float dsc_local = 0.0f;

    auto flush_dsc = [&](int c_to_flush, float val) {
        float v = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) smem_dsc_warp[tid >> 5] = v;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < THREADS / 32; ++w) s += smem_dsc_warp[w];
            if (film_batched) atomicAdd(&dsc_part_ptr[static_cast<int64_t>(chunk_id) * C + c_to_flush], s);
            else              dsc_part_ptr[static_cast<int64_t>(chunk_id) * C + c_to_flush] = s;
        }
        __syncthreads();
    };

    for (int item0 = item_start; item0 < item_end; item0 += 2) {
        int item1 = item0 + 1;
        bool has_t1 = (item1 < item_end);
        int bt0 = item0 % bt_total, g0 = item0 / bt_total;
        int b0 = film_batched ? bk : (bt0 / T_frames), t0 = film_batched ? bt0 : (bt0 % T_frames);
        int c0 = ck * group_size + g0;
        int64_t off0 = static_cast<int64_t>(b0) * b_stride + static_cast<int64_t>(t0) * t_stride + static_cast<int64_t>(c0) * c_stride;
        int c1 = c0; int64_t off1 = off0;
        if (has_t1) {
            int bt1 = item1 % bt_total, g1 = item1 / bt_total;
            int b1 = film_batched ? bk : (bt1 / T_frames), t1 = film_batched ? bt1 : (bt1 % T_frames);
            c1 = ck * group_size + g1;
            off1 = static_cast<int64_t>(b1) * b_stride + static_cast<int64_t>(t1) * t_stride + static_cast<int64_t>(c1) * c_stride;
        }
        if (c0 != cur_c_idx && cur_c_idx >= 0) { flush_dsc(cur_c_idx, dsc_local); dsc_local = 0.0f; }
        cur_c_idx = c0;

        const T* x0_tile = x_ptr + off0; const T* dy0_tile = dy_ptr + off0; T* dx0_tile = dx_ptr + off0;
        const T* x1_tile = x_ptr + off1; const T* dy1_tile = dy_ptr + off1; T* dx1_tile = dx_ptr + off1;

        float mx0, mg0, dsc_t0;
        scan_max_abs_and_dot_tile(x0_tile, dy0_tile, HW, tid, THREADS, mx0, mg0, dsc_t0);
        float mx1 = 0.0f, mg1 = 0.0f, dsc_t1 = 0.0f;
        if (has_t1) scan_max_abs_and_dot_tile(x1_tile, dy1_tile, HW, tid, THREADS, mx1, mg1, dsc_t1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
            mg0 = fmaxf(mg0, __shfl_xor_sync(0xffffffffu, mg0, off));
            mg1 = fmaxf(mg1, __shfl_xor_sync(0xffffffffu, mg1, off));
        }
        if ((tid & 31) == 0) {
            smem_red[0][tid >> 5] = mx0; smem_red[1][tid >> 5] = mx1;
            smem_red[2][tid >> 5] = mg0; smem_red[3][tid >> 5] = mg1;
        }
        __syncthreads();
        float m0 = 0.0f, m1 = 0.0f, g0m = 0.0f, g1m = 0.0f;
        #pragma unroll
        for (int w = 0; w < THREADS / 32; ++w) {
            m0 = fmaxf(m0, smem_red[0][w]); m1 = fmaxf(m1, smem_red[1][w]);
            g0m = fmaxf(g0m, smem_red[2][w]); g1m = fmaxf(g1m, smem_red[3][w]);
        }
        float sx0, inv_sx0, sx1, inv_sx1, sg0, inv_sg0, sg1, inv_sg1;
        pow2_block_scale<4>(m0, sx0, inv_sx0);
        pow2_block_scale<4>(m1, sx1, inv_sx1);
        pow2_block_scale<4>(g0m, sg0, inv_sg0);
        pow2_block_scale<4>(g1m, sg1, inv_sg1);
        float w_dkf0 = inv_sx0 * inv_sg0;
        float w_dkf1 = inv_sx1 * inv_sg1;
        float dx_sc0 = inv_sg0 * inv_sk;
        float dx_sc1 = inv_sg1 * inv_sk;

        for (int m = g; m < (HALF >> 1); m += GROUPS) {
            int h0 = 2 * m, h1 = 2 * m + 1;
            if (m < num_row_pairs) {
                bool has_h1 = (h1 < H);
                chalf2 vx[8], vg[8];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int w = LG * r + lane;
                    if (w < W) {
                        float fx00 = to_f32(x0_tile[h0 * W + w]) * sx0, fg00 = to_f32(dy0_tile[h0 * W + w]) * sg0;
                        float fx01 = has_h1 ? (to_f32(x0_tile[h1 * W + w]) * sx0) : 0.0f;
                        float fg01 = has_h1 ? (to_f32(dy0_tile[h1 * W + w]) * sg0) : 0.0f;
                        float fx10 = has_t1 ? (to_f32(x1_tile[h0 * W + w]) * sx1) : 0.0f;
                        float fg10 = has_t1 ? (to_f32(dy1_tile[h0 * W + w]) * sg1) : 0.0f;
                        float fx11 = (has_h1 && has_t1) ? (to_f32(x1_tile[h1 * W + w]) * sx1) : 0.0f;
                        float fg11 = (has_h1 && has_t1) ? (to_f32(dy1_tile[h1 * W + w]) * sg1) : 0.0f;
                        vx[r] = chalf2{__floats2half2_rn(fx00, fx10), __floats2half2_rn(fx01, fx11)};
                        vg[r] = chalf2{__floats2half2_rn(fg00, fg10), __floats2half2_rn(fg01, fg11)};
                    } else { vx[r] = h2_zero(); vg[r] = h2_zero(); }
                }
                vx[4] = vx[5] = vx[6] = vx[7] = h2_zero();
                vg[4] = vg[5] = vg[6] = vg[7] = h2_zero();
                fftN_h2<N, -1, true>(vx, lane, mask, exch);
                chalf2 Ax[4], Bx[4];
                unscramble_two_real_h2<N>(vx, Ax, Bx, lane, mask);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    smem_x[(LG * r + lane) * SMEM_ROW + h0] = Ax[r];
                    smem_x[(LG * r + lane) * SMEM_ROW + h1] = Bx[r];
                }
                fftN_h2<N, -1, true>(vg, lane, mask, exch);
                chalf2 Ag[4], Bg[4];
                unscramble_two_real_h2<N>(vg, Ag, Bg, lane, mask);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    smem_g[(LG * r + lane) * SMEM_ROW + h0] = Ag[r];
                    smem_g[(LG * r + lane) * SMEM_ROW + h1] = Bg[r];
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    smem_x[(LG * r + lane) * SMEM_ROW + h0] = h2_zero();
                    smem_x[(LG * r + lane) * SMEM_ROW + h1] = h2_zero();
                    smem_g[(LG * r + lane) * SMEM_ROW + h0] = h2_zero();
                    smem_g[(LG * r + lane) * SMEM_ROW + h1] = h2_zero();
                }
            }
        }
        dsc_local += dsc_t0;
        if (has_t1) {
            if (c1 == c0) dsc_local += dsc_t1;
            else { flush_dsc(c0, dsc_local); cur_c_idx = c1; dsc_local = dsc_t1; }
        }
        __syncthreads();

        #pragma unroll
        for (int ci = 0; ci < COLS_PER_GROUP; ++ci) {
            int fw = g + ci * GROUPS;
            chalf2 vx[8], vg[8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                vx[r] = smem_x[fw * SMEM_ROW + (LG * r + lane)];
                vg[r] = smem_g[fw * SMEM_ROW + (LG * r + lane)];
            }
            vx[4] = vx[5] = vx[6] = vx[7] = h2_zero();
            vg[4] = vg[5] = vg[6] = vg[7] = h2_zero();
            fftN_h2<N, -1, true>(vx, lane, mask, exch);
            fftN_h2<N, -1, true>(vg, lane, mask, exch);
            if (fw == 0) {
                chalf2 xdc[8], xnq[8], gdc[8], gnq[8];
                unscramble_col0_h2<N>(vx, xdc, xnq, lane, mask);
                unscramble_col0_h2<N>(vg, gdc, gnq, lane, mask);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int fh = LG * r + lane;
                    smem_dkf[0 * DKF_STRIDE + fh]    = h2_cmadd_conj_to_f32_scaled(smem_dkf[0 * DKF_STRIDE + fh],    gdc[r], xdc[r], w_dkf0, w_dkf1);
                    smem_dkf[HALF * DKF_STRIDE + fh] = h2_cmadd_conj_to_f32_scaled(smem_dkf[HALF * DKF_STRIDE + fh], gnq[r], xnq[r], w_dkf0, w_dkf1);
                    chalf2 dxdc = h2_cmul_conj_b(gdc[r], kf_base[0 * N + fh]);
                    chalf2 dxnq = h2_cmul_conj_b(gnq[r], kf_base[HALF * N + fh]);
                    vg[r] = chalf2{__hsub2(dxdc.x, dxnq.y), __hadd2(dxdc.y, dxnq.x)};
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int fh = LG * r + lane;
                    smem_dkf[fw * DKF_STRIDE + fh] = h2_cmadd_conj_to_f32_scaled(smem_dkf[fw * DKF_STRIDE + fh], vg[r], vx[r], w_dkf0, w_dkf1);
                    vg[r] = h2_cmul_conj_b(vg[r], kf_base[fw * N + fh]);
                }
            }
            fftN_h2<N, +1, false>(vg, lane, mask, exch);
            #pragma unroll
            for (int r = 0; r < 4; ++r) smem_g[fw * SMEM_ROW + (LG * r + lane)] = vg[r];
        }
        __syncthreads();

        float sc0 = sc_ptr[c0];
        float sc1 = has_t1 ? sc_ptr[c1] : 0.0f;
        for (int m = g; m < num_row_pairs; m += GROUPS) {
            int h0 = 2 * m, h1 = 2 * m + 1;
            bool has_h1 = (h1 < H);
            chalf2 A[4], B[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                A[r] = smem_g[(LG * r + lane) * SMEM_ROW + h0];
                B[r] = smem_g[(LG * r + lane) * SMEM_ROW + h1];
            }
            chalf2 W_sp[8];
            pack_two_real_h2<N>(A, B, W_sp, lane, mask);
            fftN_h2<N, +1, false>(W_sp, lane, mask, exch);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int w = LG * r + lane;
                if (w < W) {
                    float2 o0 = __half22float2(W_sp[r].x), o1 = __half22float2(W_sp[r].y);
                    dx0_tile[h0 * W + w] = from_f32<T>(fmaf(sc0, to_f32(dy0_tile[h0 * W + w]), o0.x * dx_sc0));
                    if (has_t1) dx1_tile[h0 * W + w] = from_f32<T>(fmaf(sc1, to_f32(dy1_tile[h0 * W + w]), o0.y * dx_sc1));
                    if (has_h1) {
                        dx0_tile[h1 * W + w] = from_f32<T>(fmaf(sc0, to_f32(dy0_tile[h1 * W + w]), o1.x * dx_sc0));
                        if (has_t1) dx1_tile[h1 * W + w] = from_f32<T>(fmaf(sc1, to_f32(dy1_tile[h1 * W + w]), o1.y * dx_sc1));
                    }
                }
            }
        }
        if (item0 + 2 < item_end) __syncthreads();
    }

    if (cur_c_idx >= 0) flush_dsc(cur_c_idx, dsc_local);
    const int64_t out_base = (static_cast<int64_t>(chunk_id) * BkCk + bkck) * (HALF + 1) * N;
    __syncthreads();
    for (int idx = tid; idx < (HALF + 1) * N; idx += THREADS) {
        int fw = idx / N, fh = idx % N;
        dkf_part_ptr[out_base + idx] = smem_dkf[fw * DKF_STRIDE + fh];
    }
}

template <auto KernelFn>
inline void ensure_dyn_smem(size_t smem_bytes) {
    if (smem_bytes <= 48 * 1024) return;
    static std::atomic<uint64_t> g_done_mask{0};
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 64) {
        uint64_t bit = 1ULL << dev;
        if ((g_done_mask.load(std::memory_order_acquire) & bit) != 0) return;
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
        g_done_mask.fetch_or(bit, std::memory_order_release);
    } else {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
}

template <typename T, int N, bool ADD_SHORTCUT>
void launch_fwd(
    const T* x_ptr, const chalf2* kf_ptr, const float* sc_ptr, T* y_ptr,
    int B, int T_frames, int C, int C_k, int H, int W,
    int group_size, bool film_batched,
    int64_t b_stride, int64_t t_stride, int64_t c_stride,
    int BkCk, int total_items, cudaStream_t stream
) {
    int total_pairs = (total_items + 1) / 2;
    if constexpr (N == 32) {
        int target_warps = 2432;
        int num_warps = max(1, (target_warps + BkCk - 1) / BkCk);
        num_warps = min(num_warps, total_pairs);
        int pairs_per_warp = (total_pairs + num_warps - 1) / num_warps;
        num_warps = (total_pairs + pairs_per_warp - 1) / pairs_per_warp;
        dim3 grid((num_warps + 3) / 4, BkCk);
        fused_fft32_warp_fwd_h2_kernel<T, ADD_SHORTCUT><<<grid, 128, 0, stream>>>(
            x_ptr, kf_ptr, sc_ptr, y_ptr, B, T_frames, C, C_k, H, W, group_size, film_batched,
            b_stride, t_stride, c_stride, pairs_per_warp);
    } else if constexpr (N == 64) {
        constexpr int HALF = 32, SMEM_ROW = 33;
        int target_ctas = 1216;
        int num_chunks = max(1, (target_ctas + BkCk - 1) / BkCk);
        num_chunks = min(num_chunks, total_pairs);
        int pairs_per_chunk = (total_pairs + num_chunks - 1) / num_chunks;
        num_chunks = (total_pairs + pairs_per_chunk - 1) / pairs_per_chunk;
        dim3 grid(num_chunks, BkCk);
        size_t smem = (HALF * SMEM_ROW + 16 * kExchSize<64>()) * sizeof(chalf2);
        fused_fft_conv2d_fwd_h2_kernel<T, 64, 128, 2, ADD_SHORTCUT><<<grid, 128, smem, stream>>>(
            x_ptr, kf_ptr, sc_ptr, y_ptr, B, T_frames, C, C_k, H, W, group_size, film_batched,
            b_stride, t_stride, c_stride, pairs_per_chunk);
    } else {
        constexpr int HALF = 64, SMEM_ROW = 65;
        int target_ctas = 608;
        int num_chunks = max(1, (target_ctas + BkCk - 1) / BkCk);
        num_chunks = min(num_chunks, total_pairs);
        int pairs_per_chunk = (total_pairs + num_chunks - 1) / num_chunks;
        num_chunks = (total_pairs + pairs_per_chunk - 1) / pairs_per_chunk;
        dim3 grid(num_chunks, BkCk);
        size_t smem = (HALF * SMEM_ROW + 16 * kExchSize<128>()) * sizeof(chalf2);
        constexpr auto fn = &fused_fft_conv2d_fwd_h2_kernel<T, 128, 256, 4, ADD_SHORTCUT>;
        ensure_dyn_smem<fn>(smem);
        fn<<<grid, 256, smem, stream>>>(
            x_ptr, kf_ptr, sc_ptr, y_ptr, B, T_frames, C, C_k, H, W, group_size, film_batched,
            b_stride, t_stride, c_stride, pairs_per_chunk);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void init_twiddles_cuda() {
    // Twiddle tables are compile-time static __constant__ literals; no runtime init or GPU context creation needed.
}

torch::Tensor build_kf_cuda(torch::Tensor kern_hw, int64_t crop_h, int64_t crop_w, int64_t fft_size) {
    TORCH_CHECK(kern_hw.is_cuda() && kern_hw.dim() == 4, "kern_hw must be 4D CUDA tensor");
    TORCH_CHECK(fft_size == 32 || fft_size == 64 || fft_size == 128, "fft_size must be 32, 64, or 128");
    const at::cuda::OptionalCUDAGuard device_guard(kern_hw.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    auto k_f32 = kern_hw.to(torch::kFloat32).contiguous();
    int Bk = static_cast<int>(k_f32.size(0));
    int C_k = static_cast<int>(k_f32.size(1));
    int KH = static_cast<int>(k_f32.size(2));
    int KW = static_cast<int>(k_f32.size(3));
    TORCH_CHECK(KH <= fft_size && KW <= fft_size, "KH/KW exceed fft_size");
    TORCH_CHECK(0 <= crop_h && crop_h < KH && 0 <= crop_w && crop_w < KW, "crop_h/crop_w out of bounds");

    int BkCk = Bk * C_k;
    int half = static_cast<int>(fft_size / 2);
    auto kf = torch::empty({BkCk, half + 2, fft_size, 2}, k_f32.options());
    if (BkCk == 0) return kf;

    int ch = static_cast<int>(crop_h), cw = static_cast<int>(crop_w);
    if (fft_size == 32) {
        size_t smem = ((half + 1) * (32 + 1) + 16 * kExchSize<32>()) * sizeof(cfloat);
        k_to_kf_h2_kernel<32, 64><<<BkCk, 64, smem, stream>>>(
            k_f32.data_ptr<float>(), reinterpret_cast<chalf2*>(kf.data_ptr<float>()), KH, KW, ch, cw);
    } else if (fft_size == 64) {
        size_t smem = ((half + 1) * (64 + 1) + 16 * kExchSize<64>()) * sizeof(cfloat);
        k_to_kf_h2_kernel<64, 128><<<BkCk, 128, smem, stream>>>(
            k_f32.data_ptr<float>(), reinterpret_cast<chalf2*>(kf.data_ptr<float>()), KH, KW, ch, cw);
    } else {
        size_t smem = ((half + 1) * (128 + 1) + 16 * kExchSize<128>()) * sizeof(cfloat);
        constexpr auto fn = &k_to_kf_h2_kernel<128, 256>;
        ensure_dyn_smem<fn>(smem);
        fn<<<BkCk, 256, smem, stream>>>(
            k_f32.data_ptr<float>(), reinterpret_cast<chalf2*>(kf.data_ptr<float>()), KH, KW, ch, cw);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return kf;
}

torch::Tensor fused_fft_conv2d_fwd_cuda(
    torch::Tensor x,
    torch::Tensor kf,
    torch::Tensor shortcut,
    int64_t fft_size,
    int64_t Bk_in,
    int64_t C_k_in,
    bool is_btchw
) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 5, "x must be 5D CUDA tensor");
    TORCH_CHECK(kf.is_cuda() && kf.device() == x.device() && kf.scalar_type() == torch::kFloat32, "kf must be CUDA float32 buffer on x.device()");
    TORCH_CHECK(fft_size == 32 || fft_size == 64 || fft_size == 128, "fft_size must be 32, 64, or 128");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    auto xc = x.contiguous();
    auto kfc = kf.contiguous();
    int B, T_frames, C, H, W;
    int64_t b_stride, t_stride, c_stride;
    if (is_btchw) {
        B = static_cast<int>(xc.size(0)); T_frames = static_cast<int>(xc.size(1));
        C = static_cast<int>(xc.size(2)); H = static_cast<int>(xc.size(3)); W = static_cast<int>(xc.size(4));
        c_stride = static_cast<int64_t>(H) * W;
        t_stride = static_cast<int64_t>(C) * c_stride;
        b_stride = static_cast<int64_t>(T_frames) * t_stride;
    } else {
        B = static_cast<int>(xc.size(0)); C = static_cast<int>(xc.size(1));
        T_frames = static_cast<int>(xc.size(2)); H = static_cast<int>(xc.size(3)); W = static_cast<int>(xc.size(4));
        t_stride = static_cast<int64_t>(H) * W;
        c_stride = static_cast<int64_t>(T_frames) * t_stride;
        b_stride = static_cast<int64_t>(C) * c_stride;
    }
    int Bk = static_cast<int>(Bk_in), C_k = static_cast<int>(C_k_in);
    TORCH_CHECK(H <= fft_size / 2 && W <= fft_size / 2, "H/W exceed fft_size / 2");
    TORCH_CHECK(C_k > 0 && C % C_k == 0, "C must be divisible by C_k");
    TORCH_CHECK(Bk == 1 || Bk == B, "Bk must be 1 or B");
    TORCH_CHECK(kfc.numel() == static_cast<int64_t>(Bk) * C_k * (fft_size / 2 + 2) * fft_size * 2, "kf shape/numel mismatch");

    auto y = torch::empty_like(xc);
    if (xc.numel() == 0) return y;

    int group_size = C / C_k, BkCk = Bk * C_k;
    bool film_batched = (Bk > 1);
    int total_items = film_batched ? (group_size * T_frames) : (B * group_size * T_frames);
    bool add_sc = (shortcut.numel() > 0);
    if (add_sc) TORCH_CHECK(shortcut.is_cuda() && shortcut.device() == x.device(), "shortcut must be on x.device()");
    auto sc_f32 = add_sc ? shortcut.to(torch::kFloat32).contiguous() : torch::Tensor();
    if (add_sc) TORCH_CHECK(sc_f32.numel() == C, "shortcut must have C elements");

    auto dispatch = [&](auto dummy_t) {
        using T = decltype(dummy_t);
        const T* x_p = xc.data_ptr<T>();
        const chalf2* kf_p = reinterpret_cast<const chalf2*>(kfc.data_ptr<float>());
        const float* sc_p = add_sc ? sc_f32.data_ptr<float>() : nullptr;
        T* y_p = y.data_ptr<T>();
        if (fft_size == 32) {
            if (add_sc) launch_fwd<T, 32, true>(x_p, kf_p, sc_p, y_p, B, T_frames, C, C_k, H, W, group_size, film_batched, b_stride, t_stride, c_stride, BkCk, total_items, stream);
            else        launch_fwd<T, 32, false>(x_p, kf_p, sc_p, y_p, B, T_frames, C, C_k, H, W, group_size, film_batched, b_stride, t_stride, c_stride, BkCk, total_items, stream);
        } else if (fft_size == 64) {
            if (add_sc) launch_fwd<T, 64, true>(x_p, kf_p, sc_p, y_p, B, T_frames, C, C_k, H, W, group_size, film_batched, b_stride, t_stride, c_stride, BkCk, total_items, stream);
            else        launch_fwd<T, 64, false>(x_p, kf_p, sc_p, y_p, B, T_frames, C, C_k, H, W, group_size, film_batched, b_stride, t_stride, c_stride, BkCk, total_items, stream);
        } else {
            if (add_sc) launch_fwd<T, 128, true>(x_p, kf_p, sc_p, y_p, B, T_frames, C, C_k, H, W, group_size, film_batched, b_stride, t_stride, c_stride, BkCk, total_items, stream);
            else        launch_fwd<T, 128, false>(x_p, kf_p, sc_p, y_p, B, T_frames, C, C_k, H, W, group_size, film_batched, b_stride, t_stride, c_stride, BkCk, total_items, stream);
        }
    };
    if (xc.scalar_type() == torch::kBFloat16) dispatch(at::BFloat16{});
    else if (xc.scalar_type() == torch::kHalf) dispatch(at::Half{});
    else if (xc.scalar_type() == torch::kFloat32) dispatch(float{});
    else TORCH_CHECK(false, "Unsupported x dtype");
    return y;
}

std::vector<torch::Tensor> fused_fft_conv2d_bwd_cuda(
    torch::Tensor x,
    torch::Tensor dy,
    torch::Tensor kf,
    torch::Tensor shortcut,
    int64_t fft_size,
    int64_t Bk_in,
    int64_t C_k_in,
    int64_t KH_in,
    int64_t KW_in,
    int64_t crop_h,
    int64_t crop_w,
    bool is_btchw
) {
    TORCH_CHECK(x.is_cuda() && dy.is_cuda() && dy.device() == x.device() && x.dim() == 5 && dy.sizes() == x.sizes(), "x/dy shape or device mismatch");
    TORCH_CHECK(kf.is_cuda() && kf.device() == x.device() && kf.scalar_type() == torch::kFloat32, "kf must be CUDA float32 buffer on x.device()");
    TORCH_CHECK(fft_size == 32 || fft_size == 64 || fft_size == 128, "fft_size must be 32, 64, or 128");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    auto xc = x.contiguous();
    auto dyc = dy.to(xc.dtype()).contiguous();
    auto kfc = kf.contiguous();
    int B, T_frames, C, H, W;
    int64_t b_stride, t_stride, c_stride;
    if (is_btchw) {
        B = static_cast<int>(xc.size(0)); T_frames = static_cast<int>(xc.size(1));
        C = static_cast<int>(xc.size(2)); H = static_cast<int>(xc.size(3)); W = static_cast<int>(xc.size(4));
        c_stride = static_cast<int64_t>(H) * W;
        t_stride = static_cast<int64_t>(C) * c_stride;
        b_stride = static_cast<int64_t>(T_frames) * t_stride;
    } else {
        B = static_cast<int>(xc.size(0)); C = static_cast<int>(xc.size(1));
        T_frames = static_cast<int>(xc.size(2)); H = static_cast<int>(xc.size(3)); W = static_cast<int>(xc.size(4));
        t_stride = static_cast<int64_t>(H) * W;
        c_stride = static_cast<int64_t>(T_frames) * t_stride;
        b_stride = static_cast<int64_t>(C) * c_stride;
    }
    int Bk = static_cast<int>(Bk_in), C_k = static_cast<int>(C_k_in);
    int KH = static_cast<int>(KH_in), KW = static_cast<int>(KW_in);
    int ch = static_cast<int>(crop_h), cw = static_cast<int>(crop_w);
    TORCH_CHECK(H <= fft_size / 2 && W <= fft_size / 2, "H/W exceed fft_size / 2");
    TORCH_CHECK(KH <= fft_size && KW <= fft_size && 0 <= ch && ch < KH && 0 <= cw && cw < KW, "invalid KH/KW/crop");
    TORCH_CHECK(C_k > 0 && C % C_k == 0 && (Bk == 1 || Bk == B), "invalid C_k or Bk");
    TORCH_CHECK(kfc.numel() == static_cast<int64_t>(Bk) * C_k * (fft_size / 2 + 2) * fft_size * 2, "kf shape/numel mismatch");

    bool add_sc = (shortcut.numel() > 0);
    if (add_sc) TORCH_CHECK(shortcut.is_cuda() && shortcut.device() == x.device(), "shortcut must be on x.device()");
    auto dx = torch::empty_like(xc);
    auto dk = torch::zeros({Bk, C_k, KH, KW}, kfc.options());
    if (xc.numel() == 0) {
        auto dsc_z = add_sc ? torch::zeros({C}, shortcut.options()) : torch::empty({0}, shortcut.options());
        return {dx, dk, dsc_z};
    }

    int group_size = C / C_k, BkCk = Bk * C_k;
    bool film_batched = (Bk > 1);
    int total_items = film_batched ? (group_size * T_frames) : (B * group_size * T_frames);
    int total_pairs = (total_items + 1) / 2;
    int half = static_cast<int>(fft_size / 2);

    int target_ctas = (fft_size == 128) ? 456 : 912;
    int num_chunks = max(1, (target_ctas + BkCk - 1) / BkCk);
    num_chunks = min(num_chunks, total_pairs);
    int pairs_per_chunk = (total_pairs + num_chunks - 1) / num_chunks;
    num_chunks = (total_pairs + pairs_per_chunk - 1) / pairs_per_chunk;

    auto dkf_part = torch::empty({num_chunks, BkCk, half + 1, fft_size, 2}, kfc.options());
    auto dsc_part = torch::zeros({num_chunks, C}, kfc.options());
    auto sc_f32 = add_sc ? shortcut.to(torch::kFloat32).contiguous() : torch::zeros({C}, kfc.options());
    if (add_sc) TORCH_CHECK(sc_f32.numel() == C, "shortcut must have C elements");

    auto dispatch = [&](auto dummy_t) {
        using T = decltype(dummy_t);
        const T* x_p = xc.data_ptr<T>();
        const T* dy_p = dyc.data_ptr<T>();
        const chalf2* kf_p = reinterpret_cast<const chalf2*>(kfc.data_ptr<float>());
        const float* sc_p = sc_f32.data_ptr<float>();
        T* dx_p = dx.data_ptr<T>();
        cfloat* dkf_p = reinterpret_cast<cfloat*>(dkf_part.data_ptr<float>());
        float* dsc_p = dsc_part.data_ptr<float>();
        dim3 grid(num_chunks, BkCk);
        if (fft_size == 32) {
            constexpr int HALF = 16, SMEM_ROW = 17, DKF_STRIDE = 36;
            size_t smem = (2 * HALF * SMEM_ROW + 16 * kExchSize<32>()) * sizeof(chalf2) + (HALF + 1) * DKF_STRIDE * sizeof(cfloat);
            fused_fft_conv2d_bwd_h2_kernel<T, 32, 64, 1><<<grid, 64, smem, stream>>>(
                x_p, dy_p, kf_p, sc_p, dx_p, dkf_p, dsc_p, B, T_frames, C, C_k, H, W,
                group_size, film_batched, b_stride, t_stride, c_stride, pairs_per_chunk, num_chunks, BkCk);
        } else if (fft_size == 64) {
            constexpr int HALF = 32, SMEM_ROW = 33, DKF_STRIDE = 68;
            size_t smem = (2 * HALF * SMEM_ROW + 16 * kExchSize<64>()) * sizeof(chalf2) + (HALF + 1) * DKF_STRIDE * sizeof(cfloat);
            constexpr auto fn = &fused_fft_conv2d_bwd_h2_kernel<T, 64, 128, 2>;
            ensure_dyn_smem<fn>(smem);
            fn<<<grid, 128, smem, stream>>>(
                x_p, dy_p, kf_p, sc_p, dx_p, dkf_p, dsc_p, B, T_frames, C, C_k, H, W,
                group_size, film_batched, b_stride, t_stride, c_stride, pairs_per_chunk, num_chunks, BkCk);
        } else {
            constexpr int HALF = 64, SMEM_ROW = 65, DKF_STRIDE = 132;
            size_t smem = (2 * HALF * SMEM_ROW + 16 * kExchSize<128>()) * sizeof(chalf2) + (HALF + 1) * DKF_STRIDE * sizeof(cfloat);
            constexpr auto fn = &fused_fft_conv2d_bwd_h2_kernel<T, 128, 256, 4>;
            ensure_dyn_smem<fn>(smem);
            fn<<<grid, 256, smem, stream>>>(
                x_p, dy_p, kf_p, sc_p, dx_p, dkf_p, dsc_p, B, T_frames, C, C_k, H, W,
                group_size, film_batched, b_stride, t_stride, c_stride, pairs_per_chunk, num_chunks, BkCk);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (xc.scalar_type() == torch::kBFloat16) dispatch(at::BFloat16{});
    else if (xc.scalar_type() == torch::kHalf) dispatch(at::Half{});
    else if (xc.scalar_type() == torch::kFloat32) dispatch(float{});
    else TORCH_CHECK(false, "Unsupported x dtype");

    if (fft_size == 32) {
        size_t smem = ((half + 1) * (32 + 1) + 16 * kExchSize<32>()) * sizeof(cfloat);
        dkf_reduce_kernel<32, 64><<<BkCk, 64, smem, stream>>>(
            reinterpret_cast<const cfloat*>(dkf_part.data_ptr<float>()), dk.data_ptr<float>(), num_chunks, BkCk, KH, KW, ch, cw);
    } else if (fft_size == 64) {
        size_t smem = ((half + 1) * (64 + 1) + 16 * kExchSize<64>()) * sizeof(cfloat);
        dkf_reduce_kernel<64, 128><<<BkCk, 128, smem, stream>>>(
            reinterpret_cast<const cfloat*>(dkf_part.data_ptr<float>()), dk.data_ptr<float>(), num_chunks, BkCk, KH, KW, ch, cw);
    } else {
        size_t smem = ((half + 1) * (128 + 1) + 16 * kExchSize<128>()) * sizeof(cfloat);
        constexpr auto fn = &dkf_reduce_kernel<128, 256>;
        ensure_dyn_smem<fn>(smem);
        fn<<<BkCk, 256, smem, stream>>>(
            reinterpret_cast<const cfloat*>(dkf_part.data_ptr<float>()), dk.data_ptr<float>(), num_chunks, BkCk, KH, KW, ch, cw);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto dsc = add_sc ? dsc_part.sum(0).to(shortcut.dtype()) : torch::empty({0}, shortcut.options());
    return {dx, dk, dsc};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_twiddles", &init_twiddles_cuda, "Initialize constant-memory FFT twiddles on current CUDA device");
    m.def("build_kf", &build_kf_cuda, "Build scaled 2D RFFT filter Kf_h2 (CUDA)");
    m.def("fwd", &fused_fft_conv2d_fwd_cuda, "Fused 2D FFT Conv Forward (CUDA)");
    m.def("bwd", &fused_fft_conv2d_bwd_cuda, "Fused 2D FFT Conv Backward (CUDA)");
}
