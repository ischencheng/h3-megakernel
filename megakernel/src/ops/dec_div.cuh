// the decoder's two divisions with the bits of __fdiv_rn but without its branch on every call: silu in the w1
// epilogue and the int8 quantize of the row quantize. Each takes rcp, one Newton step on the reciprocal and one
// on the quotient; tests/dec_div.py checks both over every input they can get

#pragma once
#include <cuda_fp16.h>

// 1 / d from rcp, refined once; d must be positive and below 2^126
__device__ __forceinline__ float recip(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return __fmaf_rn(__fmaf_rn(-d, r, 1.f), r, r);
}
// a / d with r = recip(d)
__device__ __forceinline__ float div_by(float a, float d, float r) {
    const float q = __fmul_rn(a, r);
    return __fmaf_rn(__fmaf_rn(-d, q, a), r, q);
}

// silu as torch computes it, g / (1 + exp(-g))
__device__ __forceinline__ float silu_exact(float g) { return __fdiv_rn(g, __fadd_rn(1.f, expf(-g))); }
// the same bits where silu_fast_ok(g), over all 2^32 floats; it differs below -87.33, where the reciprocal
// flushes to zero, at -0 and at +inf
__device__ __forceinline__ bool silu_fast_ok(float g) { return g > -87.f && g < 3e38f && g != 0.f; }
__device__ __forceinline__ float silu_fast(float g) {
    const float d = __fadd_rn(1.f, expf(-g));
    return div_by(g, d, recip(d));
}

// int8 of v / s16 as vae_fused.cu rounds it, with r = recip(s16) once per row. For every fp16 v and positive fp16
// s16 the int8 is the one __fdiv_rn gives; the quotient itself differs only at v = -0
__device__ __forceinline__ int8_t quantize(float v, float s16, float r) {
    const float x = s16 > 0.f ? rintf(__half2float(__float2half_rn(div_by(v, s16, r)))) : 0.f;
    return static_cast<int8_t>(fminf(fmaxf(x, -128.f), 127.f));
}
__device__ __forceinline__ int8_t quantize_exact(float v, float s16) {
    const float x = s16 > 0.f ? rintf(__half2float(__float2half_rn(__fdiv_rn(v, s16)))) : 0.f;
    return static_cast<int8_t>(fminf(fmaxf(x, -128.f), 127.f));
}
