#pragma once

#include "common.cuh"

// Direct q4_0 <-> FP16 conversion instructions. The values stay in half registers:
// no float scratch, no per-element float conversion and no staging copy.
namespace ggml_cuda_q4_f16 {

// One pair of consecutive q4_0 values (pair 0..15) converted to half2.
static __device__ __forceinline__ half2 cvt_q4_0_to_f16x2(const block_q4_0 & b, const int pair) {
    const int j = pair & 7;
    const uint8_t b0 = b.qs[2*j + 0];
    const uint8_t b1 = b.qs[2*j + 1];
    const int n0 = pair < 8 ? (b0 & 0xF) : (b0 >> 4);
    const int n1 = pair < 8 ? (b1 & 0xF) : (b1 >> 4);
    const half2 q = __halves2half2(__int2half_rn(n0 - 8), __int2half_rn(n1 - 8));
    return __hmul2(q, __half2half2(b.d));
}

// One pair of consecutive q8_0 values (pair 0..15) converted to half2.
static __device__ __forceinline__ half2 cvt_q8_0_to_f16x2(const block_q8_0 & b, const int pair) {
    const int8_t q0 = b.qs[2*pair + 0];
    const int8_t q1 = b.qs[2*pair + 1];
    const half2 q = __halves2half2(__int2half_rn(q0), __int2half_rn(q1));
    return __hmul2(q, __half2half2(b.d));
}

// Quantizes 16 half2 values (32 values, consecutive order) into a q4_0 block.
// Uses the same rule as quantize_f32_q4_0_block: d = signed_vmax / -8 and (int8_t)(x*id + 8.5).
static __device__ __forceinline__ void cvt_f16x2_to_q4_0(const half2 x[16], block_q4_0 & b) {
    const half zero = __float2half(0.0f);
    half amax = zero;
    half vmax = zero;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const half v0 = x[i].x;
        const half v1 = x[i].y;
        const half a0 = __habs(v0);
        const half a1 = __habs(v1);
        if (a0 > amax) {
            amax = a0;
            vmax = v0;
        }
        if (a1 > amax) {
            amax = a1;
            vmax = v1;
        }
    }
    const half d = __hdiv(vmax, __float2half(-8.0f));
    b.d = d;
    const half inv = d == zero ? zero : __hdiv(__float2half(1.0f), d);
    const half bias = __float2half(8.5f);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int  j    = i/2;
        const bool high = (i & 1) != 0;
        const half lo   = high ? x[j].y : x[j].x;
        const half hi   = high ? x[j + 8].y : x[j + 8].x;
        int n0 = __half2int_rz(__hadd(__hmul(lo, inv), bias));
        int n1 = __half2int_rz(__hadd(__hmul(hi, inv), bias));
        n0 = min(max(n0, 0), 15);
        n1 = min(max(n1, 0), 15);
        b.qs[i] = (uint8_t) (n0 | (n1 << 4));
    }
}

} // namespace ggml_cuda_q4_f16
