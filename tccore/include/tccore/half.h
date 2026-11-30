// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tccore/half.h: 16-bit storage formats, round-to-nearest conversions, bit
// casts, and compile-time encoders for constant tables.
#pragma once

#include <cstdint>

#include "config.h"

#if defined(TCCORE_BACKEND_CUDA)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif
#include <cstring>

namespace tccore {

// ---- bit casts ---------------------------------------------------------------
TCCORE_HD TCCORE_FORCEINLINE std::uint32_t float_bits(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(std::uint32_t, x);
#else
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
#endif
}
TCCORE_HD TCCORE_FORCEINLINE float bits_float(std::uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, u);
#else
    float x;
    std::memcpy(&x, &u, 4);
    return x;
#endif
}

// 2^p for p in [-126, 127], exactly.
TCCORE_HD TCCORE_FORCEINLINE float exp2i(int p) { return bits_float(std::uint32_t(p + 127) << 23); }

// e such that 2^(e-1) <= m < 2^e for finite m > 0 (frexp exponent). Subnormal
// and zero inputs return -125 so that 2^-e stays representable.
TCCORE_HD TCCORE_FORCEINLINE int frexp_exponent(float m) {
    const int biased = int((float_bits(m) >> 23) & 0xff);
    return biased == 0 ? -125 : biased - 126;
}

// ---- storage types -----------------------------------------------------------
#if defined(TCCORE_BACKEND_CUDA)
using f16 = __half;
using bf16 = __nv_bfloat16;
TCCORE_HD TCCORE_FORCEINLINE f16 to_f16(float x) { return __float2half_rn(x); }
TCCORE_HD TCCORE_FORCEINLINE float from_f16(f16 x) { return __half2float(x); }
TCCORE_HD TCCORE_FORCEINLINE bf16 to_bf16(float x) { return __float2bfloat16_rn(x); }
TCCORE_HD TCCORE_FORCEINLINE float from_bf16(bf16 x) { return __bfloat162float(x); }
#else
using f16 = _Float16;  // native on clang/gcc for arm64, x86-64 and AMDGPU
struct bf16 {
    std::uint16_t bits;
};
TCCORE_HD TCCORE_FORCEINLINE f16 to_f16(float x) { return static_cast<f16>(x); }
TCCORE_HD TCCORE_FORCEINLINE float from_f16(f16 x) { return static_cast<float>(x); }
// Round-to-nearest-even; inputs here are finite.
TCCORE_HD TCCORE_FORCEINLINE bf16 to_bf16(float x) {
    const std::uint32_t u = float_bits(x);
    return {std::uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16)};
}
TCCORE_HD TCCORE_FORCEINLINE float from_bf16(bf16 x) { return bits_float(std::uint32_t(x.bits) << 16); }
#endif

template <class T> struct format;
template <> struct format<f16> {
    TCCORE_HD static TCCORE_FORCEINLINE f16 round(float x) { return to_f16(x); }
    TCCORE_HD static TCCORE_FORCEINLINE float widen(f16 x) { return from_f16(x); }
};
template <> struct format<bf16> {
    TCCORE_HD static TCCORE_FORCEINLINE bf16 round(float x) { return to_bf16(x); }
    TCCORE_HD static TCCORE_FORCEINLINE float widen(bf16 x) { return from_bf16(x); }
};

// ---- compile-time encoders (round-to-nearest-even from double) ---------------
namespace ct {
constexpr double rne(double q) {  // q >= 0
    const double fl = double((long long)q);
    const double frac = q - fl;
    if (frac > 0.5) return fl + 1;
    if (frac < 0.5) return fl;
    return ((long long)fl & 1) ? fl + 1 : fl;
}
constexpr double pow2(int e) {
    double r = 1;
    for (; e > 0; --e) r *= 2;
    for (; e < 0; ++e) r /= 2;
    return r;
}
// Generic binary16-like encoder: mbits mantissa bits, exponent bias, min normal exponent.
constexpr std::uint16_t encode(double x, int mbits, int bias, int ebits) {
    const std::uint16_t sign = x < 0 ? std::uint16_t(1u << (mbits + ebits)) : 0;
    double a = x < 0 ? -x : x;
    if (a == 0) return sign;
    int e = 0;
    double m = a;
    while (m >= 2) { m /= 2; ++e; }
    while (m < 1) { m *= 2; --e; }
    const int emin = 1 - bias;
    if (e < emin) {  // subnormal; rounding up to the min normal yields its encoding
        return std::uint16_t(sign | (unsigned)rne(a / pow2(emin - mbits)));
    }
    double mant = rne((m - 1) * pow2(mbits));
    if (mant == pow2(mbits)) { mant = 0; ++e; }
    return std::uint16_t(sign | (unsigned(e + bias) << mbits) | unsigned(mant));
}
constexpr double decode(std::uint16_t b, int mbits, int bias, int ebits) {
    const bool neg = (b >> (mbits + ebits)) & 1;
    const int ef = (b >> mbits) & ((1 << ebits) - 1);
    const double mant = b & ((1 << mbits) - 1);
    const double v = ef == 0 ? mant * pow2(1 - bias - mbits) : (1 + mant / pow2(mbits)) * pow2(ef - bias);
    return neg ? -v : v;
}
constexpr std::uint16_t f16_bits(double x) { return encode(x, 10, 15, 5); }
constexpr double f16_value(std::uint16_t b) { return decode(b, 10, 15, 5); }
constexpr std::uint16_t bf16_bits(double x) { return encode(x, 7, 127, 8); }
constexpr double bf16_value(std::uint16_t b) { return decode(b, 7, 127, 8); }
}  // namespace ct

}  // namespace tccore
