// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tccore/complex.h: minimal complex type and accurate twiddle generation.
#pragma once

#include "config.h"

#if !defined(TCCORE_DEVICE_PASS)
#include <cmath>
#endif

namespace tccore {

// Layout-compatible with float2 / double2 / cuComplex / hipComplex.
template <class T>
struct alignas(2 * sizeof(T)) complex {
    T re, im;
};

template <class T>
TCCORE_HD TCCORE_FORCEINLINE complex<T> operator+(complex<T> a, complex<T> b) {
    return {a.re + b.re, a.im + b.im};
}
template <class T>
TCCORE_HD TCCORE_FORCEINLINE complex<T> operator-(complex<T> a, complex<T> b) {
    return {a.re - b.re, a.im - b.im};
}
template <class T>
TCCORE_HD TCCORE_FORCEINLINE complex<T> operator*(complex<T> a, complex<T> b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
// Multiply by -i (forward) or +i (inverse) without rounding.
template <class T>
TCCORE_HD TCCORE_FORCEINLINE complex<T> mul_neg_i(complex<T> a) { return {a.im, -a.re}; }
template <class T>
TCCORE_HD TCCORE_FORCEINLINE complex<T> mul_pos_i(complex<T> a) { return {-a.im, a.re}; }

// (cos(pi*x), sin(pi*x)) to within ~1 ulp. Callers pass exactly representable
// x (ratios with power-of-two denominators), so the angle carries no
// argument-rounding error. Never uses fast-math intrinsics such as __sincosf,
// whose error would leak into every accuracy guarantee.
TCCORE_HD TCCORE_FORCEINLINE complex<float> cis_pi(float x) {
#if defined(TCCORE_DEVICE_PASS)
    float s, c;
    sincospif(x, &s, &c);
    return {c, s};
#else
    const long double a = 3.141592653589793238462643383279502884L * x;
    return {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
#endif
}
TCCORE_HD TCCORE_FORCEINLINE complex<double> cis_pi(double x) {
#if defined(TCCORE_DEVICE_PASS)
    double s, c;
    sincospi(x, &s, &c);
    return {c, s};
#else
    const long double a = 3.141592653589793238462643383279502884L * x;
    return {static_cast<double>(std::cos(a)), static_cast<double>(std::sin(a))};
#endif
}

}  // namespace tccore
