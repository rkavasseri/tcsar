// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcfft/detail/stockham.h: one Stockham autosort stage, split into a read
// phase (shared -> registers, twiddle, radix-R DFT) and a write phase
// (registers -> shared). A barrier separates them, so a single shared
// buffer per FFT suffices. The same functions run on device and in the host
// emulator, so host tests exercise the exact device arithmetic.
//
// Stage with span Ns (1, R0, R0*R1, ...) and radix R, butterfly j in [0, N/R):
//   k      = j mod Ns
//   v[r]   = x[j + r*N/R] * w^(k*r),   w = exp(sign * 2*pi*i / (Ns*R))
//   y      = DFT_R(v)
//   out[(j/Ns)*Ns*R + k + r*Ns] = y[r]
// Output after the last stage is in natural order.
#pragma once

#include <tccore/complex.h>

namespace tcfft::detail {

using tccore::complex;

template <bool Forward, class T>
TCCORE_HD TCCORE_FORCEINLINE void dft2(complex<T>* v) {
    const complex<T> a = v[0], b = v[1];
    v[0] = a + b;
    v[1] = a - b;
}

template <bool Forward, class T>
TCCORE_HD TCCORE_FORCEINLINE void dft4(complex<T>* v) {
    const complex<T> a0 = v[0] + v[2], a1 = v[0] - v[2];
    const complex<T> a2 = v[1] + v[3];
    const complex<T> d = v[1] - v[3];
    const complex<T> a3 = Forward ? tccore::mul_neg_i(d) : tccore::mul_pos_i(d);
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
}

// Each thread owns E = N / Threads elements, i.e. E/R butterflies per stage.
// Butterfly j = local + b*Threads: consecutive lanes read consecutive words.
template <unsigned N, unsigned R, unsigned Threads, bool Forward, class T, unsigned E>
TCCORE_HD TCCORE_FORCEINLINE void stage_read(const complex<T>* s, unsigned local, unsigned ns,
                                             complex<T> (&reg)[E]) {
    static_assert(E % R == 0, "elements per thread must be a multiple of the radix");
    constexpr unsigned B = E / R;
    constexpr unsigned stride = N / R;
    // sign * 2 / (Ns*R): exact because Ns*R is a power of two.
    const T scale = static_cast<T>(Forward ? -2.0 : 2.0) / static_cast<T>(ns * R);
#pragma unroll
    for (unsigned b = 0; b < B; ++b) {
        const unsigned j = local + b * Threads;
        const unsigned k = j & (ns - 1);
        complex<T>* v = reg + b * R;
        v[0] = s[j];
#pragma unroll
        for (unsigned r = 1; r < R; ++r) {
            const complex<T> x = s[j + r * stride];
            // k*r < Ns*R, so the angle numerator is an exact integer.
#if defined(TCCORE_DEVICE_PASS)
            v[r] = k ? x * tccore::cis_pi(scale * static_cast<T>(k * r)) : x;
#else
            // Host: always multiply. cis_pi(0) = (1, 0) exactly, so the result is
            // the same up to the sign of a zero. The select above gave wrong
            // N = 16 FP32 results under Ubuntu's GCC 15.2 at -O3 on x86-64, only
            // with SLP vectorization on (clang, -O2, UBSan and upstream GCC 15.2
            // were correct); treated as a compiler bug.
            v[r] = x * tccore::cis_pi(scale * static_cast<T>(k * r));
#endif
        }
        if constexpr (R == 2) dft2<Forward>(v);
        else dft4<Forward>(v);
    }
}

template <unsigned N, unsigned R, unsigned Threads, class T, unsigned E>
TCCORE_HD TCCORE_FORCEINLINE void stage_write(complex<T>* s, unsigned local, unsigned ns,
                                              const complex<T> (&reg)[E]) {
    constexpr unsigned B = E / R;
#pragma unroll
    for (unsigned b = 0; b < B; ++b) {
        const unsigned j = local + b * Threads;
        const unsigned k = j & (ns - 1);
        const unsigned base = (j / ns) * ns * R + k;
#pragma unroll
        for (unsigned r = 0; r < R; ++r) s[base + r * ns] = reg[b * R + r];
    }
}

}  // namespace tcfft::detail
