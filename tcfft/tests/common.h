// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Shared test utilities: independent long-double reference FFT, input
// generators, and error statistics against that reference.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace tcfft_test {

using ref_t = std::complex<long double>;
constexpr long double kPi = 3.141592653589793238462643383279502884L;

// Recursive radix-2 decimation-in-time, twiddles from long-double sin/cos.
// Deliberately unrelated to the library's Stockham formulation.
inline void reference_fft(std::vector<ref_t>& a, bool forward) {
    const std::size_t n = a.size();
    if (n == 1) return;
    std::vector<ref_t> even(n / 2), odd(n / 2);
    for (std::size_t i = 0; i < n / 2; ++i) { even[i] = a[2 * i]; odd[i] = a[2 * i + 1]; }
    reference_fft(even, forward);
    reference_fft(odd, forward);
    const long double sign = forward ? -1.0L : 1.0L;
    for (std::size_t k = 0; k < n / 2; ++k) {
        const long double ang = sign * 2.0L * kPi * static_cast<long double>(k) / static_cast<long double>(n);
        const ref_t t = ref_t(std::cos(ang), std::sin(ang)) * odd[k];
        a[k] = even[k] + t;
        a[k + n / 2] = even[k] - t;
    }
}

inline std::vector<ref_t> naive_dft(const std::vector<ref_t>& x, bool forward) {
    const std::size_t n = x.size();
    std::vector<ref_t> y(n);
    const long double sign = forward ? -1.0L : 1.0L;
    for (std::size_t k = 0; k < n; ++k) {
        ref_t acc = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const long double ang = sign * 2.0L * kPi * static_cast<long double>((j * k) % n) / n;
            acc += x[j] * ref_t(std::cos(ang), std::sin(ang));
        }
        y[k] = acc;
    }
    return y;
}

enum class input_kind { random_unit, log_uniform_120db, tone, impulse, chirp };

inline const char* name(input_kind k) {
    switch (k) {
        case input_kind::random_unit: return "random";
        case input_kind::log_uniform_120db: return "logmag120dB";
        case input_kind::tone: return "tone";
        case input_kind::impulse: return "impulse";
        case input_kind::chirp: return "chirp";
    }
    return "?";
}

// Inputs are generated in long double and rounded once to T, so the
// reference transforms exactly the values the library sees.
template <class T>
std::vector<std::complex<T>> make_input(input_kind kind, std::size_t n, std::size_t batch, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::complex<T>> x(n * batch);
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t tone_bin = 1 + (seed + 7 * b) % (n - 1);
        for (std::size_t i = 0; i < n; ++i) {
            long double mag = 1, ph = 0;
            switch (kind) {
                case input_kind::random_unit: mag = u(rng); ph = 2 * kPi * u(rng); break;
                case input_kind::log_uniform_120db: mag = std::pow(10.0L, -6.0L * u(rng)); ph = 2 * kPi * u(rng); break;
                case input_kind::tone: ph = 2 * kPi * static_cast<long double>((tone_bin * i) % n) / n + 0.3L; break;
                case input_kind::impulse: mag = (i == b % n) ? 1 : 0; break;
                case input_kind::chirp: {
                    const long double t = static_cast<long double>(i) / n - 0.5L;
                    ph = kPi * 0.4L * n * t * t;  // ~40% bandwidth LFM
                    break;
                }
            }
            x[b * n + i] = {static_cast<T>(mag * std::cos(ph)), static_cast<T>(mag * std::sin(ph))};
        }
    }
    return x;
}

struct stats {
    double rel_l2 = 0;       // ||y - ref||_2 / ||ref||_2
    double rel_max = 0;      // max|y - ref| / max|ref|
    double phase_max = 0;    // rad, over bins with |ref| >= 1e-3 * max|ref|
    double phase_rms = 0;    // rad, same bins
    void merge(const stats& o) {
        rel_l2 = std::max(rel_l2, o.rel_l2);
        rel_max = std::max(rel_max, o.rel_max);
        phase_max = std::max(phase_max, o.phase_max);
        phase_rms = std::max(phase_rms, o.phase_rms);
    }
};

// Compare one batch of results (any complex-layout T) against the reference.
template <class T>
stats compare(const std::vector<std::complex<T>>& in, const std::vector<std::complex<T>>& out, std::size_t n,
              std::size_t batch, bool forward) {
    stats total;
    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<ref_t> ref(n);
        for (std::size_t i = 0; i < n; ++i) ref[i] = ref_t(in[b * n + i].real(), in[b * n + i].imag());
        reference_fft(ref, forward);
        long double err2 = 0, ref2 = 0, errmax = 0, refmax = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const ref_t y(out[b * n + i].real(), out[b * n + i].imag());
            err2 += std::norm(y - ref[i]);
            ref2 += std::norm(ref[i]);
            errmax = std::max(errmax, std::abs(y - ref[i]));
            refmax = std::max(refmax, std::abs(ref[i]));
        }
        long double pmax = 0, psum = 0;
        std::size_t pcount = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(ref[i]) < 1e-3L * refmax) continue;
            const ref_t y(out[b * n + i].real(), out[b * n + i].imag());
            const long double p = std::abs(std::arg(y / ref[i]));
            pmax = std::max(pmax, p);
            psum += p * p;
            ++pcount;
        }
        stats s;
        s.rel_l2 = static_cast<double>(std::sqrt(err2 / ref2));
        s.rel_max = static_cast<double>(errmax / refmax);
        s.phase_max = static_cast<double>(pmax);
        s.phase_rms = pcount ? static_cast<double>(std::sqrt(psum / pcount)) : 0.0;
        total.merge(s);
    }
    return total;
}

// F1 accuracy guarantee (normwise, vs the FP64-or-better reference):
//   rel_l2  <= 0.5 * eps * log2(N)
//   rel_max <= 1.0 * eps * log2(N)
// Standard FFT error analysis gives O(eps * log2 N) normwise error for
// accurately computed twiddles; the constants are calibrated with margin
// over measured worst cases across all input families (see ACCURACY.md).
template <class T>
bool within_guarantee(const stats& s, std::size_t n) {
    const double eps = std::numeric_limits<T>::epsilon();
    const double lg = std::log2(static_cast<double>(n));
    return s.rel_l2 <= 0.5 * eps * lg && s.rel_max <= 1.0 * eps * lg;
}

}  // namespace tcfft_test
