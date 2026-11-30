// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcsar/rda_azimuth.h: fused Range-Doppler Algorithm azimuth stage.
//
// Input: range-compressed data already transformed along azimuth (the
// range-Doppler domain), laid out rd[range][doppler] (n_rg rows of n_az).
// One kernel then does, per range bin r:
//   RCMC      gather rd at range r + dR(f, r) (8-tap windowed-sinc interp.)
//   filter    multiply by exp(j 4 pi R0(r) (D(f) - 1) / lambda) / n_az
//   IFFT      tcfft device-callable inverse FFT along Doppler
//   store     out[range][azimuth]
// D(f) = sqrt(1 - (lambda f / 2V)^2), dR = R0 (1/D - 1) / dr pixels.
//
// The vendor pipeline on AMD needs an RCMC/multiply kernel plus a separate
// hipFFT/rocFFT inverse transform: two full passes over HBM. This kernel
// makes one. The forward azimuth FFT (with the transposed [range][doppler]
// output) stays a vendor call: a standalone FFT is memory-bound either way.
//
// Doppler/migration/phase are evaluated in FP64 per sample (the filter phase
// reaches ~1e4 rad) and reduced mod 2 before an FP32 cis.
// v1 limits: n_az = tcfft size (<= 4096), zero Doppler-centroid ambiguity
// handling beyond one PRF wrap, 8-tap interpolation.
#pragma once

#include <tcfft/tcfft.h>

#include <cstddef>

#include <cmath>

namespace tcsar::rda {

using tcfft::complex;
using cf = complex<float>;

struct geometry {
    unsigned n_az, n_rg;  // azimuth lines (FFT size), range bins
    double prf;           // pulse repetition frequency [Hz]
    double velocity;      // effective platform velocity [m/s]
    double wavelength;    // carrier wavelength [m]
    double r_near;        // slant range of range bin 0 [m]
    double dr;            // slant-range pixel spacing [m]
    double f_dc;          // Doppler centroid [Hz]
};

// RCMC interpolator: 8 taps, Q fractional positions (+1 so frac = 1 exists).
constexpr unsigned kTaps = 8, kQ = 64;
constexpr unsigned table_size = (kQ + 1) * kTaps;

TCCORE_HD inline double sqrt_d(double x) {
#if defined(TCCORE_DEVICE_PASS)
    return sqrt(x);
#else
    return std::sqrt(x);
#endif
}
TCCORE_HD inline double floor_d(double x) {
#if defined(TCCORE_DEVICE_PASS)
    return floor(x);
#else
    return std::floor(x);
#endif
}

// Doppler frequency of FFT bin i, unwrapped into [f_dc - prf/2, f_dc + prf/2).
TCCORE_HD inline double doppler(const geometry& g, unsigned i) {
    const double base = double(i) * g.prf / double(g.n_az);
    return base + floor_d((g.f_dc - base) / g.prf + 0.5) * g.prf;
}

struct bin_params {
    double shift_px;  // RCMC source offset in range pixels (>= 0)
    float phase_pi;   // filter phase / pi, reduced to [-1, 1)
};

// Per-Doppler-bin coefficients, computed once per geometry (like K3's filter
// spectrum): D(f) depends only on the bin, so the per-sample work is one FP64
// multiply for the migration and one FP64 multiply-add for the phase.
//   shift_px(r)  = R0(r) * shift_per_m          R0(r) = r_near + r dr
//   phase/pi(r)  = ph0 + r * ph_per_bin  (mod 2)
struct doppler_coef {
    double shift_per_m;  // (1/D - 1) / dr  (FP64: an FP32 shift flips 1/64-px interpolation bins)
    double ph0;          // 4 r_near (D - 1) / lambda
    double ph_per_bin;   // 4 dr (D - 1) / lambda
};

TCCORE_HD inline doppler_coef coef(const geometry& g, unsigned i) {
    const double f = doppler(g, i);
    const double x = (g.wavelength * f / (2.0 * g.velocity)) * (g.wavelength * f / (2.0 * g.velocity));
    const double d = sqrt_d(1.0 - x);
    const double dm1 = -x / (1.0 + d);  // D - 1, without cancellation
    return {(1.0 / d - 1.0) / g.dr, 4.0 * g.r_near * dm1 / g.wavelength, 4.0 * g.dr * dm1 / g.wavelength};
}

TCCORE_HD inline bin_params params(const geometry& g, const doppler_coef& c, unsigned r) {
    const double r0 = g.r_near + double(r) * g.dr;
    double ph = c.ph0 + double(r) * c.ph_per_bin;
    ph -= 2.0 * floor_d(ph * 0.5 + 0.5);
    return {r0 * c.shift_per_m, float(ph)};
}

// Direct evaluation (no table), used by host reference helpers.
TCCORE_HD inline bin_params params(const geometry& g, unsigned r, unsigned i) { return params(g, coef(g, i), r); }

// Interpolated range-Doppler sample at fractional range position r + shift.
TCCORE_HD inline cf rcmc_sample(const cf* rd, const geometry& g, const float* table, unsigned r, unsigned i,
                                double shift_px) {
    const double pos = double(r) + shift_px;
    const double base = floor_d(pos);
    const unsigned q = unsigned((pos - base) * double(kQ) + 0.5);  // 0..kQ
    const long long k0 = (long long)base - (long long)(kTaps / 2 - 1);
    const float* w = table + q * kTaps;
    cf acc = {0.0f, 0.0f};
    for (unsigned k = 0; k < kTaps; ++k) {
        const long long rr = k0 + (long long)k;
        if (rr < 0 || rr >= (long long)g.n_rg) continue;
        const cf v = rd[std::size_t(rr) * g.n_az + i];
        acc = {acc.re + w[k] * v.re, acc.im + w[k] * v.im};
    }
    return acc;
}

// Per-bin coefficients for all n_az Doppler bins.
inline void make_coefs(const geometry& g, doppler_coef* out) {
    for (unsigned i = 0; i < g.n_az; ++i) out[i] = coef(g, i);
}

// Hann-windowed sinc, normalized so each fractional position sums to 1.
// table[q * 8 + k] weights sample (floor(pos) - 3 + k) for frac = q / Q.
inline void make_table(float* table) {
    const double pi = 3.14159265358979323846;
    for (unsigned q = 0; q <= kQ; ++q) {
        const double frac = double(q) / kQ;
        double w[kTaps], s = 0;
        for (unsigned k = 0; k < kTaps; ++k) {
            const double t = double(k) - double(kTaps / 2 - 1) - frac;  // sample offset from pos
            const double sinc = std::fabs(t) < 1e-12 ? 1.0 : std::sin(pi * t) / (pi * t);
            const double win = 0.5 * (1.0 + std::cos(pi * t / (kTaps / 2.0)));
            w[k] = sinc * (std::fabs(t) < kTaps / 2.0 ? win : 0.0);
            s += w[k];
        }
        for (unsigned k = 0; k < kTaps; ++k) table[q * kTaps + k] = float(w[k] / s);
    }
}

#if defined(TCCORE_GPU)
// One block per Inv::ffts_per_block range bins. Inv: tcfft inverse Block of
// size n_az. rd/out: [n_rg][n_az]. table: device copy of make_table();
// coefs: device copy of make_coefs() (n_az entries).
template <class Inv>
__global__ void __launch_bounds__(Inv::block_threads)
azimuth_kernel(const cf* __restrict__ rd, cf* __restrict__ out, geometry g, const float* __restrict__ table,
               const doppler_coef* __restrict__ coefs) {
    static_assert(!Inv::is_forward, "azimuth_kernel needs an inverse tcfft Block");
    extern __shared__ __attribute__((aligned(32))) unsigned char lds[];
    constexpr unsigned N = Inv::size, F = Inv::ffts_per_block, T = Inv::block_threads;
    const unsigned r0 = blockIdx.x * F;
    const float scale = 1.0f / float(N);
    for (unsigned e = threadIdx.x; e < F * N; e += T) {
        const unsigned f = e / N, i = e % N, r = r0 + f;
        cf v = {0.0f, 0.0f};
        if (r < g.n_rg) {
            const bin_params bp = params(g, coefs[i], r);
            const cf s = rcmc_sample(rd, g, table, r, i, bp.shift_px);
            const cf h = tccore::cis_pi(bp.phase_pi);
            v = {(s.re * h.re - s.im * h.im) * scale, (s.re * h.im + s.im * h.re) * scale};
        }
        Inv::set(lds, f, i, v);
    }
    __syncthreads();
    Inv::execute(lds);
    for (unsigned e = threadIdx.x; e < F * N; e += T) {
        const unsigned f = e / N, i = e % N, r = r0 + f;
        if (r < g.n_rg) out[std::size_t(r) * N + i] = Inv::get(lds, f, i);
    }
}
#endif

}  // namespace tcsar::rda
