// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Point-target scenario for the RDA azimuth stage, plus an FP64/long-double
// reference of the same algorithm (same interpolation table).
#pragma once

#include <tcsar/rda_azimuth.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

#include "common.h"  // tcfft_test::reference_fft (long double)

namespace rda_test {

using tcsar::rda::cf;
using tcsar::rda::geometry;
using ref_t = tcfft_test::ref_t;
constexpr long double kPi = 3.141592653589793238462643383279502884L;

struct target {
    double az_line;  // closest-approach azimuth line
    double range_px; // closest-approach range (pixels from r_near)
    double amp;
};

// L-band airborne-like geometry with strong migration (~20 px at the band edge).
inline geometry lband(unsigned n_az, unsigned n_rg) {
    geometry g{};
    g.n_az = n_az;
    g.n_rg = n_rg;
    g.prf = 400.0;
    g.velocity = 200.0;
    g.wavelength = 0.24;
    g.r_near = 5000.0;
    g.dr = 1.0;
    g.f_dc = 0.0;
    return g;
}

// Range-compressed data s[az][rg]: hyperbolic range history R(eta), band-
// limited range response (sinc at 0.8 x Nyquist), azimuth extent limited to
// |Doppler| <= 0.4 PRF, phase exp(-j 4 pi R / lambda).
inline std::vector<std::complex<double>> simulate(const geometry& g, const std::vector<target>& ts) {
    std::vector<std::complex<double>> s(std::size_t(g.n_az) * g.n_rg);
    const double pi = 3.14159265358979323846;
    for (const target& t : ts) {
        const double r0 = g.r_near + t.range_px * g.dr;
        const double eta_max = 0.4 * g.prf * g.wavelength * r0 / (2.0 * g.velocity * g.velocity);
        for (unsigned a = 0; a < g.n_az; ++a) {
            const double eta = (double(a) - t.az_line) / g.prf;
            if (std::fabs(eta) > eta_max) continue;
            const double R = std::sqrt(r0 * r0 + g.velocity * g.velocity * eta * eta);
            const double w = 0.5 * (1.0 + std::cos(pi * eta / eta_max));  // azimuth taper
            const std::complex<double> ph = std::polar(1.0, -4.0 * pi * R / g.wavelength);
            const double x = (R - g.r_near) / g.dr;
            const int c = int(std::floor(x));
            for (int r = c - 24; r <= c + 24; ++r) {
                if (r < 0 || r >= int(g.n_rg)) continue;
                const double u = 0.8 * (double(r) - x);
                const double sinc = std::fabs(u) < 1e-12 ? 1.0 : std::sin(pi * u) / (pi * u);
                s[std::size_t(a) * g.n_rg + r] += t.amp * w * 0.8 * sinc * ph;
            }
        }
    }
    return s;
}

// Forward azimuth FFT (long double) -> rd[rg][doppler] as float (the kernel input).
inline std::vector<cf> to_range_doppler(const geometry& g, const std::vector<std::complex<double>>& s) {
    std::vector<cf> rd(std::size_t(g.n_rg) * g.n_az);
    std::vector<ref_t> col(g.n_az);
    for (unsigned r = 0; r < g.n_rg; ++r) {
        for (unsigned a = 0; a < g.n_az; ++a) col[a] = ref_t(s[std::size_t(a) * g.n_rg + r]);
        tcfft_test::reference_fft(col, true);
        for (unsigned a = 0; a < g.n_az; ++a)
            rd[std::size_t(r) * g.n_az + a] = cf{float(col[a].real()), float(col[a].imag())};
    }
    return rd;
}

// Reference azimuth stage in long double, rows [r_begin, r_end).
inline std::vector<ref_t> reference(const geometry& g, const std::vector<cf>& rd, const float* table, unsigned r_begin,
                                    unsigned r_end) {
    using namespace tcsar::rda;
    const unsigned N = g.n_az;
    std::vector<ref_t> out(std::size_t(r_end - r_begin) * N), row(N);
    for (unsigned r = r_begin; r < r_end; ++r) {
        for (unsigned i = 0; i < N; ++i) {
            // Independent long-double geometry (checks params()).
            const long double base_f = (long double)i * g.prf / N;
            const long double f = base_f + std::floor((g.f_dc - base_f) / g.prf + 0.5L) * g.prf;
            const long double lf = g.wavelength * f / (2.0L * g.velocity);
            const long double D = std::sqrt(1.0L - lf * lf);
            const long double R0 = g.r_near + (long double)r * g.dr;
            const long double shift = R0 * (1.0L / D - 1.0L) / g.dr;
            const long double phase = 4.0L * kPi * R0 * (D - 1.0L) / g.wavelength;
            const double pos = double(r) + double(shift), base = std::floor(pos);
            const unsigned q = unsigned((pos - base) * double(kQ) + 0.5);
            const long long k0 = (long long)base - (long long)(kTaps / 2 - 1);
            ref_t acc = 0;
            for (unsigned k = 0; k < kTaps; ++k) {
                const long long rr = k0 + (long long)k;
                if (rr < 0 || rr >= (long long)g.n_rg) continue;
                const cf v = rd[std::size_t(rr) * N + i];
                acc += (long double)table[q * kTaps + k] * ref_t(v.re, v.im);
            }
            row[i] = acc * ref_t(std::cos(phase), std::sin(phase)) / (long double)N;
        }
        tcfft_test::reference_fft(row, false);
        std::copy(row.begin(), row.end(), out.begin() + std::size_t(r - r_begin) * N);
    }
    return out;
}

}  // namespace rda_test
