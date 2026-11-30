// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K3 test scenarios: rows of point-target echoes (delayed LFM chirps of
// different amplitudes, 60 dB spread) plus noise, matched-filtered with
// h = conj(reverse(chirp)). Reference: direct convolution in long double.
#pragma once

#include <tcsar/fastconv.h>

#include <cmath>
#include <complex>
#include <random>
#include <vector>

namespace k3_test {

using cf = std::complex<float>;
using cl = std::complex<long double>;
constexpr long double kPi = 3.141592653589793238462643383279502884L;

struct scenario {
    const char* name;
    unsigned rows, nx, taps;
    bool full;  // full convolution vs matched-filter alignment
};

inline std::vector<cf> chirp(unsigned taps) {
    std::vector<cf> c(taps);
    for (unsigned i = 0; i < taps; ++i) {
        const long double t = (long double)i / taps - 0.5L;
        const long double ph = kPi * 0.8L * taps * t * t;  // 80% bandwidth LFM
        c[i] = cf(float(std::cos(ph)), float(std::sin(ph)));
    }
    return c;
}
inline std::vector<cf> matched_filter(unsigned taps) {
    auto c = chirp(taps);
    std::vector<cf> h(taps);
    for (unsigned i = 0; i < taps; ++i) h[i] = std::conj(c[taps - 1 - i]) / float(taps);
    return h;
}
// Returns echoes; targets[row] = sample position of the strongest target.
inline std::vector<cf> echoes(const scenario& s, std::vector<unsigned>& strongest, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> g(0, 1);
    auto c = chirp(s.taps);
    std::vector<cf> x(std::size_t(s.rows) * s.nx);
    strongest.assign(s.rows, 0);
    for (unsigned r = 0; r < s.rows; ++r) {
        for (int k = 0; k < 5; ++k) {
            const unsigned pos = unsigned(u(rng) * (s.nx - s.taps));
            const double amp = k == 0 ? 1.0 : std::pow(10.0, -3.0 * u(rng));  // up to 60 dB below
            const double ph = 2 * double(kPi) * u(rng);
            if (k == 0) strongest[r] = pos;
            for (unsigned i = 0; i < s.taps; ++i) x[std::size_t(r) * s.nx + pos + i] += cf(std::polar(amp, ph)) * c[i];
        }
        for (unsigned i = 0; i < s.nx; ++i) x[std::size_t(r) * s.nx + i] += cf(float(1e-3 * g(rng)), float(1e-3 * g(rng)));
    }
    return x;
}
inline tcsar::fastconv::geometry geometry_of(const scenario& s) {
    if (s.full) return {s.nx, s.nx + s.taps - 1, 0, s.taps};
    return {s.nx, s.nx, int(s.taps) - 1, s.taps};
}
struct result { double rel_l2 = 0; bool peaks_ok = true; };
// Compare y against direct convolution; check each row's peak is at the
// strongest target (matched-filter alignment) or target + taps - 1 (full).
inline result check(const scenario& s, const std::vector<cf>& x, const std::vector<cf>& h, const std::vector<cf>& y,
                    const std::vector<unsigned>& strongest) {
    const auto g = geometry_of(s);
    result res;
    long double e = 0, d = 0;
    for (unsigned r = 0; r < s.rows; ++r) {
        unsigned arg = 0;
        float best = -1;
        for (unsigned n = 0; n < g.ny; ++n) {
            cl acc = 0;
            for (unsigned k = 0; k < s.taps; ++k) {
                const long long i = (long long)n + g.offset - k;
                if (i >= 0 && i < (long long)s.nx) acc += cl(h[k]) * cl(x[std::size_t(r) * s.nx + i]);
            }
            const cf yv = y[std::size_t(r) * g.ny + n];
            e += std::norm(cl(yv) - acc);
            d += std::norm(acc);
            if (std::abs(yv) > best) { best = std::abs(yv); arg = n; }
        }
        const unsigned expect = strongest[r] + (s.full ? s.taps - 1 : 0);
        res.peaks_ok = res.peaks_ok && arg == expect;
    }
    res.rel_l2 = double(std::sqrt(e / d));
    return res;
}

}  // namespace k3_test
