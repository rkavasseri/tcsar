// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4.1 checks shared by the host and device tests: the FP32 butterfly image
// vs the direct FP64 sum, against the K4.0 FP64 butterfly's own error.
// Exit criterion (K4_DESIGN.md): K4.1 error <= 2x the K4.0 error.
#pragma once

#include <tcsar/butterfly.h>

#include "k4_scene.h"

#include <cstdio>
#include <string>

namespace k4_test {
using namespace tcsar::k4;

struct config { unsigned dL, q; };
inline const std::vector<config>& configs() {
    static const std::vector<config> c = {{0, 4}, {1, 5}, {1, 6}};  // -65 dB / -60 dB / -77 dB
    return c;
}

inline geom to_geom(const problem& P) {
    return {P.nx, P.ny, P.x0, P.y0, P.dx, P.dy, P.np, P.nk, P.s0, P.ds, P.k0, P.dk, P.xp, P.h};
}
inline std::vector<cf> to_cf(const std::vector<cd>& v) {
    std::vector<cf> o(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) o[i] = {float(v[i].real()), float(v[i].imag())};
    return o;
}
template <class V>
inline double rel_l2(const V& img, const std::vector<cd>& ref) {
    long double num = 0, den = 0;
    for (std::size_t k = 0; k < ref.size(); ++k) {
        num += std::norm(cd(img[k].re, img[k].im) - ref[k]);
        den += std::norm(ref[k]);
    }
    return double(std::sqrt(num / den));
}
inline double rel_l2_cd(const std::vector<cd>& u, const std::vector<cd>& ref) {
    long double num = 0, den = 0;
    for (std::size_t k = 0; k < ref.size(); ++k) {
        num += std::norm(u[k] - ref[k]);
        den += std::norm(ref[k]);
    }
    return double(std::sqrt(num / den));
}
inline std::vector<cd> direct_all(const problem& P) {
    std::vector<cd> ref(std::size_t(P.nx) * P.ny);
    for (unsigned j = 0; j < P.ny; ++j)
        for (unsigned i = 0; i < P.nx; ++i) ref[std::size_t(j) * P.nx + i] = direct_pixel(P, i, j);
    return ref;
}
inline int focused(const std::vector<cf>& img, const problem& P, const std::vector<target>& ts) {
    int ok = 0;
    for (const target& t : ts) {
        const int ci = int(std::lround((t.X - P.x0) / P.dx)), cj = int(std::lround((t.Y - P.y0) / P.dy));
        double best = -1;
        int bi = 0, bj = 0;
        for (int j = std::max(0, cj - 4); j <= std::min(int(P.ny) - 1, cj + 4); ++j)
            for (int i = std::max(0, ci - 4); i <= std::min(int(P.nx) - 1, ci + 4); ++i) {
                const cf v = img[std::size_t(j) * P.nx + i];
                const double m = double(v.re) * v.re + double(v.im) * v.im;
                if (m > best) { best = m; bi = i; bj = j; }
            }
        ok += std::abs(bi - ci) <= 1 && std::abs(bj - cj) <= 1;
    }
    return ok;
}

struct tally {
    int total = 0, failures = 0;
    // img: K4.1 result; ref_err: K4.0 error for the same (L, q).
    // arith: K4.1 vs the K4.0 image (FP32 arithmetic error alone), reported only.
    void check(const char* what, unsigned n, unsigned L, unsigned q, const std::vector<cf>& img, const std::vector<cd>& ref,
               double ref_err, const std::vector<cd>& ref_bf, const problem& P, const std::vector<target>& ts) {
        const double e = rel_l2(img, ref), arith = rel_l2(img, ref_bf);
        const int foc = focused(img, P, ts);
        const bool pass = e <= 2.0 * ref_err && foc == int(ts.size());
        ++total;
        failures += !pass;
        std::printf("%s k4 %-13s n=%-4u L=%-2u q=%u r=%-2u rel_l2=%.2e (k4.0 %.2e, ratio %.2f <= 2) %.1f dB arith %.1e focus %d/%zu\n",
                    pass ? "ok  " : "FAIL", what, n, L, q, q * q, e, ref_err, e / ref_err, 20 * std::log10(e), arith, foc, ts.size());
        std::fflush(stdout);
    }
};

}  // namespace k4_test
