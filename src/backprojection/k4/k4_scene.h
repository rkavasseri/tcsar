// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4 test scene shared by the K4.0 study and the K4.1 tests/bench: the K8
// geometry (L-band, ~5 km slant range, straight track) as a synthetic
// frequency-domain problem f(p, k) with point targets.
#pragma once

#include "butterfly_ref.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tcsar::k4 {

struct target { double X, Y, amp; };

// Platform at x = 0, h = 2000 m, flying along y; scene around X = 4600 m;
// n^2 pixels, n pulses, n wavenumbers, sampled so the scene is unaliased:
// along-track spacing <= lambda R / (2 D), k spacing <= 2 pi / D_range.
inline problem make_problem(unsigned n, const std::vector<target>& ts) {
    problem P;
    P.nx = P.ny = n;
    P.dx = P.dy = 0.25;
    P.x0 = 4600.0 - 0.5 * n * P.dx;
    P.y0 = -0.5 * n * P.dy;
    P.xp = 0.0;
    P.h = 2000.0;
    P.np = n;
    P.nk = n;
    const double lambda = 0.24, R = 5000.0, D = n * P.dx * 1.5;
    P.ds = std::min(4.0, lambda * R / (2.0 * D));
    P.s0 = -0.5 * (n - 1) * P.ds;
    P.k0 = 4.0 * M_PI / lambda;
    const double band = 4.0 * M_PI * 300e6 / 3e8;  // 300 MHz
    P.dk = std::min(band / n, 2.0 * M_PI / D);
    P.k0 -= 0.5 * n * P.dk;
    P.f.assign(std::size_t(P.np) * P.nk, cd(0));
    for (unsigned p = 0; p < P.np; ++p)
        for (unsigned m = 0; m < P.nk; ++m) {
            const double s = P.s0 + p * P.ds, k = P.k0 + m * P.dk;
            for (const target& t : ts) P.f[std::size_t(p) * P.nk + m] += t.amp * cis(-phase(P, t.X, t.Y, s, k));
        }
    return P;
}

// Three targets at fixed fractions of the image.
inline std::vector<target> default_targets(unsigned n) {
    const double x0 = 4600.0 - 0.5 * n * 0.25, y0 = -0.5 * n * 0.25;
    return {{x0 + 0.3 * n * 0.25, y0 + 0.3 * n * 0.25, 1.0},
            {x0 + 0.6 * n * 0.25, y0 + 0.5 * n * 0.25, 0.3},
            {x0 + 0.5 * n * 0.25, y0 + 0.8 * n * 0.25, 0.1}};
}

}  // namespace tcsar::k4
