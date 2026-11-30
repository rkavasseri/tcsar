// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Host test of K8 back-projection: naive (FP64) and tiled (FP32 differential)
// paths vs a long-double reference; point-target focus check.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "scenario.h"

using namespace bp_test;
static int failures = 0, total = 0;

static void check(const char* name, const std::vector<cf>& img, const std::vector<cl>& ref, const scene& s,
                  const std::vector<target>& ts, double l2_bound) {
    long double num = 0, den = 0;
    for (std::size_t k = 0; k < img.size(); ++k) {
        num += std::norm(cl(img[k].re, img[k].im) - ref[k]);
        den += std::norm(ref[k]);
    }
    const double rel = double(std::sqrt(num / den));
    bool pass = rel <= l2_bound;
    std::string foc;
    for (const target& t : ts) {
        const int cx = int(std::lround((t.x - s.g.x0) / s.g.dx)), cy = int(std::lround((t.y - s.g.y0) / s.g.dy));
        double best = -1;
        int bx = 0, by = 0;
        for (int y = cy - 6; y <= cy + 6; ++y)
            for (int x = cx - 6; x <= cx + 6; ++x) {
                const cf v = img[std::size_t(y) * s.g.nx + x];
                const double m = double(v.re) * v.re + double(v.im) * v.im;
                if (m > best) { best = m; bx = x; by = y; }
            }
        const bool ok = std::abs(bx - cx) <= 1 && std::abs(by - cy) <= 1;
        pass = pass && ok;
        char b[64];
        std::snprintf(b, sizeof b, " [%d,%d]%s|%.3g", bx, by, ok ? "" : "!", std::sqrt(best));
        foc += b;
    }
    ++total;
    if (!pass) ++failures;
    std::printf("%s %-28s rel_l2=%.2e (<= %.1e) peaks%s\n", pass ? "ok  " : "FAIL", name, rel, l2_bound, foc.c_str());
}

int main() {
    const unsigned nx = 96, ny = 96, np = 512;
    // Targets on pixel centres (x0 + i dx); 20 dB amplitude spread.
    const double x0 = 4600.0 - 0.5 * nx * 0.25, y0 = -0.5 * ny * 0.25;
    const std::vector<target> ts = {{x0 + 20 * 0.25, y0 + 20 * 0.25, 1.0}, {x0 + 48 * 0.25, y0 + 48 * 0.25, 0.3},
                                    {x0 + 75 * 0.25, y0 + 30 * 0.25, 0.1}, {x0 + 30 * 0.25, y0 + 70 * 0.25, 0.5},
                                    {x0 + 70 * 0.25, y0 + 76 * 0.25, 0.2}};
    const scene s = make_scene(np, nx, ny, ts);
    std::printf("scene: %u pulses, %u range samples, image %ux%u, window half %d samples\n", np, s.g.n_range, nx, ny,
                tcsar::bp::window_half(s.g));
    const auto ref = reference(s, 0, ny);
    std::vector<cf> naive(std::size_t(nx) * ny), tiled(naive.size());
    for (unsigned iy = 0; iy < ny; ++iy)
        for (unsigned ix = 0; ix < nx; ++ix)
            naive[std::size_t(iy) * nx + ix] = tcsar::bp::naive_pixel(s.data.data(), s.plat.data(), s.g, ix, iy);
    tcsar::bp::tiled_host(s.data.data(), s.plat.data(), s.g, tiled.data());
    // Bounds (u = 2^-24): naive - FP32 interpolation/accumulation, ~u sqrt(np)
    // with margin (2e-6). Tiled - additionally the FP32 interpolation position
    // inside the tile window (|k| <= 2 half samples) carries ~u * 2 half samples of
    // error, so 4 u half (half = window half width in samples).
    const double u = 5.9604644775390625e-8, half = tcsar::bp::window_half(s.g);
    check("naive (fp64 geometry)", naive, ref, s, ts, 2e-6);
    check("tiled (fp32 differential)", tiled, ref, s, ts, 4 * u * half);
    std::printf("%d / %d passed\n", total - failures, total);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
