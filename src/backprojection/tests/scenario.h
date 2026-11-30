// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Back-projection test scenario: straight track, point targets, range-
// compressed data (4x oversampled band-limited response), and a long-double
// reference image with the same linear interpolation.
#pragma once

#include <tcsar/backprojection.h>

#include <cmath>
#include <complex>
#include <vector>

namespace bp_test {

using tcsar::bp::cf;
using tcsar::bp::geometry;
using tcsar::bp::pos3;
using ld = long double;
using cl = std::complex<ld>;
constexpr ld kPi = 3.141592653589793238462643383279502884L;

struct target { double x, y, amp; };

struct scene {
    geometry g;
    std::vector<pos3> plat;
    std::vector<cf> data;  // [pulse][range]
};

// L-band, platform at x = 0, z = 2000 m flying along y; scene around
// x ~ 4.6 km (slant ~5 km). Image: nx x ny pixels of 0.25 m.
inline scene make_scene(unsigned n_pulses, unsigned nx, unsigned ny, const std::vector<target>& ts) {
    scene s;
    geometry& g = s.g;
    g.n_pulses = n_pulses;
    g.wavelength = 0.24;
    g.dr = 0.125;  // 4x oversampled for a ~0.5 m range resolution
    g.nx = nx;
    g.ny = ny;
    g.dx = 0.25;
    g.dy = 0.25;
    g.x0 = 4600.0 - 0.5 * nx * g.dx;
    g.y0 = -0.5 * ny * g.dy;
    g.z_img = 0.0;
    // Range window covering the image from every pulse.
    const double aperture = 120.0;  // m of track
    double rmin = 1e30, rmax = 0;
    for (unsigned p = 0; p < n_pulses; ++p) {
        const double y = -0.5 * aperture + aperture * p / (n_pulses - 1);
        s.plat.push_back({0.0, y, 2000.0});
        for (int cx = 0; cx < 2; ++cx)
            for (int cy = 0; cy < 2; ++cy) {
                const double ex = g.x0 + cx * nx * g.dx, ey = g.y0 + cy * ny * g.dy - y;
                const double R = std::sqrt(ex * ex + ey * ey + 2000.0 * 2000.0);
                rmin = std::min(rmin, R);
                rmax = std::max(rmax, R);
            }
    }
    g.r0 = rmin - 16 * g.dr;
    g.n_range = unsigned((rmax - g.r0) / g.dr) + 32;
    s.data.assign(std::size_t(n_pulses) * g.n_range, cf{0, 0});
    for (unsigned p = 0; p < n_pulses; ++p)
        for (const target& t : ts) {
            const ld ex = s.plat[p].x - t.x, ey = s.plat[p].y - t.y, ez = s.plat[p].z;
            const ld R = std::sqrt(ex * ex + ey * ey + ez * ez);
            const ld kc = (R - g.r0) / g.dr;
            const cl ph = std::polar<ld>(t.amp, -4 * kPi * R / g.wavelength);
            for (int k = int(kc) - 40; k <= int(kc) + 40; ++k) {
                if (k < 0 || k >= int(g.n_range)) continue;
                const ld u = 0.25L * (ld(k) - kc);
                const ld sinc = std::fabs(u) < 1e-12L ? 1 : std::sin(kPi * u) / (kPi * u);
                const cl v = ph * sinc;
                cf& d = s.data[std::size_t(p) * g.n_range + k];
                d.re += float(v.real());
                d.im += float(v.imag());
            }
        }
    return s;
}

// Long-double reference image, rows [y0, y1).
inline std::vector<cl> reference(const scene& s, unsigned y0, unsigned y1) {
    const geometry& g = s.g;
    std::vector<cl> img(std::size_t(y1 - y0) * g.nx);
    for (unsigned iy = y0; iy < y1; ++iy)
        for (unsigned ix = 0; ix < g.nx; ++ix) {
            const ld px = g.x0 + ix * (ld)g.dx, py = g.y0 + iy * (ld)g.dy;
            cl acc = 0;
            for (unsigned p = 0; p < g.n_pulses; ++p) {
                const ld ex = s.plat[p].x - px, ey = s.plat[p].y - py, ez = s.plat[p].z - g.z_img;
                const ld R = std::sqrt(ex * ex + ey * ey + ez * ez);
                const ld k = (R - g.r0) / g.dr, b = std::floor(k);
                const long long i = (long long)b;
                if (i < 0 || i + 1 >= (long long)g.n_range) continue;
                const ld f = k - b;
                const cf a = s.data[std::size_t(p) * g.n_range + i], c = s.data[std::size_t(p) * g.n_range + i + 1];
                const cl v = cl(a.re, a.im) + f * (cl(c.re, c.im) - cl(a.re, a.im));
                acc += v * std::polar<ld>(1, 4 * kPi * R / g.wavelength);
            }
            img[std::size_t(iy - y0) * g.nx + ix] = acc;
        }
    return img;
}

}  // namespace bp_test
