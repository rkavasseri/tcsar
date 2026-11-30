// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Device test of K8 back-projection (CUDA or HIP): naive and tiled kernels vs
// the long-double reference; point-target focus check.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "scenario.h"

#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#else
#define RT(x) cuda##x
#endif
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)

using namespace bp_test;
namespace bp = tcsar::bp;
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
        char b[48];
        std::snprintf(b, sizeof b, " [%d,%d]%s", bx, by, ok ? "" : "!");
        foc += b;
    }
    ++total;
    if (!pass) ++failures;
    std::printf("%s backprojection %-26s rel_l2=%.2e (<= %.1e) peaks%s\n", pass ? "ok  " : "FAIL", name, rel, l2_bound,
                foc.c_str());
}

int main() {
    const unsigned nx = 96, ny = 96, np = 512;
    const double x0 = 4600.0 - 0.5 * nx * 0.25, y0 = -0.5 * ny * 0.25;
    const std::vector<target> ts = {{x0 + 20 * 0.25, y0 + 20 * 0.25, 1.0}, {x0 + 48 * 0.25, y0 + 48 * 0.25, 0.3},
                                    {x0 + 75 * 0.25, y0 + 30 * 0.25, 0.1}, {x0 + 30 * 0.25, y0 + 70 * 0.25, 0.5},
                                    {x0 + 70 * 0.25, y0 + 76 * 0.25, 0.2}};
    const scene s = make_scene(np, nx, ny, ts);
    const auto ref = reference(s, 0, ny);
    cf *dd, *di;
    bp::pos3* dp;
    CK(RT(Malloc)(&dd, s.data.size() * sizeof(cf)));
    CK(RT(Malloc)(&dp, s.plat.size() * sizeof(bp::pos3)));
    CK(RT(Malloc)(&di, std::size_t(nx) * ny * sizeof(cf)));
    CK(RT(Memcpy)(dd, s.data.data(), s.data.size() * sizeof(cf), RT(MemcpyHostToDevice)));
    CK(RT(Memcpy)(dp, s.plat.data(), s.plat.size() * sizeof(bp::pos3), RT(MemcpyHostToDevice)));
    std::vector<cf> img(std::size_t(nx) * ny);
    const double u = 5.9604644775390625e-8, half = bp::window_half(s.g);

    bp::bp_naive_kernel<<<dim3((nx + 15) / 16, (ny + 15) / 16), dim3(16, 16)>>>(dd, dp, s.g, di);
    CK(RT(GetLastError)());
    CK(RT(DeviceSynchronize)());
    CK(RT(Memcpy)(img.data(), di, img.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
    check("naive (fp64 geometry)", img, ref, s, ts, 2e-6);

    constexpr unsigned C = 32;
    const std::size_t lds = bp::lds_bytes_tiled<C>(s.g);
    bp::bp_tiled_kernel<C><<<dim3((nx + 15) / 16, (ny + 15) / 16), bp::kTile * bp::kTile, lds>>>(dd, dp, s.g, di);
    CK(RT(GetLastError)());
    CK(RT(DeviceSynchronize)());
    CK(RT(Memcpy)(img.data(), di, img.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
    check("tiled (fp32 differential)", img, ref, s, ts, 4 * u * half);
    (void)RT(Free)(dd); (void)RT(Free)(dp); (void)RT(Free)(di);
    std::printf("%d / %d passed\n", total - failures, total);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
