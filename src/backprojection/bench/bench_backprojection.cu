// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K8 back-projection benchmark: naive (FP64 geometry per pixel and pulse) vs
// tiled (FP64 per tile and pulse, FP32 differential per pixel, LDS windows).
// No vendor library implements back-projection; K8 is itself the baseline that
// the matrix-core K4 must beat. Reports giga back-projections per second
// (pixels x pulses / time) and tiled-vs-naive agreement.
//   hipcc/nvcc -std=c++17 -O3 -I tccore/include -I src/backprojection/include -I src/backprojection/tests bench_backprojection.cu
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "scenario.h"

#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#else
#define RT(x) cuda##x
#endif
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)

namespace bp = tcsar::bp;
using namespace bp_test;

template <class F>
double median_ms(F&& f) {
    RT(Event_t) a, b;
    CK(RT(EventCreate)(&a));
    CK(RT(EventCreate)(&b));
    f();
    std::vector<float> t;
    for (int i = 0; i < 7; ++i) {
        CK(RT(EventRecord)(a, 0));
        f();
        CK(RT(EventRecord)(b, 0));
        CK(RT(EventSynchronize)(b));
        float ms;
        CK(RT(EventElapsedTime)(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static void run(unsigned nx, unsigned ny, unsigned np) {
    const double x0 = 4600.0 - 0.5 * nx * 0.25, y0 = -0.5 * ny * 0.25;
    const scene s = make_scene(np, nx, ny, {{x0 + nx * 0.1, y0 + ny * 0.1, 1.0}, {x0 + nx * 0.125, y0 + ny * 0.15, 0.5}});
    cf *dd, *dn, *dt;
    bp::pos3* dp;
    const std::size_t npx = std::size_t(nx) * ny;
    CK(RT(Malloc)(&dd, s.data.size() * sizeof(cf)));
    CK(RT(Malloc)(&dp, s.plat.size() * sizeof(bp::pos3)));
    CK(RT(Malloc)(&dn, npx * sizeof(cf)));
    CK(RT(Malloc)(&dt, npx * sizeof(cf)));
    CK(RT(Memcpy)(dd, s.data.data(), s.data.size() * sizeof(cf), RT(MemcpyHostToDevice)));
    CK(RT(Memcpy)(dp, s.plat.data(), s.plat.size() * sizeof(bp::pos3), RT(MemcpyHostToDevice)));
    const dim3 grid((nx + 15) / 16, (ny + 15) / 16);
    const double tn = median_ms([&] { bp::bp_naive_kernel<<<grid, dim3(16, 16)>>>(dd, dp, s.g, dn); });
    constexpr unsigned C = 32;
    const std::size_t lds = bp::lds_bytes_tiled<C>(s.g);
    const double tt = median_ms([&] { bp::bp_tiled_kernel<C><<<grid, bp::kTile * bp::kTile, lds>>>(dd, dp, s.g, dt); });
    CK(RT(GetLastError)());
    std::vector<cf> a(npx), b(npx);
    CK(RT(Memcpy)(a.data(), dn, npx * sizeof(cf), RT(MemcpyDeviceToHost)));
    CK(RT(Memcpy)(b.data(), dt, npx * sizeof(cf), RT(MemcpyDeviceToHost)));
    long double num = 0, den = 0;
    for (std::size_t k = 0; k < npx; ++k) {
        const long double dr = b[k].re - a[k].re, di = b[k].im - a[k].im;
        num += dr * dr + di * di;
        den += (long double)a[k].re * a[k].re + (long double)a[k].im * a[k].im;
    }
    const double gbp = double(npx) * np * 1e-9;
    std::printf("{\"bench\":\"backprojection\",\"nx\":%u,\"ny\":%u,\"pulses\":%u,\"n_range\":%u,\"window_half\":%d,"
                "\"naive_ms\":%.3f,\"naive_gbps\":%.2f,\"tiled_ms\":%.3f,\"tiled_gbps\":%.2f,\"speedup\":%.2f,"
                "\"rel_l2_tiled_vs_naive\":%.2e,\"lds\":%zu}\n",
                nx, ny, np, s.g.n_range, bp::window_half(s.g), tn, gbp / (tn * 1e-3), tt, gbp / (tt * 1e-3), tn / tt,
                double(std::sqrt(num / den)), lds);
    std::fflush(stdout);
    (void)RT(Free)(dd); (void)RT(Free)(dp); (void)RT(Free)(dn); (void)RT(Free)(dt);
}

int main(int argc, char** argv) {
    const bool small = argc > 1 && std::strcmp(argv[1], "--small") == 0;
    if (small) {
        run(256, 256, 512);
        run(512, 512, 1024);
    } else {
        run(1024, 1024, 2048);
        run(2048, 2048, 2048);
    }
    return 0;
}
