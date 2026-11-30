// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4.1 device test (CUDA or HIP): the FP32 butterfly on the GPU vs the direct
// FP64 sum and the K4.0 FP64 butterfly, plus agreement with the host emulation.
#include <cstdlib>

#include "k4_check.h"

#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#else
#define RT(x) cuda##x
#endif
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)

using namespace k4_test;

int main() {
    tally T;
    for (unsigned n : {64u, 128u}) {
        const auto ts = default_targets(n);
        const problem P = make_problem(n, ts);
        const std::vector<cd> ref = direct_all(P);
        const std::vector<cf> f = to_cf(P.f);
        const unsigned Lmax = unsigned(std::log2(double(n)));
        for (const config& c : configs()) {
            const unsigned L = Lmax - c.dL;
            butterfly B(P, L, c.q);
            const std::vector<cd> u = B.run();
          for (bool exact : {true, false}) {
            const plan pl(to_geom(P), L, c.q, exact);
            float* dM;
            cf *df, *dw, *d0, *d1, *di;
            const std::size_t nc = pl.coef_count(), npx = std::size_t(n) * n;
            CK(RT(Malloc)(&dM, pl.matrices().size() * sizeof(float)));
            CK(RT(Malloc)(&df, f.size() * sizeof(cf)));
            CK(RT(Malloc)(&dw, f.size() * sizeof(cf)));
            CK(RT(Malloc)(&d0, nc * sizeof(cf)));
            CK(RT(Malloc)(&d1, nc * sizeof(cf)));
            CK(RT(Malloc)(&di, npx * sizeof(cf)));
            CK(RT(Memcpy)(dM, pl.matrices().data(), pl.matrices().size() * sizeof(float), RT(MemcpyHostToDevice)));
            CK(RT(Memcpy)(df, f.data(), f.size() * sizeof(cf), RT(MemcpyHostToDevice)));
            run_device(pl, dM, df, dw, d0, d1, di);
            CK(RT(GetLastError)());
            CK(RT(DeviceSynchronize)());
            std::vector<cf> img(npx);
            CK(RT(Memcpy)(img.data(), di, npx * sizeof(cf), RT(MemcpyDeviceToHost)));
            T.check(exact ? "device/fp64ph" : "device/offph", n, L, c.q, img, ref, rel_l2_cd(u, ref), u, P, ts);
            // Device vs host emulation: same math, FP32 rounding differences only.
            const std::vector<cf> h = pl.run_host(f.data());
            std::vector<cd> hd(h.size());
            for (std::size_t k = 0; k < h.size(); ++k) hd[k] = cd(h[k].re, h[k].im);
            const double dh = rel_l2(img, hd);
            const bool ok = dh <= 1e-5;
            ++T.total;
            T.failures += !ok;
            std::printf("%s k4 device==host %s n=%u L=%u q=%u rel_l2=%.2e (<= 1e-5)\n", ok ? "ok  " : "FAIL",
                        exact ? "fp64ph" : "offph", n, L, c.q, dh);
            (void)RT(Free)(dM); (void)RT(Free)(df); (void)RT(Free)(dw); (void)RT(Free)(d0); (void)RT(Free)(d1); (void)RT(Free)(di);
          }
        }
    }
    std::printf("%d / %d passed\n", T.total - T.failures, T.total);
    return T.failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
