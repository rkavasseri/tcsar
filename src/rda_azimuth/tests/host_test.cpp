// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Host test of the fused RDA azimuth stage (host emulation of the kernel):
//   accuracy: rel L2 / max error vs a long-double reference of the same
//             algorithm (independent geometry, same interpolation table)
//   focus:    each point target's peak lands on (range, azimuth) within 1 px
#include <tcsar/rda_azimuth_host.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "scenario.h"

using namespace rda_test;
static int failures = 0, total = 0;

template <unsigned N, class P>
static void run_case(const char* label, double l2_bound, unsigned n_rg = 128, double far_target = 100.6) {
    const geometry g = lband(N, n_rg);
    const std::vector<target> ts = {{1024.0, 40.0, 1.0}, {900.0, 70.3, 0.5}, {1150.0, far_target, 0.25}};
    const auto s = simulate(g, ts);
    const auto rd = to_range_doppler(g, s);
    std::vector<float> table(tcsar::rda::table_size);
    tcsar::rda::make_table(table.data());
    std::vector<cf> out(std::size_t(g.n_rg) * N);
    tcsar::rda::host::run<N, P>(rd.data(), out.data(), g, table.data(), 0, g.n_rg);
    const auto ref = reference(g, rd, table.data(), 0, g.n_rg);

    long double num = 0, den = 0, emax = 0, rmax = 0;
    for (std::size_t k = 0; k < out.size(); ++k) {
        const ref_t d = ref_t(out[k].re, out[k].im) - ref[k];
        num += std::norm(d);
        den += std::norm(ref[k]);
        emax = std::max(emax, std::abs(d));
        rmax = std::max(rmax, std::abs(ref[k]));
    }
    const double rel_l2 = double(std::sqrt(num / den)), rel_max = double(emax / rmax);
    bool pass = rel_l2 <= l2_bound;
    // Focus: peak of |out| in a window around each target.
    std::string foc;
    for (const target& t : ts) {
        const int rc = int(std::lround(t.range_px)), ac = int(std::lround(t.az_line));
        double best = -1;
        int br = 0, ba = 0;
        for (int r = rc - 6; r <= rc + 6; ++r)
            for (int a = ac - 12; a <= ac + 12; ++a) {
                const cf v = out[std::size_t(r) * N + unsigned(a)];
                const double m = double(v.re) * v.re + double(v.im) * v.im;
                if (m > best) { best = m; br = r; ba = a; }
            }
        const bool ok = std::abs(br - rc) <= 1 && std::abs(ba - ac) <= 1;
        pass = pass && ok;
        char b[96];
        std::snprintf(b, sizeof b, " [%d,%d]%s|%.3g", br, ba, ok ? "" : "!", std::sqrt(best));
        foc += b;
    }
    ++total;
    if (!pass) ++failures;
    std::printf("%s n_az=%u n_rg=%u %-8s rel_l2=%.2e (<= %.1e) rel_max=%.2e peaks%s\n", pass ? "ok  " : "FAIL", N, g.n_rg,
                label, rel_l2, l2_bound, rel_max, foc.c_str());
}

int main() {
    // FP32 bound: FFT ~0.5 u log2 N plus 8-tap interpolation and phase rounding.
    run_case<2048, tcfft::FP32>("fp32", 1e-6);
    run_case<2048, tcfft::FP16x3>("fp16x3", 1e-6);
    run_case<4096, tcfft::FP32>("fp32", 1e-6);
    // Same scenario as tests/device_test.cu (caught an FP32-shift bin-flip issue).
    run_case<2048, tcfft::FP32>("fp32", 1e-6, 160, 120.6);
    run_case<4096, tcfft::FP32>("fp32", 1e-6, 160, 120.6);
    std::printf("%d / %d passed\n", total - failures, total);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
