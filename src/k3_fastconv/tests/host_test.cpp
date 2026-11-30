// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K3 host-emulation test: fused overlap-save == direct convolution.
#include <tcsar/fastconv_host.h>

#include <cstdio>

#include "../../../tcfft/tests/guarantees.h"
#include "scenario.h"

using namespace k3_test;
static int failures = 0;

template <unsigned N, class P>
void run(const scenario& s, const char* pname) {
    std::vector<unsigned> strongest;
    auto x = echoes(s, strongest, 11 + s.nx + s.taps);
    auto h = matched_filter(s.taps);
    const auto g = geometry_of(s);
    std::vector<cf> y(std::size_t(s.rows) * g.ny);
    using C = tcfft::complex<float>;
    tcsar::fastconv::host::run<N, P>(reinterpret_cast<const C*>(x.data()), s.nx, reinterpret_cast<const C*>(h.data()),
                                     reinterpret_cast<C*>(y.data()), g.ny, g, s.rows);
    const auto r = check(s, x, h, y, strongest);
    // Two transforms + fp32 multiply; the filter spectrum is FP32.
    const double bound = 2 * tcfft_test::guarantee<P>::l2_c * tcfft_test::guarantee<P>::unit * std::log2(double(N)) + 4e-7;
    const bool ok = r.rel_l2 <= bound && r.peaks_ok;
    failures += !ok;
    std::printf("%s %-14s N=%4u %-6s rel_l2=%.2e (bound %.2e) peaks=%s\n", ok ? "ok  " : "FAIL", s.name, N, pname,
                r.rel_l2, bound, r.peaks_ok ? "ok" : "WRONG");
}

int main() {
    const scenario a{"full_L100", 2, 3000, 100, true};
    const scenario b{"matched_L513", 2, 5000, 513, false};
    const scenario c{"matched_L2048", 2, 9000, 2048, false};
    run<1024, tcfft::FP32>(a, "fp32");
    run<1024, tcfft::FP16x3>(a, "fp16x3");
    run<1024, tcfft::FP32>(b, "fp32");
    run<2048, tcfft::FP16x3>(b, "fp16x3");
    run<4096, tcfft::FP16>(b, "fp16");
    run<4096, tcfft::FP32>(c, "fp32");
    run<4096, tcfft::FP16x3>(c, "fp16x3");
    std::printf(failures ? "%d FAILURES\n" : "all K3 host checks passed\n", failures);
    return failures;
}
