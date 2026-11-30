// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K3 device test: fused overlap-save on GPU == direct convolution.
// Builds with nvcc or hipcc (-x hip).
#include <tcsar/fastconv.h>

#include <cstdio>
#include <cstdlib>

#include "../../../tcfft/tests/guarantees.h"
#include "scenario.h"

using namespace k3_test;
static int failures = 0;
#define CK(x) do { auto e_ = (x); if (e_ != TCFFT_RT(Success)) { std::printf("runtime error %s @%d\n", TCFFT_RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)

template <unsigned N, class P>
void run(const scenario& s, const char* pname) {
    using C = tcfft::complex<float>;
    using K = tcsar::fastconv::compressor<N, P>;
    std::vector<unsigned> strongest;
    auto x = echoes(s, strongest, 11 + s.nx + s.taps);
    auto h = matched_filter(s.taps);
    const auto g = geometry_of(s);
    std::vector<cf> y(std::size_t(s.rows) * g.ny);
    C *dx, *dh, *dhs, *dy;
    CK(TCFFT_RT(Malloc)(&dx, x.size() * 8));
    CK(TCFFT_RT(Malloc)(&dh, h.size() * 8));
    CK(TCFFT_RT(Malloc)(&dhs, N * 8));
    CK(TCFFT_RT(Malloc)(&dy, y.size() * 8));
    CK(TCFFT_RT(Memcpy)(dx, x.data(), x.size() * 8, TCFFT_RT(MemcpyHostToDevice)));
    CK(TCFFT_RT(Memcpy)(dh, h.data(), h.size() * 8, TCFFT_RT(MemcpyHostToDevice)));
    CK(K::prepare(dh, s.taps, dhs));
    CK(K::run(dx, s.nx, dhs, dy, g.ny, g, s.rows));
    CK(TCFFT_RT(DeviceSynchronize)());
    CK(TCFFT_RT(Memcpy)(y.data(), dy, y.size() * 8, TCFFT_RT(MemcpyDeviceToHost)));
    for (C* p : {dx, dh, dhs, dy}) (void)TCFFT_RT(Free)(p);
    const auto r = check(s, x, h, y, strongest);
    const double bound = 2 * tcfft_test::guarantee<P>::l2_c * tcfft_test::guarantee<P>::unit * std::log2(double(N)) + 4e-7;
    const bool ok = r.rel_l2 <= bound && r.peaks_ok;
    failures += !ok;
    std::printf("%s %-14s N=%4u %-6s %s rel_l2=%.2e (bound %.2e) peaks=%s\n", ok ? "ok  " : "FAIL", s.name, N, pname,
                K::Fwd::uses_matrix_cores ? "mma" : "vec", r.rel_l2, bound, r.peaks_ok ? "ok" : "WRONG");
}

int main() {
    const scenario a{"full_L100", 16, 3000, 100, true};
    const scenario b{"matched_L513", 16, 5000, 513, false};
    const scenario c{"matched_L2048", 8, 9000, 2048, false};
    run<1024, tcfft::FP32>(a, "fp32");
    run<1024, tcfft::FP16x3>(a, "fp16x3");
    run<256, tcfft::FP32>({"full_L100", 4, 3000, 100, true}, "fp32");
    run<1024, tcfft::FP32>(b, "fp32");
    run<2048, tcfft::FP32>(b, "fp32");
    run<2048, tcfft::FP16x3>(b, "fp16x3");
    run<4096, tcfft::FP16>(b, "fp16");
    run<4096, tcfft::FP32>(c, "fp32");
    run<4096, tcfft::FP16x3>(c, "fp16x3");
#if defined(TCFFT_TEST_BF16)
    run<2048, tcfft::BF16x3>(b, "bf16x3");
#endif
    std::printf(failures ? "%d FAILURES\n" : "all K3 device checks passed\n", failures);
    return failures;
}
