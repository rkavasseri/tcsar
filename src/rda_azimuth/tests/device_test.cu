// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Device test of the fused RDA azimuth stage (CUDA or HIP): GPU output vs the
// long-double reference on a band of rows, plus the point-target focus check.
#include <tcsar/rda_azimuth.h>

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

using namespace rda_test;
static int failures = 0, total = 0;

template <unsigned N, class P>
static void run_case(const char* label, double l2_bound) {
    using Inv = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Inverse>>;
    const geometry g = lband(N, 160);
    const std::vector<target> ts = {{1024.0, 40.0, 1.0}, {900.0, 70.3, 0.5}, {1150.0, 120.6, 0.25}};
    const auto rd = to_range_doppler(g, simulate(g, ts));
    std::vector<float> table(tcsar::rda::table_size);
    tcsar::rda::make_table(table.data());
    std::vector<tcsar::rda::doppler_coef> coefs(N);
    tcsar::rda::make_coefs(g, coefs.data());
    tcsar::rda::doppler_coef* dco;
    CK(RT(Malloc)(&dco, N * sizeof(tcsar::rda::doppler_coef)));
    CK(RT(Memcpy)(dco, coefs.data(), N * sizeof(tcsar::rda::doppler_coef), RT(MemcpyHostToDevice)));
    cf *drd, *dout;
    float* dtab;
    CK(RT(Malloc)(&drd, rd.size() * sizeof(cf)));
    CK(RT(Malloc)(&dout, rd.size() * sizeof(cf)));
    CK(RT(Malloc)(&dtab, table.size() * sizeof(float)));
    CK(RT(Memcpy)(drd, rd.data(), rd.size() * sizeof(cf), RT(MemcpyHostToDevice)));
    CK(RT(Memcpy)(dtab, table.data(), table.size() * sizeof(float), RT(MemcpyHostToDevice)));
    auto k = tcsar::rda::azimuth_kernel<Inv>;
    if (Inv::lds_bytes > 48 * 1024)
        CK(RT(FuncSetAttribute)(reinterpret_cast<const void*>(k), RT(FuncAttributeMaxDynamicSharedMemorySize), int(Inv::lds_bytes)));
    const unsigned blocks = (g.n_rg + Inv::ffts_per_block - 1) / Inv::ffts_per_block;
    k<<<blocks, Inv::block_threads, Inv::lds_bytes>>>(drd, dout, g, dtab, dco);
    CK(RT(GetLastError)());
    CK(RT(DeviceSynchronize)());
    std::vector<cf> out(rd.size());
    CK(RT(Memcpy)(out.data(), dout, out.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
    (void)RT(Free)(drd); (void)RT(Free)(dout); (void)RT(Free)(dtab); (void)RT(Free)(dco);

    const unsigned rb = 30, re = 140;
    const auto ref = reference(g, rd, table.data(), rb, re);
    long double num = 0, den = 0;
    for (unsigned r = rb; r < re; ++r)
        for (unsigned i = 0; i < N; ++i) {
            const cf v = out[std::size_t(r) * N + i];
            const ref_t d = ref_t(v.re, v.im) - ref[std::size_t(r - rb) * N + i];
            num += std::norm(d);
            den += std::norm(ref[std::size_t(r - rb) * N + i]);
        }
    const double rel_l2 = double(std::sqrt(num / den));
    bool pass = rel_l2 <= l2_bound;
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
        std::snprintf(b, sizeof b, " [%d,%d]%s", br, ba, ok ? "" : "!");
        foc += b;
    }
    ++total;
    if (!pass) ++failures;
    std::printf("%s rda_azimuth n_az=%u %-7s threads=%u ffts/block=%u rel_l2=%.2e (<= %.1e) peaks%s\n", pass ? "ok  " : "FAIL",
                N, label, Inv::block_threads, Inv::ffts_per_block, rel_l2, l2_bound, foc.c_str());
}

int main() {
    run_case<2048, tcfft::FP32>("fp32", 1e-6);
    run_case<4096, tcfft::FP32>("fp32", 1e-6);
#if !defined(TCFFT_NO_MATRIX)
    run_case<2048, tcfft::FP16x3>("fp16x3", 1e-6);
    run_case<4096, tcfft::FP16x3>("fp16x3", 1e-6);
#endif
    std::printf("%d / %d passed\n", total - failures, total);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
