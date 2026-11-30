// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// RDA azimuth benchmark: fused RCMC + azimuth filter + IFFT (one kernel) vs
// the vendor pipeline on hipFFT/rocFFT (AMD) or cuFFT (NVIDIA).
//   stage A (shared): azimuth FFT, strided input [az][rg] -> transposed
//                     output [rg][doppler] (one vendor plan-many call)
//   stage B vendor:   RCMC + filter kernel (same per-sample code) -> batched
//                     vendor IFFT along Doppler
//   stage B fused:    tcsar::rda::azimuth_kernel (FP32 and FP16x3 tcfft)
// Median of 11 runs; outputs of all pipelines are compared.
//   AMD:    hipcc -std=c++17 -O3 --offload-arch=gfx942 -I... bench_azimuth.cu -lhipfft
//   NVIDIA: nvcc  -std=c++17 -O3 -arch=native        -I... bench_azimuth.cu -lcufft
//   ./bench [--small]
#include <tcsar/rda_azimuth.h>

#if defined(TCCORE_BACKEND_HIP)
#include <hipfft/hipfft.h>
#define RT(x) hip##x
#define VF_HANDLE hipfftHandle
#define VF_PLAN_MANY hipfftPlanMany
#define VF_C2C HIPFFT_C2C
#define VF_EXEC(p, i, o, d) hipfftExecC2C(p, reinterpret_cast<hipfftComplex*>(i), reinterpret_cast<hipfftComplex*>(o), d)
#define VF_FWD HIPFFT_FORWARD
#define VF_INV HIPFFT_BACKWARD
#define VF_DESTROY hipfftDestroy
#define VF_OK HIPFFT_SUCCESS
#define VENDOR "hipfft"
#else
#include <cufft.h>
#define RT(x) cuda##x
#define VF_HANDLE cufftHandle
#define VF_PLAN_MANY cufftPlanMany
#define VF_C2C CUFFT_C2C
#define VF_EXEC(p, i, o, d) cufftExecC2C(p, reinterpret_cast<cufftComplex*>(i), reinterpret_cast<cufftComplex*>(o), d)
#define VF_FWD CUFFT_FORWARD
#define VF_INV CUFFT_INVERSE
#define VF_DESTROY cufftDestroy
#define VF_OK CUFFT_SUCCESS
#define VENDOR "cufft"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace rda = tcsar::rda;
using cf = rda::cf;
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)
#define VK(x) do { auto e_ = (x); if (e_ != VF_OK) { std::printf("vendor FFT error %d @%d\n", int(e_), __LINE__); std::exit(2); } } while (0)

template <class F>
double median_ms(F&& f) {
    RT(Event_t) a, b;
    CK(RT(EventCreate)(&a));
    CK(RT(EventCreate)(&b));
    for (int i = 0; i < 2; ++i) f();
    std::vector<float> t;
    for (int i = 0; i < 11; ++i) {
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

// Vendor stage B, part 1: RCMC + azimuth filter, written back as [rg][doppler].
__global__ void rcmc_filter(const cf* __restrict__ rd, cf* __restrict__ y, rda::geometry g, const float* __restrict__ table,
                            const rda::doppler_coef* __restrict__ coefs) {
    const std::size_t e = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= std::size_t(g.n_rg) * g.n_az) return;
    const unsigned r = unsigned(e / g.n_az), i = unsigned(e % g.n_az);
    const rda::bin_params bp = rda::params(g, coefs[i], r);
    const cf s = rda::rcmc_sample(rd, g, table, r, i, bp.shift_px);
    const cf h = tccore::cis_pi(bp.phase_pi);
    const float sc = 1.0f / float(g.n_az);
    y[e] = {(s.re * h.re - s.im * h.im) * sc, (s.re * h.im + s.im * h.re) * sc};
}

static double rel_l2(const std::vector<cf>& a, const std::vector<cf>& b) {
    long double num = 0, den = 0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        const long double dr = a[k].re - b[k].re, di = a[k].im - b[k].im;
        num += dr * dr + di * di;
        den += (long double)b[k].re * b[k].re + (long double)b[k].im * b[k].im;
    }
    return double(std::sqrt(num / den));
}

template <unsigned NA>
static void run(unsigned n_rg, const char* workload) {
    rda::geometry g{};
    g.n_az = NA;
    g.n_rg = n_rg;
    g.prf = 400.0;
    g.velocity = 200.0;
    g.wavelength = 0.24;
    g.r_near = 5000.0;
    g.dr = 1.0;
    g.f_dc = 0.0;
    const std::size_t total = std::size_t(NA) * n_rg;
    std::vector<cf> h(total);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    for (auto& v : h) v = {nd(rng), nd(rng)};
    std::vector<float> table(rda::table_size);
    rda::make_table(table.data());

    std::vector<rda::doppler_coef> coefs(NA);
    rda::make_coefs(g, coefs.data());
    rda::doppler_coef* dco;
    CK(RT(Malloc)(&dco, NA * sizeof(rda::doppler_coef)));
    CK(RT(Memcpy)(dco, coefs.data(), NA * sizeof(rda::doppler_coef), RT(MemcpyHostToDevice)));
    cf *raw, *rd, *tmp, *out_v, *out_f;
    float* dtab;
    CK(RT(Malloc)(&raw, total * sizeof(cf)));
    CK(RT(Malloc)(&rd, total * sizeof(cf)));
    CK(RT(Malloc)(&tmp, total * sizeof(cf)));
    CK(RT(Malloc)(&out_v, total * sizeof(cf)));
    CK(RT(Malloc)(&out_f, total * sizeof(cf)));
    CK(RT(Malloc)(&dtab, table.size() * sizeof(float)));
    CK(RT(Memcpy)(raw, h.data(), total * sizeof(cf), RT(MemcpyHostToDevice)));
    CK(RT(Memcpy)(dtab, table.data(), table.size() * sizeof(float), RT(MemcpyHostToDevice)));

    // Stage A: azimuth FFT, [az][rg] (column stride n_rg) -> [rg][doppler].
    VF_HANDLE pa, pb;
    int n[1] = {int(NA)};
    VK(VF_PLAN_MANY(&pa, 1, n, n, int(n_rg), 1, n, 1, int(NA), VF_C2C, int(n_rg)));
    VK(VF_PLAN_MANY(&pb, 1, n, n, 1, int(NA), n, 1, int(NA), VF_C2C, int(n_rg)));
    const double t_a = median_ms([&] { VK(VF_EXEC(pa, raw, rd, VF_FWD)); });

    // Vendor stage B.
    const unsigned eb = unsigned((total + 255) / 256);
    const double t_rcmc = median_ms([&] { rcmc_filter<<<eb, 256>>>(rd, tmp, g, dtab, dco); });
    const double t_ifft = median_ms([&] { VK(VF_EXEC(pb, tmp, out_v, VF_INV)); });
    const double t_bv = median_ms([&] {
        rcmc_filter<<<eb, 256>>>(rd, tmp, g, dtab, dco);
        VK(VF_EXEC(pb, tmp, out_v, VF_INV));
    });
    CK(RT(GetLastError)());
    std::vector<cf> ov(total), of(total);
    CK(RT(Memcpy)(ov.data(), out_v, total * sizeof(cf), RT(MemcpyDeviceToHost)));

    auto fused = [&](auto prec_tag, const char* name) {
        using P = decltype(prec_tag);
        using Inv = tcfft::Block<tcfft::Size<NA>, tcfft::Prec<P>, tcfft::Dir<tcfft::Inverse>>;
        auto k = rda::azimuth_kernel<Inv>;
        if (Inv::lds_bytes > 48 * 1024)
            CK(RT(FuncSetAttribute)(reinterpret_cast<const void*>(k), RT(FuncAttributeMaxDynamicSharedMemorySize), int(Inv::lds_bytes)));
        const unsigned blocks = (n_rg + Inv::ffts_per_block - 1) / Inv::ffts_per_block;
        const double t = median_ms([&] { k<<<blocks, Inv::block_threads, Inv::lds_bytes>>>(rd, out_f, g, dtab, dco); });
        CK(RT(GetLastError)());
        CK(RT(Memcpy)(of.data(), out_f, total * sizeof(cf), RT(MemcpyDeviceToHost)));
        std::printf("{\"bench\":\"rda_azimuth\",\"workload\":\"%s\",\"n_az\":%u,\"n_rg\":%u,\"impl\":\"%s\",\"vendor\":\"%s\","
                    "\"stageA_ms\":%.4f,\"vendor_rcmc_ms\":%.4f,\"vendor_ifft_ms\":%.4f,\"vendor_stageB_ms\":%.4f,"
                    "\"fused_stageB_ms\":%.4f,\"speedup_stageB\":%.2f,\"speedup_total\":%.2f,\"rel_l2_vs_vendor\":%.2e,"
                    "\"threads\":%u,\"ffts_per_block\":%u,\"lds\":%u}\n",
                    workload, NA, n_rg, name, VENDOR, t_a, t_rcmc, t_ifft, t_bv, t, t_bv / t, (t_a + t_bv) / (t_a + t),
                    rel_l2(of, ov), Inv::block_threads, Inv::ffts_per_block, Inv::lds_bytes);
        std::fflush(stdout);
    };
    fused(tcfft::FP32{}, "fused_fp32");
#if !defined(TCFFT_NO_MATRIX)
    fused(tcfft::FP16x3{}, "fused_fp16x3");
#endif
    VF_DESTROY(pa);
    VF_DESTROY(pb);
    (void)RT(Free)(raw); (void)RT(Free)(rd); (void)RT(Free)(tmp); (void)RT(Free)(out_v); (void)RT(Free)(out_f); (void)RT(Free)(dtab); (void)RT(Free)(dco);
}

int main(int argc, char** argv) {
    const bool small = argc > 1 && std::strcmp(argv[1], "--small") == 0;
    run<2048>(small ? 1024 : 8192, "block_2k");
    run<4096>(small ? 512 : 8192, "block_4k");
    return 0;
}
