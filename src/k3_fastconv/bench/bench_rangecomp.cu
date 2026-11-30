// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K3 benchmark: fused range compression (one kernel) vs the vendor-library
// pipelines a user must build on rocFFT/hipFFT (AMD) or cuFFT (NVIDIA):
//   A  "full":    pad rows -> batched FFT(nfft) -> multiply -> batched IFFT -> crop
//   B  "ols":     gather overlap-save segments -> batched FFT(N) -> multiply -> IFFT -> scatter
// All device-resident, filter spectra prepared once, median of 21 runs.
// Every pipeline's output is compared with fused FP32.
//   AMD:    hipcc -std=c++17 -O3 --offload-arch=gfx942 -I... bench_rangecomp.cu -lhipfft
//   NVIDIA: nvcc  -std=c++17 -O3 -arch=native       -I... bench_rangecomp.cu -lcufft
#include <tcsar/fastconv.h>

#if defined(TCCORE_BACKEND_HIP)
#include <hipfft/hipfft.h>
#define VF_HANDLE hipfftHandle
#define VF_PLAN(p, n, b) hipfftPlanMany(&(p), 1, n, nullptr, 1, (n)[0], nullptr, 1, (n)[0], HIPFFT_C2C, b)
#define VF_EXEC(p, i, o, d) hipfftExecC2C(p, reinterpret_cast<hipfftComplex*>(i), reinterpret_cast<hipfftComplex*>(o), d)
#define VF_FWD HIPFFT_FORWARD
#define VF_INV HIPFFT_BACKWARD
#define VF_DESTROY hipfftDestroy
#define VF_OK HIPFFT_SUCCESS
#define VENDOR "hipfft"
#else
#include <cufft.h>
#define VF_HANDLE cufftHandle
#define VF_PLAN(p, n, b) cufftPlanMany(&(p), 1, n, nullptr, 1, (n)[0], nullptr, 1, (n)[0], CUFFT_C2C, b)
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
#include <random>
#include <string>
#include <vector>

using C = tcfft::complex<float>;
namespace fc = tcsar::fastconv;
#define CK(x) do { auto e_ = (x); if (e_ != TCFFT_RT(Success)) { std::printf("runtime error %s @%d\n", TCFFT_RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)
#define VK(x) do { auto e_ = (x); if (e_ != VF_OK) { std::printf("vendor FFT error %d @%d\n", int(e_), __LINE__); std::exit(2); } } while (0)

template <class F>
double median_ms(F&& f) {
    TCFFT_RT(Event_t) a, b;
    CK(TCFFT_RT(EventCreate)(&a));
    CK(TCFFT_RT(EventCreate)(&b));
    for (int i = 0; i < 3; ++i) f();
    std::vector<float> t;
    for (int i = 0; i < 21; ++i) {
        CK(TCFFT_RT(EventRecord)(a, 0));
        f();
        CK(TCFFT_RT(EventRecord)(b, 0));
        CK(TCFFT_RT(EventSynchronize)(b));
        float ms;
        CK(TCFFT_RT(EventElapsedTime)(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// ---- helper kernels for the vendor pipelines ---------------------------------
__global__ void pad_rows(const C* x, unsigned nx, unsigned rows, C* p, unsigned nfft) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(rows) * nfft) return;
    const unsigned r = unsigned(i / nfft), n = unsigned(i % nfft);
    p[i] = n < nx ? x[std::size_t(r) * nx + n] : C{0, 0};
}
__global__ void multiply(C* a, const C* hs, unsigned n, std::size_t total) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) a[i] = a[i] * hs[i % n];
}
__global__ void crop_rows(const C* p, unsigned nfft, unsigned rows, C* y, unsigned ny, unsigned shift) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(rows) * ny) return;
    const unsigned r = unsigned(i / ny), n = unsigned(i % ny);
    y[i] = p[std::size_t(r) * nfft + n + shift];
}
__global__ void gather_segments(const C* x, fc::geometry g, unsigned n, unsigned segs, std::size_t total, C* s) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t job = i / n;
    const unsigned k = unsigned(i % n), row = unsigned(job / segs), sg = unsigned(job % segs);
    const long long idx = fc::input_index(g, n, sg, k);
    s[i] = (idx >= 0 && idx < (long long)g.nx) ? x[std::size_t(row) * g.nx + idx] : C{0, 0};
}
__global__ void scatter_valid(const C* s, fc::geometry g, unsigned n, unsigned segs, unsigned rows, C* y) {
    const unsigned v = fc::valid_per_segment(n, g.taps);
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(rows) * segs * v) return;
    const std::size_t job = i / v;
    const unsigned k = unsigned(i % v), row = unsigned(job / segs), sg = unsigned(job % segs), o = sg * v + k;
    if (o < g.ny) y[std::size_t(row) * g.ny + o] = s[job * n + k + g.taps - 1];
}
inline unsigned blocks(std::size_t n) { return unsigned((n + 255) / 256); }

double rel_l2(const std::vector<C>& a, const std::vector<C>& b) {
    double e = 0, d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double dr = double(a[i].re) - b[i].re, di = double(a[i].im) - b[i].im;
        e += dr * dr + di * di;
        d += double(b[i].re) * b[i].re + double(b[i].im) * b[i].im;
    }
    return std::sqrt(e / d);
}

struct workload { const char* name; unsigned rows, nx, taps; };
C *dx, *dy, *dh, *dhs, *dtmp;
std::vector<C> yref, yout;
const char* gpu_name;

void report(const workload& w, const char* impl, double ms, double ref_ms, double err) {
    const double samples = double(w.rows) * w.nx;
    std::printf("{\"gpu\":\"%s\",\"workload\":\"%s\",\"rows\":%u,\"nx\":%u,\"taps\":%u,\"impl\":\"%s\",\"median_ms\":%.4f,"
                "\"Msamples_per_s\":%.1f,\"speedup_vs_best_vendor\":%.3f,\"rel_l2_vs_fused_fp32\":%.2e}\n",
                gpu_name, w.name, w.rows, w.nx, w.taps, impl, ms, samples / ms / 1e3, ref_ms / ms, err);
}
void fetch(std::size_t n) { CK(TCFFT_RT(Memcpy)(yout.data(), dy, n * 8, TCFFT_RT(MemcpyDeviceToHost))); }

template <unsigned N, class P>
double fused(const workload& w, fc::geometry g, const char* label, std::vector<std::pair<const char*, double>>& out) {
    using K = fc::compressor<N, P>;
    if (g.taps > N) return 0;
    CK(K::prepare(dh, g.taps, dhs));
    auto go = [&] { CK(K::run(dx, w.nx, dhs, dy, g.ny, g, w.rows)); };
    go();
    CK(TCFFT_RT(DeviceSynchronize)());
    const double ms = median_ms(go);
    out.push_back({label, ms});
    return ms;
}

unsigned next_pow2(unsigned v) { unsigned p = 1; while (p < v) p <<= 1; return p; }

void run(const workload& w) {
    const fc::geometry g{w.nx, w.nx, int(w.taps) - 1, w.taps};  // matched-filter alignment
    const std::size_t ny_total = std::size_t(w.rows) * g.ny;
    // Input: random echoes; filter: matched chirp.
    std::vector<C> hx(std::size_t(w.rows) * w.nx), hh(w.taps);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    for (auto& v : hx) v = {nd(rng), nd(rng)};
    for (unsigned i = 0; i < w.taps; ++i) {
        const double t = double(i) / w.taps - 0.5, ph = 3.14159265358979 * 0.8 * w.taps * t * t;
        hh[w.taps - 1 - i] = {float(std::cos(ph) / w.taps), float(-std::sin(ph) / w.taps)};
    }
    CK(TCFFT_RT(Memcpy)(dx, hx.data(), hx.size() * 8, TCFFT_RT(MemcpyHostToDevice)));
    CK(TCFFT_RT(Memcpy)(dh, hh.data(), hh.size() * 8, TCFFT_RT(MemcpyHostToDevice)));
    yref.resize(ny_total);
    yout.resize(ny_total);

    // Reference output: fused FP32 at the largest N that fits.
    std::vector<std::pair<const char*, double>> fused_t;
    fused<4096, tcfft::FP32>(w, g, "fused_fp32_N4096", fused_t);
    CK(TCFFT_RT(Memcpy)(yref.data(), dy, ny_total * 8, TCFFT_RT(MemcpyDeviceToHost)));
    if (w.taps <= 1024) fused<2048, tcfft::FP32>(w, g, "fused_fp32_N2048", fused_t);
    if (w.taps <= 512) fused<1024, tcfft::FP32>(w, g, "fused_fp32_N1024", fused_t);
    fused<4096, tcfft::FP16x3>(w, g, "fused_fp16x3_N4096", fused_t);
    if (w.taps <= 1024) fused<2048, tcfft::FP16x3>(w, g, "fused_fp16x3_N2048", fused_t);

    // Vendor A: full-length.
    const unsigned nfft = next_pow2(w.nx + w.taps - 1);
    std::vector<C> hpad(nfft, C{0, 0});
    for (unsigned i = 0; i < w.taps; ++i) hpad[i] = {hh[i].re / nfft, hh[i].im / nfft};
    C* dhfull;
    CK(TCFFT_RT(Malloc)(&dhfull, std::size_t(nfft) * 8));
    CK(TCFFT_RT(Memcpy)(dhfull, hpad.data(), std::size_t(nfft) * 8, TCFFT_RT(MemcpyHostToDevice)));
    VF_HANDLE p1;
    int n1[1] = {int(nfft)};
    VK(VF_PLAN(p1, n1, 1));
    VK(VF_EXEC(p1, dhfull, dhfull, VF_FWD));
    VK(VF_DESTROY(p1));
    VF_HANDLE pa;
    VK(VF_PLAN(pa, n1, int(w.rows)));
    const std::size_t tot_a = std::size_t(w.rows) * nfft;
    auto vendor_a = [&] {
        pad_rows<<<blocks(tot_a), 256>>>(dx, w.nx, w.rows, dtmp, nfft);
        VK(VF_EXEC(pa, dtmp, dtmp, VF_FWD));
        multiply<<<blocks(tot_a), 256>>>(dtmp, dhfull, nfft, tot_a);
        VK(VF_EXEC(pa, dtmp, dtmp, VF_INV));
        crop_rows<<<blocks(ny_total), 256>>>(dtmp, nfft, w.rows, dy, g.ny, w.taps - 1);
    };
    vendor_a();
    CK(TCFFT_RT(DeviceSynchronize)());
    fetch(ny_total);
    const double err_a = rel_l2(yout, yref);
    const double ms_a = median_ms(vendor_a);
    VK(VF_DESTROY(pa));
    CK(TCFFT_RT(Free)(dhfull));

    // Vendor B: overlap-save at the best of N = 1024/2048/4096.
    double ms_b = 1e30, err_b = 0;
    unsigned best_nb = 0;
    for (unsigned nb : {1024u, 2048u, 4096u}) {
        if (2 * w.taps > nb + 1 && nb != 4096) continue;  // keep >= half of each segment valid
        const unsigned segs = fc::segments_per_row(g, nb);
        const std::size_t tot_b = std::size_t(w.rows) * segs * nb;
        if (tot_b > std::size_t(w.rows) * 2 * next_pow2(w.nx + w.taps)) continue;  // workspace limit
        std::vector<C> hb(nb, C{0, 0});
        for (unsigned i = 0; i < w.taps; ++i) hb[i] = {hh[i].re / nb, hh[i].im / nb};
        CK(TCFFT_RT(Memcpy)(dhs, hb.data(), std::size_t(nb) * 8, TCFFT_RT(MemcpyHostToDevice)));
        VF_HANDLE p2;
        int n2[1] = {int(nb)};
        VK(VF_PLAN(p2, n2, 1));
        VK(VF_EXEC(p2, dhs, dhs, VF_FWD));
        VK(VF_DESTROY(p2));
        VF_HANDLE pb;
        VK(VF_PLAN(pb, n2, int(std::size_t(w.rows) * segs)));
        auto vendor_b = [&] {
            gather_segments<<<blocks(tot_b), 256>>>(dx, g, nb, segs, tot_b, dtmp);
            VK(VF_EXEC(pb, dtmp, dtmp, VF_FWD));
            multiply<<<blocks(tot_b), 256>>>(dtmp, dhs, nb, tot_b);
            VK(VF_EXEC(pb, dtmp, dtmp, VF_INV));
            scatter_valid<<<blocks(std::size_t(w.rows) * segs * fc::valid_per_segment(nb, w.taps)), 256>>>(dtmp, g, nb, segs, w.rows, dy);
        };
        vendor_b();
        CK(TCFFT_RT(DeviceSynchronize)());
        fetch(ny_total);
        const double e = rel_l2(yout, yref);
        const double ms = median_ms(vendor_b);
        VK(VF_DESTROY(pb));
        if (ms < ms_b) { ms_b = ms; err_b = e; best_nb = nb; }
    }
    const double best_vendor = std::min(ms_a, ms_b);
    char la[64], lb[64];
    std::snprintf(la, sizeof la, "%s_full_nfft%u", VENDOR, nfft);
    std::snprintf(lb, sizeof lb, "%s_ols_N%u", VENDOR, best_nb);
    report(w, la, ms_a, best_vendor, err_a);
    if (best_nb) report(w, lb, ms_b, best_vendor, err_b);
    // Fused variants: re-run each once more to measure error vs fused FP32 N4096.
    for (auto& [label, ms] : fused_t) {
        std::string l(label);
        unsigned n = std::stoi(l.substr(l.find("_N") + 2));
        bool split = l.find("fp16x3") != std::string::npos;
        std::vector<std::pair<const char*, double>> dummy;
        if (n == 4096) split ? (void)fused<4096, tcfft::FP16x3>(w, g, label, dummy) : (void)fused<4096, tcfft::FP32>(w, g, label, dummy);
        if (n == 2048) split ? (void)fused<2048, tcfft::FP16x3>(w, g, label, dummy) : (void)fused<2048, tcfft::FP32>(w, g, label, dummy);
        if (n == 1024) (void)fused<1024, tcfft::FP32>(w, g, label, dummy);
        fetch(ny_total);
        report(w, label, ms, best_vendor, rel_l2(yout, yref));
    }
}

int main(int argc, char** argv) {
    int dev = 0;
    CK(TCFFT_RT(GetDevice)(&dev));
#if defined(TCCORE_BACKEND_HIP)
    hipDeviceProp_t prop{};
#else
    cudaDeviceProp prop{};
#endif
    CK(TCFFT_RT(GetDeviceProperties)(&prop, dev));
    gpu_name = prop.name;
    const bool small = argc > 1 && std::string(argv[1]) == "--small";
    // Sentinel-1-like range lines and a shorter-pulse airborne-like case.
    std::vector<workload> ws = small ? std::vector<workload>{{"short_pulse", 1024, 4096, 512}, {"long_pulse", 256, 16384, 2048}}
                                     : std::vector<workload>{{"short_pulse", 8192, 4096, 512}, {"long_pulse", 4096, 16384, 2048}, {"wide_swath", 2048, 32768, 1024}};
    std::size_t max_in = 0, max_tmp = 0;
    for (auto& w : ws) {
        max_in = std::max(max_in, std::size_t(w.rows) * w.nx);
        max_tmp = std::max(max_tmp, std::size_t(w.rows) * 2 * next_pow2(w.nx + w.taps));
    }
    CK(TCFFT_RT(Malloc)(&dx, max_in * 8));
    CK(TCFFT_RT(Malloc)(&dy, max_in * 8));
    CK(TCFFT_RT(Malloc)(&dtmp, max_tmp * 8));
    CK(TCFFT_RT(Malloc)(&dh, 4096 * 8));
    CK(TCFFT_RT(Malloc)(&dhs, 4096 * 8));
    for (auto& w : ws) run(w);
    return 0;
}
