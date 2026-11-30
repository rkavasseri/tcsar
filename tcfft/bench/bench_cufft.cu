// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Batched C2C throughput: tcfft (vector FP32, matrix FP16x3 / FP16) vs cuFFT
// FP32. Device-resident data, out-of-place, 2^24 complex points per call.
// Each tcfft result is checked against cuFFT before it is timed.
//   nvcc -std=c++17 -O3 -arch=native -I../include -I../../tccore/include bench_cufft.cu -lcufft
#include <cufft.h>
#include <tcfft/launch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x) do { auto e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
#define CF(x) do { auto e_ = (x); if (e_ != CUFFT_SUCCESS) { std::printf("cuFFT %d @%d\n", int(e_), __LINE__); std::exit(2); } } while (0)

constexpr std::size_t kPoints = std::size_t(1) << 24;
constexpr int kWarm = 3, kReps = 25;

template <class F>
double median_ms(F&& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < kWarm; ++i) f();
    std::vector<float> t;
    for (int i = 0; i < kReps; ++i) {
        CK(cudaEventRecord(a));
        f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

double rel_l2(const std::vector<float2>& a, const std::vector<float2>& b) {
    double e = 0, d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double dr = double(a[i].x) - b[i].x, di = double(a[i].y) - b[i].y;
        e += dr * dr + di * di;
        d += double(b[i].x) * b[i].x + double(b[i].y) * b[i].y;
    }
    return std::sqrt(e / d);
}

float2 *dx, *dy, *dref;
std::vector<float2> href, hout;

template <unsigned N, class P>
void run_tcfft(const char* label, double cufft_ms) {
    using FFT = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>>;
    using V = typename FFT::value_type;
    const std::size_t batch = kPoints / N;
    auto go = [&] { CK(tcfft::launch<FFT>(reinterpret_cast<V*>(dx), reinterpret_cast<V*>(dy), batch)); };
    go();
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hout.data(), dy, kPoints * 8, cudaMemcpyDeviceToHost));
    const double err = rel_l2(hout, href);
    const double ms = median_ms(go);
    std::printf("{\"N\":%u,\"impl\":\"%s\",\"path\":\"%s\",\"median_ms\":%.4f,\"GBps\":%.1f,\"vs_cufft\":%.3f,"
                "\"rel_l2_vs_cufft\":%.2e,\"block_threads\":%u,\"lds_bytes\":%u}\n",
                N, label, FFT::uses_matrix_cores ? "mma" : "vec", ms, 16.0 * kPoints / ms / 1e6, cufft_ms / ms, err,
                FFT::block_threads, FFT::lds_bytes);
}

template <unsigned N>
void run_size() {
    const int batch = int(kPoints / N);
    cufftHandle plan;
    int n[1] = {int(N)};
    CF(cufftPlanMany(&plan, 1, n, nullptr, 1, int(N), nullptr, 1, int(N), CUFFT_C2C, batch));
    auto go = [&] { CF(cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(dx), reinterpret_cast<cufftComplex*>(dref), CUFFT_FORWARD)); };
    go();
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(href.data(), dref, kPoints * 8, cudaMemcpyDeviceToHost));
    const double ms = median_ms(go);
    std::printf("{\"N\":%u,\"impl\":\"cufft_fp32\",\"path\":\"vendor\",\"median_ms\":%.4f,\"GBps\":%.1f,\"vs_cufft\":1.0}\n", N,
                ms, 16.0 * kPoints / ms / 1e6);
    run_tcfft<N, tcfft::FP32>("tcfft_fp32", ms);
    if constexpr (N >= 256) {
        run_tcfft<N, tcfft::FP16x3>("tcfft_fp16x3", ms);
        run_tcfft<N, tcfft::FP16>("tcfft_fp16", ms);
    }
    CF(cufftDestroy(plan));
}

int main() {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("# device %s sm_%d%d, %zu points per call, median of %d\n", p.name, p.major, p.minor, kPoints, kReps);
    CK(cudaMalloc(&dx, kPoints * 8));
    CK(cudaMalloc(&dy, kPoints * 8));
    CK(cudaMalloc(&dref, kPoints * 8));
    std::vector<float2> hx(kPoints);
    std::mt19937 rng(7);
    std::normal_distribution<float> g;
    for (auto& v : hx) v = {g(rng), g(rng)};
    CK(cudaMemcpy(dx, hx.data(), kPoints * 8, cudaMemcpyHostToDevice));
    href.resize(kPoints);
    hout.resize(kPoints);
    run_size<64>();
    run_size<256>();
    run_size<512>();
    run_size<1024>();
    run_size<2048>();
    run_size<4096>();
    return 0;
}
