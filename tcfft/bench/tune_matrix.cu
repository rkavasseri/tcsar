// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Occupancy sweep for the matrix path: FFTsPerBlock / WavesPerFFT vs cuFFT.
#include <cufft.h>
#include <tcfft/launch.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#define CK(x) do { auto e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
constexpr std::size_t kPoints = std::size_t(1) << 24;
float2 *dx, *dy;

template <class F>
double median_ms(F&& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) f();
    std::vector<float> t;
    for (int i = 0; i < 21; ++i) {
        CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
template <unsigned N>
double cufft_ms() {
    cufftHandle p; int n[1] = {int(N)};
    cufftPlanMany(&p, 1, n, nullptr, 1, N, nullptr, 1, N, CUFFT_C2C, int(kPoints / N));
    const double ms = median_ms([&] { cufftExecC2C(p, (cufftComplex*)dx, (cufftComplex*)dy, CUFFT_FORWARD); });
    cufftDestroy(p);
    return ms;
}
template <unsigned N, class P, unsigned W, unsigned F>
void run(double ref, const char* label) {
    using FFT = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::WavesPerFFT<W>, tcfft::FFTsPerBlock<F>>;
    using V = typename FFT::value_type;
    const double ms = median_ms([&] { CK(tcfft::launch<FFT>((V*)dx, (V*)dy, kPoints / N)); });
    std::printf("{\"N\":%u,\"impl\":\"%s\",\"waves\":%u,\"ffts_per_block\":%u,\"threads\":%u,\"lds\":%u,\"ms\":%.4f,\"vs_cufft\":%.3f}\n",
                N, label, W, F, FFT::block_threads, FFT::lds_bytes, ms, ref / ms);
}
template <unsigned N, unsigned W, unsigned F>
void both(double ref) { run<N, tcfft::FP16x3, W, F>(ref, "fp16x3"); run<N, tcfft::FP16, W, F>(ref, "fp16"); }

int main() {
    CK(cudaMalloc(&dx, kPoints * 8)); CK(cudaMalloc(&dy, kPoints * 8));
    CK(cudaMemset(dx, 0, kPoints * 8));
    { const double r = cufft_ms<256>();  both<256, 1, 1>(r); both<256, 1, 4>(r); both<256, 1, 8>(r); }
    { const double r = cufft_ms<512>();  both<512, 2, 1>(r); both<512, 2, 2>(r); both<512, 1, 4>(r); both<512, 2, 4>(r); }
    { const double r = cufft_ms<1024>(); both<1024, 4, 1>(r); both<1024, 2, 2>(r); both<1024, 4, 2>(r); }
    { const double r = cufft_ms<2048>(); both<2048, 4, 1>(r); both<2048, 8, 1>(r); }
    { const double r = cufft_ms<4096>(); both<4096, 4, 1>(r); both<4096, 8, 1>(r); both<4096, 16, 1>(r); }
}
