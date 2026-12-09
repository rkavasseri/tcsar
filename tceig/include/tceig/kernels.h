// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tceig/kernels.h: ready-made kernels over the device-callable Block API.
//   phase_link_kernel  fused boxcar-window covariance -> coherence -> leading
//                      eigenvector -> unit phasors; EIG::problems pixels per block
//   matrix_kernel      batched leading-K eigenpairs of given Hermitian matrices
#pragma once

#include <cstddef>

#include "tceig.h"

namespace tceig {

// Image stack layout: stack[date * date_stride + row * cols + col].
struct image {
    unsigned rows, cols;
    std::size_t date_stride;
};

// Kernel resource bounds: max threads per block, plus (AMD) a minimum
// waves-per-SIMD target that caps register use.
#if defined(TCCORE_BACKEND_HIP)
#define TCEIG_BOUNDS(EIG) \
    __attribute__((amdgpu_flat_work_group_size(1, EIG::block_threads), amdgpu_waves_per_eu(EIG::min_waves_per_eu)))
#else
#define TCEIG_BOUNDS(EIG) __launch_bounds__(EIG::block_threads)
#endif

// Blocks needed for a batch.
template <class EIG>
constexpr std::size_t blocks_for(std::size_t batch) {
    return (batch + EIG::problems - 1) / EIG::problems;
}

// EIG::problems pixels per block; window wr x wc, clamped inside the image.
// phases[pixel * N + date] = exp(j phi_date) (phi_0 = 0); lam[pixel] = lambda_1;
// iters[pixel] = iterations (negative if not converged). lam/iters may be null.
// max_iter / tol (tol <= 0: EIG::default_tol) are for accuracy sweeps.
template <class EIG>
__global__ void TCEIG_BOUNDS(EIG)
phase_link_kernel(const cf* __restrict__ stack, image img, unsigned wr, unsigned wc, int coherence,
                  std::size_t first_pixel, std::size_t pixels, cf* __restrict__ phases, float* __restrict__ lam,
                  int* __restrict__ iters, unsigned max_iter = 200, float tol = 0.0f) {
    extern __shared__ __attribute__((aligned(32))) unsigned char lds[];
    constexpr unsigned P = EIG::problems;
    const std::size_t p0 = std::size_t(blockIdx.x) * P;
    if (p0 >= pixels) return;
    const unsigned valid = pixels - p0 < P ? unsigned(pixels - p0) : P;
    auto load = [&](unsigned p, unsigned date, unsigned w) {
        const std::size_t pix = first_pixel + p0 + p;
        const unsigned r = unsigned(pix / img.cols), c = unsigned(pix % img.cols);
        const unsigned r0 = r < wr / 2 ? 0 : (r - wr / 2 + wr > img.rows ? img.rows - wr : r - wr / 2);
        const unsigned c0 = c < wc / 2 ? 0 : (c - wc / 2 + wc > img.cols ? img.cols - wc : c - wc / 2);
        return stack[date * img.date_stride + std::size_t(r0 + w / wc) * img.cols + c0 + (w % wc)];
    };
    EIG::herk(lds, load, wr * wc, valid);
    if (coherence) EIG::normalize_coherence(lds);
    EIG::solve(lds, max_iter, tol > 0.0f ? tol : EIG::default_tol, valid);
    EIG::store_phases(lds, phases + p0 * EIG::size, valid);
    const unsigned p = threadIdx.x / EIG::group_threads, t = threadIdx.x % EIG::group_threads;
    if (t == 0 && p < valid) {
        const result res = EIG::status(lds, p);
        if (lam) lam[p0 + p] = EIG::eigenvalue(lds, p, 0);
        const bool ok = res.converged && (!EIG::certify || res.certified);
        if (iters) iters[p0 + p] = ok ? int(res.iterations) : -int(res.iterations);
    }
}

// A: batch of N x N row-major Hermitian matrices (upper triangle read).
// vecs[b * K * N + k * N + i], vals[b * K + k]; iters as above (may be null).
template <class EIG>
__global__ void TCEIG_BOUNDS(EIG)
matrix_kernel(const cf* __restrict__ A, std::size_t batch, cf* __restrict__ vecs, float* __restrict__ vals,
              int* __restrict__ iters) {
    extern __shared__ __attribute__((aligned(32))) unsigned char lds[];
    constexpr unsigned N = EIG::size, K = EIG::vectors, P = EIG::problems;
    const std::size_t b0 = std::size_t(blockIdx.x) * P;
    if (b0 >= batch) return;
    const unsigned valid = batch - b0 < P ? unsigned(batch - b0) : P;
    EIG::load_matrix(lds, A + b0 * N * N, N, std::size_t(N) * N, valid);
    EIG::solve(lds, 200, EIG::default_tol, valid);
    EIG::store_vectors(lds, vecs + b0 * K * N, valid);
    const unsigned p = threadIdx.x / EIG::group_threads, t = threadIdx.x % EIG::group_threads;
    if (p < valid) {
        if (t < K) vals[(b0 + p) * K + t] = EIG::eigenvalue(lds, p, t);
        if (t == 0 && iters) {
            const result res = EIG::status(lds, p);
            const bool ok = res.converged && (!EIG::certify || res.certified);
            iters[b0 + p] = ok ? int(res.iterations) : -int(res.iterations);
        }
    }
}

#if !defined(TCEIG_KERNELS_ONLY)
// Opt in to more than 48 KiB of dynamic LDS when a configuration needs it
// (required on NVIDIA; harmless on AMD). Call once before launching.
#if defined(TCCORE_BACKEND_HIP)
#define TCEIG_RT(x) hip##x
#else
#define TCEIG_RT(x) cuda##x
#endif
template <class EIG>
inline TCEIG_RT(Error_t) configure() {
    if (EIG::lds_bytes <= 48 * 1024) return TCEIG_RT(Success);
    TCEIG_RT(Error_t) e = TCEIG_RT(FuncSetAttribute)(reinterpret_cast<const void*>(&phase_link_kernel<EIG>),
                                                      TCEIG_RT(FuncAttributeMaxDynamicSharedMemorySize), int(EIG::lds_bytes));
    if (e != TCEIG_RT(Success)) return e;
    return TCEIG_RT(FuncSetAttribute)(reinterpret_cast<const void*>(&matrix_kernel<EIG>),
                                      TCEIG_RT(FuncAttributeMaxDynamicSharedMemorySize), int(EIG::lds_bytes));
}
#endif

}  // namespace tceig
