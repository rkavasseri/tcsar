// tceig/kernels.h: ready-made kernels over the device-callable Block API.
//   phase_link_kernel  fused boxcar-window covariance -> coherence -> leading
//                      eigenvector -> unit phasors, one pixel per block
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

// One block per output pixel; window wr x wc, clamped inside the image.
// phases[pixel * N + date] = exp(j phi_date) (phi_0 = 0); lam[pixel] = lambda_1;
// iters[pixel] = iterations (negative if not converged). lam/iters may be null.
template <class EIG>
__global__ void __launch_bounds__(EIG::block_threads)
phase_link_kernel(const cf* __restrict__ stack, image img, unsigned wr, unsigned wc, int coherence,
                  std::size_t first_pixel, std::size_t pixels, cf* __restrict__ phases, float* __restrict__ lam,
                  int* __restrict__ iters) {
    extern __shared__ __attribute__((aligned(16))) unsigned char lds[];
    const std::size_t p = std::size_t(blockIdx.x);
    if (p >= pixels) return;
    const std::size_t pix = first_pixel + p;
    const unsigned r = unsigned(pix / img.cols), c = unsigned(pix % img.cols);
    const unsigned r0 = r < wr / 2 ? 0 : (r - wr / 2 + wr > img.rows ? img.rows - wr : r - wr / 2);
    const unsigned c0 = c < wc / 2 ? 0 : (c - wc / 2 + wc > img.cols ? img.cols - wc : c - wc / 2);
    const cf* base = stack + std::size_t(r0) * img.cols + c0;
    EIG::herk(lds, [&](unsigned date, unsigned w) {
        return base[date * img.date_stride + std::size_t(w / wc) * img.cols + (w % wc)];
    }, wr * wc);
    if (coherence) EIG::normalize_coherence(lds);
    const result res = EIG::solve(lds);
    EIG::store_phases(lds, phases + p * EIG::size);
    if (threadIdx.x == 0) {
        if (lam) lam[p] = EIG::eigenvalue(lds, 0);
        if (iters) iters[p] = res.converged ? int(res.iterations) : -int(res.iterations);
    }
}

// A: batch of N x N row-major Hermitian matrices (upper triangle read).
// vecs[b * K * N + k * N + i], vals[b * K + k]; iters as above (may be null).
template <class EIG>
__global__ void __launch_bounds__(EIG::block_threads)
matrix_kernel(const cf* __restrict__ A, std::size_t batch, cf* __restrict__ vecs, float* __restrict__ vals,
              int* __restrict__ iters) {
    extern __shared__ __attribute__((aligned(16))) unsigned char lds[];
    const std::size_t b = blockIdx.x;
    if (b >= batch) return;
    constexpr unsigned N = EIG::size, K = EIG::vectors;
    EIG::load_matrix(lds, A + b * N * N, N);
    const result res = EIG::solve(lds);
    EIG::store_vectors(lds, vecs + b * K * N);
    if (threadIdx.x < K) vals[b * K + threadIdx.x] = EIG::eigenvalue(lds, threadIdx.x);
    if (threadIdx.x == 0 && iters) iters[b] = res.converged ? int(res.iterations) : -int(res.iterations);
}

}  // namespace tceig
