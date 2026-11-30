// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcsar/fastconv.h (K3): fused overlap-save fast convolution, e.g. SAR/radar
// range (pulse) compression, in ONE kernel per call:
//   gather segment -> FFT -> multiply by filter spectrum -> IFFT -> scatter
// using tcfft's device-callable Block API. Vendor libraries on AMD cannot do
// this: rocFFT/hipFFT transforms are host-launched, so the unfused pipeline
// makes several round trips through HBM.
//
// Definition, per row (x zero outside [0, nx)):
//   y[n] = sum_{k=0}^{taps-1} h[k] * x[n + offset - k],   n in [0, ny)
// offset = 0, ny = nx + taps - 1   -> full linear convolution
// offset = taps - 1, ny = nx       -> matched-filter output aligned to the
//                                     target position when h = conj(reverse(chirp))
#pragma once

#include <tcfft/tcfft.h>

#include <cstddef>

namespace tcsar::fastconv {

using tcfft::complex;

struct geometry {
    unsigned nx;    // input samples per row
    unsigned ny;    // output samples per row
    int offset;     // see definition above
    unsigned taps;  // filter length L (<= N)
};

// Overlap-save with transform size N: each segment yields V = N - L + 1 outputs.
TCCORE_HD inline unsigned valid_per_segment(unsigned n, unsigned taps) { return n - taps + 1; }
TCCORE_HD inline unsigned segments_per_row(const geometry& g, unsigned n) {
    const unsigned v = valid_per_segment(n, g.taps);
    return (g.ny + v - 1) / v;
}
// Input sample feeding position i of segment s (may be outside [0, nx)).
TCCORE_HD inline long long input_index(const geometry& g, unsigned n, unsigned s, unsigned i) {
    return (long long)s * valid_per_segment(n, g.taps) + g.offset - (long long)(g.taps - 1) + i;
}

#if defined(TCCORE_GPU)
// One block handles Fwd::ffts_per_block segments (consecutive jobs; job =
// row * segments + segment). hspec = FFT_N(h zero-padded) / N, fp32.
template <class Fwd, class Inv>
__global__ void __launch_bounds__(Fwd::block_threads)
overlap_save_kernel(const complex<float>* x, std::size_t x_stride, const complex<float>* hspec, complex<float>* y,
                    std::size_t y_stride, geometry g, unsigned rows) {
    static_assert(Fwd::size == Inv::size && Fwd::lds_bytes == Inv::lds_bytes &&
                      Fwd::block_threads == Inv::block_threads && Fwd::is_forward && !Inv::is_forward,
                  "Fwd/Inv must be matching forward/inverse Blocks");
    extern __shared__ __attribute__((aligned(32))) unsigned char lds[];
    constexpr unsigned N = Fwd::size, F = Fwd::ffts_per_block, T = Fwd::block_threads;
    const unsigned segs = segments_per_row(g, N), V = valid_per_segment(N, g.taps);
    const std::size_t jobs = std::size_t(segs) * rows, first = std::size_t(blockIdx.x) * F;

    for (unsigned i = threadIdx.x; i < F * N; i += T) {
        const unsigned f = i / N, n = i % N;
        const std::size_t job = first + f;
        complex<float> v{0, 0};
        if (job < jobs) {
            const unsigned row = unsigned(job / segs), s = unsigned(job % segs);
            const long long idx = input_index(g, N, s, n);
            if (idx >= 0 && idx < (long long)g.nx) v = x[row * x_stride + std::size_t(idx)];
        }
        Fwd::set(lds, f, n, v);
    }
    __syncthreads();
    Fwd::execute(lds);
    for (unsigned i = threadIdx.x; i < F * N; i += T) Fwd::set(lds, i / N, i % N, Fwd::get(lds, i / N, i % N) * hspec[i % N]);
    __syncthreads();
    Inv::execute(lds);
    for (unsigned i = threadIdx.x; i < F * V; i += T) {
        const unsigned f = i / V, v = i % V;
        const std::size_t job = first + f;
        if (job >= jobs) continue;
        const unsigned row = unsigned(job / segs), s = unsigned(job % segs), o = s * V + v;
        if (o < g.ny) y[row * y_stride + o] = Inv::get(lds, f, v + g.taps - 1);
    }
}

#if !defined(TCSAR_KERNELS_ONLY)  // host wrappers need the CUDA/HIP runtime API
}  // namespace tcsar::fastconv
#include <tcfft/launch.h>
namespace tcsar::fastconv {

namespace detail {
__global__ void pad_scale(const complex<float>* h, unsigned taps, unsigned n, complex<float>* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i < taps ? h[i] : complex<float>{0, 0};
}
__global__ void scale(complex<float>* a, unsigned n, float s) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = complex<float>{a[i].re * s, a[i].im * s};
}
}  // namespace detail

// Fused range compressor: transform size N, precision P (FP32, FP16x3, ...).
// The filter spectrum is always computed with the FP32 vector path.
template <unsigned N, class P>
struct compressor {
    using Fwd = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Forward>>;
    using Inv = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<tcfft::Inverse>>;
    using Spec = tcfft::Block<tcfft::Size<N>, tcfft::Prec<tcfft::FP32>, tcfft::Dir<tcfft::Forward>>;

    // h: device pointer, taps <= N. hspec: device buffer of N values.
    static tcfft::error_t prepare(const complex<float>* h, unsigned taps, complex<float>* hspec, tcfft::stream_t st = 0) {
        detail::pad_scale<<<(N + 255) / 256, 256, 0, st>>>(h, taps, N, hspec);
        const auto e = tcfft::launch<Spec>(hspec, hspec, 1, st);
        if (e != TCFFT_RT(Success)) return e;
        detail::scale<<<(N + 255) / 256, 256, 0, st>>>(hspec, N, 1.0f / float(N));
        return TCFFT_RT(GetLastError)();
    }

    static tcfft::error_t run(const complex<float>* x, std::size_t x_stride, const complex<float>* hspec,
                              complex<float>* y, std::size_t y_stride, geometry g, unsigned rows,
                              tcfft::stream_t st = 0) {
        if (g.taps == 0 || g.taps > N) return TCFFT_RT(ErrorInvalidValue);
        auto kernel = overlap_save_kernel<Fwd, Inv>;
        if (Fwd::lds_bytes > 48 * 1024) {
            const auto e = TCFFT_RT(FuncSetAttribute)(reinterpret_cast<const void*>(kernel),
                                                      TCFFT_RT(FuncAttributeMaxDynamicSharedMemorySize),
                                                      int(Fwd::lds_bytes));
            if (e != TCFFT_RT(Success)) return e;
        }
        const std::size_t jobs = std::size_t(segments_per_row(g, N)) * rows;
        const std::size_t blocks = (jobs + Fwd::ffts_per_block - 1) / Fwd::ffts_per_block;
        kernel<<<dim3(unsigned(blocks)), dim3(Fwd::block_threads), Fwd::lds_bytes, st>>>(x, x_stride, hspec, y, y_stride,
                                                                                          g, rows);
        return TCFFT_RT(GetLastError)();
    }
};
#endif  // !TCSAR_KERNELS_ONLY
#endif  // TCCORE_GPU

}  // namespace tcsar::fastconv
