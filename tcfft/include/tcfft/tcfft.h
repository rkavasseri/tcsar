// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcfft: device-callable FFT for matrix-core GPUs (AMD-first, portable).
//
// Two implementations behind one API, chosen by precision and size:
//   vector path (F1): Prec<FP32> / Prec<FP64>, N = 2^4..2^12. Radix-4/2
//     Stockham on vector units; LDS holds interleaved complex values.
//   matrix path (F2): Prec<FP16x3> / <BF16x3> / <FP16> / <BF16>,
//     N = 2^8..2^12. Radix-16 stages as complex GEMMs on Tensor/Matrix Cores
//     with per-tile block floating point; LDS holds planar fp32 + staging.
//     A low-precision Prec with N < 256 runs the FP32 vector path
//     (`uses_matrix_cores` is false), which is more accurate than requested.
//
//   using FFT = tcfft::Block<tcfft::Size<1024>, tcfft::Prec<tcfft::FP16x3>,
//                            tcfft::Dir<tcfft::Forward>>;
//   __global__ void k(const FFT::value_type* x, FFT::value_type* y, unsigned batch) {
//       extern __shared__ unsigned char lds[];
//       const unsigned first = blockIdx.x * FFT::ffts_per_block;
//       const unsigned valid = min(FFT::ffts_per_block, batch - first);
//       FFT::load(x + size_t(first) * FFT::size, lds, valid);
//       FFT::execute(lds);
//       /* fused op: FFT::get(lds, f, i) / FFT::set(lds, f, i, v);
//          __syncthreads() after writing */
//       FFT::store(lds, y + size_t(first) * FFT::size, valid);
//   }
//   launch with blockDim.x == FFT::block_threads, dynamic smem FFT::lds_bytes.
//
// Conventions: forward uses exp(-2*pi*i*n*k/N); inverse uses +, unnormalized
// (same as cuFFT/rocFFT). Blocks must be 1-D (threadIdx.x only). Input and
// output are always interleaved complex<float> (complex<double> for FP64).
#pragma once

#include <tccore/complex.h>
#include <tccore/config.h>

#include <type_traits>

#if !defined(TCFFT_NO_MATRIX)  // define to build the vector path only
#include "detail/matrix.h"
#endif
#include "detail/stockham.h"

#if !defined(TCCORE_GPU)
#include <vector>
#endif

namespace tcfft {

using tccore::arch;
using tccore::complex;

// ---- options ---------------------------------------------------------------
struct size_tag {};
struct prec_tag {};
struct dir_tag {};
struct ept_tag {};
struct waves_tag {};
struct fpb_tag {};
struct arch_tag {};

template <unsigned N> struct Size { using tag = size_tag; static constexpr unsigned value = N; };

// FP64/FP32: vector units. FP16x3/BF16x3: hi/lo split operands, three
// products per term (FP16x3 ~ 22-bit, BF16x3 ~ 16-bit significand).
// FP16/BF16: single 16-bit operand. TF32 is reserved (no CDNA4 equivalent).
struct FP64 {}; struct FP32 {}; struct TF32 {};
struct FP16x3 {}; struct BF16x3 {}; struct FP16 {}; struct BF16 {};
template <class P> struct Prec { using tag = prec_tag; using type = P; };

struct Forward {}; struct Inverse {};
template <class D> struct Dir { using tag = dir_tag; using type = D; };

// Vector path: complex elements held in registers per thread.
template <unsigned E> struct ElementsPerThread { using tag = ept_tag; static constexpr unsigned value = E; };
// Matrix path: waves (warps) cooperating on one FFT.
template <unsigned W> struct WavesPerFFT { using tag = waves_tag; static constexpr unsigned value = W; };
template <unsigned F> struct FFTsPerBlock { using tag = fpb_tag; static constexpr unsigned value = F; };
// Optional guard: compile error if the device pass targets another arch.
template <arch A> struct Arch { using tag = arch_tag; static constexpr arch value = A; };

namespace detail {
template <class Tag, class Default, class... Opts> struct find { using type = Default; };
template <class Tag, class Default, class O, class... Rest>
struct find<Tag, Default, O, Rest...> {
    using type = typename std::conditional<std::is_same<typename O::tag, Tag>::value, O,
                                           typename find<Tag, Default, Rest...>::type>::type;
};
template <class Tag, class... Opts> struct count;
template <class Tag> struct count<Tag> { static constexpr int value = 0; };
template <class Tag, class O, class... Rest> struct count<Tag, O, Rest...> {
    static constexpr int value = (std::is_same<typename O::tag, Tag>::value ? 1 : 0) + count<Tag, Rest...>::value;
};

template <class P> struct prec_traits {
    static_assert(sizeof(P) == 0, "Prec<TF32> is not implemented");
};
template <> struct prec_traits<FP64> { using real = double; static constexpr bool matrix = false; };
template <> struct prec_traits<FP32> { using real = float; static constexpr bool matrix = false; };
#if !defined(TCFFT_NO_MATRIX)
template <> struct prec_traits<FP16x3> { using real = float; using in = tccore::f16; static constexpr bool matrix = true, split = true; };
template <> struct prec_traits<FP16> { using real = float; using in = tccore::f16; static constexpr bool matrix = true, split = false; };
template <> struct prec_traits<BF16x3> { using real = float; using in = tccore::bf16; static constexpr bool matrix = true, split = true; };
template <> struct prec_traits<BF16> { using real = float; using in = tccore::bf16; static constexpr bool matrix = true, split = false; };
#else
template <> struct prec_traits<FP16x3> { static constexpr bool matrix = true; };
template <> struct prec_traits<FP16> { static constexpr bool matrix = true; };
template <> struct prec_traits<BF16x3> { static constexpr bool matrix = true; };
template <> struct prec_traits<BF16> { static constexpr bool matrix = true; };
#endif

constexpr unsigned ilog2(unsigned n) { return n <= 1 ? 0 : 1 + ilog2(n / 2); }
constexpr bool pow2(unsigned n) { return n && !(n & (n - 1)); }
constexpr unsigned default_ept(unsigned n) { return n < 8 ? n : 8; }
constexpr unsigned default_fpb(unsigned threads) { return threads >= 256 ? 1 : 256 / threads; }
constexpr unsigned min_u(unsigned a, unsigned b) { return a < b ? a : b; }

template <class... Opts> struct common {
    static_assert(count<size_tag, Opts...>::value == 1, "exactly one Size<N> is required");
    static_assert(count<size_tag, Opts...>::value + count<prec_tag, Opts...>::value + count<dir_tag, Opts...>::value +
                          count<ept_tag, Opts...>::value + count<waves_tag, Opts...>::value +
                          count<fpb_tag, Opts...>::value + count<arch_tag, Opts...>::value ==
                      static_cast<int>(sizeof...(Opts)),
                  "unknown or duplicated option");
    static constexpr unsigned size = find<size_tag, void, Opts...>::type::value;
    using precision = typename find<prec_tag, Prec<FP32>, Opts...>::type::type;
    using direction = typename find<dir_tag, Dir<Forward>, Opts...>::type::type;
    static constexpr bool is_forward = std::is_same<direction, Forward>::value;
    static constexpr arch target = find<arch_tag, Arch<arch::any>, Opts...>::type::value;
    static constexpr unsigned log2_size = ilog2(size);
    static_assert(pow2(size) && size >= 16 && size <= 4096, "tcfft supports N = 2^4 .. 2^12");

#if defined(TCCORE_GPU)
    __device__ static void check_arch() {
#if defined(TCCORE_DEVICE_PASS)
        static_assert(target == arch::any || target == tccore::compiled_arch(),
                      "tcfft::Arch<> does not match the architecture being compiled");
#endif
    }
#endif
};

// ===================================================================== vector path
template <class... Opts>
struct vector_block : common<Opts...> {
    using base = common<Opts...>;
    using base::is_forward;
    using base::log2_size;
    using base::size;
    static constexpr bool uses_matrix_cores = false;

    using real_type = typename prec_traits<typename base::precision>::real;
    using value_type = complex<real_type>;

    static constexpr unsigned elements_per_thread =
        find<ept_tag, ElementsPerThread<default_ept(size)>, Opts...>::type::value;
    static_assert(pow2(elements_per_thread) && elements_per_thread >= 4 && elements_per_thread <= size,
                  "ElementsPerThread must be a power of two in [4, N]");
    static constexpr unsigned threads_per_fft = size / elements_per_thread;
    static constexpr unsigned ffts_per_block =
        find<fpb_tag, FFTsPerBlock<default_fpb(threads_per_fft)>, Opts...>::type::value;
    static constexpr unsigned block_threads = threads_per_fft * ffts_per_block;
    static_assert(ffts_per_block >= 1 && block_threads <= 1024, "block exceeds 1024 threads");

    static constexpr bool has_radix2_stage = log2_size & 1;
    static constexpr unsigned stages = log2_size / 2 + (has_radix2_stage ? 1 : 0);
    static constexpr unsigned lds_bytes = ffts_per_block * size * sizeof(value_type);
    static constexpr unsigned shared_bytes = lds_bytes;

    template <unsigned R>
    TCCORE_HD static void read_phase(const value_type* s, unsigned local, unsigned ns,
                                     value_type (&reg)[elements_per_thread]) {
        stage_read<size, R, threads_per_fft, is_forward>(s, local, ns, reg);
    }
    template <unsigned R>
    TCCORE_HD static void write_phase(value_type* s, unsigned local, unsigned ns,
                                      const value_type (&reg)[elements_per_thread]) {
        stage_write<size, R, threads_per_fft>(s, local, ns, reg);
    }

    TCCORE_HD static value_type get(const void* lds, unsigned fft, unsigned i) {
        return static_cast<const value_type*>(lds)[fft * size + i];
    }
    TCCORE_HD static void set(void* lds, unsigned fft, unsigned i, value_type v) {
        static_cast<value_type*>(lds)[fft * size + i] = v;
    }

#if defined(TCCORE_GPU)
    __device__ static void load(const value_type* x, void* lds_raw, unsigned valid = ffts_per_block) {
        base::check_arch();
        auto* lds = static_cast<value_type*>(lds_raw);
        const unsigned n = valid * size;
        for (unsigned i = threadIdx.x; i < ffts_per_block * size; i += block_threads)
            lds[i] = i < n ? x[i] : value_type{0, 0};
        __syncthreads();
    }
    __device__ static void execute(void* lds_raw) {
        base::check_arch();
        const unsigned fft = threadIdx.x / threads_per_fft;
        const unsigned local = threadIdx.x % threads_per_fft;
        value_type* s = static_cast<value_type*>(lds_raw) + fft * size;
        value_type reg[elements_per_thread];
        unsigned ns = 1;
        if constexpr (has_radix2_stage) {
            read_phase<2>(s, local, ns, reg);
            __syncthreads();
            write_phase<2>(s, local, ns, reg);
            __syncthreads();
            ns = 2;
        }
#pragma unroll
        for (unsigned st = 0; st < log2_size / 2; ++st, ns *= 4) {
            read_phase<4>(s, local, ns, reg);
            __syncthreads();
            write_phase<4>(s, local, ns, reg);
            __syncthreads();
        }
    }
    __device__ static void store(const void* lds_raw, value_type* y, unsigned valid = ffts_per_block) {
        const auto* lds = static_cast<const value_type*>(lds_raw);
        const unsigned n = valid * size;
        for (unsigned i = threadIdx.x; i < n; i += block_threads) y[i] = lds[i];
    }
#else
    // Host emulation: each barrier is emulated by finishing every thread's
    // read phase before any write phase.
    static void emulate(value_type* data) {
        struct regs { value_type v[elements_per_thread]; };
        std::vector<regs> r(threads_per_fft);
        unsigned ns = 1;
        auto stage = [&](auto radix) {
            constexpr unsigned R = decltype(radix)::value;
            for (unsigned t = 0; t < threads_per_fft; ++t) read_phase<R>(data, t, ns, r[t].v);
            for (unsigned t = 0; t < threads_per_fft; ++t) write_phase<R>(data, t, ns, r[t].v);
            ns *= R;
        };
        if constexpr (has_radix2_stage) stage(std::integral_constant<unsigned, 2>{});
        for (unsigned s = 0; s < log2_size / 2; ++s) stage(std::integral_constant<unsigned, 4>{});
    }
#endif
};

// ===================================================================== matrix path
#if !defined(TCFFT_NO_MATRIX)
template <class... Opts>
struct matrix_block : common<Opts...> {
    using base = common<Opts...>;
    using base::is_forward;
    using base::log2_size;
    using base::size;
    using traits = prec_traits<typename base::precision>;
    using in_type = typename traits::in;
    static constexpr bool split = traits::split;
    static constexpr bool uses_matrix_cores = true;

    using real_type = float;
    using value_type = complex<float>;

    // Wave width of the matrix backend; the host emulator models 32-lane waves
    // for the vector tail but runs each tile as a single call.
    static constexpr unsigned wave = tccore::mma::lanes == 1 ? 32 : tccore::mma::lanes;
    static constexpr unsigned tile_lanes = tccore::mma::lanes;
    static constexpr unsigned tiles = size / 256;
    static constexpr unsigned radix16_stages = log2_size / 4;
    static constexpr unsigned tail_radix = 1u << (log2_size % 4);
    // Defaults from the T4 occupancy sweep (ACCURACY.md): as many waves as
    // tiles, bounded by the vector tail's butterfly count; 8 FFTs per block at N=256.
    static constexpr unsigned max_tail_waves = tail_radix > 1 ? (size / tail_radix) / wave : 16;
    static constexpr unsigned waves_per_fft =
        find<waves_tag, WavesPerFFT<min_u(min_u(tiles, 16), max_tail_waves)>, Opts...>::type::value;
    static_assert(pow2(waves_per_fft) && waves_per_fft <= tiles, "WavesPerFFT must be a power of two <= N/256");
    static constexpr unsigned tiles_per_wave = tiles / waves_per_fft;
    static constexpr unsigned threads_per_fft = waves_per_fft * wave;
    static constexpr unsigned ffts_per_block = find<fpb_tag, FFTsPerBlock<size == 256 ? 8 : 1>, Opts...>::type::value;
    static constexpr unsigned block_threads = threads_per_fft * ffts_per_block;
    static_assert(block_threads <= 1024, "block exceeds 1024 threads");

    using stage = matrix_stage<size, in_type, split, is_forward, tile_lanes>;
    using tail = planar_tail<size, (tail_radix > 1 ? tail_radix : 2), threads_per_fft, is_forward>;

    static constexpr unsigned staging_bytes = tiles * stage::tile_elems * 2;
    static constexpr unsigned fft_bytes = 8 * size + staging_bytes;
    static constexpr unsigned lds_bytes = ffts_per_block * fft_bytes;
    static constexpr unsigned shared_bytes = lds_bytes;

    TCCORE_HD static float* re_of(void* lds, unsigned fft) {
        return reinterpret_cast<float*>(static_cast<unsigned char*>(lds) + fft * fft_bytes);
    }
    TCCORE_HD static const float* re_of(const void* lds, unsigned fft) {
        return reinterpret_cast<const float*>(static_cast<const unsigned char*>(lds) + fft * fft_bytes);
    }
    TCCORE_HD static value_type get(const void* lds, unsigned fft, unsigned i) {
        const float* re = re_of(lds, fft);
        return {re[i], re[size + i]};
    }
    TCCORE_HD static void set(void* lds, unsigned fft, unsigned i, value_type v) {
        float* re = re_of(lds, fft);
        re[i] = v.re;
        re[size + i] = v.im;
    }

#if defined(TCCORE_GPU)
    __device__ static void load(const value_type* x, void* lds, unsigned valid = ffts_per_block) {
        base::check_arch();
        const unsigned n = valid * size;
        for (unsigned i = threadIdx.x; i < ffts_per_block * size; i += block_threads)
            set(lds, i / size, i % size, i < n ? x[i] : value_type{0, 0});
        __syncthreads();
    }
    __device__ static void execute(void* lds) {
        base::check_arch();
        const unsigned fft = threadIdx.x / threads_per_fft, tid = threadIdx.x % threads_per_fft;
        const unsigned wv = tid / wave, lane = tid % wave;
        float* re = re_of(lds, fft);
        float* im = re + size;
        in_type* stg = reinterpret_cast<in_type*>(im + size);
        unsigned ns = 1;
#pragma unroll 1
        for (unsigned s = 0; s < radix16_stages; ++s, ns *= 16) {
            float inv[tiles_per_wave];
#pragma unroll
            for (unsigned q = 0; q < tiles_per_wave; ++q)
                stage::prepare(re, im, stg, wv + q * waves_per_fft, ns, lane, inv[q]);
            __syncthreads();
#pragma unroll
            for (unsigned q = 0; q < tiles_per_wave; ++q) stage::compute(re, im, stg, wv + q * waves_per_fft, ns, inv[q]);
            __syncthreads();
        }
        if constexpr (tail_radix > 1) {
            complex<float> reg[tail::regs];
            tail::read(re, im, tid, ns, reg);
            __syncthreads();
            tail::write(re, im, tid, ns, reg);
            __syncthreads();
        }
    }
    __device__ static void store(const void* lds, value_type* y, unsigned valid = ffts_per_block) {
        const unsigned n = valid * size;
        for (unsigned i = threadIdx.x; i < n; i += block_threads) y[i] = get(lds, i / size, i % size);
    }
#else
    static void emulate(value_type* data) {
        std::vector<unsigned char> buf(fft_bytes + 32);
        void* lds = buf.data() + (32 - reinterpret_cast<std::uintptr_t>(buf.data()) % 32) % 32;
        for (unsigned i = 0; i < size; ++i) set(lds, 0, i, data[i]);
        float* re = re_of(lds, 0);
        float* im = re + size;
        in_type* stg = reinterpret_cast<in_type*>(im + size);
        unsigned ns = 1;
        for (unsigned s = 0; s < radix16_stages; ++s, ns *= 16) {
            float inv[tiles];
            for (unsigned t = 0; t < tiles; ++t) stage::prepare(re, im, stg, t, ns, 0, inv[t]);
            for (unsigned t = 0; t < tiles; ++t) stage::compute(re, im, stg, t, ns, inv[t]);
        }
        if constexpr (tail_radix > 1) {
            struct regs { complex<float> v[tail::regs]; };
            std::vector<regs> r(threads_per_fft);
            for (unsigned t = 0; t < threads_per_fft; ++t) tail::read(re, im, t, ns, r[t].v);
            for (unsigned t = 0; t < threads_per_fft; ++t) tail::write(re, im, t, ns, r[t].v);
        }
        for (unsigned i = 0; i < size; ++i) data[i] = get(lds, 0, i);
    }
#endif
};

template <class... Opts>
struct select_block {
    using c = common<Opts...>;
    static constexpr bool matrix = prec_traits<typename c::precision>::matrix && c::size >= 256;
    using type = typename std::conditional<matrix, matrix_block<Opts...>, vector_block<Opts...>>::type;
};
#else
template <class... Opts>
struct select_block {
    static_assert(!prec_traits<typename common<Opts...>::precision>::matrix, "matrix path disabled (TCFFT_NO_MATRIX)");
    using type = vector_block<Opts...>;
};
#endif
}  // namespace detail

template <class... Opts>
struct Block : detail::select_block<Opts...>::type {};

}  // namespace tcfft
