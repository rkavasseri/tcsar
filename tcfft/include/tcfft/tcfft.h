// tcfft: device-callable FFT for matrix-core GPUs (AMD-first, portable).
//
// F1 milestone: vector-unit (SIMT) C2C 1-D FFT, sizes 2^4..2^12, FP32/FP64.
// This path is the correctness baseline that the matrix-core paths (F2) are
// measured against. It uses no lane shuffles, so it is independent of
// wave64 vs warp32.
//
//   using FFT = tcfft::Block<tcfft::Size<1024>, tcfft::Prec<tcfft::FP32>,
//                            tcfft::Dir<tcfft::Forward>>;
//   __global__ void k(const FFT::value_type* x, FFT::value_type* y, unsigned batch) {
//       extern __shared__ unsigned char raw[];
//       auto* lds = reinterpret_cast<FFT::value_type*>(raw);
//       const unsigned first = blockIdx.x * FFT::ffts_per_block;
//       const unsigned valid = min(FFT::ffts_per_block, batch - first);
//       FFT::load(x + size_t(first) * FFT::size, lds, valid);
//       FFT::execute(lds);
//       /* fused op on lds[...] here; __syncthreads() if it writes lds */
//       FFT::store(lds, y + size_t(first) * FFT::size, valid);
//   }
//   launch with blockDim.x == FFT::block_threads, dynamic smem FFT::lds_bytes.
//
// Conventions: forward uses exp(-2*pi*i*n*k/N); inverse uses +, unnormalized
// (same as cuFFT/rocFFT). Blocks must be 1-D (threadIdx.x only).
#pragma once

#include <tccore/complex.h>
#include <tccore/config.h>

#include <type_traits>

#include "detail/stockham.h"

namespace tcfft {

using tccore::complex;
using tccore::arch;

// ---- options ---------------------------------------------------------------
struct size_tag {};
struct prec_tag {};
struct dir_tag {};
struct ept_tag {};
struct fpb_tag {};
struct arch_tag {};

template <unsigned N> struct Size { using tag = size_tag; static constexpr unsigned value = N; };

// Precision tags. F1 implements FP64 and FP32; the others arrive with the
// matrix-core path (F2) and are rejected at compile time until then.
struct FP64 {}; struct FP32 {}; struct TF32 {};
struct FP16x3 {}; struct BF16x3 {}; struct FP16 {}; struct BF16 {};
template <class P> struct Prec { using tag = prec_tag; using type = P; };

struct Forward {}; struct Inverse {};
template <class D> struct Dir { using tag = dir_tag; using type = D; };

// Complex elements held in registers per thread (power of two, >= 4).
// Threads per FFT = Size / ElementsPerThread.
template <unsigned E> struct ElementsPerThread { using tag = ept_tag; static constexpr unsigned value = E; };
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
template <class P> struct real_of {
    static_assert(sizeof(P) == 0, "tcfft F1 implements Prec<FP32> and Prec<FP64> only; split/low precision is F2");
};
template <> struct real_of<FP32> { using type = float; };
template <> struct real_of<FP64> { using type = double; };

constexpr unsigned ilog2(unsigned n) { return n <= 1 ? 0 : 1 + ilog2(n / 2); }
constexpr bool pow2(unsigned n) { return n && !(n & (n - 1)); }
constexpr unsigned default_ept(unsigned n) { return n < 8 ? n : 8; }
constexpr unsigned default_fpb(unsigned threads) { return threads >= 256 ? 1 : 256 / threads; }
}  // namespace detail

// ---- block FFT ---------------------------------------------------------------
template <class... Opts>
struct Block {
    static_assert(detail::count<size_tag, Opts...>::value == 1, "exactly one Size<N> is required");
    static_assert(detail::count<size_tag, Opts...>::value + detail::count<prec_tag, Opts...>::value +
                      detail::count<dir_tag, Opts...>::value + detail::count<ept_tag, Opts...>::value +
                      detail::count<fpb_tag, Opts...>::value + detail::count<arch_tag, Opts...>::value ==
                      static_cast<int>(sizeof...(Opts)),
                  "unknown or duplicated option");

    static constexpr unsigned size = detail::find<size_tag, void, Opts...>::type::value;
    using precision = typename detail::find<prec_tag, Prec<FP32>, Opts...>::type::type;
    using direction = typename detail::find<dir_tag, Dir<Forward>, Opts...>::type::type;
    static constexpr bool is_forward = std::is_same<direction, Forward>::value;
    static constexpr arch target = detail::find<arch_tag, Arch<arch::any>, Opts...>::type::value;

    using real_type = typename detail::real_of<precision>::type;
    using value_type = complex<real_type>;

    static_assert(detail::pow2(size) && size >= 16 && size <= 4096, "F1 supports N = 2^4 .. 2^12");

    static constexpr unsigned elements_per_thread =
        detail::find<ept_tag, ElementsPerThread<detail::default_ept(size)>, Opts...>::type::value;
    static_assert(detail::pow2(elements_per_thread) && elements_per_thread >= 4 && elements_per_thread <= size,
                  "ElementsPerThread must be a power of two in [4, N]");

    static constexpr unsigned threads_per_fft = size / elements_per_thread;
    static constexpr unsigned ffts_per_block =
        detail::find<fpb_tag, FFTsPerBlock<detail::default_fpb(threads_per_fft)>, Opts...>::type::value;
    static constexpr unsigned block_threads = threads_per_fft * ffts_per_block;
    static_assert(ffts_per_block >= 1 && block_threads <= 1024, "block exceeds 1024 threads");

    static constexpr unsigned log2_size = detail::ilog2(size);
    static constexpr bool has_radix2_stage = log2_size & 1;
    static constexpr unsigned stages = log2_size / 2 + (has_radix2_stage ? 1 : 0);
    static constexpr unsigned lds_bytes = ffts_per_block * size * sizeof(value_type);
    static constexpr unsigned shared_bytes = lds_bytes;  // CUDA spelling

    // Host emulation entry points: one "thread" of one stage phase.
    template <unsigned R>
    TCCORE_HD static void read_phase(const value_type* s, unsigned local, unsigned ns,
                                     value_type (&reg)[elements_per_thread]) {
        detail::stage_read<size, R, threads_per_fft, is_forward>(s, local, ns, reg);
    }
    template <unsigned R>
    TCCORE_HD static void write_phase(value_type* s, unsigned local, unsigned ns,
                                      const value_type (&reg)[elements_per_thread]) {
        detail::stage_write<size, R, threads_per_fft>(s, local, ns, reg);
    }

#if defined(TCCORE_GPU)
    // Copy `valid` contiguous FFTs from global x into lds; slots past `valid`
    // are zeroed. Ends with a block barrier. All block threads must call.
    TCCORE_DEVICE static void load(const value_type* x, value_type* lds, unsigned valid = ffts_per_block) {
        check_arch();
        const unsigned n = valid * size;
        for (unsigned i = threadIdx.x; i < ffts_per_block * size; i += block_threads)
            lds[i] = i < n ? x[i] : value_type{0, 0};
        __syncthreads();
    }

    // In-place FFT of every slot in lds. Starts and ends with lds consistent
    // across the block. All block threads must call.
    TCCORE_DEVICE static void execute(value_type* lds) {
        check_arch();
        const unsigned fft = threadIdx.x / threads_per_fft;
        const unsigned local = threadIdx.x % threads_per_fft;
        value_type* s = lds + fft * size;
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

    // Copy the first `valid` FFTs from lds to global y. If code between
    // execute() and store() wrote lds, it must __syncthreads() first.
    TCCORE_DEVICE static void store(const value_type* lds, value_type* y, unsigned valid = ffts_per_block) {
        const unsigned n = valid * size;
        for (unsigned i = threadIdx.x; i < n; i += block_threads) y[i] = lds[i];
    }

  private:
    TCCORE_DEVICE static void check_arch() {
#if defined(TCCORE_DEVICE_PASS)
        static_assert(target == arch::any || target == tccore::compiled_arch(),
                      "tcfft::Arch<> does not match the architecture being compiled");
#endif
    }
#endif  // TCCORE_GPU
};

}  // namespace tcfft
