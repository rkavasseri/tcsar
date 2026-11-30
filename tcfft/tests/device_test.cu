// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Device test: (1) the launch wrapper for every F1 size/precision/direction
// with a ragged batch, and (2) a user-written kernel that calls the
// device-callable Block API with a fused op between transforms
// (forward FFT -> spectral multiply -> inverse FFT in one kernel).
// Builds with nvcc (CUDA) or hipcc/clang -x hip (AMD or NVIDIA).
#include <tcfft/launch.h>

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "common.h"
#include "guarantees.h"

using namespace tcfft_test;

#define CHECK(call)                                                                              \
    do {                                                                                         \
        auto e_ = (call);                                                                        \
        if (e_ != TCFFT_RT(Success)) {                                                           \
            std::printf("runtime error %s at %s:%d\n", TCFFT_RT(GetErrorString)(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

static int failures = 0;

template <class T>
struct device_buffer {
    T* p = nullptr;
    explicit device_buffer(std::size_t n) { CHECK(TCFFT_RT(Malloc)(&p, n * sizeof(T))); }
    ~device_buffer() { (void)TCFFT_RT(Free)(p); }
};

template <class P> const char* pname() { return std::is_same<P, tcfft::FP64>::value ? "fp64" : std::is_same<P, tcfft::FP32>::value ? "fp32" : std::is_same<P, tcfft::FP16x3>::value ? "fp16x3" : std::is_same<P, tcfft::BF16x3>::value ? "bf16x3" : std::is_same<P, tcfft::FP16>::value ? "fp16" : "bf16"; }

template <class FFT, class P>
void check_launch(input_kind kind) {
    using T = typename FFT::real_type;
    using V = typename FFT::value_type;
    constexpr unsigned n = FFT::size;
    const std::size_t batch = 3 * FFT::ffts_per_block + 1;  // ragged final block
    auto x = make_input<T>(kind, n, batch, 77 + n);
    std::vector<std::complex<T>> y(x.size());
    device_buffer<V> dx(x.size()), dy(x.size());
    CHECK(TCFFT_RT(Memcpy)(dx.p, x.data(), x.size() * sizeof(V), TCFFT_RT(MemcpyHostToDevice)));
    CHECK(tcfft::launch<FFT>(dx.p, dy.p, batch));
    CHECK(TCFFT_RT(DeviceSynchronize)());
    CHECK(TCFFT_RT(Memcpy)(y.data(), dy.p, y.size() * sizeof(V), TCFFT_RT(MemcpyDeviceToHost)));
    const stats s = compare(x, y, n, batch, FFT::is_forward);
    const bool ok = guarantee<P>::holds(s, n);
    failures += !ok;
    const double u = guarantee<P>::unit, lg = std::log2(double(n));
    std::printf("%s %-6s %5u %-4s %-12s %s rel_l2=%.2e (%.3f u*lgN) rel_max=%.2e (%.3f u*lgN) phase_max=%.2e\n",
                ok ? "ok  " : "FAIL", pname<P>(), n, FFT::is_forward ? "fwd" : "inv", name(kind),
                FFT::uses_matrix_cores ? "mma" : "vec", s.rel_l2, s.rel_l2 / (u * lg), s.rel_max, s.rel_max / (u * lg),
                s.phase_max);
}

template <unsigned N, class P, class D>
void check_size() {
    using FFT = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<D>>;
    for (auto kind : {input_kind::random_unit, input_kind::log_uniform_120db, input_kind::chirp}) check_launch<FFT, P>(kind);
}

template <class P, class D, unsigned... L>
void sweep(std::integer_sequence<unsigned, L...>) {
    (check_size<(1u << L), P, D>(), ...);
}

// ---- user kernel: the device-callable use case ---------------------------------
// Forward FFT -> spectral multiply -> inverse FFT in one kernel, written
// against the layout-independent get/set accessors so it works for both paths.
template <class Fwd, class Inv>
__global__ void __launch_bounds__(Fwd::block_threads)
fused_filter(const typename Fwd::value_type* x, const typename Fwd::value_type* h, typename Fwd::value_type* y,
             unsigned batch) {
    static_assert(Fwd::block_threads == Inv::block_threads && Fwd::lds_bytes == Inv::lds_bytes, "shared layout");
    extern __shared__ __attribute__((aligned(32))) unsigned char lds[];
    constexpr unsigned n = Fwd::size;
    const unsigned first = blockIdx.x * Fwd::ffts_per_block;
    const unsigned valid = min(Fwd::ffts_per_block, batch - first);
    Fwd::load(x + std::size_t(first) * n, lds, valid);
    Fwd::execute(lds);
    for (unsigned i = threadIdx.x; i < Fwd::ffts_per_block * n; i += Fwd::block_threads)
        Fwd::set(lds, i / n, i % n, Fwd::get(lds, i / n, i % n) * h[i % n]);  // h already scaled by 1/N
    __syncthreads();
    Inv::execute(lds);
    Inv::store(lds, y + std::size_t(first) * n, valid);
}

template <class P>
void check_fused() {
    constexpr unsigned n = 1024;
    using Fwd = tcfft::Block<tcfft::Size<n>, tcfft::Prec<P>, tcfft::Dir<tcfft::Forward>>;
    using Inv = tcfft::Block<tcfft::Size<n>, tcfft::Prec<P>, tcfft::Dir<tcfft::Inverse>>;
    const unsigned batch = 5 * Fwd::ffts_per_block + 3;
    auto x = make_input<float>(input_kind::random_unit, n, batch, 4242);
    auto hsig = make_input<float>(input_kind::chirp, n, 1, 1);
    std::vector<ref_t> H(n);
    for (unsigned i = 0; i < n; ++i) H[i] = ref_t(hsig[i].real(), hsig[i].imag());
    reference_fft(H, true);
    std::vector<std::complex<float>> hspec(n);
    for (unsigned i = 0; i < n; ++i) {
        H[i] /= static_cast<long double>(n);
        hspec[i] = {float(H[i].real()), float(H[i].imag())};
        H[i] = ref_t(hspec[i].real(), hspec[i].imag());
    }
    std::vector<std::complex<float>> y(x.size());
    device_buffer<typename Fwd::value_type> dx(x.size()), dh(n), dy(x.size());
    CHECK(TCFFT_RT(Memcpy)(dx.p, x.data(), x.size() * 8, TCFFT_RT(MemcpyHostToDevice)));
    CHECK(TCFFT_RT(Memcpy)(dh.p, hspec.data(), n * 8, TCFFT_RT(MemcpyHostToDevice)));
    auto kernel = fused_filter<Fwd, Inv>;
    if (Fwd::lds_bytes > 48 * 1024)
        CHECK(TCFFT_RT(FuncSetAttribute)(reinterpret_cast<const void*>(kernel),
                                         TCFFT_RT(FuncAttributeMaxDynamicSharedMemorySize), int(Fwd::lds_bytes)));
    const unsigned blocks = (batch + Fwd::ffts_per_block - 1) / Fwd::ffts_per_block;
    kernel<<<blocks, Fwd::block_threads, Fwd::lds_bytes>>>(dx.p, dh.p, dy.p, batch);
    CHECK(TCFFT_RT(GetLastError)());
    CHECK(TCFFT_RT(DeviceSynchronize)());
    CHECK(TCFFT_RT(Memcpy)(y.data(), dy.p, y.size() * 8, TCFFT_RT(MemcpyDeviceToHost)));
    double worst = 0;
    for (unsigned b = 0; b < batch; ++b) {
        std::vector<ref_t> r(n);
        for (unsigned i = 0; i < n; ++i) r[i] = ref_t(x[b * n + i].real(), x[b * n + i].imag());
        reference_fft(r, true);
        for (unsigned i = 0; i < n; ++i) r[i] *= H[i];
        reference_fft(r, false);
        long double e = 0, d = 0;
        for (unsigned i = 0; i < n; ++i) {
            e += std::norm(ref_t(y[b * n + i].real(), y[b * n + i].imag()) - r[i]);
            d += std::norm(r[i]);
        }
        worst = std::max(worst, double(std::sqrt(e / d)));
    }
    // Two transforms plus one fp32 multiply.
    const double bound = 2 * guarantee<P>::l2_c * guarantee<P>::unit * std::log2(double(n)) + 2 * 1.2e-7;
    const bool ok = worst <= bound;
    failures += !ok;
    std::printf("%s %-6s fused fwd->multiply->inv in one user kernel (%s), N=%u batch=%u: rel_l2=%.2e (bound %.2e)\n",
                ok ? "ok  " : "FAIL", pname<P>(), Fwd::uses_matrix_cores ? "mma" : "vec", n, batch, worst, bound);
}

int main() {
    int dev = 0;
    CHECK(TCFFT_RT(GetDevice)(&dev));
#if defined(TCCORE_BACKEND_HIP)
    hipDeviceProp_t prop{};
#else
    cudaDeviceProp prop{};
#endif
    CHECK(TCFFT_RT(GetDeviceProperties)(&prop, dev));
    std::printf("device: %s, warp/wave size %d\n", prop.name, prop.warpSize);
    using sizes = std::integer_sequence<unsigned, 4, 5, 6, 7, 8, 9, 10, 11, 12>;
    sweep<tcfft::FP32, tcfft::Forward>(sizes{});
    sweep<tcfft::FP32, tcfft::Inverse>(sizes{});
    sweep<tcfft::FP64, tcfft::Forward>(sizes{});
    sweep<tcfft::FP64, tcfft::Inverse>(sizes{});
    using msizes = std::integer_sequence<unsigned, 8, 9, 10, 11, 12>;
    sweep<tcfft::FP16x3, tcfft::Forward>(msizes{});
    sweep<tcfft::FP16x3, tcfft::Inverse>(msizes{});
    sweep<tcfft::FP16, tcfft::Forward>(msizes{});
    sweep<tcfft::FP16, tcfft::Inverse>(msizes{});
#if defined(TCFFT_TEST_BF16)  // needs bf16 matrix units (sm_80+, gfx90a+)
    sweep<tcfft::BF16x3, tcfft::Forward>(msizes{});
    sweep<tcfft::BF16x3, tcfft::Inverse>(msizes{});
    sweep<tcfft::BF16, tcfft::Forward>(msizes{});
#endif
    check_fused<tcfft::FP32>();
    check_fused<tcfft::FP16x3>();
    std::printf(failures ? "%d FAILURES\n" : "all device checks passed\n", failures);
    return failures ? 1 : 0;
}
