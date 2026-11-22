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

template <class FFT>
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
    const bool ok = within_guarantee<T>(s, n);
    failures += !ok;
    const double eps = std::numeric_limits<T>::epsilon(), lg = std::log2(double(n));
    std::printf("%s %-5s %5u %-4s %-12s rel_l2=%.2e (%.3f eps*lgN) rel_max=%.2e (%.3f eps*lgN) phase_max=%.2e\n",
                ok ? "ok  " : "FAIL", sizeof(T) == 4 ? "fp32" : "fp64", n, FFT::is_forward ? "fwd" : "inv",
                name(kind), s.rel_l2, s.rel_l2 / (eps * lg), s.rel_max, s.rel_max / (eps * lg), s.phase_max);
}

template <unsigned N, class P, class D>
void check_size() {
    using FFT = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<D>>;
    for (auto kind : {input_kind::random_unit, input_kind::log_uniform_120db, input_kind::chirp}) check_launch<FFT>(kind);
}

template <class P, class D, unsigned... L>
void sweep(std::integer_sequence<unsigned, L...>) {
    (check_size<(1u << L), P, D>(), ...);
}

// ---- user kernel: the device-callable use case ---------------------------------
constexpr unsigned kConvN = 1024;
using Fwd = tcfft::Block<tcfft::Size<kConvN>, tcfft::Prec<tcfft::FP32>, tcfft::Dir<tcfft::Forward>>;
using Inv = tcfft::Block<tcfft::Size<kConvN>, tcfft::Prec<tcfft::FP32>, tcfft::Dir<tcfft::Inverse>>;
static_assert(Fwd::block_threads == Inv::block_threads && Fwd::lds_bytes == Inv::lds_bytes, "shared layout");

__global__ void __launch_bounds__(Fwd::block_threads)
fused_filter(const Fwd::value_type* x, const Fwd::value_type* h, Fwd::value_type* y, unsigned batch) {
    extern __shared__ unsigned char raw[];
    auto* lds = reinterpret_cast<Fwd::value_type*>(raw);
    const unsigned first = blockIdx.x * Fwd::ffts_per_block;
    const unsigned valid = min(Fwd::ffts_per_block, batch - first);
    Fwd::load(x + std::size_t(first) * kConvN, lds, valid);
    Fwd::execute(lds);
    for (unsigned i = threadIdx.x; i < Fwd::ffts_per_block * kConvN; i += Fwd::block_threads) {
        const auto H = h[i % kConvN];  // filter spectrum, already scaled by 1/N
        lds[i] = lds[i] * H;
    }
    __syncthreads();
    Inv::execute(lds);
    Inv::store(lds, y + std::size_t(first) * kConvN, valid);
}

void check_fused() {
    constexpr unsigned n = kConvN;
    const unsigned batch = 5 * Fwd::ffts_per_block + 3;
    auto x = make_input<float>(input_kind::random_unit, n, batch, 4242);
    auto hsig = make_input<float>(input_kind::chirp, n, 1, 1);
    // Reference: circular convolution via the long-double reference FFT.
    std::vector<ref_t> H(n);
    for (unsigned i = 0; i < n; ++i) H[i] = ref_t(hsig[i].real(), hsig[i].imag());
    reference_fft(H, true);
    std::vector<std::complex<float>> hspec(n);
    for (unsigned i = 0; i < n; ++i) {
        H[i] /= static_cast<long double>(n);
        hspec[i] = {float(H[i].real()), float(H[i].imag())};
        H[i] = ref_t(hspec[i].real(), hspec[i].imag());  // reference uses the rounded spectrum
    }
    std::vector<std::complex<float>> y(x.size());
    device_buffer<Fwd::value_type> dx(x.size()), dh(n), dy(x.size());
    CHECK(TCFFT_RT(Memcpy)(dx.p, x.data(), x.size() * 8, TCFFT_RT(MemcpyHostToDevice)));
    CHECK(TCFFT_RT(Memcpy)(dh.p, hspec.data(), n * 8, TCFFT_RT(MemcpyHostToDevice)));
    const unsigned blocks = (batch + Fwd::ffts_per_block - 1) / Fwd::ffts_per_block;
    fused_filter<<<blocks, Fwd::block_threads, Fwd::lds_bytes>>>(dx.p, dh.p, dy.p, batch);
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
    // Two transforms plus one multiply: twice the single-FFT bound plus 2 eps.
    const double eps = std::numeric_limits<float>::epsilon();
    const bool ok = worst <= 2 * 0.5 * eps * std::log2(double(n)) + 2 * eps;
    failures += !ok;
    std::printf("%s fused fwd->multiply->inv in one user kernel, N=%u batch=%u: rel_l2=%.2e\n", ok ? "ok  " : "FAIL",
                n, batch, worst);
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
    check_fused();
    std::printf(failures ? "%d FAILURES\n" : "all device checks passed\n", failures);
    return failures ? 1 : 0;
}
