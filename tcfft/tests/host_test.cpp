// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Host-emulation accuracy test: runs the device stage arithmetic on the CPU
// for every F1 size, precision, direction and several thread layouts.
#include <tcfft/host.h>

#include <cstdio>
#include <cstring>
#include <utility>

#include "common.h"

using namespace tcfft_test;

static int failures = 0;
static bool verbose = false;

template <class FFT>
void check(input_kind kind, std::size_t batch, std::uint64_t seed, stats& agg) {
    using T = typename FFT::real_type;
    constexpr unsigned n = FFT::size;
    auto x = make_input<T>(kind, n, batch, seed);
    std::vector<std::complex<T>> y(x.size());
    static_assert(sizeof(std::complex<T>) == sizeof(typename FFT::value_type));
    tcfft::host::run<FFT>(reinterpret_cast<const typename FFT::value_type*>(x.data()),
                          reinterpret_cast<typename FFT::value_type*>(y.data()), batch);
    const stats s = compare(x, y, n, batch, FFT::is_forward);
    agg.merge(s);
    if (!within_guarantee<T>(s, n)) {
        ++failures;
        std::printf("FAIL %s N=%u %s %s ept=%u: rel_l2=%.3e rel_max=%.3e\n", sizeof(T) == 4 ? "fp32" : "fp64", n,
                    FFT::is_forward ? "fwd" : "inv", name(kind), FFT::elements_per_thread, s.rel_l2, s.rel_max);
    }
}

template <unsigned N, class P, class D, unsigned E>
void check_config() {
    using FFT = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<D>, tcfft::ElementsPerThread<E>>;
    using T = typename FFT::real_type;
    stats agg;
    for (auto kind : {input_kind::random_unit, input_kind::log_uniform_120db, input_kind::tone, input_kind::impulse,
                      input_kind::chirp})
        for (std::uint64_t seed : {1ull, 2ull, 3ull}) check<FFT>(kind, 3, seed * 1000 + N, agg);
    const double eps = std::numeric_limits<T>::epsilon(), lg = std::log2(double(N));
    if (verbose || E == tcfft::detail::default_ept(N))
        std::printf("%-5s %5u %-4s ept=%-2u rel_l2=%.2e (%.3f eps*lgN) rel_max=%.2e (%.3f eps*lgN) phase_max=%.2e "
                    "phase_rms=%.2e\n",
                    sizeof(T) == 4 ? "fp32" : "fp64", N, std::is_same<D, tcfft::Forward>::value ? "fwd" : "inv", E,
                    agg.rel_l2, agg.rel_l2 / (eps * lg), agg.rel_max, agg.rel_max / (eps * lg), agg.phase_max,
                    agg.phase_rms);
}

template <unsigned N, class P, class D>
void check_layouts() {
    check_config<N, P, D, 4>();
    check_config<N, P, D, 8>();
    if constexpr (N >= 16) check_config<N, P, D, 16>();
    if constexpr (N >= 64 && N <= 256) check_config<N, P, D, N>();  // single-thread FFT
}

template <class P, class D, unsigned... L>
void sweep(std::integer_sequence<unsigned, L...>) {
    (check_layouts<(1u << L), P, D>(), ...);
}

// The reference itself is checked against an O(N^2) DFT.
void check_reference() {
    for (std::size_t n : {16, 128, 1024}) {
        auto x = make_input<double>(input_kind::random_unit, n, 1, 99);
        std::vector<ref_t> a(n), b(n);
        for (std::size_t i = 0; i < n; ++i) a[i] = ref_t(x[i].real(), x[i].imag());
        b = naive_dft(a, true);
        reference_fft(a, true);
        long double e = 0, r = 0;
        for (std::size_t i = 0; i < n; ++i) { e += std::norm(a[i] - b[i]); r += std::norm(b[i]); }
        const double rel = double(std::sqrt(e / r));
        if (rel > 1e-14) { ++failures; std::printf("FAIL reference N=%zu rel=%.3e\n", n, rel); }
    }
}

int main(int argc, char** argv) {
    verbose = argc > 1 && std::strcmp(argv[1], "-v") == 0;
    check_reference();
    using sizes = std::integer_sequence<unsigned, 4, 5, 6, 7, 8, 9, 10, 11, 12>;
    sweep<tcfft::FP32, tcfft::Forward>(sizes{});
    sweep<tcfft::FP32, tcfft::Inverse>(sizes{});
    sweep<tcfft::FP64, tcfft::Forward>(sizes{});
    sweep<tcfft::FP64, tcfft::Inverse>(sizes{});
    std::printf(failures ? "%d FAILURES\n" : "all host checks passed\n", failures);
    return failures ? 1 : 0;
}
