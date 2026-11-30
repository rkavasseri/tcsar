// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Host-emulation accuracy of the matrix path (F2): radix-16 GEMM stages with
// per-tile BFP and 16-bit operands, against the long-double reference.
#include <tcfft/host.h>

#include <cstdio>
#include <cstring>
#include <utility>

#include "common.h"
#include "guarantees.h"

using namespace tcfft_test;

static int failures = 0;

template <class P> const char* pname();
template <> const char* pname<tcfft::FP16x3>() { return "fp16x3"; }
template <> const char* pname<tcfft::BF16x3>() { return "bf16x3"; }
template <> const char* pname<tcfft::FP16>() { return "fp16"; }
template <> const char* pname<tcfft::BF16>() { return "bf16"; }

template <unsigned N, class P, class D>
void check() {
    using FFT = tcfft::Block<tcfft::Size<N>, tcfft::Prec<P>, tcfft::Dir<D>>;
    static_assert(FFT::uses_matrix_cores);
    stats agg;
    for (auto kind : {input_kind::random_unit, input_kind::log_uniform_120db, input_kind::tone, input_kind::impulse,
                      input_kind::chirp})
        for (std::uint64_t seed : {1ull, 2ull}) {
            const std::size_t batch = 2;
            auto x = make_input<float>(kind, N, batch, seed * 1000 + N);
            std::vector<std::complex<float>> y(x.size());
            tcfft::host::run<FFT>(reinterpret_cast<const typename FFT::value_type*>(x.data()),
                                  reinterpret_cast<typename FFT::value_type*>(y.data()), batch);
            const stats s = compare(x, y, N, batch, FFT::is_forward);
            agg.merge(s);
            if (!guarantee<P>::holds(s, N)) {
                ++failures;
                std::printf("FAIL %s N=%u %s %s: rel_l2=%.3e rel_max=%.3e\n", pname<P>(), N,
                            FFT::is_forward ? "fwd" : "inv", name(kind), s.rel_l2, s.rel_max);
            }
        }
    const double lg = std::log2(double(N)), u = guarantee<P>::unit;
    std::printf("%-6s %5u %-3s rel_l2=%.2e (%.3f u*lgN) rel_max=%.2e (%.3f u*lgN) phase_max=%.2e phase_rms=%.2e\n",
                pname<P>(), N, std::is_same<D, tcfft::Forward>::value ? "fwd" : "inv", agg.rel_l2,
                agg.rel_l2 / (u * lg), agg.rel_max, agg.rel_max / (u * lg), agg.phase_max, agg.phase_rms);
}

template <class P, class D, unsigned... L>
void sweep(std::integer_sequence<unsigned, L...>) { (check<(1u << L), P, D>(), ...); }

int main() {
    using sizes = std::integer_sequence<unsigned, 8, 9, 10, 11, 12>;
    sweep<tcfft::FP16x3, tcfft::Forward>(sizes{});
    sweep<tcfft::FP16x3, tcfft::Inverse>(sizes{});
    sweep<tcfft::BF16x3, tcfft::Forward>(sizes{});
    sweep<tcfft::BF16x3, tcfft::Inverse>(sizes{});
    sweep<tcfft::FP16, tcfft::Forward>(sizes{});
    sweep<tcfft::BF16, tcfft::Forward>(sizes{});
    std::printf(failures ? "%d FAILURES\n" : "all matrix host checks passed\n", failures);
    return failures ? 1 : 0;
}
