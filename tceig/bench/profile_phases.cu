// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Per-phase cycle profile of the fused phase-linking kernel (thread-0
// clock64 deltas, see TCEIG_MARK in tceig.h). Numbers are per-block latency
// including issue contention from co-resident blocks: use them for the
// breakdown, not as absolute cost.
//   hipcc/nvcc -std=c++17 -O3 -I tccore/include -I tceig/include -I tceig/tests profile_phases.cu
#define TCEIG_PROFILE 1
#include <tceig/kernels.h>
#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#define SYM(x) HIP_SYMBOL(x)
#else
#define RT(x) cuda##x
#define SYM(x) x
#endif
#include "reference.h"
#include <cstdio>
#include <vector>
using cf = tceig::cf;
template <unsigned N, class HP = tceig::FP32>
void run(unsigned wr, unsigned wc, double g0, double ginf, double tau) {
    using E = tceig::Block<tceig::Size<N>, tceig::Vectors<1>, tceig::HerkPrec<HP>>;
    const unsigned rows = 64, cols = 128; const std::size_t P = rows * cols;
    // iid pixels from the coherence model
    std::mt19937_64 rng(5);
    auto s = tceig_test::insar_stack(N, unsigned(P), g0, ginf, tau, rng);
    std::vector<cf> h(P * N);
    for (std::size_t p = 0; p < P; ++p) for (unsigned i = 0; i < N; ++i) h[i * P + p] = {s.z[p * N + i].real(), s.z[p * N + i].imag()};
    cf *st, *ph; int* it; float* lam;
    RT(Malloc)(&st, h.size() * 8); RT(Malloc)(&ph, P * N * 8); RT(Malloc)(&it, P * 4); RT(Malloc)(&lam, P * 4);
    RT(Memcpy)(st, h.data(), h.size() * 8, RT(MemcpyHostToDevice));
    unsigned long long z[32] = {};
    RT(MemcpyToSymbol)(SYM(tceig::prof_cycles), z, sizeof z);
    if (RT(Error_t) e = tceig::configure<E>(); e != RT(Success)) { printf("configure: %s\n", RT(GetErrorString)(e)); return; }
    RT(Event_t) a, b; RT(EventCreate)(&a); RT(EventCreate)(&b);
    RT(EventRecord)(a);
    tceig::phase_link_kernel<E><<<unsigned(tceig::blocks_for<E>(P)), E::block_threads, E::lds_bytes>>>(st, tceig::image{rows, cols, P}, wr, wc, 1, 0, P, ph, lam, it);
    RT(EventRecord)(b); RT(EventSynchronize)(b);
    float ms; RT(EventElapsedTime)(&ms, a, b);
    RT(MemcpyFromSymbol)(z, SYM(tceig::prof_cycles), sizeof z);
    std::vector<int> iv(P); RT(Memcpy)(iv.data(), it, P * 4, RT(MemcpyDeviceToHost));
    double im = 0; for (int x : iv) im += abs(x); im /= P;
    const char* names[] = {"solve init","W=CV","H=V^HW","heev","Y,Z,res","G+conv","CholQR2","plain step","herk chunks","herk final","(cholesky)"};
    unsigned long long tot = 0; for (int i = 0; i <= 9; ++i) if (true) tot += z[i];
    const double nb = double(tceig::blocks_for<E>(P));
    printf("N=%u P=%u herk=%s g0=%.1f %s ms=%.2f iters=%.1f  cycles/block=%.0f\n", N, E::problems,
           E::herk_matrix ? "mma" : "fp32", g0, RT(GetErrorString)(RT(GetLastError)()), ms, im, double(tot) / nb);
    for (int i = 0; i <= 10; ++i) if (z[i]) printf("   %-12s %9.0f cyc/blk %5.1f%%\n", names[i], double(z[i]) / nb, 100.0 * z[i] / tot);
}
int main() {
    run<16>(7, 7, 0.8, 0.2, 6); run<32>(9, 9, 0.8, 0.2, 6); run<64>(11, 15, 0.8, 0.2, 6); run<64>(11, 15, 0.5, 0.0, 2);
#if !defined(TCEIG_NO_MATRIX)
    run<16, tceig::FP16x3>(7, 7, 0.8, 0.2, 6); run<64, tceig::FP16x3>(11, 15, 0.8, 0.2, 6);
#endif
}
