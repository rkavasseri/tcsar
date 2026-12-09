// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Device accuracy test (CUDA or HIP): same cases and bounds as the host test,
// run through tceig::matrix_kernel and tceig::phase_link_kernel.
#include <tceig/kernels.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "checks.h"
#include "counterexample.h"

#if defined(TCCORE_BACKEND_HIP)
#define RT(x) hip##x
#else
#define RT(x) cuda##x
#endif
#define CHECK(x)                                                                          \
    do {                                                                                  \
        auto e_ = (x);                                                                    \
        if (e_ != RT(Success)) {                                                          \
            std::printf("runtime error %s at %s:%d\n", RT(GetErrorString)(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                 \
        }                                                                                 \
    } while (0)

using namespace tceig_test;
using cfl = std::complex<float>;
static int failures = 0, total = 0;

template <class T>
struct dbuf {
    T* p = nullptr;
    explicit dbuf(std::size_t n) { CHECK(RT(Malloc)(reinterpret_cast<void**>(&p), n * sizeof(T) + 16)); }
    ~dbuf() { (void)RT(Free)(p); }
};

// Batched explicit-matrix problems in one launch.
template <class EIG>
static void case_matrices(const char* label, const std::vector<mat>& As) {
    constexpr unsigned N = EIG::size, K = EIG::vectors;
    const std::size_t batch = As.size();
    std::vector<tceig::cf> h(batch * N * N);
    for (std::size_t b = 0; b < batch; ++b)
        for (unsigned i = 0; i < N * N; ++i) h[b * N * N + i] = {float(As[b].a[i].real()), float(As[b].a[i].imag())};
    dbuf<tceig::cf> dA(h.size()), dV(batch * K * N);
    dbuf<float> dL(batch * K);
    dbuf<int> dI(batch);
    CHECK(RT(Memcpy)(dA.p, h.data(), h.size() * sizeof(tceig::cf), RT(MemcpyHostToDevice)));
    CHECK(tceig::configure<EIG>());
    tceig::matrix_kernel<EIG><<<unsigned(tceig::blocks_for<EIG>(batch)), EIG::block_threads, EIG::lds_bytes>>>(dA.p, batch, dV.p, dL.p, dI.p);
    CHECK(RT(GetLastError)());
    CHECK(RT(DeviceSynchronize)());
    std::vector<tceig::cf> V(batch * K * N);
    std::vector<float> L(batch * K);
    std::vector<int> I(batch);
    CHECK(RT(Memcpy)(V.data(), dV.p, V.size() * sizeof(tceig::cf), RT(MemcpyDeviceToHost)));
    CHECK(RT(Memcpy)(L.data(), dL.p, L.size() * sizeof(float), RT(MemcpyDeviceToHost)));
    CHECK(RT(Memcpy)(I.data(), dI.p, I.size() * sizeof(int), RT(MemcpyDeviceToHost)));
    for (std::size_t b = 0; b < batch; ++b) {
        const eig ref = reference_eig(As[b]);
        outcome o;
        o.iterations = unsigned(I[b] < 0 ? -I[b] : I[b]);
        o.converged = I[b] > 0;
        o.C.assign(N * N, cfl{});
        for (unsigned i = 0; i < N * N; ++i) o.C[i] = cfl(float(As[b].a[i].real()), float(As[b].a[i].imag()));
        for (unsigned k = 0; k < K; ++k) {
            o.lam.push_back(L[b * K + k]);
            std::vector<cfl> v(N);
            for (unsigned i = 0; i < N; ++i) v[i] = {V[(b * K + k) * N + i].re, V[(b * K + k) * N + i].im};
            o.vec.push_back(v);
        }
        const verdict vd = check(As[b], ref, o, K, EIG::default_tol, -1);
        char name[128];
        std::snprintf(name, sizeof name, "matrix N=%u K=%u P=%u %s #%zu", N, K, EIG::problems, label, b);
        ++total;
        if (!vd.pass) ++failures;
        if (!vd.pass || b == 0) print(vd.pass ? "ok  " : "FAIL", name, vd, o);
    }
}

template <unsigned N>
static mat float_hermitian(const std::vector<ld>& lam, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    mat A = with_spectrum(lam, rng);
    for (auto& x : A.a) x = cl(float(x.real()), float(x.imag()));
    for (unsigned i = 0; i < N; ++i) A(i, i) = cl(A(i, i).real(), 0);
    for (unsigned i = 0; i < N; ++i)
        for (unsigned j = 0; j < i; ++j) A(i, j) = std::conj(A(j, i));
    return A;
}

template <unsigned N, unsigned K, bool Packed = false>
static void matrices() {
    using E0 = tceig::Block<tceig::Size<N>, tceig::Vectors<K>>;
    using E = tceig::Block<tceig::Size<N>, tceig::Vectors<K>, tceig::ProblemsPerBlock<Packed ? E0::auto_problems : 1>>;
    std::vector<mat> As;
    for (unsigned b = 0; b < 24; ++b) {
        std::vector<ld> lam(N, 0);
        const ld r = 0.5L + 0.4L * ld(b % 5) / 4;  // decay 0.5 .. 0.9
        for (unsigned i = 0; i < N; ++i) lam[i] = (b % 6 == 5 && i > K) ? 0 : std::pow(r, ld(i));
        As.push_back(float_hermitian<N>(lam, 1000 * N + b));
    }
    case_matrices<E>("spectra", As);
}

// Leading-eigenvalue certificate (Certify<true>) on the device: the fixed-start
// counterexample, alone and in a packed block with ordinary matrices. The
// reference check fails if the non-leading pair is returned (as it is without
// the certificate), so passing here means the restart found the leading pair.
template <unsigned N, unsigned K, unsigned P>
static void certified_matrices() {
    using E = tceig::Block<tceig::Size<N>, tceig::Vectors<K>, tceig::ProblemsPerBlock<P>, tceig::Certify<true>>;
    std::vector<mat> As;
    for (unsigned b = 0; b < 12; ++b) {
        if (N == 16 && b % 4 == 2) {  // counterexample in slot 2 of each block of 4
            const std::vector<tceig::cf> c = counterexample();
            mat A(16);
            for (unsigned i = 0; i < 256; ++i) A.a[i] = cl(c[i].re, c[i].im);
            As.push_back(A);
            continue;
        }
        std::vector<ld> lam(N, 0);
        const ld r = 0.5L + 0.4L * ld(b % 5) / 4;
        for (unsigned i = 0; i < N; ++i) lam[i] = std::pow(r, ld(i));
        As.push_back(float_hermitian<N>(lam, 7000 * N + b));
    }
    case_matrices<E>("certified", As);
}

// Fused phase linking on a synthetic image: every pixel in a tile of
// rows x cols draws its own stack; the window covers exactly one tile, so each
// pixel's covariance has a direct reference.
template <unsigned N, class HP = tceig::FP32, bool Packed = false, class RS = tceig::RegisterJacobi>
static void phase_link(unsigned wr, unsigned wc, ld g0, ld ginf, ld tau) {
    using E0 = tceig::Block<tceig::Size<N>, tceig::Vectors<1>, tceig::HerkPrec<HP>, tceig::RitzSolver<RS>>;
    using E = tceig::Block<tceig::Size<N>, tceig::Vectors<1>, tceig::HerkPrec<HP>,
                           tceig::ProblemsPerBlock<Packed ? E0::auto_problems : 1>, tceig::RitzSolver<RS>>;
    const bool bf = std::is_same<HP, tceig::BF16x3>::value;
    const char* hp = std::is_same<HP, tceig::FP16x3>::value ? "fp16x3" : (bf ? "bf16x3" : "fp32");
    const unsigned tiles = 16, rows = wr, cols = wc * tiles, W = wr * wc;
    const std::size_t plane = std::size_t(rows) * cols;
    std::vector<tceig::cf> img(plane * N);
    std::vector<stack> st;
    for (unsigned t = 0; t < tiles; ++t) {
        std::mt19937_64 rng(77 * N + t);
        st.push_back(insar_stack(N, W, g0, ginf, tau, rng));
        for (unsigned w = 0; w < W; ++w)
            for (unsigned i = 0; i < N; ++i) {
                const cfl z = st.back().z[std::size_t(w) * N + i];
                img[i * plane + std::size_t(w / wc) * cols + t * wc + (w % wc)] = {z.real(), z.imag()};
            }
    }
    // Pixel at the center of each tile sees exactly that tile.
    dbuf<tceig::cf> dimg(img.size()), dph(plane * N);
    dbuf<float> dl(plane);
    dbuf<int> di(plane);
    CHECK(RT(Memcpy)(dimg.p, img.data(), img.size() * sizeof(tceig::cf), RT(MemcpyHostToDevice)));
    const tceig::image g{rows, cols, plane};
    CHECK(tceig::configure<E>());
    tceig::phase_link_kernel<E><<<unsigned(tceig::blocks_for<E>(plane)), E::block_threads, E::lds_bytes>>>(dimg.p, g, wr, wc, 1, 0, plane,
                                                                                    dph.p, dl.p, di.p);
    CHECK(RT(GetLastError)());
    CHECK(RT(DeviceSynchronize)());
    std::vector<tceig::cf> ph(plane * N);
    std::vector<float> lam(plane);
    std::vector<int> it(plane);
    CHECK(RT(Memcpy)(ph.data(), dph.p, ph.size() * sizeof(tceig::cf), RT(MemcpyDeviceToHost)));
    CHECK(RT(Memcpy)(lam.data(), dl.p, lam.size() * sizeof(float), RT(MemcpyDeviceToHost)));
    CHECK(RT(Memcpy)(it.data(), di.p, it.size() * sizeof(int), RT(MemcpyDeviceToHost)));
    int bad_conv = 0;
    for (int x : it) bad_conv += x <= 0;
    ld worst_phase = 0, worst_lam = 0, bound = 0;
    bool pass = bad_conv == 0;
    for (unsigned t = 0; t < tiles; ++t) {
        const std::size_t pix = std::size_t(wr / 2) * cols + t * wc + wc / 2;
        const mat C = reference_covariance(st[t], true);
        const eig ref = reference_eig(C);
        const ld gap = ref.lam[0] - ref.lam[1];
        // Coherence formed in FP32: perturbation ~ 8 u sqrt(W) (x4 normalization) per entry.
        const ld herk_rel = bf ? 4 * 64 * 3.0517578125e-5L : 4 * (8 * kU * std::sqrt(ld(W)) + 16 * kU);
        const ld pert = herk_rel * N + 2 * E::default_tol * ref.lam[0];
        const ld sin_bound = 2 * pert / gap;
        const cl r0 = ref.vec[0][0] / std::abs(ref.vec[0][0]);
        ld s = 0;
        for (unsigned i = 0; i < N; ++i) {
            const cl rv = std::conj(r0) * ref.vec[0][i];
            const ld e = std::fabs(std::arg(cl(ph[pix * N + i].re, ph[pix * N + i].im) * std::conj(rv)));
            // Phase error of entry i is at most ~ sin(theta) / |v_i|.
            s = std::max(s, e * std::abs(rv));
        }
        worst_phase = std::max(worst_phase, s);
        bound = std::max(bound, sin_bound);
        worst_lam = std::max(worst_lam, std::fabs(ld(lam[pix]) - ref.lam[0]) / ref.lam[0]);
        if (s > sin_bound) pass = false;
    }
    char name[128];
    const char* rs = E::parallel_jacobi ? "pjac" : (E::register_jacobi ? "rjac" : "sjac");
    std::snprintf(name, sizeof name, "phase_link N=%u P=%u herk=%s %s win=%ux%u g0=%.2f tau=%.0f", N, E::problems, hp, rs,
                  wr, wc, double(g0), double(tau));
    ++total;
    if (!pass) ++failures;
    std::printf("%s %-44s |v_i| dphi=%.1e (<= %.1e) dlam=%.1e nonconv=%d/%zu\n", pass ? "ok  " : "FAIL", name,
                double(worst_phase), double(bound), double(worst_lam), bad_conv, plane);
}

int main() {
    matrices<8, 1>();
    matrices<16, 1>();
    matrices<16, 3>();
    matrices<32, 1>();
    matrices<32, 4>();
    matrices<48, 1>();
    matrices<64, 1>();
    matrices<64, 2>();
    certified_matrices<16, 1, 1>();
    certified_matrices<16, 1, 4>();
    certified_matrices<64, 1, 1>();
    phase_link<16>(7, 7, 0.8L, 0.2L, 6);
    phase_link<32>(9, 9, 0.7L, 0.1L, 4);
    phase_link<48>(11, 11, 0.9L, 0.3L, 10);
    phase_link<64>(11, 15, 0.6L, 0.05L, 3);
    // Packed blocks (largest ProblemsPerBlock within 48 KiB); 24 matrices -> partial last block.
    matrices<8, 1, true>();
    matrices<16, 1, true>();
    matrices<16, 3, true>();
    matrices<32, 1, true>();
    phase_link<16, tceig::FP32, true>(7, 7, 0.8L, 0.2L, 6);
    phase_link<32, tceig::FP32, true>(9, 9, 0.7L, 0.1L, 4);
    // Ritz solver variants.
    phase_link<16, tceig::FP32, false, tceig::ParallelJacobi>(7, 7, 0.8L, 0.2L, 6);
    phase_link<64, tceig::FP32, false, tceig::ParallelJacobi>(11, 15, 0.6L, 0.05L, 3);
    phase_link<16, tceig::FP32, false, tceig::SerialJacobi>(7, 7, 0.8L, 0.2L, 6);
    phase_link<64, tceig::FP32, false, tceig::SerialJacobi>(11, 15, 0.6L, 0.05L, 3);
#if !defined(TCEIG_NO_MATRIX)
    phase_link<16, tceig::FP16x3, true>(7, 7, 0.8L, 0.2L, 6);
    phase_link<16, tceig::FP16x3>(7, 7, 0.8L, 0.2L, 6);
    phase_link<24, tceig::FP16x3>(9, 9, 0.7L, 0.1L, 4);
    phase_link<32, tceig::FP16x3>(9, 9, 0.7L, 0.1L, 4);
    phase_link<48, tceig::FP16x3>(11, 11, 0.9L, 0.3L, 10);
    phase_link<64, tceig::FP16x3>(11, 15, 0.6L, 0.05L, 3);
#if defined(TCFFT_TEST_BF16)
    phase_link<32, tceig::BF16x3>(9, 9, 0.7L, 0.1L, 4);
#endif
#endif
    std::printf("%d / %d passed\n", total - failures, total);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
