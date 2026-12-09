// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Host test of Certify<true> (leading-eigenvalue certificate with restarts):
//   1. soundness: a certified result is the leading eigenpair of the matrix the
//      solver used (long-double reference), for every case below;
//   2. the fixed-start counterexample (non-leading exact eigenpair accepted by
//      the residual monitor) is detected and repaired, alone and packed;
//   3. when no restart occurs, outputs are bit-identical to Certify<false>;
//   4. edge cases: zero matrix, rank-deficient windows, near-degenerate top pair.
#include <tceig/tceig.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "counterexample.h"
#include "reference.h"

using namespace tceig_test;
using cfl = std::complex<float>;

static int failures = 0, total = 0, restarts_seen = 0;

static void report(bool ok, const std::string& name, const std::string& detail) {
    ++total;
    if (!ok) ++failures;
    std::printf("%s %-58s %s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.c_str());
}

// Per-problem outputs after solve.
struct run_out {
    std::vector<float> lam;           // lambda_1 per problem
    std::vector<tceig::cf> vec;       // leading vector per problem (N each)
    std::vector<tceig::result> st;
    std::vector<mat> C;               // matrix the solver used, per problem
};

template <class EIG>
static run_out collect(std::vector<unsigned char>& lds, unsigned valid) {
    constexpr unsigned N = EIG::size, K = EIG::vectors;
    run_out r;
    std::vector<tceig::cf> v(std::size_t(EIG::problems) * K * N);
    EIG::store_vectors(lds.data(), v.data(), valid);
    for (unsigned p = 0; p < valid; ++p) {
        r.lam.push_back(EIG::eigenvalue(lds.data(), p, 0));
        for (unsigned i = 0; i < N; ++i) r.vec.push_back(v[std::size_t(p) * K * N + i]);
        r.st.push_back(EIG::status(lds.data(), p));
        mat C(N);
        for (unsigned i = 0; i < N; ++i)
            for (unsigned j = 0; j < N; ++j) {
                const tceig::cf c = EIG::matrix(lds.data(), p, i, j);
                C(i, j) = cl(c.re, c.im);
            }
        r.C.push_back(C);
    }
    return r;
}

template <class EIG>
static run_out solve_matrices(const std::vector<std::vector<tceig::cf>>& A) {
    constexpr unsigned N = EIG::size, P = EIG::problems;
    run_out all;
    for (std::size_t b0 = 0; b0 < A.size(); b0 += P) {
        const unsigned valid = unsigned(std::min<std::size_t>(P, A.size() - b0));
        std::vector<tceig::cf> flat(std::size_t(P) * N * N);
        for (unsigned p = 0; p < valid; ++p) std::memcpy(&flat[std::size_t(p) * N * N], A[b0 + p].data(), N * N * sizeof(tceig::cf));
        std::vector<unsigned char> lds(EIG::lds_bytes, 0xcd);
        EIG::load_matrix(lds.data(), flat.data(), N, std::size_t(N) * N, valid);
        EIG::solve(lds.data(), 200, EIG::default_tol, valid);
        run_out r = collect<EIG>(lds, valid);
        all.lam.insert(all.lam.end(), r.lam.begin(), r.lam.end());
        all.vec.insert(all.vec.end(), r.vec.begin(), r.vec.end());
        all.st.insert(all.st.end(), r.st.begin(), r.st.end());
        all.C.insert(all.C.end(), r.C.begin(), r.C.end());
    }
    return all;
}

template <class EIG>
static run_out solve_stacks(const std::vector<stack>& st, bool coherence) {
    constexpr unsigned N = EIG::size, P = EIG::problems;
    run_out all;
    for (std::size_t b0 = 0; b0 < st.size(); b0 += P) {
        const unsigned valid = unsigned(std::min<std::size_t>(P, st.size() - b0));
        std::vector<unsigned char> lds(EIG::lds_bytes, 0xcd);
        auto load = [&](unsigned p, unsigned i, unsigned w) {
            const cfl z = st[b0 + p].z[std::size_t(w) * N + i];
            return tceig::cf{z.real(), z.imag()};
        };
        EIG::herk(lds.data(), load, st[b0].w, valid);
        if (coherence) EIG::normalize_coherence(lds.data());
        EIG::solve(lds.data(), 200, EIG::default_tol, valid);
        run_out r = collect<EIG>(lds, valid);
        all.lam.insert(all.lam.end(), r.lam.begin(), r.lam.end());
        all.vec.insert(all.vec.end(), r.vec.begin(), r.vec.end());
        all.st.insert(all.st.end(), r.st.begin(), r.st.end());
        all.C.insert(all.C.end(), r.C.begin(), r.C.end());
    }
    return all;
}

// Soundness of one problem: if certified, lambda_hat is within the margin of
// the reference leading eigenvalue of the matrix used, and (when the reference
// gap exceeds the margin) the vector is aligned with the leading eigenvector.
struct sound {
    bool ok;
    ld lam_rel, overlap, gap_rel;
};
template <class EIG>
static sound soundness(const mat& C, float lam, const tceig::cf* v, const tceig::result& st) {
    constexpr unsigned N = EIG::size;
    const eig ref = reference_eig(C);
    const ld l1 = ref.lam[0], scale = std::max<ld>(std::fabs(l1), 1e-30L);
    const ld lam_rel = std::fabs(ld(lam) - l1) / scale;
    ld vn = 0;
    cl ov = 0;
    for (unsigned i = 0; i < N; ++i) {
        vn += std::norm(cl(v[i].re, v[i].im));
        ov += std::conj(ref.vec[0][i]) * cl(v[i].re, v[i].im);
    }
    const ld overlap = vn > 0 ? std::abs(ov) / std::sqrt(vn) : 0;
    const ld gap_rel = N > 1 ? (ref.lam[0] - ref.lam[1]) / scale : 1;
    bool ok = true;
    if (st.certified) {
        const ld m = ld(EIG::certify_margin);
        ok = lam_rel <= 2 * m;                                 // eigenvalue certified
        if (gap_rel > 8 * m) ok = ok && overlap >= 1 - 1e-3L;  // vector, given a gap
    }
    return {ok, lam_rel, overlap, gap_rel};
}

template <class EIG>
static void check_all(const std::string& name, const run_out& r, bool expect_all_certified) {
    constexpr unsigned N = EIG::size;
    unsigned cert = 0, rs = 0, bad = 0, fast = 0;
    ld worst_lam = 0, worst_ov = 1;
    for (std::size_t p = 0; p < r.lam.size(); ++p) {
        const sound s = soundness<EIG>(r.C[p], r.lam[p], &r.vec[p * N], r.st[p]);
        cert += r.st[p].certified;
        fast += r.st[p].certified_by_bound;
        rs += r.st[p].restarts;
        if (!s.ok) ++bad;
        if (r.st[p].certified) { worst_lam = std::max(worst_lam, s.lam_rel); if (s.gap_rel > 8 * ld(EIG::certify_margin)) worst_ov = std::min(worst_ov, s.overlap); }
    }
    restarts_seen += int(rs);
    const bool ok = bad == 0 && (!expect_all_certified || cert == r.lam.size());
    char buf[200];
    std::snprintf(buf, sizeof buf, "certified %u/%zu (bound %u) restarts=%u unsound=%u worst dlam=%.1Le min ov=%.6Lf",
                  cert, r.lam.size(), fast, rs, bad, worst_lam, worst_ov);
    report(ok, name, buf);
}

// Bit-identity with Certify<false> when no restart happens.
template <class EOn, class EOff>
static void check_identical(const std::string& name, const run_out& on, const run_out& off) {
    bool same = on.lam.size() == off.lam.size();
    unsigned compared = 0;
    for (std::size_t p = 0; same && p < on.lam.size(); ++p) {
        if (on.st[p].restarts) continue;
        ++compared;
        same = same && std::memcmp(&on.lam[p], &off.lam[p], sizeof(float)) == 0 &&
               on.st[p].iterations == off.st[p].iterations &&
               std::memcmp(&on.vec[p * EOn::size], &off.vec[p * EOff::size], EOn::size * sizeof(tceig::cf)) == 0;
        // The certificate must restore C exactly.
        for (unsigned i = 0; same && i < EOn::size * EOn::size; ++i) same = same && on.C[p].a[i] == off.C[p].a[i];
    }
    report(same, name, "bit-identical to Certify<false> on " + std::to_string(compared) + " problems without restart");
}

static std::vector<tceig::cf> to_flat(const mat& M) {
    std::vector<tceig::cf> A(std::size_t(M.n) * M.n);
    for (std::size_t e = 0; e < A.size(); ++e) A[e] = {float(M.a[e].real()), float(M.a[e].imag())};
    return A;
}

static std::vector<tceig::cf> coherence_flat(const stack& s) { return to_flat(reference_covariance(s, true)); }

template <unsigned N, class... X>
using On = tceig::Block<tceig::Size<N>, tceig::Vectors<1>, tceig::Certify<true>, X...>;
template <unsigned N, class... X>
using Off = tceig::Block<tceig::Size<N>, tceig::Vectors<1>, X...>;

static void test_counterexample() {
    // Baseline: without the certificate the solver accepts the non-leading pair.
    {
        const run_out r = solve_matrices<Off<16>>({counterexample()});
        const bool reproduced = std::fabs(r.lam[0] - 1.46875f) > 0.1f && r.st[0].converged;
        report(reproduced, "counterexample, Certify<false>: limitation reproduced",
               "lambda=" + std::to_string(r.lam[0]));
    }
    // Certified: detected, restarted, leading pair found.
    {
        const run_out r = solve_matrices<On<16>>({counterexample()});
        const sound s = soundness<On<16>>(r.C[0], r.lam[0], r.vec.data(), r.st[0]);
        const bool ok = r.st[0].certified && r.st[0].restarts >= 1 && std::fabs(r.lam[0] - 1.46875f) < 1e-4f &&
                        s.overlap > 0.9999L;
        char buf[160];
        std::snprintf(buf, sizeof buf, "lambda=%.7f restarts=%u iters=%u overlap=%.7Lf", r.lam[0], r.st[0].restarts,
                      r.st[0].iterations, s.overlap);
        report(ok, "counterexample, Certify<true>: detected and repaired", buf);
        restarts_seen += int(r.st[0].restarts);
    }
    // Packed: the counterexample shares a block with ordinary problems.
    {
        std::mt19937_64 rng(77);
        std::vector<std::vector<tceig::cf>> A;
        for (unsigned p = 0; p < 4; ++p)
            A.push_back(p == 2 ? counterexample() : coherence_flat(insar_stack(16, 49, 0.8L, 0.2L, 6, rng)));
        const run_out on = solve_matrices<On<16, tceig::ProblemsPerBlock<4>>>(A);
        const run_out off = solve_matrices<Off<16, tceig::ProblemsPerBlock<4>>>(A);
        check_all<On<16, tceig::ProblemsPerBlock<4>>>("counterexample packed P=4 (slot 2)", on, true);
        check_identical<On<16, tceig::ProblemsPerBlock<4>>, Off<16, tceig::ProblemsPerBlock<4>>>(
            "counterexample packed P=4: other slots unchanged", on, off);
    }
}

template <unsigned N, class Herk>
static void test_stacks(unsigned W, ld g0, ld ginf, ld tau, const char* label, unsigned count, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<stack> st;
    for (unsigned c = 0; c < count; ++c) st.push_back(insar_stack(N, W, g0, ginf, tau, rng));
    using EOn = On<N, tceig::HerkPrec<Herk>>;
    using EOff = Off<N, tceig::HerkPrec<Herk>>;
    const run_out on = solve_stacks<EOn>(st, true), off = solve_stacks<EOff>(st, true);
    std::string name = "N=" + std::to_string(N) + " W=" + std::to_string(W) + " " + label +
                       (std::is_same<Herk, tceig::FP16x3>::value ? " fp16x3" : " fp32");
    check_all<EOn>(name, on, true);
    check_identical<EOn, EOff>(name + " identity", on, off);
}

// Fast-path soundness: the hidden leading eigenvalue always contributes to
// ||C||_F, so the O(N^2) bound must refuse the wrong pair and the LDL^H test
// must catch it, however dominant the hidden eigenvalue is.
static void test_fast_path() {
    for (long double w : {0.5L, 5.0L, 50.0L}) {
        const run_out off = solve_matrices<Off<16>>({counterexample(w)});
        const run_out on = solve_matrices<On<16>>({counterexample(w)});
        const ld want = 0.96875L + w;
        const bool missed = std::fabs(ld(off.lam[0]) - want) > 1e-3L * want;
        // A restart means the first certificate failed: the bound refused the wrong
        // pair and so did LDL^H. After the restart the bound may certify the right one.
        const bool ok = on.st[0].certified && (!missed || on.st[0].restarts >= 1) &&
                        std::fabs(ld(on.lam[0]) - want) <= 1e-5L * want;
        char buf[160];
        std::snprintf(buf, sizeof buf, "Certify<false> lambda=%.5f (missed=%d); Certify<true> lambda=%.5f restarts=%u",
                      off.lam[0], int(missed), on.lam[0], on.st[0].restarts);
        report(ok, "counterexample weight " + std::to_string(double(w)) + ": wrong pair refused, leading pair certified", buf);
        restarts_seen += int(on.st[0].restarts);
    }
    // Indefinite Hermitian matrices: the bound needs no definiteness.
    std::mt19937_64 rng(31);
    std::vector<std::vector<tceig::cf>> A;
    for (unsigned c = 0; c < 24; ++c) {
        std::vector<ld> lam(32);
        for (unsigned i = 0; i < 32; ++i) lam[i] = i == 0 ? 4.0L : (c % 3 == 0 ? -3.5L : 1.0L) * std::pow(0.85L, ld(i)) * (i % 2 ? -1 : 1);
        A.push_back(to_flat(with_spectrum(lam, rng)));
    }
    check_all<On<32>>("indefinite spectra N=32", solve_matrices<On<32>>(A), false);
}

static void test_edges() {
    // Zero matrix: certifies trivially, no NaN.
    {
        const run_out r = solve_matrices<On<16>>({std::vector<tceig::cf>(256, tceig::cf{0.0f, 0.0f})});
        const bool ok = r.st[0].certified && std::isfinite(r.lam[0]);
        report(ok, "zero matrix", "certified=" + std::to_string(r.st[0].certified));
    }
    // Rank-deficient windows (W < N), coherence.
    {
        std::mt19937_64 rng(5);
        std::vector<stack> st;
        for (unsigned c = 0; c < 16; ++c) st.push_back(insar_stack(32, 20, 0.9L, 0.3L, 10, rng));
        const run_out r = solve_stacks<On<32>>(st, true);
        check_all<On<32>>("rank-deficient N=32 W=20", r, true);
    }
    // Near-degenerate top pair (relative gap 1e-5, below the margin): the
    // eigenvalue must still certify; the vector check is skipped by design.
    {
        std::mt19937_64 rng(9);
        std::vector<std::vector<tceig::cf>> A;
        for (unsigned c = 0; c < 8; ++c) {
            std::vector<ld> lam(32);
            for (unsigned i = 0; i < 32; ++i) lam[i] = i == 0 ? 2.0L : i == 1 ? 2.0L * (1 - 1e-5L) : 1.0L / (i + 1);
            A.push_back(to_flat(with_spectrum(lam, rng)));
        }
        check_all<On<32>>("near-degenerate top pair N=32", solve_matrices<On<32>>(A), true);
    }
    // Prescribed spectra, geometric and clustered.
    {
        std::mt19937_64 rng(11);
        std::vector<std::vector<tceig::cf>> A;
        for (unsigned c = 0; c < 16; ++c) {
            std::vector<ld> lam(64);
            for (unsigned i = 0; i < 64; ++i) lam[i] = c % 2 ? std::pow(0.8L, ld(i)) : (i < 4 ? 3.0L - 0.01L * i : 0.5L);
            A.push_back(to_flat(with_spectrum(lam, rng)));
        }
        check_all<On<64>>("prescribed spectra N=64", solve_matrices<On<64>>(A), true);
    }
}

int main() {
    test_counterexample();
    test_fast_path();
    test_edges();
    for (int h = 0; h < 2; ++h) {
        const unsigned cnt = 24;
        if (h == 0) {
            test_stacks<16, tceig::FP32>(49, 0.8L, 0.2L, 6, "moderate", cnt, 101);
            test_stacks<16, tceig::FP32>(49, 0.5L, 0.0L, 2, "low", cnt, 102);
            test_stacks<32, tceig::FP32>(81, 0.5L, 0.0L, 2, "low", cnt, 103);
            test_stacks<48, tceig::FP32>(121, 0.8L, 0.2L, 6, "moderate", cnt, 104);
            test_stacks<64, tceig::FP32>(165, 0.5L, 0.0L, 2, "low", cnt, 105);
        } else {
            test_stacks<16, tceig::FP16x3>(49, 0.5L, 0.0L, 2, "low", cnt, 201);
            test_stacks<32, tceig::FP16x3>(81, 0.8L, 0.2L, 6, "moderate", cnt, 202);
            test_stacks<64, tceig::FP16x3>(165, 0.5L, 0.0L, 2, "low", cnt, 203);
        }
    }
    std::printf("%d / %d passed (restarts observed: %d)\n", total - failures, total, restarts_seen);
    return failures ? 1 : 0;
}
