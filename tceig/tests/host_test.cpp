// Host accuracy test: runs the real tceig phase code under host emulation and
// checks it against a long-double reference EVD.
#include <tceig/tceig.h>

#include <cstdlib>
#include <vector>

#include "checks.h"

using namespace tceig_test;
using cfl = std::complex<float>;

static int failures = 0, total = 0;

template <class EIG>
static outcome run_matrix(const mat& A) {
    constexpr unsigned N = EIG::size;
    std::vector<unsigned char> lds(EIG::lds_bytes);
    std::vector<tceig::cf> a(N * N);
    for (unsigned i = 0; i < N * N; ++i) a[i] = {float(A.a[i].real()), float(A.a[i].imag())};
    EIG::load_matrix(lds.data(), a.data(), N);
    outcome o;
    const tceig::result r = EIG::solve(lds.data());
    o.iterations = r.iterations;
    o.converged = r.converged;
    for (unsigned i = 0; i < N * N; ++i) {
        const tceig::cf c = EIG::matrix(lds.data(), i / N, i % N);
        o.C.push_back({c.re, c.im});
    }
    std::vector<tceig::cf> vec(N * EIG::vectors), ph(N);
    EIG::store_vectors(lds.data(), vec.data());
    EIG::store_phases(lds.data(), ph.data());
    for (unsigned k = 0; k < EIG::vectors; ++k) {
        o.lam.push_back(EIG::eigenvalue(lds.data(), k));
        std::vector<cfl> v(N);
        for (unsigned i = 0; i < N; ++i) v[i] = {vec[k * N + i].re, vec[k * N + i].im};
        o.vec.push_back(v);
    }
    for (auto p : ph) o.phases.push_back({p.re, p.im});
    return o;
}

template <class EIG>
static outcome run_stack(const stack& s, bool coherence) {
    constexpr unsigned N = EIG::size;
    std::vector<unsigned char> lds(EIG::lds_bytes);
    const auto* z = reinterpret_cast<const tceig::cf*>(s.z.data());
    EIG::herk(lds.data(), [&](unsigned i, unsigned w) { return z[std::size_t(w) * N + i]; }, s.w);
    if (coherence) EIG::normalize_coherence(lds.data());
    // Copy C out before solve() (solve does not modify C, but be explicit).
    std::vector<tceig::cf> C(N * N);
    for (unsigned i = 0; i < N * N; ++i) C[i] = EIG::matrix(lds.data(), i / N, i % N);
    mat A(N);
    for (unsigned i = 0; i < N * N; ++i) A.a[i] = cl(C[i].re, C[i].im);
    outcome o = run_matrix<EIG>(A);  // reload is exact (same floats)
    o.C.clear();
    for (auto c : C) o.C.push_back({c.re, c.im});
    return o;
}

template <class EIG>
static void case_stack(const char* label, unsigned W, ld g0, ld ginf, ld tau, bool coh, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    const stack s = insar_stack(EIG::size, W, g0, ginf, tau, rng);
    const mat Cref = reference_covariance(s, coh);
    const eig ref = reference_eig(Cref);
    const outcome o = run_stack<EIG>(s, coh);
    const verdict v = check(Cref, ref, o, EIG::vectors, EIG::default_tol, 8 * kU * std::sqrt(ld(W)) * (coh ? 4 : 1));
    char name[128];
    std::snprintf(name, sizeof name, "N=%u K=%u %s W=%u %s", EIG::size, EIG::vectors, label, W, coh ? "coh" : "cov");
    ++total;
    if (!v.pass) ++failures;
    print(v.pass ? "ok  " : "FAIL", name, v, o);
}

template <class EIG>
static void case_spectrum(const char* label, const std::vector<ld>& lam, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    mat A = with_spectrum(lam, rng);
    // Round to float first: the reference solves exactly what the library sees.
    for (auto& x : A.a) x = cl(float(x.real()), float(x.imag()));
    for (unsigned i = 0; i < A.n; ++i) A(i, i) = cl(A(i, i).real(), 0);
    for (unsigned i = 0; i < A.n; ++i)
        for (unsigned j = 0; j < i; ++j) A(i, j) = std::conj(A(j, i));
    const eig ref = reference_eig(A);
    const outcome o = run_matrix<EIG>(A);
    const verdict v = check(A, ref, o, EIG::vectors, EIG::default_tol, 0);
    char name[128];
    std::snprintf(name, sizeof name, "N=%u K=%u %s", EIG::size, EIG::vectors, label);
    ++total;
    if (!v.pass) ++failures;
    print(v.pass ? "ok  " : "FAIL", name, v, o);
}

template <unsigned N, unsigned K, unsigned P = 3>
static void sweep() {
    using E = tceig::Block<tceig::Size<N>, tceig::Vectors<K>, tceig::Oversample<P>>;
    // Phase-linking regimes: high / moderate / low coherence, long and short memory.
    case_stack<E>("g0=.9 ginf=.2 tau=8", 2 * N + 20, 0.9L, 0.2L, 8, true, 11 + N);
    case_stack<E>("g0=.7 ginf=.05 tau=3", 2 * N + 20, 0.7L, 0.05L, 3, true, 12 + N);
    case_stack<E>("g0=.5 ginf=0 tau=2", 4 * N, 0.5L, 0.0L, 2, true, 13 + N);
    case_stack<E>("g0=.9 ginf=.3 tau=10 (cov)", 2 * N + 20, 0.9L, 0.3L, 10, false, 14 + N);
    case_stack<E>("rank-deficient W<N", N / 2 + 1 > K + 1 ? N / 2 + 1 : K + 2, 0.8L, 0.2L, 5, false, 15 + N);
    std::vector<ld> geo(N), clus(N), deficient(N, 0);
    for (unsigned i = 0; i < N; ++i) geo[i] = std::pow(0.7L, ld(i));
    for (unsigned i = 0; i < N; ++i) clus[i] = i < K ? 10 - ld(i) * 0.5L : 1 + 0.01L * ld(i % 7);
    for (unsigned i = 0; i < K + 1 && i < N; ++i) deficient[i] = 5 - ld(i);
    case_spectrum<E>("spectrum geometric 0.7^i", geo, 21 + N);
    case_spectrum<E>("spectrum K-separated + cluster", clus, 22 + N);
    case_spectrum<E>("spectrum rank K+1", deficient, 23 + N);
}

int main() {
    sweep<8, 1>();
    sweep<16, 1>();
    sweep<16, 3>();
    sweep<24, 1>();
    sweep<32, 1>();
    sweep<32, 4>();
    sweep<48, 1>();
    sweep<64, 1>();
    sweep<64, 2>();
    sweep<32, 4, 8>();  // basis 12 > register limit: exercises the in-LDS B x B fallbacks
    std::printf("%d / %d passed\n", total - failures, total);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
