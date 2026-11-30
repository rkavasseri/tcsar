// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tceig test support: long-double reference eigensolver (cyclic complex
// Jacobi, full spectrum), synthetic InSAR stacks and Hermitian matrices with
// prescribed spectra. Independent of the library code.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

namespace tceig_test {

using ld = long double;
using cl = std::complex<ld>;
constexpr ld kPi = 3.141592653589793238462643383279502884L;

struct mat {
    unsigned n;
    std::vector<cl> a;  // row-major
    explicit mat(unsigned n_) : n(n_), a(std::size_t(n_) * n_) {}
    cl& operator()(unsigned i, unsigned j) { return a[std::size_t(i) * n + j]; }
    cl operator()(unsigned i, unsigned j) const { return a[std::size_t(i) * n + j]; }
};

struct eig {
    std::vector<ld> lam;          // descending
    std::vector<std::vector<cl>> vec;  // vec[k][i]
};

// Full Hermitian EVD by cyclic Jacobi in long double.
inline eig reference_eig(mat A) {
    const unsigned n = A.n;
    mat U(n);
    for (unsigned i = 0; i < n; ++i) U(i, i) = 1;
    for (int sweep = 0; sweep < 60; ++sweep) {
        ld off = 0, tot = 0;
        for (unsigned p = 0; p < n; ++p)
            for (unsigned q = 0; q < n; ++q) (p == q ? tot : off) += std::norm(A(p, q));
        if (off <= 1e-36L * (tot + off)) break;
        for (unsigned p = 0; p < n; ++p)
            for (unsigned q = p + 1; q < n; ++q) {
                const ld b = std::abs(A(p, q));
                if (b == 0) continue;
                const cl e = A(p, q) / b;
                const ld tau = (A(q, q).real() - A(p, p).real()) / (2 * b);
                const ld t = (tau >= 0 ? 1 : -1) / (std::fabs(tau) + std::sqrt(1 + tau * tau));
                const ld c = 1 / std::sqrt(1 + t * t), s = t * c;
                // Rotation G with G^H A G zeroing (p,q).
                const cl gpp = c, gpq = s, gqp = -s * std::conj(e), gqq = c * std::conj(e);
                for (unsigned k = 0; k < n; ++k) {
                    const cl ap = A(k, p), aq = A(k, q);
                    A(k, p) = ap * gpp + aq * gqp;
                    A(k, q) = ap * gpq + aq * gqq;
                    const cl up = U(k, p), uq = U(k, q);
                    U(k, p) = up * gpp + uq * gqp;
                    U(k, q) = up * gpq + uq * gqq;
                }
                for (unsigned k = 0; k < n; ++k) {
                    const cl ap = A(p, k), aq = A(q, k);
                    A(p, k) = std::conj(gpp) * ap + std::conj(gqp) * aq;
                    A(q, k) = std::conj(gpq) * ap + std::conj(gqq) * aq;
                }
            }
    }
    std::vector<unsigned> idx(n);
    for (unsigned i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](unsigned x, unsigned y) { return A(x, x).real() > A(y, y).real(); });
    eig r;
    for (unsigned k : idx) {
        r.lam.push_back(A(k, k).real());
        std::vector<cl> v(n);
        for (unsigned i = 0; i < n; ++i) v[i] = U(i, k);
        r.vec.push_back(v);
    }
    return r;
}

// Random unitary via modified Gram-Schmidt on a complex Gaussian matrix.
inline mat random_unitary(unsigned n, std::mt19937_64& rng) {
    std::normal_distribution<double> g;
    mat Q(n);
    for (auto& x : Q.a) x = cl(g(rng), g(rng));
    for (unsigned j = 0; j < n; ++j) {
        for (int pass = 0; pass < 2; ++pass)
            for (unsigned k = 0; k < j; ++k) {
                cl d = 0;
                for (unsigned i = 0; i < n; ++i) d += std::conj(Q(i, k)) * Q(i, j);
                for (unsigned i = 0; i < n; ++i) Q(i, j) -= d * Q(i, k);
            }
        ld s = 0;
        for (unsigned i = 0; i < n; ++i) s += std::norm(Q(i, j));
        s = std::sqrt(s);
        for (unsigned i = 0; i < n; ++i) Q(i, j) /= s;
    }
    return Q;
}

// A = Q diag(lam) Q^H.
inline mat with_spectrum(const std::vector<ld>& lam, std::mt19937_64& rng) {
    const unsigned n = unsigned(lam.size());
    const mat Q = random_unitary(n, rng);
    mat A(n);
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j) {
            cl s = 0;
            for (unsigned k = 0; k < n; ++k) s += Q(i, k) * lam[k] * std::conj(Q(j, k));
            A(i, j) = s;
        }
    return A;
}

// Synthetic distributed-scatterer stack: W looks of N dates drawn from
// Sigma = diag(e^{j phi}) Gamma0 diag(e^{-j phi}), Gamma0_ij =
// (g0 - ginf) exp(-|i-j|/tau) + ginf. Returns samples z[w * N + i] and phi.
struct stack {
    unsigned n, w;
    std::vector<std::complex<float>> z;
    std::vector<ld> phi;
};
inline stack insar_stack(unsigned n, unsigned w, ld g0, ld ginf, ld tau, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(-kPi, kPi);
    std::normal_distribution<double> g;
    stack s{n, w, {}, {}};
    s.phi.resize(n);
    for (unsigned i = 0; i < n; ++i) s.phi[i] = i == 0 ? 0 : u(rng);
    mat S(n);
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j) {
            const ld d = i > j ? i - j : j - i;
            const ld gam = i == j ? 1 : (g0 - ginf) * std::exp(-d / tau) + ginf;
            S(i, j) = gam * std::polar<ld>(1, s.phi[i] - s.phi[j]);
        }
    // Cholesky S = L L^H.
    mat L(n);
    for (unsigned j = 0; j < n; ++j) {
        ld d = S(j, j).real();
        for (unsigned k = 0; k < j; ++k) d -= std::norm(L(j, k));
        L(j, j) = std::sqrt(std::max<ld>(d, 1e-30L));
        for (unsigned i = j + 1; i < n; ++i) {
            cl t = S(i, j);
            for (unsigned k = 0; k < j; ++k) t -= L(i, k) * std::conj(L(j, k));
            L(i, j) = t / L(j, j).real();
        }
    }
    s.z.resize(std::size_t(w) * n);
    std::vector<cl> gv(n);
    for (unsigned k = 0; k < w; ++k) {
        for (auto& x : gv) x = cl(g(rng), g(rng)) / std::sqrt(ld(2));
        for (unsigned i = 0; i < n; ++i) {
            cl t = 0;
            for (unsigned j = 0; j <= i; ++j) t += L(i, j) * gv[j];
            s.z[std::size_t(k) * n + i] = std::complex<float>(float(t.real()), float(t.imag()));
        }
    }
    return s;
}

// Reference covariance / coherence from the same float samples.
inline mat reference_covariance(const stack& s, bool coherence) {
    mat C(s.n);
    for (unsigned k = 0; k < s.w; ++k)
        for (unsigned i = 0; i < s.n; ++i)
            for (unsigned j = 0; j < s.n; ++j)
                C(i, j) += cl(s.z[std::size_t(k) * s.n + i]) * std::conj(cl(s.z[std::size_t(k) * s.n + j]));
    for (auto& x : C.a) x /= ld(s.w);
    if (coherence) {
        std::vector<ld> d(s.n);
        for (unsigned i = 0; i < s.n; ++i) d[i] = C(i, i).real();
        for (unsigned i = 0; i < s.n; ++i)
            for (unsigned j = 0; j < s.n; ++j) C(i, j) /= std::sqrt(d[i] * d[j]);
    }
    return C;
}

}  // namespace tceig_test
