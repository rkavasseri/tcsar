// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// Shared accuracy checks for host and device tests. A run produces, per
// problem: the matrix the library formed, K eigenvalues and vectors, the
// iteration count and convergence flag. Bounds (FP32, u = 2^-24):
//   matrix:      max |C - C_ref| <= 8 u sqrt(W) max|C_ref|      (HERK rounding)
//   eigenvalue:  |lam_k - lam_k,ref| <= 2 tol lam_1 + 4 u N lam_1
//   eigenvector: sin(theta_k) <= 2 (tol + 4 u N) lam_1 / gap_k     (Davis-Kahan)
//   phases:      |phi_i - phi_i,ref| <= 2 sin(theta_1) / |v_ref,i| / sqrt(N)
// where tol is the solver's stopping tolerance (residual <= tol lam_1).
#pragma once

#include <cstdio>
#include <string>

#include "reference.h"

namespace tceig_test {

constexpr ld kU = 5.9604644775390625e-8L;  // 2^-24

struct outcome {
    std::vector<std::complex<float>> C;           // N*N row-major (from the library)
    std::vector<float> lam;                       // K
    std::vector<std::vector<std::complex<float>>> vec;  // K x N
    std::vector<std::complex<float>> phases;      // N (leading vector, date 0 ref)
    unsigned iterations = 0;
    bool converged = false;
};

struct verdict {
    bool pass = true;
    ld c_err = 0, lam_err = 0, sin_theta = 0, sin_bound = 0, phase_err = 0, residual = 0;
    ld e2e_sin = 0, e2e_bound = 0;  // vs the exact covariance (includes HERK error)
};

inline mat to_mat(const std::vector<std::complex<float>>& C, unsigned n) {
    mat A(n);
    for (unsigned i = 0; i < n * n; ++i) A.a[i] = cl(C[i]);
    return A;
}

// End to end: leading vector of the library vs that of the exact covariance.
// Davis-Kahan with the perturbation ||dC||_2 <= N max|dC| plus solver residual.
inline void check_e2e(verdict& v, const mat& Cexact, const eig& ref_exact, const outcome& o, ld tol) {
    const unsigned n = Cexact.n;
    const ld l1 = std::max<ld>(std::fabs(ref_exact.lam[0]), 1e-30L);
    const ld gap = ref_exact.lam[0] - (n > 1 ? ref_exact.lam[1] : 0);
    cl d = 0;
    ld nv = 0;
    for (unsigned i = 0; i < n; ++i) {
        d += std::conj(ref_exact.vec[0][i]) * cl(o.vec[0][i]);
        nv += std::norm(cl(o.vec[0][i]));
    }
    v.e2e_sin = std::sqrt(std::max<ld>(0, 1 - std::norm(d) / nv));
    v.e2e_bound = std::min<ld>(1, 2 * ((tol + 4 * kU * n) * l1 + n * v.c_err) / std::max<ld>(gap, 1e-30L));
    if (v.e2e_sin > v.e2e_bound) v.pass = false;
}

inline verdict check(const mat& Cref, const eig& ref, const outcome& o, unsigned K, ld tol, ld herk_bound) {
    const unsigned n = Cref.n;
    verdict v;
    ld cmax = 0;
    for (unsigned i = 0; i < n * n; ++i) {
        cmax = std::max(cmax, std::abs(Cref.a[i]));
        v.c_err = std::max(v.c_err, std::abs(cl(o.C[i]) - Cref.a[i]));
    }
    if (herk_bound >= 0 && v.c_err > herk_bound * std::max<ld>(cmax, 1e-30L)) v.pass = false;
    const ld l1 = std::max<ld>(std::fabs(ref.lam[0]), 1e-30L);
    const ld floor = 4 * kU * n;
    if (!o.converged) v.pass = false;
    for (unsigned k = 0; k < K; ++k) {
        const ld dl = std::fabs(ld(o.lam[k]) - ref.lam[k]) / l1;
        v.lam_err = std::max(v.lam_err, dl);
        if (dl > 2 * tol + floor) v.pass = false;
        // Residual against the reference matrix, in long double.
        ld r = 0, nv = 0;
        for (unsigned i = 0; i < n; ++i) {
            cl s = 0;
            for (unsigned j = 0; j < n; ++j) s += Cref(i, j) * cl(o.vec[k][j]);
            s -= ld(o.lam[k]) * cl(o.vec[k][i]);
            r += std::norm(s);
            nv += std::norm(cl(o.vec[k][i]));
        }
        v.residual = std::max(v.residual, std::sqrt(r) / l1);
        if (std::fabs(nv - 1) > 1e-5L) v.pass = false;
        cl d = 0;
        for (unsigned i = 0; i < n; ++i) d += std::conj(ref.vec[k][i]) * cl(o.vec[k][i]);
        const ld st = std::sqrt(std::max<ld>(0, 1 - std::norm(d) / nv));
        ld gap = ref.lam[k] - (k + 1 < n ? ref.lam[k + 1] : ref.lam[k] - l1);
        if (k > 0) gap = std::min(gap, ref.lam[k - 1] - ref.lam[k]);
        const ld bound = std::min<ld>(1, 2 * (tol + floor) * l1 / std::max<ld>(gap, 1e-30L));
        v.sin_theta = std::max(v.sin_theta, st);
        v.sin_bound = std::max(v.sin_bound, bound);
        if (st > bound) v.pass = false;
    }
    // Phase-linking output vs reference leading vector (date-0 referenced).
    if (!o.phases.empty()) {
        const cl r0 = ref.vec[0][0] / std::abs(ref.vec[0][0]);
        for (unsigned i = 0; i < n; ++i) {
            const cl rv = std::conj(r0) * ref.vec[0][i];
            const ld e = std::fabs(std::arg(cl(o.phases[i]) * std::conj(rv)));
            v.phase_err = std::max(v.phase_err, e);
        }
    }
    return v;
}

inline void print(const char* tag, const std::string& name, const verdict& v, const outcome& o) {
    std::printf("%s %-50s it=%3u C=%.1e dlam=%.1e sin=%.1e (<= %.1e) res=%.1e dphi=%.1e", tag, name.c_str(),
                o.iterations, double(v.c_err), double(v.lam_err), double(v.sin_theta), double(v.sin_bound),
                double(v.residual), double(v.phase_err));
    if (v.e2e_bound > 0) std::printf(" e2e=%.1e (<= %.1e)", double(v.e2e_sin), double(v.e2e_bound));
    std::printf("\n");
}

}  // namespace tceig_test
