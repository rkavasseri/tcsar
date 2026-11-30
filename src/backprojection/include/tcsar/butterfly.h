// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcsar/butterfly.h (K4.1): GPU Chebyshev butterfly for frequency-domain
// back-projection,
//
//   u(x) = sum_{p,k} f(p,k) exp(j k R(x, s_p)),   R = |x - (xp, s_p, h)|
//
// Same algorithm as the FP64 reference k4/butterfly_ref.h (K4.0), arranged so
// that every level is one fixed matrix times a large batch of box pairs, which
// is the shape K4.2 moves onto matrix cores:
//
//   unit = (parent target box Ap, parent source box B): reads the 4 child-
//   source coefficient vectors D[Ap][Bc] (4r), writes the 4 child-target
//   vectors D'[A][B] (4r). 4^(L-1) units at every level.
//     source side (l <= L/2): w_A = phase(A) .* [D[Ap][B0..3]];  D'[A] = phase .* (M_src (r x 4r) w_A)
//     target side (l >  L/2): w_c = phase(c) .* D[Ap][Bc];       D'[A] = sum_c phase .* (M_A^T (r x r) w_c)
//   M_* are the 4 fixed child->parent Lagrange matrices (FP32, built in FP64).
//
// Precision: coefficients and products in FP32; every phase k R is evaluated
// in FP64 and reduced mod 2 pi before an FP32 sincos (measured FP32
// arithmetic error 3-5e-7, far below the interpolation error). K4.2 lever:
// inside a level each side varies only over the SMALL box (source box for
// l <= L/2, target box above), so FP64 once per unit + FP32 offsets (the K8
// trick) keeps phase errors ~1e-5 rad there; only the leaf and root stages
// span whole domains and need FP64 per point.
//
// Requirements: nx, ny, np, nk divisible by 2^L; 4 <= q <= 8; L >= 1.
#pragma once

#include <tcsar/backprojection.h>

#include <cstddef>
#include <vector>

namespace tcsar::k4 {

using cf = tccore::complex<float>;
using bp::reduce_pi;
using bp::sqrt_d;
using bp::floor_d;
constexpr unsigned kMaxQ = 8;

// Problem geometry (same fields as the K4.0 reference problem, without data).
struct geom {
    unsigned nx, ny;  // targets: X = x0 + i dx, Y = y0 + j dy, z = 0
    double x0, y0, dx, dy;
    unsigned np, nk;  // sources: pulse at (xp, s0 + p ds, h), wavenumber k0 + m dk
    double s0, ds, k0, dk, xp, h;
};

struct params {
    unsigned L, Lh, q, r;
    unsigned nx, ny, np, nk;
    double x0, y0, dx, dy, s0, ds, k0, dk, xp, h2;
    double tx0, twx, ty0, twy, ss0, sws, sk0, swk;  // cell-centred domains
    double z[kMaxQ];                                 // Chebyshev nodes on [-1/2, 1/2]
    float zf[kMaxQ], inv[kMaxQ][kMaxQ];              // FP32 nodes, 1/(z_i - z_m)
    unsigned exact;                                  // 1: FP64 phase everywhere (K4.1); 0: FP64 ref + FP32 offsets
};

TCCORE_HD inline double pow2(unsigned l) { return double(1ull << l); }

// exp(sign j k R(X, Y; s)), FP64 phase reduced to [-pi, pi) before FP32 sincos.
TCCORE_HD inline cf cis_phi(const params& P, double X, double Y, double s, double k, double sign) {
    const double ex = X - P.xp, ey = Y - s;
    const double ph = sign * k * sqrt_d(ex * ex + ey * ey + P.h2) * 0.31830988618379067154;
    return tccore::cis_pi(float(reduce_pi(ph)));
}
TCCORE_HD inline float lag(const params& P, unsigned i, float t) {
    float v = 1.0f;
    for (unsigned m = 0; m < P.q; ++m)
        if (m != i) v *= (t - P.zf[m]) * P.inv[i][m];
    return v;
}
TCCORE_HD inline cf cmul(cf a, cf b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
TCCORE_HD inline cf cfma(cf acc, float m, cf w) { return {acc.re + m * w.re, acc.im + m * w.im}; }

// Target box (level l: 2^l x 2^l boxes) centre and grid point; source box (2^m x 2^m).
TCCORE_HD inline void tbox_centre(const params& P, unsigned l, unsigned ai, unsigned aj, double& cx, double& cy) {
    cx = P.tx0 + (ai + 0.5) * P.twx / pow2(l);
    cy = P.ty0 + (aj + 0.5) * P.twy / pow2(l);
}
TCCORE_HD inline void tgrid(const params& P, unsigned l, unsigned ai, unsigned aj, unsigned s, double& x, double& y) {
    tbox_centre(P, l, ai, aj, x, y);
    x += P.z[s % P.q] * P.twx / pow2(l);
    y += P.z[s / P.q] * P.twy / pow2(l);
}
TCCORE_HD inline void sbox_centre(const params& P, unsigned m, unsigned bs, unsigned bk, double& cs, double& ck) {
    cs = P.ss0 + (bs + 0.5) * P.sws / pow2(m);
    ck = P.sk0 + (bk + 0.5) * P.swk / pow2(m);
}
TCCORE_HD inline void sgrid(const params& P, unsigned m, unsigned bs, unsigned bk, unsigned t, double& s, double& k) {
    sbox_centre(P, m, bs, bk, s, k);
    s += P.z[t % P.q] * P.sws / pow2(m);
    k += P.z[t / P.q] * P.swk / pow2(m);
}

// ---- phases: FP64 reference + FP32 offsets ------------------------------------------
// A reference point (X, Y; s, k) carries Phi_c = k R_c in FP64 (reduced). A
// nearby point (X+ox, Y+oy; s+os, k+ok) then costs only FP32:
//   R^2 = R_c^2 (1 + eps), eps = (2(a_x ox + a_y d) + ox^2 + d^2) / R_c^2, d = oy - os
//   dR = R_c eps / (1 + sqrt(1 + eps));  Phi = Phi_c + k dR + ok R_c
// (a = (X - xp, Y - s)). FP32 error ~ u (|k dR| + |ok R_c|) ~ 1e-5 rad inside a
// level, where one side always varies over a small box. P.exact = 1 evaluates
// every phase in FP64 instead (the K4.1 path).
struct phase_ref {
    double X, Y, s, k;
    float ax, ay, rc, inv_rc2, k_pi, k_pi_lo, rc_pi, rc_pi_lo, ph0;
};
TCCORE_HD inline float fma_f(float a, float b, float c) {
#if defined(TCCORE_DEVICE_PASS)
    return fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
TCCORE_HD inline phase_ref make_ref(const params& P, double X, double Y, double s, double k) {
    phase_ref f;
    f.X = X; f.Y = Y; f.s = s; f.k = k;
    const double ax = X - P.xp, ay = Y - s, rc2 = ax * ax + ay * ay + P.h2, rc = sqrt_d(rc2);
    f.ax = float(ax);
    f.ay = float(ay);
    f.rc = float(rc);
    f.inv_rc2 = float(1.0 / rc2);
    f.k_pi = float(k * 0.31830988618379067154);
    f.k_pi_lo = float(k * 0.31830988618379067154 - double(f.k_pi));
    f.rc_pi = float(rc * 0.31830988618379067154);
    f.rc_pi_lo = float(rc * 0.31830988618379067154 - double(f.rc_pi));
    f.ph0 = float(reduce_pi(k * rc * 0.31830988618379067154));
    return f;
}
TCCORE_HD inline cf cis_at(const params& P, const phase_ref& f, double ox, double oy, double os, double ok, float sign) {
    if (P.exact) return cis_phi(P, f.X + ox, f.Y + oy, f.s + os, f.k + ok, sign);
    const float fx = float(ox), d = float(oy - os), fk = float(ok);
    const float eps = (2.0f * (f.ax * fx + f.ay * d) + (fx * fx + d * d)) * f.inv_rc2;
    const float dR = f.rc * eps / (1.0f + bp::sqrt_f(1.0f + eps));
    // The two large products (up to ~1e3 rad) are formed exactly as hi + lo
    // (FMA error term, hi/lo constants); hi is reduced mod 2 exactly before summing.
    const float p1 = fk * f.rc_pi, e1 = fma_f(fk, f.rc_pi, -p1) + fk * f.rc_pi_lo;
    const float p2 = f.k_pi * dR, e2 = fma_f(f.k_pi, dR, -p2) + f.k_pi_lo * dR;
    const float ph = f.ph0 + bp::reduce_pi_f(p1) + bp::reduce_pi_f(p2) + (e1 + e2 + fk * dR * 0.31830988618379067f);
    return tccore::cis_pi(bp::reduce_pi_f(sign * ph));
}

// ---- stages (one call per thread index; shared by the kernels and the host emulation) ----

// Leaf weights: w[p nk + m] = f exp(+j Phi(x_root, s_p, k_m)). FP64 per point
// (the source varies over the whole domain).
TCCORE_HD inline void leaf_weight(const params& P, const cf* f, cf* w, std::size_t idx) {
    const unsigned p = unsigned(idx / P.nk), m = unsigned(idx % P.nk);
    double ax, ay;
    tbox_centre(P, 0, 0, 0, ax, ay);
    w[idx] = cmul(f[idx], cis_phi(P, ax, ay, P.s0 + p * P.ds, P.k0 + m * P.dk, 1.0));
}
// Leaf coefficients of box b (b = bk 2^L + bs): D[b r + t] for all t; one call per box.
TCCORE_HD inline void leaf_coef(const params& P, const cf* w, cf* D, std::size_t b_) {
    const unsigned r = P.r, nb = 1u << P.L, b = unsigned(b_);
    const unsigned bs = b % nb, bk = b / nb, pp = P.np / nb, mm = P.nk / nb;
    double cs, ck, ax, ay;
    sbox_centre(P, P.L, bs, bk, cs, ck);
    tbox_centre(P, 0, 0, 0, ax, ay);
    const phase_ref f = make_ref(P, ax, ay, cs, ck);
    const double ws = P.sws / nb, wk = P.swk / nb;
    for (unsigned t = 0; t < r; ++t) {
        cf acc = {0.0f, 0.0f};
        for (unsigned m = bk * mm; m < (bk + 1) * mm; ++m) {
            const float lk = lag(P, t / P.q, float((P.k0 + m * P.dk - ck) / wk));
            for (unsigned p = bs * pp; p < (bs + 1) * pp; ++p) {
                const float ls = lag(P, t % P.q, float((P.s0 + p * P.ds - cs) / ws));
                acc = cfma(acc, ls * lk, w[std::size_t(p) * P.nk + m]);
            }
        }
        D[std::size_t(b) * r + t] = cmul(acc, cis_at(P, f, 0, 0, P.z[t % P.q] * ws, P.z[t / P.q] * wk, -1.0f));
    }
}
// Switch at level l: out[pair r + s] = sum_t exp(j Phi(x^A_s, y^B_t)) D[pair r + t].
TCCORE_HD inline void switch_coef(const params& P, unsigned l, const cf* D, cf* out, std::size_t idx) {
    const unsigned r = P.r, na = 1u << l, ms = P.L - l, nbs = 1u << ms;
    const unsigned s = unsigned(idx % r);
    const std::size_t pair = idx / r;
    const unsigned a = unsigned(pair / (std::size_t(nbs) * nbs)), b = unsigned(pair % (std::size_t(nbs) * nbs));
    double cx, cy, cs, ck;
    tbox_centre(P, l, a % na, a / na, cx, cy);
    sbox_centre(P, ms, b % nbs, b / nbs, cs, ck);
    const phase_ref f = make_ref(P, cx, cy, cs, ck);
    const double ox = P.z[s % P.q] * P.twx / pow2(l), oy = P.z[s / P.q] * P.twy / pow2(l);
    const double ws = P.sws / pow2(ms), wk = P.swk / pow2(ms);
    const cf* d = D + pair * r;
    cf acc = {0.0f, 0.0f};
    for (unsigned t = 0; t < r; ++t) {
        const cf h = cis_at(P, f, ox, oy, P.z[t % P.q] * ws, P.z[t / P.q] * wk, 1.0f), v = d[t];
        acc.re += h.re * v.re - h.im * v.im;
        acc.im += h.re * v.im + h.im * v.re;
    }
    out[idx] = acc;
}

// Level l unit g: stage 0 builds 4 phase references, stage 1 fills the LDS
// weights, stage 2 does the fixed-matrix product and writes the 4 child-target
// vectors. M: plan::matrices(): M[c][t][u], then MT[c][u][t] (8 r r floats).
struct unit {
    unsigned api, apj, apidx, bs, bk, b, nbs, nbc, na, ms;
};
TCCORE_HD inline unit decode(const params& P, unsigned l, std::size_t g) {
    unit U;
    U.ms = P.L - l;
    U.nbs = 1u << U.ms;
    U.nbc = 2 * U.nbs;
    U.na = 1u << l;
    const unsigned nap = U.na / 2;
    U.b = unsigned(g % (std::size_t(U.nbs) * U.nbs));
    U.apidx = unsigned(g / (std::size_t(U.nbs) * U.nbs));
    U.api = U.apidx % nap;
    U.apj = U.apidx / nap;
    U.bs = U.b % U.nbs;
    U.bk = U.b / U.nbs;
    return U;
}
TCCORE_HD inline const cf* child_in(const params& P, const unit& U, const cf* D, unsigned cb) {
    const unsigned cs = 2 * U.bs + (cb & 1), ck = 2 * U.bk + (cb >> 1);
    return D + (std::size_t(U.apidx) * U.nbc * U.nbc + std::size_t(ck) * U.nbc + cs) * P.r;
}
// References: source side ref[ca] = (centre of child target A, centre of parent
// source B); target side ref[cb] = (centre of parent target Ap, centre of child source Bc).
TCCORE_HD inline void level_stage0(const params& P, unsigned l, bool src, const unit& U, phase_ref* ref, unsigned c) {
    double x, y, s, k;
    if (src) {
        tbox_centre(P, l, 2 * U.api + (c & 1), 2 * U.apj + (c >> 1), x, y);
        sbox_centre(P, U.ms, U.bs, U.bk, s, k);
    } else {
        tbox_centre(P, l - 1, U.api, U.apj, x, y);
        sbox_centre(P, U.ms + 1, 2 * U.bs + (c & 1), 2 * U.bk + (c >> 1), s, k);
    }
    ref[c] = make_ref(P, x, y, s, k);
}
// Offsets of the source grid point u of child cb (source level ms + 1) from the parent B centre.
TCCORE_HD inline void child_src_offset(const params& P, const unit& U, unsigned cb, unsigned u, double& os, double& ok) {
    const double ws = P.sws / pow2(U.ms), wk = P.swk / pow2(U.ms);
    os = ((cb & 1) ? 0.25 : -0.25) * ws + 0.5 * P.z[u % P.q] * ws;
    ok = ((cb >> 1) ? 0.25 : -0.25) * wk + 0.5 * P.z[u / P.q] * wk;
}
// Source side: w[ca][cb][u] (16 r); target side: w[cb][u] (4 r).
TCCORE_HD inline void level_stage1(const params& P, unsigned l, bool src, const unit& U, const phase_ref* ref, const cf* D,
                                   cf* w, unsigned e) {
    const unsigned r = P.r;
    if (src) {
        const unsigned ca = e / (4 * r), cb = (e / r) % 4, u = e % r;
        double os, ok;
        child_src_offset(P, U, cb, u, os, ok);
        w[e] = cmul(child_in(P, U, D, cb)[u], cis_at(P, ref[ca], 0, 0, os, ok, 1.0f));
    } else {
        const unsigned cb = e / r, u = e % r;
        const double ox = P.z[u % P.q] * P.twx / pow2(l - 1), oy = P.z[u / P.q] * P.twy / pow2(l - 1);
        w[e] = cmul(child_in(P, U, D, cb)[u], cis_at(P, ref[cb], ox, oy, 0, 0, -1.0f));
    }
}
TCCORE_HD inline void level_stage2(const params& P, unsigned l, bool src, const unit& U, const phase_ref* ref,
                                   const float* M, const cf* w, cf* Dn, unsigned o) {
    const unsigned r = P.r, ca = o / r, t = o % r;
    const unsigned ai = 2 * U.api + (ca & 1), aj = 2 * U.apj + (ca >> 1);
    cf acc = {0.0f, 0.0f};
    if (src) {
        // out_t = sum_{cb,u} M[cb][t][u] w[ca][cb][u]: row t of the fixed r x 4r matrix,
        // read from the transposed copy MT[cb][u][t] (second half of M) so that
        // threads t of a wave read consecutive addresses.
        const cf* wa = w + ca * 4 * r;
        for (unsigned cb = 0; cb < 4; ++cb) {
            const float* m = M + (std::size_t(4 + cb) * r) * r + t;
            for (unsigned u = 0; u < r; ++u) acc = cfma(acc, m[std::size_t(u) * r], wa[cb * r + u]);
        }
        const double os = P.z[t % P.q] * P.sws / pow2(U.ms), ok = P.z[t / P.q] * P.swk / pow2(U.ms);
        acc = cmul(acc, cis_at(P, ref[ca], 0, 0, os, ok, -1.0f));
    } else {
        // out_t = sum_cb phase(t, cb) sum_u M[ca][u][t] w[cb][u]: column t of M_ca, per child cb.
        const float* m = M + std::size_t(ca) * r * r;
        const double wx = P.twx / pow2(l), wy = P.twy / pow2(l);
        const double ox = ((ca & 1) ? 0.5 : -0.5) * wx + P.z[t % P.q] * wx;  // from the Ap centre
        const double oy = ((ca >> 1) ? 0.5 : -0.5) * wy + P.z[t / P.q] * wy;
        for (unsigned cb = 0; cb < 4; ++cb) {
            cf v = {0.0f, 0.0f};
            for (unsigned u = 0; u < r; ++u) v = cfma(v, m[std::size_t(u) * r + t], w[cb * r + u]);
            const cf h = cis_at(P, ref[cb], ox, oy, 0, 0, 1.0f);
            acc.re += h.re * v.re - h.im * v.im;
            acc.im += h.re * v.im + h.im * v.re;
        }
    }
    Dn[(std::size_t(ai + aj * U.na) * U.nbs * U.nbs + U.b) * r + t] = acc;
}

// Final: pre-phase each leaf box's coefficients (one call per box), then
// Lagrange-evaluate each pixel.
TCCORE_HD inline void final_prephase(const params& P, cf* D, std::size_t a_) {
    const unsigned na = 1u << P.L, a = unsigned(a_);
    double cx, cy, y0s, y0k;
    tbox_centre(P, P.L, a % na, a / na, cx, cy);
    sbox_centre(P, 0, 0, 0, y0s, y0k);
    const phase_ref f = make_ref(P, cx, cy, y0s, y0k);
    for (unsigned s = 0; s < P.r; ++s) {
        cf& d = D[std::size_t(a) * P.r + s];
        d = cmul(d, cis_at(P, f, P.z[s % P.q] * P.twx / na, P.z[s / P.q] * P.twy / na, 0, 0, -1.0f));
    }
}
TCCORE_HD inline void final_pixel(const params& P, const cf* D, cf* img, std::size_t idx) {
    const unsigned na = 1u << P.L, i = unsigned(idx % P.nx), j = unsigned(idx / P.nx);
    const unsigned ai = i / (P.nx / na), aj = j / (P.ny / na);
    const double X = P.x0 + i * P.dx, Y = P.y0 + j * P.dy;
    double cx, cy, y0s, y0k;
    tbox_centre(P, P.L, ai, aj, cx, cy);
    sbox_centre(P, 0, 0, 0, y0s, y0k);
    const float ux = float((X - cx) / (P.twx / na)), uy = float((Y - cy) / (P.twy / na));
    float lx[kMaxQ], ly[kMaxQ];
    for (unsigned m = 0; m < P.q; ++m) {
        lx[m] = lag(P, m, ux);
        ly[m] = lag(P, m, uy);
    }
    const cf* d = D + (std::size_t(aj) * na + ai) * P.r;
    cf acc = {0.0f, 0.0f};
    for (unsigned s = 0; s < P.r; ++s) acc = cfma(acc, lx[s % P.q] * ly[s / P.q], d[s]);
    img[idx] = cmul(acc, cis_phi(P, X, Y, y0s, y0k, 1.0));
}

// ---- plan: parameters, fixed matrices, host emulation ------------------------------
template <unsigned Q>
TCCORE_HD constexpr unsigned level_threads() { return ((4 * Q * Q + 63) / 64) * 64; }

class plan {
  public:
    plan(const geom& g, unsigned L, unsigned q, bool exact_phase = false) {
        params& P = P_;
        P.exact = exact_phase ? 1u : 0u;
        P.L = L;
        P.Lh = L / 2;
        P.q = q;
        P.r = q * q;
        P.nx = g.nx; P.ny = g.ny; P.np = g.np; P.nk = g.nk;
        P.x0 = g.x0; P.y0 = g.y0; P.dx = g.dx; P.dy = g.dy;
        P.s0 = g.s0; P.ds = g.ds; P.k0 = g.k0; P.dk = g.dk; P.xp = g.xp; P.h2 = g.h * g.h;
        P.tx0 = g.x0 - 0.5 * g.dx; P.twx = g.nx * g.dx;
        P.ty0 = g.y0 - 0.5 * g.dy; P.twy = g.ny * g.dy;
        P.ss0 = g.s0 - 0.5 * g.ds; P.sws = g.np * g.ds;
        P.sk0 = g.k0 - 0.5 * g.dk; P.swk = g.nk * g.dk;
        for (unsigned i = 0; i < kMaxQ; ++i) {
            P.z[i] = i < q ? 0.5 * std::cos(M_PI * (2.0 * i + 1.0) / (2.0 * q)) : 0.0;
            P.zf[i] = float(P.z[i]);
        }
        for (unsigned i = 0; i < kMaxQ; ++i)
            for (unsigned m = 0; m < kMaxQ; ++m) P.inv[i][m] = (i < q && m < q && i != m) ? float(1.0 / (P.z[i] - P.z[m])) : 0.0f;
        // M[c][t][u] = L^parent_t(child c grid point u), built in FP64; then the
        // transposed copies MT[c][u][t] = M[c][t][u] (used by the source side).
        const unsigned r = P.r;
        M_.resize(std::size_t(8) * r * r);
        auto lagd = [&](unsigned i, double t) {
            double v = 1;
            for (unsigned m = 0; m < q; ++m)
                if (m != i) v *= (t - P.z[m]) / (P.z[i] - P.z[m]);
            return v;
        };
        for (unsigned c = 0; c < 4; ++c) {
            const double ox = (c & 1) ? 0.25 : -0.25, oy = (c & 2) ? 0.25 : -0.25;
            for (unsigned t = 0; t < r; ++t)
                for (unsigned u = 0; u < r; ++u)
                    M_[(std::size_t(c) * r + t) * r + u] =
                        float(lagd(t % q, ox + 0.5 * P.z[u % q]) * lagd(t / q, oy + 0.5 * P.z[u / q]));
        }
        for (unsigned c = 0; c < 4; ++c)
            for (unsigned t = 0; t < r; ++t)
                for (unsigned u = 0; u < r; ++u)
                    M_[(std::size_t(4 + c) * r + u) * r + t] = M_[(std::size_t(c) * r + t) * r + u];
    }
    static bool supported(const geom& g, unsigned L, unsigned q) {
        const unsigned n = 1u << L;
        return L >= 1 && q >= 4 && q <= kMaxQ && g.nx % n == 0 && g.ny % n == 0 && g.np % n == 0 && g.nk % n == 0;
    }
    const params& p() const { return P_; }
    const std::vector<float>& matrices() const { return M_; }
    std::size_t pairs() const { return std::size_t(1) << (2 * P_.L); }  // box pairs per level (constant)
    std::size_t coef_count() const { return pairs() * P_.r; }

    // Host emulation of the device pipeline (same stage functions, same order).
    std::vector<cf> run_host(const cf* f) const {
        const params& P = P_;
        const std::size_t nsrc = std::size_t(P.np) * P.nk, nc = coef_count();
        std::vector<cf> w(nsrc), D(nc), Dn(nc), img(std::size_t(P.nx) * P.ny);
        for (std::size_t i = 0; i < nsrc; ++i) leaf_weight(P, f, w.data(), i);
        for (std::size_t b = 0; b < pairs(); ++b) leaf_coef(P, w.data(), D.data(), b);
        auto do_switch = [&](unsigned l) {
            for (std::size_t i = 0; i < nc; ++i) switch_coef(P, l, D.data(), Dn.data(), i);
            D.swap(Dn);
        };
        if (P.Lh == 0) do_switch(0);
        std::vector<cf> lds(16 * P.r);
        phase_ref ref[4];
        for (unsigned l = 1; l <= P.L; ++l) {
            const bool src = l <= P.Lh;
            const std::size_t units = pairs() / 4;
            for (std::size_t g = 0; g < units; ++g) {
                const unit U = decode(P, l, g);
                for (unsigned c = 0; c < 4; ++c) level_stage0(P, l, src, U, ref, c);
                for (unsigned e = 0; e < (src ? 16 : 4) * P.r; ++e) level_stage1(P, l, src, U, ref, D.data(), lds.data(), e);
                for (unsigned o = 0; o < 4 * P.r; ++o) level_stage2(P, l, src, U, ref, M_.data(), lds.data(), Dn.data(), o);
            }
            D.swap(Dn);
            if (l == P.Lh) do_switch(l);
        }
        for (std::size_t a = 0; a < pairs(); ++a) final_prephase(P, D.data(), a);
        for (std::size_t i = 0; i < img.size(); ++i) final_pixel(P, D.data(), img.data(), i);
        return img;
    }

  private:
    params P_;
    std::vector<float> M_;
};

#if defined(TCCORE_GPU)
constexpr unsigned kEwThreads = 256;

__global__ void __launch_bounds__(kEwThreads) leaf_weight_kernel(params P, const cf* __restrict__ f, cf* __restrict__ w) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(P.np) * P.nk) leaf_weight(P, f, w, i);
}
__global__ void __launch_bounds__(kEwThreads) leaf_coef_kernel(params P, const cf* __restrict__ w, cf* __restrict__ D, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) leaf_coef(P, w, D, i);
}
__global__ void __launch_bounds__(kEwThreads) switch_kernel(params P, unsigned l, const cf* __restrict__ D, cf* __restrict__ out, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) switch_coef(P, l, D, out, i);
}
// One block per unit; Q fixes the LDS size and block width.
template <unsigned Q, bool Src>
__global__ void __launch_bounds__(level_threads<Q>())
level_kernel(params P, unsigned l, const float* __restrict__ M, const cf* __restrict__ D, cf* __restrict__ Dn) {
    __shared__ cf w[(Src ? 16 : 4) * Q * Q];
    __shared__ phase_ref ref[4];
    const unit U = decode(P, l, blockIdx.x);
    constexpr unsigned r = Q * Q, T = level_threads<Q>();
    if (threadIdx.x < 4) level_stage0(P, l, Src, U, ref, threadIdx.x);
    __syncthreads();
    for (unsigned e = threadIdx.x; e < (Src ? 16 : 4) * r; e += T) level_stage1(P, l, Src, U, ref, D, w, e);
    __syncthreads();
    for (unsigned o = threadIdx.x; o < 4 * r; o += T) level_stage2(P, l, Src, U, ref, M, w, Dn, o);
}
__global__ void __launch_bounds__(kEwThreads) final_prephase_kernel(params P, cf* __restrict__ D, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) final_prephase(P, D, i);
}
__global__ void __launch_bounds__(kEwThreads) final_pixel_kernel(params P, const cf* __restrict__ D, cf* __restrict__ img) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(P.nx) * P.ny) final_pixel(P, D, img, i);
}

#if !defined(TCSAR_KERNELS_ONLY)
inline unsigned ew_blocks(std::size_t n) { return unsigned((n + kEwThreads - 1) / kEwThreads); }

template <unsigned Q>
inline void launch_level(const params& P, unsigned l, const float* M, const cf* D, cf* Dn) {
    const unsigned units = unsigned((std::size_t(1) << (2 * P.L)) / 4);
    if (l <= P.Lh)
        level_kernel<Q, true><<<units, level_threads<Q>()>>>(P, l, M, D, Dn);
    else
        level_kernel<Q, false><<<units, level_threads<Q>()>>>(P, l, M, D, Dn);
}

// Device pipeline. d_M: plan.matrices() on the device; d_w: np*nk cf;
// d_D0, d_D1: coef_count() cf each; d_img: nx*ny cf. Default stream.
// hook(name, ctx), if given, runs after each stage is enqueued (timing).
using stage_hook = void (*)(const char*, void*);
inline void run_device(const plan& pl, const float* d_M, const cf* d_f, cf* d_w, cf* d_D0, cf* d_D1, cf* d_img,
                       stage_hook hook = nullptr, void* ctx = nullptr) {
    auto mark = [&](const char* n) { if (hook) hook(n, ctx); };
    const params& P = pl.p();
    const std::size_t nsrc = std::size_t(P.np) * P.nk, nc = pl.coef_count();
    cf* D = d_D0;
    cf* Dn = d_D1;
    leaf_weight_kernel<<<ew_blocks(nsrc), kEwThreads>>>(P, d_f, d_w);
    leaf_coef_kernel<<<ew_blocks(pl.pairs()), kEwThreads>>>(P, d_w, D, pl.pairs());
    mark("leaf");
    auto do_switch = [&](unsigned l) {
        switch_kernel<<<ew_blocks(nc), kEwThreads>>>(P, l, D, Dn, nc);
        cf* t = D; D = Dn; Dn = t;
        mark("switch");
    };
    if (P.Lh == 0) do_switch(0);
    for (unsigned l = 1; l <= P.L; ++l) {
        switch (P.q) {
            case 4: launch_level<4>(P, l, d_M, D, Dn); break;
            case 5: launch_level<5>(P, l, d_M, D, Dn); break;
            case 6: launch_level<6>(P, l, d_M, D, Dn); break;
            case 7: launch_level<7>(P, l, d_M, D, Dn); break;
            default: launch_level<8>(P, l, d_M, D, Dn); break;
        }
        cf* t = D; D = Dn; Dn = t;
        mark(l <= P.Lh ? "level_src" : "level_tgt");
        if (l == P.Lh) do_switch(l);
    }
    final_prephase_kernel<<<ew_blocks(pl.pairs()), kEwThreads>>>(P, D, pl.pairs());
    final_pixel_kernel<<<ew_blocks(std::size_t(P.nx) * P.ny), kEwThreads>>>(P, D, d_img);
    mark("final");
}
#endif  // !TCSAR_KERNELS_ONLY
#endif

}  // namespace tcsar::k4
