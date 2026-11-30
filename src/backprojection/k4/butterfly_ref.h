// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// K4.0: FP64 reference butterfly (Chebyshev interpolation; Candes, Demanet,
// Ying 2009; Demanet et al. 2012 for SAR) for the frequency-domain
// back-projection operator
//
//   u(x) = sum_{p,k} f(p,k) exp(j k R(x, s_p)),   R = |x - (xp, s_p, h)|
//
// targets x: image pixels (X ground range, Y along track) on z = 0;
// sources (s, k): pulse position along the track and two-way wavenumber.
// Domains are split into quadtrees. At level l (0..L) a target box A has
// side 1/2^l of the image box, a source box B side 1/2^(L-l) of the source
// box, so every (A, B) pair has the same size product (complementary
// low-rank). Coefficients per pair: r = q^2 on a q x q Chebyshev grid.
//   l <= L/2: interpolate in the source variable (on B's grid)
//   l == L/2: switch to target interpolation (on A's grid)
//   l >  L/2: interpolate in the target variable
// The child->parent Lagrange matrices are FIXED per child position (4 per
// side), which is what K4.2 maps onto matrix cores; only diagonal phase
// factors depend on geometry.
#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace tcsar::k4 {

using cd = std::complex<double>;

struct problem {
    // Targets: nx x ny pixel grid, X = x0 + i dx, Y = y0 + j dy, z = 0.
    unsigned nx, ny;
    double x0, y0, dx, dy;
    // Sources: np pulses at (xp, s0 + p ds, h); nk wavenumbers k0 + m dk.
    unsigned np, nk;
    double s0, ds, k0, dk, xp, h;
    std::vector<cd> f;  // f[p * nk + m]
};

inline double phase(const problem& P, double X, double Y, double s, double k) {
    const double ex = X - P.xp, ey = Y - s;
    return k * std::sqrt(ex * ex + ey * ey + P.h * P.h);
}
inline cd cis(double ph) { return {std::cos(ph), std::sin(ph)}; }

// Direct O(N_pix N_src) evaluation at pixel (i, j).
inline cd direct_pixel(const problem& P, unsigned i, unsigned j) {
    const double X = P.x0 + i * P.dx, Y = P.y0 + j * P.dy;
    cd acc = 0;
    for (unsigned p = 0; p < P.np; ++p) {
        const double s = P.s0 + p * P.ds, ex = X - P.xp, ey = Y - s;
        const double R = std::sqrt(ex * ex + ey * ey + P.h * P.h);
        for (unsigned m = 0; m < P.nk; ++m) acc += P.f[std::size_t(p) * P.nk + m] * cis((P.k0 + m * P.dk) * R);
    }
    return acc;
}

struct counts {
    double macs = 0;    // complex multiply-adds
    double phases = 0;  // phase (sqrt + sincos) evaluations
};

class butterfly {
  public:
    butterfly(const problem& P, unsigned L, unsigned q) : P_(P), L_(L), q_(q), r_(q * q) {
        for (unsigned i = 0; i < q; ++i) z_.push_back(0.5 * std::cos(M_PI * (2.0 * i + 1.0) / (2.0 * q)));
        // Domains (cell-centred boxes covering every point).
        tx0_ = P.x0 - 0.5 * P.dx; tw_x_ = P.nx * P.dx;
        ty0_ = P.y0 - 0.5 * P.dy; tw_y_ = P.ny * P.dy;
        ss0_ = P.s0 - 0.5 * P.ds; sw_s_ = P.np * P.ds;
        sk0_ = P.k0 - 0.5 * P.dk; sw_k_ = P.nk * P.dk;
        // Fixed child->parent interpolation matrices: M[c][t][t'] = L^parent_t(child grid point t'),
        // child c = (cx, cy) in {0,1}^2 occupies [-1/2 + cx/2, cx/2] x ... of the parent.
        for (unsigned c = 0; c < 4; ++c) {
            const double ox = (c & 1) ? 0.25 : -0.25, oy = (c & 2) ? 0.25 : -0.25;
            std::vector<double> m(std::size_t(r_) * r_);
            for (unsigned t = 0; t < r_; ++t)
                for (unsigned u = 0; u < r_; ++u) {
                    const double px = ox + 0.5 * z_[u % q], py = oy + 0.5 * z_[u / q];
                    m[std::size_t(t) * r_ + u] = lag(t % q, px) * lag(t / q, py);
                }
            child_[c] = m;
        }
    }

    // Evaluates u at every pixel; out[j * nx + i].
    std::vector<cd> run(counts* cnt = nullptr) {
        counts c{};
        const unsigned L = L_, r = r_, Lh = L / 2;
        // Level 0: A = target root, B = source leaves (2^L x 2^L).
        unsigned nb = 1u << L;
        std::vector<cd> D(std::size_t(nb) * nb * r, cd(0));
        {
            double ax, ay;
            tbox_centre(0, 0, 0, ax, ay);
            std::vector<cd> acc(r);
            for (unsigned p = 0; p < P_.np; ++p)
                for (unsigned m = 0; m < P_.nk; ++m) {
                    const double s = P_.s0 + p * P_.ds, k = P_.k0 + m * P_.dk;
                    unsigned bs, bk;
                    sbox_of(L, s, k, bs, bk);
                    double cs, ck;
                    sbox_centre(L, bs, bk, cs, ck);
                    const double us = (s - cs) / (sw_s_ / nb), uk = (k - ck) / (sw_k_ / nb);
                    const cd w = P_.f[std::size_t(p) * P_.nk + m] * cis(phase(P_, ax, ay, s, k));
                    c.phases += 1;
                    cd* d = &D[(std::size_t(bk) * nb + bs) * r];
                    for (unsigned t = 0; t < r; ++t) d[t] += lag(t % q_, us) * lag(t / q_, uk) * w;
                    c.macs += r;
                }
            for (unsigned b = 0; b < nb * nb; ++b) {
                const unsigned bs = b % nb, bk = b / nb;
                for (unsigned t = 0; t < r; ++t) {
                    double ys, yk;
                    sgrid(L, bs, bk, t, ys, yk);
                    D[std::size_t(b) * r + t] *= cis(-phase(P_, ax, ay, ys, yk));
                }
                c.phases += r;
            }
        }
        if (Lh == 0) switch_to_target(0, D, c);
        // Levels 1..L.
        for (unsigned l = 1; l <= L; ++l) {
            const unsigned na = 1u << l, ms = L - l, nbs = 1u << ms, nbc = 2 * nbs, nap = na / 2;
            std::vector<cd> Dn(std::size_t(na) * na * nbs * nbs * r, cd(0));
            for (unsigned a = 0; a < na * na; ++a) {
                const unsigned ai = a % na, aj = a / na, ap = (aj / 2) * nap + (ai / 2);
                const unsigned ca = (ai & 1) | ((aj & 1) << 1);  // A's position in its parent
                double ax, ay;
                tbox_centre(l, ai, aj, ax, ay);
                for (unsigned b = 0; b < nbs * nbs; ++b) {
                    const unsigned bs = b % nbs, bk = b / nbs;
                    cd* out = &Dn[(std::size_t(a) * nbs * nbs + b) * r];
                    for (unsigned cb = 0; cb < 4; ++cb) {
                        const unsigned cs = 2 * bs + (cb & 1), ck = 2 * bk + ((cb >> 1) & 1);
                        const cd* in = &D[(std::size_t(ap) * nbc * nbc + std::size_t(ck) * nbc + cs) * r];
                        if (l <= Lh) {
                            // Source interpolation: in -> weight by exp(j Phi(x0A, y^{Bc}_t')) -> L^B
                            std::vector<cd> w(r);
                            for (unsigned u = 0; u < r; ++u) {
                                double ys, yk;
                                sgrid(ms + 1, cs, ck, u, ys, yk);
                                w[u] = in[u] * cis(phase(P_, ax, ay, ys, yk));
                            }
                            c.phases += r;
                            const std::vector<double>& M = child_[cb];
                            for (unsigned t = 0; t < r; ++t) {
                                cd s = 0;
                                for (unsigned u = 0; u < r; ++u) s += M[std::size_t(t) * r + u] * w[u];
                                out[t] += s;
                            }
                            c.macs += double(r) * r;
                        } else {
                            // Target interpolation: e^{jPhi(x^A_s, y0Bc)} sum_s' L^{Ap}_s'(x^A_s) e^{-jPhi(x^{Ap}_s', y0Bc)} in_s'
                            double y0s, y0k;
                            sbox_centre(ms + 1, cs, ck, y0s, y0k);
                            std::vector<cd> w(r);
                            for (unsigned u = 0; u < r; ++u) {
                                double xs, ys;
                                tgrid(l - 1, ai / 2, aj / 2, u, xs, ys);
                                w[u] = in[u] * cis(-phase(P_, xs, ys, y0s, y0k));
                            }
                            const std::vector<double>& M = child_[ca];
                            for (unsigned s2 = 0; s2 < r; ++s2) {
                                cd acc = 0;
                                // L^{Ap}_{s'}(x^A_s) = M[s'][s] with A = child ca of Ap.
                                for (unsigned u = 0; u < r; ++u) acc += M[std::size_t(u) * r + s2] * w[u];
                                double xs, ys;
                                tgrid(l, ai, aj, s2, xs, ys);
                                out[s2] += acc * cis(phase(P_, xs, ys, y0s, y0k));
                            }
                            c.phases += 2.0 * r;
                            c.macs += double(r) * r;
                        }
                    }
                    if (l <= Lh) {
                        for (unsigned t = 0; t < r; ++t) {
                            double ys, yk;
                            sgrid(ms, bs, bk, t, ys, yk);
                            out[t] *= cis(-phase(P_, ax, ay, ys, yk));
                        }
                        c.phases += r;
                    }
                }
            }
            D.swap(Dn);
            if (l == Lh) switch_to_target(l, D, c);
        }
        // Final: A = target leaves (2^L x 2^L), B = source root.
        std::vector<cd> u(std::size_t(P_.nx) * P_.ny);
        const unsigned na = 1u << L;
        double y0s, y0k;
        sbox_centre(0, 0, 0, y0s, y0k);
        std::vector<std::vector<cd>> pre(std::size_t(na) * na, std::vector<cd>(r));
        for (unsigned a = 0; a < na * na; ++a)
            for (unsigned s2 = 0; s2 < r; ++s2) {
                double xs, ys;
                tgrid(L, a % na, a / na, s2, xs, ys);
                pre[a][s2] = D[std::size_t(a) * r + s2] * cis(-phase(P_, xs, ys, y0s, y0k));
                c.phases += 1;
            }
        for (unsigned j = 0; j < P_.ny; ++j)
            for (unsigned i = 0; i < P_.nx; ++i) {
                const double X = P_.x0 + i * P_.dx, Y = P_.y0 + j * P_.dy;
                unsigned ai, aj;
                tbox_of(L, X, Y, ai, aj);
                double cx, cy;
                tbox_centre(L, ai, aj, cx, cy);
                const double ux = (X - cx) / (tw_x_ / na), uy = (Y - cy) / (tw_y_ / na);
                cd acc = 0;
                const std::vector<cd>& d = pre[std::size_t(aj) * na + ai];
                for (unsigned s2 = 0; s2 < r; ++s2) acc += lag(s2 % q_, ux) * lag(s2 / q_, uy) * d[s2];
                u[std::size_t(j) * P_.nx + i] = acc * cis(phase(P_, X, Y, y0s, y0k));
                c.macs += r;
                c.phases += 1;
            }
        if (cnt) *cnt = c;
        return u;
    }

  private:
    const problem& P_;
    unsigned L_, q_, r_;
    std::vector<double> z_;
    std::vector<double> child_[4];
    double tx0_, tw_x_, ty0_, tw_y_, ss0_, sw_s_, sk0_, sw_k_;

    double lag(unsigned i, double t) const {
        double v = 1;
        for (unsigned m = 0; m < q_; ++m)
            if (m != i) v *= (t - z_[m]) / (z_[i] - z_[m]);
        return v;
    }
    // Target box (level l, index ai, aj): centre and Chebyshev grid point s.
    void tbox_centre(unsigned l, unsigned ai, unsigned aj, double& cx, double& cy) const {
        const double w = tw_x_ / (1u << l), h = tw_y_ / (1u << l);
        cx = tx0_ + (ai + 0.5) * w;
        cy = ty0_ + (aj + 0.5) * h;
    }
    void tgrid(unsigned l, unsigned ai, unsigned aj, unsigned s, double& x, double& y) const {
        double cx, cy;
        tbox_centre(l, ai, aj, cx, cy);
        x = cx + z_[s % q_] * tw_x_ / (1u << l);
        y = cy + z_[s / q_] * tw_y_ / (1u << l);
    }
    void tbox_of(unsigned l, double X, double Y, unsigned& ai, unsigned& aj) const {
        const unsigned n = 1u << l;
        ai = std::min(n - 1, unsigned(std::max(0.0, (X - tx0_) / (tw_x_ / n))));
        aj = std::min(n - 1, unsigned(std::max(0.0, (Y - ty0_) / (tw_y_ / n))));
    }
    // Source box at source level m (2^m x 2^m boxes).
    void sbox_centre(unsigned m, unsigned bs, unsigned bk, double& cs, double& ck) const {
        const double w = sw_s_ / (1u << m), h = sw_k_ / (1u << m);
        cs = ss0_ + (bs + 0.5) * w;
        ck = sk0_ + (bk + 0.5) * h;
    }
    void sgrid(unsigned m, unsigned bs, unsigned bk, unsigned t, double& s, double& k) const {
        double cs, ck;
        sbox_centre(m, bs, bk, cs, ck);
        s = cs + z_[t % q_] * sw_s_ / (1u << m);
        k = ck + z_[t / q_] * sw_k_ / (1u << m);
    }
    void sbox_of(unsigned m, double s, double k, unsigned& bs, unsigned& bk) const {
        const unsigned n = 1u << m;
        bs = std::min(n - 1, unsigned(std::max(0.0, (s - ss0_) / (sw_s_ / n))));
        bk = std::min(n - 1, unsigned(std::max(0.0, (k - sk0_) / (sw_k_ / n))));
    }
    // Source-interp coefficients delta_t (on B's grid) -> target-interp delta_s (on A's grid):
    //   delta_s = sum_t exp(j Phi(x^A_s, y^B_t)) delta_t
    void switch_to_target(unsigned l, std::vector<cd>& D, counts& c) const {
        const unsigned na = 1u << l, nbs = 1u << (L_ - l), r = r_;
        std::vector<cd> out(r);
        for (unsigned a = 0; a < na * na; ++a)
            for (unsigned b = 0; b < nbs * nbs; ++b) {
                cd* d = &D[(std::size_t(a) * nbs * nbs + b) * r];
                for (unsigned s2 = 0; s2 < r; ++s2) {
                    double xs, ys;
                    tgrid(l, a % na, a / na, s2, xs, ys);
                    cd acc = 0;
                    for (unsigned t = 0; t < r; ++t) {
                        double ss, kk;
                        sgrid(L_ - l, b % nbs, b / nbs, t, ss, kk);
                        acc += cis(phase(P_, xs, ys, ss, kk)) * d[t];
                    }
                    out[s2] = acc;
                }
                for (unsigned s2 = 0; s2 < r; ++s2) d[s2] = out[s2];
                c.phases += double(r) * r;
                c.macs += double(r) * r;
            }
    }
};

}  // namespace tcsar::k4
