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

// ---- stages (one call per thread index; shared by the kernels and the host emulation) ----

// Leaf weights: w[p nk + m] = f exp(+j Phi(x_root, s_p, k_m)).
TCCORE_HD inline void leaf_weight(const params& P, const cf* f, cf* w, std::size_t idx) {
    const unsigned p = unsigned(idx / P.nk), m = unsigned(idx % P.nk);
    double ax, ay;
    tbox_centre(P, 0, 0, 0, ax, ay);
    w[idx] = cmul(f[idx], cis_phi(P, ax, ay, P.s0 + p * P.ds, P.k0 + m * P.dk, 1.0));
}
// Leaf coefficients: D[b r + t], b = bk 2^L + bs; one call per (b, t).
TCCORE_HD inline void leaf_coef(const params& P, const cf* w, cf* D, std::size_t idx) {
    const unsigned r = P.r, nb = 1u << P.L, t = unsigned(idx % r), b = unsigned(idx / r);
    const unsigned bs = b % nb, bk = b / nb, pp = P.np / nb, mm = P.nk / nb;
    double cs, ck;
    sbox_centre(P, P.L, bs, bk, cs, ck);
    const double ws = P.sws / nb, wk = P.swk / nb;
    cf acc = {0.0f, 0.0f};
    for (unsigned m = bk * mm; m < (bk + 1) * mm; ++m) {
        const float lk = lag(P, t / P.q, float((P.k0 + m * P.dk - ck) / wk));
        for (unsigned p = bs * pp; p < (bs + 1) * pp; ++p) {
            const float ls = lag(P, t % P.q, float((P.s0 + p * P.ds - cs) / ws));
            acc = cfma(acc, ls * lk, w[std::size_t(p) * P.nk + m]);
        }
    }
    double ax, ay, ys, yk;
    tbox_centre(P, 0, 0, 0, ax, ay);
    sgrid(P, P.L, bs, bk, t, ys, yk);
    D[idx] = cmul(acc, cis_phi(P, ax, ay, ys, yk, -1.0));
}
// Switch at level l: out[pair r + s] = sum_t exp(j Phi(x^A_s, y^B_t)) D[pair r + t].
TCCORE_HD inline void switch_coef(const params& P, unsigned l, const cf* D, cf* out, std::size_t idx) {
    const unsigned r = P.r, na = 1u << l, nbs = 1u << (P.L - l);
    const unsigned s = unsigned(idx % r);
    const std::size_t pair = idx / r;
    const unsigned a = unsigned(pair / (std::size_t(nbs) * nbs)), b = unsigned(pair % (std::size_t(nbs) * nbs));
    double xs, ys;
    tgrid(P, l, a % na, a / na, s, xs, ys);
    const cf* d = D + pair * r;
    cf acc = {0.0f, 0.0f};
    for (unsigned t = 0; t < r; ++t) {
        double ss, kk;
        sgrid(P, P.L - l, b % nbs, b / nbs, t, ss, kk);
        const cf h = cis_phi(P, xs, ys, ss, kk, 1.0), v = d[t];
        acc.re += h.re * v.re - h.im * v.im;
        acc.im += h.re * v.im + h.im * v.re;
    }
    out[idx] = acc;
}

// Level l unit g: stage 1 fills the LDS weights, stage 2 does the fixed-matrix
// product and writes the 4 child-target vectors. M[c][t][u] (4 r r floats).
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
// Source side: w[ca][cb][u] (16 r); target side: w[cb][u] (4 r).
TCCORE_HD inline void level_stage1(const params& P, unsigned l, bool src, const unit& U, const cf* D, cf* w, unsigned e) {
    const unsigned r = P.r;
    if (src) {
        const unsigned ca = e / (4 * r), cb = (e / r) % 4, u = e % r;
        const unsigned cs = 2 * U.bs + (cb & 1), ck = 2 * U.bk + (cb >> 1);
        double ax, ay, ys, yk;
        tbox_centre(P, l, 2 * U.api + (ca & 1), 2 * U.apj + (ca >> 1), ax, ay);
        sgrid(P, U.ms + 1, cs, ck, u, ys, yk);
        w[e] = cmul(child_in(P, U, D, cb)[u], cis_phi(P, ax, ay, ys, yk, 1.0));
    } else {
        const unsigned cb = e / r, u = e % r;
        const unsigned cs = 2 * U.bs + (cb & 1), ck = 2 * U.bk + (cb >> 1);
        double xs, ys, y0s, y0k;
        tgrid(P, l - 1, U.api, U.apj, u, xs, ys);
        sbox_centre(P, U.ms + 1, cs, ck, y0s, y0k);
        w[e] = cmul(child_in(P, U, D, cb)[u], cis_phi(P, xs, ys, y0s, y0k, -1.0));
    }
}
TCCORE_HD inline void level_stage2(const params& P, unsigned l, bool src, const unit& U, const float* M, const cf* w,
                                   cf* Dn, unsigned o) {
    const unsigned r = P.r, ca = o / r, t = o % r;
    const unsigned ai = 2 * U.api + (ca & 1), aj = 2 * U.apj + (ca >> 1);
    cf acc = {0.0f, 0.0f};
    if (src) {
        // out_t = sum_{cb,u} M[cb][t][u] w[ca][cb][u]: row t of the fixed r x 4r matrix.
        const cf* wa = w + ca * 4 * r;
        for (unsigned cb = 0; cb < 4; ++cb) {
            const float* m = M + (std::size_t(cb) * r + t) * r;
            for (unsigned u = 0; u < r; ++u) acc = cfma(acc, m[u], wa[cb * r + u]);
        }
        double ax, ay, ys, yk;
        tbox_centre(P, l, ai, aj, ax, ay);
        sgrid(P, U.ms, U.bs, U.bk, t, ys, yk);
        acc = cmul(acc, cis_phi(P, ax, ay, ys, yk, -1.0));
    } else {
        // out_t = sum_cb phase(t, cb) sum_u M[ca][u][t] w[cb][u]: column t of M_ca, per child cb.
        const float* m = M + std::size_t(ca) * r * r;
        double xs, ys;
        tgrid(P, l, ai, aj, t, xs, ys);
        for (unsigned cb = 0; cb < 4; ++cb) {
            cf v = {0.0f, 0.0f};
            for (unsigned u = 0; u < r; ++u) v = cfma(v, m[std::size_t(u) * r + t], w[cb * r + u]);
            double y0s, y0k;
            sbox_centre(P, U.ms + 1, 2 * U.bs + (cb & 1), 2 * U.bk + (cb >> 1), y0s, y0k);
            const cf h = cis_phi(P, xs, ys, y0s, y0k, 1.0);
            acc.re += h.re * v.re - h.im * v.im;
            acc.im += h.re * v.im + h.im * v.re;
        }
    }
    Dn[(std::size_t(ai + aj * U.na) * U.nbs * U.nbs + U.b) * r + t] = acc;
}

// Final: pre-phase each leaf coefficient, then Lagrange-evaluate each pixel.
TCCORE_HD inline void final_prephase(const params& P, cf* D, std::size_t idx) {
    const unsigned na = 1u << P.L, s = unsigned(idx % P.r), a = unsigned(idx / P.r);
    double xs, ys, y0s, y0k;
    tgrid(P, P.L, a % na, a / na, s, xs, ys);
    sbox_centre(P, 0, 0, 0, y0s, y0k);
    D[idx] = cmul(D[idx], cis_phi(P, xs, ys, y0s, y0k, -1.0));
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
    plan(const geom& g, unsigned L, unsigned q) {
        params& P = P_;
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
        // M[c][t][u] = L^parent_t(child c grid point u), built in FP64.
        const unsigned r = P.r;
        M_.resize(std::size_t(4) * r * r);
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
        for (std::size_t i = 0; i < nc; ++i) leaf_coef(P, w.data(), D.data(), i);
        auto do_switch = [&](unsigned l) {
            for (std::size_t i = 0; i < nc; ++i) switch_coef(P, l, D.data(), Dn.data(), i);
            D.swap(Dn);
        };
        if (P.Lh == 0) do_switch(0);
        std::vector<cf> lds(16 * P.r);
        for (unsigned l = 1; l <= P.L; ++l) {
            const bool src = l <= P.Lh;
            const std::size_t units = pairs() / 4;
            for (std::size_t g = 0; g < units; ++g) {
                const unit U = decode(P, l, g);
                for (unsigned e = 0; e < (src ? 16 : 4) * P.r; ++e) level_stage1(P, l, src, U, D.data(), lds.data(), e);
                for (unsigned o = 0; o < 4 * P.r; ++o) level_stage2(P, l, src, U, M_.data(), lds.data(), Dn.data(), o);
            }
            D.swap(Dn);
            if (l == P.Lh) do_switch(l);
        }
        for (std::size_t i = 0; i < nc; ++i) final_prephase(P, D.data(), i);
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
    const unit U = decode(P, l, blockIdx.x);
    constexpr unsigned r = Q * Q, T = level_threads<Q>();
    for (unsigned e = threadIdx.x; e < (Src ? 16 : 4) * r; e += T) level_stage1(P, l, Src, U, D, w, e);
    __syncthreads();
    for (unsigned o = threadIdx.x; o < 4 * r; o += T) level_stage2(P, l, Src, U, M, w, Dn, o);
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
    leaf_coef_kernel<<<ew_blocks(nc), kEwThreads>>>(P, d_w, D, nc);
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
    final_prephase_kernel<<<ew_blocks(nc), kEwThreads>>>(P, D, nc);
    final_pixel_kernel<<<ew_blocks(std::size_t(P.nx) * P.ny), kEwThreads>>>(P, D, d_img);
    mark("final");
}
#endif  // !TCSAR_KERNELS_ONLY
#endif

}  // namespace tcsar::k4
