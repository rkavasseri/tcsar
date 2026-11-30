// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcsar/backprojection.h (K8): gather time-domain back-projection.
//
//   img(x) = sum_p  s_p( (R_p(x) - r0) / dr ) * exp(+j 4 pi R_p(x) / lambda)
//
// s_p: range-compressed pulse p (n_range samples, linear interpolation, so
// supply range-upsampled data), R_p(x) = |platform_p - x|. K8 is the
// non-matrix baseline that the matrix-core butterfly back-projection (K4)
// must beat; no vendor library provides back-projection.
//
// Precision: the phase 4 pi R / lambda is ~1e5..1e6 rad, so FP32 R alone gives
// O(1e-2) rad errors. Two kernels:
//   bp_naive_kernel  FP64 distance and phase per pixel and pulse (reference-
//                    grade, FP64-throughput bound)
//   bp_tiled_kernel  per (tile, pulse): tile-centre distance R_c and phase in
//                    FP64, once; per pixel: dR = R - R_c in FP32 via
//                    R = R_c sqrt(1 + eps), |dR| <= tile half-diagonal, so the
//                    FP32 error is ~1e-7 |dR| (phase ~3e-5 rad). The pulse's
//                    range window covering the tile is staged in LDS.
#pragma once

#include <tccore/complex.h>
#include <tccore/config.h>

#include <cmath>
#include <cstddef>

namespace tcsar::bp {

using cf = tccore::complex<float>;

struct pos3 {
    double x, y, z;
};

struct geometry {
    unsigned n_pulses, n_range;  // data: s[pulse][range]
    double r0, dr;               // slant range of sample 0 and sample spacing [m]
    double wavelength;           // [m]
    unsigned nx, ny;             // image: img[iy][ix]
    double x0, y0, dx, dy;       // ground-plane (z = z_img) grid
    double z_img;
};

TCCORE_HD inline double sqrt_d(double v) {
#if defined(TCCORE_DEVICE_PASS)
    return sqrt(v);
#else
    return std::sqrt(v);
#endif
}
TCCORE_HD inline double floor_d(double v) {
#if defined(TCCORE_DEVICE_PASS)
    return floor(v);
#else
    return std::floor(v);
#endif
}
TCCORE_HD inline float sqrt_f(float v) {
#if defined(TCCORE_DEVICE_PASS)
    return sqrtf(v);
#else
    return std::sqrt(v);
#endif
}
TCCORE_HD inline float floor_f(float v) {
#if defined(TCCORE_DEVICE_PASS)
    return floorf(v);
#else
    return std::floor(v);
#endif
}
// Reduce a phase given in units of pi to [-1, 1).
TCCORE_HD inline double reduce_pi(double ph) { return ph - 2.0 * floor_d(ph * 0.5 + 0.5); }
TCCORE_HD inline float reduce_pi_f(float ph) { return ph - 2.0f * floor_f(ph * 0.5f + 0.5f); }

// Linear interpolation of s at fractional sample position k (zero outside).
TCCORE_HD inline cf lerp_sample(const cf* s, unsigned n, double k) {
    const double b = floor_d(k);
    const long long i = (long long)b;
    if (i < 0 || i + 1 >= (long long)n) return {0.0f, 0.0f};
    const float f = float(k - b);
    const cf a = s[i], c = s[i + 1];
    return {a.re + f * (c.re - a.re), a.im + f * (c.im - a.im)};
}

// ---- naive: FP64 per pixel and pulse -------------------------------------------
TCCORE_HD inline cf naive_pixel(const cf* data, const pos3* plat, const geometry& g, unsigned ix, unsigned iy) {
    const double px = g.x0 + ix * g.dx, py = g.y0 + iy * g.dy, pz = g.z_img;
    float ar = 0.0f, ai = 0.0f;
    for (unsigned p = 0; p < g.n_pulses; ++p) {
        const double ex = plat[p].x - px, ey = plat[p].y - py, ez = plat[p].z - pz;
        const double R = sqrt_d(ex * ex + ey * ey + ez * ez);
        const cf v = lerp_sample(data + std::size_t(p) * g.n_range, g.n_range, (R - g.r0) / g.dr);
        const cf h = tccore::cis_pi(float(reduce_pi(4.0 * R / g.wavelength)));
        ar += v.re * h.re - v.im * h.im;
        ai += v.re * h.im + v.im * h.re;
    }
    return {ar, ai};
}

// ---- tiled: FP64 per (tile, pulse), FP32 per pixel ------------------------------
constexpr unsigned kTile = 16;  // pixels per tile side

// Per (tile, pulse) parameters, computed once in FP64.
struct tile_pulse {
    float ax, ay, az;  // platform - tile centre [m]
    float inv_rc2;     // 1 / R_c^2
    float rc;          // R_c [m] (as float; only used to scale eps)
    float kc_frac;     // (R_c - r0)/dr - k_base
    float ph0;         // 4 R_c / lambda reduced, in units of pi
    int k_base;        // floor((R_c - r0)/dr) - window half width
};

TCCORE_HD inline void tile_centre(const geometry& g, unsigned tx, unsigned ty, double& cx, double& cy) {
    cx = g.x0 + (double(tx) * kTile + 0.5 * (kTile - 1)) * g.dx;
    cy = g.y0 + (double(ty) * kTile + 0.5 * (kTile - 1)) * g.dy;
}

// Window half width (samples) covering any pixel of a tile: |dR| <= half-diagonal.
TCCORE_HD inline int window_half(const geometry& g) {
    const double hd = 0.5 * (kTile - 1) * sqrt_d(g.dx * g.dx + g.dy * g.dy);
    return int(hd / g.dr) + 2;
}

TCCORE_HD inline tile_pulse make_tile_pulse(const geometry& g, const pos3& pl, double cx, double cy, int half) {
    const double ax = pl.x - cx, ay = pl.y - cy, az = pl.z - g.z_img;
    const double rc2 = ax * ax + ay * ay + az * az, rc = sqrt_d(rc2);
    const double kc = (rc - g.r0) / g.dr;
    const double kf = floor_d(kc);
    tile_pulse t;
    t.ax = float(ax);
    t.ay = float(ay);
    t.az = float(az);
    t.inv_rc2 = float(1.0 / rc2);
    t.rc = float(rc);
    t.k_base = int(kf) - half;
    t.kc_frac = float(kc - kf) + float(half);
    t.ph0 = float(reduce_pi(4.0 * rc / g.wavelength));
    return t;
}

// One pixel's contribution from one pulse, given the staged window w (2*half+2
// samples starting at k_base) and the pixel offset (ox, oy) from the tile centre.
TCCORE_HD inline cf tiled_term(const tile_pulse& t, const cf* w, int wlen, float ox, float oy, float inv_dr,
                               float four_over_lambda) {
    // R^2 = |a - o|^2 = R_c^2 (1 + eps), eps = (-2 a.o + |o|^2) / R_c^2
    const float eps = (-2.0f * (t.ax * ox + t.ay * oy) + (ox * ox + oy * oy)) * t.inv_rc2;
    const float dR = t.rc * eps / (1.0f + sqrt_f(1.0f + eps));
    const float k = t.kc_frac + dR * inv_dr;
    const float b = floor_f(k);
    const int i = int(b);
    cf v = {0.0f, 0.0f};
    if (i >= 0 && i + 1 < wlen) {
        const float f = k - b;
        const cf a = w[i], c = w[i + 1];
        v = {a.re + f * (c.re - a.re), a.im + f * (c.im - a.im)};
    }
    const cf h = tccore::cis_pi(reduce_pi_f(t.ph0 + dR * four_over_lambda));
    return {v.re * h.re - v.im * h.im, v.re * h.im + v.im * h.re};
}

// Window sample j of pulse p for a tile (zero outside the data).
TCCORE_HD inline cf window_sample(const cf* data, const geometry& g, unsigned p, int k_base, int j) {
    const long long k = (long long)k_base + j;
    if (k < 0 || k >= (long long)g.n_range) return {0.0f, 0.0f};
    return data[std::size_t(p) * g.n_range + std::size_t(k)];
}

#if defined(TCCORE_GPU)
// Thread per pixel; blockDim = (16, 16).
__global__ void bp_naive_kernel(const cf* __restrict__ data, const pos3* __restrict__ plat, geometry g, cf* __restrict__ img) {
    const unsigned ix = blockIdx.x * blockDim.x + threadIdx.x, iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= g.nx || iy >= g.ny) return;
    img[std::size_t(iy) * g.nx + ix] = naive_pixel(data, plat, g, ix, iy);
}

// One 16x16 tile per block (256 threads), pulses in chunks of Chunk: stage the
// per-(tile, pulse) parameters and range windows in LDS, then every pixel
// accumulates the chunk. Dynamic LDS: lds_bytes_tiled<Chunk>(g).
template <unsigned Chunk>
TCCORE_HD constexpr std::size_t lds_bytes_tiled_for(int half) {
    return Chunk * sizeof(tile_pulse) + std::size_t(Chunk) * std::size_t(2 * half + 2) * sizeof(cf);
}
template <unsigned Chunk>
inline std::size_t lds_bytes_tiled(const geometry& g) { return lds_bytes_tiled_for<Chunk>(window_half(g)); }

template <unsigned Chunk>
__global__ void __launch_bounds__(kTile * kTile)
bp_tiled_kernel(const cf* __restrict__ data, const pos3* __restrict__ plat, geometry g, cf* __restrict__ img) {
    extern __shared__ __attribute__((aligned(16))) unsigned char lds[];
    tile_pulse* tp = reinterpret_cast<tile_pulse*>(lds);
    const int half = window_half(g), wlen = 2 * half + 2;
    cf* win = reinterpret_cast<cf*>(tp + Chunk);
    const unsigned tx = blockIdx.x, ty = blockIdx.y, lx = threadIdx.x % kTile, ly = threadIdx.x / kTile;
    const unsigned ix = tx * kTile + lx, iy = ty * kTile + ly;
    double cx, cy;
    tile_centre(g, tx, ty, cx, cy);
    const float ox = float((double(lx) - 0.5 * (kTile - 1)) * g.dx), oy = float((double(ly) - 0.5 * (kTile - 1)) * g.dy);
    const float inv_dr = float(1.0 / g.dr), fol = float(4.0 / g.wavelength);
    float ar = 0.0f, ai = 0.0f;
    for (unsigned p0 = 0; p0 < g.n_pulses; p0 += Chunk) {
        const unsigned pc = g.n_pulses - p0 < Chunk ? g.n_pulses - p0 : Chunk;
        if (threadIdx.x < pc) tp[threadIdx.x] = make_tile_pulse(g, plat[p0 + threadIdx.x], cx, cy, half);
        __syncthreads();
        for (unsigned e = threadIdx.x; e < pc * unsigned(wlen); e += kTile * kTile) {
            const unsigned q = e / unsigned(wlen);
            const int j = int(e % unsigned(wlen));
            win[e] = window_sample(data, g, p0 + q, tp[q].k_base, j);
        }
        __syncthreads();
        for (unsigned q = 0; q < pc; ++q) {
            const cf v = tiled_term(tp[q], win + q * unsigned(wlen), wlen, ox, oy, inv_dr, fol);
            ar += v.re;
            ai += v.im;
        }
        __syncthreads();
    }
    if (ix < g.nx && iy < g.ny) img[std::size_t(iy) * g.nx + ix] = {ar, ai};
}
#endif

// Host emulation of bp_tiled_kernel (same math, windows read directly).
inline void tiled_host(const cf* data, const pos3* plat, const geometry& g, cf* img) {
    const int half = window_half(g), wlen = 2 * half + 2;
    std::size_t nt_x = (g.nx + kTile - 1) / kTile, nt_y = (g.ny + kTile - 1) / kTile;
    const float inv_dr = float(1.0 / g.dr), fol = float(4.0 / g.wavelength);
    cf w[1024];
    for (unsigned ty = 0; ty < nt_y; ++ty)
        for (unsigned tx = 0; tx < nt_x; ++tx) {
            double cx, cy;
            tile_centre(g, tx, ty, cx, cy);
            float acc[kTile * kTile][2] = {};
            for (unsigned p = 0; p < g.n_pulses; ++p) {
                const tile_pulse t = make_tile_pulse(g, plat[p], cx, cy, half);
                for (int j = 0; j < wlen && j < 1024; ++j) w[j] = window_sample(data, g, p, t.k_base, j);
                for (unsigned l = 0; l < kTile * kTile; ++l) {
                    const unsigned lx = l % kTile, ly = l / kTile;
                    const float ox = float((double(lx) - 0.5 * (kTile - 1)) * g.dx);
                    const float oy = float((double(ly) - 0.5 * (kTile - 1)) * g.dy);
                    const cf v = tiled_term(t, w, wlen, ox, oy, inv_dr, fol);
                    acc[l][0] += v.re;
                    acc[l][1] += v.im;
                }
            }
            for (unsigned l = 0; l < kTile * kTile; ++l) {
                const unsigned ix = tx * kTile + l % kTile, iy = ty * kTile + l / kTile;
                if (ix < g.nx && iy < g.ny) img[std::size_t(iy) * g.nx + ix] = {acc[l][0], acc[l][1]};
            }
        }
}

}  // namespace tcsar::bp
