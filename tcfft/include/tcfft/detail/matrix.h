// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tcfft/detail/matrix.h: radix-16 Stockham stages as complex 16x16x16 GEMMs
// on matrix units, with per-tile block floating point (BFP) and optional
// hi/lo operand splitting.
//
// Stage with span Ns, tile t covers butterflies j = 16t .. 16t+15:
//   X[r][jj] = x[j + r*N/16] * w^(k*r),  k = j mod Ns     (vector units, fp32)
//   X is scaled by 2^-e so max|X| < 1 (exact), then rounded to 16-bit
//   (Split: X = Xhi + Xlo, both 16-bit).
//   Y = F16 * X with F16 = C -/+ iS (16-bit hi/lo constants), fp32 accumulate:
//     forward: Yr = C Xr + S Xi,   Yi = C Xi - S Xr
//     inverse: Yr = C Xr - S Xi,   Yi = C Xi + S Xr
//   Split keeps hi*hi, hi*lo, lo*hi (lo*lo is below fp32 rounding).
//   Y is rescaled by 2^e and stored to out[(j/Ns)*Ns*16 + k + q*Ns], which is
//   a 16x16 matrix: col-major ld 16 when Ns == 1, row-major ld Ns otherwise.
// LDS holds the FFT as planar fp32 (re[N], im[N]) plus the 16-bit staging
// tiles; the read phase fills staging, a barrier, then the GEMM phase
// overwrites the planar buffer.
#pragma once

#include <tccore/complex.h>
#include <tccore/half.h>
#include <tccore/mma.h>
#include <tccore/wave.h>

#if defined(TCCORE_GPU)
#define TCFFT_TILE __device__ TCCORE_FORCEINLINE
#define TCFFT_TABLE_SPACE __device__
#else
#define TCFFT_TILE inline
#define TCFFT_TABLE_SPACE
#endif

namespace tcfft::detail {

using tccore::complex;

// ---- DFT-16 constant tables (bit patterns built at compile time) -------------
struct dft16_bits {
    // C_hi, C_lo, S_hi, S_lo, -S_hi, -S_lo; each 16x16 row-major [q][r].
    alignas(32) std::uint16_t m[6][256];
};

constexpr double cos16(unsigned m) {  // cos(2*pi*m/16)
    constexpr double c[5] = {1.0, 0.92387953251128675613, 0.70710678118654752440, 0.38268343236508977173, 0.0};
    m &= 15;
    if (m <= 4) return c[m];
    if (m <= 8) return -c[8 - m];
    if (m <= 12) return -c[m - 8];
    return c[16 - m];
}
constexpr double sin16(unsigned m) { return cos16(m + 12); }  // sin(x) = cos(x - pi/2)

template <bool BF16>
constexpr dft16_bits make_dft16() {
    dft16_bits t{};
    for (unsigned q = 0; q < 16; ++q)
        for (unsigned r = 0; r < 16; ++r) {
            const unsigned i = q * 16 + r;
            const double c = cos16(q * r), s = sin16(q * r);
            const auto enc = [](double v) { return BF16 ? tccore::ct::bf16_bits(v) : tccore::ct::f16_bits(v); };
            const auto dec = [](std::uint16_t b) { return BF16 ? tccore::ct::bf16_value(b) : tccore::ct::f16_value(b); };
            const std::uint16_t ch = enc(c), sh = enc(s);
            const std::uint16_t cl = enc(c - dec(ch)), sl = enc(s - dec(sh));
            const std::uint16_t neg = BF16 ? 0x8000 : 0x8000;
            t.m[0][i] = ch;
            t.m[1][i] = cl;
            t.m[2][i] = sh;
            t.m[3][i] = sl;
            t.m[4][i] = sh ^ neg;
            t.m[5][i] = sl ^ neg;
        }
    return t;
}

static TCFFT_TABLE_SPACE const dft16_bits k_dft16_f16 = make_dft16<false>();
static TCFFT_TABLE_SPACE const dft16_bits k_dft16_bf16 = make_dft16<true>();

template <class In>
TCFFT_TILE const In* dft16_table(unsigned which) {
    if constexpr (std::is_same<In, tccore::f16>::value)
        return reinterpret_cast<const In*>(k_dft16_f16.m[which]);
    else
        return reinterpret_cast<const In*>(k_dft16_bf16.m[which]);
}

// ---- tile kernels ------------------------------------------------------------
template <unsigned N, class In, bool Split, bool Forward, unsigned Lanes>
struct matrix_stage {
    static constexpr unsigned tiles = N / 256;
    static constexpr unsigned mats = Split ? 4 : 2;
    static constexpr unsigned tile_elems = mats * 256;
    using fmt = tccore::format<In>;

    // Read phase for one tile, executed by one wave (Lanes lanes).
    TCFFT_TILE static void prepare(const float* re, const float* im, In* stg, unsigned tile, unsigned ns,
                                   unsigned lane, float& inv_scale) {
        constexpr unsigned per = 256 / Lanes;
        const float sc = (Forward ? -2.0f : 2.0f) / float(ns * 16);
        complex<float> v[per];
        float m = 0;
#pragma unroll
        for (unsigned p = 0; p < per; ++p) {
            const unsigned i = lane + p * Lanes, r = i / 16, jj = i % 16;
            const unsigned j = tile * 16 + jj, k = j & (ns - 1), idx = j + r * (N / 16);
            complex<float> x{re[idx], im[idx]};
            if (k * r) x = x * tccore::cis_pi(sc * float(k * r));
            v[p] = x;
            m = tccore::fmax2(m, tccore::fmax2(tccore::fabs1(x.re), tccore::fabs1(x.im)));
        }
        m = tccore::wave_max<Lanes>(m);
        int e = tccore::frexp_exponent(m);
        e = e > 126 ? 126 : e;
        const float s = tccore::exp2i(-e);
        inv_scale = tccore::exp2i(e);
        In* t = stg + tile * tile_elems;
        constexpr unsigned im_off = Split ? 512 : 256;
#pragma unroll
        for (unsigned p = 0; p < per; ++p) {
            const unsigned i = lane + p * Lanes;
            const float xr = v[p].re * s, xi = v[p].im * s;
            const In hr = fmt::round(xr), hi = fmt::round(xi);
            t[i] = hr;
            t[im_off + i] = hi;
            if constexpr (Split) {
                t[256 + i] = fmt::round(xr - fmt::widen(hr));
                t[im_off + 256 + i] = fmt::round(xi - fmt::widen(hi));
            }
        }
    }

    // GEMM phase for one tile, executed by one wave.
    TCFFT_TILE static void compute(float* re, float* im, const In* stg, unsigned tile, unsigned ns, float inv_scale) {
        using namespace tccore::mma;
        const In* t = stg + tile * tile_elems;
        constexpr unsigned im_off = Split ? 512 : 256;
        // P multiplies Xi in Yr, Q multiplies Xr in Yi.
        constexpr unsigned P = Forward ? 2 : 4, Q = Forward ? 4 : 2;
        acc_t yr, yi;
        zero(yr);
        zero(yi);
        b_t<In> xr_h, xi_h;
        a_t<In> c_h, p_h, q_h;
        load_b(xr_h, t, 16);
        load_b(xi_h, t + im_off, 16);
        load_a(c_h, dft16_table<In>(0), 16);
        load_a(p_h, dft16_table<In>(P), 16);
        load_a(q_h, dft16_table<In>(Q), 16);
        if constexpr (Split) {  // small terms first
            b_t<In> xr_l, xi_l;
            a_t<In> c_l, p_l, q_l;
            load_b(xr_l, t + 256, 16);
            load_b(xi_l, t + im_off + 256, 16);
            load_a(c_l, dft16_table<In>(1), 16);
            load_a(p_l, dft16_table<In>(P + 1), 16);
            load_a(q_l, dft16_table<In>(Q + 1), 16);
            mma(yr, c_l, xr_h); mma(yr, c_h, xr_l); mma(yr, p_l, xi_h); mma(yr, p_h, xi_l);
            mma(yi, c_l, xi_h); mma(yi, c_h, xi_l); mma(yi, q_l, xr_h); mma(yi, q_h, xr_l);
        }
        mma(yr, c_h, xr_h); mma(yr, p_h, xi_h);
        mma(yi, c_h, xi_h); mma(yi, q_h, xr_h);
        scale(yr, inv_scale);
        scale(yi, inv_scale);
        const unsigned j0 = tile * 16;
        if (ns == 1) {
            store(re + j0 * 16, yr, 16, layout::col_major);
            store(im + j0 * 16, yi, 16, layout::col_major);
        } else {
            const unsigned base = (j0 / ns) * ns * 16 + (j0 & (ns - 1));
            store(re + base, yr, ns, layout::row_major);
            store(im + base, yi, ns, layout::row_major);
        }
    }
};

// ---- residual radix-2/4/8 stage on planar fp32 (vector units) -----------------
template <unsigned N, unsigned R, unsigned Threads, bool Forward>
struct planar_tail {
    static constexpr unsigned B = N / R / Threads;
    static_assert(B >= 1 && (N / R) % Threads == 0, "tail stage: threads must divide N/R");
    static constexpr unsigned regs = B * R;

    TCCORE_HD static TCCORE_FORCEINLINE void read(const float* re, const float* im, unsigned t, unsigned ns,
                                                  complex<float> (&reg)[regs]) {
        const float sc = (Forward ? -2.0f : 2.0f) / float(ns * R);
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            const unsigned j = t + b * Threads, k = j & (ns - 1);
            complex<float> v[R];
#pragma unroll
            for (unsigned r = 0; r < R; ++r) {
                complex<float> x{re[j + r * (N / R)], im[j + r * (N / R)]};
                v[r] = (k * r) ? x * tccore::cis_pi(sc * float(k * r)) : x;
            }
#pragma unroll
            for (unsigned q = 0; q < R; ++q) {
                complex<float> acc = v[0];
#pragma unroll
                for (unsigned r = 1; r < R; ++r) {
                    const unsigned qr = (q * r) % R;
                    acc = acc + (qr ? v[r] * tccore::cis_pi((Forward ? -2.0f : 2.0f) * float(qr) / float(R)) : v[r]);
                }
                reg[b * R + q] = acc;
            }
        }
    }
    TCCORE_HD static TCCORE_FORCEINLINE void write(float* re, float* im, unsigned t, unsigned ns,
                                                   const complex<float> (&reg)[regs]) {
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            const unsigned j = t + b * Threads, k = j & (ns - 1);
            const unsigned base = (j / ns) * ns * R + k;
#pragma unroll
            for (unsigned r = 0; r < R; ++r) {
                re[base + r * ns] = reg[b * R + r].re;
                im[base + r * ns] = reg[b * R + r].im;
            }
        }
    }
};

}  // namespace tcfft::detail
