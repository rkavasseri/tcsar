// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tccore/mma.h: one wave computes a 16x16x16 real tile product
//   C (16x16, fp32) += A (16x16, row-major) * B (16x16, row-major)
// with 16-bit inputs (f16 or bf16) and fp32 accumulation.
//
// Backends:
//   CUDA  : nvcuda::wmma (f16 on sm_70+, bf16 on sm_80+)
//   HIP   : v_mfma_f32_16x16x16{f16,bf16_1k} on gfx90a / gfx942 / gfx950 (wave64)
//   host  : scalar emulation; one call performs the whole wave's work
//
// Every pointer must be 32-byte aligned; ld is in elements and a multiple of 16.
#pragma once

#include "config.h"
#include "half.h"

#if defined(TCCORE_BACKEND_CUDA)
#include <mma.h>
#endif

#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define TCCORE_HAS_MFMA 1
#endif

namespace tccore::mma {

enum class layout { row_major, col_major };

#if defined(TCCORE_BACKEND_CUDA)
// ---------------------------------------------------------------- NVIDIA WMMA
namespace w = nvcuda::wmma;
struct acc_t { w::fragment<w::accumulator, 16, 16, 16, float> f; };
template <class In> struct a_t { w::fragment<w::matrix_a, 16, 16, 16, In, w::row_major> f; };
template <class In> struct b_t { w::fragment<w::matrix_b, 16, 16, 16, In, w::row_major> f; };
// A stored column-major: A[i][k] = p[k * ld + i].
template <class In> struct a_col_t { w::fragment<w::matrix_a, 16, 16, 16, In, w::col_major> f; };

__device__ TCCORE_FORCEINLINE void zero(acc_t& c) { w::fill_fragment(c.f, 0.0f); }
template <class In>
__device__ TCCORE_FORCEINLINE void load_a_col(a_col_t<In>& a, const In* p, unsigned ld) { w::load_matrix_sync(a.f, p, ld); }
template <class In>
__device__ TCCORE_FORCEINLINE void mma(acc_t& c, const a_col_t<In>& a, const b_t<In>& b) { w::mma_sync(c.f, a.f, b.f, c.f); }
// c += s * a (same fragment layout, so elementwise is valid).
__device__ TCCORE_FORCEINLINE void add_scaled(acc_t& c, const acc_t& a, float s) {
#pragma unroll
    for (int i = 0; i < c.f.num_elements; ++i) c.f.x[i] += s * a.f.x[i];
}
template <class In>
__device__ TCCORE_FORCEINLINE void load_a(a_t<In>& a, const In* p, unsigned ld) { w::load_matrix_sync(a.f, p, ld); }
template <class In>
__device__ TCCORE_FORCEINLINE void load_b(b_t<In>& b, const In* p, unsigned ld) { w::load_matrix_sync(b.f, p, ld); }
template <class In>
__device__ TCCORE_FORCEINLINE void mma(acc_t& c, const a_t<In>& a, const b_t<In>& b) { w::mma_sync(c.f, a.f, b.f, c.f); }
__device__ TCCORE_FORCEINLINE void scale(acc_t& c, float s) {
#pragma unroll
    for (int i = 0; i < c.f.num_elements; ++i) c.f.x[i] *= s;
}
__device__ TCCORE_FORCEINLINE void store(float* p, const acc_t& c, unsigned ld, layout l) {
    w::store_matrix_sync(p, c.f, ld, l == layout::row_major ? w::mem_row_major : w::mem_col_major);
}
constexpr unsigned lanes = 32;

#elif defined(TCCORE_BACKEND_HIP)
// ---------------------------------------------------------------- AMD MFMA (wave64)
// Lane l, item t in 0..3 (AMD matrix instruction layout for 16x16x16):
//   A[i][k]: i = l % 16, k = 4*(l/16) + t
//   B[k][j]: j = l % 16, k = 4*(l/16) + t
//   D[i][j]: j = l % 16, i = 4*(l/16) + t
typedef _Float16 half4_t __attribute__((ext_vector_type(4)));
typedef short short4_t __attribute__((ext_vector_type(4)));
typedef float float4_t __attribute__((ext_vector_type(4)));
template <class In> struct vec;
template <> struct vec<f16> { using type = half4_t; };
template <> struct vec<bf16> { using type = short4_t; };

struct acc_t { float4_t v; };
template <class In> struct a_t { typename vec<In>::type v; };
template <class In> struct b_t { typename vec<In>::type v; };
// A stored column-major: A[i][k] = p[k * ld + i]. Same register layout as a_t.
template <class In> struct a_col_t { typename vec<In>::type v; };

__device__ TCCORE_FORCEINLINE unsigned lane_id() { return threadIdx.x % 64u; }
template <class In>
__device__ TCCORE_FORCEINLINE auto elem(In x) {
    if constexpr (sizeof(In) == 2 && !__is_same(In, f16)) return short(x.bits);
    else return x;
}
__device__ TCCORE_FORCEINLINE void zero(acc_t& c) { c.v = float4_t{0, 0, 0, 0}; }
template <class In>
__device__ TCCORE_FORCEINLINE void load_a(a_t<In>& a, const In* p, unsigned ld) {
    const unsigned l = lane_id(), i = l % 16, k0 = 4 * (l / 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) a.v[t] = elem(p[i * ld + k0 + t]);
}
template <class In>
__device__ TCCORE_FORCEINLINE void load_b(b_t<In>& b, const In* p, unsigned ld) {
    const unsigned l = lane_id(), j = l % 16, k0 = 4 * (l / 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) b.v[t] = elem(p[(k0 + t) * ld + j]);
}
template <class In>
__device__ TCCORE_FORCEINLINE void load_a_col(a_col_t<In>& a, const In* p, unsigned ld) {
    const unsigned l = lane_id(), i = l % 16, k0 = 4 * (l / 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) a.v[t] = elem(p[(k0 + t) * ld + i]);
}
template <class In>
__device__ TCCORE_FORCEINLINE void mma(acc_t& c, const a_t<In>& a, const b_t<In>& b) {
#if defined(TCCORE_HAS_MFMA)
    if constexpr (__is_same(In, f16)) c.v = __builtin_amdgcn_mfma_f32_16x16x16f16(a.v, b.v, c.v, 0, 0, 0);
    else c.v = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a.v, b.v, c.v, 0, 0, 0);
#elif defined(TCCORE_DEVICE_PASS)
    static_assert(sizeof(In) == 0, "tccore::mma needs MFMA (gfx90a, gfx942, gfx950)");
#endif
}
template <class In>
__device__ TCCORE_FORCEINLINE void mma(acc_t& c, const a_col_t<In>& a, const b_t<In>& b) {
    mma(c, reinterpret_cast<const a_t<In>&>(a), b);
}
__device__ TCCORE_FORCEINLINE void scale(acc_t& c, float s) { c.v *= s; }
__device__ TCCORE_FORCEINLINE void add_scaled(acc_t& c, const acc_t& a, float s) { c.v += s * a.v; }
__device__ TCCORE_FORCEINLINE void store(float* p, const acc_t& c, unsigned ld, layout l) {
    const unsigned ln = lane_id(), j = ln % 16, i0 = 4 * (ln / 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const unsigned i = i0 + t;
        p[l == layout::row_major ? i * ld + j : i + j * ld] = c.v[t];
    }
}
constexpr unsigned lanes = 64;

#else
// ---------------------------------------------------------------- host emulation
struct acc_t { float v[16][16]; };
template <class In> struct a_t { float v[16][16]; };
template <class In> struct b_t { float v[16][16]; };
template <class In> struct a_col_t { float v[16][16]; };

inline void zero(acc_t& c) {
    for (auto& r : c.v) for (float& x : r) x = 0;
}
template <class In>
inline void load_a(a_t<In>& a, const In* p, unsigned ld) {
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned k = 0; k < 16; ++k) a.v[i][k] = format<In>::widen(p[i * ld + k]);
}
template <class In>
inline void load_b(b_t<In>& b, const In* p, unsigned ld) {
    for (unsigned k = 0; k < 16; ++k)
        for (unsigned j = 0; j < 16; ++j) b.v[k][j] = format<In>::widen(p[k * ld + j]);
}
template <class In>
inline void load_a_col(a_col_t<In>& a, const In* p, unsigned ld) {
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned k = 0; k < 16; ++k) a.v[i][k] = format<In>::widen(p[k * ld + i]);
}
inline void add_scaled(acc_t& c, const acc_t& a, float s) {
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j) c.v[i][j] += s * a.v[i][j];
}
// Products of 16-bit values are exact in fp32; the sum is rounded once.
template <class In>
inline void mma(acc_t& c, const a_col_t<In>& a, const b_t<In>& b) {
    mma(c, reinterpret_cast<const a_t<In>&>(a), b);
}
template <class In>
inline void mma(acc_t& c, const a_t<In>& a, const b_t<In>& b) {
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j) {
            double s = 0;
            for (unsigned k = 0; k < 16; ++k) s += double(a.v[i][k]) * double(b.v[k][j]);
            c.v[i][j] = float(double(c.v[i][j]) + s);
        }
}
inline void scale(acc_t& c, float s) {
    for (auto& r : c.v) for (float& x : r) x *= s;
}
inline void store(float* p, const acc_t& c, unsigned ld, layout l) {
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned j = 0; j < 16; ++j) p[l == layout::row_major ? i * ld + j : i + j * ld] = c.v[i][j];
}
constexpr unsigned lanes = 1;
#endif

}  // namespace tccore::mma
