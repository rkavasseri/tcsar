// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tceig: device-callable, fused covariance + leading-eigenpair solver for
// batches of small complex Hermitian matrices (InSAR phase linking, DOA,
// STAP). One thread block solves one problem entirely in LDS:
//
//   herk()                 C = (1/W) sum_w z_w z_w^H   from any sample loader
//   normalize_coherence()  C_ij /= sqrt(C_ii C_jj)     (optional)
//   solve()                leading K eigenpairs by subspace iteration with
//                          Rayleigh-Ritz and CholQR2 re-orthonormalization
//   store_vectors() / store_phases() / eigenvalue()
//
// The matrix never touches global memory. Every step is a sequence of
// barrier-separated phases whose shared state lives in LDS, so the same code
// runs on the GPU (one phase per __syncthreads) and on the host (each phase
// finishes for every thread before the next starts), which is how the CPU
// tests exercise the real algorithm. Per-thread state that must survive a
// barrier (HERK accumulators) uses detail::per_thread, which is a register
// array on the device and a per-thread slice on the host.
//
// E1 scope: FP32 on vector units, N <= 64. Matrix-core HERK/projection
// (FP16x3/BF16x3) is E2.
//
// Example (one problem per block):
//   using EIG = tceig::Block<tceig::Size<32>, tceig::Vectors<1>>;
//   __global__ void link(const cf* stack, ...) {
//       extern __shared__ unsigned char lds[];
//       EIG::herk(lds, [&](unsigned date, unsigned w) { return ...; }, W);
//       EIG::normalize_coherence(lds);
//       EIG::solve(lds);
//       EIG::store_phases(lds, out + blockIdx.x * 32);
//   }
#pragma once

#include <tccore/complex.h>
#include <tccore/config.h>
// -DTCEIG_NO_MATRIX: vector path only (no 16-bit / MMA headers needed).
#if !defined(TCEIG_NO_MATRIX)
#include <tccore/half.h>
#include <tccore/mma.h>
#endif

#include <type_traits>

#if !defined(TCCORE_DEVICE_PASS)
#include <cmath>
#include <vector>
#endif

#define TCEIG_STR_(x) #x
#if defined(__CUDACC__) || defined(__HIP__) || defined(__clang__)
#define TCEIG_UNROLL(n) _Pragma(TCEIG_STR_(unroll n))
#define TCEIG_UNROLL_ALL _Pragma("unroll")
#else
#define TCEIG_UNROLL(n)
#define TCEIG_UNROLL_ALL
#endif

// Optional cycle profiling (device only): -DTCEIG_PROFILE accumulates
// thread-0 clock64() deltas per marker into tceig::prof_cycles[] (one TU).
#if defined(TCEIG_PROFILE) && defined(TCCORE_GPU)
namespace tceig { __device__ unsigned long long prof_cycles[32]; }
#if defined(TCCORE_DEVICE_PASS)
#define TCEIG_MARK_INIT long long tceig_prof_t = clock64()
#define TCEIG_MARK(id)                                                                       \
    do {                                                                                     \
        if (threadIdx.x == 0) {                                                              \
            const long long now_ = clock64();                                                \
            atomicAdd(&::tceig::prof_cycles[id], (unsigned long long)(now_ - tceig_prof_t)); \
            tceig_prof_t = now_;                                                             \
        }                                                                                    \
    } while (0)
#endif
#endif
#if !defined(TCEIG_MARK)
#define TCEIG_MARK_INIT
#define TCEIG_MARK(id)
#endif

namespace tceig {

using cf = tccore::complex<float>;
using tccore::arch;

// ---- options ---------------------------------------------------------------
struct size_tag {};
struct vectors_tag {};
struct over_tag {};
struct threads_tag {};
struct prec_tag {};
struct chunk_tag {};
struct ritz_tag {};

template <unsigned N> struct Size { using tag = size_tag; static constexpr unsigned value = N; };
// Number of leading eigenpairs wanted (K).
template <unsigned K> struct Vectors { using tag = vectors_tag; static constexpr unsigned value = K; };
// Extra basis vectors beyond K; convergence rate is lambda_{K+P+1}/lambda_K.
template <unsigned P> struct Oversample { using tag = over_tag; static constexpr unsigned value = P; };
template <unsigned T> struct Threads { using tag = threads_tag; static constexpr unsigned value = T; };
// Samples staged in LDS per HERK step.
template <unsigned S> struct HerkChunk { using tag = chunk_tag; static constexpr unsigned value = S; };
// Rayleigh-Ritz (and the convergence test) every M iterations; between them
// the basis is only re-orthonormalized. Subspace convergence is unchanged;
// at most M-1 extra iterations are spent past the converged one.
template <unsigned M> struct RitzEvery { using tag = ritz_tag; static constexpr unsigned value = M; };
struct FP32 {};
template <class P> struct Prec { using tag = prec_tag; using type = P; };

namespace detail {

template <class Tag, class Default, class... Opts> struct find { using type = Default; };
template <class Tag, class Default, class O, class... Rest>
struct find<Tag, Default, O, Rest...> {
    using type = typename std::conditional<std::is_same<typename O::tag, Tag>::value, O,
                                           typename find<Tag, Default, Rest...>::type>::type;
};

TCCORE_HD TCCORE_FORCEINLINE float sqrt_(float x) {
#if defined(TCCORE_DEVICE_PASS)
    return sqrtf(x);
#else
    return std::sqrt(x);
#endif
}
// Hardware reciprocal square root / reciprocal (~1-2 ulp) for the tiny B x B
// kernels only: rotations and Cholesky factors need to be accurate to working
// precision, not correctly rounded, and the solver's residual test checks the
// final eigenpairs independently. Exact on the host.
TCCORE_HD TCCORE_FORCEINLINE float rsqrt_fast(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rsqf(x);
#elif defined(__CUDA_ARCH__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}
TCCORE_HD TCCORE_FORCEINLINE float rcp_fast(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(x);
#elif defined(__CUDA_ARCH__)
    return __fdividef(1.0f, x);
#else
    return 1.0f / x;
#endif
}
TCCORE_HD TCCORE_FORCEINLINE float abs_(float x) { return x < 0.0f ? -x : x; }
TCCORE_HD TCCORE_FORCEINLINE float norm2(cf a) { return a.re * a.re + a.im * a.im; }
TCCORE_HD TCCORE_FORCEINLINE cf conj(cf a) { return {a.re, -a.im}; }
TCCORE_HD TCCORE_FORCEINLINE cf scale(cf a, float s) { return {a.re * s, a.im * s}; }
// conj(a) * b
TCCORE_HD TCCORE_FORCEINLINE cf cmul_conj(cf a, cf b) {
    return {a.re * b.re + a.im * b.im, a.re * b.im - a.im * b.re};
}
// a * conj(b)
TCCORE_HD TCCORE_FORCEINLINE cf mul_conj(cf a, cf b) {
    return {a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im};
}

// Run body(t) for every thread t of the block, then barrier. On the device
// each thread runs its own t; on the host the loop finishes all threads.
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <unsigned Threads, class Body>
TCCORE_HD TCCORE_FORCEINLINE void phase(Body&& body) {
#if defined(TCCORE_DEVICE_PASS)
    body(unsigned(threadIdx.x));
    __syncthreads();
#else
    for (unsigned t = 0; t < Threads; ++t) body(t);
#endif
}

// Per-thread storage that survives barriers: registers on the device, one
// slice per emulated thread on the host.
template <class T, unsigned Count, unsigned Threads>
struct per_thread {
#if defined(TCCORE_DEVICE_PASS)
    T r[Count];
    TCCORE_HD TCCORE_FORCEINLINE T* operator()(unsigned) { return r; }
#else
    std::vector<T> r = std::vector<T>(std::size_t(Count) * Threads);
    T* operator()(unsigned t) { return r.data() + std::size_t(t) * Count; }
#endif
};

// Deterministic pseudo-random unit phasor (start vectors, breakdown refill).
TCCORE_HD TCCORE_FORCEINLINE cf pseudo_random(unsigned i, unsigned b, unsigned salt) {
    unsigned h = i * 0x9E3779B1u ^ (b + 1u) * 0x85EBCA77u ^ (salt + 7u) * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
    // Power-of-two ratio keeps cis_pi exact in its argument.
    return tccore::cis_pi(float(h >> 8) * (1.0f / 8388608.0f));
}

// ---- tiny B x B kernels, run by one thread ---------------------------------
// For B <= kRegB the matrices live in registers (fully unrolled, no LDS
// round trips); larger B falls back to in-LDS loops.
#if !defined(TCEIG_REG_B)
#define TCEIG_REG_B 4
#endif
constexpr unsigned kRegB = TCEIG_REG_B;

// One complex Jacobi rotation zeroing (p, q) of Hermitian h; u accumulates.
// J = diag(1, conj(e)) * [[c, s], [-s, c]] on (p, q), h_pq = |h_pq| e.
template <unsigned B, class M>
TCCORE_HD TCCORE_FORCEINLINE bool jacobi_rotate(M& h, M& u, unsigned p, unsigned q, float thresh2) {
    const cf hpq = h[p * B + q];
    const float b2 = norm2(hpq);
    if (!(b2 > thresh2)) return false;
    const float rb = rsqrt_fast(b2);  // 1/|h_pq|
    const cf e = scale(hpq, rb);
    const float a = h[p * B + p].re, d = h[q * B + q].re;
    const float tau = (d - a) * 0.5f * rb;
    const float q2 = 1.0f + tau * tau;
    const float t = (tau >= 0.0f ? 1.0f : -1.0f) * rcp_fast(abs_(tau) + q2 * rsqrt_fast(q2));
    const float c = rsqrt_fast(1.0f + t * t), s = t * c;
    const cf jqp = scale(conj(e), -s), jqq = scale(conj(e), c);
    TCEIG_UNROLL_ALL
    for (unsigned k = 0; k < B; ++k) {  // h <- h J, u <- u J
        const cf hp = h[k * B + p], hq = h[k * B + q];
        h[k * B + p] = scale(hp, c) + hq * jqp;
        h[k * B + q] = scale(hp, s) + hq * jqq;
        const cf up = u[k * B + p], uq = u[k * B + q];
        u[k * B + p] = scale(up, c) + uq * jqp;
        u[k * B + q] = scale(up, s) + uq * jqq;
    }
    TCEIG_UNROLL_ALL
    for (unsigned k = 0; k < B; ++k) {  // h <- J^H h
        const cf hp = h[p * B + k], hq = h[q * B + k];
        h[p * B + k] = scale(hp, c) + cmul_conj(jqp, hq);
        h[q * B + k] = scale(hp, s) + cmul_conj(jqq, hq);
    }
    h[p * B + q] = {0.0f, 0.0f};
    h[q * B + p] = {0.0f, 0.0f};
    h[p * B + p].im = 0.0f;
    h[q * B + q].im = 0.0f;
    return true;
}

// Hermitian EVD of the B x B matrix whose upper triangle is in H (LDS).
// Writes eigenvalues lam (descending) and eigenvectors U (columns, LDS).
template <unsigned B, bool Reg = (B <= kRegB)>
TCCORE_HD inline void small_heev(const cf* H, cf* U, float* lam) {
    if constexpr (Reg) {
        cf h[B * B], u[B * B];
        TCEIG_UNROLL_ALL
        for (unsigned i = 0; i < B; ++i)
            TCEIG_UNROLL_ALL
            for (unsigned j = 0; j < B; ++j) {
                h[i * B + j] = i < j ? H[i * B + j] : (i == j ? cf{H[i * B + i].re, 0.0f} : conj(H[j * B + i]));
                u[i * B + j] = {i == j ? 1.0f : 0.0f, 0.0f};
            }
        TCEIG_UNROLL(1)
        for (unsigned sweep = 0; sweep < 12; ++sweep) {
            // Rotate pairs whose coupling is above rounding level relative to
            // ||H||; stop after a sweep with no rotation.
            float fro = 0.0f;
            TCEIG_UNROLL_ALL
            for (unsigned p = 0; p < B * B; ++p) fro += norm2(h[p]);
            const float thresh2 = 1.44e-14f * fro;
            bool rotated = false;
            TCEIG_UNROLL_ALL
            for (unsigned p = 0; p < B; ++p)
                TCEIG_UNROLL_ALL
                for (unsigned q = p + 1; q < B; ++q) rotated |= jacobi_rotate<B>(h, u, p, q, thresh2);
            if (!rotated) break;
        }
        float l[B];
        TCEIG_UNROLL_ALL
        for (unsigned i = 0; i < B; ++i) l[i] = h[i * B + i].re;
        // Exchange sort (descending) with static indices: stays in registers.
        TCEIG_UNROLL_ALL
        for (unsigned i = 0; i < B; ++i)
            TCEIG_UNROLL_ALL
            for (unsigned j = i + 1; j < B; ++j) {
                const bool sw = l[j] > l[i];
                const float li = l[i], lj = l[j];
                l[i] = sw ? lj : li;
                l[j] = sw ? li : lj;
                TCEIG_UNROLL_ALL
                for (unsigned k = 0; k < B; ++k) {
                    const cf a = u[k * B + i], b = u[k * B + j];
                    u[k * B + i] = sw ? b : a;
                    u[k * B + j] = sw ? a : b;
                }
            }
        TCEIG_UNROLL_ALL
        for (unsigned i = 0; i < B; ++i) {
            lam[i] = l[i];
            TCEIG_UNROLL_ALL
            for (unsigned j = 0; j < B; ++j) U[i * B + j] = u[i * B + j];
        }
    } else {
        // In-LDS fallback: work on a copy in U's companion layout. H is const,
        // so copy to a scratch living after U (caller reserves 2*B*B).
        cf* h = U + B * B;
        for (unsigned i = 0; i < B; ++i)
            for (unsigned j = 0; j < B; ++j) {
                h[i * B + j] = i < j ? H[i * B + j] : (i == j ? cf{H[i * B + i].re, 0.0f} : conj(H[j * B + i]));
                U[i * B + j] = {i == j ? 1.0f : 0.0f, 0.0f};
            }
        TCEIG_UNROLL(1)
        for (unsigned sweep = 0; sweep < 12; ++sweep) {
            float fro = 0.0f;
            for (unsigned p = 0; p < B * B; ++p) fro += norm2(h[p]);
            const float thresh2 = 1.44e-14f * fro;
            bool rotated = false;
            TCEIG_UNROLL(1)
            for (unsigned p = 0; p < B; ++p)
                TCEIG_UNROLL(1)
                for (unsigned q = p + 1; q < B; ++q) rotated |= jacobi_rotate<B>(h, U, p, q, thresh2);
            if (!rotated) break;
        }
        for (unsigned i = 0; i < B; ++i) lam[i] = h[i * B + i].re;
        for (unsigned i = 0; i < B; ++i) {
            unsigned m = i;
            for (unsigned j = i + 1; j < B; ++j) if (lam[j] > lam[m]) m = j;
            if (m == i) continue;
            const float tl = lam[i]; lam[i] = lam[m]; lam[m] = tl;
            for (unsigned k = 0; k < B; ++k) {
                const cf tu = U[k * B + i]; U[k * B + i] = U[k * B + m]; U[k * B + m] = tu;
            }
        }
    }
}

// Gram matrix G (upper triangle in LDS) of B columns -> Rinv such that
// X diag(s) Rinv has orthonormal columns, with s_b = 1/sqrt(G_bb) (column
// pre-scaling makes the Cholesky well conditioned). Writes Rinv (upper
// triangular, LDS), s into scale[b], and dead[b] = 1 for collapsed columns
// (zero Rinv column), which the caller may refill.
template <unsigned B, bool Reg = (B <= kRegB)>
TCCORE_HD inline void cholesky_rinv(const cf* G, cf* Rinv, float* scale_out, float* dead_out) {
    if constexpr (Reg) {
        float s[B];
        bool dead[B];
        cf r[B * B];
        TCEIG_UNROLL_ALL
        for (unsigned i = 0; i < B; ++i) {
            const float d = G[i * B + i].re;
            s[i] = d > 0.0f ? rsqrt_fast(d) : 0.0f;
        }
        float rinv_diag[B];
        TCEIG_UNROLL_ALL
        for (unsigned i = 0; i < B; ++i)
            TCEIG_UNROLL_ALL
            for (unsigned j = 0; j < B; ++j)
                r[i * B + j] = i <= j ? scale(G[i * B + j], s[i] * s[j]) : cf{0.0f, 0.0f};
        TCEIG_UNROLL_ALL
        for (unsigned j = 0; j < B; ++j) {
            float d = r[j * B + j].re;
            TCEIG_UNROLL_ALL
            for (unsigned k = 0; k < j; ++k) d -= norm2(r[k * B + j]);
            dead[j] = !(d > 1e-6f) || s[j] == 0.0f;
            const float inv = dead[j] ? 0.0f : rsqrt_fast(d);
            rinv_diag[j] = inv;
            r[j * B + j] = {d * inv, 0.0f};
            TCEIG_UNROLL_ALL
            for (unsigned c = j + 1; c < B; ++c) {
                cf x = r[j * B + c];
                TCEIG_UNROLL_ALL
                for (unsigned k = 0; k < j; ++k) x = x - cmul_conj(r[k * B + j], r[k * B + c]);
                r[j * B + c] = scale(x, inv);
            }
            TCEIG_UNROLL_ALL
            for (unsigned k = 0; k < j; ++k) r[k * B + j] = dead[j] ? cf{0.0f, 0.0f} : r[k * B + j];
        }
        // Rinv by back-substitution (registers), then store.
        cf q[B * B];
        TCEIG_UNROLL_ALL
        for (unsigned j = 0; j < B; ++j) {
            TCEIG_UNROLL_ALL
            for (unsigned i = 0; i < B; ++i) q[i * B + j] = {0.0f, 0.0f};
            q[j * B + j] = {rinv_diag[j], 0.0f};
            TCEIG_UNROLL_ALL
            for (unsigned ii = j; ii-- > 0;) {
                cf x = {0.0f, 0.0f};
                TCEIG_UNROLL_ALL
                for (unsigned k = ii + 1; k <= j; ++k) x = x + r[ii * B + k] * q[k * B + j];
                q[ii * B + j] = (dead[ii] || dead[j]) ? cf{0.0f, 0.0f} : scale(x, -rinv_diag[ii]);
            }
        }
        TCEIG_UNROLL_ALL
        for (unsigned i = 0; i < B; ++i) {
            scale_out[i] = s[i];
            dead_out[i] = dead[i] ? 1.0f : 0.0f;
            TCEIG_UNROLL_ALL
            for (unsigned j = 0; j < B; ++j) Rinv[i * B + j] = q[i * B + j];
        }
    } else {
        cf* r = Rinv + B * B;  // scratch (caller reserves 2*B*B)
        for (unsigned i = 0; i < B; ++i) {
            const float d = G[i * B + i].re;
            scale_out[i] = d > 0.0f ? rsqrt_fast(d) : 0.0f;
        }
        for (unsigned i = 0; i < B; ++i)
            for (unsigned j = 0; j < B; ++j)
                r[i * B + j] = i <= j ? scale(G[i * B + j], scale_out[i] * scale_out[j]) : cf{0.0f, 0.0f};
        TCEIG_UNROLL(1)
        for (unsigned j = 0; j < B; ++j) {
            float d = r[j * B + j].re;
            for (unsigned k = 0; k < j; ++k) d -= norm2(r[k * B + j]);
            const bool dead = !(d > 1e-6f) || scale_out[j] == 0.0f;
            dead_out[j] = dead ? 1.0f : 0.0f;
            const float inv = dead ? 0.0f : rsqrt_fast(d);
            r[j * B + j] = {d * inv, inv};  // .im holds 1/r_jj
            for (unsigned c = j + 1; c < B; ++c) {
                cf x = r[j * B + c];
                for (unsigned k = 0; k < j; ++k) x = x - cmul_conj(r[k * B + j], r[k * B + c]);
                r[j * B + c] = dead ? cf{0.0f, 0.0f} : scale(x, inv);
            }
            for (unsigned k = 0; k < j; ++k) r[k * B + j] = dead ? cf{0.0f, 0.0f} : r[k * B + j];
        }
        TCEIG_UNROLL(1)
        for (unsigned j = 0; j < B; ++j) {
            for (unsigned i = 0; i < B; ++i) Rinv[i * B + j] = {0.0f, 0.0f};
            if (dead_out[j] != 0.0f) continue;
            Rinv[j * B + j] = {r[j * B + j].im, 0.0f};
            for (unsigned ii = j; ii-- > 0;) {
                if (dead_out[ii] != 0.0f) continue;
                cf x = {0.0f, 0.0f};
                for (unsigned k = ii + 1; k <= j; ++k) x = x + r[ii * B + k] * Rinv[k * B + j];
                Rinv[ii * B + j] = scale(x, -r[ii * B + ii].im);
            }
        }
    }
}

}  // namespace detail

struct result {
    unsigned iterations;
    bool converged;          // residual monitor accepted (see certified)
    bool certified = false;  // Certify<true>: leading-eigenvalue guard passed (FP32 margin 2^-10; not a vector certificate)
    unsigned restarts = 0;   // Certify<true>: restarts after a failed certificate
    bool certified_by_bound = false;  // Certify<true>: certified by the O(N^2) Frobenius bound (no LDL^H)
};

// HERK precision: FP32 on vector units (default), or matrix cores with
// hi/lo split operands (FP16x3, BF16x3: ~FP32 / ~16-bit products) or plain
// 16-bit operands (FP16, BF16).
struct FP16x3 {};
struct BF16x3 {};
struct FP16 {};
struct BF16 {};
struct herk_prec_tag {};
template <class P> struct HerkPrec { using tag = herk_prec_tag; using type = P; };
struct problems_tag {};
struct lds_budget_tag {};
struct waves_eu_tag {};
struct herk_tile_tag {};
// FP32 vector HERK: each thread owns R x R tiles (4 default: less LDS traffic;
// 2 uses fewer registers).
template <unsigned R> struct HerkTile { using tag = herk_tile_tag; static constexpr unsigned value = R; };
struct ritz_solver_tag {};
// Rayleigh-Ritz B x B eigensolver: SerialJacobi (one thread, registers for
// B <= 4) or ParallelJacobi (tournament-ordered rotations across lanes).
struct SerialJacobi {};    // one thread, matrices in LDS (fewer registers, slower: see README)
struct RegisterJacobi {};  // one thread, matrices in registers for B <= 4 (default, fastest measured)
struct ParallelJacobi {};
template <class S> struct RitzSolver { using tag = ritz_solver_tag; using type = S; };
// AMD only: ask the compiler for at least W waves per SIMD. Ignored on
// NVIDIA. Default 4 (measured: hipcc then lands at 198 VGPRs / 2 waves with a
// small spill, 1.4-2.2x faster than uncapped at N <= 32). 1 = no cap.
template <unsigned W> struct MinWavesPerEU { using tag = waves_eu_tag; static constexpr unsigned value = W; };
// LDS bytes per block used to choose the default ProblemsPerBlock (48 KiB is
// portable without opt-in; MI300X has 64 KiB, gfx950 160 KiB).
template <unsigned Bytes> struct LdsBudget { using tag = lds_budget_tag; static constexpr unsigned value = Bytes; };
// Problems solved concurrently by one thread block (one thread group each).
// Default 1; larger values are supported and tested but did not pay off on T4.
template <unsigned P> struct ProblemsPerBlock { using tag = problems_tag; static constexpr unsigned value = P; };
struct certify_tag {};
// Certify<true>: when the residual monitor accepts, check that no eigenvalue of
// C exceeds sigma = lambda_1_hat (1 + 2^-10) by an LDL^H elimination of
// sigma I - C (positive pivots <=> sigma I - C positive definite, Sylvester's
// law of inertia). On failure, restart from a different start basis (at most
// certify_restarts times); a problem that never certifies is reported as not
// converged. Off by default.
template <bool On> struct Certify { using tag = certify_tag; static constexpr bool value = On; };

namespace detail {
template <class P> struct herk_traits { static constexpr bool matrix = false; using in = void; static constexpr bool split = false; };
#if !defined(TCEIG_NO_MATRIX)
template <> struct herk_traits<FP16x3> { static constexpr bool matrix = true; using in = tccore::f16; static constexpr bool split = true; };
template <> struct herk_traits<BF16x3> { static constexpr bool matrix = true; using in = tccore::bf16; static constexpr bool split = true; };
template <> struct herk_traits<FP16> { static constexpr bool matrix = true; using in = tccore::f16; static constexpr bool split = false; };
template <> struct herk_traits<BF16> { static constexpr bool matrix = true; using in = tccore::bf16; static constexpr bool split = false; };
#endif

constexpr unsigned align32(unsigned bytes) { return (bytes + 31u) & ~31u; }
constexpr unsigned umax(unsigned a, unsigned b) { return a > b ? a : b; }
constexpr unsigned umin(unsigned a, unsigned b) { return a < b ? a : b; }

// Packed phase: body(p, t) for problem p and its thread t (P groups of TG
// threads), then a block-wide barrier.
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <unsigned TG, unsigned P, class Body>
TCCORE_HD TCCORE_FORCEINLINE void group_phase(Body&& body) {
#if defined(TCCORE_DEVICE_PASS)
    body(unsigned(threadIdx.x) / TG, unsigned(threadIdx.x) % TG);
    __syncthreads();
#else
    for (unsigned p = 0; p < P; ++p)
        for (unsigned t = 0; t < TG; ++t) body(p, t);
#endif
}

#if !defined(TCEIG_NO_MATRIX)
// Host/device wrappers over tccore::mma so the (host+device) phase lambdas can
// call the device-only MMA primitives. In a GPU build the host-pass bodies are
// empty: phases only execute on the device there.
namespace mmaw {
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <class Acc>
TCCORE_HD TCCORE_FORCEINLINE void zero(Acc& c) {
#if defined(TCCORE_DEVICE_PASS) || !defined(TCCORE_GPU)
    tccore::mma::zero(c);
#endif
}
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <class Acc>
TCCORE_HD TCCORE_FORCEINLINE void sub(Acc& c, const Acc& a) {
#if defined(TCCORE_DEVICE_PASS) || !defined(TCCORE_GPU)
    tccore::mma::add_scaled(c, a, -1.0f);
#endif
}
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <class Acc>
TCCORE_HD TCCORE_FORCEINLINE void store_rm(float* p, const Acc& c) {
#if defined(TCCORE_DEVICE_PASS) || !defined(TCCORE_GPU)
    tccore::mma::store(p, c, 16, tccore::mma::layout::row_major);
#endif
}
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <class A, class In>
TCCORE_HD TCCORE_FORCEINLINE void load_a_col(A& a, const In* p, unsigned ld) {
#if defined(TCCORE_DEVICE_PASS) || !defined(TCCORE_GPU)
    tccore::mma::load_a_col(a, p, ld);
#endif
}
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <class Bf, class In>
TCCORE_HD TCCORE_FORCEINLINE void load_b(Bf& b, const In* p, unsigned ld) {
#if defined(TCCORE_DEVICE_PASS) || !defined(TCCORE_GPU)
    tccore::mma::load_b(b, p, ld);
#endif
}
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template <class Acc, class A, class Bf>
TCCORE_HD TCCORE_FORCEINLINE void mma(Acc& c, const A& a, const Bf& b) {
#if defined(TCCORE_DEVICE_PASS) || !defined(TCCORE_GPU)
    tccore::mma::mma(c, a, b);
#endif
}
}  // namespace mmaw
#endif

TCCORE_HD TCCORE_FORCEINLINE void atomic_max_bits(unsigned* slot, unsigned bits) {
#if defined(TCCORE_DEVICE_PASS)
    atomicMax(slot, bits);
#else
    if (bits > *slot) *slot = bits;
#endif
}
}  // namespace detail

template <class... Opts>
struct Block {
    // ---- configuration ---------------------------------------------------------
    static constexpr unsigned size = detail::find<size_tag, void, Opts...>::type::value;
    static constexpr unsigned vectors = detail::find<vectors_tag, Vectors<1>, Opts...>::type::value;
    static constexpr unsigned oversample = detail::find<over_tag, Oversample<3>, Opts...>::type::value;
    static constexpr unsigned basis = vectors + oversample < size ? vectors + oversample : size;
    // Threads per problem (one group).
    static constexpr unsigned group_threads =
        detail::find<threads_tag, Threads<(size * basis >= 256 ? 256 : (size * basis >= 128 ? 128 : 64))>,
                     Opts...>::type::value;
    static constexpr unsigned herk_chunk = detail::find<chunk_tag, HerkChunk<(size <= 32 ? 32 : 8)>, Opts...>::type::value;
    static constexpr unsigned ritz_every = detail::find<ritz_tag, RitzEvery<2>, Opts...>::type::value;
    using precision = typename detail::find<prec_tag, Prec<FP32>, Opts...>::type::type;
    using herk_precision = typename detail::find<herk_prec_tag, HerkPrec<FP32>, Opts...>::type::type;
    using value_type = cf;
    using htraits = detail::herk_traits<herk_precision>;
    // Defaults are the fastest measured on MI325X / MI355X: register-resident
    // B x B Jacobi, 4x4 HERK tiles, and a 4-waves/EU register cap on AMD.
    // Lower-register options (SerialJacobi, ParallelJacobi, HerkTile<2>) ran
    // 1.3-2.2x slower: occupancy did not hide the LDS-resident Jacobi latency.
    using ritz_solver = typename detail::find<ritz_solver_tag, RitzSolver<RegisterJacobi>, Opts...>::type::type;
    static constexpr bool parallel_jacobi = std::is_same<ritz_solver, ParallelJacobi>::value;
    static constexpr bool register_jacobi = std::is_same<ritz_solver, RegisterJacobi>::value && basis <= 4;
    static constexpr bool herk_matrix = htraits::matrix;
    static constexpr bool certify = detail::find<certify_tag, Certify<false>, Opts...>::type::value;
    static constexpr unsigned certify_restarts = 2;
    static constexpr float certify_margin = 1.0f / 1024.0f;

    static_assert(size >= 2 && size <= 64, "E1 supports 2 <= N <= 64 (LDS-resident FP32 matrix)");
    static_assert(vectors >= 1 && vectors <= size, "need 1 <= K <= N");
    static_assert(basis <= 16, "basis (K + oversample) must be <= 16");
    static_assert(ritz_every >= 1, "RitzEvery must be >= 1");
    static_assert(std::is_same<precision, FP32>::value, "solver precision is FP32");
    static_assert(group_threads % 64 == 0, "threads per problem must be a multiple of 64 (wave64)");
    static_assert(std::is_same<herk_precision, FP32>::value || herk_matrix,
                  "matrix HERK precision requested but TCEIG_NO_MATRIX is defined");

    static constexpr unsigned N = size, B = basis, K = vectors, TG = group_threads;

    // ---- matrix-core HERK geometry ------------------------------------------------
    // Wave width of the MMA backend; the host emulator executes one call per wave.
#if !defined(TCEIG_NO_MATRIX)
    static constexpr unsigned wave = tccore::mma::lanes == 1 ? 64 : tccore::mma::lanes;
#else
    static constexpr unsigned wave = 64;
#endif
    static constexpr unsigned waves = TG / wave;
    static constexpr unsigned Np = (N + 15) / 16 * 16;     // padded size (zero rows)
    static constexpr unsigned NT = Np / 16;                 // tiles per side
    static constexpr unsigned mma_tiles = NT * (NT + 1) / 2;  // upper-triangle tiles
    static constexpr unsigned mma_tiles_per_wave = (mma_tiles + waves - 1) / waves;
    static constexpr unsigned mma_ld = Np + 8;              // staging row stride (16-bit elements)
    static constexpr unsigned mma_arrays = htraits::split ? 4 : 2;  // Zr_hi, Zi_hi (+ Zr_lo, Zi_lo)
    static constexpr unsigned mma_stage_bytes = herk_matrix ? mma_arrays * 16 * mma_ld * 2 : 0;
    static constexpr unsigned mma_scratch_bytes = herk_matrix ? waves * 2 * 256 * 4 : 0;

    // ---- per-problem LDS layout (bytes, 32-byte aligned) ----------------------------
    static constexpr unsigned b_C = 0;
    static constexpr unsigned b_V = detail::align32(b_C + N * N * 8);
    static constexpr unsigned b_W = b_V + detail::align32(N * B * 8);
    static constexpr unsigned b_Y = b_W + detail::align32(N * B * 8);
    static constexpr unsigned b_Z = b_Y + detail::align32(N * B * 8);
    static constexpr unsigned b_H = b_Z + detail::align32(N * B * 8);
    static constexpr unsigned b_U = b_H + detail::align32(B * B * 8);  // U (+ B*B scratch)
    static constexpr unsigned b_stage = b_U + detail::align32(2 * B * B * 8);
    // During HERK, V..stage is free: the MMA staging / output scratch alias it.
    static constexpr unsigned herk_free_need = detail::umax(detail::umax(mma_stage_bytes, mma_scratch_bytes),
                                                           herk_chunk * N * 8 + (b_stage - b_V));
    // Parallel Jacobi workspace (solve only): h[2], u[2] (Bp x Bp), ja, jb (Bp),
    // partner (Bp ints), rotated flags per round/pair, fro.
    static constexpr unsigned Bp = (B + 1) / 2 * 2, jac_rounds = Bp - 1, jac_pairs = Bp / 2;
    static constexpr unsigned jac_bytes = parallel_jacobi ? 4 * Bp * Bp * 8 + 2 * Bp * 8 + Bp * 4 + jac_rounds * jac_pairs * 4 + 8 : 0;
    static constexpr unsigned b_jac = detail::align32(b_V + herk_free_need);
    static constexpr unsigned b_real = detail::align32(b_jac + jac_bytes);
    // float region: lam[B], sc[N], cs[B], dead[B], res[N*K]; uint rowmax/exp[Np];
    // dg[N] (Certify only: saved diagonal of C); ints flags[4]
    static constexpr unsigned off_lam = 0, off_sc = B, off_cs = off_sc + N, off_dead = off_cs + B,
                              off_res = off_dead + B, off_rexp = off_res + N * K, off_dg = off_rexp + Np,
                              n_real = off_dg + (certify ? N + B : 0);
    static constexpr unsigned problem_bytes = detail::align32(b_real + n_real * 4 + 4 * 4);

    // ---- packing ------------------------------------------------------------------
    static constexpr unsigned lds_budget = detail::find<lds_budget_tag, LdsBudget<48 * 1024>, Opts...>::type::value;
    static constexpr unsigned auto_problems =
        detail::umax(1u, detail::umin(detail::umin(256u / TG, lds_budget / problem_bytes), 8u));
    // Default 1: measured on T4, packing lowers occupancy (one large block per
    // SM instead of several small ones) and adds a slowest-problem wait per
    // iteration, so it is opt-in. auto_problems is the largest P within the
    // LDS budget, for ProblemsPerBlock<Block<...>::auto_problems>.
    static constexpr unsigned problems = detail::find<problems_tag, ProblemsPerBlock<1>, Opts...>::type::value;
    static constexpr unsigned block_threads = problems * TG;
    static constexpr unsigned min_waves_per_eu = detail::find<waves_eu_tag, MinWavesPerEU<4>, Opts...>::type::value;
    static constexpr unsigned lds_bytes = problems * problem_bytes + 32;  // + block flags
    static_assert(problems >= 1, "ProblemsPerBlock must be >= 1");

    // Vector HERK register tiling: each thread owns R x R tiles of the upper triangle.
    static constexpr unsigned herk_tile_req = detail::find<herk_tile_tag, HerkTile<4>, Opts...>::type::value;
    static constexpr unsigned herk_tile = N % herk_tile_req == 0 ? herk_tile_req : (N % 2 == 0 ? 2 : 1);
    static constexpr unsigned herk_tiles_side = N / herk_tile;
    static constexpr unsigned herk_tiles = herk_tiles_side * (herk_tiles_side + 1) / 2;
    static constexpr unsigned herk_tiles_per_thread = (herk_tiles + TG - 1) / TG;

    struct view {
        cf *C, *V, *W, *Y, *Z, *H, *U, *stage;
        float *lam, *sc, *cs, *dead, *res;
        unsigned* rexp;  // row max bits, then row exponents (matrix HERK)
        int* flag;       // [0] converged/done, [1] iterations, [2] restarts, [3] certificate state
        unsigned char* free_base;  // V..stage, free during HERK
        unsigned char* jac;        // parallel Jacobi workspace
        float* dg;                 // Certify only: N row norms / saved diagonal of C, then B residuals
    };
    TCCORE_HD static view map(void* lds, unsigned p) {
        unsigned char* b = static_cast<unsigned char*>(lds) + std::size_t(p) * problem_bytes;
        float* r = reinterpret_cast<float*>(b + b_real);
        return {reinterpret_cast<cf*>(b + b_C), reinterpret_cast<cf*>(b + b_V), reinterpret_cast<cf*>(b + b_W),
                reinterpret_cast<cf*>(b + b_Y), reinterpret_cast<cf*>(b + b_Z), reinterpret_cast<cf*>(b + b_H),
                reinterpret_cast<cf*>(b + b_U), reinterpret_cast<cf*>(b + b_stage),
                r + off_lam, r + off_sc, r + off_cs, r + off_dead, r + off_res,
                reinterpret_cast<unsigned*>(r + off_rexp), reinterpret_cast<int*>(r + n_real), b + b_V, b + b_jac,
                r + off_dg};
    }
    TCCORE_HD static int* block_flags(void* lds) {
        return reinterpret_cast<int*>(static_cast<unsigned char*>(lds) + std::size_t(problems) * problem_bytes);
    }

    // Default stopping rule: ||C v_k - lambda_k v_k|| <= tol * lambda_1 for all k < K.
    static constexpr float default_tol = 16.0f * 5.9604645e-8f * (N <= 16 ? 4.0f : N <= 36 ? 6.0f : 8.0f);

    template <class Body>
    TCCORE_HD TCCORE_FORCEINLINE static void phase(Body&& body) {
        detail::group_phase<TG, problems>(static_cast<Body&&>(body));
    }

    // ---- covariance ------------------------------------------------------------
    // C_p = (1/samples) sum_w z_w z_w^H with z_w[i] = load(p, i, w), for problems
    // p < valid (the rest get C = 0). Every problem uses the same sample count.
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
    template <class Load>
    TCCORE_HD static void herk(void* lds, Load&& load, unsigned samples, unsigned valid = problems) {
        TCEIG_MARK_INIT;
        if constexpr (herk_matrix) herk_mma(lds, load, samples, valid);
        else herk_vector(lds, load, samples, valid);
        TCEIG_MARK(9);
        phase([&](unsigned p, unsigned t) { mirror_body(map(lds, p), t); });
    }

    // Load explicit Hermitian matrices: problem p reads A + p * stride
    // (row-major, leading dimension ld, upper triangle only).
    TCCORE_HD static void load_matrix(void* lds, const cf* A, unsigned ld, std::size_t stride = std::size_t(N) * N,
                                      unsigned valid = problems) {
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            const cf* a = A + p * stride;
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * N; e += TG) {
                const unsigned i = e / N, j = e % N;
                if (i > j) continue;
                cf c = p < valid ? a[i * ld + j] : cf{0.0f, 0.0f};
                if (i == j) c.im = 0.0f;
                v.C[e] = c;
            }
        });
        phase([&](unsigned p, unsigned t) { mirror_body(map(lds, p), t); });
    }

    // Gamma_ij = C_ij / sqrt(C_ii C_jj); zero-power rows become zero.
    TCCORE_HD static void normalize_coherence(void* lds) {
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            for (unsigned i = t; i < N; i += TG) {
                const float d = v.C[i * N + i].re;
                v.sc[i] = d > 0.0f ? 1.0f / detail::sqrt_(d) : 0.0f;
            }
        });
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * N; e += TG) {
                const unsigned i = e / N, j = e % N;
                v.C[e] = detail::scale(v.C[e], v.sc[i] * v.sc[j]);
                if (i == j) v.C[e].im = 0.0f;
            }
        });
    }

    // ---- eigensolver -----------------------------------------------------------
    // All problems iterate in lockstep (block-wide barriers); a problem that
    // converges freezes, so its result is identical to solving it alone.
    // Problems p >= valid are skipped.
    TCCORE_HD static void solve(void* lds, unsigned max_iter = 200, float tol = default_tol, unsigned valid = problems) {
        TCEIG_MARK_INIT;
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * B; e += TG) v.Y[e] = detail::pseudo_random(e / B, e % B, 0);
            if (t == 0) { v.flag[0] = p < valid ? 0 : 1; v.flag[1] = 0; v.flag[2] = 0; v.flag[3] = 0; }
        });
        gram(lds, sel_Y{});
        orthonormalize(lds, 1);  // Y (Gram in H) -> V
        TCEIG_MARK(0);
        unsigned it = 0;
        for (;;) {
            // W = C V. C is Hermitian: read column i (conj) for unit-stride LDS access.
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                if (v.flag[0]) return;
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < N * B; e += TG) {
                    const unsigned i = e % N, b = e / N;
                    cf acc = {0.0f, 0.0f};
                    TCEIG_UNROLL(8)
                    for (unsigned j = 0; j < N; ++j) acc = acc + detail::cmul_conj(v.C[j * N + i], v.V[j * B + b]);
                    v.W[i * B + b] = acc;
                }
            });
            TCEIG_MARK(1);
            ++it;
            if (it % ritz_every != 0 && it < max_iter) {
                // Plain subspace step: re-orthonormalize W -> V (CholQR2 via Y).
                gram(lds, sel_W{});
                cholqr_apply(lds, sel_W{}, sel_Y{}, it, true);
                gram(lds, sel_Y{});
                cholqr_apply(lds, sel_Y{}, sel_V{}, it, false);
                TCEIG_MARK(7);
                continue;
            }
            // H = V^H W (upper triangle; small_heev mirrors it).
            pair_products(lds, sel_V{}, sel_W{});
            TCEIG_MARK(2);
            if constexpr (parallel_jacobi) {
                heev_parallel(lds);
            } else {
                phase([&](unsigned p, unsigned t) {
                    view v = map(lds, p);
                    if (t == 0 && !v.flag[0]) detail::small_heev<B, register_jacobi>(v.H, v.U, v.lam);
                });
            }
            TCEIG_MARK(3);
            // Y = W U (next basis), Z = V U (Ritz vectors), residual partials.
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                if (v.flag[0]) return;
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < N * B; e += TG) {
                    const unsigned i = e / B, b = e % B;
                    cf y = {0.0f, 0.0f}, z = {0.0f, 0.0f};
                    TCEIG_UNROLL(4)
                    for (unsigned c = 0; c < B; ++c) {
                        y = y + v.W[i * B + c] * v.U[c * B + b];
                        z = z + v.V[i * B + c] * v.U[c * B + b];
                    }
                    v.Y[e] = y;
                    v.Z[e] = z;
                    if (b < K) v.res[i * K + b] = detail::norm2(y - detail::scale(z, v.lam[b]));
                }
            });
            TCEIG_MARK(4);
            // G = Y^H Y for the next CholQR; the group's last thread tests convergence.
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                if (v.flag[0]) return;
                pair_products_body(t, v.Y, v.Y, v.H);
                if (t == TG - 1) {
                    const float sc = detail::abs_(v.lam[0]) > 0.0f ? detail::abs_(v.lam[0]) : 1.0f;
                    const float lim = tol * sc * tol * sc;
                    bool ok = true;
                    for (unsigned k = 0; k < K; ++k) {
                        float r = 0.0f;
                        TCEIG_UNROLL(4)
                        for (unsigned i = 0; i < N; ++i) r += v.res[i * K + k];
                        ok = ok && r <= lim;
                    }
                    v.flag[1] = int(it);
                    if (ok) {
                        // Freeze with the converged Ritz vectors in V.
                        v.flag[0] = 2;
                    }
                }
            });
            if constexpr (certify) certify_accepted(lds);
            // Converged problems copy Z -> V now (flag 2 -> 1).
            bool all = true;
            for (unsigned p = 0; p < problems; ++p) all = all && map(lds, p).flag[0] != 0;
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                if (v.flag[0] != 2) return;
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < N * B; e += TG) v.V[e] = v.Z[e];
            });
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                if (t == 0 && v.flag[0] == 2) v.flag[0] = 1;
            });
            TCEIG_MARK(5);
            if (all) break;
            if (it >= max_iter) {
                // Out of iterations: unconverged problems keep their last Ritz vectors.
                phase([&](unsigned p, unsigned t) {
                    view v = map(lds, p);
                    if (v.flag[0]) return;
                    TCEIG_UNROLL(1)
                    for (unsigned e = t; e < N * B; e += TG) v.V[e] = v.Z[e];
                    if (t == 0) v.flag[0] = -1;
                });
                break;
            }
            orthonormalize(lds, it + 1);  // Y (Gram in H) -> V
            TCEIG_MARK(6);
        }
    }

    // ---- leading-eigenvalue certificate (Certify<true>) ---------------------------
    // For each problem the monitor just accepted (flag[0] == 2): eliminate
    // A = sigma I - C, sigma = lambda_1_hat + margin * |lambda_1_hat|, in place on
    // the lower triangle of C (LDL^H without pivoting, one phase per column).
    // All pivots positive <=> A positive definite <=> every eigenvalue of C is
    // below sigma. Then restore C. Certified problems keep flag[0] = 2 and get
    // flag[3] = 1. Failed ones restart from a new start basis (flag[0] = 0) while
    // restarts remain, else stay accepted with flag[3] = -1 (reported as not
    // converged by the kernels).
    //
    // Fast path first (O(N^2)), the LDL^H test only where it fails. With Z_m the
    // first m Ritz vectors, Theta_m their Ritz values and rho_m = ||C Z_m -
    // Z_m Theta_m||_F, write C in the basis [Z_m, Z_perp]: Weyl's inequality and
    // ||C||_F^2 = ||A||_F^2 + 2||E||_F^2 + ||C22||_F^2 give
    //   lambda_1(C) <= max(theta_1 + rho_m, sqrt(||C||_F^2 - (||Theta_m||_F - rho_m)^2)) + rho_m,
    // for Hermitian C (no definiteness needed). If the best bound over m = 1..B
    // (with 2^-12 relative slack for rounding and Z's orthonormality) is below
    // sigma, lambda_1 is certified exactly as by the LDL^H test (flag[3] = 4).
    TCCORE_HD static void certify_accepted(void* lds) {
        bool any = false;
        for (unsigned p = 0; p < problems; ++p) any = any || map(lds, p).flag[0] == 2;
        if (!any) return;
        phase([&](unsigned p, unsigned t) {  // ||C||_F^2 by rows; residual of each Ritz vector
            view v = map(lds, p);
            if (v.flag[0] != 2) return;
            TCEIG_UNROLL(1)
            for (unsigned i = t; i < N; i += TG) {
                float f = 0.0f;
                for (unsigned j = 0; j < N; ++j) f += detail::norm2(v.C[i * N + j]);
                v.dg[i] = f;
            }
            TCEIG_UNROLL(1)
            for (unsigned b = t; b < B; b += TG) {
                float r = 0.0f;
                for (unsigned i = 0; i < N; ++i)
                    r += detail::norm2(v.Y[i * B + b] - detail::scale(v.Z[i * B + b], v.lam[b]));
                v.dg[N + b] = r;
            }
        });
        phase([&](unsigned p, unsigned t) {  // bound; flag[3] = 4 (certified) or 3 (needs LDL^H)
            view v = map(lds, p);
            if (v.flag[0] != 2 || t != 0) return;
            float f2 = 0.0f;
            for (unsigned i = 0; i < N; ++i) f2 += v.dg[i];
            const float l = v.lam[0], s = detail::abs_(l) > 0.0f ? detail::abs_(l) : 1.0f;
            const float sigma = l + certify_margin * s;
            float best = 3.0e38f, r2 = 0.0f, t2 = 0.0f;
            for (unsigned m = 0; m < B; ++m) {
                r2 += v.dg[N + m];
                t2 += v.lam[m] * v.lam[m];
                const float rho = detail::sqrt_(r2);
                const float a = detail::sqrt_(t2) - rho > 0.0f ? detail::sqrt_(t2) - rho : 0.0f;
                const float tail = f2 - a * a > 0.0f ? detail::sqrt_(f2 - a * a) : 0.0f;
                const float bound = (l + rho > tail ? l + rho : tail) + rho;
                best = bound < best ? bound : best;
            }
            v.flag[3] = (l > 0.0f && best * (1.0f + 1.0f / 4096.0f) <= sigma) ? 4 : 3;
        });
        any = false;
        for (unsigned p = 0; p < problems; ++p) any = any || (map(lds, p).flag[0] == 2 && map(lds, p).flag[3] == 3);
        if (!any) return;
        phase([&](unsigned p, unsigned t) {  // A = sigma I - C (lower triangle), save diag
            view v = map(lds, p);
            if (v.flag[0] != 2 || v.flag[3] != 3) return;
            const float l = v.lam[0], s = detail::abs_(l) > 0.0f ? detail::abs_(l) : 1.0f;
            const float sigma = l + certify_margin * s;
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * N; e += TG) {
                const unsigned i = e / N, j = e % N;
                if (i < j) continue;
                if (i == j) {
                    v.dg[i] = v.C[e].re;
                    v.C[e] = cf{sigma - v.C[e].re, 0.0f};
                } else {
                    v.C[e] = cf{-v.C[e].re, -v.C[e].im};
                }
            }
        });
        for (unsigned k = 0; k + 1 < N; ++k) {  // eliminate column k
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                if (v.flag[0] != 2 || v.flag[3] != 3) return;
                const float d = v.C[k * N + k].re;
                if (!(d > 0.0f)) return;  // not positive definite: pivot check fails below
                const float inv = 1.0f / d;
                const unsigned M = N - 1 - k;
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < M * M; e += TG) {
                    const unsigned i = k + 1 + e / M, j = k + 1 + e % M;
                    if (i < j) continue;
                    // A_ij -= A_ik conj(A_jk) / A_kk
                    const cf aik = v.C[i * N + k], ajk = v.C[j * N + k];
                    v.C[i * N + j] = v.C[i * N + j] - detail::scale(detail::cmul_conj(ajk, aik), inv);
                }
            });
        }
        phase([&](unsigned p, unsigned t) {  // pivot test
            view v = map(lds, p);
            if (v.flag[0] != 2 || v.flag[3] != 3 || t != 0) return;
            bool pd = true;
            for (unsigned k = 0; k < N; ++k) pd = pd && v.C[k * N + k].re > 0.0f;
            v.flag[3] = pd ? 1 : (v.flag[2] < int(certify_restarts) ? 2 : -1);
        });
        bool restart = false;
        phase([&](unsigned p, unsigned t) {  // restore C; reseed problems that failed
            view v = map(lds, p);
            if (v.flag[0] != 2 || v.flag[3] == 4) return;  // fast-path problems never touched C
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * N; e += TG) {
                const unsigned i = e / N, j = e % N;
                if (i == j) v.C[e] = cf{v.dg[i], 0.0f};
                else if (i > j) v.C[e] = detail::conj(v.C[j * N + i]);
            }
            if (v.flag[3] == 2) {
                const unsigned salt = 0x5EEDu + unsigned(v.flag[2]) + 1u;
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < N * B; e += TG) v.Y[e] = detail::pseudo_random(e / B, e % B, salt);
            }
        });
        for (unsigned p = 0; p < problems; ++p) restart = restart || map(lds, p).flag[3] == 2;
        if (!restart) return;
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            if (t == 0 && v.flag[0] == 2 && v.flag[3] == 2) { v.flag[0] = 0; v.flag[2] += 1; v.flag[3] = 0; }
        });
        gram(lds, sel_Y{});  // Gram of the new start basis (active problems), for orthonormalize
    }

    // ---- results ---------------------------------------------------------------
    TCCORE_HD static result status(const void* lds, unsigned p) {
        const view v = map(const_cast<void*>(lds), p);
        result r{unsigned(v.flag[1]), v.flag[0] == 1};
        r.certified = certify && (v.flag[3] == 1 || v.flag[3] == 4);
        r.certified_by_bound = certify && v.flag[3] == 4;
        r.restarts = unsigned(v.flag[2]);
        return r;
    }
    TCCORE_HD static float eigenvalue(const void* lds, unsigned p, unsigned k) {
        return map(const_cast<void*>(lds), p).lam[k];
    }
    TCCORE_HD static cf eigenvector(const void* lds, unsigned p, unsigned k, unsigned i) {
        return map(const_cast<void*>(lds), p).V[i * B + k];
    }
    TCCORE_HD static cf matrix(const void* lds, unsigned p, unsigned i, unsigned j) {
        return map(const_cast<void*>(lds), p).C[i * N + j];
    }

    // out[p * K * N + k * N + i] = v_k[i], phase-normalized so v_k[0] is real >= 0.
    TCCORE_HD static void store_vectors(const void* lds, cf* out, unsigned valid = problems) {
        phase([&](unsigned p, unsigned t) {
            if (p >= valid) return;
            view v = map(const_cast<void*>(lds), p);
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * K; e += TG) {
                const unsigned k = e / N, i = e % N;
                out[std::size_t(p) * K * N + e] = detail::cmul_conj(ref_phase(v, k), v.V[i * B + k]);
            }
        });
    }

    // Phase linking output: out[p * N + i] = exp(j phi_i) of the leading vector,
    // referenced to date 0 (phi_0 = 0).
    TCCORE_HD static void store_phases(const void* lds, cf* out, unsigned valid = problems) {
        phase([&](unsigned p, unsigned t) {
            if (p >= valid) return;
            view v = map(const_cast<void*>(lds), p);
            for (unsigned i = t; i < N; i += TG) {
                const cf z = detail::cmul_conj(ref_phase(v, 0), v.V[i * B]);
                const float m = detail::sqrt_(detail::norm2(z));
                out[std::size_t(p) * N + i] = m > 0.0f ? detail::scale(z, 1.0f / m) : cf{1.0f, 0.0f};
            }
        });
    }

  private:
    // Column-block selectors (N x B arrays of a problem view).
    struct sel_V { TCCORE_HD cf* operator()(const view& v) const { return v.V; } };
    struct sel_W { TCCORE_HD cf* operator()(const view& v) const { return v.W; } };
    struct sel_Y { TCCORE_HD cf* operator()(const view& v) const { return v.Y; } };

    TCCORE_HD static cf ref_phase(const view& v, unsigned k) {
        const cf r = v.V[k];
        const float m = detail::sqrt_(detail::norm2(r));
        return m > 0.0f ? detail::scale(r, 1.0f / m) : cf{1.0f, 0.0f};
    }

    TCCORE_HD static void mirror_body(view v, unsigned t) {
        TCEIG_UNROLL(1)
        for (unsigned e = t; e < N * N; e += TG) {
            const unsigned i = e / N, j = e % N;
            if (i > j) v.C[e] = detail::conj(v.C[j * N + i]);
        }
    }

    // ---- vector HERK (FP32) ----
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
    template <class Load>
    TCCORE_HD static void herk_vector(void* lds, Load& load, unsigned samples, unsigned valid) {
        constexpr unsigned S = herk_chunk, R = herk_tile, NTv = herk_tiles_side, TPT = herk_tiles_per_thread;
        detail::per_thread<cf, TPT * R * R, problems * TG> acc;
        auto tile = [](unsigned q, unsigned& ti, unsigned& tj) {
            ti = 0;
            while (q >= NTv - ti) { q -= NTv - ti; ++ti; }
            tj = ti + q;
        };
        phase([&](unsigned p, unsigned t) {
            cf* a = acc(p * TG + t);
            TCEIG_UNROLL_ALL
            for (unsigned e = 0; e < TPT * R * R; ++e) a[e] = {0.0f, 0.0f};
        });
        TCEIG_UNROLL(1)
        for (unsigned w0 = 0; w0 < samples; w0 += S) {
            const unsigned s_n = samples - w0 < S ? samples - w0 : S;
            // Consecutive threads take consecutive samples (contiguous pixels).
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < s_n * N; e += TG) {
                    const unsigned s = e % s_n, i = e / s_n;
                    v.stage[s * N + i] = p < valid ? load(p, i, w0 + s) : cf{0.0f, 0.0f};
                }
            });
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                cf* a = acc(p * TG + t);
                TCEIG_UNROLL_ALL
                for (unsigned m = 0; m < TPT; ++m) {
                    const unsigned q = t + m * TG;
                    if (q >= herk_tiles) break;
                    unsigned ti, tj;
                    tile(q, ti, tj);
                    TCEIG_UNROLL(2)
                    for (unsigned s = 0; s < s_n; ++s) {
                        cf x[R], y[R];
                        TCEIG_UNROLL_ALL
                        for (unsigned r = 0; r < R; ++r) {
                            x[r] = v.stage[s * N + ti * R + r];
                            y[r] = v.stage[s * N + tj * R + r];
                        }
                        TCEIG_UNROLL_ALL
                        for (unsigned r = 0; r < R; ++r)
                            TCEIG_UNROLL_ALL
                            for (unsigned c = 0; c < R; ++c)
                                a[m * R * R + r * R + c] = a[m * R * R + r * R + c] + detail::mul_conj(x[r], y[c]);
                    }
                }
            });
        }
        const float inv = samples ? 1.0f / float(samples) : 0.0f;
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            cf* a = acc(p * TG + t);
            TCEIG_UNROLL_ALL
            for (unsigned m = 0; m < TPT; ++m) {
                const unsigned q = t + m * TG;
                if (q >= herk_tiles) break;
                unsigned ti, tj;
                tile(q, ti, tj);
                TCEIG_UNROLL_ALL
                for (unsigned r = 0; r < R; ++r)
                    TCEIG_UNROLL_ALL
                    for (unsigned c = 0; c < R; ++c) {
                        const unsigned i = ti * R + r, j = tj * R + c;
                        cf x = detail::scale(a[m * R * R + r * R + c], inv);
                        if (i == j) x.im = 0.0f;
                        if (i <= j) v.C[i * N + j] = x;
                    }
            }
        });
    }

    // ---- matrix-core HERK (split 16-bit operands, fp32 accumulate) ----
    // Rows (dates) are pre-scaled by exact powers of two from a max pass over
    // the window, so 16-bit operands stay in range; the scale is undone
    // exactly on output. Per 16-sample chunk, each wave accumulates its
    // upper-triangle 16x16 tiles: Re += Zr Zr^T + Zi Zi^T, Im += Zi Zr^T - Zr Zi^T.
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
    template <class Load>
    TCCORE_HD static void herk_mma(void* lds, Load& load, unsigned samples, unsigned valid) {
#if defined(TCEIG_NO_MATRIX)
        (void)lds; (void)load; (void)samples; (void)valid;
#else
        if constexpr (herk_matrix) {
            using In = typename htraits::in;
            using fmt = tccore::format<In>;
            namespace mm = tccore::mma;
            constexpr bool split = htraits::split;
            constexpr unsigned TPW = mma_tiles_per_wave, LD = mma_ld;
            constexpr bool host_mma = mm::lanes == 1;
            // 3 accumulators per tile: re, zi*zr^T, zr*zi^T.
            detail::per_thread<mm::acc_t, 3 * TPW, problems * TG> acc;
            auto tile = [](unsigned q, unsigned& ti, unsigned& tj) {
                ti = 0;
                while (q >= NT - ti) { q -= NT - ti; ++ti; }
                tj = ti + q;
            };
            auto arr = [&](view& v, unsigned which) {  // 0 Zr_hi, 1 Zi_hi, 2 Zr_lo, 3 Zi_lo
                return reinterpret_cast<In*>(v.free_base) + which * 16 * LD;
            };
            // Row max pass -> exponents.
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                for (unsigned i = t; i < Np; i += TG) v.rexp[i] = 0u;
            });
            phase([&](unsigned p, unsigned t) {
                if (p >= valid) return;
                view v = map(lds, p);
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < N * samples; e += TG) {
                    const unsigned i = e / samples, w = e % samples;
                    const cf z = load(p, i, w);
                    const float m = detail::abs_(z.re) > detail::abs_(z.im) ? detail::abs_(z.re) : detail::abs_(z.im);
                    detail::atomic_max_bits(&v.rexp[i], tccore::float_bits(m));
                }
            });
            phase([&](unsigned p, unsigned t) {
                view v = map(lds, p);
                for (unsigned i = t; i < Np; i += TG) {
                    int e = tccore::frexp_exponent(tccore::bits_float(v.rexp[i]));
                    v.rexp[i] = unsigned(e > 126 ? 126 : e);  // stored as int bits
                }
                if constexpr (!host_mma) {
                    mm::acc_t* a = acc(p * TG + t);
                    TCEIG_UNROLL_ALL
                    for (unsigned m = 0; m < 3 * TPW; ++m) detail::mmaw::zero(a[m]);
                } else if (t % wave == 0) {
                    mm::acc_t* a = acc(p * TG + t);
                    for (unsigned m = 0; m < 3 * TPW; ++m) detail::mmaw::zero(a[m]);
                }
            });
            TCEIG_UNROLL(1)
            for (unsigned w0 = 0; w0 < samples; w0 += 16) {
                // Stage 16 samples: scaled, split, [k][i] layout (row stride LD).
                phase([&](unsigned p, unsigned t) {
                    view v = map(lds, p);
                    TCEIG_UNROLL(1)
                    for (unsigned e = t; e < 16 * Np; e += TG) {
                        const unsigned s = e % 16, i = e / 16, w = w0 + s;
                        cf z = {0.0f, 0.0f};
                        if (p < valid && i < N && w < samples) z = load(p, i, w);
                        const float sc = tccore::exp2i(-int(v.rexp[i]));
                        const float xr = z.re * sc, xi = z.im * sc;
                        const In hr = fmt::round(xr), hi = fmt::round(xi);
                        arr(v, 0)[s * LD + i] = hr;
                        arr(v, 1)[s * LD + i] = hi;
                        if constexpr (split) {
                            arr(v, 2)[s * LD + i] = fmt::round(xr - fmt::widen(hr));
                            arr(v, 3)[s * LD + i] = fmt::round(xi - fmt::widen(hi));
                        }
                    }
                });
                phase([&](unsigned p, unsigned t) {
                    if (p >= valid) return;
                    if (host_mma && t % wave != 0) return;
                    view v = map(lds, p);
                    mm::acc_t* a = acc(p * TG + t);
                    const unsigned wv = t / wave;
                    TCEIG_UNROLL_ALL
                    for (unsigned m = 0; m < TPW; ++m) {
                        const unsigned q = wv + m * waves;
                        if (q >= mma_tiles) break;
                        unsigned ti, tj;
                        tile(q, ti, tj);
                        mm::a_col_t<In> arh, aih;
                        mm::b_t<In> brh, bih;
                        detail::mmaw::load_a_col(arh, arr(v, 0) + ti * 16, LD);
                        detail::mmaw::load_a_col(aih, arr(v, 1) + ti * 16, LD);
                        detail::mmaw::load_b(brh, arr(v, 0) + tj * 16, LD);
                        detail::mmaw::load_b(bih, arr(v, 1) + tj * 16, LD);
                        mm::acc_t& re = a[3 * m], &ip = a[3 * m + 1], &im = a[3 * m + 2];
                        if constexpr (split) {  // small terms first
                            mm::a_col_t<In> arl, ail;
                            mm::b_t<In> brl, bil;
                            detail::mmaw::load_a_col(arl, arr(v, 2) + ti * 16, LD);
                            detail::mmaw::load_a_col(ail, arr(v, 3) + ti * 16, LD);
                            detail::mmaw::load_b(brl, arr(v, 2) + tj * 16, LD);
                            detail::mmaw::load_b(bil, arr(v, 3) + tj * 16, LD);
                            detail::mmaw::mma(re, arl, brh); detail::mmaw::mma(re, arh, brl);
                            detail::mmaw::mma(re, ail, bih); detail::mmaw::mma(re, aih, bil);
                            detail::mmaw::mma(ip, ail, brh); detail::mmaw::mma(ip, aih, brl);
                            detail::mmaw::mma(im, arl, bih); detail::mmaw::mma(im, arh, bil);
                        }
                        detail::mmaw::mma(re, arh, brh); detail::mmaw::mma(re, aih, bih);
                        detail::mmaw::mma(ip, aih, brh);
                        detail::mmaw::mma(im, arh, bih);
                    }
                });
            }
            // Output: per round m, each wave stores one tile to its scratch slot,
            // then the group unscales it into C (upper triangle).
            const float inv = samples ? 1.0f / float(samples) : 0.0f;
            TCEIG_UNROLL_ALL  // static accumulator indices (no scratch)
            for (unsigned m = 0; m < TPW; ++m) {
                phase([&](unsigned p, unsigned t) {
                    if (host_mma && t % wave != 0) return;
                    view v = map(lds, p);
                    const unsigned wv = t / wave, q = wv + m * waves;
                    if (q >= mma_tiles) return;
                    mm::acc_t* a = acc(p * TG + t);
                    detail::mmaw::sub(a[3 * m + 1], a[3 * m + 2]);
                    float* slot = reinterpret_cast<float*>(v.free_base) + wv * 512;
                    detail::mmaw::store_rm(slot, a[3 * m]);
                    detail::mmaw::store_rm(slot + 256, a[3 * m + 1]);
                });
                phase([&](unsigned p, unsigned t) {
                    view v = map(lds, p);
                    const float* scr = reinterpret_cast<const float*>(v.free_base);
                    TCEIG_UNROLL(1)
                    for (unsigned e = t; e < waves * 256; e += TG) {
                        const unsigned wv = e / 256, r = (e % 256) / 16, c = e % 16, q = wv + m * waves;
                        if (q >= mma_tiles) continue;
                        unsigned ti, tj;
                        tile(q, ti, tj);
                        const unsigned i = ti * 16 + r, j = tj * 16 + c;
                        if (i >= N || j >= N || i > j) continue;
                        const float f = p < valid ? tccore::exp2i(int(v.rexp[i])) * tccore::exp2i(int(v.rexp[j])) * inv : 0.0f;
                        cf x = {scr[wv * 512 + r * 16 + c] * f, scr[wv * 512 + 256 + r * 16 + c] * f};
                        if (i == j) x.im = 0.0f;
                        v.C[i * N + j] = x;
                    }
                });
            }
        }
#endif
    }

    // ---- parallel Jacobi for the Ritz step ----
    struct jac_view {
        cf *h0, *h1, *u0, *u1, *ja, *jb;
        int *partner, *rot;
        float* fro;
    };
    TCCORE_HD static jac_view jmap(const view& v) {
        cf* c = reinterpret_cast<cf*>(v.jac);
        int* ip = reinterpret_cast<int*>(c + 4 * Bp * Bp + 2 * Bp);
        return {c, c + Bp * Bp, c + 2 * Bp * Bp, c + 3 * Bp * Bp, c + 4 * Bp * Bp, c + 4 * Bp * Bp + Bp,
                ip, ip + Bp, reinterpret_cast<float*>(ip + Bp + jac_rounds * jac_pairs)};
    }
    // Round-robin tournament: position k of round r.
    TCCORE_HD static unsigned tourney(unsigned k, unsigned r) { return k == 0 ? 0 : 1 + (k - 1 + r) % (Bp - 1); }

    // Eigen-decomposition of the Hermitian B x B matrix in H (upper triangle)
    // into U (columns) and lam (descending), with all B/2 disjoint rotations
    // of a round applied at once: H' = J^H H J, U' = U J, where column j of J
    // has entries ja[j] at row j and jb[j] at row partner[j].
    TCCORE_HD static void heev_parallel(void* lds) {
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            if (v.flag[0]) return;
            jac_view j = jmap(v);
            for (unsigned e = t; e < Bp * Bp; e += TG) {
                const unsigned r = e / Bp, c = e % Bp;
                cf x = {0.0f, 0.0f};
                if (r < B && c < B)
                    x = r < c ? v.H[r * B + c] : (r == c ? cf{v.H[r * B + r].re, 0.0f} : detail::conj(v.H[c * B + r]));
                j.h0[e] = x;
                j.u0[e] = {r == c ? 1.0f : 0.0f, 0.0f};
            }
            if (t == 0) {
                float f = 0.0f;
                for (unsigned e = 0; e < B * B; ++e) f += detail::norm2(v.H[e]) * ((e / B) == (e % B) ? 1.0f : 2.0f);
                *j.fro = f;
            }
        });
        unsigned cur = 0;
        TCEIG_UNROLL(1)
        for (unsigned sweep = 0; sweep < 12; ++sweep) {
            TCEIG_UNROLL(1)
            for (unsigned r = 0; r < jac_rounds; ++r) {
                // Rotation parameters, one lane per pair.
                phase([&](unsigned p, unsigned t) {
                    view v = map(lds, p);
                    if (v.flag[0] || t >= jac_pairs) return;
                    jac_view j = jmap(v);
                    const cf* h = cur ? j.h1 : j.h0;
                    unsigned a = tourney(t, r), b = tourney(Bp - 1 - t, r);
                    if (a > b) { const unsigned x = a; a = b; b = x; }
                    const cf hab = h[a * Bp + b];
                    const float b2 = detail::norm2(hab);
                    const bool rot = a < B && b < B && b2 > 1.44e-14f * *j.fro;
                    j.rot[r * jac_pairs + t] = rot ? 1 : 0;
                    if (!rot) {
                        j.ja[a] = {1.0f, 0.0f}; j.jb[a] = {0.0f, 0.0f}; j.partner[a] = int(a);
                        j.ja[b] = {1.0f, 0.0f}; j.jb[b] = {0.0f, 0.0f}; j.partner[b] = int(b);
                        return;
                    }
                    const float rb = detail::rsqrt_fast(b2);
                    const cf e = detail::scale(hab, rb);
                    const float tau = (h[b * Bp + b].re - h[a * Bp + a].re) * 0.5f * rb;
                    const float q2 = 1.0f + tau * tau;
                    const float tt = (tau >= 0.0f ? 1.0f : -1.0f) * detail::rcp_fast(detail::abs_(tau) + q2 * detail::rsqrt_fast(q2));
                    const float c = detail::rsqrt_fast(1.0f + tt * tt), sn = tt * c;
                    // Column a: J_aa = c, J_ba = -s conj(e); column b: J_ab = s, J_bb = c conj(e).
                    j.ja[a] = {c, 0.0f};
                    j.jb[a] = detail::scale(detail::conj(e), -sn);
                    j.partner[a] = int(b);
                    j.ja[b] = detail::scale(detail::conj(e), c);
                    j.jb[b] = {sn, 0.0f};
                    j.partner[b] = int(a);
                });
                // Apply: every lane updates one element of H and U.
                phase([&](unsigned p, unsigned t) {
                    view v = map(lds, p);
                    if (v.flag[0]) return;
                    jac_view j = jmap(v);
                    const cf* h = cur ? j.h1 : j.h0;
                    const cf* u = cur ? j.u1 : j.u0;
                    cf* hn = cur ? j.h0 : j.h1;
                    cf* un = cur ? j.u0 : j.u1;
                    for (unsigned e = t; e < Bp * Bp; e += TG) {
                        const unsigned ri = e / Bp, cj = e % Bp;
                        const unsigned pi = unsigned(j.partner[ri]), pj = unsigned(j.partner[cj]);
                        const cf ai = j.ja[ri], bi = j.jb[ri], aj = j.ja[cj], bj = j.jb[cj];
                        // (H J)_{x, cj} for x = ri and x = pi.
                        const cf xr = h[ri * Bp + cj] * aj + h[ri * Bp + pj] * bj;
                        const cf xp = h[pi * Bp + cj] * aj + h[pi * Bp + pj] * bj;
                        cf y = detail::cmul_conj(ai, xr) + detail::cmul_conj(bi, xp);
                        if (ri == cj) y.im = 0.0f;
                        else if (pi == cj && pi != ri) y = {0.0f, 0.0f};  // the rotated pair itself
                        hn[e] = y;
                        un[e] = u[ri * Bp + cj] * aj + u[ri * Bp + pj] * bj;
                    }
                });
                cur ^= 1u;
            }
            bool any = false;
            for (unsigned p = 0; p < problems; ++p) {
                view v = map(lds, p);
                if (v.flag[0]) continue;
                jac_view j = jmap(v);
                for (unsigned k = 0; k < jac_rounds * jac_pairs; ++k) any = any || j.rot[k] != 0;
            }
            if (!any) break;
        }
        // Eigenvalues (diagonal) sorted descending by rank; columns of U follow.
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            if (v.flag[0]) return;
            jac_view j = jmap(v);
            const cf* h = cur ? j.h1 : j.h0;
            const cf* u = cur ? j.u1 : j.u0;
            for (unsigned e = t; e < B * B; e += TG) {
                const unsigned i = e / B, k = e % B;
                const float li = h[i * Bp + i].re;
                unsigned rank = 0;
                for (unsigned q = 0; q < B; ++q) {
                    const float lq = h[q * Bp + q].re;
                    rank += (lq > li || (lq == li && q < i)) ? 1u : 0u;
                }
                v.U[k * B + rank] = u[k * Bp + i];
                if (k == 0) v.lam[rank] = li;
            }
        });
    }

    // out[a][b] = X_a^H Y_b for a <= b (N x B column blocks, row-major).
    TCCORE_HD static void pair_products_body(unsigned t, const cf* X, const cf* Y, cf* out) {
        TCEIG_UNROLL(1)
        for (unsigned e = t; e < B * B; e += TG) {
            const unsigned a = e / B, b = e % B;
            if (a > b) continue;
            cf acc = {0.0f, 0.0f};
            TCEIG_UNROLL(8)
            for (unsigned j = 0; j < N; ++j) acc = acc + detail::cmul_conj(X[j * B + a], Y[j * B + b]);
            out[e] = acc;
        }
    }
    template <class SX, class SY>
    TCCORE_HD static void pair_products(void* lds, SX sx, SY sy) {
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            if (v.flag[0]) return;
            pair_products_body(t, sx(v), sy(v), v.H);
        });
    }
    template <class SX>
    TCCORE_HD static void gram(void* lds, SX sx) { pair_products(lds, sx, sx); }

    // One CholQR pass given the Gram matrix of `in` in H: out = in diag(s) Rinv.
    // Dead (collapsed) columns are refilled when `refill`, else zeroed.
    template <class SI, class SO>
    TCCORE_HD static void cholqr_apply(void* lds, SI si, SO so, unsigned salt, bool refill) {
        TCEIG_MARK_INIT;
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            if (t == 0 && !v.flag[0]) detail::cholesky_rinv<B, register_jacobi>(v.H, v.U, v.cs, v.dead);
        });
        TCEIG_MARK(10);
        phase([&](unsigned p, unsigned t) {
            view v = map(lds, p);
            if (v.flag[0]) return;
            const cf* in = si(v);
            cf* out = so(v);
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * B; e += TG) {
                const unsigned i = e / B, b = e % B;
                if (v.dead[b] != 0.0f) {
                    out[e] = refill ? detail::pseudo_random(i, b, salt) : cf{0.0f, 0.0f};
                    continue;
                }
                cf acc = {0.0f, 0.0f};
                TCEIG_UNROLL(4)
                for (unsigned c = 0; c <= b; ++c) acc = acc + detail::scale(in[i * B + c], v.cs[c]) * v.U[c * B + b];
                out[e] = acc;
            }
        });
    }

    // CholQR2 with column pre-scaling: Y (Gram already in H) -> W -> V.
    TCCORE_HD static void orthonormalize(void* lds, unsigned salt) {
        cholqr_apply(lds, sel_Y{}, sel_W{}, salt, true);
        gram(lds, sel_W{});
        cholqr_apply(lds, sel_W{}, sel_V{}, salt, false);
    }
};

}  // namespace tceig
