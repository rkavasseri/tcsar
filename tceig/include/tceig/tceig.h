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
constexpr unsigned kRegB = 4;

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
template <unsigned B>
TCCORE_HD inline void small_heev(const cf* H, cf* U, float* lam) {
    if constexpr (B <= kRegB) {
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
template <unsigned B>
TCCORE_HD inline void cholesky_rinv(const cf* G, cf* Rinv, float* scale_out, float* dead_out) {
    if constexpr (B <= kRegB) {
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
            scale_out[i] = d > 0.0f ? 1.0f / sqrt_(d) : 0.0f;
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
            const float rjj = dead ? 0.0f : sqrt_(d);
            r[j * B + j] = {rjj, 0.0f};
            for (unsigned c = j + 1; c < B; ++c) {
                cf x = r[j * B + c];
                for (unsigned k = 0; k < j; ++k) x = x - cmul_conj(r[k * B + j], r[k * B + c]);
                r[j * B + c] = dead ? cf{0.0f, 0.0f} : scale(x, 1.0f / rjj);
            }
            for (unsigned k = 0; k < j; ++k) r[k * B + j] = dead ? cf{0.0f, 0.0f} : r[k * B + j];
        }
        TCEIG_UNROLL(1)
        for (unsigned j = 0; j < B; ++j) {
            for (unsigned i = 0; i < B; ++i) Rinv[i * B + j] = {0.0f, 0.0f};
            if (dead_out[j] != 0.0f) continue;
            Rinv[j * B + j] = {1.0f / r[j * B + j].re, 0.0f};
            for (unsigned ii = j; ii-- > 0;) {
                if (dead_out[ii] != 0.0f) continue;
                cf x = {0.0f, 0.0f};
                for (unsigned k = ii + 1; k <= j; ++k) x = x + r[ii * B + k] * Rinv[k * B + j];
                Rinv[ii * B + j] = scale(x, -1.0f / r[ii * B + ii].re);
            }
        }
    }
}

}  // namespace detail

struct result {
    unsigned iterations;
    bool converged;
};

template <class... Opts>
struct Block {
    static constexpr unsigned size = detail::find<size_tag, void, Opts...>::type::value;
    static constexpr unsigned vectors = detail::find<vectors_tag, Vectors<1>, Opts...>::type::value;
    static constexpr unsigned oversample = detail::find<over_tag, Oversample<3>, Opts...>::type::value;
    static constexpr unsigned basis = vectors + oversample < size ? vectors + oversample : size;
    static constexpr unsigned block_threads =
        detail::find<threads_tag, Threads<(size * basis >= 256 ? 256 : (size * basis >= 128 ? 128 : 64))>,
                     Opts...>::type::value;
    static constexpr unsigned herk_chunk = detail::find<chunk_tag, HerkChunk<(size <= 32 ? 32 : 8)>, Opts...>::type::value;
    static constexpr unsigned ritz_every = detail::find<ritz_tag, RitzEvery<2>, Opts...>::type::value;
    using precision = typename detail::find<prec_tag, Prec<FP32>, Opts...>::type::type;
    using value_type = cf;
    static_assert(ritz_every >= 1, "RitzEvery must be >= 1");

    static_assert(size >= 2 && size <= 64, "E1 supports 2 <= N <= 64 (LDS-resident FP32 matrix)");
    static_assert(vectors >= 1 && vectors <= size, "need 1 <= K <= N");
    static_assert(basis <= 16, "basis (K + oversample) must be <= 16");
    static_assert(std::is_same<precision, FP32>::value, "E1 implements FP32 only");

    // ---- LDS layout (complex elements) --------------------------------------
    static constexpr unsigned N = size, B = basis, K = vectors;
    static constexpr unsigned off_C = 0;
    static constexpr unsigned off_V = off_C + N * N;
    static constexpr unsigned off_W = off_V + N * B;
    static constexpr unsigned off_Y = off_W + N * B;
    static constexpr unsigned off_Z = off_Y + N * B;
    static constexpr unsigned off_H = off_Z + N * B;
    static constexpr unsigned off_U = off_H + B * B;          // U (+ B*B scratch for large-B fallback)
    static constexpr unsigned off_stage = off_U + 2 * B * B;
    static constexpr unsigned off_real = off_stage + herk_chunk * N;  // float region
    // float region: lam[B], sc[N] (row scales), cs[B] (column scales),
    // dead[B], res[N*K] (residual partials); ints: flags[4]
    static constexpr unsigned off_lam = 0, off_sc = B, off_cs = off_sc + N, off_dead = off_cs + B,
                              off_res = off_dead + B, n_real = off_res + N * K;
    static constexpr unsigned lds_bytes = off_real * sizeof(cf) + n_real * sizeof(float) + 4 * sizeof(int);

    // HERK register tiling: each thread owns R x R tiles of the upper triangle.
    static constexpr unsigned herk_tile = N % 4 == 0 ? 4 : (N % 2 == 0 ? 2 : 1);
    static constexpr unsigned herk_tiles_side = N / herk_tile;
    static constexpr unsigned herk_tiles = herk_tiles_side * (herk_tiles_side + 1) / 2;
    static constexpr unsigned herk_tiles_per_thread = (herk_tiles + block_threads - 1) / block_threads;

    struct view {
        cf *C, *V, *W, *Y, *Z, *H, *U, *stage;
        float *lam, *sc, *cs, *dead, *res;
        int* flag;  // [0] converged, [1] iterations
    };
    TCCORE_HD static view map(void* lds) {
        cf* c = static_cast<cf*>(lds);
        float* r = reinterpret_cast<float*>(c + off_real);
        return {c + off_C, c + off_V, c + off_W, c + off_Y, c + off_Z, c + off_H, c + off_U, c + off_stage,
                r + off_lam, r + off_sc, r + off_cs, r + off_dead, r + off_res,
                reinterpret_cast<int*>(r + n_real)};
    }

    // Default stopping rule: ||C v_k - lambda_k v_k|| <= tol * lambda_1 for all k < K.
    static constexpr float default_tol = 16.0f * 5.9604645e-8f * (N <= 16 ? 4.0f : N <= 36 ? 6.0f : 8.0f);

    // ---- covariance ------------------------------------------------------------
    // C = (1/samples) sum_w z_w z_w^H with z_w[i] = load(i, w).
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
    template <class Load>
    TCCORE_HD static void herk(void* lds, Load&& load, unsigned samples) {
        view v = map(lds);
        constexpr unsigned S = herk_chunk, T = block_threads, R = herk_tile, NT = herk_tiles_side;
        constexpr unsigned TPT = herk_tiles_per_thread;
        detail::per_thread<cf, TPT * R * R, T> acc;
        TCEIG_MARK_INIT;
        // tile index -> (ti, tj), ti <= tj
        auto tile = [](unsigned q, unsigned& ti, unsigned& tj) {
            ti = 0;
            while (q >= NT - ti) { q -= NT - ti; ++ti; }
            tj = ti + q;
        };
        detail::phase<T>([&](unsigned t) {
            cf* a = acc(t);
            TCEIG_UNROLL_ALL
            for (unsigned e = 0; e < TPT * R * R; ++e) a[e] = {0.0f, 0.0f};
        });
        TCEIG_UNROLL(1)
        for (unsigned w0 = 0; w0 < samples; w0 += S) {
            const unsigned s_n = samples - w0 < S ? samples - w0 : S;
            // Consecutive threads take consecutive samples (contiguous pixels
            // of a window row) for coalesced global loads.
            detail::phase<T>([&](unsigned t) {
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < s_n * N; e += T) {
                    const unsigned s = e % s_n, i = e / s_n;
                    v.stage[s * N + i] = load(i, w0 + s);
                }
            });
            detail::phase<T>([&](unsigned t) {
                cf* a = acc(t);
                TCEIG_UNROLL_ALL
                for (unsigned m = 0; m < TPT; ++m) {
                    const unsigned q = t + m * T;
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
        TCEIG_MARK(8);
        const float inv = samples ? 1.0f / float(samples) : 0.0f;
        detail::phase<T>([&](unsigned t) {
            cf* a = acc(t);
            TCEIG_UNROLL_ALL
            for (unsigned m = 0; m < TPT; ++m) {
                const unsigned q = t + m * T;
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
        mirror(v);
        TCEIG_MARK(9);
    }

    // Load an explicit Hermitian matrix (row-major, leading dimension ld);
    // only the upper triangle is read.
    TCCORE_HD static void load_matrix(void* lds, const cf* A, unsigned ld) {
        view v = map(lds);
        detail::phase<block_threads>([&](unsigned t) {
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * N; e += block_threads) {
                const unsigned i = e / N, j = e % N;
                if (i <= j) { cf c = A[i * ld + j]; if (i == j) c.im = 0.0f; v.C[e] = c; }
            }
        });
        mirror(v);
    }

    // Gamma_ij = C_ij / sqrt(C_ii C_jj); zero-power rows become zero.
    TCCORE_HD static void normalize_coherence(void* lds) {
        view v = map(lds);
        detail::phase<block_threads>([&](unsigned t) {
            for (unsigned i = t; i < N; i += block_threads) {
                const float d = v.C[i * N + i].re;
                v.sc[i] = d > 0.0f ? 1.0f / detail::sqrt_(d) : 0.0f;
            }
        });
        detail::phase<block_threads>([&](unsigned t) {
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * N; e += block_threads) {
                const unsigned i = e / N, j = e % N;
                v.C[e] = detail::scale(v.C[e], v.sc[i] * v.sc[j]);
                if (i == j) v.C[e].im = 0.0f;
            }
        });
    }

    // ---- eigensolver -----------------------------------------------------------
    // Per iteration (10 barriers):
    //   W = C V | H = V^H W | Ritz: eig(H) | Y = W U, Z = V U, residual partials
    //   | G = Y^H Y + convergence test | CholQR2: Y -> W -> V
    TCCORE_HD static result solve(void* lds, unsigned max_iter = 200, float tol = default_tol) {
        view v = map(lds);
        constexpr unsigned T = block_threads;
        TCEIG_MARK_INIT;
        detail::phase<T>([&](unsigned t) {
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * B; e += T) v.Y[e] = detail::pseudo_random(e / B, e % B, 0);
            if (t == 0) { v.flag[0] = 0; v.flag[1] = 0; }
        });
        gram(v, v.Y);
        orthonormalize(v, 1);  // Y (Gram in H) -> V
        TCEIG_MARK(0);
        unsigned it = 0;
        for (;;) {
            // W = C V. C is Hermitian, so read column i (conj) for unit-stride LDS access.
            detail::phase<T>([&](unsigned t) {
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < N * B; e += T) {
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
                gram(v, v.W);
                cholqr_apply(v, v.W, v.Y, it, true);
                gram(v, v.Y);
                cholqr_apply(v, v.Y, v.V, it, false);
                TCEIG_MARK(7);
                continue;
            }
            // H = V^H W (upper triangle; small_heev mirrors it).
            pair_products(v.V, v.W, v.H);
            TCEIG_MARK(2);
            detail::phase<T>([&](unsigned t) {
                if (t == 0) detail::small_heev<B>(v.H, v.U, v.lam);
            });
            TCEIG_MARK(3);
            // Y = W U (next basis), Z = V U (Ritz vectors), residual partials
            // |Y_ik - lam_k Z_ik|^2 for the K wanted pairs.
            detail::phase<T>([&](unsigned t) {
                TCEIG_UNROLL(1)
                for (unsigned e = t; e < N * B; e += T) {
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
            // G = Y^H Y for the next CholQR; the last thread also decides convergence.
            detail::phase<T>([&](unsigned t) {
                pair_products_body(t, v.Y, v.Y, v.H);
                if (t == T - 1) {
                    const float sc = detail::abs_(v.lam[0]) > 0.0f ? detail::abs_(v.lam[0]) : 1.0f;
                    const float lim = tol * sc * tol * sc;
                    bool ok = true;
                    for (unsigned k = 0; k < K; ++k) {
                        float r = 0.0f;
                        TCEIG_UNROLL(4)
                        for (unsigned i = 0; i < N; ++i) r += v.res[i * K + k];
                        ok = ok && r <= lim;
                    }
                    v.flag[0] = ok ? 1 : 0;
                    v.flag[1] = int(it);
                }
            });
            TCEIG_MARK(5);
            if (v.flag[0] || it >= max_iter) break;
            orthonormalize(v, it + 1);  // Y (Gram in H) -> V
            TCEIG_MARK(6);
        }
        // Final Ritz vectors (orthonormal: V orthonormal, U unitary).
        detail::phase<T>([&](unsigned t) {
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * B; e += T) v.V[e] = v.Z[e];
        });
        return {unsigned(v.flag[1]), v.flag[0] != 0};
    }

    // ---- results ---------------------------------------------------------------
    TCCORE_HD static float eigenvalue(const void* lds, unsigned k) { return map(const_cast<void*>(lds)).lam[k]; }
    TCCORE_HD static cf eigenvector(const void* lds, unsigned k, unsigned i) {
        return map(const_cast<void*>(lds)).V[i * B + k];
    }
    TCCORE_HD static cf matrix(const void* lds, unsigned i, unsigned j) {
        return map(const_cast<void*>(lds)).C[i * N + j];
    }

    // out[k * N + i] = v_k[i], phase-normalized so that v_k[0] is real >= 0.
    TCCORE_HD static void store_vectors(const void* lds, cf* out) {
        view v = map(const_cast<void*>(lds));
        detail::phase<block_threads>([&](unsigned t) {
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * K; e += block_threads) {
                const unsigned k = e / N, i = e % N;
                out[e] = detail::cmul_conj(ref_phase(v, k), v.V[i * B + k]);
            }
        });
    }

    // Phase linking output: unit phasors exp(j phi_i) of the leading vector,
    // referenced to date 0 (phi_0 = 0).
    TCCORE_HD static void store_phases(const void* lds, cf* out) {
        view v = map(const_cast<void*>(lds));
        detail::phase<block_threads>([&](unsigned t) {
            for (unsigned i = t; i < N; i += block_threads) {
                const cf z = detail::cmul_conj(ref_phase(v, 0), v.V[i * B]);
                const float m = detail::sqrt_(detail::norm2(z));
                out[i] = m > 0.0f ? detail::scale(z, 1.0f / m) : cf{1.0f, 0.0f};
            }
        });
    }

  private:
    TCCORE_HD static cf ref_phase(const view& v, unsigned k) {
        const cf r = v.V[k];
        const float m = detail::sqrt_(detail::norm2(r));
        return m > 0.0f ? detail::scale(r, 1.0f / m) : cf{1.0f, 0.0f};
    }

    TCCORE_HD static void mirror(view& v) {
        detail::phase<block_threads>([&](unsigned t) {
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * N; e += block_threads) {
                const unsigned i = e / N, j = e % N;
                if (i > j) v.C[e] = detail::conj(v.C[j * N + i]);
            }
        });
    }

    // out[a][b] = X_a^H Y_b for a <= b (N x B column blocks, row-major).
    TCCORE_HD static void pair_products_body(unsigned t, const cf* X, const cf* Y, cf* out) {
        TCEIG_UNROLL(1)
        for (unsigned e = t; e < B * B; e += block_threads) {
            const unsigned a = e / B, b = e % B;
            if (a > b) continue;
            cf acc = {0.0f, 0.0f};
            TCEIG_UNROLL(8)
            for (unsigned j = 0; j < N; ++j) acc = acc + detail::cmul_conj(X[j * B + a], Y[j * B + b]);
            out[e] = acc;
        }
    }
    TCCORE_HD static void pair_products(const cf* X, const cf* Y, cf* out) {
        detail::phase<block_threads>([&](unsigned t) { pair_products_body(t, X, Y, out); });
    }
    TCCORE_HD static void gram(view& v, const cf* X) { pair_products(X, X, v.H); }

    // One CholQR pass given the Gram matrix of `in` in H: out = in diag(s) Rinv.
    // Dead (collapsed) columns are refilled with fresh pseudo-random vectors
    // when `refill`, else zeroed.
    TCCORE_HD static void cholqr_apply(view& v, const cf* in, cf* out, unsigned salt, bool refill) {
        TCEIG_MARK_INIT;
        detail::phase<block_threads>([&](unsigned t) {
            if (t == 0) detail::cholesky_rinv<B>(v.H, v.U, v.cs, v.dead);
        });
        TCEIG_MARK(10);
        detail::phase<block_threads>([&](unsigned t) {
            TCEIG_UNROLL(1)
            for (unsigned e = t; e < N * B; e += block_threads) {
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

    // CholQR2 with column pre-scaling: Y (Gram already in H) -> W -> V. A
    // column that collapses (rank-deficient C, or B > rank) is refilled in
    // the first pass and orthogonalized in the second.
    TCCORE_HD static void orthonormalize(view& v, unsigned salt) {
        cholqr_apply(v, v.Y, v.W, salt, true);
        gram(v, v.W);
        cholqr_apply(v, v.W, v.V, salt, false);
    }
};

}  // namespace tceig
