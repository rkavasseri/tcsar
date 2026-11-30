// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Rajesh Kavasseri
// tceig benchmark: fused phase linking (one kernel: window covariance ->
// coherence -> leading eigenvector -> phasors) vs the vendor pipeline a user
// builds today from hipBLAS + hipSOLVER (AMD) or cuBLAS + cuSOLVER (NVIDIA):
//   gather windows -> CgemmStridedBatched (Z Z^H / W) -> normalize ->
//   CheevjBatched (full EVD) -> extract leading vector phasors
// With -DTCEIG_BENCH_ROCSOLVER (AMD, -lrocsolver -lrocblas) also times a
// partial-spectrum vendor baseline: rocSOLVER cheevx for the leading pair only.
// With -DTCEIG_BENCH_MAGMA (-lmagma; MAGMA >= 2.10) also times MAGMA's batched
// shared-memory Hermitian Jacobi (magma_cheevj_batched_strided_small_sm, library
// defaults) after the same formation.
// Fused variants: defaults (register Jacobi, 4x4 HERK tiles, AMD register
// cap), FP16x3 matrix-core HERK, uncapped (AMD), and the low-register
// alternatives (LDS Jacobi + 2x2 tiles, parallel Jacobi).
// Synthetic stack: each pixel draws N dates from an exponential-decorrelation
// coherence model with random phases. Median of 11 runs per pipeline.
// cuSOLVER's syevjBatched only supports n <= 32; larger N report fused only on NVIDIA.
//   AMD:    hipcc -std=c++17 -O3 --offload-arch=gfx942 -I... bench_phase_link.cu -lhipblas -lhipsolver
//   NVIDIA: nvcc  -std=c++17 -O3 -arch=native        -I... bench_phase_link.cu -lcublas -lcusolver
//   ./bench [--small]
#include <tceig/kernels.h>

#if defined(TCCORE_BACKEND_HIP)
#define HIPBLAS_V2 1
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#if defined(TCEIG_BENCH_ROCSOLVER)
// Partial-spectrum baseline: rocSOLVER heevx (eigenpairs selected by index),
// strided batched. Built only when the rocSOLVER headers/libraries link.
#include <rocsolver/rocsolver.h>
#endif
#if defined(TCEIG_BENCH_MAGMA)
#include <magma_v2.h>
#define MAGMA_QUEUE_FROM(dev, bl, q) magma_queue_create_from_hip(dev, nullptr, bl, nullptr, q)
#endif
#define RT(x) hip##x
using vcomplex = hipFloatComplex;
#define BL_HANDLE hipblasHandle_t
#define BL_CREATE hipblasCreate
#define BL_OK HIPBLAS_STATUS_SUCCESS
#define BL_GEMM_SB(h, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, bt) \
    hipblasCgemmStridedBatched(h, HIPBLAS_OP_N, HIPBLAS_OP_C, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, bt)
#define SV_HANDLE hipsolverHandle_t
#define SV_CREATE hipsolverDnCreate
#define SV_OK HIPSOLVER_STATUS_SUCCESS
#define SV_INFO hipsolverSyevjInfo_t
#define SV_CREATE_INFO hipsolverDnCreateSyevjInfo
#define SV_BUFSIZE hipsolverDnCheevjBatched_bufferSize
#define SV_HEEVJ hipsolverDnCheevjBatched
#define SV_VECTOR HIPSOLVER_EIG_MODE_VECTOR
#define SV_LOWER HIPSOLVER_FILL_MODE_LOWER
#define VENDOR "hipblas+hipsolver(heevjBatched)"
#define VENDOR_MAX_N 1024u
#else
#include <cublas_v2.h>
#include <cusolverDn.h>
#if defined(TCEIG_BENCH_MAGMA)
#include <magma_v2.h>
#define MAGMA_QUEUE_FROM(dev, bl, q) magma_queue_create_from_cuda(dev, nullptr, bl, nullptr, q)
#endif
#define RT(x) cuda##x
using vcomplex = cuComplex;
#define BL_HANDLE cublasHandle_t
#define BL_CREATE cublasCreate
#define BL_OK CUBLAS_STATUS_SUCCESS
#define BL_GEMM_SB(h, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, bt) \
    cublasCgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_C, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, bt)
#define SV_HANDLE cusolverDnHandle_t
#define SV_CREATE cusolverDnCreate
#define SV_OK CUSOLVER_STATUS_SUCCESS
#define SV_INFO syevjInfo_t
#define SV_CREATE_INFO cusolverDnCreateSyevjInfo
#define SV_BUFSIZE cusolverDnCheevjBatched_bufferSize
#define SV_HEEVJ cusolverDnCheevjBatched
#define SV_VECTOR CUSOLVER_EIG_MODE_VECTOR
#define SV_LOWER CUBLAS_FILL_MODE_LOWER
#define VENDOR "cublas+cusolver(heevjBatched)"
#define VENDOR_MAX_N 32u
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using cf = tceig::cf;
#define CK(x) do { auto e_ = (x); if (e_ != RT(Success)) { std::printf("runtime error %s @%d\n", RT(GetErrorString)(e_), __LINE__); std::exit(2); } } while (0)
#define BK(x) do { auto e_ = (x); if (e_ != BL_OK) { std::printf("blas error %d @%d\n", int(e_), __LINE__); std::exit(2); } } while (0)
#define SK(x) do { auto e_ = (x); if (e_ != SV_OK) { std::printf("solver error %d @%d\n", int(e_), __LINE__); std::exit(2); } } while (0)

template <class F>
double median_ms(F&& f, int reps = 11) {
    RT(Event_t) a, b;
    CK(RT(EventCreate)(&a));
    CK(RT(EventCreate)(&b));
    f();
    std::vector<float> t;
    for (int i = 0; i < reps; ++i) {
        CK(RT(EventRecord)(a, 0));
        f();
        CK(RT(EventRecord)(b, 0));
        CK(RT(EventSynchronize)(b));
        float ms;
        CK(RT(EventElapsedTime)(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// ---- vendor-pipeline helper kernels ------------------------------------------
// Z[p][w][i] (column-major N x W per pixel) from the clamped window.
__global__ void gather_windows(const cf* stack, tceig::image img, unsigned n, unsigned wr, unsigned wc,
                               std::size_t first, std::size_t count, cf* Z) {
    const unsigned W = wr * wc;
    const std::size_t e = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= count * W * n) return;
    const std::size_t p = e / (std::size_t(W) * n);
    const unsigned w = unsigned(e / n % W), i = unsigned(e % n);
    const std::size_t pix = first + p;
    const unsigned r = unsigned(pix / img.cols), c = unsigned(pix % img.cols);
    const unsigned r0 = r < wr / 2 ? 0 : (r - wr / 2 + wr > img.rows ? img.rows - wr : r - wr / 2);
    const unsigned c0 = c < wc / 2 ? 0 : (c - wc / 2 + wc > img.cols ? img.cols - wc : c - wc / 2);
    Z[e] = stack[i * img.date_stride + std::size_t(r0 + w / wc) * img.cols + c0 + w % wc];
}
// Column-major covariance R per pixel -> coherence C (out of place: in place
// would race on the diagonal across blocks).
__global__ void normalize(const cf* R, cf* C, unsigned n, std::size_t count) {
    const std::size_t e = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= count * n * n) return;
    const std::size_t p = e / (std::size_t(n) * n);
    const unsigned k = unsigned(e % (std::size_t(n) * n)), i = k % n, j = k / n;
    const cf* M = R + p * n * n;
    const float s = rsqrtf(M[i * (n + 1)].re * M[j * (n + 1)].re);
    C[e] = {R[e].re * s, R[e].im * s};
}
// Leading eigenvector = last column (eigenvalues ascending) -> date-0 referenced phasors.
// Phasors of one stored eigenvector per problem: v = V + p * vstride.
__global__ void extract_vec(const cf* V, unsigned n, std::size_t count, std::size_t vstride, cf* out) {
    const std::size_t e = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= count * n) return;
    const std::size_t p = e / n;
    const unsigned i = unsigned(e % n);
    const cf* v = V + p * vstride;
    const cf r = v[0], x = v[i];
    const cf z = {r.re * x.re + r.im * x.im, r.re * x.im - r.im * x.re};
    const float m = sqrtf(z.re * z.re + z.im * z.im);
    out[e] = m > 0 ? cf{z.re / m, z.im / m} : cf{1, 0};
}
// Phasors of the eigenvector with the largest eigenvalue (any eigenvalue order).
__global__ void extract_argmax(const cf* V, const float* lam, unsigned n, std::size_t count, cf* out) {
    const std::size_t e = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= count * n) return;
    const std::size_t p = e / n;
    const unsigned i = unsigned(e % n);
    unsigned k = 0;
    for (unsigned j = 1; j < n; ++j)
        if (lam[p * n + j] > lam[p * n + k]) k = j;
    const cf* v = V + p * n * n + std::size_t(k) * n;
    const cf r = v[0], x = v[i];
    const cf z = {r.re * x.re + r.im * x.im, r.re * x.im - r.im * x.re};
    const float m = sqrtf(z.re * z.re + z.im * z.im);
    out[e] = m > 0 ? cf{z.re / m, z.im / m} : cf{1, 0};
}
__global__ void extract(const cf* V, unsigned n, std::size_t count, cf* out) {
    const std::size_t e = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= count * n) return;
    const std::size_t p = e / n;
    const unsigned i = unsigned(e % n);
    const cf* v = V + p * n * n + std::size_t(n - 1) * n;
    const cf r = v[0], x = v[i];
    const cf z = {r.re * x.re + r.im * x.im, r.re * x.im - r.im * x.re};
    const float m = sqrtf(z.re * z.re + z.im * z.im);
    out[e] = m > 0 ? cf{z.re / m, z.im / m} : cf{1, 0};
}

static unsigned blocks(std::size_t n, unsigned t = 256) { return unsigned((n + t - 1) / t); }

// Synthetic stack[date][row][col]; every pixel iid from Sigma (one model per image).
static std::vector<cf> make_stack(unsigned n, std::size_t pixels, double g0, double ginf, double tau) {
    std::mt19937_64 rng(1234 + n);
    std::uniform_real_distribution<double> u(-M_PI, M_PI);
    std::normal_distribution<double> g;
    std::vector<double> phi(n);
    for (unsigned i = 0; i < n; ++i) phi[i] = i ? u(rng) : 0;
    std::vector<std::complex<double>> S(n * n), L(n * n);
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j) {
            const double d = std::fabs(double(i) - double(j));
            const double gam = i == j ? 1 : (g0 - ginf) * std::exp(-d / tau) + ginf;
            S[i * n + j] = std::polar(gam, phi[i] - phi[j]);
        }
    for (unsigned j = 0; j < n; ++j) {
        double d = S[j * n + j].real();
        for (unsigned k = 0; k < j; ++k) d -= std::norm(L[j * n + k]);
        L[j * n + j] = std::sqrt(std::max(d, 1e-12));
        for (unsigned i = j + 1; i < n; ++i) {
            std::complex<double> t = S[i * n + j];
            for (unsigned k = 0; k < j; ++k) t -= L[i * n + k] * std::conj(L[j * n + k]);
            L[i * n + j] = t / L[j * n + j].real();
        }
    }
    std::vector<cf> st(std::size_t(n) * pixels);
    std::vector<std::complex<double>> gv(n);
    for (std::size_t p = 0; p < pixels; ++p) {
        for (auto& x : gv) x = {g(rng) * M_SQRT1_2, g(rng) * M_SQRT1_2};
        for (unsigned i = 0; i < n; ++i) {
            std::complex<double> t = 0;
            for (unsigned j = 0; j <= i; ++j) t += L[i * n + j] * gv[j];
            st[i * pixels + p] = {float(t.real()), float(t.imag())};
        }
    }
    return st;
}

struct fused_result {
    const char* name;
    unsigned problems, threads, lds;
    double ms, it_mean;
    int it_max, nonconv;
    std::vector<cf> phases;
};

template <class E>
static fused_result time_fused(const char* name, const cf* dstack, tceig::image img, unsigned wr, unsigned wc,
                               std::size_t P, cf* dph, float* dlam, int* dit) {
    CK(tceig::configure<E>());
    const unsigned nb = unsigned(tceig::blocks_for<E>(P));
    fused_result r{name, E::problems, E::block_threads, E::lds_bytes, 0, 0, 0, 0, {}};
    r.ms = median_ms([&] {
        tceig::phase_link_kernel<E><<<nb, E::block_threads, E::lds_bytes>>>(dstack, img, wr, wc, 1, 0, P, dph, dlam, dit);
    });
    CK(RT(GetLastError)());
    std::vector<int> it(P);
    CK(RT(Memcpy)(it.data(), dit, P * sizeof(int), RT(MemcpyDeviceToHost)));
    for (int x : it) { r.it_mean += std::abs(x); r.it_max = std::max(r.it_max, std::abs(x)); r.nonconv += x <= 0; }
    r.it_mean /= double(P);
    r.phases.resize(P * E::size);
    CK(RT(Memcpy)(r.phases.data(), dph, r.phases.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
    return r;
}

// p50 / p99 over pixels of the max phase difference (radians) between two phasor sets.
static void phase_diff(const std::vector<cf>& a, const std::vector<cf>& b, unsigned n, double& p50, double& p99) {
    const std::size_t P = a.size() / n;
    std::vector<double> d(P);
    for (std::size_t p = 0; p < P; ++p) {
        double m = 0;
        for (unsigned i = 0; i < n; ++i) {
            const std::complex<double> x(a[p * n + i].re, a[p * n + i].im), y(b[p * n + i].re, b[p * n + i].im);
            m = std::max(m, std::fabs(std::arg(x * std::conj(y))));
        }
        d[p] = m;
    }
    std::sort(d.begin(), d.end());
    p50 = d[P / 2];
    p99 = d[std::min(P - 1, P * 99 / 100)];
}

template <unsigned N>
static void run(unsigned rows, unsigned cols, unsigned wr, unsigned wc, double g0, double ginf, double tau,
                SV_HANDLE sv, BL_HANDLE bl) {
    namespace t = tceig;
    using E1 = t::Block<t::Size<N>, t::Vectors<1>>;  // FP32, one problem per block
    const std::size_t P = std::size_t(rows) * cols;
    const unsigned W = wr * wc;
    const std::vector<cf> h = make_stack(N, P, g0, ginf, tau);
    const tceig::image img{rows, cols, P};
    cf *dstack, *dph, *dvph = nullptr;
    int* dit;
    float* dlam;
    CK(RT(Malloc)(&dstack, h.size() * sizeof(cf)));
    CK(RT(Malloc)(&dph, P * N * sizeof(cf)));
    CK(RT(Malloc)(&dit, P * sizeof(int)));
    CK(RT(Malloc)(&dlam, P * sizeof(float)));
    CK(RT(Memcpy)(dstack, h.data(), h.size() * sizeof(cf), RT(MemcpyHostToDevice)));

    std::vector<fused_result> fr;
    fr.push_back(time_fused<E1>("fp32", dstack, img, wr, wc, P, dph, dlam, dit));  // defaults
#if !defined(TCEIG_NO_MATRIX)
    using EM = t::Block<t::Size<N>, t::Vectors<1>, t::HerkPrec<t::FP16x3>>;
    fr.push_back(time_fused<EM>("fp16x3herk", dstack, img, wr, wc, P, dph, dlam, dit));
#endif
#if defined(TCCORE_BACKEND_HIP)
    using EU = t::Block<t::Size<N>, t::Vectors<1>, t::MinWavesPerEU<1>>;
    fr.push_back(time_fused<EU>("fp32_nocap", dstack, img, wr, wc, P, dph, dlam, dit));
#endif
    // Low-register alternatives (slower on MI325X / MI355X; kept for tracking).
    using ES = t::Block<t::Size<N>, t::Vectors<1>, t::RitzSolver<t::SerialJacobi>, t::HerkTile<2>>;
    fr.push_back(time_fused<ES>("fp32_lowreg", dstack, img, wr, wc, P, dph, dlam, dit));
    using EPJ = t::Block<t::Size<N>, t::Vectors<1>, t::RitzSolver<t::ParallelJacobi>>;
    fr.push_back(time_fused<EPJ>("fp32_pjac", dstack, img, wr, wc, P, dph, dlam, dit));
    // Reference for agreement checks: FP32 phases.
    const std::vector<cf> ref_ph = fr[0].phases;
    double t_vendor = -1, t_gemm = -1, t_eig = -1, p50 = -1, p99 = -1;
    int vinfo_bad = 0;
    if (N <= VENDOR_MAX_N) {
        // Chunked so the window matrices fit comfortably in memory.
        const std::size_t chunk = std::min<std::size_t>(P, std::max<std::size_t>(1024, (std::size_t(1) << 29) / (std::size_t(N) * W * sizeof(cf))));
        cf *Z, *R, *C;
        float* lam;
        int* info;
        CK(RT(Malloc)(&Z, chunk * N * W * sizeof(cf)));
        CK(RT(Malloc)(&R, chunk * N * N * sizeof(cf)));
        CK(RT(Malloc)(&C, chunk * N * N * sizeof(cf)));
        CK(RT(Malloc)(&lam, chunk * N * sizeof(float)));
        CK(RT(Malloc)(&info, chunk * sizeof(int)));
        CK(RT(Malloc)(&dvph, P * N * sizeof(cf)));
        SV_INFO params;
        SK(SV_CREATE_INFO(&params));
        int lwork = 0;
        SK(SV_BUFSIZE(sv, SV_VECTOR, SV_LOWER, int(N), reinterpret_cast<vcomplex*>(C), int(N), lam, &lwork, params, int(chunk)));
        vcomplex* work;
        CK(RT(Malloc)(&work, std::size_t(std::max(lwork, 1)) * sizeof(vcomplex)));
        const vcomplex alpha = {float(1.0 / W), 0.0f}, beta = {0.0f, 0.0f};
        auto stage = [&](std::size_t first, std::size_t cnt, int which) {
            if (which & 1) {
                gather_windows<<<blocks(cnt * W * N), 256>>>(dstack, img, N, wr, wc, first, cnt, Z);
                BK(BL_GEMM_SB(bl, int(N), int(N), int(W), &alpha, reinterpret_cast<const vcomplex*>(Z), int(N),
                              (long long)N * W, reinterpret_cast<const vcomplex*>(Z), int(N), (long long)N * W, &beta,
                              reinterpret_cast<vcomplex*>(R), int(N), (long long)N * N, int(cnt)));
                normalize<<<blocks(cnt * N * N), 256>>>(R, C, N, cnt);
            }
            if (which & 2) {
                SK(SV_HEEVJ(sv, SV_VECTOR, SV_LOWER, int(N), reinterpret_cast<vcomplex*>(C), int(N), lam, work, lwork,
                            info, params, int(cnt)));
                extract<<<blocks(cnt * N), 256>>>(C, N, cnt, dvph + first * N);
            }
        };
        auto all = [&](int which) {
            for (std::size_t f = 0; f < P; f += chunk) stage(f, std::min(chunk, P - f), which);
        };
        t_vendor = median_ms([&] { all(3); });
        t_gemm = median_ms([&] { all(1); });
        // heevj overwrites C: time it on freshly formed matrices each rep (subtract formation).
        t_eig = median_ms([&] { all(3); }) - t_gemm;
        std::vector<int> hinfo(std::min(chunk, P));
        CK(RT(Memcpy)(hinfo.data(), info, hinfo.size() * sizeof(int), RT(MemcpyDeviceToHost)));
        for (int x : hinfo) vinfo_bad += x != 0;
        std::vector<cf> b(P * N);
        CK(RT(Memcpy)(b.data(), dvph, b.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
        phase_diff(ref_ph, b, N, p50, p99);
#if defined(TCEIG_BENCH_ROCSOLVER)
        {
            // Same formation (gather + CGEMM + normalize), then rocSOLVER heevx for
            // the leading eigenpair only (index N of N, ascending order).
            rocblas_handle rh;
            if (rocblas_create_handle(&rh) == rocblas_status_success) {
                cf* Zo;
                float* Wv;
                int *nev, *ifail, *info2;
                CK(RT(Malloc)(&Zo, chunk * N * sizeof(cf)));
                CK(RT(Malloc)(&Wv, chunk * N * sizeof(float)));
                CK(RT(Malloc)(&nev, chunk * sizeof(int)));
                CK(RT(Malloc)(&ifail, chunk * N * sizeof(int)));
                CK(RT(Malloc)(&info2, chunk * sizeof(int)));
                rocblas_status rs = rocblas_status_success;
                auto pstage = [&](std::size_t first, std::size_t cnt, int which) {
                    if (which & 1) stage(first, cnt, 1);
                    if (which & 2) {
                        rs = rocsolver_cheevx_strided_batched(
                            rh, rocblas_evect_original, rocblas_erange_index, rocblas_fill_lower, rocblas_int(N),
                            reinterpret_cast<rocblas_float_complex*>(C), rocblas_int(N), rocblas_stride(N) * N, 0.0f, 0.0f,
                            rocblas_int(N), rocblas_int(N), 0.0f, nev, Wv, rocblas_stride(N),
                            reinterpret_cast<rocblas_float_complex*>(Zo), rocblas_int(N), rocblas_stride(N), ifail,
                            rocblas_stride(N), info2, rocblas_int(cnt));
                        extract_vec<<<blocks(cnt * N), 256>>>(Zo, N, cnt, N, dvph + first * N);
                    }
                };
                auto pall = [&](int which) {
                    for (std::size_t f = 0; f < P; f += chunk) pstage(f, std::min(chunk, P - f), which);
                };
                const double t_part = median_ms([&] { pall(3); });
                const double t_part_eig = t_part - t_gemm;
                int bad = 0;
                std::vector<int> hi(std::min(chunk, P)), hn(std::min(chunk, P));
                CK(RT(Memcpy)(hi.data(), info2, hi.size() * sizeof(int), RT(MemcpyDeviceToHost)));
                CK(RT(Memcpy)(hn.data(), nev, hn.size() * sizeof(int), RT(MemcpyDeviceToHost)));
                for (std::size_t k = 0; k < hi.size(); ++k) bad += hi[k] != 0 || hn[k] != 1;
                std::vector<cf> bp(P * N);
                CK(RT(Memcpy)(bp.data(), dvph, bp.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
                double q50 = 0, q99 = 0;
                phase_diff(ref_ph, bp, N, q50, q99);
                std::printf("{\"bench\":\"phase_link\",\"impl\":\"vendor_partial\",\"N\":%u,\"window\":\"%ux%u\","
                            "\"pixels\":%zu,\"g0\":%.2f,\"ginf\":%.2f,\"tau\":%.1f,"
                            "\"vendor\":\"hipblas+rocsolver(cheevx_strided_batched, leading pair)\",\"status\":%d,"
                            "\"ms\":%.4f,\"form_ms\":%.4f,\"eig_ms\":%.4f,\"info_or_nev_bad\":%d,"
                            "\"dphi_p50_vs_fp32\":%.2e,\"dphi_p99_vs_fp32\":%.2e}\n",
                            N, wr, wc, P, g0, ginf, tau, int(rs), t_part, t_gemm, t_part_eig, bad, q50, q99);
                (void)RT(Free)(Zo); (void)RT(Free)(Wv); (void)RT(Free)(nev); (void)RT(Free)(ifail); (void)RT(Free)(info2);
                rocblas_destroy_handle(rh);
            }
        }
#endif
#if defined(TCEIG_BENCH_MAGMA)
        {
            // Same formation, then MAGMA batched Jacobi (full spectrum, library defaults).
            int dev = 0;
            CK(RT(GetDevice)(&dev));
            magma_queue_t q;
            MAGMA_QUEUE_FROM(dev, bl, &q);
            magma_int_t* minfo;
            CK(RT(Malloc)(&minfo, chunk * sizeof(magma_int_t)));
            magma_int_t mstat = 0;
            auto mstage = [&](std::size_t first, std::size_t cnt, int which) {
                if (which & 1) stage(first, cnt, 1);
                if (which & 2) {
                    mstat = magma_cheevj_batched_strided_small_sm(
                        MagmaVec, MagmaLower, magma_int_t(N), reinterpret_cast<magmaFloatComplex*>(C), magma_int_t(N),
                        magma_int_t(N) * N, lam, magma_int_t(N), minfo, magma_int_t(cnt), q);
                    extract_argmax<<<blocks(cnt * N), 256>>>(C, lam, N, cnt, dvph + first * N);
                }
            };
            auto mall = [&](int which) {
                for (std::size_t f = 0; f < P; f += chunk) mstage(f, std::min(chunk, P - f), which);
            };
            double t_m = -1, t_m_eig = -1, q50 = -1, q99 = -1;
            int bad = 0;
            mall(3);
            CK(RT(DeviceSynchronize)());
            if (mstat == 0) {
                t_m = median_ms([&] { mall(3); });
                t_m_eig = t_m - t_gemm;
                std::vector<magma_int_t> hi(std::min(chunk, P));
                CK(RT(Memcpy)(hi.data(), minfo, hi.size() * sizeof(magma_int_t), RT(MemcpyDeviceToHost)));
                for (magma_int_t x : hi) bad += x != 0;
                std::vector<cf> bm(P * N);
                CK(RT(Memcpy)(bm.data(), dvph, bm.size() * sizeof(cf), RT(MemcpyDeviceToHost)));
                phase_diff(ref_ph, bm, N, q50, q99);
            }
            std::printf("{\"bench\":\"phase_link\",\"impl\":\"magma\",\"N\":%u,\"window\":\"%ux%u\","
                        "\"pixels\":%zu,\"g0\":%.2f,\"ginf\":%.2f,\"tau\":%.1f,"
                        "\"vendor\":\"blas+magma(cheevj_batched_strided_small_sm)\",\"status\":%d,"
                        "\"ms\":%.4f,\"form_ms\":%.4f,\"eig_ms\":%.4f,\"info_bad\":%d,"
                        "\"dphi_p50_vs_fp32\":%.2e,\"dphi_p99_vs_fp32\":%.2e}\n",
                        N, wr, wc, P, g0, ginf, tau, int(mstat), t_m, t_gemm, t_m_eig, bad, q50, q99);
            (void)RT(Free)(minfo);
            magma_queue_destroy(q);
        }
#endif
        (void)RT(Free)(Z); (void)RT(Free)(R); (void)RT(Free)(C); (void)RT(Free)(lam); (void)RT(Free)(info); (void)RT(Free)(work);
    }
    std::printf("{\"bench\":\"phase_link\",\"impl\":\"vendor\",\"N\":%u,\"window\":\"%ux%u\",\"pixels\":%zu,"
                "\"g0\":%.2f,\"ginf\":%.2f,\"tau\":%.1f,\"vendor\":\"%s\",\"ms\":%.4f,\"form_ms\":%.4f,\"eig_ms\":%.4f,"
                "\"info_nonzero\":%d,\"dphi_p50_vs_fp32\":%.2e,\"dphi_p99_vs_fp32\":%.2e}\n",
                N, wr, wc, P, g0, ginf, tau, N <= VENDOR_MAX_N ? VENDOR : "n/a", t_vendor, t_gemm, t_eig, vinfo_bad, p50, p99);
    for (const fused_result& r : fr) {
        double q50 = 0, q99 = 0;
        phase_diff(r.phases, ref_ph, N, q50, q99);
        std::printf("{\"bench\":\"phase_link\",\"impl\":\"%s\",\"N\":%u,\"window\":\"%ux%u\",\"pixels\":%zu,"
                    "\"g0\":%.2f,\"ginf\":%.2f,\"tau\":%.1f,\"problems_per_block\":%u,\"threads\":%u,\"lds\":%u,"
                    "\"ms\":%.4f,\"us_per_px\":%.5f,\"speedup_vs_vendor\":%.2f,\"speedup_vs_fp32\":%.2f,"
                    "\"iters_mean\":%.2f,\"iters_max\":%d,\"nonconverged\":%d,\"dphi_p99_vs_fp32\":%.2e}\n",
                    r.name, N, wr, wc, P, g0, ginf, tau, r.problems, r.threads, r.lds, r.ms, 1e3 * r.ms / double(P),
                    t_vendor > 0 ? t_vendor / r.ms : 0.0, fr[0].ms / r.ms, r.it_mean, r.it_max, r.nonconv, q99);
    }
    std::fflush(stdout);
    (void)RT(Free)(dstack); (void)RT(Free)(dph); (void)RT(Free)(dit); (void)RT(Free)(dlam);
    if (dvph) (void)RT(Free)(dvph);
}

int main(int argc, char** argv) {
    const bool small = argc > 1 && std::strcmp(argv[1], "--small") == 0;
#if defined(TCEIG_BENCH_MAGMA)
    magma_init();
#endif
    SV_HANDLE sv;
    BL_HANDLE bl;
    SK(SV_CREATE(&sv));
    BK(BL_CREATE(&bl));
    const unsigned rows = small ? 64 : 256, cols = small ? 128 : 512;
    // Moderate coherence, and a hard low-coherence case (small eigen-gap).
    for (int hard = 0; hard < 2; ++hard) {
        const double g0 = hard ? 0.5 : 0.8, ginf = hard ? 0.0 : 0.2, tau = hard ? 2 : 6;
        run<16>(rows, cols, 7, 7, g0, ginf, tau, sv, bl);
        run<32>(rows, cols, 9, 9, g0, ginf, tau, sv, bl);
        run<48>(rows, cols, 11, 11, g0, ginf, tau, sv, bl);
        run<64>(rows, cols, 11, 15, g0, ginf, tau, sv, bl);
    }
    return 0;
}
