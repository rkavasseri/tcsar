# tceig: fused covariance + leading eigenvectors (phase linking)

`tceig` builds a small complex Hermitian matrix and finds its leading K
eigenpairs **inside one kernel**, with the matrix kept in LDS:

```
gather window samples -> C = Z Z^H / W -> (coherence normalize) -> leading eigvecs -> phasors
```

The target is InSAR phase linking (EVD / SqueeSAR-style): one N×N coherence
matrix per pixel, N = 16–64 dates, 10⁵–10⁷ pixels. Doing this with vendor
libraries takes three steps:
1. Write every window to HBM.
2. Run a batched GEMM.
3. Run a batched full Hermitian eigensolver (rocSOLVER `heevj_batched` via
   hipSOLVER on AMD, `cusolverDnCheevjBatched` on NVIDIA, which is limited to
   n ≤ 32).

The fused kernel reads each window once, never writes C, and computes only
the eigenpairs it needs.

```cpp
#include <tceig/kernels.h>
using EIG = tceig::Block<tceig::Size<32>, tceig::Vectors<1>>;   // N, K
tceig::phase_link_kernel<EIG><<<pixels, EIG::block_threads, EIG::lds_bytes>>>(
    stack, tceig::image{rows, cols, rows * cols}, wr, wc, /*coherence*/ 1,
    /*first*/ 0, pixels, phases, lambda1, iterations);
```

Or call the device API yourself, for a custom window shape or loader:
- `EIG::herk(lds, load, W)`
- `EIG::normalize_coherence(lds)`
- `EIG::solve(lds)`
- `EIG::store_phases` / `store_vectors` / `eigenvalue`

`tceig::matrix_kernel` solves batches of explicit matrices.

## Algorithm (E1: FP32, vector units)
- **HERK:** each thread owns a 4×4 register tile of the upper triangle.
  Window samples are staged through LDS in chunks, with coalesced global
  loads.
- **Eigensolver:** subspace iteration on a basis of B = K + 3 vectors.
  - Rayleigh–Ritz (default: every 2nd iteration) solves a B×B Hermitian
    problem by Jacobi, in registers for B ≤ 4.
  - The basis is re-orthonormalized every iteration with CholQR2. Columns are
    scaled to unit norm first, and a collapsed column (rank-deficient C) is
    refilled with a fresh random vector.
- **Stopping rule:** `‖C v_k − λ_k v_k‖ ≤ tol·λ₁` for all k < K, evaluated
  explicitly. The default tol is 16·u·{4, 6, 8} for N ≤ 16 / ≤ 36 / ≤ 64.
- **One source for GPU and CPU:** every step is a sequence of barrier-separated
  phases. The same code runs on the GPU and under host emulation (each phase
  completes for all threads before the next), so the CPU tests run the real
  algorithm.
- **Tiny-kernel arithmetic:** the B×B kernels use hardware `rsqrt`/`rcp`.
  Rotations only need to be orthogonal to working precision, and the residual
  test checks the final eigenpairs independently.

## Accuracy guarantee (FP32, u = 2⁻²⁴)
With tol the stopping tolerance and gap_k the eigengap at λ_k:
- eigenvalue: |λ_k − λ_k,ref| ≤ 2·tol·λ₁ + 4uN·λ₁
- eigenvector: sin θ_k ≤ 2·(tol + 4uN)·λ₁ / gap_k (Davis–Kahan)
- HERK: max |C − C_ref| ≤ 8u·√W·max|C_ref|

These hold in every test so far, against a long-double cyclic-Jacobi EVD
(`tests/reference.h`).

**Coverage:**
- InSAR stacks with exponential decorrelation: high, moderate and low
  coherence; long and short memory; covariance and coherence.
- Rank-deficient windows (W < N).
- Prescribed spectra: geometric, K-separated plus cluster, rank K+1.
- A B = 12 basis, which exercises the in-LDS fallbacks.

**Results:**
- Host: 80 of 80 checks pass (`tests/host_test.cpp`).
- T4 device: 196 of 196 pass (`tests/device_test.cu`), including fused phase
  linking on synthetic images, with every pixel converging.

## T4 results (correctness proxy; the target is MI300X)
Benchmark: `bench/bench_phase_link.cu --small`, 8192 pixels. The vendor
pipeline is cuBLAS `CgemmStridedBatched` + cuSOLVER `CheevjBatched` plus
helper kernels, timed as median of 11. Both pipelines' phases agree to a p99
of 1e-5 to 4e-4 rad, and the larger differences occur where the eigengap is
small.

**Moderate coherence** (γ₀ = 0.8, γ∞ = 0.2, τ = 6):

| N | window | fused | vendor | speedup | mean iters |
|---|---|---|---|---|---|
| 16 | 7×7 | 6.99 ms | 9.31 ms | **1.33×** | 6.2 |
| 32 | 9×9 | 7.09 ms | 46.0 ms | **6.49×** | 7.8 |
| 48 | 11×11 | 13.6 ms | n/a (cuSOLVER n ≤ 32) | | 8.0 |
| 64 | 11×15 | 30.3 ms | n/a | | 8.1 |

**Low coherence** (γ₀ = 0.5, γ∞ = 0, τ = 2; small eigengap):

| N | window | fused | vendor | speedup | mean iters |
|---|---|---|---|---|---|
| 16 | 7×7 | 7.11 ms | 5.60 ms | 0.79× | 16.1 |
| 32 | 9×9 | 16.9 ms | 45.8 ms | **2.70×** | 23.6 |
| 48 | 11×11 | 34.9 ms | n/a | | 29.5 |
| 64 | 11×15 | 81.4 ms | n/a | | 36.8 |

**Where the time goes:** `bench/profile_phases.cu` and
`results/t4_profile_phases.txt` give thread-0 cycle shares.
- At N = 16, the Rayleigh–Ritz Jacobi takes about 32% and re-orthonormalization
  about 29%. These serial B×B steps on one thread leave the rest of the block
  idle.
- At N = 64, HERK takes about 41% and is the natural target for matrix cores.

## Next (on MI300X)
1. **Correctness:** the first `tools/run_gpu.sh` run must pass the device test
   on gfx942.
2. **Registers:** the stub codegen shows about 200–236 VGPRs on gfx942, so
   occupancy is one wave per SIMD. Check the real `hipcc` resource usage and
   bound it with `__launch_bounds__` / `amdgpu_waves_per_eu` if needed.
3. **Several problems per block for N ≤ 32:** the serial B×B work then runs on
   several threads at once, and LDS is used fully.
4. **E2:** HERK and the projections on MFMA (FP16x3/BF16x3 split, as in
   tcfft F2).
5. **Faster convergence for low coherence:** a larger basis or Chebyshev
   filtering.
6. **Baselines:** rocSOLVER `heevj_batched` / `heevd_batched` via hipSOLVER
   (already in the bench), and MAGMA batched `heevj` if available on the host.
