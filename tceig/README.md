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

The fused kernel never writes C to global memory and computes only the
eigenpairs it needs. The FP32 path reads each window once; the FP16x3 path
reads it twice (a row-range pass, then a scaled operand-staging pass).

```cpp
#include <tceig/kernels.h>
using EIG = tceig::Block<tceig::Size<32>, tceig::Vectors<1>>;   // N, K
tceig::configure<EIG>();                                        // LDS opt-in if > 48 KiB
tceig::phase_link_kernel<EIG><<<tceig::blocks_for<EIG>(pixels), EIG::block_threads, EIG::lds_bytes>>>(
    stack, tceig::image{rows, cols, rows * cols}, wr, wc, /*coherence*/ 1,
    /*first*/ 0, pixels, phases, lambda1, iterations);
```

Options:
- `HerkPrec<FP16x3>`: build the covariance on matrix cores (E2). Recommended
  on MFMA/WMMA GPUs; accuracy matches FP32. `BF16x3`, `FP16`, `BF16` are also
  available.
- `ProblemsPerBlock<P>`: pack P problems per block (default 1; see below).
- `Certify<true>`: leading-eigenvalue guard with restarts (see below).
- Defaults: register-resident Ritz Jacobi (`RitzSolver<RegisterJacobi>`),
  `HerkTile<4>`, and `MinWavesPerEU<4>` on AMD. These are the fastest
  configuration measured on MI325X and MI355X.
- Low-register alternatives:
  - `RitzSolver<SerialJacobi>` (LDS-resident),
  - `RitzSolver<ParallelJacobi>` (tournament-ordered rotations across lanes),
  - `HerkTile<2>`.

  They cut VGPRs to 135–178 but ran 1.3–2.2× slower (see the MI325X section).
  ParallelJacobi's rounding is about 2× the serial solver's, which keeps one
  hard K = 3 case just above the N = 16 tolerance.
- `MinWavesPerEU<1>` disables the AMD register cap.
- `Oversample<P>`, `RitzEvery<M>`, `Threads<T>`, `LdsBudget<bytes>`.
- `-DTCEIG_NO_MATRIX` builds the vector path only, for GPUs without matrix
  cores or without vendor 16-bit headers.

Or call the device API yourself, for a custom window shape or loader. Every
call handles all `EIG::problems` problems of the block:
- `EIG::herk(lds, load, W, valid)` with `load(p, date, sample)`
- `EIG::normalize_coherence(lds)`
- `EIG::solve(lds, max_iter, tol, valid)`
- `EIG::store_phases` / `store_vectors` / `eigenvalue(lds, p, k)` / `status(lds, p)`

`tceig::matrix_kernel` solves batches of explicit matrices.

## Algorithm
- **HERK, FP32 (vector units):** each thread owns a 4×4 register tile of the
  upper triangle. Window samples are staged through LDS in chunks, with
  coalesced global loads.
- **HERK, matrix cores (E2, `HerkPrec<FP16x3>`):**
  - C = Z Zᴴ is computed as 16×16×16 tile products through `tccore::mma`
    (MFMA on AMD, WMMA on NVIDIA), upper-triangle tiles only, accumulated in
    fp32 registers across the window.
  - Each 16-sample step takes 12 MMAs per tile: hi/lo split of Re and Im,
    with Re += ZrZrᵀ + ZiZiᵀ and Im += ZiZrᵀ − ZrZiᵀ.
  - A first pass over the window finds each date's maximum, and rows are
    scaled by exact powers of two so the 16-bit operands stay in range. The
    scale is undone exactly on output, so dates whose power differs by 40 dB
    keep full accuracy.
  - Operands are staged once, in a [sample][date] layout used for both the
    A side (column-major load) and the B side. Staging aliases LDS that is
    free during HERK.
- **Packing (`ProblemsPerBlock<P>`):** P problems share a block, each with its
  own thread group and LDS region. All problems iterate in lockstep, and a
  converged problem freezes, so its result is identical to solving it alone.
  Packing is **off by default**. On the T4 it lowered occupancy, because one
  large block fits per SM instead of several small ones, and each iteration
  waits for the block's slowest problem. Measured: 0.68–1.13× (below).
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

## Accuracy (FP32 solver, u = 2⁻²⁴)
The paper's §4 (`paper/pasc27/draft2/sections/accuracy.tex`) is the reference
for what is and is not established. In short:

- **Residual.** For the exact residual r of a returned unit pair,
  dist(λ̂, spectrum) ≤ ‖r‖₂, and sin θ ≤ min(1, q/δ) with q = ‖r‖₂ + ‖E‖₂ and δ
  the separation from the rest of the spectrum. This holds only for the pair
  the Ritz pair actually approximates, which need not be the leading one.
- **The kernel's residual is an FP32 monitor** (YU − ZΛ̂ from rounded
  products), not an exact residual, so the stopping test is not a rigorous
  certificate. No hardware-specific allowance for that gap is claimed; the
  tolerances are assessed empirically.
- **Fixed start.** The initial basis is the same for every pixel, so a matrix
  whose leading vector is orthogonal to it can converge to a non-leading pair
  with a tiny residual (`tests/counterexample.h`). `Certify<true>` below
  addresses this.
- **Covariance formation.** No hardware-wide error bound is claimed for
  FP16x3: MFMA accumulation is not sequential IEEE FP32 summation, and the
  host emulator is not bit-accurate. Measured agreement with higher-precision
  formation is 2–4e-7 for both FP32 and FP16x3, including 40 dB row-power
  spreads. BF16x3 measures about 1e-5 and is not the default.
- Pixels that reach the iteration cap (200) are flagged non-converged.

The tests accept a covariance within empirical thresholds, 8u·√W (FP32) and
8u·√W + 16u (FP16x3), times 4 for coherence, and check eigenpairs and the
leading-vector association against a long-double cyclic-Jacobi EVD
(`tests/reference.h`). These are checks at stated tolerances, not proofs.

## Leading-eigenvalue guard (`Certify<true>`, off by default)
After the residual test accepts, the guard checks that no eigenvalue exceeds
σ = λ̂₁(1 + 2⁻¹⁰):
1. An O(N²) norm screen bounds λ₁ from ‖C‖_F and the Ritz residuals
   (Weyl's inequality on the [Q, Q⊥] partition; best of m = 1..4 Ritz
   vectors, with 2⁻¹² slack).
2. If the screen cannot decide, an unpivoted LDLᴴ of σI − C in LDS tests
   positive definiteness, then restores C.
3. On failure the problem restarts from a new deterministic basis, at most
   twice; after that it is reported non-converged.

`result::certified` is the API name, but this is a *leading-eigenvalue
guard*, not a leading-vector certificate: both checks run in FP32 with fixed
slack, and a non-leading eigenvalue within the 2⁻¹⁰ margin passes. With
Γ = (1 − α/16)I + α·uuᴴ from `tests/counterexample.h`, α = 0.5 is repaired
(one restart, 34 iterations); α = 5×10⁻⁴ still returns a non-leading pair.
Measured overhead (FP16x3, default tolerance, MI300X VF): 3–4% at moderate
coherence, 7–20% at low coherence, 3–11% on the Long Beach stack.

**Coverage:**
- InSAR stacks with exponential decorrelation: high, moderate and low
  coherence; long and short memory; covariance and coherence.
- Rank-deficient windows (W < N).
- Prescribed spectra: geometric, K-separated plus cluster, rank K+1.
- A B = 12 basis, which exercises the in-LDS fallbacks.
- FP16x3/BF16x3 HERK, including N = 24 (padded to 32).
- Packed blocks with P = 2–4, including a partial last block.

**Results:**
- Host: 626 of 626 checks pass (`tests/host_test.cpp`,
  `results/host_test.txt`). The MMA tiles are emulated with exact 16-bit
  rounding.
- T4 device: 300 of 300 pass (`results/t4_e2_device_test.txt`), including
  WMMA HERK and packed blocks, with every pixel converging.
- MI325X and MI355X device: 305 of 305 pass on each, including FP16x3 HERK on
  MFMA and packed blocks (`../results/amd/tcsar-mi325x_gfx942_20261129T1631Z_baselines/`,
  `../results/amd/tcsar-mi355x_gfx950_20261129T1712Z_baselines/`). These are the
  runs reported in the paper. The dated sections below record earlier runs.
- Guard: host 28 of 28 (`tests/certify_test.cpp`); MI300X VF device 341 of 341,
  the 305 above plus 36 guard checks
  (`../results/amd/tcsar-20261209172542/`, source f9c573b).

## Against dolphin at common error budgets (MI300X VF, 2026-12-09)
Both codes read the same serialized stack and are scored against the same
complex128 coherence and `numpy.linalg.eigh` reference at 4,096 sampled
pixels. For each 99th-percentile phase-error budget (10⁻² to 3×10⁻⁵ rad), the
fastest tested setting of each that meets it is compared: tceig over 11
tolerances × FP32/FP16x3 × guard off/on, dolphin 0.43 (JAX 0.10) over
bisected iteration caps. dolphin time ÷ guarded tceig time:

| Input | N = 16–64 |
|---|---|
| Low coherence (synthetic) | 1.6–3.4× |
| Long Beach Sentinel-1 stack, 64 dates | 1.3–3.6× (1.58–2.59× at 10⁻³ rad) |
| Moderate coherence (synthetic) | 0.54–0.79×: dolphin is faster |

Phase linking only, not a full workflow; within-harness ratios on one GPU
model, not comparable with the MI325X/MI355X tables. Some high-cap dolphin
settings segfault and are excluded, none of them selected. Details and
caveats: `../results/amd/tcsar-20261209172542/NOTE.md` and the paper's §5.
`bench/run_matched.sh` reproduces a run.

## MI325X (gfx942, CDNA3), register experiments (2026-11-28 17:42Z)
First gfx942 run. Raw data: `../results/amd/tcsar-mi325x_gfx942_20261128T1742Z/`.
- All 106 tcfft MFMA rows pass, K3 passes, and tceig passes 305 of 305.
- K3 is 1.55–1.84× faster than the best hipFFT pipeline.
- tceig was benchmarked on 131,072 pixels against hipBLAS + hipSOLVER
  `heevjBatched`. The rows below use hipcc's VGPR counts and waves/SIMD.

| N | coherence | low-reg (135 VGPR, 3 waves) | E1 regs (248, 1 wave) | **E1 regs + cap (198, 2 waves)** |
|---|---|---|---|---|
| 16 | moderate | 10.5 ms (3.6×) | 7.88 ms | **5.52 ms (6.8×)** |
| 32 | moderate | 31.1 ms (7.8×) | 23.6 ms | **17.0 ms (14.3×)** |
| 48 | moderate | 66.1 ms (12.6×) | **38.7 ms (21.6×)** | 41.2 ms |
| 64 | moderate | 143 ms (20.2×) | **81.2 ms (35.6×)** | 82.0 ms |
| 16 | low | 25.0 ms (1.5×) | 16.4 ms | **11.3 ms (3.3×)** |
| 32 | low | 86.4 ms (2.7×) | 57.7 ms | **40.9 ms (5.7×)** |
| 64 | low | 480 ms (6.1×) | **246 ms (11.8×)** | 246 ms |

**Finding:** moving the B×B Jacobi into LDS to save registers is the wrong
trade. Occupancy rises to 3 waves but cannot hide the longer serial LDS chain,
so it is 1.3–2.2× slower than the register-resident Jacobi. With a 4-waves/EU
cap, the register version is best or tied everywhere, so that is now the
default.
- ParallelJacobi: 0.8–1.1×.
- FP16x3 HERK on top of the low-register build: 1.0–1.2×. It has not yet been
  measured with the register Jacobi.

## MI355X, second run: E2, packing, register cap (2026-11-28 15:48Z)
Raw data: `../results/amd/tcsar-mi355x_gfx950_20261128T1548Z/`. Device test:
301 of 301 pass, including FP16x3 HERK on MFMA. Benchmark: 131,072 pixels, vs
hipBLAS + hipSOLVER `heevjBatched`.

| N | coherence | fp32 (default) | fp16x3 HERK | fp32 + w4 | **fp16x3 + w4** | E1 (first run) |
|---|---|---|---|---|---|---|
| 16 | moderate | 8.03 ms (2.5×) | 7.41 ms | 4.97 ms | **4.38 ms (4.5×)** | 4.40 ms |
| 32 | moderate | 24.7 ms (6.5×) | 23.6 ms | 14.0 ms | **13.4 ms (12.0×)** | 11.4 ms |
| 48 | moderate | 40.6 ms (18.8×) | 41.5 ms | 23.2 ms | **23.4 ms (32.5×)** | 19.3 ms |
| 64 | moderate | 83.0 ms (19.6×) | 79.2 ms | 44.8 ms | **43.9 ms (37.1×)** | 36.6 ms |
| 16 | low | 16.8 ms | 16.2 ms | 10.2 ms | **9.65 ms (2.0×)** | 8.82 ms |
| 32 | low | 60.8 ms | 59.7 ms | 33.5 ms | **32.9 ms (4.7×)** | 27.0 ms |
| 64 | low | 252 ms | 248 ms | 139 ms | **136 ms (12.0×)** | 108 ms |

**What this shows:**
- **Registers decide AMD performance.** The default build uses 248 VGPRs and
  AGPRs, so it runs 1 wave per SIMD. `MinWavesPerEU<4>` gets it to 2 waves
  (198 VGPRs, 176–336 B/lane of spill) and is 1.6–1.9× faster everywhere.
- **The E2 rewrite regressed registers.** E1 used 200 VGPRs at 2 waves without
  spills. The packed API and matrix HERK code raised pressure, so the best
  current variant ties E1 at N = 16 and is 15–25% slower at N = 32–64.
  Recovering E1's register footprint is the next task.
- **FP16x3 HERK adds 1.02–1.08×** at equal occupancy, with phase agreement of
  about 6e-7 to 8e-5 rad against FP32.
- **Packing is slower here too:** 0.82–0.98×.

## AMD Instinct MI355X results, E1 (gfx950, ROCm 7.2, 2026-11-28)
Device test: 196 of 196 pass. Benchmark: 131,072 pixels. The vendor pipeline
is hipBLAS `CgemmStridedBatched` + hipSOLVER `CheevjBatched` (rocSOLVER) plus
helper kernels. Every fused pixel converged, and hipSOLVER reported no
failures.

| N | window | moderate coherence | | | low coherence | | |
|---|---|---|---|---|---|---|---|
| | | fused | vendor | speedup | fused | vendor | speedup |
| 16 | 7×7 | 4.40 ms | 19.9 ms | **4.5×** | 8.82 ms | 19.7 ms | **2.2×** |
| 32 | 9×9 | 11.4 ms | 161 ms | **14.1×** | 27.0 ms | 155 ms | **5.7×** |
| 48 | 11×11 | 19.3 ms | 762 ms | **39.5×** | 48.6 ms | 758 ms | **15.6×** |
| 64 | 11×15 | 36.6 ms | 1624 ms | **44.4×** | 108 ms | 1620 ms | **15.0×** |

Coherence settings are as in the T4 table below.

**What the comparison means:**
- The vendor time is about 98% `heevjBatched`. It computes the full spectrum,
  while the fused kernel computes only the leading K eigenpairs. That choice
  is the point of the design, but it means much of the speedup comes from
  doing less work, not only from fusion.
- Phase agreement with hipSOLVER is p99 1–2e-5 rad at moderate coherence and
  1e-4 to 1.3e-3 rad at low coherence, where the eigengap is small.

**Resources:** 200 VGPRs, 0 scratch, 2 waves/SIMD.

**Profile** (`results/amd/tcsar-mi355x_gfx950_20261128T1348Z/tceig_profile.txt`):
- At N = 16 the serial 4×4 Jacobi takes 62% of the time; HERK takes 25%.
- At N = 64 HERK takes 45% and the Jacobi 19%.
- So the next wins are the same as on the T4: put several problems in each
  block (or run the B×B work across a wave), and move HERK to MFMA (E2).

Raw data: `../results/amd/tcsar-mi355x_gfx950_20261128T1348Z/`.

## T4: E2 and packing (2026-11-28, `--small`, 8192 pixels)
Raw data: `results/t4_e2_bench_small.jsonl`. Speedups are relative to
cuBLAS + cuSOLVER `heevjBatched` (n ≤ 32 only) and to FP32 unpacked.

**Moderate coherence:**

| N | fp32 | fp16x3 HERK | fp32 packed | fp16x3 packed |
|---|---|---|---|---|
| 16 | 6.38 ms (0.92× vendor) | **3.56 ms (1.64× vendor, 1.79× fp32)** | 5.66 ms (P=4) | 4.14 ms (P=4) |
| 32 | 7.73 ms (5.9×) | **6.87 ms (6.7×, 1.13×)** | 11.3 ms (P=2) | 10.2 ms (P=2) |
| 48 | 14.9 ms | 14.8 ms (1.01×) | | |
| 64 | 32.5 ms | **28.6 ms (1.14×)** | | |

**Low coherence:**

| N | fp32 | fp16x3 HERK | fp32 packed |
|---|---|---|---|
| 16 | 7.78 ms (0.73×) | 7.06 ms (0.81×, 1.10×) | 8.16 ms |
| 32 | 18.3 ms (2.5×) | **16.9 ms (2.7×, 1.08×)** | 25.8 ms |
| 64 | 86.5 ms | 81.8 ms (1.06×) | |

FP16x3 phases agree with FP32 to a p99 of about 1e-6 rad at moderate
coherence and 1e-5 to 9e-5 rad at low coherence, with identical iteration
counts. The profile (`results/t4_e2_profile_phases.txt`) shows the remaining
cost is in the solver, where the 4×4 Jacobi is 31–34% at N = 16.

## T4 results, E1 (NVIDIA correctness proxy)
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

## Against the best vendor solver: heevj or heevx, whichever is faster (2026-11-28)
rocSOLVER `cheevx_strided_batched` computes only the leading eigenpair. It is
much faster than full-spectrum `heevj` at N ≥ 32 (MI325X N = 64: 529 ms vs
2,893 ms) and slower at N = 16. Speedups below are the fused kernel (defaults
+ FP16x3 HERK) against **the faster of the two** for each case, with
formation (gather + CGEMM + normalize) included on both sides. heevx
reported no failures (info = 0, nev = 1 everywhere). Phase agreement with
the fused kernel: 1e-5 to 1e-3 rad.

| N | MI325X moderate | MI325X low | MI355X moderate | MI355X low |
|---|---|---|---|---|
| 16 | 7.8× | 3.5× | 4.5× | 2.0× |
| 32 | 10.3× | 3.8× | 12.5× | 4.8× |
| 48 | 7.1× | 2.3× | 14.4× | 4.7× |
| 64 | 7.4× | 2.2× | 10.4× | 3.0× |

Raw data: `../results/amd/tcsar-gfx942_gfx942_20261128T2026Z/` and
`../results/amd/tcsar-gfx950_gfx950_20261128T2130Z/`.
- FP16x3 HERK on top of the register-Jacobi defaults: 1.04–1.16×.
- Against rocSOLVER's best solver the E2 target (≥2×) holds everywhere
  (2.0–14.4×). MAGMA 2.10 was measured later (2026-11-29): see E2 below.

## Status against the milestones (docs/DESIGN.md §7)
- **E1** (fused HERK + subspace iteration, leading K vectors, N = 16–128):
  met for **N = 16–64**. N = 128 is open: C alone takes 128 KiB at FP32, so
  it needs packed or register-distributed storage (gfx950 has 160 KiB LDS).
- **E2** (≥2× over MAGMA batched full `heevj` on the phase-linking shape):
  the covariance build on matrix cores is done. The kernel is 2.0–14.4× faster
  than the best rocSOLVER solver (heevj or heevx) on gfx942 and gfx950.
  **MAGMA 2.10** (`magma_cheevj_batched_strided_small_sm`, built from
  source): the fused kernel is 1.06–9.6× faster on MI325X and 1.2–10.6× on
  MI355X; MAGMA's solver does not fit N = 64 in CDNA3 LDS. The ≥2× target
  holds against MAGMA at moderate coherence and at N ≥ 48; at low coherence
  with N = 16–32 the margin is 1.1–1.8×. Raw
  data: `../results/amd/*_baselines/`.
  - The bench now also times rocSOLVER `cheevx_strided_batched` for the
    leading pair only (`-DTCEIG_BENCH_ROCSOLVER`, on by default in
    `tools/run_gpu.sh` for AMD). This is the fairest vendor comparison,
    because it, like the fused kernel, skips the full spectrum.
- **E3** (full Jacobi) stays gated on E2.

**Deferred on purpose (tuning, not milestones):** convergence acceleration
for low coherence (Chebyshev filtering or a larger basis; about 36 iterations
at N = 64), FP16x3 with the register Jacobi, and the NVIDIA re-check of the
low-register variants.
