# tcsar: Cross-Vendor Matrix-Core Kernels for Radar Signal Processing

> **Direction (2026-11-22).** The gap we target is **fused radar kernels on AMD**.
> AMD's FFT and solver libraries are host-launched only, so radar pipelines
> make repeated HBM round trips. We measure against rocFFT/hipFFT,
> rocSOLVER and MAGMA on MI300X/MI350, not against cuFFT. NVIDIA GPUs serve
> as correctness CI. Build order:
> 1. K3 fused range compression (built; see `src/k3_fastconv`). MI355X:
>    1.5–1.8× faster than the best hipFFT pipeline.
> 2. Fused RDA azimuth path. v1 built (RCMC + filter + IFFT in one kernel),
>    correct on gfx950, but only 1.01–1.11× vs the vendor pipeline: the RCMC
>    gather dominates. A real win needs the forward FFT fused too.
> 3. `tceig` fused covariance and leading eigenvector (phase linking).
>    E1 built (FP32; see `tceig/README.md`). MI355X vs hipBLAS + hipSOLVER
>    heevjBatched: 4.5–44× (moderate coherence), 2.2–15.6× (low), N = 16–64.
>    Against the best rocSOLVER solver (heevj or heevx): 2.0–14.4× on gfx942
>    and gfx950.
>    E2 (FP16x3 HERK on matrix cores) built: T4 1.06–1.79× over FP32 at equal
>    accuracy; on MI355X 1.02–1.08×. Packing was measured and is off by
>    default. Registers: the register-resident Ritz Jacobi plus a 4-waves/EU
>    cap is fastest on both gfx942 and gfx950 (now the default; up to 35–37×
>    vs hipSOLVER at N = 64). Lower-register variants were slower.
> 4. Back-projection: K8, then K4. K8 v1 built (naive FP64 + tiled
>    FP32-differential; T4 57 Gbp/s, 21× over naive). K4 next.
>
> F2 showed that standalone batched FFTs are memory-bound. Matrix cores pay
> off inside fused or compute-bound kernels, so F2's speed criterion now
> applies to fused use. BF16x3 carries about 16 bits; FP32 equivalence on
> BF16-only parts (CDNA4) needs a ×6/×9 split. Running on AMD:
> `docs/AMD_RUN.md`.

**What this repo is:** an open-source library of the *hardest* kernels in SAR and radar processing, rebuilt for matrix units (NVIDIA Tensor Cores, AMD Matrix Cores), with a defined accuracy guarantee for each precision format and tuned paths on both vendors.

**What this repo is not (yet):** an end-to-end SAR processor. Measuring application-level gains (focusing quality, InSAR accuracy) is deferred to a **separate, second paper** built on top of this library.

| | Paper 1 (this repo) | Paper 2 (later) |
|---|---|---|
| Claim | Hard radar kernels can run on matrix cores at FP32/FP64-equivalent accuracy, portably across vendors | End-to-end SAR/InSAR on these kernels holds image quality and is faster per watt |
| Metrics | Kernel error vs FP64, % of roofline, TFLOPS, bytes moved, J/op | PSLR, ISLR, IRW, InSAR coherence & displacement bias, images/s, J/image |
| Venues | SC (main or P3HPC workshop), PPoPP, ICS, IPDPS, ACM TOMS | IEEE TGRS, IEEE TCI, IGARSS |

---

## 1. Why

- NVIDIA and AMD now put most of their compute throughput into low-precision matrix units, and FP64/FP32 are falling behind. Examples: on AMD, MI355X FP64 matrix throughput is half of MI300X's, and FP32 matrix = FP32 vector (157 TF), while FP16 matrix is about 2.5 PF dense.
- Kernels that can't use matrix units lose ground with every hardware generation.
- Radar workloads are complex-valued and phase-sensitive and need wide dynamic range. They are exactly the kind of workload the vendors' AI-tuned libraries ignore.
- No portable, accuracy-guaranteed library of these kernels exists. In particular, AMD has no device-callable FFT (no cuFFTDx equivalent) that uses MFMA.

---

## 2. Kernel Set (the hard ones)

| ID | Kernel | Why it's hard | Primitive underneath |
|---|---|---|---|
| K1 | **Split-precision complex GEMM** (FP16×3, BF16×3, INT8 Ozaki) | Complex on real units, recovering accuracy, dynamic range | Foundation for everything |
| K2 | **Matrix-core FFT** (radix 16/32, device-callable) | 4-step DFT-as-GEMM, twiddles, block floating point, no vendor equivalent on AMD | K1 |
| K3 | **Fused fast convolution** (FFT → spectral multiply → IFFT) | Fits in LDS/shared memory, one global-memory pass | K2 |
| K4 | **Butterfly back-projection block** | Low-rank factorization of the oscillatory kernel exp(j·k·R) on matrix tiles | K1 |
| K5 | **Batched small complex HERK** (N = 16–512) | Small, skinny, batched Hermitian GEMMs underuse tiles unless packed carefully | K1 |
| K6 | **Batched small Hermitian eigensolver** | Notoriously poor GPU fit; needed for InSAR phase linking | K5 + Jacobi/QR |
| K7 | **Mixed-precision batched Cholesky + iterative refinement** | Low-precision factorization, FP32/FP64 refinement | K1 |
| K8 | **Gather back-projection (reference)** | Memory-bound interpolation; the non-matrix baseline that K4 must beat | — |

---

## 3. Accuracy Guarantees

Each kernel × precision pair ships with an **accuracy guarantee**, measured against an FP64 reference:

- Relative error, both normwise and elementwise (max and RMS)
- **Phase error** (rad, max and RMS). This is the key one for radar.
- **Dynamic-range headroom:** the largest input range before overflow or underflow
- **Coherent vs. random error split.** Systematic error such as twiddle rounding is reported separately, because it accumulates coherently.

### Precision ladder
FP64 → FP32 (vector) → TF32 (NVIDIA only) → FP16×3 split → BF16×3 split → INT8 Ozaki → plain FP16 → plain BF16 → FP8 (to show where it breaks)

### Expected findings (hypotheses to test)
- Phase noise in FP16 is likely fine (about 1e-3 rad RMS).
- **Dynamic range is the real risk.** Use block floating point, TF32, or split formats.
- On CDNA4 (MI350-class) there is no native TF32 path, so **split FP16/BF16 is the main route**. This is a key result across vendors.

---

## 4. Vendor Matrix

| Target | Arch | Matrix ISA | Wave/warp | Role |
|---|---|---|---|---|
| NVIDIA H100/H200 | Hopper | mma.sync / wgmma | 32 | Primary NVIDIA |
| NVIDIA B200-class | Blackwell | tcgen05 | 32 | Newest NVIDIA |
| NVIDIA Jetson Orin | Ampere | mma.sync | 32 | Edge / power |
| AMD MI300X | CDNA3 | MFMA | 64 | Primary AMD, strong FP64 reference |
| AMD MI350-class | CDNA4 | MFMA (+MX formats) | 64 | Newest AMD, no TF32 |
| AMD Radeon (RDNA3/4) | RDNA | WMMA | 32 | Compile and correctness checks only |

### Porting rules
- Write everything in **HIP**, so one source builds for NVIDIA and AMD.
- Wave64 vs. warp32: never hard-code 32. Use `TCSAR_WAVE_SIZE` and lane-agnostic reductions and shuffles.
- Hand-tune only the performance-critical paths (K2, K3, K4) per vendor. Keep everything else on the portable path.
- CDNA4 has 160 KB of local data share per compute unit, so it can use larger fused-FFT tiles than most NVIDIA parts. Tile sizes are tunable per architecture.

### Library mapping (used as baselines, not dependencies)
| NVIDIA | AMD |
|---|---|
| CUDA | HIP |
| WMMA / mma / wgmma | rocWMMA / MFMA intrinsics |
| CUTLASS / CuTe | Composable Kernel (CK) |
| cuBLAS / cuBLASLt | rocBLAS / hipBLASLt |
| cuFFT / cuFFTDx | rocFFT / hipFFT (callbacks only) |
| cuSOLVER | rocSOLVER / hipSOLVER |
| Nsight Compute | rocprof / Omniperf |

---

## 4A. Sub-Libraries (standalone, reusable beyond radar)

Two parts of tcsar are built as **standalone header-only libraries**. They have their own versions, docs and papers, and could later be contributed to `ROCm/rocm-libraries`.

### 4A.1 `tcfft`: device-callable matrix-core FFT (AMD-first)

**Gap:** NVIDIA added device-callable FFTs in CUDA 13.1, as cuFFT device traits (`CUFFT_DEVICE_FUNC_TRAIT_*`), plus cuFFTDx. AMD's HIPIFY tables list no HIP equivalent, and rocFFT is host-side only (create a plan, then execute it from the host; callbacks give partial fusion). No device-callable FFT on AMD matrix cores exists.

**API (compile-time, no plan step at run time):**
```cpp
using FFT = tcfft::Block<
    tcfft::Size<4096>,
    tcfft::Prec<tcfft::FP16x3>,   // FP64 | FP32 | TF32 | FP16x3 | BF16x3 | FP16 | BF16
    tcfft::Dir<tcfft::Forward>,
    tcfft::WavesPerFFT<4>,
    tcfft::Arch<tcfft::gfx942>>;  // gfx942 | gfx950 | gfx1100 | sm_90 | sm_100

__global__ void my_kernel(const cfloat* x, cfloat* y) {
    extern __shared__ char lds[];
    FFT::load(x, lds);
    FFT::execute(lds);            // MFMA / mma radix-16/32 passes
    /* user's fused op here */
    FFT::store(lds, y);
}
// Traits: FFT::lds_bytes, FFT::waves, FFT::ffts_per_block, FFT::elements_per_lane
```

**Design points**
- Four-step DFT-as-GEMM on MFMA (CDNA) / WMMA (RDNA) / mma/wgmma (NVIDIA)
- Twiddles precomputed and split (hi/lo) at compile time or in constant memory
- Block floating point mode for dynamic-range safety
- Vector-unit fallback path. The accuracy and performance tables choose the path per (size, precision, arch).
- Built for wave64 on CDNA; never assumes 32 lanes
- Real-to-complex/complex-to-real (R2C/C2R) and 2D come after 1D complex-to-complex (C2C) is solid

**Baselines:** rocFFT (+callbacks), hipFFT, cuFFT, cuFFTDx, VkFFT, tcFFT, FlashFFTConv

**Paper:** "A Device-Callable, Precision-Guaranteed FFT for AMD Matrix Cores" → SC / PPoPP

### 4A.2 `tceig`: fused batched Hermitian eigensolver

**Competition:** MAGMA (runs on both CUDA and HIP) is strong for small batched SVD and eigenproblems. A 2026 batched-SVD study (arXiv 2601.17979) shows MAGMA beating cuSOLVER and rocSOLVER at small sizes. A plain "faster batched eigensolver" is not enough on its own; the novelty must come from the three angles below.

**What makes it different**
1. **Device-callable and fused with matrix formation:** build the covariance (HERK) and solve the eigenproblem in one kernel, with the matrix never leaving registers or LDS. For InSAR phase linking, this avoids writing 10⁶ matrices of size 64×64 to HBM.
2. **Complex Hermitian, mixed precision:** the GEMM-like updates (block Jacobi rotations, subspace projections) run on matrix cores in FP16×3/BF16×3, with an FP32/FP64 refinement step at the end.
3. **Partial spectrum:** phase linking needs only the leading 1–k eigenvectors. Use block power iteration / LOBPCG / subspace iteration on matrix cores, which is much cheaper than the full decomposition that general libraries compute.

**API sketch:**
```cpp
using EIG = tceig::Block<
    tceig::N<64>, tceig::K<1>,            // matrix size, # leading eigenpairs
    tceig::Method<tceig::Subspace>,       // Subspace | LOBPCG | Jacobi (full)
    tceig::Prec<tceig::FP16x3>,
    tceig::Arch<tceig::gfx942>>;

__global__ void phase_link(const cfloat* slc_stack, cfloat* phase) {
    extern __shared__ char lds[];
    tceig::herk_window<EIG>(slc_stack, lds);   // fused covariance from SLC window
    EIG::normalize_coherence(lds);             // optional |Γ| / abs-coherence step
    EIG::leading_eigvecs(lds, phase);          // writes K vectors only
}
```

**Baselines:** MAGMA batched heevj/syevj, rocSOLVER/hipSOLVER heevj batched, cuSOLVER syevjBatched, KBLAS; and a CPU reference (LAPACK zheevd).

**Paper:** "Fused Covariance-Eigensolver Kernels on Matrix Cores for Massive Small Hermitian Problems" → ICS / IPDPS. InSAR phase linking is the motivating use; a full InSAR evaluation goes in the SAR application paper.

### 4A.3 How they connect to tcsar
- `tcfft` provides K2 and K3 (and the FFT inside K4's subaperture steps)
- `tceig` provides K5 and K6
- Both depend only on `include/tcsar/{mma,complex,split,bfp}.cuh`. That shared core moves to `tccore/` so each library can be used alone.

---

## 5. Architecture

```
tcsar/
├── README.md
├── CMakeLists.txt                 # -DTCSAR_BACKEND=cuda|hip, -DTCSAR_ARCH=sm_90;gfx942;gfx950
├── docs/
│   ├── DESIGN.md                  # this file
│   └── ACCURACY.md                # generated accuracy-guarantee tables
├── tccore/                        # shared header-only core (used by all libraries)
│   └── include/tccore/
│       ├── config.h               # wave size, arch detection
│       ├── mma.cuh                # tc_mma<T,M,N,K>: wmma/mma/wgmma | rocWMMA/MFMA backends
│       ├── complex.cuh            # 4-GEMM / 3-GEMM (Gauss) / 2x2 real-block variants
│       ├── split.cuh              # hi/lo split, Ozaki slicing
│       └── bfp.cuh                # block floating point helpers
├── tcfft/                         # standalone: device-callable matrix-core FFT
│   ├── include/tcfft/
│   ├── tests/
│   ├── bench/
│   └── README.md
├── tceig/                         # standalone: fused batched Hermitian eigensolver
│   ├── include/tceig/
│   ├── tests/
│   ├── bench/
│   └── README.md
├── src/                           # radar kernels built on tcfft / tceig / tccore
│   ├── k1_cgemm/
│   ├── k2_fft/                    # device-callable API: tcsar::fft::block_fft<N, Prec>()
│   ├── k3_fastconv/
│   ├── k4_butterfly_bp/
│   ├── k5_herk/
│   ├── k6_heev/
│   ├── k7_potrf_ir/
│   └── k8_bp_gather/
├── triton/                        # portable Triton versions of K1, K5 for comparison
├── python/tcsar/                  # pybind11 bindings, NumPy/CuPy interop
├── tests/                         # pytest: accuracy vs FP64 (NumPy/mpmath)
├── bench/
│   ├── run_all.py                 # one command → results/<host>_<arch>_<date>.json
│   ├── roofline.py
│   └── energy.py                  # NVML / amd-smi power sampling
└── results/                       # committed JSON from every machine run
```

### Design principles
1. **Device-callable first.** K2/K3 expose block-level APIs so they can be fused into other people's kernels. The host API is a thin wrapper.
2. **Precision is a template parameter.** `Prec ∈ {FP64, FP32, TF32, FP16x3, BF16x3, I8Ozaki, FP16, BF16, FP8}`.
3. **Accuracy is a test, not a comment.** CI fails if a kernel's measured error breaks its accuracy guarantee.
4. **Results are data.** Every benchmark run writes JSON with hardware, driver, ROCm/CUDA version, and git SHA.

---

## 6. Test & Benchmark Protocol

### Accuracy tests (`tests/`)
- Inputs: random complex (uniform phase, log-uniform magnitude across 60–120 dB), structured cases (single tone, chirp, impulse), and worst-case dynamic-range inputs.
- Reference: FP64 NumPy, with mpmath spot checks for the FFT.
- Output: error statistics per (kernel, precision, size, arch) → `ACCURACY.md`.

### Performance benchmarks (`bench/`)
- Sizes: FFT 2^8–2^16 (batched); HERK N = 16–512 × batch 10^3–10^6; butterfly block ranks 4–64.
- Metrics: time, TFLOPS (effective and actual), achieved bandwidth, % of roofline, J/op.
- Baselines: cuFFT/rocFFT, cuBLAS/hipBLASLt ZGEMM/CGEMM, cuSOLVER/rocSOLVER batched, Triton.

### Compute access
- **NVIDIA:** local or campus GPUs for daily development (HIP builds for NVIDIA too).
- **AMD, short term:** AMD AI Developer Program credits (MI300X) for porting and first numbers.
- **AMD, main:** AMD University Program AI & HPC Cluster proposal (quarterly review, up to 1 year). Request CDNA3 + CDNA4.
- **Other:** Chameleon Cloud (NSF) AMD nodes; Radeon card for compile checks only.
- Every AMD session runs `bench/run_all.py`, which runs everything with one command.

---

## 7. Milestones

| # | Deliverable | Exit criterion |
|---|---|---|
| M0 | Repo skeleton, CMake for CUDA+HIP, `tc_mma` with both backends, CI on NVIDIA | Same test passes on sm_90 and gfx942 |
| M1 | K1 split-precision CGEMM, all variants | FP16×3 within 2× FP32 error; accuracy guarantee published |
| M2 | K2 matrix-core FFT, device-callable | Matches cuFFT/rocFFT FP32 accuracy; ≥ parity speed at batch |
| M3 | K3 fused fast convolution | ≥1.5× over unfused vendor FFT pipeline on both vendors |
| M4 | K5 HERK + K6 batched eigensolver | Beats rocSOLVER/cuSOLVER batched at N ≤ 128 |
| M5 | K4 butterfly back-projection + K8 baseline | Rank/accuracy/speed curves; crossover point vs. gather |
| M6 | K7 mixed-precision Cholesky + iterative refinement | FP64-level residual from low-precision factorization |
| M7 | Full accuracy guarantee × arch tables; v1.0 release | Results on ≥2 NVIDIA + ≥2 AMD archs |
| M8 | **Paper 1** (kernels) | Submit to SC / PPoPP |
| — | *Paper 2 (SAR application), uses v1.0* | *Separate plan* |

### Sub-library tracks (run alongside the main milestones)

| # | Deliverable | Exit criterion |
|---|---|---|
| F1 | `tcfft` vector-unit device FFT (correctness baseline), C2C 1D, sizes 2^4–2^12 | Matches FP64 reference; callable from a user kernel on gfx942 and sm_90 |
| F2 | `tcfft` MFMA/mma path + FP16×3 / BF16×3 / BFP | Accuracy guarantee published; beats rocFFT on batched sizes ≤ 4096 |
| F3 | `tcfft` fused-op demo (FFT → multiply → IFFT in one kernel) | ≥1.5× over rocFFT + callbacks |
| F4 | `tcfft` v1.0 + **paper** | SC / PPoPP submission |
| E1 | `tceig` fused HERK + subspace iteration, leading K eigenvectors, N = 16–128 | Matches LAPACK zheevd leading vectors to within the accuracy guarantee |
| E2 | `tceig` mixed-precision matrix-core updates + refinement | ≥2× over MAGMA batched full heevj on the phase-linking shape |
| E3 | `tceig` full Jacobi (all eigenpairs), **only if** E2 shows a path to beat MAGMA | Go/no-go after E2 |
| E4 | `tceig` v1.0 + **paper** | ICS / IPDPS submission |

---

## 8. Key References
- Demanet et al., "A butterfly algorithm for synthetic aperture radar imaging," SIAM J. Imaging Sci., 2012.
- Fu et al., "FlashFFTConv," 2023.
- Li et al., "tcFFT: Accelerating Half-Precision FFT through Tensor Cores," 2021.
- Markidis et al., "NVIDIA Tensor Core Programmability, Performance & Precision," IPDPSW 2018.
- Ozaki et al., error-free transformation for matrix multiplication (Ozaki scheme), and later INT8 variants.
- Haidar et al., mixed-precision iterative refinement on tensor cores (SC18).
- AMD CDNA3/CDNA4 ISA guides; ROCm rocWMMA, Composable Kernel docs.
- NVIDIA CUTLASS/CuTe, cuFFTDx docs; cuFFT device API (CUDA 13.1).
- MAGMA batched eigensolvers/SVD; "An Efficient Batch Solver for the SVD on GPUs," arXiv 2601.17979 (2026).
- Ansari et al., EMI phase linking (2018); Ferretti et al., SqueeSAR (2011).
- VkFFT (cross-vendor FFT baseline).

*(Check all citations before use; they were compiled without lookup.)*
