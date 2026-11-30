# Running on AMD (MI300X / MI350-class)

## Access
Any ROCm 6.x host with a CDNA3/CDNA4 GPU (gfx942 / gfx950) works. One option
is the AMD Developer Cloud or AMD AI Developer Program credits (MI300X
instances). Account sign-up has to be done by the account owner.

## One command
```sh
git clone https://github.com/rkavasseri/tcsar && cd tcsar
tools/run_gpu.sh            # or --small for a quick pass
```
The script:
1. Detects ROCm and the GPU arch.
2. Records the environment (ROCm/hipcc version, GPU, git SHA).
3. Builds the tcfft, K3 and tceig device tests (with BF16 on MFMA parts),
   the K3 benchmark (`-lhipfft`), the tceig benchmark (`-lhipblas
   -lhipsolver`) and the tceig phase profiler.
4. Runs correctness first, and benchmarks only if every check passes.
5. Writes results to `results/amd/<host>_<arch>_<date>/`.

Needs `hipcc`, hipFFT, hipBLAS and hipSOLVER (standard ROCm installs), and
about 6 GB of device memory for the full sizes.

## Correctness gates
`run_gpu.sh` benchmarks only after every correctness check passes:
1. **MFMA lane layout:** the `tcfft_device_test` matrix rows (`mma`).
2. **Kernels:** tcfft, K3, RDA azimuth, back-projection (K8, K4) and tceig
   device tests against host references.
3. **Resource usage:** `build_*.log` lists VGPR/AGPR/scratch per kernel
   (`-Rpass-analysis=kernel-resource-usage`).

Copy the results directory back, or commit it, so the numbers are recorded
alongside the code.

## Runs so far
- **2026-11-28, MI355X (gfx950), ROCm 7.2**, DigitalOcean AMD Developer Cloud
  (`gpu-mi355x1-288gb-spot`, image `amddevelopercloud-rocm72software`):
  - all correctness checks pass, including all 106 tcfft matrix-core (MFMA)
    rows;
  - K3 is 1.5–1.8× faster than the best hipFFT pipeline;
  - tceig is 2.2–44× faster than hipBLAS + hipSOLVER `heevjBatched`.

  Results: `results/amd/tcsar-mi355x_gfx950_20261128T1348Z/`.

  The image's login shell prints a first-boot banner (which breaks `scp`)
  until setup finishes, and `/opt/rocm/bin` is not on PATH for non-interactive
  SSH. Use `export PATH=/opt/rocm/bin:$PATH`. `amdgpu-arch` is absent, so the
  script falls back to `offload-arch`.
- **2026-11-28 15:48Z, MI355X again:** E2, packing and register-cap variants.
  301/301 device checks pass. `MinWavesPerEU<4>` gives 1.6–1.9× (up to 37×
  vs hipSOLVER at N = 64). The E2 rewrite raised VGPRs to 248 (1 wave/SIMD),
  so the best variant is 15–25% slower than E1 at N >= 32 until registers are
  reduced. Results: `results/amd/tcsar-mi355x_gfx950_20261128T1548Z/`.
- **2026-11-28 17:42Z, MI325X (gfx942):** first CDNA3 run. All checks pass
  (106 MFMA rows, K3, tceig 305/305). K3 is 1.55–1.84× faster than hipFFT.
  tceig with the register Jacobi and cap is 3.3–35.6× faster than hipSOLVER.
  Lower-register variants were 1.3–2.2× slower, so the register-resident
  Jacobi plus `MinWavesPerEU<4>` is now the default. Results:
  `results/amd/tcsar-mi325x_gfx942_20261128T1742Z/`.
  - MI325X capacity appears and disappears within minutes. Retrying the
    create call every 2 minutes got one 40 minutes after it was first seen. No single-GPU capacity was
  available on 2026-11-27/28.
- **2026-11-28 20:26Z MI325X (gfx942) + 21:30Z MI355X (gfx950)**, automated
  (poll, create, run, collect, destroy).
  - All tcfft, K3 and tceig checks pass on both. RDA azimuth failed on gfx942
    with an FP32 migration-shift bug; fixed, and it passes 4/4 on gfx950.
  - K3: 1.53–1.80× vs hipFFT.
  - tceig vs the best rocSOLVER solver (heevj or heevx): 2.0–14.4×.
  - RDA azimuth fused vs vendor: 1.01–1.11× (FP32).
  - Results: `results/amd/tcsar-gfx942_gfx942_20261128T2026Z/`,
    `results/amd/tcsar-gfx950_gfx950_20261128T2130Z/`.
- **2026-11-29 01:22Z MI325X + 01:31Z MI355X** (orchestrator, `a7c863e`).
  All checks pass on both, including RDA on gfx942 after the fix and the new
  K8 back-projection. K8 tiled: 366–401 Gbp/s (gfx942), 489–525 Gbp/s
  (gfx950). Results: `results/amd/tcsar-gfx94?_*_20261129T01??Z/`.
- **2026-11-29, MI325X + MI355X baselines:** MAGMA 2.10
  (`magma_cheevj_batched_strided_small_sm`), hipSOLVER `heevj` and rocSOLVER
  `heevx` against tceig, plus register usage and the in-kernel profile.
  Results: `results/amd/*_20261129T1631Z_baselines/`,
  `results/amd/*_20261129T1712Z_baselines/`.
- **2026-11-29, MI355X, dolphin 0.43 on JAX 0.10 (ROCm):** default and
  matched-accuracy comparisons. Results: `results/amd/*_1731Z_dolphin/`,
  `results/amd/*_1751Z_dolphin_matched/` (read its `NOTE.md`).
- **2026-11-30, MI325X, real data:** OPERA CSLC-S1 stack (64 dates, 512×1024
  pixels) through tceig and dolphin. Results:
  `results/amd/real_longbeach_mi325x/`.
