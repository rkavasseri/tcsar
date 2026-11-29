# Running on AMD (MI300X / MI350-class)

## Access preflight — November 27, 2026

The PAT in this checkout's `.env` authenticates against
`https://api.devcloud.amd.com/v2/`; the account is active and no instances exist.
The catalog advertises one- and eight-GPU MI300X configurations, but both have
empty region lists and no region lists a GPU SKU. The read-only check therefore
found no eligible GPU region for this account. No launch was attempted.
This does not distinguish temporary capacity, account entitlement or an API
catalog issue, and does not establish a global service outage.

Refresh without displaying credentials:

```sh
python3 tools/amd_preflight.py --output results/amd/preflight.json
```

The next hardware target is **one MI300X (gfx942), 192 GiB**, starting with
`tools/run_gpu.sh --small`. AMD MFMA correctness must pass before accepting
performance results. AMD execution and speedup claims remain pending.

## Access
Any ROCm 6.x host with a CDNA3/CDNA4 GPU (gfx942 / gfx950) works. One option
is the AMD Developer Cloud or AMD AI Developer Program credits (MI300X
instances). Account sign-up has to be done by the account owner.

## One command
```sh
git clone https://github.com/kavasserirocks/tcsar && cd tcsar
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

## What the first session must establish
1. **MFMA lane layout:** the `tcfft_device_test` matrix rows (`mma`) pass on
   gfx942. (Verified on gfx950/MI355X on 2026-11-28; gfx942 still pending.)
2. **K3 headline:** fused range compression vs hipFFT/rocFFT pipelines
   (`k3_bench.jsonl`, `speedup_vs_best_vendor`).
3. **tceig headline:** fused phase linking vs hipBLAS + hipSOLVER
   `CheevjBatched` (`tceig_bench.jsonl`). On AMD the vendor eigensolver has no
   n ≤ 32 limit, so N = 48/64 get a real comparison.
   `tceig_profile.txt` gives the per-phase breakdown on CDNA.
4. **Resource usage:** `build_*.log` lists VGPR/AGPR/scratch per kernel
   (`-Rpass-analysis=kernel-resource-usage`). Any scratch use on the matrix
   path is a tuning target. For tceig, check VGPRs: the stub build shows
   about 200+ (one wave per SIMD).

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
