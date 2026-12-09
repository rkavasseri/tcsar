# Status and roadmap (2026-11-30)

**Goal (docs/DESIGN.md):** fused radar and InSAR kernels on AMD Instinct GPUs,
measured against rocFFT/hipFFT, rocSOLVER/hipSOLVER, MAGMA and dolphin. NVIDIA
(T4) is used for correctness CI. All numbers below are from committed raw
results in `results/` and the per-library `results/` folders.

| Item | State |
|---|---|
| K3 fused range compression (`src/k3_fastconv`) | **Done.** 1.53–1.84× vs the best hipFFT pipeline on gfx942 and gfx950 |
| tceig fused phase linking (`tceig`) | **Done for N = 16–64.** vs MAGMA 2.10: 1.06–9.6× (MI325X), 1.2–10.6× (MI355X); vs hipSOLVER `heevj`: 2–40×; vs rocSOLVER `heevx`: 2–30×. vs dolphin at common p99 phase-error budgets (MI300X VF, 2026-12-09): 1.6–3.4× at low coherence, 1.3–3.6× on the Long Beach Sentinel-1 stack, 0.54–0.79× (dolphin faster) at moderate coherence; optional leading-eigenvalue guard (`Certify<true>`). N = 128 open (storage layout) |
| Back-projection K8 (`src/backprojection`) | **Done (baseline).** Tiled: 366–401 Gbp/s (MI325X), 489–525 Gbp/s (MI355X) |
| Back-projection K4 (Chebyshev butterfly) | **K4.1 done** (GEMM-shaped levels, FP32 with exact offset phases): 1.45× (MI355X) and 1.65× (MI325X) over K8 at n = 4096, −61.6 dB; crossover about n ≈ 3k. Levels run at ~4% of FP32 peak, which K4.2 (MFMA levels) targets |
| RDA azimuth (`src/rda_azimuth`) | Correct on gfx942 and gfx950; **0.84–1.11× vs vendor, not a speedup.** The RCMC gather dominates |
| tcfft matrix-core stages | All MFMA rows pass on gfx942 and gfx950 |

## Next
1. K4.2: MFMA for the per-level r × 4r / r × r products (r = 36 padded to 48
   for −60 dB).
2. tceig: N = 128 storage; convergence acceleration at low coherence
   (Chebyshev filtering or a larger basis); an EMI variant.
3. RDA azimuth v2: fuse the forward azimuth FFT with transpose-aware tiling,
   or stage the RCMC neighbourhood in LDS.

## How AMD runs are done
`tools/run_gpu.sh` on a single-GPU ROCm host; see docs/AMD_RUN.md.
