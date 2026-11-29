# Status / where to resume (2026-11-28)

**Objectives (docs/DESIGN.md):** fused radar kernels on AMD, measured
against rocFFT/hipFFT, rocSOLVER and MAGMA. NVIDIA is correctness CI.
Build order: K3, RDA azimuth, tceig, back-projection.

| Item | State |
|---|---|
| K3 fused range compression | **Done, criterion met** (≥1.5×): 1.53–1.84× vs best hipFFT pipeline on gfx942 and gfx950 |
| RDA azimuth (src/rda_azimuth) | v1 correct on gfx942 and gfx950 (4/4 each). **Speed: 0.84–1.11× vs vendor, not a win.** RCMC gather dominates; fusing the IFFT alone is not enough. v2 (fuse the forward FFT too, or a cheaper RCMC) is a known gap |
| tceig E1 | Met for N = 16–64. N = 128 open (storage layout) |
| tceig E2 | 2.0–14.4× vs the best rocSOLVER solver (heevj or heevx) on gfx942 and gfx950. MAGMA not on the image, so not measured |
| Back-projection K8 (src/backprojection) | **Done (baseline).** Passes on host, T4, gfx942 and gfx950. Tiled 366–401 Gbp/s (MI325X), 489–525 Gbp/s (MI355X); 1.2–1.5× over naive FP64 on AMD |
| Back-projection K4 (matrix-core butterfly) | Design agreed. **K4.0 done:** FP64 reference butterfly; −60 dB at q ≤ 6 (size-independent); estimated crossover vs K8 n ≈ 900 with matrix cores. GO for K4.1 (GPU FP32), then K4.2 (MFMA) |
| MFMA verification | gfx942 (MI325X) and gfx950 (MI355X): all tcfft matrix rows pass |

**Next steps:**
1. Decide on RDA azimuth v2, i.e. whether to make it a real fusion win:
   - fuse the forward azimuth FFT too, with transpose-aware tiling;
   - or stage the RCMC neighbourhood in LDS;
   - plus a gfx942 correctness re-run.
2. K4.1: GPU FP32 butterfly (one kernel per level), checked against K4.0.
   Then K4.2: child→parent r × r GEMMs on MFMA (r = 16 exact tile, or 25 / 36
   padded). M5 crossover vs K8 tiled (400–525 Gbp/s on AMD).
3. MAGMA baseline when a host has it installed.

**AMD runs:** automated orchestrator (poll `/v2/sizes`, create, run
`tools/run_gpu.sh`, collect, destroy). See docs/AMD_RUN.md.

**Deferred on purpose (tuning, not milestones):**
- tceig convergence acceleration,
- the NVIDIA re-check of the low-register tceig variants.
