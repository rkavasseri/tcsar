# Status / where to resume (2026-11-28)

**Objectives (docs/DESIGN.md):** fused radar kernels on AMD, measured
against rocFFT/hipFFT, rocSOLVER and MAGMA. NVIDIA is correctness CI.
Build order: K3, RDA azimuth, tceig, back-projection.

| Item | State |
|---|---|
| K3 fused range compression | **Done, criterion met** (≥1.5×): 1.53–1.84× vs best hipFFT pipeline on gfx942 and gfx950 |
| RDA azimuth (src/rda_azimuth) | v1 correct (gfx950 4/4; gfx942 re-run pending after the FP64-shift fix). **Speed: 1.01–1.11× only.** RCMC gather dominates; fusing the IFFT alone is not enough. Next: fuse the forward FFT too, or a cheaper RCMC |
| tceig E1 | Met for N = 16–64. N = 128 open (storage layout) |
| tceig E2 | 2.0–14.4× vs the best rocSOLVER solver (heevj or heevx) on gfx942 and gfx950. MAGMA not on the image, so not measured |
| Back-projection K8 (src/backprojection) | v1 built: naive FP64 and tiled FP32-differential kernels. Host and T4 device pass (tiled 2.4e-6 vs long-double reference, all targets focused). T4: tiled 57 Gbp/s, 21× over naive. AMD pending |
| Back-projection K4 (matrix-core butterfly) | Not started (next) |
| MFMA verification | gfx942 (MI325X) and gfx950 (MI355X): all tcfft matrix rows pass |

**Next steps:**
1. Decide on RDA azimuth v2, i.e. whether to make it a real fusion win:
   - fuse the forward azimuth FFT too, with transpose-aware tiling;
   - or stage the RCMC neighbourhood in LDS;
   - plus a gfx942 correctness re-run.
2. AMD run of K8 (in run_gpu.sh), then K4 design: low-rank butterfly on
   matrix cores, and the M5 crossover versus K8.
3. MAGMA baseline when a host has it installed.

**AMD runs:** automated orchestrator (poll `/v2/sizes`, create, run
`tools/run_gpu.sh`, collect, destroy). See docs/AMD_RUN.md.

**Deferred on purpose (tuning, not milestones):**
- tceig convergence acceleration,
- the NVIDIA re-check of the low-register tceig variants.
