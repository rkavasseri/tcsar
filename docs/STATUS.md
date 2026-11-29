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
| Back-projection K4 (matrix-core butterfly) | **K4.0 done** (FP64 reference). **K4.1 done** (GPU FP32, GEMM-shaped levels): matches K4.0 at ratio 1.00, FP32 arithmetic 3–5e-7, 12/12 on T4. Accuracy plateaus from n = 512: the −60 dB config there is (dL = 1, q = 6, r = 36), ~2× K4.0's MAC estimate. **MI355X: K4 (FP32 vector, no MFMA yet) beats K8 tiled at n = 4096: 1.45× (MI355X) and 1.65× (MI325X) at −61.6 dB**; crossover about n ≈ 3k. The levels are MAC-bound at ~4% of FP32 peak, which is exactly what K4.2 (MFMA) targets. See src/backprojection/k4/K4_1_RESULTS.md §3b |
| MFMA verification | gfx942 (MI325X) and gfx950 (MI355X): all tcfft matrix rows pass |

**Next steps:**
1. Decide on RDA azimuth v2, i.e. whether to make it a real fusion win:
   - fuse the forward azimuth FFT too, with transpose-aware tiling;
   - or stage the RCMC neighbourhood in LDS;
   - plus a gfx942 correctness re-run.
2. K4: first AMD timing of K4.1 (needs an approved run). Then K4.2:
   - FP32-offset phases per unit (the dominant cost);
   - MFMA for the r × 4r / r × r products, with r = 36 padded to 48 for
     −60 dB and r = 16 for −58 dB.
   Then the M5 crossover vs K8 tiled (400–525 Gbp/s on AMD).
3. MAGMA baseline when a host has it installed.

**AMD runs:** automated orchestrator (poll `/v2/sizes`, create, run
`tools/run_gpu.sh`, collect, destroy). See docs/AMD_RUN.md.

**Deferred on purpose (tuning, not milestones):**
- tceig convergence acceleration,
- the NVIDIA re-check of the low-register tceig variants.
