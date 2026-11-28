# Status / where to resume (2026-11-28)

**Objectives (docs/DESIGN.md):** fused radar kernels on AMD, measured
against rocFFT/hipFFT, rocSOLVER and MAGMA. NVIDIA is correctness CI.
Build order: K3, RDA azimuth, tceig, back-projection.

| Item | State |
|---|---|
| K3 fused range compression | Done. MI355X 1.5–1.8×, MI325X 1.55–1.84× vs best hipFFT pipeline |
| RDA azimuth (src/rda_azimuth) | v1 built; host 3/3, T4 device 4/4. Benchmark pending (T4 rerun after coefficient precompute; AMD not run) |
| tceig E1 | Met for N = 16–64. N = 128 open (storage layout) |
| tceig E2 | Matrix-core HERK done, 3–37× vs hipSOLVER heevjBatched. MAGMA not measured. rocSOLVER heevx partial-spectrum baseline wired in the bench (next AMD run) |
| Back-projection K8 / K4 | Not started (next after RDA) |
| MFMA verification | gfx942 (MI325X) and gfx950 (MI355X): all tcfft matrix rows pass |

**Next steps:**
1. Record the RDA T4 bench numbers (rerun if the results are missing:
   `src/rda_azimuth/bench`).
2. On the next AMD slot, run `tools/run_gpu.sh`. It covers K3, tceig (incl.
   the heevx baseline and FP16x3 with the register Jacobi) and RDA azimuth.
   - Capacity on DigitalOcean appears and disappears within minutes: poll
     `/v2/sizes`, then create.
   - The image needs `export PATH=/opt/rocm/bin:$PATH`; `remote_run.sh` does
     this.
3. Then back-projection (K8 baseline, then K4).

**Deferred on purpose (tuning, not milestones):**
- tceig convergence acceleration,
- the NVIDIA re-check of the low-register tceig variants.
