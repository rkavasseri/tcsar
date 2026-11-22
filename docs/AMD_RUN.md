# Running on AMD (MI300X / MI350-class)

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
   gfx942. Until now this was compile-checked only.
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
