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
3. Builds the tcfft and K3 device tests (with BF16 on MFMA parts) and the K3
   benchmark (`-lhipfft`).
4. Runs correctness first, and benchmarks only if every check passes.
5. Writes results to `results/amd/<host>_<arch>_<date>/`.

Needs `hipcc`, hipFFT (`/opt/rocm/lib/libhipfft.so`) and about 6 GB of
device memory for the full sizes.

## What the first session must establish
1. **MFMA lane layout:** the `tcfft_device_test` matrix rows (`mma`) pass on
   gfx942. Until now this was compile-checked only.
2. **K3 headline:** fused range compression vs hipFFT/rocFFT pipelines
   (`k3_bench.jsonl`, `speedup_vs_best_vendor`).
3. **Resource usage:** `build_*.log` lists VGPR/AGPR/scratch per kernel
   (`-Rpass-analysis=kernel-resource-usage`). Any scratch use on the matrix
   path is a tuning target.

Copy the results directory back, or commit it, so the numbers are recorded
alongside the code.
