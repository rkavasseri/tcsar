# tcfft accuracy

## F2: matrix path (Tensor Cores / Matrix Cores), N = 256..4096

Radix-16 stages run as complex 16×16×16 GEMMs with per-tile power-of-two
block floating point (BFP). Bounds are normwise against the long-double
reference, as `c · u · log2 N`, with u the FP32 unit (2^-23) for FP16x3 so
the numbers compare directly with FP32:

| Prec | u | rel L2 bound | rel max bound | Host emulation worst rel L2 | Tesla T4 worst rel L2 |
|---|---|---|---|---|---|
| FP32 (vector, reference) | 2^-23 | 0.5 | 1.0 | 1.2e-7 | 1.2e-7 |
| **FP16x3** | 2^-23 | 0.5 | 0.75 | 2.2e-7 (0.20 u·lgN) | 3.0e-7 (0.26 u·lgN) |
| BF16x3 | 2^-16 | 0.15 | 0.25 | 5.8e-6 (0.07 u·lgN) | not run (needs sm_80+) |
| FP16 | 2^-11 | 0.25 | 0.35 | 4.1e-4 (0.12 u·lgN) | 4.1e-4 (0.09 u·lgN) |
| BF16 | 2^-8 | 0.25 | 0.35 | 3.8e-3 (0.14 u·lgN) | not run (needs sm_80+) |

Bounds are set to roughly 2× the measured worst case across all input
families (random, 120 dB log-magnitude, tone, impulse, chirp), both
directions, and every size.

Findings:
- **FP16x3 is 1.5–2.5× FP32 error** on the T4 (host emulation 1.6–1.8×).
  The design's "within 2× FP32" target holds in emulation but not at every
  size on hardware. The extra hardware error comes from the tensor cores'
  fp32 accumulation, which does not round to nearest. It is still 2–3× more
  accurate than the earlier `tensar` split-FP16 FFT (4.8–7e-7). The gain
  comes from per-tile BFP, accurate `sincospi` twiddles (no fast-math), and
  keeping both cross terms.
- **BF16x3 cannot reach FP32 equivalence.** Two bf16 pieces carry about 16
  significand bits, so the error is about 5e-6. FP32 equivalence with BF16
  needs more pieces (a ×6/×9 scheme). This matters for CDNA4, which has no
  TF32 path.
- **Plain FP16 holds the 120 dB inputs only because of BFP.** Every tile is
  scaled to max < 1 before rounding.
- The fused forward→multiply→inverse kernel written outside the library
  works on the matrix path through `get`/`set`. On the T4 it reaches rel L2
  3.7e-7 for FP16x3, against 1.6e-7 for FP32.

### Throughput on Tesla T4 (2^24 points per call, out of place, median of 25)

| N | cuFFT FP32 | tcfft FP32 (vector) | tcfft FP16x3 | tcfft FP16 |
|---|---|---|---|---|
| 256 | 1.14 ms (235 GB/s) | **1.03×** | 0.82× | **1.04×** |
| 512 | 1.14 ms | **1.03×** | 0.86× | 0.95× |
| 1024 | 1.18 ms | **1.03×** | 0.82× | 0.94× |
| 2048 | 1.17 ms | **1.06×** | 0.77× | 0.78× |
| 4096 | 1.16 ms | 0.96× | 0.59× | 0.70× |

The matrix-path columns use the tuned defaults now in the library (best of
the occupancy sweep in `results/t4_tune_matrix.jsonl`). The correctness
sweep ran with the earlier defaults; tile arithmetic does not depend on the
wave layout, and host emulation covers the new layouts.

**F2's speed criterion ("beats rocFFT on batched sizes ≤ 4096") is not met on
the T4, and the reason is structural.** Batched standalone FFTs are
memory-bound: cuFFT and the FP32 vector path both run at ~235–242 GB/s,
near the T4's practical bandwidth. Matrix units only reduce arithmetic
time. FP16x3 adds 12 MMAs per tile plus split and scale work, and its LDS
footprint (16 bytes/point) limits occupancy, which hurts most at N = 4096.
The matrix path can only pay off when the FFT is fused with enough
arithmetic to make the kernel compute-bound (F3, and K3/K4 downstream), or
on parts with a much higher matrix-to-bandwidth ratio (MI300X, H100). Both
still need measuring.

Raw data: `results/t4_bench_cufft.jsonl`, `results/t4_tune_matrix.jsonl`,
`results/t4_device_test.txt` (170 device checks, all pass; 58 kernels,
≤ 96 registers, no spills or local memory).

**AMD:** the MFMA backend (`v_mfma_f32_16x16x16_{f16,bf16}`) compiles for
gfx942/gfx950 (`tools/codegen_check.sh`) but has **not run**. Its lane
layout follows the CDNA3 ISA's 16×16×16 description and must be confirmed
on hardware.

---

## F1: vector path

Guarantee for every size N = 2^4..2^12, FP32 and FP64, forward and inverse,
measured against an independent long-double radix-2 reference (itself checked
against an O(N^2) DFT):

| Metric | Bound | Worst, host emulation | Worst, Tesla T4 (sm_75) |
|---|---|---|---|
| normwise relative L2 error | ≤ 0.5 · ε · log2 N | 0.28 · ε · log2 N | 0.23 · ε · log2 N |
| max abs error / max abs output | ≤ 1.0 · ε · log2 N | 0.44 · ε · log2 N | 0.37 · ε · log2 N |

ε is the format's machine epsilon (FP32 1.19e-7, FP64 2.22e-16). The test
fails if any case breaks a bound. Input families: uniform-phase random,
log-uniform magnitude spanning 120 dB, single tone, impulse, LFM chirp; 3 seeds
× 3 batches each, across ElementsPerThread ∈ {4, 8, 16} and single-thread
FFTs.

Phase error is reported over bins with |X| ≥ 1e-3 · max|X|. The largest values
come from low-magnitude bins of the chirp and random inputs, where the phase is
weakly determined.

**Status:** host emulation runs the exact per-thread stage functions the
device runs, with libm twiddles. The T4 column is the device test
(`tests/device_test.cu`, CUDA 13.0, driver 580.82.07, 2026-11-22): 108 checks
(N = 2^4..2^12 × FP32/FP64 × fwd/inv × random, 120 dB log-magnitude and chirp
inputs, ragged batches) plus the fused forward→multiply→inverse user kernel
(N = 1024, rel L2 1.63e-7). All pass, all 37 kernels at ≤ 72 registers with
no spills. Still pending: gfx942 (wave64) and sm_90 on hardware. Splitting
coherent from random error, and measuring dynamic-range headroom, come with
the reduced-precision formats in F2, where they matter.

## Tesla T4 device results

```
device: Tesla T4, warp/wave size 32
ok   fp32     16 fwd  random       rel_l2=1.06e-07 (0.222 eps*lgN) rel_max=1.40e-07 (0.294 eps*lgN) phase_max=2.58e-06
ok   fp32     16 fwd  logmag120dB  rel_l2=1.09e-07 (0.228 eps*lgN) rel_max=1.76e-07 (0.369 eps*lgN) phase_max=3.39e-06
ok   fp32     16 fwd  chirp        rel_l2=5.89e-08 (0.124 eps*lgN) rel_max=4.87e-08 (0.102 eps*lgN) phase_max=2.60e-07
ok   fp32     32 fwd  random       rel_l2=1.08e-07 (0.181 eps*lgN) rel_max=1.59e-07 (0.266 eps*lgN) phase_max=2.59e-06
ok   fp32     32 fwd  logmag120dB  rel_l2=1.09e-07 (0.182 eps*lgN) rel_max=1.68e-07 (0.281 eps*lgN) phase_max=1.57e-06
ok   fp32     32 fwd  chirp        rel_l2=6.91e-08 (0.116 eps*lgN) rel_max=8.39e-08 (0.141 eps*lgN) phase_max=8.62e-07
ok   fp32     64 fwd  random       rel_l2=9.46e-08 (0.132 eps*lgN) rel_max=1.58e-07 (0.221 eps*lgN) phase_max=2.43e-06
ok   fp32     64 fwd  logmag120dB  rel_l2=9.77e-08 (0.137 eps*lgN) rel_max=1.45e-07 (0.202 eps*lgN) phase_max=3.31e-06
ok   fp32     64 fwd  chirp        rel_l2=7.66e-08 (0.107 eps*lgN) rel_max=1.01e-07 (0.141 eps*lgN) phase_max=9.62e-07
ok   fp32    128 fwd  random       rel_l2=9.78e-08 (0.117 eps*lgN) rel_max=1.44e-07 (0.173 eps*lgN) phase_max=1.74e-06
ok   fp32    128 fwd  logmag120dB  rel_l2=1.03e-07 (0.124 eps*lgN) rel_max=1.56e-07 (0.187 eps*lgN) phase_max=4.96e-06
ok   fp32    128 fwd  chirp        rel_l2=8.54e-08 (0.102 eps*lgN) rel_max=1.15e-07 (0.138 eps*lgN) phase_max=1.41e-06
ok   fp32    256 fwd  random       rel_l2=1.02e-07 (0.107 eps*lgN) rel_max=1.49e-07 (0.156 eps*lgN) phase_max=2.96e-06
ok   fp32    256 fwd  logmag120dB  rel_l2=1.04e-07 (0.109 eps*lgN) rel_max=1.53e-07 (0.161 eps*lgN) phase_max=6.57e-06
ok   fp32    256 fwd  chirp        rel_l2=8.70e-08 (0.091 eps*lgN) rel_max=1.19e-07 (0.125 eps*lgN) phase_max=2.58e-06
ok   fp32    512 fwd  random       rel_l2=1.06e-07 (0.099 eps*lgN) rel_max=1.47e-07 (0.137 eps*lgN) phase_max=7.55e-06
ok   fp32    512 fwd  logmag120dB  rel_l2=1.02e-07 (0.095 eps*lgN) rel_max=1.71e-07 (0.159 eps*lgN) phase_max=3.26e-05
ok   fp32    512 fwd  chirp        rel_l2=1.05e-07 (0.098 eps*lgN) rel_max=1.53e-07 (0.143 eps*lgN) phase_max=5.72e-06
ok   fp32   1024 fwd  random       rel_l2=1.10e-07 (0.092 eps*lgN) rel_max=1.36e-07 (0.114 eps*lgN) phase_max=1.60e-05
ok   fp32   1024 fwd  logmag120dB  rel_l2=1.08e-07 (0.091 eps*lgN) rel_max=1.34e-07 (0.112 eps*lgN) phase_max=8.28e-06
ok   fp32   1024 fwd  chirp        rel_l2=1.06e-07 (0.089 eps*lgN) rel_max=2.00e-07 (0.168 eps*lgN) phase_max=9.11e-06
ok   fp32   2048 fwd  random       rel_l2=1.14e-07 (0.087 eps*lgN) rel_max=1.31e-07 (0.100 eps*lgN) phase_max=3.21e-06
ok   fp32   2048 fwd  logmag120dB  rel_l2=1.14e-07 (0.087 eps*lgN) rel_max=1.32e-07 (0.101 eps*lgN) phase_max=1.23e-05
ok   fp32   2048 fwd  chirp        rel_l2=1.13e-07 (0.086 eps*lgN) rel_max=1.78e-07 (0.136 eps*lgN) phase_max=1.39e-05
ok   fp32   4096 fwd  random       rel_l2=1.21e-07 (0.084 eps*lgN) rel_max=1.59e-07 (0.111 eps*lgN) phase_max=2.01e-05
ok   fp32   4096 fwd  logmag120dB  rel_l2=1.19e-07 (0.083 eps*lgN) rel_max=1.42e-07 (0.099 eps*lgN) phase_max=1.53e-05
ok   fp32   4096 fwd  chirp        rel_l2=1.16e-07 (0.081 eps*lgN) rel_max=2.26e-07 (0.158 eps*lgN) phase_max=2.27e-05
ok   fp32     16 inv  random       rel_l2=1.06e-07 (0.222 eps*lgN) rel_max=1.40e-07 (0.294 eps*lgN) phase_max=2.58e-06
ok   fp32     16 inv  logmag120dB  rel_l2=1.09e-07 (0.228 eps*lgN) rel_max=1.76e-07 (0.369 eps*lgN) phase_max=3.39e-06
ok   fp32     16 inv  chirp        rel_l2=5.89e-08 (0.124 eps*lgN) rel_max=4.87e-08 (0.102 eps*lgN) phase_max=2.60e-07
ok   fp32     32 inv  random       rel_l2=1.08e-07 (0.181 eps*lgN) rel_max=1.59e-07 (0.266 eps*lgN) phase_max=2.59e-06
ok   fp32     32 inv  logmag120dB  rel_l2=1.09e-07 (0.182 eps*lgN) rel_max=1.68e-07 (0.281 eps*lgN) phase_max=1.57e-06
ok   fp32     32 inv  chirp        rel_l2=6.91e-08 (0.116 eps*lgN) rel_max=8.39e-08 (0.141 eps*lgN) phase_max=8.62e-07
ok   fp32     64 inv  random       rel_l2=9.46e-08 (0.132 eps*lgN) rel_max=1.58e-07 (0.221 eps*lgN) phase_max=2.43e-06
ok   fp32     64 inv  logmag120dB  rel_l2=9.77e-08 (0.137 eps*lgN) rel_max=1.45e-07 (0.202 eps*lgN) phase_max=3.31e-06
ok   fp32     64 inv  chirp        rel_l2=7.66e-08 (0.107 eps*lgN) rel_max=1.01e-07 (0.141 eps*lgN) phase_max=9.62e-07
ok   fp32    128 inv  random       rel_l2=9.78e-08 (0.117 eps*lgN) rel_max=1.44e-07 (0.173 eps*lgN) phase_max=1.74e-06
ok   fp32    128 inv  logmag120dB  rel_l2=1.03e-07 (0.124 eps*lgN) rel_max=1.56e-07 (0.187 eps*lgN) phase_max=4.96e-06
ok   fp32    128 inv  chirp        rel_l2=8.54e-08 (0.102 eps*lgN) rel_max=1.15e-07 (0.138 eps*lgN) phase_max=1.41e-06
ok   fp32    256 inv  random       rel_l2=1.02e-07 (0.107 eps*lgN) rel_max=1.49e-07 (0.156 eps*lgN) phase_max=2.96e-06
ok   fp32    256 inv  logmag120dB  rel_l2=1.04e-07 (0.109 eps*lgN) rel_max=1.53e-07 (0.161 eps*lgN) phase_max=6.57e-06
ok   fp32    256 inv  chirp        rel_l2=8.70e-08 (0.091 eps*lgN) rel_max=1.19e-07 (0.125 eps*lgN) phase_max=2.58e-06
ok   fp32    512 inv  random       rel_l2=1.06e-07 (0.099 eps*lgN) rel_max=1.47e-07 (0.137 eps*lgN) phase_max=7.55e-06
ok   fp32    512 inv  logmag120dB  rel_l2=1.02e-07 (0.095 eps*lgN) rel_max=1.71e-07 (0.159 eps*lgN) phase_max=3.26e-05
ok   fp32    512 inv  chirp        rel_l2=1.05e-07 (0.098 eps*lgN) rel_max=1.53e-07 (0.143 eps*lgN) phase_max=5.72e-06
ok   fp32   1024 inv  random       rel_l2=1.10e-07 (0.092 eps*lgN) rel_max=1.36e-07 (0.114 eps*lgN) phase_max=1.60e-05
ok   fp32   1024 inv  logmag120dB  rel_l2=1.08e-07 (0.091 eps*lgN) rel_max=1.34e-07 (0.112 eps*lgN) phase_max=8.28e-06
ok   fp32   1024 inv  chirp        rel_l2=1.06e-07 (0.089 eps*lgN) rel_max=2.00e-07 (0.168 eps*lgN) phase_max=9.11e-06
ok   fp32   2048 inv  random       rel_l2=1.14e-07 (0.087 eps*lgN) rel_max=1.31e-07 (0.100 eps*lgN) phase_max=3.21e-06
ok   fp32   2048 inv  logmag120dB  rel_l2=1.14e-07 (0.087 eps*lgN) rel_max=1.32e-07 (0.101 eps*lgN) phase_max=1.23e-05
ok   fp32   2048 inv  chirp        rel_l2=1.13e-07 (0.086 eps*lgN) rel_max=1.78e-07 (0.136 eps*lgN) phase_max=1.39e-05
ok   fp32   4096 inv  random       rel_l2=1.21e-07 (0.084 eps*lgN) rel_max=1.59e-07 (0.111 eps*lgN) phase_max=2.01e-05
ok   fp32   4096 inv  logmag120dB  rel_l2=1.19e-07 (0.083 eps*lgN) rel_max=1.42e-07 (0.099 eps*lgN) phase_max=1.53e-05
ok   fp32   4096 inv  chirp        rel_l2=1.16e-07 (0.081 eps*lgN) rel_max=2.26e-07 (0.158 eps*lgN) phase_max=2.27e-05
ok   fp64     16 fwd  random       rel_l2=1.90e-16 (0.214 eps*lgN) rel_max=3.07e-16 (0.346 eps*lgN) phase_max=5.72e-15
ok   fp64     16 fwd  logmag120dB  rel_l2=1.90e-16 (0.214 eps*lgN) rel_max=3.09e-16 (0.348 eps*lgN) phase_max=8.10e-15
ok   fp64     16 fwd  chirp        rel_l2=9.28e-17 (0.105 eps*lgN) rel_max=7.26e-17 (0.082 eps*lgN) phase_max=3.88e-16
ok   fp64     32 fwd  random       rel_l2=1.95e-16 (0.176 eps*lgN) rel_max=2.62e-16 (0.236 eps*lgN) phase_max=1.28e-14
ok   fp64     32 fwd  logmag120dB  rel_l2=2.13e-16 (0.192 eps*lgN) rel_max=3.38e-16 (0.304 eps*lgN) phase_max=4.94e-15
ok   fp64     32 fwd  chirp        rel_l2=1.18e-16 (0.106 eps*lgN) rel_max=1.30e-16 (0.117 eps*lgN) phase_max=8.61e-16
ok   fp64     64 fwd  random       rel_l2=1.78e-16 (0.134 eps*lgN) rel_max=2.70e-16 (0.203 eps*lgN) phase_max=9.31e-15
ok   fp64     64 fwd  logmag120dB  rel_l2=1.83e-16 (0.137 eps*lgN) rel_max=2.67e-16 (0.200 eps*lgN) phase_max=6.81e-15
ok   fp64     64 fwd  chirp        rel_l2=1.31e-16 (0.098 eps*lgN) rel_max=1.61e-16 (0.121 eps*lgN) phase_max=1.94e-15
ok   fp64    128 fwd  random       rel_l2=1.78e-16 (0.114 eps*lgN) rel_max=2.75e-16 (0.177 eps*lgN) phase_max=4.90e-15
ok   fp64    128 fwd  logmag120dB  rel_l2=1.88e-16 (0.121 eps*lgN) rel_max=2.42e-16 (0.156 eps*lgN) phase_max=1.47e-14
ok   fp64    128 fwd  chirp        rel_l2=1.60e-16 (0.103 eps*lgN) rel_max=2.07e-16 (0.133 eps*lgN) phase_max=4.29e-15
ok   fp64    256 fwd  random       rel_l2=1.87e-16 (0.105 eps*lgN) rel_max=2.73e-16 (0.153 eps*lgN) phase_max=4.37e-15
ok   fp64    256 fwd  logmag120dB  rel_l2=1.94e-16 (0.109 eps*lgN) rel_max=2.92e-16 (0.164 eps*lgN) phase_max=1.19e-14
ok   fp64    256 fwd  chirp        rel_l2=1.74e-16 (0.098 eps*lgN) rel_max=2.28e-16 (0.129 eps*lgN) phase_max=6.09e-15
ok   fp64    512 fwd  random       rel_l2=1.97e-16 (0.099 eps*lgN) rel_max=2.53e-16 (0.127 eps*lgN) phase_max=8.46e-15
ok   fp64    512 fwd  logmag120dB  rel_l2=1.94e-16 (0.097 eps*lgN) rel_max=2.55e-16 (0.128 eps*lgN) phase_max=2.73e-14
ok   fp64    512 fwd  chirp        rel_l2=1.84e-16 (0.092 eps*lgN) rel_max=2.74e-16 (0.137 eps*lgN) phase_max=8.92e-15
ok   fp64   1024 fwd  random       rel_l2=2.02e-16 (0.091 eps*lgN) rel_max=2.75e-16 (0.124 eps*lgN) phase_max=6.07e-14
ok   fp64   1024 fwd  logmag120dB  rel_l2=2.01e-16 (0.090 eps*lgN) rel_max=2.67e-16 (0.120 eps*lgN) phase_max=2.32e-14
ok   fp64   1024 fwd  chirp        rel_l2=1.98e-16 (0.089 eps*lgN) rel_max=3.30e-16 (0.149 eps*lgN) phase_max=1.51e-14
ok   fp64   2048 fwd  random       rel_l2=2.16e-16 (0.088 eps*lgN) rel_max=2.46e-16 (0.101 eps*lgN) phase_max=1.27e-14
ok   fp64   2048 fwd  logmag120dB  rel_l2=2.11e-16 (0.086 eps*lgN) rel_max=2.39e-16 (0.098 eps*lgN) phase_max=2.68e-14
ok   fp64   2048 fwd  chirp        rel_l2=2.09e-16 (0.086 eps*lgN) rel_max=3.54e-16 (0.145 eps*lgN) phase_max=2.58e-14
ok   fp64   4096 fwd  random       rel_l2=2.24e-16 (0.084 eps*lgN) rel_max=2.65e-16 (0.099 eps*lgN) phase_max=1.98e-14
ok   fp64   4096 fwd  logmag120dB  rel_l2=2.21e-16 (0.083 eps*lgN) rel_max=2.87e-16 (0.108 eps*lgN) phase_max=1.12e-14
ok   fp64   4096 fwd  chirp        rel_l2=2.19e-16 (0.082 eps*lgN) rel_max=3.45e-16 (0.129 eps*lgN) phase_max=3.89e-14
ok   fp64     16 inv  random       rel_l2=1.88e-16 (0.211 eps*lgN) rel_max=2.85e-16 (0.321 eps*lgN) phase_max=9.58e-15
ok   fp64     16 inv  logmag120dB  rel_l2=1.72e-16 (0.194 eps*lgN) rel_max=3.09e-16 (0.348 eps*lgN) phase_max=8.10e-15
ok   fp64     16 inv  chirp        rel_l2=8.04e-17 (0.091 eps*lgN) rel_max=7.26e-17 (0.082 eps*lgN) phase_max=2.90e-16
ok   fp64     32 inv  random       rel_l2=1.84e-16 (0.166 eps*lgN) rel_max=2.45e-16 (0.221 eps*lgN) phase_max=1.10e-14
ok   fp64     32 inv  logmag120dB  rel_l2=1.81e-16 (0.163 eps*lgN) rel_max=2.66e-16 (0.239 eps*lgN) phase_max=4.94e-15
ok   fp64     32 inv  chirp        rel_l2=1.11e-16 (0.100 eps*lgN) rel_max=1.50e-16 (0.135 eps*lgN) phase_max=1.13e-15
ok   fp64     64 inv  random       rel_l2=1.77e-16 (0.133 eps*lgN) rel_max=2.65e-16 (0.199 eps*lgN) phase_max=6.42e-15
ok   fp64     64 inv  logmag120dB  rel_l2=1.86e-16 (0.140 eps*lgN) rel_max=2.65e-16 (0.199 eps*lgN) phase_max=4.99e-15
ok   fp64     64 inv  chirp        rel_l2=1.33e-16 (0.100 eps*lgN) rel_max=1.61e-16 (0.121 eps*lgN) phase_max=2.39e-15
ok   fp64    128 inv  random       rel_l2=1.91e-16 (0.123 eps*lgN) rel_max=2.62e-16 (0.169 eps*lgN) phase_max=4.43e-15
ok   fp64    128 inv  logmag120dB  rel_l2=1.87e-16 (0.120 eps*lgN) rel_max=2.61e-16 (0.168 eps*lgN) phase_max=5.10e-15
ok   fp64    128 inv  chirp        rel_l2=1.60e-16 (0.103 eps*lgN) rel_max=2.28e-16 (0.147 eps*lgN) phase_max=4.42e-15
ok   fp64    256 inv  random       rel_l2=1.90e-16 (0.107 eps*lgN) rel_max=2.38e-16 (0.134 eps*lgN) phase_max=7.54e-15
ok   fp64    256 inv  logmag120dB  rel_l2=1.94e-16 (0.109 eps*lgN) rel_max=2.98e-16 (0.168 eps*lgN) phase_max=2.97e-14
ok   fp64    256 inv  chirp        rel_l2=1.73e-16 (0.097 eps*lgN) rel_max=2.38e-16 (0.134 eps*lgN) phase_max=5.99e-15
ok   fp64    512 inv  random       rel_l2=1.97e-16 (0.099 eps*lgN) rel_max=2.49e-16 (0.125 eps*lgN) phase_max=4.23e-14
ok   fp64    512 inv  logmag120dB  rel_l2=2.04e-16 (0.102 eps*lgN) rel_max=2.45e-16 (0.123 eps*lgN) phase_max=6.53e-14
ok   fp64    512 inv  chirp        rel_l2=1.86e-16 (0.093 eps*lgN) rel_max=2.88e-16 (0.144 eps*lgN) phase_max=1.11e-14
ok   fp64   1024 inv  random       rel_l2=2.07e-16 (0.093 eps*lgN) rel_max=2.49e-16 (0.112 eps*lgN) phase_max=1.36e-14
ok   fp64   1024 inv  logmag120dB  rel_l2=2.03e-16 (0.091 eps*lgN) rel_max=2.53e-16 (0.114 eps*lgN) phase_max=2.24e-14
ok   fp64   1024 inv  chirp        rel_l2=1.94e-16 (0.087 eps*lgN) rel_max=2.94e-16 (0.132 eps*lgN) phase_max=2.15e-14
ok   fp64   2048 inv  random       rel_l2=2.15e-16 (0.088 eps*lgN) rel_max=2.25e-16 (0.092 eps*lgN) phase_max=8.90e-15
ok   fp64   2048 inv  logmag120dB  rel_l2=2.12e-16 (0.087 eps*lgN) rel_max=2.71e-16 (0.111 eps*lgN) phase_max=1.46e-14
ok   fp64   2048 inv  chirp        rel_l2=2.06e-16 (0.085 eps*lgN) rel_max=3.52e-16 (0.144 eps*lgN) phase_max=2.44e-14
ok   fp64   4096 inv  random       rel_l2=2.26e-16 (0.085 eps*lgN) rel_max=2.88e-16 (0.108 eps*lgN) phase_max=3.10e-14
ok   fp64   4096 inv  logmag120dB  rel_l2=2.24e-16 (0.084 eps*lgN) rel_max=2.68e-16 (0.101 eps*lgN) phase_max=1.67e-14
ok   fp64   4096 inv  chirp        rel_l2=2.18e-16 (0.082 eps*lgN) rel_max=4.06e-16 (0.152 eps*lgN) phase_max=3.48e-14
ok   fused fwd->multiply->inv in one user kernel, N=1024 batch=13: rel_l2=1.63e-07
```

## Host-emulation results (default layout, ElementsPerThread = 8)

```
fp32     16 fwd  ept=8  rel_l2=9.75e-08 (0.204 eps*lgN) rel_max=1.42e-07 (0.298 eps*lgN) phase_max=4.60e-07 phase_rms=1.23e-07
fp32     32 fwd  ept=8  rel_l2=9.28e-08 (0.156 eps*lgN) rel_max=1.08e-07 (0.181 eps*lgN) phase_max=2.40e-06 phase_rms=4.28e-07
fp32     64 fwd  ept=8  rel_l2=9.53e-08 (0.133 eps*lgN) rel_max=1.22e-07 (0.170 eps*lgN) phase_max=1.42e-06 phase_rms=2.53e-07
fp32    128 fwd  ept=8  rel_l2=9.90e-08 (0.119 eps*lgN) rel_max=1.55e-07 (0.185 eps*lgN) phase_max=1.77e-06 phase_rms=4.17e-07
fp32    256 fwd  ept=8  rel_l2=1.07e-07 (0.112 eps*lgN) rel_max=1.83e-07 (0.192 eps*lgN) phase_max=7.58e-06 phase_rms=6.93e-07
fp32    512 fwd  ept=8  rel_l2=1.06e-07 (0.099 eps*lgN) rel_max=1.53e-07 (0.143 eps*lgN) phase_max=3.05e-05 phase_rms=1.36e-06
fp32   1024 fwd  ept=8  rel_l2=1.10e-07 (0.093 eps*lgN) rel_max=1.43e-07 (0.120 eps*lgN) phase_max=9.11e-06 phase_rms=1.64e-06
fp32   2048 fwd  ept=8  rel_l2=1.15e-07 (0.088 eps*lgN) rel_max=1.85e-07 (0.141 eps*lgN) phase_max=2.13e-05 phase_rms=2.41e-06
fp32   4096 fwd  ept=8  rel_l2=1.22e-07 (0.085 eps*lgN) rel_max=2.16e-07 (0.151 eps*lgN) phase_max=2.53e-05 phase_rms=3.69e-06
fp32     16 inv  ept=8  rel_l2=9.75e-08 (0.204 eps*lgN) rel_max=1.42e-07 (0.298 eps*lgN) phase_max=4.60e-07 phase_rms=1.23e-07
fp32     32 inv  ept=8  rel_l2=9.28e-08 (0.156 eps*lgN) rel_max=1.08e-07 (0.181 eps*lgN) phase_max=2.40e-06 phase_rms=4.28e-07
fp32     64 inv  ept=8  rel_l2=9.53e-08 (0.133 eps*lgN) rel_max=1.22e-07 (0.170 eps*lgN) phase_max=1.42e-06 phase_rms=2.53e-07
fp32    128 inv  ept=8  rel_l2=9.90e-08 (0.119 eps*lgN) rel_max=1.55e-07 (0.185 eps*lgN) phase_max=1.77e-06 phase_rms=4.17e-07
fp32    256 inv  ept=8  rel_l2=1.07e-07 (0.112 eps*lgN) rel_max=1.83e-07 (0.192 eps*lgN) phase_max=7.58e-06 phase_rms=6.93e-07
fp32    512 inv  ept=8  rel_l2=1.06e-07 (0.099 eps*lgN) rel_max=1.53e-07 (0.143 eps*lgN) phase_max=3.05e-05 phase_rms=1.36e-06
fp32   1024 inv  ept=8  rel_l2=1.10e-07 (0.093 eps*lgN) rel_max=1.43e-07 (0.120 eps*lgN) phase_max=9.11e-06 phase_rms=1.64e-06
fp32   2048 inv  ept=8  rel_l2=1.15e-07 (0.088 eps*lgN) rel_max=1.85e-07 (0.141 eps*lgN) phase_max=2.13e-05 phase_rms=2.41e-06
fp32   4096 inv  ept=8  rel_l2=1.22e-07 (0.085 eps*lgN) rel_max=2.16e-07 (0.151 eps*lgN) phase_max=2.53e-05 phase_rms=3.69e-06
fp64     16 fwd  ept=8  rel_l2=1.75e-16 (0.197 eps*lgN) rel_max=3.02e-16 (0.340 eps*lgN) phase_max=9.62e-16 phase_rms=2.86e-16
fp64     32 fwd  ept=8  rel_l2=2.28e-16 (0.205 eps*lgN) rel_max=3.64e-16 (0.328 eps*lgN) phase_max=7.34e-15 phase_rms=1.32e-15
fp64     64 fwd  ept=8  rel_l2=2.75e-16 (0.206 eps*lgN) rel_max=5.14e-16 (0.385 eps*lgN) phase_max=4.72e-15 phase_rms=7.89e-16
fp64    128 fwd  ept=8  rel_l2=4.21e-16 (0.271 eps*lgN) rel_max=4.11e-16 (0.264 eps*lgN) phase_max=7.46e-15 phase_rms=1.14e-15
fp64    256 fwd  ept=8  rel_l2=4.20e-16 (0.236 eps*lgN) rel_max=5.40e-16 (0.304 eps*lgN) phase_max=1.44e-14 phase_rms=1.89e-15
fp64    512 fwd  ept=8  rel_l2=4.13e-16 (0.206 eps*lgN) rel_max=6.55e-16 (0.328 eps*lgN) phase_max=2.77e-14 phase_rms=2.94e-15
fp64   1024 fwd  ept=8  rel_l2=3.84e-16 (0.173 eps*lgN) rel_max=5.98e-16 (0.269 eps*lgN) phase_max=2.76e-14 phase_rms=4.64e-15
fp64   2048 fwd  ept=8  rel_l2=4.41e-16 (0.181 eps*lgN) rel_max=7.57e-16 (0.310 eps*lgN) phase_max=5.45e-14 phase_rms=6.57e-15
fp64   4096 fwd  ept=8  rel_l2=4.81e-16 (0.180 eps*lgN) rel_max=9.36e-16 (0.351 eps*lgN) phase_max=6.61e-14 phase_rms=9.67e-15
fp64     16 inv  ept=8  rel_l2=1.59e-16 (0.179 eps*lgN) rel_max=2.55e-16 (0.287 eps*lgN) phase_max=8.81e-16 phase_rms=2.65e-16
fp64     32 inv  ept=8  rel_l2=3.08e-16 (0.278 eps*lgN) rel_max=3.83e-16 (0.345 eps*lgN) phase_max=7.01e-15 phase_rms=1.25e-15
fp64     64 inv  ept=8  rel_l2=3.17e-16 (0.238 eps*lgN) rel_max=4.25e-16 (0.319 eps*lgN) phase_max=3.73e-15 phase_rms=9.96e-16
fp64    128 inv  ept=8  rel_l2=3.78e-16 (0.243 eps*lgN) rel_max=6.85e-16 (0.441 eps*lgN) phase_max=1.06e-14 phase_rms=1.16e-15
fp64    256 inv  ept=8  rel_l2=3.91e-16 (0.220 eps*lgN) rel_max=4.64e-16 (0.261 eps*lgN) phase_max=1.66e-14 phase_rms=1.80e-15
fp64    512 inv  ept=8  rel_l2=4.00e-16 (0.200 eps*lgN) rel_max=5.07e-16 (0.254 eps*lgN) phase_max=3.09e-14 phase_rms=2.96e-15
fp64   1024 inv  ept=8  rel_l2=3.59e-16 (0.162 eps*lgN) rel_max=5.98e-16 (0.269 eps*lgN) phase_max=2.41e-14 phase_rms=4.52e-15
fp64   2048 inv  ept=8  rel_l2=3.96e-16 (0.162 eps*lgN) rel_max=7.38e-16 (0.302 eps*lgN) phase_max=4.60e-14 phase_rms=6.97e-15
fp64   4096 inv  ept=8  rel_l2=3.86e-16 (0.145 eps*lgN) rel_max=7.20e-16 (0.270 eps*lgN) phase_max=6.89e-14 phase_rms=9.50e-15
```
