# tcfft accuracy (F1: vector-unit path)

Guarantee for every size N = 2^4..2^12, FP32 and FP64, forward and inverse,
measured against an independent long-double radix-2 reference (itself checked
against an O(N^2) DFT):

| Metric | Bound | Worst measured (host emulation) |
|---|---|---|
| normwise relative L2 error | ≤ 0.5 · ε · log2 N | 0.28 · ε · log2 N |
| max abs error / max abs output | ≤ 1.0 · ε · log2 N | 0.44 · ε · log2 N |

ε is the format's machine epsilon (FP32 1.19e-7, FP64 2.22e-16). The test
fails if any case breaks a bound. Input families: uniform-phase random,
log-uniform magnitude spanning 120 dB, single tone, impulse, LFM chirp; 3 seeds
× 3 batches each, across ElementsPerThread ∈ {4, 8, 16} and single-thread
FFTs.

Phase error is reported over bins with |X| ≥ 1e-3 · max|X|. The largest values
come from low-magnitude bins of the chirp and random inputs, where the phase is
weakly determined.

**Status of rows:** the numbers below come from host emulation, which runs
the exact per-thread stage functions the device runs. Twiddles there come from
libm instead of device `sincospi[f]`, so a device column is still required:
run `tcfft/tools/colab_device_test.py` (CUDA) or the HIP CTest target on
gfx942. Coherent vs. random error splitting and dynamic-range headroom
arrive with the reduced-precision formats in F2, where they matter.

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
