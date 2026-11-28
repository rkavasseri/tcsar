# K3: fused fast convolution / range compression

Radar range (pulse) compression, or any long complex FIR, done as overlap-save
in **one kernel**:

```
gather segment (with overlap) -> FFT_N -> x filter spectrum -> IFFT_N -> scatter valid outputs
```

The kernel is built on tcfft's device-callable `Block`. On AMD this cannot be
done with vendor libraries: rocFFT/hipFFT transforms are launched from the
host, so the equivalent pipeline is pad/gather → FFT → multiply → IFFT →
crop/scatter as separate kernels, each a full pass over HBM. K3 makes one
pass. Input is re-read only across segment overlaps.

```cpp
#include <tcsar/fastconv.h>
using K = tcsar::fastconv::compressor<4096, tcfft::FP32>;   // or FP16x3, FP16, ...
K::prepare(d_h, taps, d_hspec);                              // once per filter
tcsar::fastconv::geometry g{nx, /*ny*/ nx, /*offset*/ int(taps) - 1, taps};  // matched-filter alignment
K::run(d_x, nx, d_hspec, d_y, nx, g, rows, stream);
```

Definition (per row, x zero outside [0, nx)):
`y[n] = Σ_k h[k] · x[n + offset − k]`, n ∈ [0, ny). Use `offset = 0, ny = nx + taps − 1`
for full convolution. Use `offset = taps − 1, ny = nx` for matched filtering
with `h = conj(reverse(chirp))`, which puts each peak at its target's sample
index. Requires taps ≤ N. Each segment yields N − taps + 1 outputs, so choose
N ≥ 2·taps where possible.

## Tests
- `tests/host_test.cpp` (CPU emulation) and `tests/device_test.cu` (GPU)
  generate rows of point-target echoes: 5 targets per row with a 60 dB
  amplitude spread, plus noise.
- They compare against direct long-double convolution and check that every
  row's peak lands on the strongest target.

## Benchmark
`bench/bench_rangecomp.cu` compares the fused kernel (FP32 and FP16x3, several
N) with the best of two vendor pipelines (hipFFT on AMD, cuFFT on NVIDIA):
- **full:** a full-length FFT of each padded row.
- **ols:** overlap-save with vendor batched FFTs.

Filter spectra are prepared once. Data stays device-resident, and the
reported time is the median of 21 runs. Run it via `tools/run_gpu.sh`.

## Results

### AMD Instinct MI355X (gfx950, ROCm 7.2, full sizes, 2026-11-28)

All K3 device checks pass. Speed is the median time of the full pipeline,
relative to the best hipFFT pipeline:

| Workload (rows × samples, taps) | Best hipFFT pipeline | Fused FP32 | Fused FP16x3 |
|---|---|---|---|
| short pulse (8192 × 4096, 512) | ols N=2048, 0.835 ms | **1.80×** (N=2048, 0.464 ms) | 1.45× (N=2048) |
| long pulse (4096 × 16384, 2048) | ols N=4096, 2.10 ms | **1.51×** (N=4096, 1.39 ms) | 0.72× |
| wide swath (2048 × 32768, 1024) | ols N=4096, 1.55 ms | **1.51×** (N=4096, 1.03 ms) | 1.04× (N=2048) |

Against the plain full-length hipFFT approach, fused FP32 is 2.1–2.9× faster.
Kernels use 0 bytes of scratch; FP32 runs at 8 waves/SIMD, FP16x3 at 4.
Raw data: `../../results/amd/tcsar-mi355x_gfx950_20261128T1348Z/`.

### Tesla T4 (NVIDIA proxy, `--small` sizes, 2026-11-22)

All K3 device checks pass: FP32 rel L2 1.5–1.9e-7, FP16x3 3.8–5.3e-7, and
every peak on its target. Speed is the median time of the full pipeline,
relative to the best cuFFT pipeline:

| Workload (rows × samples, taps) | Best cuFFT pipeline | Fused FP32 | Fused FP16x3 |
|---|---|---|---|
| short pulse (1024 × 4096, 512) | ols N=2048, 1.97 ms | **1.80×** (N=2048) | 1.19× (N=2048) |
| long pulse (256 × 16384, 2048) | ols N=4096, 2.44 ms | **2.62×** (N=4096) | 0.98× |

Raw data: `results/t4_bench_small.jsonl`, `results/t4_device_test.txt`.

The gain comes from fusion, so fused FP32 is the fastest variant.
Removing HBM round trips is what matters, and FP16x3's extra matrix work
does not pay off on the T4. The same holds on the MI355X: fused FP32 wins, and FP16x3 only pays off at
N = 2048. gfx942 (MI300X/MI325X) has not been run yet.
