# Fused RDA azimuth stage (build-order item 2)

Range-Doppler Algorithm, azimuth side. Input is range-compressed data after
the azimuth FFT, in the range-Doppler domain, stored `rd[range][doppler]`.
**One kernel** then does, per range bin:

```
RCMC (8-tap windowed-sinc gather) -> azimuth matched filter -> tcfft device IFFT -> out[range][azimuth]
```

The vendor pipeline (hipFFT/rocFFT, cuFFT) needs an RCMC/filter kernel plus a
separate batched IFFT, which is two full passes over HBM. The forward azimuth
FFT, with the transposed `[range][doppler]` output, stays one vendor
plan-many call in both pipelines.

```cpp
#include <tcsar/rda_azimuth.h>
using Inv = tcfft::Block<tcfft::Size<4096>, tcfft::Prec<tcfft::FP32>, tcfft::Dir<tcfft::Inverse>>;
tcsar::rda::make_table(table);        // 8-tap interpolator, once
tcsar::rda::make_coefs(g, coefs);     // per-Doppler-bin coefficients, once per geometry
tcsar::rda::azimuth_kernel<Inv><<<n_rg, Inv::block_threads, Inv::lds_bytes>>>(d_rd, d_out, g, d_table, d_coefs);
```

**Numerics:**
- D(f) depends only on the Doppler bin, so it is precomputed per bin.
- Per sample, migration is one FP32 multiply.
- The filter phase is one FP64 multiply-add, reduced mod 2π before an FP32
  `cis`, because the phase reaches about 10³ rad.

**v1 limits:**
- n_az ≤ 4096 (tcfft size).
- Doppler centroid handled with a single PRF unwrap.
- Fixed 8-tap interpolator.

## Tests
- `tests/scenario.h` simulates point targets in an L-band airborne-like
  geometry (λ = 0.24 m, V = 200 m/s, R₀ ≈ 5 km), with RCMC up to about 23 range
  pixels at the band edge.
- The reference is the same algorithm in long double, with independent
  geometry evaluation and the same interpolation table.
- Host (`tests/host_test.cpp`): 3 of 3 pass. Relative L2 3.5–4.6e-7 (bound
  1e-6), and every target's peak is on its pixel.
- T4 device (`tests/device_test.cu`, before the coefficient precompute): 4 of
  4 pass, FP32 and FP16x3, relative L2 1.3–2.5e-7, all targets focused.

## Benchmark
`bench/bench_azimuth.cu` (in `tools/run_gpu.sh`). Status at parking time:
- **First T4 run, per-sample FP64 geometry:** the stage-B speedup was 1.04–1.08×
  with FP32 and up to 1.99× with FP16x3. Both pipelines were dominated by
  FP64 `sqrt`/div, which runs at 1/32 rate on the T4.
- **The per-bin coefficient precompute** removes that from both pipelines. Its
  T4 numbers were pending when the session was parked. AMD is not run yet.
