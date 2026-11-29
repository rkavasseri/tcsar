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

## Results (AMD, 2026-11-28)
- **Correctness:**
  - gfx950 (MI355X): 4 of 4 device checks pass, FP32 and FP16x3, relative L2
    1.2–1.9e-7, all targets focused.
  - gfx942 (MI325X): an early run used an FP32 migration shift, which flipped
    1/64-pixel interpolation bins (relative L2 1e-5). That is fixed
    (`434d846`), and the device scenario is now also in the host test.
    Re-run 2026-11-29: 4/4 pass (1.2–1.9e-7).
  - Speed on MI325X: fused 0.84–0.96× vs vendor, slightly slower. This
    confirms the MI355X finding below.
- **Speed on MI355X** (`bench/bench_azimuth.cu`, 8192 range bins). Raw data:
  `../../results/amd/tcsar-gfx950_gfx950_20261128T2130Z/rda_bench.jsonl`.

| n_az | stage A (shared FFT) | vendor stage B: RCMC + IFFT | fused FP32 | fused FP16x3 |
|---|---|---|---|---|
| 2048 | 0.234 ms | 0.285 ms (0.207 + 0.050) | 0.256 ms (**1.11×**) | 0.325 ms (0.88×) |
| 4096 | 0.465 ms | 0.568 ms (0.439 + 0.129) | 0.563 ms (1.01×) | 0.853 ms (0.67×) |

**Finding:** fusing the IFFT into the RCMC kernel saves little on MI355X.
The vendor IFFT pass is cheap (HBM about 8 TB/s), and the RCMC gather with
its per-sample geometry dominates both pipelines. FP16x3 does not help here,
just as standalone FFTs did not in F2.

**Where the real gain must come from:**
1. Fuse the forward azimuth FFT as well, which needs a transpose-aware tiling.
2. Or make the RCMC gather itself cheaper: shared-memory staging of the 8-tap
   neighbourhood, and fewer FP64 operations.

v1 is correct, but it does not yet show a fusion win on AMD.
