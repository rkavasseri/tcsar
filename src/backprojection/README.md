# K8: gather time-domain back-projection (build-order item 4, first half)

```
img(x) = Σ_p  s_p((R_p(x) − r0)/dr) · exp(+j 4π R_p(x)/λ)
```

`s_p` is range-compressed pulse p, linearly interpolated, so supply
range-upsampled data. `R_p(x)` is the pixel-to-platform distance. K8 is the
**non-matrix baseline** that the matrix-core butterfly back-projection (K4)
must beat. No vendor library provides back-projection, so K8 is itself the
baseline (milestone M5: accuracy/speed curves and the K4-vs-K8 crossover).

## The precision problem and the two kernels
The phase 4πR/λ is about 10⁵–10⁶ rad (R ≈ 5 km, λ = 0.24 m). FP32 R alone
gives phase errors of order 1e-2 rad.

- **`bp_naive_kernel`:** FP64 distance and phase for every pixel and pulse.
  Correct, but bound by FP64 throughput.
- **`bp_tiled_kernel<Chunk>`:** one 16×16 pixel tile per block.
  - Per (tile, pulse): the tile-centre distance R_c and its phase in FP64,
    once.
  - Per pixel: δR = R − R_c in FP32 via R = R_c√(1+ε), using
    δR = R_c ε/(1+√(1+ε)), which avoids cancellation. |δR| is at most the tile
    half-diagonal, so the FP32 error is about 1e-7·|δR| (phase about 1e-5 rad).
  - The pulse's range window covering the tile (±half-diagonal/dr) is staged
    in LDS, Chunk pulses at a time.

**Accuracy bound for the tiled kernel:** the FP32 interpolation position
inside the window, up to 2·half samples, carries about u·2·half samples of
error. The tests therefore bound relative L2 by 4u·half, where half is the
window half width in samples (23 for 0.25 m pixels and 0.125 m range samples).

## Tests
`tests/scenario.h`:
- straight track at 2 km altitude, about 5 km slant range, L-band;
- five point targets on pixel centres, with a 20 dB amplitude spread;
- range data 4× oversampled;
- a long-double reference with the same linear interpolation.

| | Host (`tests/host_test.cpp`) | T4 device (`tests/device_test.cu`) |
|---|---|---|
| naive | 4.0e-7 (bound 2e-6) | 4.0e-7 |
| tiled | 2.4e-6 (bound 5.5e-6) | 2.4e-6 |
| targets focused on their pixel | 5 / 5 | 5 / 5 |

## Benchmark
`bench/bench_backprojection.cu`, in `tools/run_gpu.sh`. Throughput is giga
back-projections per second (pixels × pulses / time).

| GPU | image × pulses | naive | tiled | speedup | tiled vs naive |
|---|---|---|---|---|---|
| T4 | 256² × 512 | 1.6 Gbp/s | 32 Gbp/s | 19.9× | 2.0e-6 |
| T4 | 512² × 1024 | 2.7 Gbp/s | 57 Gbp/s | 21.2× | 3.6e-6 |
| MI325X (gfx942) | 1024² × 2048 | 303 Gbp/s | 366 Gbp/s | 1.21× | 2.5e-6 |
| MI325X (gfx942) | 2048² × 2048 | 331 Gbp/s | 401 Gbp/s | 1.21× | 3.4e-6 |
| MI355X (gfx950) | 1024² × 2048 | 336 Gbp/s | 489 Gbp/s | 1.46× | 2.5e-6 |
| MI355X (gfx950) | 2048² × 2048 | 358 Gbp/s | 525 Gbp/s | 1.46× | 3.4e-6 |

The T4's weak FP64 (1/32 rate) inflates its speedup. On AMD, FP64 is strong,
so the naive kernel is already fast. The tiled kernel's gain there (1.2–1.5×)
comes from fewer FP64 operations and staged windows. Device checks pass on
both AMD architectures (2/2, the same errors as host and T4).

Raw data: `../../results/amd/tcsar-gfx942_gfx942_20261129T0122Z/` and
`../../results/amd/tcsar-gfx950_gfx950_20261129T0131Z/`.

## Next: K4 (matrix-core butterfly back-projection)
Factor the oscillatory kernel exp(j k R) between a subaperture and an image
patch into a low rank form. Apply it as complex GEMMs on matrix cores, in
split precision, using the tccore mma building blocks. M5 needs rank,
accuracy and speed curves, and the image size and pulse count at which K4
overtakes K8.
