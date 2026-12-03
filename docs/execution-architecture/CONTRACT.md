# Raw-echo-to-complex-image V1 contract

## Input files

An acquisition directory contains four required files. Binary files use little-endian IEEE values; unsupported host representations are rejected. Lengths must match metadata exactly. Paths refer to a local acquisition directory; adapters may implement the `pulse_source` interface for other storage.

| File | Contents |
|---|---|
| `acquisition.txt` | Versioned metadata below; metres throughout |
| `echoes.c64` | Interleaved float32 real/imaginary, `[pulse][fast_time_sample]`, no header |
| `positions.f64` | Float64 `(x,y,z)` for each pulse, in echo order and the image Cartesian frame |
| `chirp.c64` | Sampled transmitted complex envelope, starting at sample zero; **not** pre-reversed matched-filter coefficients |

`acquisition.txt` is whitespace-delimited, with exactly these fields:

```text
TCSAR_RAW_V1
pulses range_samples chirp_samples
r0_m dr_m wavelength_m
image_nx image_ny
image_x0_m image_y0_m image_dx_m image_dy_m image_z_m
```

`r0` is the one-way slant range corresponding to the leading edge of a delayed transmit envelope at raw sample zero. For speed of light `c`, fast-time origin is `2*r0/c` and sample rate is `c/(2*dr)`. The fixture uses four samples per nominal bandwidth-limited range cell; this is an acquisition property, not a hidden interpolation stage. The initial engine does not upsample arbitrary mission inputs. Its linear range interpolation must be validated for the supplied bandwidth/sample rate.

The input is coherent complex baseband. A stationary point reflector contributes an envelope delayed by `(R-r0)/dr` samples and carrier phase `exp(-j*4*pi*R/wavelength)`. Platform positions and scene coordinates must share one Cartesian frame. V1 requires positive spacing/range/wavelength and a platform above the flat image plane. The engine checks nearest/farthest ranges to the image rectangle for each pulse and rejects receive windows that cannot capture the full chirp over the requested image. Zero extension is the numerical convolution boundary convention, not recovery of missing measurements.

## Range compression and focusing

Let `s[k]` be the transmitted chirp and `E=sum(abs(s[k])**2)`. Form `h[k]=conj(s[L-1-k])/E`. K3 receives `offset=L-1` and returns:

```text
range[p,n] = sum_k echo[p,n+k] * conj(s[k]) / E
```

Indices outside the recorded row are zero. This convention places the matched-filter response at the echo's leading-edge delay, with no unrecorded filter group-delay shift. FFT normalization follows K3's existing `FFT(h)/N` convention.

For each output ground point `x`, focusing evaluates the range profile at `(distance(platform[p],x)-r0)/dr` with linear interpolation, multiplies by `exp(+j*4*pi*distance/wavelength)`, sums over all pulses, and divides by the pulse count. Out-of-range interpolation pairs are zero. No fitted phase offset, fitted amplitude scaling, magnitude detection or multilooking is applied.

The output is `image.c64`, interleaved float32 complex, `[y][x]`. `metrics.json` includes shape, Cartesian grid, dtype, normalization and stage/memory/quality records. Units are arbitrary complex reflectivity. No radiometric calibration, map projection or mission-product compliance is claimed. The fixture's unit-gain point scattering model omits spreading loss, antenna pattern, noise and instrumental errors.

## Execution and failure semantics

The plan explicitly selects a pulse batch and FFT size (currently 256 or 1024). The full-aperture schedule is `batch=pulses`; larger requests clamp to the aperture. Each source batch must supply exactly its echoes and positions. The final partial batch is processed with its actual count. Publication occurs only after all batches finish. Invalid metadata, a zero/nonfinite chirp, nonfinite samples/positions, an exceeded managed-buffer budget or truncated files raises an error. A failing CLI returns nonzero; any retained files from a failed invocation are diagnostic artifacts, not a valid product.

The caller must treat successful process completion plus its metadata as the validity signal. Atomic multi-file publication and checksummed acquisition transport are production milestones. The host sweep adds SHA-256 hashes of input files, image outputs, executable and integration sources. Input files must remain immutable throughout a run; size validation alone cannot detect concurrent content replacement.

Accumulation uses FP32. Batch grouping changes floating-point summation order, so different batch sizes need not be bit-identical. Every supported schedule must meet the same complex-image contract. Filter preparation and image/trajectory/batch lifetimes belong to the execution graph.

## Memory and timing definitions

`managed_buffer_bytes` sums raw batch, compressed batch, batch trajectory, persistent complex image, partial complex image and matched-filter coefficients. These are the sizes of explicit engine allocations; allocator capacity/metadata is additional. The peak occurs while all those vectors coexist. The source's transmit chirp, stream buffers, K3 host spectrum/segment arrays, FFT emulator scratch and K8 stack workspace are not included. Consequently `--budget` is a managed-buffer bound only. Actual process peak RSS is reported separately, before the optional reference creates full-history arrays.

`input_payload_bytes` counts echoes, trajectory and sampled chirp once. It excludes text metadata and filesystem/cache effects. `compressed_rows_written_bytes_logical` counts produced complex range samples. Neither is a hardware traffic counter; `measured_dram_bytes` remains null on this backend. Batching can reduce live memory while increasing total image traffic.

Stage timings cover input plus finite validation, range compression, backprojection and batch accumulation. Execution wall time also includes engine allocations, matched-filter construction and final normalization. File-to-image time includes metadata opening and binary image writing; it excludes subsequent JSON/report writing and independent reference computation. Host emulation timings make no GPU or ASIC performance claim. Peak RSS is process-wide, with its scope explicitly named.

## Initial numerical acceptance

The independent oracle directly correlates the original complex64 raw measurements with the supplied chirp using long-double arithmetic, then forms a long-double image using independent geometry, phase and interpolation expressions. It does not invoke production FFT, matched-filter preparation or tiled phase helpers. It checks numerical agreement under the same physical/discretization model; it is not independent evidence of real-sensor image quality.

Initial integration thresholds, set before the integration sweep:

- Complex relative L2 ≤ `1e-4`, with no fitted correction.
- 99th-percentile absolute wrapped phase difference ≤ `1e-3` radians on reference pixels with amplitude at least 10% of the reference peak; report sample count. Weak/null pixels are excluded only from this phase metric, not L2.
- Peak magnitude difference ≤ `0.01 dB` and identical global peak pixel versus the reference.
- An isolated on-grid reflector also focuses on its specified pixel.
- The same checks apply to full and bounded schedules, both FFT sizes, complex/off-grid reflectors, partial image tiles and final pulse batches.

PSLR/ISLR, noise/dynamic-range sweeps, independent real-data validation and mission-specific tolerances remain required before E3/E4 acceptance. Passing this synthetic contract is not a claim of complete physical or scientific validation.
