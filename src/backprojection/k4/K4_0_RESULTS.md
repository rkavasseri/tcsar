# K4.0 results: FP64 reference butterfly, rank and accuracy study (2026-11-29)

**Code:** `butterfly_ref.h` and `k4_study.cpp`, CPU only, FP64.

**Operator:** frequency-domain back-projection,
u(x) = Σ_{p,k} f(p,k) e^{jk·R(x,p)}.

**Scene:** the K8 geometry: L-band, 5 km slant range, straight track, three
point targets. Sizes are n² pixels × n pulses × n wavenumbers, for n = 64,
128 and 256.

**Error:** relative L2 against the direct FP64 sum, over all pixels for
n ≤ 128 and over 2,048 random pixels plus the target pixels for n = 256.
Data: `results/k4_0_study_*.jsonl`.

> **Update (K4.1):** the size independence below holds only while the
> aperture grows with n (n ≤ 256 here). From n = 512 the aperture is set by
> resolution, and errors plateau higher. (dL = 1, q = 5) reaches only
> −46 to −54 dB there, and the −60 dB config becomes (dL = 1, q = 6). See
> K4_1_RESULTS.md §2.

## 1. Accuracy depends only on (relative depth, q)
dL = log₂n − L is the number of levels above the 1-pixel leaves. r = q².

| dL \ q | 4 (r=16) | 5 (r=25) | 6 (r=36) | 7 (r=49) | 8 (r=64) | 10 (r=100) |
|---|---|---|---|---|---|---|
| 0 | 4–6e-4 (−65 dB) | 2–3e-5 | 2e-6 | 6–8e-8 | 4e-9 | 5e-11 |
| 1 | 7–9e-3 | **8e-4 – 1.1e-3 (−60 dB)** | 1.2e-4 (−77 dB) | 1e-5 | 9e-7 | 4e-9 |
| 2 | 1.3e-1 | 3–4e-2 | 4–7e-3 | 1.2e-3 | 2e-4 | 5e-6 |

- The values are the same for n = 64, 128 and 256 to within about 1.5×.
  This is the size independence the complementary low-rank theory
  predicts, so accuracy can be chosen before the problem size.
- Every target focuses on its pixel in every configuration (3/3).
- The **−60 dB exit criterion is met at q ≤ 6**:
  - (dL = 1, q = 5) for −60 dB, or (dL = 1, q = 6) for −77 dB;
  - (dL = 0, q = 4) for −65 dB, where r = 16 is exactly one 16×16 MFMA/WMMA
    tile.

## 2. Cost model (fitted, exact across sizes)
- complex MACs ≈ 4 · (n²/4^dL) · log₂n · r², with a fitted constant of
  4.15 / 1.05 / 0.27 for dL = 0 / 1 / 2;
- phase evaluations ≈ c_ph · n² · log₂n · r, with c_ph ≈ 9 / 2.7 / 0.7.

At about −60 dB:

| config | MACs | phases |
|---|---|---|
| dL = 1, q = 5 | ≈ 656 n² log₂n | ≈ 67 n² log₂n |
| dL = 0, q = 4 | ≈ 1062 n² log₂n | ≈ 140 n² log₂n |

K8, the time-domain gather, costs n² · n (pixel × pulse) terms. The range
FFT already folds the k dimension, so K8 is O(n³) while the butterfly is
O(n² log n · r²).

## 3. Crossover estimate vs K8 (MI355X)
Rates assumed:
- K8 tiled: 5e11 terms/s (measured 489–525 Gbp/s).
- Phase evaluations: 5e11/s (K8-like: FP64 per box, FP32 offsets).
- Complex MACs: 3e13/s on MFMA (FP16x3, about 30% of 2.5 PF dense FP16),
  1.5e12/s on FP32 vector units.
- Coefficient traffic: 8 TB/s.

| n (n² px, n pulses) | K8 tiled | K4 vector | K4 matrix cores |
|---|---|---|---|
| 1024 | 2.2 ms | 6.1 ms (0.35×) | 1.8 ms (**1.2×**) |
| 2048 | 17 ms | 27 ms (0.64×) | 7.8 ms (**2.2×**) |
| 4096 | 137 ms | 118 ms (1.17×) | 34 ms (**4.1×**) |
| 8192 | 1.1 s | 0.51 s (2.2×) | 0.15 s (**7.5×**) |

The table is for (dL = 1, q = 5, −60 dB). With (dL = 0, q = 4) the matrix
crossover moves to about n ≈ 1.8k.

**Reading:**
- On vector units alone, K4 overtakes K8 only above n ≈ 3.5k.
- With the MAC work on matrix cores, the crossover drops to about n ≈ 900,
  with 2–7× at realistic SAR sizes (2k–8k).
- At that point the remaining cost is mostly phase evaluations, so
  optimizing them is the next lever.

These are estimates. The phase rate and the MFMA efficiency are assumptions
that K4.1 and K4.2 will replace with measurements.

## 4. Decision
**GO for K4.1 → K4.2.** Recommended configurations:
- **r = 16 (q = 4, dL = 0):** exact 16×16 tiles, −65 dB, the simplest fit to
  `tccore::mma`.
- **r = 25 (q = 5, dL = 1):** the cheapest at −60 dB; padded to 32 = two
  tiles.
- **r = 36 (q = 6, dL = 1):** −77 dB, padded to 48.

Notes for the GPU stages:
- The fixed child→parent matrices (4 per side, r × r) are the GEMM operands.
- Phase factors stay elementwise, in FP64 per box and FP32 offsets, as in K8.
- n > 128 needs the FFT-shifted k grid and range windowing in production
  data. The study uses synthetic f(p,k) directly.
