# K4.1 results: GPU FP32 butterfly (2026-11-28)

**Code:** `include/tcsar/butterfly.h` (kernels and host emulation, one source),
`k4_host_test.cpp`, `k4_device_test.cu`, `bench_k4.cu`, `k4_scale.cpp`.

**Shape:** every level is one launch over 4^(L-1) units. A unit is
(parent target box, parent source box) and does 4 child vectors in and
4 child vectors out:
- source side: a fixed r × 4r matrix times the phase-weighted inputs;
- target side: a fixed r × r matrix per child, with the phases between.

The four child→parent matrices are the only matrix operands. K4.2 replaces
the inner product with `tccore::mma`.

## 1. Correctness (exit criterion met)
Host emulation and the T4 (sm_75) each pass 6/6. The device output also
matches the host emulation, for **12/12** device checks.

| n | (L, q) | K4.1 rel L2 | K4.0 rel L2 | ratio (≤ 2) | FP32 arithmetic |
|---|---|---|---|---|---|
| 64 | (6, 4) | 5.39e-4 | 5.39e-4 | 1.00 | 2.7e-7 |
| 64 | (5, 5) | 8.45e-4 | 8.45e-4 | 1.00 | 4.4e-7 |
| 64 | (5, 6) | 1.09e-4 | 1.09e-4 | 1.00 | 3.4e-7 |
| 128 | (7, 4) | 5.65e-4 | 5.65e-4 | 1.00 | 2.9e-7 |
| 128 | (6, 5) | 1.09e-3 | 1.09e-3 | 1.00 | 4.6e-7 |
| 128 | (6, 6) | 1.38e-4 | 1.38e-4 | 1.00 | 4.0e-7 |

- Device and host emulation agree to 2–2.6e-7. Every target is focused.
- **FP32 arithmetic error is 3–5e-7**, three orders of magnitude below the
  interpolation error. That leaves K4.2's split-precision matrix cores
  (FP16x3 / BF16x3, ~1e-6) ample room.

Data: `results/t4_k4_1_device_test.txt`.

## 2. Accuracy vs size: K4.0's −60 dB config does not hold at n ≥ 512
K4.0 measured n ≤ 256, where the pulse spacing is capped (ds = 4 m) and the
aperture grows with n. Once the aperture is set by resolution, which happens
from n = 512 in this scene (n·ds = λR/(2·1.5·dx) ≈ 1600 m), the along-track
cross term k·ΔY·Δs/R overtakes the range term. The error then **plateaus at a
higher level**.

Sampled rel L2: 192 random pixels plus the targets, against the direct FP64
sum. Data: `results/k4_1_accuracy_vs_n.jsonl`.

| (dL, q) | r | n=128 | n=256 | n=512 | n=1024 | MACs / (n² log₂n) |
|---|---|---|---|---|---|---|
| (0, 4) | 16 | −70 dB | −73 | −58 | −58 | 1062 |
| (1, 5) | 25 | −67 | −66 | **−46** | −54 | 656 |
| **(1, 6)** | 36 | −83 | −80 | **−64** | **−72** | **1361** |
| (0, 5) | 25 | −100 | −101 | −82 | −88 | 2594 |
| (1, 7) | 49 | −109 | −109 | −83 | −78 | 2521 |

- **The cheapest −60 dB config at production sizes is (dL = 1, q = 6),
  r = 36.** It costs about 2× the MACs K4.0 assumed.
- The error stops changing from n = 512 to 1024, so the size independence
  holds again in the aperture-limited regime.
- (0, 4) with r = 16, the exact MFMA tile, lands at −58 dB. That is just
  short, and still useful at a −55 dB target.

Revised crossover estimate, using the K4.0 rates and (1, 6):
- K4 time ≈ 1361·n² log₂n / 3e13 + 97·n² log₂n / 5e11;
- vs K8 tiled, that gives about **1.5× at n = 2k, 2.7× at 4k, ~9× at 8k**;
- **phase evaluation is ~80% of it.**

## 3. First timing (T4, sm_75: correctness CI only)
K4.1 runs at 0.01–0.03× of K8 tiled at n = 256 and 512, at 18–37 GMAC/s in
the levels. That is expected on the T4:
- every K4.1 phase is an FP64 sqrt, and the T4 runs FP64 at 1/32 rate;
- MI300X/MI355X run FP64 at ~80 TF, so the AMD numbers are the real first
  timing.

Data: `results/t4_k4_1_bench_small.jsonl`, which also records the
per-stage split.

## 3b. First AMD timing (MI355X, gfx950, 2026-11-29): K4 already beats K8 at n = 4096
Run `results/amd/tcsar-mi355x_gfx950_20261129T1528Z`: all device tests pass,
including k4_device_test 24/24. The table shows FP32 vector units only, with
no MFMA yet. Sampled accuracy is measured against the direct FP64 sum.

| n (n² px, n pulses) | config | K4 ms | K8 tiled ms | **K4 vs K8** | accuracy |
|---|---|---|---|---|---|
| 512 | (1, 6) | 1.32 | 0.385 | 0.29× | −63.9 dB |
| 1024 | (1, 6) | 4.81 | 2.42 | 0.50× | −72.3 dB |
| 2048 | (1, 6) | 20.98 | 16.27 | 0.78× | −63.3 dB |
| **4096** | **(1, 6)** | **88.8** | **128.6** | **1.45×** | **−61.6 dB** |
| 4096 | (0, 4) | 104.1 | 128.6 | 1.24× | −62.6 dB |
| 4096 | (0, 5) | 271 | 128.6 | 0.47× | −85.3 dB |

**MI325X (gfx942), same run day** (`results/amd/tcsar-mi325x_gfx942_20261129T1618Z`,
all device tests pass): (1, 6) gives 0.50× / 0.87× / **1.65×** at n = 1024 / 2048 / 4096
(103.5 vs 170.2 ms at n = 4096, −61.6 dB). (0, 4) gives 1.33× at 4096.

- **Crossover on vector units is about n ≈ 3k** on both architectures. K4.0 estimated 3.5k.
  K8 grows as n³ (8× per doubling) and K4 as about 4.2× per doubling, so
  the lead widens with n: by extrapolation, about 2.7× at n = 8192.
- **Phase mode makes no difference on MI355X**: FP64 phases and offset
  phases are within ±3%, because FP64 runs at full rate there. The
  offset-phase gain (2×) is T4-only. It still matters on FP64-weak GPUs.
- **The levels are MAC/issue-bound**, at 2.4–3.4 complex-real GMAC/s ×10³
  (about 4% of MI355X FP32 peak). They take 80% of the time at n = 4096,
  for example 70 of 89 ms for (1, 6). This is exactly what K4.2 (MFMA)
  targets: if the levels ran 5× faster, n = 4096 would take about 30 ms,
  roughly **4× vs K8**.

## 4. What this means for K4.2 (the win)
1. **Phases first, then MFMA.** Inside a level, each side varies only over
   the small box: the source box for l ≤ L/2, the target box above. So the
   K8 trick applies: FP64 k_c·R_c once per unit, then FP32 offsets per entry.
   Estimated phase error is ~1e-5 rad, against 1e-3 needed. Only the leaf
   and root stages, which are O(N) phases, need FP64 per point. On the
   source side R depends only on s, so the sqrt count also drops from r to
   about 2q per box.
2. **MFMA on the r × 4r / r × r products**, with r = 36 padded to 48 (three
   16-tiles) for the −60 dB config, and r = 16 for the −58 dB config.
3. Then the M5 sweep on gfx942 and gfx950 (K4.3).
