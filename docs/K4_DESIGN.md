# K4: matrix-core butterfly back-projection — design note

> **Status (2026-11-29):** the formulation, the −60 dB target and the
> K4.0-first plan were agreed. **K4.0 is done**
> (`src/backprojection/k4/K4_0_RESULTS.md`):
> - −60 dB is reached at q ≤ 6, and the error is independent of size;
> - the estimated crossover vs K8 is n ≈ 900 with matrix cores and
>   n ≈ 3.5k on vector units alone;
> - decision: **GO** for K4.1 / K4.2.
>
> **K4.1 is done** (`src/backprojection/k4/K4_1_RESULTS.md`):
> - the GPU FP32 output matches K4.0 at a ratio of 1.00;
> - at n ≥ 512 the −60 dB config is (dL = 1, q = 6);
> - phase evaluation, not MACs, is the projected bottleneck.

**Goal (DESIGN.md K4, milestone M5):** a back-projection whose heavy work runs
as complex GEMMs on matrix cores. Deliver rank, accuracy and speed curves,
and find the image size and pulse count at which K4 overtakes K8 (the tiled
gather kernel, 57 Gbp/s on the T4).

## 1. Formulation
K8 back-projects in the time domain:
- img(x) = Σ_p s_p(R_p(x)) e^{jk₀R}.

Moving each pulse to the range-frequency domain (one range FFT per pulse; we
have `tcfft`) turns it into an oscillatory sum over pulses p and range
wavenumbers k:

- **img(x) = Σ_{p,k} S(p,k) · e^{j k R(x,p)}**,
- k = 4πf/c over the band,
- R(x,p) = |x − platform_p|.

This is a Fourier integral operator. Its kernel K = e^{jΦ}, with
Φ = k·R(x,p), has the **complementary low-rank property** (Demanet, Ferrara,
Maxwell, Poulson, Ying, *A butterfly algorithm for SAR imaging*, SIAM J.
Imaging Sci. 2012). For a target box B in image space and a source box A in
(p, k) space, the block of K restricted to B × A has ε-rank about r whenever
diam(B)·diam(A) ≲ const. The butterfly algorithm exploits this level by
level: image boxes grow as source boxes shrink, so the box-pair products stay
constant. Cost is O((N_pix + N_p·N_k) log N), against O(N_pix·N_p) for K8.

## 2. Why it fits matrix cores
We use the Chebyshev-interpolation variant of the butterfly (Candès, Demanet,
Ying 2009, the same family as above). The interaction of each box pair is
represented by r = q² coefficients on a q × q tensor Chebyshev grid
(q ≈ 4–8, so r = 16–64). Each level's update for one box pair has the form

  δ_child→parent = diag(e^{+jΦ(·, ·)}) · **L** · diag(e^{−jΦ(·, ·)}) · δ_child

Here L is the Chebyshev Lagrange interpolation matrix.

- **L is a fixed real r × r matrix for the whole level**, shared by every
  box pair. Only the diagonal phase factors depend on geometry.
- So the dominant cost is **one constant small matrix times a very large
  batch of coefficient vectors**: a tall GEMM with r = 16, 32 or 64. That is
  exactly the shape `tcfft` F2 runs well, where a constant DFT matrix is
  applied on MFMA with split precision.
- The diagonal phase factors are elementwise. They are where precision
  matters: Φ ~ 1e5 rad. We compute them as in K8, with an FP64 phase per box
  and FP32 offsets within the box.
- The leaf stage (data to coefficients) and the root stage (coefficients to
  pixels) are also interpolations against fixed matrices, so they are batched
  GEMMs too.

**Matrix-core precision:** L is well conditioned (Chebyshev). Planned split:
FP16x3 for L × δ on gfx942, with BF16x3 or a 6/9-term split on gfx950, as
measured for `tcfft` F2. The phase factors stay in FP32 or FP64.

## 3. Staged plan
| Stage | What | Exit criterion |
|---|---|---|
| **K4.0** (host, FP64) | Reference butterfly in C++ on the K8 test scene. Measure rank r against accuracy for q = 4..8 | Relative image error vs K8 ≤ 1e-3 (−60 dB) at some q ≤ 8; record the r(ε) curve |
| **K4.1** (GPU, FP32 vector) | Device version, with each level as one kernel and the box-pair updates in LDS | Matches K4.0 to ≤ 2× its error. First timing vs K8 |
| **K4.2** (matrix cores) | L × δ on MFMA/WMMA in FP16x3 / BF16x3 through `tccore::mma` | Accuracy unchanged within 2×. Speedup over K4.1 |
| **K4.3** (M5) | Sweep N_pix × N_p on gfx942/gfx950 | Crossover point vs K8 tiled; accuracy/speed curves for the paper |

## 4. Accuracy targets (proposed)
- **Image error against K8 (FP64-geometry naive):** ≤ 1e-3 relative L2
  (−60 dB) by default, with a tighter 1e-5 option at higher q. SAR literature
  typically accepts −40 to −60 dB for fast back-projection.
- **Point-target metrics:** peak position unchanged, peak magnitude within
  0.01 dB, PSLR/ISLR within 0.1 dB of K8. Measured on the K8 scene, extended
  with more targets.
- Interpolation (Chebyshev) and arithmetic (split precision) errors are
  reported separately, following our existing guarantee style.

## 5. Risks and unknowns
- **Crossover may be far out.** The butterfly's constants are large (r = q²
  per box pair, plus log N levels). On a GPU where K8 already reaches
  57+ Gbp/s, K4 may win only for large images with many pulses, for example
  8k² pixels × 8k pulses. K4.0 gives the first operation-count estimate
  before any GPU work.
- **Geometry.** Curved or non-uniform tracks and wide beams change the
  low-rank constants. v1 assumes a straight track (as the K8 tests do) and
  measures how r grows when we deviate from it.
- **Memory.** The intermediate coefficient arrays are r × (number of box
  pairs) per level. That needs checking against HBM bandwidth, since each
  level is a full pass.
- **Effort.** This is the most research-heavy kernel in the plan. K4.0 alone
  is a self-contained, CPU-only step that tells us whether the rest is worth
  doing.

## 6. Decisions needed from you
1. **Formulation:** the Chebyshev butterfly (this note, as DESIGN.md
   intends). The alternative is the more conventional FFBP (Ulander 2003),
   but its inner operation is interpolation, which doesn't suit matrix
   cores.
2. **Accuracy target:** −60 dB (1e-3) as the default exit criterion?
3. **Scope:** start with K4.0 (CPU reference and rank study) and decide on
   GPU stages after its numbers?
