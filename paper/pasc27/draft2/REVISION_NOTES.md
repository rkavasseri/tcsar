# Draft 2 revision ledger

Updated December 9, 2026 for the PASC27 initial conference submission.
This revision integrates existing completed GPU runs; no additional GPU work was
launched during manuscript integration. The original manuscript and results are
preserved. The new figures and tables read raw results without modifying them.

## Where the paper now stands

The central experimental deficiency is substantially resolved. Run 2 uses identical
serialized inputs, a common complex128 coherence/EVD reference and a finer setting
search, including the completed real stack at N=16,32,48,64. The guarded implementation
has a defensible, workload-dependent performance claim. At a sampled p99 phase budget
of 1e-3 rad, real-stack ratios are 1.58, 2.23, 2.59 and 2.03 for the four sizes.
Dolphin remains faster at moderate coherence. This result replaces the old exploratory
cap-sweep narrative and the old N=64 real allocation failure.

The original structured solver failure also has an implemented, GPU-tested guard
and restart response. The paper retains an explicit small-gap counterexample and
does not call the FP32 guard a universal leading-vector certificate.

## Evidence integrated

- Original MI325X/MI355X library comparisons, compiler resources and FP32 profiles:
  the same archived baseline campaign as the earlier revision. Matrix-core
  contribution remains the measured 6-8% formation-path ablation.
- MI300X VF source f9c573b15e8e01792f19e6efa76c5f47246792a0, from the env.txt
  source field, not the unrelated cloud-checkout git field.
- Run 2 bundle results/amd/tcsar-20261209172542. The 1737Z, 1813Z and 1835Z
  subdirectories provide low, moderate and real common-budget reports.
- Six p99 budgets, eleven tolerance multipliers per arithmetic/guard combination,
  isolated dolphin subprocesses and refined p99 cap brackets.
- Four coupled N/window choices; 4096 reference draws with replacement: 4026 unique
  synthetic pixels and 4071 unique real pixels.
- Updated device suite: 341/341 including 36 extra guard checks; dedicated host
  guard suite: 28/28. These were supplied run records, not new local GPU tests.
- Local current-source margin probe rerun during integration, documenting repair
  at alpha=0.5 and remaining non-leading acceptance at alpha=0.0005.

## Changes by review issue

| Review issue | Current treatment | Remaining limit |
|---|---|---|
| Residual acceptance of a non-leading pair | Optional O(N^2) Frobenius screen, shifted LDL and deterministic restarts; original counterexample repaired | FP32 slack has no verified rounding proof; eigenvalue margin permits tiny-gap misassociation |
| Invalid residual/angle theorem | Exact-residual spectral result and conditional separation bound retained | FP32 monitored residual is not an exact certificate |
| MFMA numerical model | Hardware-specific probabilistic guarantee removed; CDNA characterization cited; measured formation error retained | Targeted rounding/subnormal tests could strengthen coverage |
| Covariance versus coherence | Distinct notation and first-order normalization perturbation retained | No full finite-precision normalization theorem |
| Mismatched accuracy evidence | Identical stacks, same reference draws, complex128 formation/EVD; directly sampled timed outputs | Reference is numerical sample EVD; budgets tuned/evaluated on the same draws |
| Coarse, split-session comparison | Complete pipelines timed on the same allocation; p99 brackets refined; fastest eligible tested settings selected | Unequal timing/output conventions; no claim of globally optimal tuning |
| Guard overhead | Guard off/on shown; paired default overhead 3-4% moderate, 7-20% low, 3-11% real | No full-batch fast-path/factorization phase profile |
| Real N=64 OOM | Replaced by completed whole-crop dolphin result | Peak memory still unmeasured; no memory speedup inferred |
| Strict-tail inflation | Counts and coarse brackets retained as diagnostics; large strict ratios excluded | No strict-tail bisection or saved per-pixel dolphin errors |
| New hardware attribution | MI300X data separated from original MI325X/MI355X tables | No direct cross-GPU scaling inference |
| Unsupported fusion attribution | Same-solver FP32/FP16x3 ablation kept separate from library gains | Unfused same-solver and fused independent power iteration remain useful optional ablations |
| Prior art and application scope | Moraine GPU EMI cited; fixed-window unweighted K=1 EVD scope explicit | Production SHP/EMI and displacement accuracy remain outside this paper |
| Presentation | New three-panel common-budget plot, selected-setting table and real tail table; abstract/conclusion rewritten | Final author review and public artifact update remain |

## Timing qualification from NOTE.md

The note flags an approximately 10% harness offset. Direct Run 2 comparison localizes
it to N=16: about +8.9% low and +9.7% moderate. Larger synthetic sizes differ by
about -0.1% to +2.3%. The cause is unresolved, so the new manuscript reports only
within-harness ratios, not MI300X absolute timing claims. C++ GPU-event timing and
JAX synchronized wall timing include different host overhead; tceig returns phasors
and dolphin returns eigenvectors. The methods section states these differences.
Reported p10/p90 are descriptive run dispersion, not confidence intervals.

## Submission work remaining

1. Author technical pass over the new guard bound, margin counterexample, measured
   claims and AI-use disclosure.
2. Publish an updated, traceable artifact release containing the exact new source,
   manifests/results, manuscript generators and reproducer. The older v0.1 DOI
   covers the original baseline campaign only. This integration does not publish it.
3. Reconcile ACM rights/DOI/ISBN placeholders when the conference provides them.

The unresolved scientific limits are stated in the paper; this ledger does not
turn optional follow-on studies into additional conference requirements.
