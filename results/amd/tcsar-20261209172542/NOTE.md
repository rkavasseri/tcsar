# Run 2: MI300X VF, source f9c573b (9 Dec 2026)

Hardware: **AMD Instinct MI300X VF (gfx942)**, AMD Developer Cloud, one GPU.
Not MI325X or MI355X: keep these numbers separate from the paper's AMD tables.
Source: `git archive` of commit f9c573b (branch certify-matched, local only).
The `git:` line in each env.txt comes from a repository on the cloud image, not
from this code; the `source:` line is the one that identifies the code.

Contents (results/amd/):
- `*_T1729Z`: device suites. tceig 341/341, including the certificate cases.
- `*_matched_low`, `*_matched_moderate`: synthetic matched-accuracy runs.
- `*_matched_real`: Long Beach OPERA CSLC stack, 64 dates, 512x1024. Rebuilt
  9 Dec; identical to the paper's stack (same dates and crop; N=16 gap
  statistics agree to 10 digits). dolphin input check: max |C - C_ref| = 1.8e-6.

## Caveats before citing anything

1. **The strict criterion (p99 within target and no sampled pixel > 0.1 rad)
   is not bisected for dolphin.** Its picks have huge slack (e.g. 2933x) and
   sit between coarse caps, so the strict ratios are upper bounds. Brackets
   on real data, from the dolphin grid:
   - N=16: cap 100 has 3 pixels > 0.1, cap 150 has none, so dolphin's time
     is 68-97 ms and the ratio is between about 2.1x and 3.7x.
   - N=48: cap 200 fails (2 pixels), cap 300 passes, so the ratio is between
     about 6x and 8.9x.
   - N=64: cap 300 still fails (1 pixel); only cap1000_tol3e-5 passes, at
     7.6 s. A value of 22.9x is not a fair number.
2. **The strict criterion depends on 1-3 pixels out of 4096.** dolphin's
   per-pixel errors were not saved, so we cannot check whether those pixels
   have a near-degenerate leading pair, where the reference vector itself is
   ill-conditioned.
3. **dolphin crashes (SIGSEGV, rc -11), deterministic, in isolated processes**:
   at caps 500 and 1000 on all inputs, and at cap 122 in one case. None of the
   p99 picks are affected.
4. **The harness tceig times run about 10% above** the standard benchmark on
   the same machine (seen in run 1). Ratios within the harness are
   consistent; do not quote absolute times until this is explained.
5. These are the phase-linking step only, not a full workflow.
