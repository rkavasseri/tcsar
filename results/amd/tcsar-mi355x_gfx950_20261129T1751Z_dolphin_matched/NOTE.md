# Matched-accuracy sweep (MI355X, low coherence)

- `dolphin_matched.jsonl`: dolphin power iteration (vmapped, tol 1e-7) at caps
  50/200/1000/5000.
- **Use `evd_ms` from this file.** Its `cov_ms` (and so `cov_evd_ms`) is
  inflated: this run's script re-jitted the covariance function on every
  repetition, which is fixed in the bench since. For the covariance time, use
  `cov_ms` from the same-arch regular run in
  `../tcsar-mi355x_gfx950_20261129T1731Z_dolphin/dolphin.jsonl` (same model,
  sizes and windows).
- The job segfaulted (rc 139) at N=64 with cap 1000, so N=64 has caps 50 and
  200 only.
