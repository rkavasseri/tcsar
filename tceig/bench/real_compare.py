#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Real-stack comparison: tceig vs dolphin vs an exact eigensolver.

Reads a raw complex64 stack [date][row][col] (e.g. a crop of OPERA CSLC-S1
bursts), takes the N most recent dates for N = 16, 32, 48, 64 with the
synthetic benchmark's windows, and on 4096 random interior pixels (where every
method uses the same centred window) computes the exact leading eigenvector of
the sample coherence with numpy.linalg.eigh (complex128). Reports:
  - tceig's phase error (from bench_real's <prefix>_N<n>.bin outputs), and
  - with --dolphin: dolphin's EVD path (jitted covariance + vmapped power
    iteration, defaults) time and phase error on the same stack and GPU.

  python3 real_compare.py --stack s.bin --dates 64 --rows 512 --cols 1024 \
      --tceig-prefix out/real [--dolphin] [--out real.jsonl]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_dolphin import _ensure_osgeo, median_ms, phase_err  # noqa: E402

WINDOWS = {16: (7, 7), 32: (9, 9), 48: (11, 11), 64: (11, 15)}


def coherence(stack, r, c, wr, wc):
    z = stack[:, r - wr // 2:r + wr // 2 + 1, c - wc // 2:c + wc // 2 + 1].reshape(stack.shape[0], -1)
    z = z.astype(np.complex128)
    C = z @ z.conj().T / z.shape[1]
    d = np.sqrt(np.real(np.diag(C)))
    return C / np.outer(d, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--dates", type=int, required=True)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--cols", type=int, required=True)
    ap.add_argument("--tceig-prefix", default=None)
    ap.add_argument("--dolphin", action="store_true")
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    full = np.fromfile(a.stack, dtype=np.complex64).reshape(a.dates, a.rows, a.cols)
    out = open(a.out, "w") if a.out else None
    rng = np.random.default_rng(0)
    for n, (wr, wc) in WINDOWS.items():
        if n > a.dates:
            continue
        stack = full[a.dates - n:]
        rr = rng.integers(wr // 2, a.rows - wr // 2, a.samples)
        cc = rng.integers(wc // 2, a.cols - wc // 2, a.samples)
        Cs = np.stack([coherence(stack, r, c, wr, wc) for r, c in zip(rr, cc)])
        w, V = np.linalg.eigh(Cs)
        vref = V[:, :, -1]
        gap = (w[:, -1] - w[:, -2]) / w[:, -1]
        rec = {"bench": "phase_link_real", "N": n, "window": f"{wr}x{wc}", "pixels": a.rows * a.cols,
               "samples": a.samples, "rel_gap_p10": float(np.quantile(gap, 0.1)),
               "rel_gap_median": float(np.median(gap)), "mean_abs_offdiag_coh": float(
                   np.mean(np.abs(Cs[:, ~np.eye(n, dtype=bool)])))}
        if a.tceig_prefix:
            fn = f"{a.tceig_prefix}_N{n}.bin"
            if os.path.exists(fn):
                ph = np.fromfile(fn, dtype=np.complex64).reshape(a.rows * a.cols, n)
                rec["tceig_dphi_p50_vs_eigh"], rec["tceig_dphi_p99_vs_eigh"] = phase_err(
                    ph[rr * a.cols + cc].astype(np.complex128), vref)
        if a.dolphin:
            try:
                stubbed = _ensure_osgeo()
                import jax
                import jax.numpy as jnp
                from dolphin._types import HalfWindow, Strides
                from dolphin.phase_link import covariance
                from dolphin.phase_link._eigenvalues import eigh_largest_stack
                hw, st = HalfWindow(y=wr // 2, x=wc // 2), Strides(y=1, x=1)
                slc = jnp.asarray(stack)
                cov_evd = jax.jit(lambda s: eigh_largest_stack(covariance.estimate_stack_covariance(s, hw, st)))
                rec["dolphin_cov_evd_ms"] = median_ms(lambda: cov_evd(slc), a.reps)
                _, v = cov_evd(slc)
                vd = np.asarray(v).reshape(a.rows * a.cols, n)[rr * a.cols + cc]
                rec["dolphin_dphi_p50_vs_eigh"], rec["dolphin_dphi_p99_vs_eigh"] = phase_err(
                    vd.astype(np.complex128), vref)
                rec["dolphin_device"], rec["jax"], rec["gdal_stubbed"] = str(jax.devices()[0]), jax.__version__, stubbed
                del slc, v
            except Exception as e:  # e.g. GPU out of memory: keep the tceig / reference results
                rec["dolphin_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        line = json.dumps(rec)
        print(line, flush=True)
        if out:
            out.write(line + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
