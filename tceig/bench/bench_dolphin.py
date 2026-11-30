#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Baseline: dolphin (JPL/OPERA, JAX) phase linking on GPU, same problems as
bench_phase_link.cu.

Same synthetic model as bench_phase_link.cu (exponential decorrelation, iid
pixels drawn from one N x N coherence model with random date phases), same
image sizes, windows and N. Times dolphin's own jitted functions:

  cov       dolphin.phase_link.covariance.estimate_stack_covariance (window coherence)
  evd       dolphin.phase_link._eigenvalues.eigh_largest_stack (vmapped power iteration,
            dolphin defaults tol 1e-5, max 50 iters): the same work as the fused kernel
  cov+evd   both, as one jitted function (the like-for-like end-to-end number)
  cov+emi   covariance + process_coherence_matrices(use_evd=False, compute_crlb=False):
            dolphin's production default estimator (EMI), for reference

Accuracy: leading-eigenvector phases of dolphin's EVD vs numpy.linalg.eigh on a
subsample of the same coherence matrices (max |dphi| over dates; p50 / p99).

  python3 bench_dolphin.py [--small] [--out file.jsonl]
"""
import argparse
import json
import math
import sys
import time

import numpy as np


def make_stack(n, rows, cols, g0, ginf, tau, seed):
    rng = np.random.default_rng(seed)
    phi = np.concatenate([[0.0], rng.uniform(-np.pi, np.pi, n - 1)])
    d = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    gam = np.where(d == 0, 1.0, (g0 - ginf) * np.exp(-d / tau) + ginf)
    S = gam * np.exp(1j * (phi[:, None] - phi[None, :]))
    L = np.linalg.cholesky(S + 1e-12 * np.eye(n))
    P = rows * cols
    g = (rng.standard_normal((n, P)) + 1j * rng.standard_normal((n, P))) * math.sqrt(0.5)
    return (L @ g).astype(np.complex64).reshape(n, rows, cols)


def median_ms(fn, reps):
    import jax

    jax.block_until_ready(fn())  # compile + warm up
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        t.append((time.perf_counter() - t0) * 1e3)
    t.sort()
    return t[len(t) // 2]


def phase_err(v, vref):
    # date-0 referenced phases; max over dates, per pixel
    a = v * np.conj(v[..., :1])
    b = vref * np.conj(vref[..., :1])
    d = np.abs(np.angle(a * np.conj(b))).max(axis=-1)
    return float(np.median(d)), float(np.quantile(d, 0.99))


def _ensure_osgeo():
    """dolphin imports GDAL (osgeo) at package import for its raster I/O; the
    functions timed here never use it. If GDAL's Python bindings are missing,
    install an inert stub so the import succeeds. Returns True if stubbed."""
    if getattr(_ensure_osgeo, "stubbed", None) is not None:
        return _ensure_osgeo.stubbed
    _ensure_osgeo.stubbed = False
    try:
        import osgeo  # noqa: F401
        return False
    except ImportError:
        _ensure_osgeo.stubbed = True
        import types
        from unittest import mock
        osgeo = types.ModuleType("osgeo")
        for name in ("gdal", "gdal_array", "gdalconst", "osr", "ogr"):
            m = mock.MagicMock(name=f"osgeo.{name}")
            setattr(osgeo, name, m)
            sys.modules[f"osgeo.{name}"] = m
        sys.modules["osgeo"] = osgeo
        return True


def run(n, rows, cols, wr, wc, g0, ginf, tau, reps, out):
    stubbed = _ensure_osgeo()
    import jax
    import jax.numpy as jnp
    from dolphin.phase_link import covariance
    from dolphin.phase_link._core import process_coherence_matrices
    from dolphin.phase_link._eigenvalues import eigh_largest_stack
    from dolphin._types import HalfWindow, Strides

    hw, st = HalfWindow(y=wr // 2, x=wc // 2), Strides(y=1, x=1)
    slc = jnp.asarray(make_stack(n, rows, cols, g0, ginf, tau, 1234 + n))

    cov = jax.jit(lambda s: covariance.estimate_stack_covariance(s, hw, st))
    evd = jax.jit(lambda C: eigh_largest_stack(C))
    cov_evd = jax.jit(lambda s: eigh_largest_stack(covariance.estimate_stack_covariance(s, hw, st)))
    cov_emi = jax.jit(lambda s: process_coherence_matrices(
        covariance.estimate_stack_covariance(s, hw, st), use_evd=False, compute_crlb=False))

    rec = {"bench": "phase_link", "impl": "dolphin_jax", "N": n, "window": f"{wr}x{wc}", "pixels": rows * cols,
           "g0": g0, "ginf": ginf, "tau": tau, "jax": jax.__version__, "device": str(jax.devices()[0]),
           "gdal_stubbed": stubbed}
    try:
        import dolphin
        rec["dolphin"] = dolphin.__version__
    except Exception:
        pass
    try:
        C = jax.block_until_ready(cov(slc))
        rec["cov_ms"] = median_ms(lambda: cov(slc), reps)
        rec["evd_ms"] = median_ms(lambda: evd(C), reps)
        rec["cov_evd_ms"] = median_ms(lambda: cov_evd(slc), reps)
        try:
            rec["cov_emi_ms"] = median_ms(lambda: cov_emi(slc), reps)
        except Exception as e:  # EMI needs more memory (LU per pixel)
            rec["cov_emi_error"] = type(e).__name__
        # Accuracy of dolphin's EVD (power iteration) vs exact eigh, 4096-pixel subsample.
        _, v = evd(C)
        Cn = np.asarray(C).reshape(-1, n, n)
        vn = np.asarray(v).reshape(-1, n)
        idx = np.random.default_rng(0).choice(Cn.shape[0], size=min(4096, Cn.shape[0]), replace=False)
        w, V = np.linalg.eigh(Cn[idx].astype(np.complex128))
        p50, p99 = phase_err(vn[idx], V[:, :, -1])
        rec["dphi_p50_vs_eigh"], rec["dphi_p99_vs_eigh"] = p50, p99
        rec["us_per_px_cov_evd"] = 1e3 * rec["cov_evd_ms"] / (rows * cols)
        del C
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    line = json.dumps(rec)
    print(line, flush=True)
    if out:
        out.write(line + "\n")
        out.flush()


def run_matched(n, rows, cols, wr, wc, g0, ginf, tau, reps, out, caps):
    """Matched-accuracy sweep: dolphin's power iteration with the iteration cap raised
    (tol tightened to 1e-7 so the cap is what stops it); time and phase error per cap."""
    stubbed = _ensure_osgeo()
    import jax
    import jax.numpy as jnp
    from dolphin.phase_link import covariance
    from dolphin.phase_link._eigenvalues import power_iteration
    from dolphin._types import HalfWindow, Strides

    hw, st = HalfWindow(y=wr // 2, x=wc // 2), Strides(y=1, x=1)
    slc = jnp.asarray(make_stack(n, rows, cols, g0, ginf, tau, 1234 + n))
    cov = jax.jit(lambda s: covariance.estimate_stack_covariance(s, hw, st))  # jit once (timing)
    C = jax.block_until_ready(cov(slc))
    cov_ms = median_ms(lambda: cov(slc), reps)
    Cn = np.asarray(C).reshape(-1, n, n)
    idx = np.random.default_rng(0).choice(Cn.shape[0], size=min(4096, Cn.shape[0]), replace=False)
    _, V = np.linalg.eigh(Cn[idx].astype(np.complex128))
    for cap in caps:
        f = jax.jit(lambda A, cap=cap: jax.vmap(jax.vmap(lambda M: power_iteration(M, tol=1e-7, max_iters=cap)))(A))
        ms = median_ms(lambda: f(C), reps)
        _, v = f(C)
        p50, p99 = phase_err(np.asarray(v).reshape(-1, n)[idx], V[:, :, -1])
        rec = {"bench": "phase_link", "impl": "dolphin_power_matched", "N": n, "window": f"{wr}x{wc}",
               "pixels": rows * cols, "g0": g0, "ginf": ginf, "tau": tau, "max_iters": cap, "tol": 1e-7,
               "cov_ms": cov_ms, "evd_ms": ms, "cov_evd_ms": cov_ms + ms, "dphi_p50_vs_eigh": p50,
               "dphi_p99_vs_eigh": p99, "device": str(jax.devices()[0]), "jax": jax.__version__, "gdal_stubbed": stubbed}
        line = json.dumps(rec)
        print(line, flush=True)
        if out:
            out.write(line + "\n")
            out.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="smoke test (CPU ok)")
    ap.add_argument("--matched", action="store_true",
                    help="low-coherence matched-accuracy sweep over power-iteration caps instead of the default bench")
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows, cols = (16, 16) if a.tiny else (64, 128) if a.small else (256, 512)
    out = open(a.out, "w") if a.out else None
    if a.matched:
        for n, wr, wc in ((16, 7, 7), (32, 9, 9), (48, 11, 11), (64, 11, 15)):
            run_matched(n, rows, cols, wr, wc, 0.5, 0.0, 2.0, a.reps, out, (50, 200, 1000, 5000))
        return 0
    for hard in (0, 1):
        g0, ginf, tau = (0.5, 0.0, 2.0) if hard else (0.8, 0.2, 6.0)
        for n, wr, wc in ((16, 7, 7), (32, 9, 9), (48, 11, 11), (64, 11, 15)):
            run(n, rows, cols, wr, wc, g0, ginf, tau, a.reps, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
