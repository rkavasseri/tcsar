#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Matched-accuracy comparison: tceig vs dolphin on identical inputs.

Fixes the weaknesses of the earlier sweep (paper review R2):
  * one serialized input stack for both codes (synthetic, or a real crop);
  * one complex128 reference (numpy eigh of the sample coherence, same window)
    on one common set of interior pixels, used for every method;
  * both sides swept: dolphin over (iteration cap, tolerance), tceig over its
    tolerance, HERK precision and the leading-eigenvalue certificate;
  * complete pipelines timed on the same GPU in the same job (stack in device
    memory -> leading vector), median and p10/p90 over repetitions;
  * explicit common accuracy targets fixed in advance; for each target the
    fastest setting of each code that meets it is compared.

Steps (see run_matched.sh):
  make    --out D [--synthetic low|moderate | --stack s.bin --dates n --rows r --cols c]
          writes D/stack.bin, D/samples.u32, D/meta.json, D/ref_N<n>.npy
  dolphin --dir D --n N           dolphin grid for one N (run once per N, own process)
  report  --dir D                 errors, targets, speedups -> D/report.json, D/report.md
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_dolphin import _ensure_osgeo, make_stack  # noqa: E402

WINDOWS = {16: (7, 7), 32: (9, 9), 48: (11, 11), 64: (11, 15)}
# Fixed in advance: p99 over sample pixels of the max-over-dates phase error (rad).
TARGETS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5)
SCENARIOS = {"low": (0.5, 0.0, 2.0), "moderate": (0.8, 0.2, 6.0)}
# dolphin grid: caps at a tight tolerance (the cap stops it), and tolerances at a
# high cap (the tolerance stops it).
DOLPHIN_GRID = [(cap, 1e-7) for cap in (10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000)] + \
               [(1000, tol) for tol in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)]


def coherence(stack, r, c, wr, wc):
    z = stack[:, r - wr // 2:r + wr // 2 + 1, c - wc // 2:c + wc // 2 + 1].reshape(stack.shape[0], -1)
    z = z.astype(np.complex128)
    C = z @ z.conj().T / z.shape[1]
    d = np.sqrt(np.real(np.diag(C)))
    return C / np.outer(d, d)


def phase_errs(v, vref):
    """Per-pixel max over dates of |phase error|, date 0 as reference."""
    a = v * np.conj(v[..., :1])
    b = vref * np.conj(vref[..., :1])
    return np.abs(np.angle(a * np.conj(b))).max(axis=-1)


def summary(d):
    return {"p50": float(np.median(d)), "p99": float(np.quantile(d, 0.99)), "max": float(d.max())}


def load_meta(d):
    with open(os.path.join(d, "meta.json")) as f:
        return json.load(f)


def cmd_make(a):
    os.makedirs(a.out, exist_ok=True)
    if a.stack:
        dates, rows, cols = a.dates, a.rows, a.cols
        stack = np.fromfile(a.stack, dtype=np.complex64).reshape(dates, rows, cols)
        src = {"kind": "file", "path": os.path.abspath(a.stack)}
    else:
        dates, rows, cols = 64, a.rows or 256, a.cols or 512
        g0, ginf, tau = SCENARIOS[a.synthetic]
        stack = make_stack(dates, rows, cols, g0, ginf, tau, a.seed)
        src = {"kind": "synthetic", "scenario": a.synthetic, "g0": g0, "ginf": ginf, "tau": tau, "seed": a.seed}
    stack.astype(np.complex64).tofile(os.path.join(a.out, "stack.bin"))
    # Common interior sample: inside the largest window's margins, so every N and
    # every code uses the same full centred window at every sample pixel.
    mr = max(w[0] for w in WINDOWS.values()) // 2
    mc = max(w[1] for w in WINDOWS.values()) // 2
    rng = np.random.default_rng(a.seed + 1)
    rr = rng.integers(mr, rows - mr, a.samples)
    cc = rng.integers(mc, cols - mc, a.samples)
    idx = (rr * cols + cc).astype(np.uint32)
    idx.tofile(os.path.join(a.out, "samples.u32"))
    meta = {"dates": dates, "rows": rows, "cols": cols, "samples": int(a.samples), "source": src, "windows": WINDOWS,
            "targets_p99_rad": TARGETS, "created_utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    for n, (wr, wc) in WINDOWS.items():
        if n > dates:
            continue
        sub = stack[dates - n:]
        Cs = np.stack([coherence(sub, r, c, wr, wc) for r, c in zip(rr, cc)])
        w, V = np.linalg.eigh(Cs)
        np.save(os.path.join(a.out, f"ref_N{n}.npy"), V[:, :, -1])
        np.save(os.path.join(a.out, f"refC_N{n}.npy"), Cs.astype(np.complex64))
        gap = (w[:, -1] - w[:, -2]) / w[:, -1]
        meta[f"N{n}"] = {"rel_gap_p10": float(np.quantile(gap, 0.1)), "rel_gap_median": float(np.median(gap)),
                         "mean_abs_offdiag_coh": float(np.mean(np.abs(Cs[:, ~np.eye(n, dtype=bool)])))}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))
    return 0


def timed(fn, reps):
    import jax
    jax.block_until_ready(fn())  # compile + warm up
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        t.append((time.perf_counter() - t0) * 1e3)
    t = np.sort(np.array(t))
    q = lambda x: float(t[min(len(t) - 1, int(x * (len(t) - 1) + 0.5))])
    return {"ms": q(0.5), "ms_p10": q(0.1), "ms_p90": q(0.9), "ms_min": float(t[0]), "reps": reps}


def cmd_dolphin(a):
    meta = load_meta(a.dir)
    n = a.n
    wr, wc = WINDOWS[n]
    stubbed = _ensure_osgeo()
    import jax
    import jax.numpy as jnp
    from dolphin._types import HalfWindow, Strides
    from dolphin.phase_link import covariance
    from dolphin.phase_link._eigenvalues import eigh_largest_stack, power_iteration

    dates, rows, cols = meta["dates"], meta["rows"], meta["cols"]
    full = np.fromfile(os.path.join(a.dir, "stack.bin"), dtype=np.complex64).reshape(dates, rows, cols)
    slc = jnp.asarray(full[dates - n:])
    del full
    idx = np.fromfile(os.path.join(a.dir, "samples.u32"), dtype=np.uint32).astype(np.int64)
    vref = np.load(os.path.join(a.dir, f"ref_N{n}.npy"))
    Cref = np.load(os.path.join(a.dir, f"refC_N{n}.npy"))
    hw, st = HalfWindow(y=wr // 2, x=wc // 2), Strides(y=1, x=1)
    out = open(os.path.join(a.dir, f"dolphin_N{n}.jsonl"), "a")
    base = {"bench": "matched", "impl": "dolphin", "N": n, "window": f"{wr}x{wc}", "pixels": rows * cols,
            "device": str(jax.devices()[0]), "jax": jax.__version__, "gdal_stubbed": stubbed}
    try:
        import dolphin
        base["dolphin"] = dolphin.__version__
    except Exception:
        pass

    def emit(rec):
        line = json.dumps({**base, **rec})
        print(line, flush=True)
        out.write(line + "\n")
        out.flush()

    # Same problem? dolphin's matrices at the sample pixels vs the reference coherence.
    try:
        cov = jax.jit(lambda s: covariance.estimate_stack_covariance(s, hw, st))
        C = np.asarray(cov(slc)).reshape(-1, n, n)[idx]
        emit({"variant": "input_check", "max_abs_C_minus_ref": float(np.abs(C - Cref).max())})
        del C
    except Exception as e:
        emit({"variant": "input_check", "error": f"{type(e).__name__}: {str(e)[:160]}"})

    def one(name, f, extra):
        try:
            rec = timed(lambda: f(slc), a.reps)
            _, v = f(slc)
            vd = np.asarray(v).reshape(rows * cols, n)[idx].astype(np.complex128)
            rec.update({f"dphi_{k}": x for k, x in summary(phase_errs(vd, vref)).items()})
            emit({"variant": name, **extra, **rec})
            del v
        except Exception as e:  # e.g. out of memory: record and continue
            emit({"variant": name, **extra, "error": f"{type(e).__name__}: {str(e)[:160]}"})

    # Default EVD path as shipped (eigh_largest_stack), then the grid. Every
    # setting is one jitted function from the stack: covariance + power iteration.
    one("default", jax.jit(lambda s: eigh_largest_stack(covariance.estimate_stack_covariance(s, hw, st))), {})
    for cap, tol in DOLPHIN_GRID:
        f = jax.jit(lambda s, cap=cap, tol=tol: jax.vmap(jax.vmap(
            lambda M: power_iteration(M, tol=tol, max_iters=cap)))(covariance.estimate_stack_covariance(s, hw, st)))
        one(f"cap{cap}_tol{tol:g}", f, {"max_iters": cap, "tol": tol})
    return 0


def read_jsonl(paths):
    recs = []
    for p in paths:
        with open(p) as f:
            recs += [json.loads(l) for l in f if l.strip().startswith("{")]
    return recs


def cmd_report(a):
    meta = load_meta(a.dir)
    idx_n = meta["samples"]
    rows_out, lines = {}, []
    lines.append(f"# Matched-accuracy report\n\nsource: `{json.dumps(meta['source'])}`, "
                 f"{meta['rows']}x{meta['cols']} pixels, {idx_n} common sample pixels, complex128 eigh reference.\n"
                 "Error: per-pixel max over dates of |phase error| (rad, date 0 reference); p99 over samples.\n"
                 "Time: complete pipeline from the stack in device memory, median (p10-p90) over repetitions.\n")
    for n in WINDOWS:
        if f"N{n}" not in meta:
            continue
        vref = np.load(os.path.join(a.dir, f"ref_N{n}.npy"))
        cands = []
        for r in read_jsonl(glob.glob(os.path.join(a.dir, f"tceig_N{n}.jsonl"))):
            fn = os.path.join(a.dir, f"tceig_N{n}_{r['variant']}.bin")
            if not os.path.exists(fn):
                continue
            v = np.fromfile(fn, dtype=np.complex64).reshape(idx_n, n).astype(np.complex128)
            r.update({f"dphi_{k}": x for k, x in summary(phase_errs(v, vref)).items()})
            cands.append(r)
        cands += [r for r in read_jsonl(glob.glob(os.path.join(a.dir, f"dolphin_N{n}.jsonl")))
                  if "dphi_p99" in r]
        checks = [r for r in read_jsonl(glob.glob(os.path.join(a.dir, f"dolphin_N{n}.jsonl")))
                  if r.get("variant") == "input_check"]
        res = {"settings": cands, "input_check": checks, "targets": []}
        lines.append(f"\n## N = {n} (window {WINDOWS[n][0]}x{WINDOWS[n][1]}, "
                     f"median relative gap {meta[f'N{n}']['rel_gap_median']:.3f})\n")
        if checks:
            lines.append(f"dolphin input vs reference coherence, max |dC| on samples: "
                         f"{checks[-1].get('max_abs_C_minus_ref', checks[-1].get('error'))}\n")
        lines.append("| setting | p50 | p99 | max | ms (p10-p90) | non-conv |\n|---|---|---|---|---|---|")
        for r in sorted(cands, key=lambda r: (r["impl"], r["ms"])):
            lines.append(f"| {r['impl']} {r['variant']} | {r['dphi_p50']:.2e} | {r['dphi_p99']:.2e} | "
                         f"{r['dphi_max']:.2e} | {r['ms']:.3f} ({r['ms_p10']:.3f}-{r['ms_p90']:.3f}) | "
                         f"{r.get('nonconverged', '')} |")
        lines.append("\n| p99 target (rad) | fastest tceig | ms | fastest certified tceig | ms | fastest dolphin | ms "
                     "| dolphin/tceig | dolphin/certified |\n|---|---|---|---|---|---|---|---|---|")
        for tgt in TARGETS:
            def fastest(pred):
                ok = [r for r in cands if pred(r) and r["dphi_p99"] <= tgt and not r.get("nonconverged")]
                return min(ok, key=lambda r: r["ms"]) if ok else None
            t = fastest(lambda r: r["impl"] == "tceig")
            tc = fastest(lambda r: r["impl"] == "tceig" and "_cert1_" in r["variant"])
            d = fastest(lambda r: r["impl"] == "dolphin")

            def ratio(x):
                if not (x and d and x["ms"] > 0 and x["ms_p90"] > 0):
                    return None, None
                # Conservative ratio: dolphin's fast end against tceig's slow end.
                return d["ms"] / x["ms"], d["ms_p10"] / x["ms_p90"]
            r1, r1lo = ratio(t)
            r2, r2lo = ratio(tc)
            res["targets"].append({"target_p99": tgt, "tceig": t and t["variant"], "tceig_ms": t and t["ms"],
                                   "tceig_certified": tc and tc["variant"], "tceig_certified_ms": tc and tc["ms"],
                                   "dolphin": d and d["variant"], "dolphin_ms": d and d["ms"],
                                   "speedup": r1, "speedup_conservative": r1lo,
                                   "speedup_certified": r2, "speedup_certified_conservative": r2lo})
            fmt = lambda r: f"{r['variant']} | {r['ms']:.3f}" if r else "not met | -"
            fr = lambda a, b: "%.2fx (>= %.2fx)" % (a, b) if a else "-"
            lines.append(f"| {tgt:.0e} | {fmt(t)} | {fmt(tc)} | {fmt(d)} | {fr(r1, r1lo)} | {fr(r2, r2lo)} |")
        rows_out[f"N{n}"] = res
    with open(os.path.join(a.dir, "report.json"), "w") as f:
        json.dump({"meta": meta, "results": rows_out}, f, indent=1)
    with open(os.path.join(a.dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("--out", required=True)
    m.add_argument("--synthetic", choices=sorted(SCENARIOS), default="low")
    m.add_argument("--stack")
    m.add_argument("--dates", type=int)
    m.add_argument("--rows", type=int)
    m.add_argument("--cols", type=int)
    m.add_argument("--samples", type=int, default=4096)
    m.add_argument("--seed", type=int, default=2026)
    d = sp.add_parser("dolphin")
    d.add_argument("--dir", required=True)
    d.add_argument("--n", type=int, required=True, choices=sorted(WINDOWS))
    d.add_argument("--reps", type=int, default=11)
    r = sp.add_parser("report")
    r.add_argument("--dir", required=True)
    a = ap.parse_args()
    return {"make": cmd_make, "dolphin": cmd_dolphin, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
