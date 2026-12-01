#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Generate the paper's tables from the committed raw results (JSON lines).

  python3 paper/pasc27/figures/make_tables.py      # from the repo root
Writes paper/pasc27/generated/table_amd.tex and table_dolphin.tex.
"""
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "paper", "pasc27", "generated")

AMD_RUNS = {  # label -> results dir (same-session baselines)
    "MI325X": "results/amd/tcsar-mi325x_gfx942_20261129T1631Z_baselines",
    "MI355X": "results/amd/tcsar-mi355x_gfx950_20261129T1712Z_baselines",
}
# Same-session dolphin vs tceig runs (dolphin needs its own session: JAX + GPU memory).
DOLPHIN_RUNS = {
    "MI355X": "results/amd/tcsar-mi355x_gfx950_20261129T1731Z_dolphin",
}
LIBS = ("vendor", "vendor_partial", "magma", "dolphin_jax")


def load(path):
    rows = []
    for f in glob.glob(os.path.join(ROOT, path)):
        for line in open(f):
            line = line.strip()
            if line.startswith("{"):
                rows.append(json.loads(line))
    return rows


def group(rows):
    g = defaultdict(dict)
    for r in rows:
        g[(r["N"], r["g0"])][r["impl"]] = r
    return g


def best_fused(d):
    """The timed tceig configuration: the FP16x3 default (FP32 default on GPUs without it)."""
    for k in ("fp16x3herk", "fp32"):
        if d.get(k, {}).get("ms", -1) > 0:
            return d[k]
    return None


def fp16x3_agreement(paths):
    """Max over rows of the FP16x3 kernel's p99 phase difference from the FP32 kernel."""
    v = [r["dphi_p99_vs_fp32"] for p in paths for r in load(p)
         if r.get("impl") == "fp16x3herk" and r.get("dphi_p99_vs_fp32", -1) > 0]
    return max(v) if v else None


def cell(lib, fused):
    if not lib or lib.get("ms", -1) <= 0:
        return "--"
    if lib.get("info_bad", 0) or lib.get("status", 0):
        return r"fails"
    return rf"{lib['ms']:.1f} ({lib['ms'] / fused['ms']:.1f}$\times$)"


def table_amd():
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Time (ms) for 131{,}072 pixels, from the SLC stack to phasors; in parentheses, "
             r"slowdown relative to \tceig. All pipelines in the same session on the same GPU. "
             r"``fails'': the solver returned errors for the batch.}",
             r"\label{tab:amd}", r"\small",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"GPU & $N$, coherence & \tceig & MAGMA 2.10 & hipSOLVER heevj & rocSOLVER heevx & dolphin (JAX) \\",
             r"\midrule"]
    for label, path in AMD_RUNS.items():
        g = group(load(os.path.join(path, "tceig_bench.jsonl")) + load(os.path.join(path, "dolphin.jsonl")))
        for (n, g0) in sorted(g):
            d = g[(n, g0)]
            f = best_fused(d)
            if not f:
                continue
            dol = d.get("dolphin_jax")
            dcell = "--"
            if dol and dol.get("cov_evd_ms"):
                dcell = rf"{dol['cov_evd_ms']:.1f} ({dol['cov_evd_ms'] / f['ms']:.1f}$\times$)"
            coh = "moderate" if g0 > 0.6 else "low"
            lines.append(rf"{label} & {n}, {coh} & {f['ms']:.1f} & {cell(d.get('magma'), f)} & "
                         rf"{cell(d.get('vendor'), f)} & {cell(d.get('vendor_partial'), f)} & {dcell} \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def table_dolphin():
    """Speed and accuracy vs dolphin; uses AMD dolphin rows if present, else the T4 run."""
    srcs = [(lab, os.path.join(p, "dolphin.jsonl"), os.path.join(p, "tceig_bench.jsonl")) for lab, p in DOLPHIN_RUNS.items()]
    srcs.append(("T4", "tceig/results/t4_dolphin_vs_fused_small.jsonl", "tceig/results/t4_dolphin_vs_fused_small.jsonl"))
    a = fp16x3_agreement([t for _, _, t in srcs])
    AGREE = f"{a:.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}" if a else "--"
    AGREE = "$" + AGREE + "$" if a else AGREE
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{\tceig vs dolphin's GPU EVD path (jitted covariance + vmapped power iteration) and its "
             r"default EMI estimator. $\delta\phi_{99}$: 99th-percentile max phase error over dates, dolphin against "
             r"\texttt{numpy.linalg.eigh}; \tceig column: the FP32 \tceig kernel against the vendor full eigensolver "
             r"(\texttt{heevj}). The timed FP16x3 kernel agrees with the FP32 kernel to " + AGREE + r"~rad (p99, all rows).}",
             r"\label{tab:dolphin}", r"\small", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"GPU & $N$, coh. & \tceig ms & dolphin EVD ms & EMI ms & dolphin $\delta\phi_{99}$ & \tceig $\delta\phi_{99}$ \\", r"\midrule"]
    any_rows = False
    for lab, dpath, tpath in srcs:
        rows = load(dpath) + (load(tpath) if tpath != dpath else [])
        g = group(rows)
        got = False
        for (n, g0) in sorted(g):
            d = g[(n, g0)]
            dol, f = d.get("dolphin_jax"), best_fused(d)
            if not dol or not f or not dol.get("cov_evd_ms"):
                continue
            coh = "mod." if g0 > 0.6 else "low"
            emi = f"{dol['cov_emi_ms']:.1f}" if dol.get("cov_emi_ms") else "--"
            tv = d.get("vendor", {}).get("dphi_p99_vs_fp32", -1)
            tcell = f"{tv:.1e}" if tv and tv > 0 else "--"
            lines.append(rf"{lab} & {n}, {coh} & {f['ms']:.1f} & {dol['cov_evd_ms']:.1f} & {emi} & "
                         rf"{dol['dphi_p99_vs_eigh']:.1e} & {tcell} \\")
            got = any_rows = True
        if got:
            lines.append(r"\midrule")
    if any_rows:
        lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


MATCHED = {  # MI355X low-coherence matched-accuracy sweep (evd_ms from here, cov_ms from DOLPHIN_RUNS)
    "MI355X": "results/amd/tcsar-mi355x_gfx950_20261129T1751Z_dolphin_matched",
}


def table_matched():
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Matched accuracy at low coherence (MI355X, 131{,}072 pixels): dolphin's power iteration "
             r"at the tested iteration caps, with tolerance tightened from $10^{-5}$ to $10^{-7}$. dolphin time = covariance "
             r"(regular session) + power iteration (this sweep), measured in separate sessions; the caps are the settings "
             r"tested, not the smallest cap meeting a target. $\delta\phi_{99}$ against an exact eigensolver; \tceig: "
             r"FP16x3 time, FP32-kernel accuracy (Table~\ref{tab:dolphin}).}",
             r"\label{tab:matched}", r"\small", r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$N$ & cap & dolphin ms & dolphin $\delta\phi_{99}$ & \tceig ms ($\delta\phi_{99}$) \\", r"\midrule"]
    for gpu, path in MATCHED.items():
        cov = {r["N"]: r["cov_ms"] for r in load(os.path.join(DOLPHIN_RUNS[gpu], "dolphin.jsonl")) if r["g0"] < 0.6}
        t = group(load(os.path.join(path, "tceig_bench.jsonl")))
        rows = sorted(load(os.path.join(path, "dolphin_matched.jsonl")), key=lambda r: (r["N"], r["max_iters"]))
        last = None
        for r in rows:
            d = t[(r["N"], 0.5)]
            f = best_fused(d)
            if last is not None and r["N"] != last:
                lines.append(r"\addlinespace")
            tv = d.get("vendor", {}).get("dphi_p99_vs_fp32", -1)
            first = r["N"] != last
            tcell = rf"{f['ms']:.1f} ({tv:.0e})" if first else ""
            lines.append(rf"{r['N'] if first else ''} & {r['max_iters']} & {cov[r['N']] + r['evd_ms']:.1f} & "
                         rf"{r['dphi_p99_vs_eigh']:.0e} & {tcell} \\")
            last = r["N"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


VARIANTS = [  # impl, description
    ("fp32", r"register Jacobi + cap (default, FP32 HERK)"),
    ("fp16x3herk", r"\quad + FP16x3 HERK on matrix cores"),
    ("fp32_nocap", r"register Jacobi, no occupancy cap"),
    ("fp32_lowreg", r"LDS Jacobi + $2\times2$ HERK tiles"),
    ("fp32_pjac", r"parallel (tournament) Jacobi"),
]


def table_registers():
    import math
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Register variants. VGPRs and spill from hipcc (identical on gfx942 and gfx950, all $N$); "
             r"waves: register-limited waves per SIMD (LDS can limit further, \S\ref{sec:registers}); time relative to the default, geometric mean "
             r"[range] over $N=16$--$64$ and both coherence levels (lower is better).}",
             r"\label{tab:registers}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrcc}", r"\toprule",
             r"variant & VGPR & spill B & waves & MI325X & MI355X \\", r"\midrule"]
    data = {}
    for gpu, path in AMD_RUNS.items():
        g = group(load(os.path.join(path, "tceig_bench.jsonl")))
        regs = {r["impl"]: r for r in load(os.path.join(path, "register_usage.jsonl")) if r["N"] == 32}
        data[gpu] = (g, regs)
    for impl, desc in VARIANTS:
        regs = next(iter(data.values()))[1].get(impl, {})
        cells = []
        for gpu in AMD_RUNS:
            g = data[gpu][0]
            rel = [g[k][impl]["ms"] / g[k]["fp32"]["ms"] for k in g if impl in g[k] and "fp32" in g[k]]
            gm = math.exp(sum(math.log(x) for x in rel) / len(rel))
            cells.append(rf"{gm:.2f} [{min(rel):.2f}--{max(rel):.2f}]" if impl != "fp32" else "1")
        lines.append(rf"{desc} & {regs.get('vgpr', '--')} & {regs.get('scratch_b_per_lane', '--')} & "
                     rf"{regs.get('waves_per_simd', '--')} & {cells[0]} & {cells[1]} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


REAL_RUNS = {  # Long Beach OPERA CSLC-S1 stack (64 x 512 x 1024); first existing wins per GPU label
    "MI355X": "results/amd/real_longbeach_mi355x",
    "MI325X": "results/amd/real_longbeach_mi325x",
    "T4": "tceig/results/real_t4",
}


def table_real():
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Real data: Sentinel-1 OPERA CSLC stack over Long Beach, CA (burst T071\_151230\_IW2, "
             r"Aug 2024--Dec 2025, 512$\times$1024 pixels = 524{,}288 problems; the $N$ most recent dates). Time from "
             r"the SLC stack to phasors. $\delta\phi_{99}$: 99th-percentile max phase error against "
             r"\texttt{numpy.linalg.eigh} on 4096 random interior pixels. ``OOM'': our untiled dolphin call (whole crop in one jitted function) exceeded GPU memory.}",
             r"\label{tab:real}", r"\small",
             r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"GPU & $N$ & \tceig ms & iters mean/max & \tceig $\delta\phi_{99}$ & dolphin ms & dolphin $\delta\phi_{99}$ & speedup \\",
             r"\midrule"]
    any_rows = False
    for gpu, path in REAL_RUNS.items():
        t = {}
        for r in load(os.path.join(path, "*.jsonl")):
            if r.get("impl") in ("fp16x3herk", "fp32_out"):
                t.setdefault(r["N"], {})["tceig"] = r
            elif "impl" not in r and r.get("bench") == "phase_link_real":
                t.setdefault(r["N"], {})["cmp"] = r
        got = False
        for n in sorted(t):
            if "tceig" not in t[n]:
                continue
            f, c = t[n]["tceig"], t[n].get("cmp", {})
            d_ms = c.get("dolphin_cov_evd_ms")
            dcell = f"{d_ms:.0f}" if d_ms else ("OOM" if "dolphin_error" in c or (c and not d_ms) else "--")
            dphi = f"{c['dolphin_dphi_p99_vs_eigh']:.1e}" if c.get("dolphin_dphi_p99_vs_eigh") is not None else "--"
            tphi = f"{c['tceig_dphi_p99_vs_eigh']:.1e}" if c.get("tceig_dphi_p99_vs_eigh") is not None else "--"
            sp = rf"{d_ms / f['ms']:.1f}$\times$" if d_ms else "--"
            lines.append(rf"{gpu} & {n} & {f['ms']:.0f} & {f['iters_mean']:.1f}/{f['iters_max']} & {tphi} & {dcell} & {dphi} & {sp} \\")
            got = any_rows = True
        if got:
            lines.append(r"\midrule")
    if any_rows:
        lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("table_amd.tex", table_amd), ("table_dolphin.tex", table_dolphin),
                     ("table_matched.tex", table_matched), ("table_registers.tex", table_registers),
                     ("table_real.tex", table_real)):
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write(fn() + "\n")
        print("wrote", os.path.join(OUT, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
