#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Generate the paper's tables from the committed raw results (JSON lines).

  python3 paper/pasc27/figures/make_tables.py      # from the repo root
Writes the independent draft2/generated tables; source JSON files are read-only.
"""
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[4])
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "generated"))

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
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"GPU & $N$, coherence & \tceig & MAGMA 2.10 & hipSOLVER heevj & rocSOLVER heevx \\",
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
                         rf"{cell(d.get('vendor'), f)} & {cell(d.get('vendor_partial'), f)} \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


VARIANTS = [  # impl, description
    ("fp32", r"register Jacobi, wave target (FP32 HERK)"),
    ("fp16x3herk", r"\quad + FP16x3 HERK on matrix cores"),
    ("fp32_nocap", r"register Jacobi, no wave target"),
    ("fp32_lowreg", r"LDS Jacobi + $2\times2$ HERK tiles"),
    ("fp32_pjac", r"parallel (tournament) Jacobi"),
]


def table_registers():
    import math
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Compiler resources and measured time relative to register Jacobi with FP32 HERK. "
             r"Resource ranges cover all $N=16,32,48,64$ on both AMD GPUs. Scratch is bytes per lane; "
             r"waves are register-resource limits per SIMD, before LDS and other constraints. "
             r"Time is geometric mean [range] over both coherence levels and all sizes. "
             r"Tournament Jacobi adds 640 LDS bytes per block.}",
             r"\label{tab:registers}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrcc}", r"\toprule",
             r"variant & VGPR/AGPR & scratch B & waves & MI325X & MI355X \\", r"\midrule"]
    resources = [r for path in AMD_RUNS.values() for r in load(os.path.join(path, "register_usage.jsonl"))]
    def span(values):
        v=sorted(set(values))
        return str(v[0]) if len(v)==1 else f"{v[0]}--{v[-1]}"
    for impl, desc in VARIANTS:
        rr=[r for r in resources if r["impl"]==impl]
        regs = span(r["vgpr"] for r in rr)+"/"+span(r["agpr"] for r in rr)
        cells=[]
        for path in AMD_RUNS.values():
            g=group(load(os.path.join(path, "tceig_bench.jsonl")))
            rel=[d[impl]["ms"]/d["fp32"]["ms"] for d in g.values() if impl in d]
            gm=math.exp(sum(math.log(x) for x in rel)/len(rel))
            cells.append(rf"{gm:.2f} [{min(rel):.2f}--{max(rel):.2f}]" if impl!="fp32" else "1")
        lines.append(rf"{desc} & {regs} & {span(r['scratch_b_per_lane'] for r in rr)} & "
                     rf"{span(r['waves_per_simd'] for r in rr)} & {cells[0]} & {cells[1]} \\")
    return "\n".join(lines+[r"\bottomrule",r"\end{tabular}",r"\end{table*}"])


# Run 2 uses one MI300X VF and a common input/reference per data set.
RUN2 = "results/amd/tcsar-20261209172542/results/amd"
MATCHED_RUNS = {
    "Low": RUN2 + "/tcsar-20261209172542_gfx942_20261209T1737Z_matched_low",
    "Moderate": RUN2 + "/tcsar-20261209172542_gfx942_20261209T1813Z_matched_moderate",
    "Real": RUN2 + "/tcsar-20261209172542_gfx942_20261209T1835Z_matched_real",
}
SOURCE = "f9c573b15e8e01792f19e6efa76c5f47246792a0"


def matched_reports():
    """Validate published selections against the complete successful setting grid."""
    reports = {}
    for label, path in MATCHED_RUNS.items():
        report = json.load(open(os.path.join(ROOT, path, "report.json")))
        assert SOURCE in open(os.path.join(ROOT, path, "env.txt")).read()
        assert report["gpu"] == "AMD Instinct MI300X VF (gfx942)"
        for key, result in report["results"].items():
            settings = result["settings"]
            for target in result["targets"]["p99"]:
                budget = target["target"]
                for name, impl, guard in (
                    ("tceig", "tceig", 0),
                    ("tceig_certified", "tceig", 1),
                    ("dolphin", "dolphin", None),
                ):
                    feasible = [r for r in settings if r["impl"] == impl
                                and (guard is None or r["certify"] == guard)
                                and not r.get("nonconverged")
                                and r["dphi_p99"] <= budget]
                    selected = target[name]
                    if selected is None:
                        assert not feasible, (label, key, budget, name)
                    else:
                        best = min(feasible, key=lambda r: r["ms"])
                        assert selected == best["variant"], (label, key, budget, name)
                        assert abs(best["ms"] - target[name + "_ms"]) < 1e-9
                        if impl == "dolphin":
                            assert not any(f["variant"] == selected
                                           for f in result["failed_dolphin_settings"])
        reports[label] = report
    return reports


def setting(result, variant):
    return next(r for r in result["settings"] if r["variant"] == variant)


def target_at(result, budget=1e-3):
    return next(t for t in result["targets"]["p99"]
                if abs(t["target"] - budget) < 1e-12)


def table_matched(reports):
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Common phase-error budget $\varepsilon=10^{-3}$ rad on MI300X VF. "
        r"Fastest successful tested settings with sampled $\delta\phi_{99}\le\varepsilon$; "
        r"all selected \tceig paths use FP16x3. Ratios are dolphin time divided by \tceig time "
        r"within the matched harness: above one favors \tceig. The guard is optional. "
        r"Both pipelines include covariance and EVD; output and timing conventions differ "
        r"as detailed in \S\ref{sec:setup}. Synthetic batches contain 131{,}072 pixels; "
        r"the real crop contains 524{,}288.}",
        r"\label{tab:matched}", r"\small", r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Input & $N$ & \tceig tolerance multiplier & dolphin cap & ratio, guard off & ratio, guard on \\",
        r"\midrule",
    ]
    for label, report in reports.items():
        for n in (16, 32, 48, 64):
            result = report["results"][f"N{n}"]
            target = target_at(result)
            off = setting(result, target["tceig"])
            on = setting(result, target["tceig_certified"])
            dol = setting(result, target["dolphin"])
            assert off["tol_mult"] == on["tol_mult"]
            lines.append(rf"{label} & {n} & {off['tol_mult']:g} & {dol['max_iters']} & "
                         rf"{target['speedup']:.2f} & {target['speedup_certified']:.2f} \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return "\n".join(lines + [r"\end{tabular}", r"\end{table*}"])


def sci(value):
    exponent = int(__import__("math").floor(__import__("math").log10(value)))
    return "$" + rf"{value / 10**exponent:.1f}\times10^{{{exponent}}}$"


def table_real(reports):
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Long Beach real stack on MI300X VF at default residual settings: guarded "
        r"FP16x3 \tceig ($T$, tolerance multiplier one) and dolphin ($D$, tolerance $10^{-5}$, cap 50). "
        r"Errors are radians against the same complex128 reference on 4{,}096 interior draws; "
        r"each draw uses the maximum date-zero-referenced phase error across dates. "
        r"$n_{>0.1}$ counts sampled draws, not all pixels. Ratios compare these defaults, "
        r"which have different achieved errors; Table~\ref{tab:matched} applies a common budget.}",
        r"\label{tab:real}", r"\small", r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"$N$ & $T:\delta\phi_{99}$ & $D:\delta\phi_{99}$ & $D:\max\delta\phi$ & "
        r"$T:n_{>0.1}$ & $D:n_{>0.1}$ & time ratio $D/T$ \\",
        r"\midrule",
    ]
    for n in (16, 32, 48, 64):
        result = reports["Real"]["results"][f"N{n}"]
        off = setting(result, "fp16x3_cert0_tol1")
        on = setting(result, "fp16x3_cert1_tol1")
        dol = setting(result, "default")
        assert on["dphi_p99"] == off["dphi_p99"]
        lines.append(rf"{n} & {sci(on['dphi_p99'])} & {sci(dol['dphi_p99'])} & "
                     rf"{dol['dphi_max']:.2f} & {on['dphi_n_gt_0.1']} & "
                     rf"{dol['dphi_n_gt_0.1']} & {dol['ms']/on['ms']:.2f} \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"])


def write_audit(reports):
    import hashlib
    import numpy as np
    audit = {"source": SOURCE, "gpu": "AMD Instinct MI300X VF (gfx942)",
             "criterion": "p99 only; fastest successful tested candidates",
             "timing": "C++ GPU events (31 reps); JAX synchronized wall time (11 reps)",
             "datasets": {}}
    for label, report in reports.items():
        path = os.path.join(ROOT, MATCHED_RUNS[label], "report.json")
        indices = np.fromfile(os.path.join(ROOT, MATCHED_RUNS[label], "samples.u32"),
                              dtype=np.uint32)
        data = {"report": os.path.relpath(path, ROOT),
                "report_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                "sample_draws": len(indices), "unique_sample_pixels": len(np.unique(indices)),
                "meta": report["meta"], "target_rows": [], "default_guard_overhead": [],
                "failed_dolphin_settings": {}}
        for n in (16, 32, 48, 64):
            result = report["results"][f"N{n}"]
            for target in result["targets"]["p99"]:
                row = {"N": n, **target}
                for name in ("tceig", "tceig_certified", "dolphin"):
                    if target[name] is not None:
                        row[name + "_record"] = setting(result, target[name])
                data["target_rows"].append(row)
            off, on = (setting(result, f"fp16x3_cert{g}_tol1") for g in (0, 1))
            data["default_guard_overhead"].append(
                {"N": n, "off_ms": off["ms"], "on_ms": on["ms"],
                 "overhead_percent": (on["ms"] / off["ms"] - 1) * 100})
            data["failed_dolphin_settings"][str(n)] = result["failed_dolphin_settings"]
        for key in ("speedup", "speedup_certified"):
            vals = [row[key] for row in data["target_rows"] if row[key] is not None]
            data[key + "_range"] = [min(vals), max(vals)]
        audit["datasets"][label] = data
    with open(os.path.join(OUT, "run2_summary.json"), "w") as out:
        json.dump(audit, out, indent=2)
        out.write("\n")
    return audit


def main():
    os.makedirs(OUT, exist_ok=True)
    reports = matched_reports()
    for name, contents in (
        ("table_amd.tex", table_amd()), ("table_registers.tex", table_registers()),
        ("table_matched.tex", table_matched(reports)), ("table_real.tex", table_real(reports)),
    ):
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write(contents + "\n")
        print("wrote", os.path.join(OUT, name))
    audit = write_audit(reports)
    for label, data in audit["datasets"].items():
        print(label, "unguarded/guarded ranges:", data["speedup_range"],
              data["speedup_certified_range"], "unique pixels:", data["unique_sample_pixels"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
