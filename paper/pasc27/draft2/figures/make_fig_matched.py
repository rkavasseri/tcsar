#!/usr/bin/env python3
"""Common-budget comparisons; source reports are validated by make_tables.py."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from make_tables import matched_reports

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42,
    "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})
colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
markers = ("o", "s", "^", "D")
reports = matched_reports()
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharex=True, sharey=True)
for ax, (label, report) in zip(axes, reports.items()):
    for n, color, marker in zip((16, 32, 48, 64), colors, markers):
        rows = report["results"][f"N{n}"]["targets"]["p99"]
        x = [row["target"] for row in rows]
        for key, style in (("speedup", "--"), ("speedup_certified", "-")):
            y = [row[key] if row[key] is not None else np.nan for row in rows]
            ax.plot(x, y, style, color=color, marker=marker, markersize=3,
                    markeredgewidth=0.5, linewidth=1.0, alpha=0.95)
    ax.axhline(1, color="0.35", linewidth=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(0.013, 2.2e-5)
    ax.set_ylim(0.3, 4.3)
    ax.set_yticks((0.5, 1, 2, 3, 4))
    ax.set_xticks((1e-2, 1e-3, 1e-4, 3e-5),
                  (r"$10^{-2}$", r"$10^{-3}$", r"$10^{-4}$", r"$3\!\cdot\!10^{-5}$"))
    ax.tick_params(axis="both", labelsize=7)
    ax.set_title(label + (" coherence" if label != "Real" else " Sentinel-1"))
    ax.set_xlabel(r"Phase-error budget $\varepsilon$ (rad)")
    ax.grid(axis="y", color="0.9", linewidth=0.5)
axes[0].set_ylabel(r"Time ratio: dolphin / tceig")
handles = [Line2D([0], [0], color=c, marker=m, linewidth=1, markersize=3,
                  label=f"N = {n}") for n, c, m in zip((16, 32, 48, 64), colors, markers)]
handles += [Line2D([0], [0], color="0.2", linestyle=s, label=l)
            for s, l in (("-", "Guard on"), ("--", "Guard off"))]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.0),
           ncol=6, frameon=False, handlelength=1.7, columnspacing=1.3)
fig.subplots_adjust(left=0.075, right=0.99, bottom=0.19, top=0.77, wspace=0.15)
out = Path(__file__).resolve().parent / "fig_matched.pdf"
fig.savefig(out)
print("wrote", out)
