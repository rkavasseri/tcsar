#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Figure 2: time per pixel vs N for every pipeline, one panel per GPU x coherence.

  python3 paper/pasc27/figures/make_fig_time.py     # from the repo root
Writes paper/pasc27/figures/fig_time.pdf (full text width, figure*).
Grayscale-safe: each pipeline has its own marker and line style besides its
color (palette slots 1-5, validated); one legend; failed runs marked.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from make_tables import AMD_RUNS, DOLPHIN_RUNS, best_fused, group, load  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "fig_time.pdf")
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# (label, color slot, marker, linestyle); tceig first = slot 1.
SERIES = [
    ("tceig (fused)", "#257de0", "o", "-"),
    ("MAGMA 2.10 Jacobi", "#f47230", "s", "--"),
    ("hipSOLVER heevj", "#00b894", "^", "-."),
    ("rocSOLVER heevx", "#f2a600", "D", ":"),
    ("dolphin (JAX)", "#ee7fac", "v", (0, (5, 1.5, 1, 1.5))),
]


def series_ms(d):
    """ms per pipeline for one (N, coherence) cell; None if missing or failed."""
    f = best_fused(d)

    def ok(r, key="ms"):
        if not r or r.get(key, -1) is None or r.get(key, -1) <= 0:
            return None
        if r.get("info_bad", 0) or r.get("status", 0):
            return "fail"
        return r[key]

    return [f["ms"] if f else None, ok(d.get("magma")), ok(d.get("vendor")), ok(d.get("vendor_partial")),
            ok(d.get("dolphin_jax"), "cov_evd_ms")]


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    panels = []
    for gpu, path in AMD_RUNS.items():
        rows = load(os.path.join(path, "tceig_bench.jsonl"))
        if gpu in DOLPHIN_RUNS:  # dolphin rows from their own same-session run
            rows += [r for r in load(os.path.join(DOLPHIN_RUNS[gpu], "dolphin.jsonl"))]
        g = group(rows)
        for g0, coh in ((0.8, "moderate coherence"), (0.5, "low coherence")):
            panels.append((f"{gpu}, {coh}", g, g0))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.05), sharey=True)
    pixels = 131072
    handles = {}
    # Failure marks sit just above the largest plotted value of any panel.
    ymax = max(1e3 * v / pixels for (_, g, g0) in panels for (n, gg) in g if gg == g0
               for v in series_ms(g[(n, gg)]) if isinstance(v, float))
    yfail = ymax * 2.2
    for ax, (title, g, g0) in zip(axes, panels):
        Ns = sorted(n for (n, gg) in g if gg == g0)
        cols = [series_ms(g[(n, g0)]) for n in Ns]
        for i, (lab, color, mk, ls) in enumerate(SERIES):
            xs, ys = [], []
            for n, c in zip(Ns, cols):
                v = c[i]
                if v == "fail":
                    ax.plot([n], [yfail], marker="x", color=color, ms=5, mew=1.2, ls="none")
                    ax.annotate("MAGMA fails\n(LDS)", (n, yfail), textcoords="offset points", xytext=(-5, -1),
                                ha="right", va="center", color=MUTED, fontsize=5.5, linespacing=0.9)
                elif v is not None:
                    xs.append(n)
                    ys.append(1e3 * v / pixels)  # us per pixel
            if xs:
                (h,) = ax.plot(xs, ys, color=color, marker=mk, ls=ls, lw=1.2, ms=4,
                               mec="white", mew=0.6, zorder=3 if i == 0 else 2)
                handles[lab] = h
        ax.set_yscale("log")
        ax.set_ylim(top=yfail * 2.0)
        ax.minorticks_off()
        ax.set_xticks([16, 32, 48, 64])
        ax.set_xlim(12, 68)
        ax.set_title(title, fontsize=7, color=TEXT, pad=3)
        ax.set_xlabel("dates N")
        ax.grid(True, which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(r"time per pixel ($\mu$s)")
    order = [s[0] for s in SERIES if s[0] in handles]
    fig.legend([handles[k] for k in order], order, loc="upper center", ncol=len(order), frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=7, handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
