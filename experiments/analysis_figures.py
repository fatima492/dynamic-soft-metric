"""Analysis figures: per-sensor contributions and robustness boxplot."""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dsm import datasets as D, per_sensor_contributions, per_time_distance
from _common import FIG

N, TAU, M = 200, 120, 50


def run(seed=0):
    rng = np.random.default_rng(seed)
    tmpl = D.desired_template(N, TAU)
    s = D.sample_short_anomaly(rng, N, TAU)
    contrib = per_sensor_contributions(s, tmpl)

    fig, ax = plt.subplots(figsize=(8, 4))
    # NOTE: `curvature` and `pressure` are built from the *same* curvature
    # series q and differ only in interval half-width, so their midpoint
    # distances -- and hence their contributions -- are numerically identical.
    # They therefore coincide exactly and any curve drawn on top hides the one
    # beneath it.  The fix is to layer them: a wide, semi-transparent band is
    # drawn *underneath* (low zorder), and a narrow dashed line is drawn on
    # top, so the band shows through both around the dashes and in their gaps.
    # (colour, linestyle, linewidth, alpha, zorder)
    styles = [("tab:blue",   "-",  5.0, 0.35, 1),   # wide halo, underneath
              ("tab:orange", "--", 1.8, 1.00, 3),   # dashes on top of it
              ("tab:green",  ":",  1.8, 1.00, 2)]
    for e, name in enumerate(tmpl.sensors):
        c, ls, lw, a, z = styles[e % len(styles)]
        ax.plot(contrib[:, e], color=c, ls=ls, lw=lw, alpha=a,
                solid_capstyle="round", zorder=z, label=f"$\\delta_t({name})$")
    ax.set_xlabel("time step $t$"); ax.set_ylabel("per-sensor contribution")
    ax.legend(fontsize=9); ax.set_title("Per-sensor contributions")
    ax.text(0.01, 0.97,
            "curvature and pressure coincide exactly\n"
            "(identical interval midpoints)",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            style="italic", color="0.35")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sensor_contribution.png"), dpi=150)
    plt.close(fig)

    # per-time deviation boxplot over M runs
    deltas = []
    for _ in range(M):
        x = D.sample_nominal(rng, N, TAU)
        d, _ = per_time_distance(x, tmpl)
        deltas.append(d)
    deltas = np.array(deltas)                       # (M, N)
    steps = list(range(0, N, 20))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([deltas[:, t] for t in steps], positions=steps, widths=6,
               showfliers=True)
    ax.set_xlabel("time step $t$"); ax.set_ylabel("$\\delta_t$")
    ax.set_title("Per-time deviation across 50 runs")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "trajectory_boxplot.png"), dpi=150)
    plt.close(fig)
    return {"analysis_figures": "written"}


if __name__ == "__main__":
    print(run())
