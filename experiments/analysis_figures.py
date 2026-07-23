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
    for e, name in enumerate(tmpl.sensors):
        ax.plot(contrib[:, e], lw=1, label=f"$\\delta_t({name})$")
    ax.set_xlabel("time step $t$"); ax.set_ylabel("per-sensor contribution")
    ax.legend(fontsize=9); ax.set_title("Per-sensor contributions")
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
