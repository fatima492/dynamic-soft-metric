"""Runtime scaling of Algorithm 1 (batch dynamic soft metric).

Measures wall-clock time as a function of horizon N and sensor count |E|,
averaged over repeated runs, and produces the runtime figure and table.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dsm import SoftTrajectory, dynamic_soft_metric
from _common import FIG, RES


def _rand_traj(rng, N, E):
    c = rng.normal(0, 1, (N, E))
    hw = 0.05
    return SoftTrajectory(c - hw, c + hw, [f"s{e}" for e in range(E)])


def run(seed=0, repeats=20):
    rng = np.random.default_rng(seed)
    rows = []
    for N in (100, 500, 1000):
        for E in (3, 10):
            a = _rand_traj(rng, N, E)
            b = _rand_traj(rng, N, E)
            # warmup
            dynamic_soft_metric(a, b)
            t0 = time.perf_counter()
            for _ in range(repeats):
                dynamic_soft_metric(a, b)
            ms = (time.perf_counter() - t0) / repeats * 1e3
            rows.append({"N": N, "E": E, "Kavg": min(E, E),
                         "runtime_ms": round(ms, 3)})

    # figure: runtime vs E for each N
    fig, ax = plt.subplots(figsize=(7, 4))
    for N in (100, 500, 1000):
        xs = [r["E"] for r in rows if r["N"] == N]
        ys = [r["runtime_ms"] for r in rows if r["N"] == N]
        ax.plot(xs, ys, "-o", label=f"N = {N}")
    ax.set_xlabel("number of sensors $|E|$"); ax.set_ylabel("runtime (ms)")
    ax.legend(); ax.set_title("Empirical runtime of Algorithm 1")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "runtime_plot.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(RES, "exp_runtime.json"), "w") as fh:
        json.dump({"runtime": rows}, fh, indent=2)
    return {"runtime": rows}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
