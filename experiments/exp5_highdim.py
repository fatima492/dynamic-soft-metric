"""Experiment 5 -- higher-dimensional / multi-segment trajectories.

Repeats the anomaly-detection evaluation on a multi-segment manipulator with
AR(1) heavy-tailed noise, a nonlinear observation map and drifting interval
widths, and reports detection AUC as the sensor count grows.  Also renders
the 3D trajectory figure.
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from dsm import datasets as D, dynamic_soft_metric
from _common import auc, FIG, RES

M = 40


def _auc_for(n_seg, seed):
    rng = np.random.default_rng(seed)
    tmpl = D.highdim_template(n_seg=n_seg)
    nom = [D.sample_highdim(rng, n_seg=n_seg, anomaly=False) for _ in range(M)]
    ano = [D.sample_highdim(rng, n_seg=n_seg, anomaly=True) for _ in range(M)]
    s = [dynamic_soft_metric(x, tmpl) for x in nom + ano]
    y = np.r_[np.zeros(M), np.ones(M)]
    return auc(y, np.array(s))


def run(seed=0):
    res = {}
    for n_seg in (3, 5, 7):          # E = 6, 10, 14 sensors
        res[str(2 * n_seg)] = round(_auc_for(n_seg, seed), 3)

    # 3D trajectory figure
    rng = np.random.default_rng(seed)
    x = D.sample_highdim(rng, n_seg=3, anomaly=True)
    mids = x.midpoints()
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(mids[:, 0], mids[:, 2], mids[:, 4], color="tab:blue", lw=1.2)
    ax.set_xlabel("curvature seg. 1"); ax.set_ylabel("curvature seg. 2")
    ax.set_zlabel("curvature seg. 3")
    ax.set_title("3D state trajectory (multi-segment arm)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "trajectory_3d.png"), dpi=150)
    fig.savefig(os.path.join(FIG, "trajectory_3d (1).png"), dpi=150)
    plt.close(fig)

    out = {"highdim_auc_by_sensor_count": res}
    with open(os.path.join(RES, "exp5_highdim.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
