"""Experiment 2 -- sensitivity to time and sensor weighting."""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dsm import datasets as D, dynamic_soft_metric
from _common import auc, FIG, RES

N, TAU, M = 200, 120, 40


def _auc_long(rng, time_scheme, sensor_scheme, gamma=0.99):
    tmpl = D.desired_template(N, TAU)
    nom = [D.sample_nominal(rng, N, TAU) for _ in range(M)]
    lng = [D.sample_long_anomaly(rng, N, TAU) for _ in range(M)]
    s_nom = [dynamic_soft_metric(s, tmpl, time_scheme=time_scheme,
                                 sensor_scheme=sensor_scheme, gamma=gamma)
             for s in nom]
    s_lng = [dynamic_soft_metric(s, tmpl, time_scheme=time_scheme,
                                 sensor_scheme=sensor_scheme, gamma=gamma)
             for s in lng]
    y = np.r_[np.zeros(M), np.ones(M)]
    return auc(y, np.r_[s_nom, s_lng])


def run(seed=0):
    gammas = [0.90, 0.95, 0.97, 0.99, 0.995]
    exp_auc = [_auc_long(np.random.default_rng(seed), "exp", "equal", g)
               for g in gammas]
    uni = _auc_long(np.random.default_rng(seed), "uniform", "equal")
    var = _auc_long(np.random.default_rng(seed), "uniform", "variance")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gammas, exp_auc, "-o", color="tab:blue", label="exponential $\\lambda_t$")
    ax.axhline(uni, ls="--", color="tab:gray", label="uniform $\\lambda_t$")
    ax.set_xlabel("decay parameter $\\gamma$"); ax.set_ylabel("AUC (long anomalies)")
    ax.legend(); ax.set_title("Sensitivity to temporal weighting")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "parameter_sensitivity.png"), dpi=150)
    plt.close(fig)

    out = {"uniform_equal": round(uni, 3),
           "uniform_variance": round(var, 3),
           "exp_by_gamma": {str(g): round(a, 3) for g, a in zip(gammas, exp_auc)}}
    with open(os.path.join(RES, "exp2_weights.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
