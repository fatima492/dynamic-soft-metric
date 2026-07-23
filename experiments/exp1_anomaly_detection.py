"""Experiment 1 -- trajectory similarity and anomaly detection.

Reproduces Table `tab:metrics-roc-f1` (AUC short / AUC long / F1 short /
classification accuracy) for the proposed dynamic soft metric and the
classical baselines, and generates the trajectory, sliding-window and ROC
figures.
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from dsm import datasets as D
from dsm import (dynamic_soft_metric, sliding_window_metric,
                 SoftTrajectory, baselines)
from _common import (dsm_scores, baseline_scores, auc, best_f1,
                     nearest_template_accuracy, FIG, RES)

N, TAU, M = 200, 120, 50


def _make_sets(seed):
    rng = np.random.default_rng(seed)
    tmpl = D.desired_template(N, TAU)
    nom = [D.sample_nominal(rng, N, TAU) for _ in range(M)]
    sht = [D.sample_short_anomaly(rng, N, TAU) for _ in range(M)]
    lng = [D.sample_long_anomaly(rng, N, TAU) for _ in range(M)]
    return tmpl, nom, sht, lng


def run(seed=0):
    tmpl, nom, sht, lng = _make_sets(seed)

    def evaluate(scorer_dsm=None, base_fn=None):
        if base_fn is None:
            s_nom = dsm_scores(nom, tmpl)
            s_sht = dsm_scores(sht, tmpl)
            s_lng = dsm_scores(lng, tmpl)
        else:
            s_nom = baseline_scores(nom, tmpl, base_fn)
            s_sht = baseline_scores(sht, tmpl, base_fn)
            s_lng = baseline_scores(lng, tmpl, base_fn)
        y_s = np.r_[np.zeros(M), np.ones(M)]
        auc_s = auc(y_s, np.r_[s_nom, s_sht])
        auc_l = auc(y_s, np.r_[s_nom, s_lng])
        f1_s = best_f1(y_s, np.r_[s_nom, s_sht])
        return auc_s, auc_l, f1_s

    # classification accuracy: motion-primitive recognition (4 primitives)
    from _common import primitive_classification
    rows = {}
    a_s, a_l, f_s = evaluate()
    acc = primitive_classification(seed, lambda a, b: dynamic_soft_metric(a, b))
    rows["Dynamic soft metric $D$"] = [a_s, a_l, f_s, acc]

    for name, fn in [("Euclidean distance", baselines.euclidean),
                     ("Static soft metric", baselines.static_soft),
                     ("Shape-descriptor DTW", baselines.shape_dtw)]:
        a_s, a_l, f_s = evaluate(base_fn=fn)
        acc = primitive_classification(
            seed, lambda a, b, fn=fn: fn(a.midpoints(), b.midpoints()))
        rows[name] = [a_s, a_l, f_s, acc]

    _figures(seed, tmpl, nom, sht, lng)
    result = {"table3": {k: [round(x, 3) for x in v] for k, v in rows.items()}}
    with open(os.path.join(RES, "exp1_table3.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return result


def _figures(seed, tmpl, nom, sht, lng):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    ref = D.reference_curvature(N)
    # trajectory figure
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, ref, "k--", lw=1.5, label="reference")
    ax.fill_between(t, ref - 0.05, ref + 0.05, color="tab:blue", alpha=0.15,
                    label="uncertainty band")
    ax.plot(t, nom[0].midpoints()[:, 0], color="tab:blue", lw=1, label="nominal")
    ax.plot(t, sht[0].midpoints()[:, 0], color="tab:red", lw=1,
            label="short anomaly")
    ax.plot(t, lng[0].midpoints()[:, 0], color="tab:green", lw=1,
            label="long anomaly")
    ax.set_xlabel("time step $t$"); ax.set_ylabel("curvature $q_t$")
    ax.legend(fontsize=8, ncol=2); ax.set_title("Robot curvature trajectories")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "trajectory_plot.png"), dpi=150)
    plt.close(fig)

    # sliding-window figure
    w = 20
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sliding_window_metric(nom[0], tmpl, w), color="tab:blue", label="nominal")
    ax.plot(sliding_window_metric(sht[0], tmpl, w), color="tab:red", label="short anomaly")
    ax.plot(sliding_window_metric(lng[0], tmpl, w), color="tab:green", label="long anomaly")
    ax.set_xlabel("window start $t_0$"); ax.set_ylabel("$D_w$")
    ax.legend(fontsize=9); ax.set_title("Sliding-window dynamic soft metric")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "sliding_window_plot.png"), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sliding_window_metric(sht[0], tmpl, w), color="tab:red")
    ax.set_xlabel("window start $t_0$"); ax.set_ylabel("$D_w$")
    ax.set_title("Sliding-window metric (short anomaly)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "sliding_window_metric.png"), dpi=150)
    plt.close(fig)

    # ROC figure
    s_nom = dsm_scores(nom, tmpl); s_sht = dsm_scores(sht, tmpl)
    y = np.r_[np.zeros(M), np.ones(M)]
    fpr, tpr, _ = roc_curve(y, np.r_[s_nom, s_sht])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="tab:blue", lw=2,
            label=f"DSM (AUC={auc(y, np.r_[s_nom, s_sht]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.legend(loc="lower right"); ax.set_title("ROC -- short-anomaly detection")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "roc_curve.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
