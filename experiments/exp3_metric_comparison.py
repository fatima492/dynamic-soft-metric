"""Experiment 3 -- comparison with alignment-based baselines.

Computes AUC (short anomalies), F1 (short anomalies) and 3-class
classification accuracy for the proposed metric and for every baseline that
is *faithfully reimplemented* in ``dsm.baselines`` (Euclidean, static soft,
DTW, shapeDTW, softDTW).  These are the numbers that populate the SOTA
comparison table.  Methods that are not reimplemented here
(Uncertainty-DTW, Riemannian time warping, interval/fuzzy distance) are
compared in the paper by modelled capability only -- no numbers are
invented for them.
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dsm import (datasets as D, dynamic_soft_metric, mean_template,
                 baselines, sliding_window_metric)
from _common import (dsm_scores, baseline_scores, auc, best_f1,
                     primitive_classification, FIG, RES)

N, TAU, M = 200, 120, 50


def run(seed=0):
    rng = np.random.default_rng(seed)
    tmpl = D.desired_template(N, TAU)
    nom = [D.sample_nominal(rng, N, TAU) for _ in range(M)]
    sht = [D.sample_short_anomaly(rng, N, TAU) for _ in range(M)]

    y = np.r_[np.zeros(M), np.ones(M)]

    table = {}
    s = np.r_[dsm_scores(nom, tmpl), dsm_scores(sht, tmpl)]
    acc = primitive_classification(seed, lambda a, b: dynamic_soft_metric(a, b))
    table["Dynamic soft metric $D$ (proposed)"] = [auc(y, s), best_f1(y, s), acc]

    for name, fn in [("Euclidean", baselines.euclidean),
                     ("Static soft", baselines.static_soft),
                     ("DTW", baselines.dtw),
                     ("shape DTW", baselines.shape_dtw),
                     ("soft DTW", baselines.soft_dtw)]:
        s = np.r_[baseline_scores(nom, tmpl, fn), baseline_scores(sht, tmpl, fn)]
        acc = primitive_classification(
            seed, lambda a, b, fn=fn: fn(a.midpoints(), b.midpoints()))
        table[name] = [auc(y, s), best_f1(y, s), acc]

    _metric_comparison_fig(seed, tmpl)

    out = {"sota_table": {k: [round(x, 3) for x in v] for k, v in table.items()}}
    with open(os.path.join(RES, "exp3_sota.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def _metric_comparison_fig(seed, tmpl):
    rng = np.random.default_rng(seed + 7)
    s = D.sample_short_anomaly(rng, N, TAU)
    dw = sliding_window_metric(s, tmpl, window=20)
    mid_s, mid_t = s.midpoints(), tmpl.midpoints()
    eucl = np.linalg.norm(np.nan_to_num(mid_s - mid_t), axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(eucl / eucl.max(), color="tab:gray", lw=1, label="Euclidean (norm.)")
    ax.plot(np.arange(len(dw)), dw / dw.max(), color="tab:blue", lw=2,
            label="Dynamic soft metric $D_w$ (norm.)")
    ax.set_xlabel("time step"); ax.set_ylabel("normalised distance")
    ax.legend(fontsize=9)
    ax.set_title("Dynamic soft metric vs. pointwise Euclidean")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "metric_comparison.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
