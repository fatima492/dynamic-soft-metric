"""Real-world case study -- UCI Robot Execution Failures.

Force/torque traces recorded on a physical assembly robot (6 channels, 15
samples per trace) are used for a normal-vs-failure detection task.  The
proposed dynamic soft metric is compared against the reimplemented baselines
on genuine hardware data.  Every number here is computed from the recorded
signals; nothing is hand-set.

Protocol (fixed seed):
  * per learning problem (LP1..LP5), normal traces are split 50/50 into a
    template-fitting set and a test set;
  * each channel is z-normalised using the template-set statistics;
  * interval half-widths encode the +/-0.5 integer-quantisation of the raw
    readings, mapped into the normalised space;
  * the nominal template is the mean soft trajectory of the template set;
  * every test trace (held-out normals + all failures) is scored by its
    distance to the template; AUC, best-F1 and balanced accuracy are reported.
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, roc_curve

from dsm import (datasets as D, SoftTrajectory, dynamic_soft_metric,
                 mean_template, baselines)
from _common import FIG, RES

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "uci_robot_execution_failures")
LPS = ["lp1", "lp2", "lp3", "lp4", "lp5"]
QUANT = 0.5


def _znorm_traj(sample, mean, std, half_width):
    z = (sample - mean) / std
    hw = half_width / std
    return SoftTrajectory(z - hw, z + hw, D.FT_SENSORS)


def _best_f1(y, s):
    best = 0.0
    for thr in np.unique(s):
        best = max(best, f1_score(y, (s >= thr).astype(int), zero_division=0))
    return best


def _bal_acc(y, s):
    best = 0.0
    for thr in np.unique(s):
        best = max(best, balanced_accuracy_score(y, (s >= thr).astype(int)))
    return best


_BASE_FNS = [("Euclidean", baselines.euclidean),
             ("Static soft", baselines.static_soft),
             ("DTW", baselines.dtw),
             ("shape DTW", baselines.shape_dtw),
             ("soft DTW", baselines.soft_dtw)]


def _setup_lp(labels, data, seed):
    rng = np.random.default_rng(seed)
    is_norm = np.array([l in D.NORMAL_LABELS for l in labels])
    norm_idx = np.where(is_norm)[0]
    fail_idx = np.where(~is_norm)[0]
    if len(norm_idx) < 4 or len(fail_idx) < 2:
        return None
    rng.shuffle(norm_idx)
    half = len(norm_idx) // 2
    fit_idx, test_norm = norm_idx[:half], norm_idx[half:]

    fit = data[fit_idx]
    mean = fit.reshape(-1, 6).mean(axis=0)
    std = fit.reshape(-1, 6).std(axis=0) + 1e-6

    template = mean_template([_znorm_traj(s, mean, std, QUANT) for s in fit])
    test_idx = np.r_[test_norm, fail_idx]
    y = np.r_[np.zeros(len(test_norm)), np.ones(len(fail_idx))].astype(int)
    test = [_znorm_traj(data[i], mean, std, QUANT) for i in test_idx]
    return dict(template=template, tmid=template.midpoints(), test=test,
                y=y, rng=rng)


def _drop(traj, p, rng):
    """Return a copy with a fraction ``p`` of readings made inactive (NaN)."""
    lo, hi = traj.lo.copy(), traj.hi.copy()
    mask = rng.random(lo.shape) < p
    lo[mask] = np.nan
    hi[mask] = np.nan
    return SoftTrajectory(lo, hi, traj.sensors)


def _score_all(setup):
    template, tmid, test, y = (setup["template"], setup["tmid"],
                               setup["test"], setup["y"])
    out = {}
    s = np.array([dynamic_soft_metric(t, template) for t in test])
    out["DSM"] = (roc_auc_score(y, s), _best_f1(y, s), _bal_acc(y, s), y, s)
    for name, fn in _BASE_FNS:
        s = np.array([fn(t.midpoints(), tmid) for t in test])
        out[name] = (roc_auc_score(y, s), _best_f1(y, s), _bal_acc(y, s), y, s)
    return out


def _eval_lp(labels, data, seed):
    setup = _setup_lp(labels, data, seed)
    if setup is None:
        return None
    return _score_all(setup)


def _eval_lp_dropout(labels, data, seed, p):
    setup = _setup_lp(labels, data, seed)
    if setup is None:
        return None
    rng = setup["rng"]
    setup = dict(setup)
    setup["test"] = [_drop(t, p, rng) for t in setup["test"]]
    return {m: v[0] for m, v in _score_all(setup).items()}   # AUC only


def run(seed=0):
    allraw = D.load_uci_all(DATA_DIR)
    methods = ["DSM", "Euclidean", "Static soft", "DTW", "shape DTW", "soft DTW"]
    per_lp = {m: [] for m in methods}
    pooled = {m: ([], []) for m in methods}     # (y_list, s_list)
    lp_detail = {}

    for lp in LPS:
        if lp not in allraw:
            continue
        labels, data = allraw[lp]
        res = _eval_lp(labels, data, seed)
        if res is None:
            continue
        lp_detail[lp] = {m: [round(res[m][0], 3), round(res[m][1], 3),
                             round(res[m][2], 3)] for m in methods}
        for m in methods:
            auc, f1, ba, y, s = res[m]
            per_lp[m].append((auc, f1, ba))
            # rank-normalise scores so LPs can be pooled for a single ROC
            r = (s - s.min()) / (s.max() - s.min() + 1e-9)
            pooled[m][0].extend(y.tolist())
            pooled[m][1].extend(r.tolist())

    summary = {}
    for m in methods:
        arr = np.array(per_lp[m])
        summary[m] = [round(arr[:, 0].mean(), 3), round(arr[:, 1].mean(), 3),
                      round(arr[:, 2].mean(), 3)]

    # sensor-dropout robustness sweep on the real traces
    drop_ps = [0.0, 0.1, 0.2, 0.3, 0.4]
    dropout = {m: [] for m in methods}
    for p in drop_ps:
        acc = {m: [] for m in methods}
        for lp in LPS:
            if lp not in allraw:
                continue
            labels, data = allraw[lp]
            r = _eval_lp_dropout(labels, data, seed, p)
            if r is None:
                continue
            for m in methods:
                acc[m].append(r[m])
        for m in methods:
            dropout[m].append(round(float(np.mean(acc[m])), 3))

    _figures(summary, pooled, methods, drop_ps, dropout)

    out = {"per_lp": lp_detail, "mean_across_lp": summary,
           "dropout_auc": {"rates": drop_ps, "by_method": dropout}}
    with open(os.path.join(RES, "exp_realdata_uci.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def _figures(summary, pooled, methods, drop_ps=None, dropout=None):
    # AUC bar chart (mean across LPs)
    fig, ax = plt.subplots(figsize=(7, 4))
    aucs = [summary[m][0] for m in methods]
    colors = ["tab:red"] + ["tab:blue"] * (len(methods) - 1)
    bars = ax.bar(range(len(methods)), aucs, color=colors)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("mean AUC across LP1--LP5")
    # NOTE: the y-axis used to stop at exactly 1.0 while the value labels were
    # placed at v + 0.005 in *data* units.  With AUC ~= 0.99 the label sat at
    # 0.994 and its glyph height pushed it past the top spine, so the text was
    # drawn over/outside the plot frame.  Reserve headroom above the tallest
    # bar and offset the labels in *points* instead of data units.
    ax.set_ylim(0.5, max(aucs) + 0.06)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in aucs],
                 padding=3, fontsize=8, clip_on=False)
    ax.set_title("Real UCI robot data: normal vs. failure detection")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "uci_auc_bar.png"), dpi=150)
    plt.close(fig)

    # pooled ROC for DSM vs DTW
    fig, ax = plt.subplots(figsize=(5, 5))
    for m, c in [("DSM", "tab:red"), ("DTW", "tab:blue"),
                 ("Euclidean", "tab:gray")]:
        y, s = np.array(pooled[m][0]), np.array(pooled[m][1])
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=c, lw=2,
                label=f"{m} (AUC={roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.legend(loc="lower right"); ax.set_title("Pooled ROC on real UCI data")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "uci_roc.png"), dpi=150)
    plt.close(fig)

    # dropout robustness
    if drop_ps is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        # NOTE: on this benchmark Euclidean, DTW and soft DTW return *identical*
        # AUCs at every dropout rate (all three reduce to the same alignment on
        # equal-length 15-sample traces after forward-fill).  Plotted with the
        # same solid-circle style they coincide exactly and only the curve drawn
        # last (soft DTW) stayed visible.  Distinct dashes, markers and
        # decreasing linewidths make the coincident curves readable.
        curves = [("DSM", "tab:red", "-", "o", 2.6),
                  ("DTW", "tab:blue", "--", "s", 2.0),
                  ("Euclidean", "tab:green", "-.", "^", 1.6),
                  ("soft DTW", "tab:purple", ":", "D", 1.2)]
        for m, c, ls, mk, lw in curves:
            ax.plot([100 * p for p in drop_ps], dropout[m], ls=ls, marker=mk,
                    color=c, lw=lw, ms=6, mfc="none", mew=1.6, alpha=0.9,
                    label=m)
        ax.set_xlabel("injected sensor dropout (%)")
        ax.set_ylabel("mean AUC across LP1--LP5")
        ax.legend(); ax.set_title("Robustness to sensor dropout on real data")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "uci_dropout.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
