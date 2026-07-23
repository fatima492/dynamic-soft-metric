"""Shared scoring / evaluation helpers used by every experiment script."""
from __future__ import annotations

import os
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, roc_curve

from dsm import dynamic_soft_metric, baselines, mean_template, datasets as D

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(REPO, "figures")
RES = os.path.join(REPO, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def dsm_scores(trajs, template, **kw):
    return np.array([dynamic_soft_metric(s, template, **kw) for s in trajs])


def baseline_scores(trajs, template, fn):
    tm = template.midpoints()
    return np.array([fn(s.midpoints(), tm) for s in trajs])


def best_f1(y_true, scores):
    """Max F1 over thresholds on a distance score (higher = more anomalous)."""
    order = np.unique(scores)
    best = 0.0
    for thr in order:
        pred = (scores >= thr).astype(int)
        f = f1_score(y_true, pred, zero_division=0)
        best = max(best, f)
    return best


def auc(y_true, scores):
    return float(roc_auc_score(y_true, scores))


def primitive_classification(seed, dist_fn, n_train=30, n_test=25):
    """Motion-primitive recognition accuracy for a distance ``dist_fn``.

    Builds one mean template per motion primitive and classifies held-out
    noisy trajectories by nearest template.
    """
    rng = np.random.default_rng(seed + 123)
    templates = {k: mean_template([D.sample_primitive(rng, k) for _ in range(n_train)])
                 for k in range(D.N_PRIMITIVES)}
    test, tlab = [], []
    for k in range(D.N_PRIMITIVES):
        for _ in range(n_test):
            test.append(D.sample_primitive(rng, k)); tlab.append(k)
    correct = 0
    keys = list(templates)
    for s, lab in zip(test, tlab):
        d = [dist_fn(s, templates[k]) for k in keys]
        correct += int(keys[int(np.argmin(d))] == lab)
    return correct / len(test)


def nearest_template_accuracy(test_trajs, test_labels, templates, scorer):
    """Classify each trajectory by its nearest class template."""
    keys = list(templates)
    correct = 0
    for s, lab in zip(test_trajs, test_labels):
        d = [scorer(s, templates[k]) for k in keys]
        pred = keys[int(np.argmin(d))]
        correct += int(pred == lab)
    return correct / len(test_trajs)
