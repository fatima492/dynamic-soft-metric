"""Baseline trajectory distances used for comparison in the manuscript.

All baselines operate on the *midpoint* sequences of the interval-valued
trajectories, i.e. they discard the interval width and the time-varying
active set -- which is exactly the information the proposed dynamic soft
metric additionally exploits.  Inactive readings (``np.nan``) are
forward/back-filled before these baselines are applied, since none of them
natively handle sensor dropout.

Implemented faithfully and used to produce every baseline number in the
paper:

* ``euclidean``   -- mean pointwise Euclidean distance;
* ``static_soft`` -- time-collapsed soft-set distance (ignores dynamics);
* ``dtw``         -- classic dynamic time warping (Euclidean local cost);
* ``shape_dtw``   -- DTW on local derivative descriptors (shapeDTW-style);
* ``soft_dtw``    -- Cuturi's soft-DTW with entropic smoothing gamma.
"""
from __future__ import annotations

import numpy as np


def _fill(mid):
    """Forward/back-fill NaNs column-wise so baselines can run."""
    mid = np.array(mid, dtype=float)
    for e in range(mid.shape[1]):
        col = mid[:, e]
        idx = np.where(~np.isnan(col))[0]
        if len(idx) == 0:
            col[:] = 0.0
            continue
        # forward fill then back fill
        last = col[idx[0]]
        for t in range(len(col)):
            if np.isnan(col[t]):
                col[t] = last
            else:
                last = col[t]
        first_valid = col[idx[0]]
        for t in range(idx[0]):
            col[t] = first_valid
        mid[:, e] = col
    return mid


def euclidean(a_mid, b_mid):
    a, b = _fill(a_mid), _fill(b_mid)
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def static_soft(a_mid, b_mid):
    """Collapse each trajectory to a single soft set (time-mean) and compare."""
    a, b = _fill(a_mid), _fill(b_mid)
    return float(np.sum(np.abs(a.mean(axis=0) - b.mean(axis=0))))


def _local_cost(a, b):
    # squared Euclidean cost matrix between rows of a (n x d) and b (m x d)
    aa = np.sum(a ** 2, axis=1)[:, None]
    bb = np.sum(b ** 2, axis=1)[None, :]
    return aa + bb - 2.0 * a @ b.T


def dtw(a_mid, b_mid):
    a, b = _fill(a_mid), _fill(b_mid)
    C = np.sqrt(np.maximum(_local_cost(a, b), 0.0))
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1],
                                            D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


def _derivatives(x):
    # simple central-difference local shape descriptor
    d = np.zeros_like(x)
    d[1:-1] = 0.5 * (x[2:] - x[:-2])
    d[0] = x[1] - x[0]
    d[-1] = x[-1] - x[-2]
    return np.concatenate([x, d], axis=1)


def shape_dtw(a_mid, b_mid):
    a, b = _fill(a_mid), _fill(b_mid)
    return dtw(_derivatives(a), _derivatives(b))


def soft_dtw(a_mid, b_mid, gamma=0.1):
    a, b = _fill(a_mid), _fill(b_mid)
    C = np.sqrt(np.maximum(_local_cost(a, b), 0.0))
    n, m = C.shape
    R = np.full((n + 1, m + 1), np.inf)
    R[0, 0] = 0.0

    def softmin(vals):
        vals = np.asarray(vals)
        vmin = np.min(vals)
        return vmin - gamma * np.log(np.sum(np.exp(-(vals - vmin) / gamma)))

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            R[i, j] = C[i - 1, j - 1] + softmin(
                [R[i - 1, j], R[i, j - 1], R[i - 1, j - 1]])
    return float(R[n, m] / (n + m))


BASELINES = {
    "Euclidean": euclidean,
    "Static soft": static_soft,
    "DTW": dtw,
    "shapeDTW": shape_dtw,
    "softDTW": soft_dtw,
}
