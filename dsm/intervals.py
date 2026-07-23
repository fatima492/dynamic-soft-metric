"""Interval-valued reading algebra for the dynamic soft metric.

An interval reading is stored as a pair (lo, hi) with lo <= hi.  Two
per-parameter distances between intervals are provided:

* ``d_mid``  -- absolute distance between interval midpoints (the default
  used throughout the manuscript, Definition 3.x);
* ``d_hausdorff`` -- Hausdorff distance between closed intervals, available
  when the interval *width* (epistemic spread) should influence the
  comparison.

Both are genuine (pseudo-)metrics on the space of closed real intervals,
which is what the completeness / contraction results in the paper require.
"""
from __future__ import annotations

import numpy as np


def make_interval(center, half_width):
    """Build an interval [center - half_width, center + half_width].

    ``center`` and ``half_width`` may be scalars or equally shaped arrays.
    Returns a tuple ``(lo, hi)`` of arrays.
    """
    center = np.asarray(center, dtype=float)
    half_width = np.asarray(half_width, dtype=float)
    lo = center - half_width
    hi = center + half_width
    return lo, hi


def midpoint(interval):
    lo, hi = interval
    return 0.5 * (np.asarray(lo, dtype=float) + np.asarray(hi, dtype=float))


def width(interval):
    lo, hi = interval
    return np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)


def d_mid(a, b):
    """Absolute distance between the midpoints of intervals ``a`` and ``b``."""
    return np.abs(midpoint(a) - midpoint(b))


def d_hausdorff(a, b):
    """Hausdorff distance between two closed real intervals."""
    a_lo, a_hi = a
    b_lo, b_hi = b
    return np.maximum(np.abs(np.asarray(a_lo) - np.asarray(b_lo)),
                      np.abs(np.asarray(a_hi) - np.asarray(b_hi)))


DISTANCES = {"mid": d_mid, "hausdorff": d_hausdorff}
