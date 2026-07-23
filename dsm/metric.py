"""Dynamic soft metric on interval-valued, time-varying multi-sensor trajectories.

A dynamic soft trajectory is stored as a :class:`SoftTrajectory`: arrays of
interval lower/upper bounds of shape ``(N, E)`` over ``N`` time steps and
``E`` sensors, with ``np.nan`` marking a sensor that is *inactive* at that
time (this is how the time-varying active set ``A_t`` is encoded, without any
imputation).

The global metric implements

    D(Sigma, Pi) = sum_t lambda_t * delta_t ,
    delta_t      = ( sum_{e in A_t} w_{t,e} d(F_t(e), G_t(e))
                     + kappa * |A_t^Sigma  triangle  A_t^Pi| ) / k_t ,

where ``d`` is a per-parameter interval distance (midpoint by default),
``lambda_t`` are summable time weights, ``w_{t,e}`` are per-step sensor
weights, and ``kappa`` penalises mismatched sensor availability
(the ``tilde delta`` construction of Section 5).  Everything is O(N*Kavg).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .intervals import d_mid, d_hausdorff


@dataclass
class SoftTrajectory:
    lo: np.ndarray            # (N, E) lower bounds, np.nan where inactive
    hi: np.ndarray            # (N, E) upper bounds, np.nan where inactive
    sensors: list             # length-E list of sensor names

    @property
    def N(self):
        return self.lo.shape[0]

    @property
    def E(self):
        return self.lo.shape[1]

    @property
    def active(self):
        """Boolean (N, E) mask of active sensors (A_t encoded per row)."""
        return ~np.isnan(self.lo)

    def midpoints(self):
        return 0.5 * (self.lo + self.hi)


# ---------------------------------------------------------------------------
# time and sensor weighting
# ---------------------------------------------------------------------------
def time_weights(N, scheme="uniform", gamma=0.99):
    """Return summable time weights lambda_t of length N (sum to 1)."""
    if scheme == "uniform":
        w = np.ones(N)
    elif scheme == "exp":
        t = np.arange(N)
        w = gamma ** t
    else:
        raise ValueError(f"unknown time-weight scheme {scheme!r}")
    return w / w.sum()


def sensor_weights(traj_a, traj_b, scheme="equal", eps=1e-6):
    """Return per-step sensor weights w_{t,e} of shape (N, E).

    ``equal``        -- 1 for every active sensor (later normalised by k_t);
    ``variance``     -- inverse-variance of the midpoint stream of ``traj_a``.
    """
    N, E = traj_a.lo.shape
    if scheme == "equal":
        return np.ones((N, E))
    if scheme == "variance":
        mids = traj_a.midpoints()
        var = np.nanvar(mids, axis=0)          # per-sensor variance
        inv = 1.0 / (var + eps)
        return np.tile(inv, (N, 1))
    raise ValueError(f"unknown sensor-weight scheme {scheme!r}")


# ---------------------------------------------------------------------------
# per-time distance delta_t
# ---------------------------------------------------------------------------
def per_time_distance(traj_a, traj_b, w=None, distance="mid", kappa=0.5):
    """Vector of per-time soft distances delta_t, shape (N,).

    Also returns the (N, E) matrix of per-sensor contributions
    (w_{t,e} * d over the common active set) for interpretability.
    """
    dfun = {"mid": d_mid, "hausdorff": d_hausdorff}[distance]
    N, E = traj_a.lo.shape
    if w is None:
        w = np.ones((N, E))

    act_a = traj_a.active
    act_b = traj_b.active
    common = act_a & act_b
    mism = act_a ^ act_b                        # symmetric difference

    d = dfun((traj_a.lo, traj_a.hi), (traj_b.lo, traj_b.hi))  # (N, E)
    contrib = np.where(common, w * d, 0.0)

    k = np.maximum(common.sum(axis=1) + mism.sum(axis=1), 1)  # k_t (>=1)
    delta = (contrib.sum(axis=1) + kappa * mism.sum(axis=1)) / k
    return delta, contrib


def dynamic_soft_metric(traj_a, traj_b, time_scheme="uniform",
                        sensor_scheme="equal", distance="mid", kappa=0.5,
                        gamma=0.99):
    """Global dynamic soft distance D(Sigma, Pi)."""
    N = traj_a.N
    lam = time_weights(N, time_scheme, gamma)
    w = sensor_weights(traj_a, traj_b, sensor_scheme)
    delta, _ = per_time_distance(traj_a, traj_b, w, distance, kappa)
    return float(np.sum(lam * delta))


def sliding_window_metric(traj_a, traj_b, window=20, sensor_scheme="equal",
                          distance="mid", kappa=0.5):
    """Sliding-window metric D_w(t0) via a running mean of delta_t."""
    w = sensor_weights(traj_a, traj_b, sensor_scheme)
    delta, _ = per_time_distance(traj_a, traj_b, w, distance, kappa)
    N = len(delta)
    out = np.full(N - window + 1, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(delta)])
    for t0 in range(N - window + 1):
        out[t0] = (csum[t0 + window] - csum[t0]) / window
    return out


def mean_template(trajs, active_frac=0.5, default_hw=0.03):
    """Build a stable class prototype by averaging a pool of trajectories.

    A sensor is active in the prototype at time ``t`` if it is active in at
    least ``active_frac`` of the pool; its interval is centred at the mean
    midpoint with half-width equal to the mean observed half-width.
    """
    mids = np.stack([t.midpoints() for t in trajs])          # (M, N, E)
    active = np.stack([t.active for t in trajs]).astype(float)
    widths = np.stack([(t.hi - t.lo) for t in trajs])
    frac = active.mean(axis=0)                               # (N, E)
    import warnings
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        center = np.nanmean(mids, axis=0)
        hw = np.nanmean(widths, axis=0) / 2.0
    hw = np.where(np.isnan(hw), default_hw, hw)
    on = frac >= active_frac
    lo = np.where(on, center - hw, np.nan)
    hi = np.where(on, center + hw, np.nan)
    return SoftTrajectory(lo, hi, list(trajs[0].sensors))


def per_sensor_contributions(traj_a, traj_b, sensor_scheme="equal",
                             distance="mid"):
    """(N, E) matrix of per-sensor contributions delta_t(e) for diagnosis."""
    w = sensor_weights(traj_a, traj_b, sensor_scheme)
    _, contrib = per_time_distance(traj_a, traj_b, w, distance)
    return contrib
