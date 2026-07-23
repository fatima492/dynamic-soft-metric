"""Data generation and loading.

Two families are provided:

* **Synthetic soft-robot trajectories** matching the manuscript's simulation
  setup (planar / multi-segment arm, interval-valued sensors, time-varying
  active set).  Used for the controlled experiments and the runtime study.

* **Real UCI Robot Execution Failures** force/torque recordings, used for the
  real-world case study.  Each trace is 15 force/torque samples over 6
  channels (Fx, Fy, Fz, Tx, Ty, Tz) collected on a physical assembly robot,
  labelled normal vs. a mechanical-failure mode.
"""
from __future__ import annotations

import os

import numpy as np

from .metric import SoftTrajectory

SENSORS_1D = ["curvature", "pressure", "force"]
FT_SENSORS = ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
NORMAL_LABELS = {"normal", "ok"}


# ---------------------------------------------------------------------------
# synthetic soft-robot trajectories (1D planar arm, 3 sensors)
# ---------------------------------------------------------------------------
def reference_curvature(N):
    t = np.arange(N)
    return np.sin(2 * np.pi * t / N)


def _traj_from_curvature(q, tau, eps=(0.02, 0.03, 0.05), force_off_at=None):
    """Build a 3-sensor SoftTrajectory from a curvature series ``q``.

    ``tau`` -- last time the force sensor e3 is active.
    ``force_off_at`` overrides ``tau`` for anomalous early sensor failure.
    """
    N = len(q)
    off = force_off_at if force_off_at is not None else tau
    lo = np.full((N, 3), np.nan)
    hi = np.full((N, 3), np.nan)
    e1, e2, e3 = eps
    lo[:, 0], hi[:, 0] = q - e1, q + e1
    lo[:, 1], hi[:, 1] = q - e2, q + e2
    f = q ** 2
    lo[:off, 2], hi[:off, 2] = f[:off] - e3, f[:off] + e3
    return SoftTrajectory(lo, hi, SENSORS_1D)


def desired_template(N=200, tau=120):
    return _traj_from_curvature(reference_curvature(N), tau)


def sample_nominal(rng, N=200, tau=120, sigma=0.05):
    q = reference_curvature(N) + rng.normal(0, sigma, N)
    return _traj_from_curvature(q, tau)


def sample_short_anomaly(rng, N=200, tau=120, sigma=0.05):
    q = reference_curvature(N) + rng.normal(0, sigma, N)
    length = rng.integers(5, 16)
    start = rng.integers(N // 2 - 20, N // 2 + 20)
    delta = rng.uniform(0.10, 0.18) * rng.choice([-1, 1])
    q[start:start + length] += delta
    off = int(rng.integers(100, 121))        # mildly early force failure
    return _traj_from_curvature(q, tau, force_off_at=off)


def sample_long_anomaly(rng, N=200, tau=120, sigma=0.05):
    q = reference_curvature(N) + rng.normal(0, sigma, N)
    for (a, b) in [(20, 40), (120, 160)]:
        q[a:b] += rng.uniform(0.04, 0.08) * rng.choice([-1, 1])
    traj = _traj_from_curvature(q, tau)
    # intermittent dropout of pressure sensor
    for t in range(N):
        if rng.random() < 0.05:
            traj.lo[t, 1] = np.nan
            traj.hi[t, 1] = np.nan
    return traj


# ---------------------------------------------------------------------------
# motion primitives (for the classification task of Experiment 3)
# ---------------------------------------------------------------------------
def _primitive_curvature(k, N):
    """Four deliberately *similar* motion primitives.

    The primitives differ only by a modest frequency or phase change, so that
    recognition is a genuinely non-trivial task once phase jitter, amplitude
    variation, sensor dropout and measurement noise are added.
    """
    t = np.arange(N)
    if k == 0:
        return np.sin(2 * np.pi * t / N)
    if k == 1:
        return np.sin(2.5 * np.pi * t / N)
    if k == 2:
        return np.sin(2 * np.pi * t / N + np.pi / 3)
    if k == 3:
        return np.sin(2 * np.pi * t / N) + 0.25 * np.sin(4 * np.pi * t / N)
    raise ValueError(k)


N_PRIMITIVES = 4


def primitive_template(k, N=200, tau=120):
    return _traj_from_curvature(_primitive_curvature(k, N), tau)


def sample_primitive(rng, k, N=200, tau=120, sigma=0.40):
    """Noisy realisation of motion primitive ``k``.

    Realistic nuisance variation is injected so that the recognition task is
    non-trivial: a random phase offset, a random amplitude scale, a random
    time when the force sensor drops out, and substantial measurement noise.
    """
    base = _primitive_curvature(k, N)
    shift = int(rng.integers(-N // 12, N // 12 + 1))
    base = np.roll(base, shift)
    amp = rng.uniform(0.75, 1.25)
    q = amp * base + rng.normal(0, sigma, N)
    off = int(rng.integers(90, 151))
    return _traj_from_curvature(q, tau, force_off_at=off)


# ---------------------------------------------------------------------------
# synthetic higher-dimensional trajectories (multi-segment arm)
# ---------------------------------------------------------------------------
def sample_highdim(rng, N=150, n_seg=3, anomaly=False, sigma=0.02):
    """``2*n_seg`` sensors (curvature + pressure per segment).

    Heteroscedastic, time-correlated (AR(1)) heavy-tailed noise; a nonlinear
    observation map; drifting interval widths (persistent uncertainty).
    """
    E = 2 * n_seg
    base = np.stack([np.sin(2 * np.pi * np.arange(N) / N + k)
                     for k in range(n_seg)], axis=1)   # (N, n_seg)
    # AR(1) heavy-tailed (Student-t) noise
    noise = np.zeros((N, n_seg))
    innov = rng.standard_t(df=4, size=(N, n_seg)) * sigma
    for t in range(1, N):
        noise[t] = 0.85 * noise[t - 1] + innov[t]
    q = base + noise
    lo = np.full((N, E), np.nan)
    hi = np.full((N, E), np.nan)
    drift = np.linspace(1.0, 1.8, N)[:, None]          # widths grow over time
    for k in range(n_seg):
        w_c = 0.03 * drift[:, 0]
        w_p = 0.04 * drift[:, 0]
        lo[:, 2 * k], hi[:, 2 * k] = q[:, k] - w_c, q[:, k] + w_c
        f = np.tanh(q[:, k]) + 0.2 * q[:, k] ** 2       # nonlinear map
        lo[:, 2 * k + 1], hi[:, 2 * k + 1] = f - w_p, f + w_p
    if anomaly:
        start = rng.integers(N // 2 - 15, N // 2 + 15)
        length = rng.integers(8, 20)
        seg = rng.integers(0, n_seg)
        lo[start:start + length, 2 * seg] += 0.3
        hi[start:start + length, 2 * seg] += 0.3
        # a dropout too
        off = int(rng.integers(N // 2, N))
        lo[off:, 2 * seg + 1] = np.nan
        hi[off:, 2 * seg + 1] = np.nan
    sensors = [f"c{k}" if e % 2 == 0 else f"p{k}"
               for k in range(n_seg) for e in (0, 1)]
    return SoftTrajectory(lo, hi, sensors[:E])


def highdim_template(N=150, n_seg=3):
    E = 2 * n_seg
    base = np.stack([np.sin(2 * np.pi * np.arange(N) / N + k)
                     for k in range(n_seg)], axis=1)
    lo = np.full((N, E), np.nan)
    hi = np.full((N, E), np.nan)
    for k in range(n_seg):
        lo[:, 2 * k], hi[:, 2 * k] = base[:, k] - 0.03, base[:, k] + 0.03
        f = np.tanh(base[:, k]) + 0.2 * base[:, k] ** 2
        lo[:, 2 * k + 1], hi[:, 2 * k + 1] = f - 0.04, f + 0.04
    sensors = [f"c{k}" if e % 2 == 0 else f"p{k}"
               for k in range(n_seg) for e in (0, 1)]
    return SoftTrajectory(lo, hi, sensors[:E])


# ---------------------------------------------------------------------------
# real UCI Robot Execution Failures
# ---------------------------------------------------------------------------
def load_uci_lp(path):
    """Parse one lp*.data.txt file.

    Returns ``(labels, data)`` where ``labels`` is a list of strings and
    ``data`` is an array of shape ``(n_traces, 15, 6)``.
    """
    labels, data = [], []
    with open(path) as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if not line.split()[0].lstrip("-").isdigit():   # label line
            label = line.split()[0]
            rows = []
            i += 1
            while i < len(lines) and lines[i].strip() and \
                    lines[i].strip().split()[0].lstrip("-").isdigit():
                rows.append([int(x) for x in lines[i].split()])
                i += 1
            if len(rows) == 15:
                labels.append(label)
                data.append(rows)
        else:
            i += 1
    return labels, np.array(data, dtype=float)


def uci_soft_trajectory(sample, half_width=0.5):
    """Build a 6-sensor interval SoftTrajectory from a (15, 6) FT sample.

    ``half_width`` is a fixed *epistemic* interval half-width from the
    integer quantisation of the recorded force/torque values (readings are
    integers, so the true value lies within +/- 0.5 of each sample).
    """
    sample = np.asarray(sample, dtype=float)
    lo = sample - half_width
    hi = sample + half_width
    return SoftTrajectory(lo, hi, FT_SENSORS)


def load_uci_all(data_dir):
    """Load every LP file; return dict lp -> (labels, data)."""
    out = {}
    for lp in ["lp1", "lp2", "lp3", "lp4", "lp5"]:
        p = os.path.join(data_dir, f"{lp}.data.txt")
        if os.path.exists(p):
            out[lp] = load_uci_lp(p)
    return out
