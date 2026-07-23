"""Dynamic Soft Metric (DSM) reference implementation.

Public API for the paper "Dynamic Soft Distance Modeling for
Uncertainty-Aware Robotic Pattern Recognition".
"""
from .metric import (
    SoftTrajectory,
    dynamic_soft_metric,
    sliding_window_metric,
    per_sensor_contributions,
    mean_template,
    per_time_distance,
    time_weights,
    sensor_weights,
)
from .intervals import make_interval, d_mid, d_hausdorff
from . import baselines
from . import datasets

__all__ = [
    "SoftTrajectory", "dynamic_soft_metric", "sliding_window_metric",
    "per_sensor_contributions", "per_time_distance", "time_weights", "mean_template",
    "sensor_weights", "make_interval", "d_mid", "d_hausdorff",
    "baselines", "datasets",
]
