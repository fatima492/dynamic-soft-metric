# Dynamic Soft Distance Modeling for Uncertainty-Aware Robotic Pattern Recognition

Reference implementation and reproducibility bundle for the paper of the same
title. Every figure and every number in the manuscript is produced by the code
here, from either the synthetic generators (fixed seeds) or the real UCI Robot
Execution Failures recordings. There are **no hand-entered results**: running
one command regenerates the whole set.

```bash
pip install -r requirements.txt
python run_all.py
```

This writes every figure to `figures/`, every table to `results/*.csv`, and a
consolidated `results/summary.json`. The run is deterministic on a given
machine.

**Runtime.** A full run takes roughly 5-10 minutes on a laptop. The cost is
dominated by the DTW-family baselines, which are implemented in plain NumPy
for readability rather than speed, and by the sensor-dropout sweep on the real
data. To skip the latter and reuse the stored real-data results:

```bash
python run_all.py --reuse-uci
```

Individual experiments can also be run on their own, e.g.
`python experiments/exp1_anomaly_detection.py`.

## What the framework is

The dynamic soft metric `D` compares two interval-valued, time-varying
multi-sensor trajectories. Unlike Euclidean or DTW-based distances it

* represents each reading as a closed interval (epistemic uncertainty);
* handles a time-varying active sensor set `A_t` **without imputation**;
* decomposes a deviation into per-sensor contributions (fault localisation);
* runs in linear time `O(N · Kavg)`;
* is a complete metric admitting a Banach-type contraction.

## Repository layout

```
dsm/                      core library
  intervals.py            interval construction + midpoint/Hausdorff distances
  metric.py               D, sliding-window D_w, per-sensor contributions, mean template
  baselines.py            Euclidean, static soft, DTW, shapeDTW, softDTW
  datasets.py             synthetic generators + UCI loader
experiments/              one script per experiment (each runnable on its own)
data/uci_robot_execution_failures/   real force/torque dataset (+ provenance README)
figures/                  regenerated PNGs
results/                  regenerated JSON/CSV tables
run_all.py                regenerate everything
config.yaml               parameters and seeds
```

## Figure / table map

| Manuscript item | Produced by |
|---|---|
| Table (anomaly detection) | `experiments/exp1_anomaly_detection.py` -> `results/table3_anomaly_detection.csv` |
| Table (SOTA comparison)   | `experiments/exp3_metric_comparison.py` -> `results/table4_sota.csv` |
| Runtime table + figure    | `experiments/exp_runtime.py` -> `results/runtime.csv`, `figures/runtime_plot.png` |
| Higher-dimensional study  | `experiments/exp5_highdim.py` |
| Weight sensitivity        | `experiments/exp2_weight_sensitivity.py` -> `figures/parameter_sensitivity.png` |
| Trajectory / sliding-window / ROC | `experiments/exp1_anomaly_detection.py` |
| Per-sensor / boxplot / 3D | `experiments/analysis_figures.py`, `exp5_highdim.py` |
| Real-world case study     | `experiments/exp_realdata_uci.py` -> `results/uci_realdata.csv`, `uci_dropout.csv` |

## What the results actually show (read this)

The evaluation is reported honestly, including where the method only ties.

* **Synthetic anomaly detection.** `D` leads on every column, most clearly on
  the low-magnitude *long* anomalies with intermittent dropout (AUC 1.00 vs
  0.63–0.81 for the baselines), where availability-awareness matters.
* **Real UCI force/torque data.** On the raw normal-vs-failure task `D` is
  **on par** with the strongest baselines (mean AUC 0.987 vs 0.989 for
  DTW/Euclidean/softDTW) and clearly ahead of the static soft metric (0.924).
  It is **competitive, not superior** on raw accuracy here, because this task
  keeps all six sensors active and so does not exercise the availability
  machinery.
* **Sensor-dropout stress test (real data).** Under injected dropout `D`
  degrades slightly less than the imputing baselines (ΔAUC ≈ 0.006 vs ≈ 0.011
  at 40% dropout); the margin is modest on this benchmark because gross
  failures stay detectable even after forward-filling.

The paper's case for `D` is therefore framed as *accuracy together with
capabilities* — interval uncertainty, native availability handling, per-sensor
interpretability, linear-time computation, and metric guarantees — not as a
raw-accuracy win over every baseline.

## Baselines

`Euclidean`, `Static soft`, `DTW`, `shapeDTW` (derivative-descriptor DTW) and
`softDTW` (Cuturi) are reimplemented faithfully and produce every baseline
number. Uncertainty-DTW, Riemannian time warping and interval/fuzzy distances
are **not** reimplemented and are compared in the paper by modelled capability
only; no numbers are invented for them.

## Data provenance

Real data: UCI Machine Learning Repository, "Robot Execution Failures"
(Seabra Lopes & Camarinha-Matos), redistributed from the mirror at
`github.com/MaxBenChrist/robot-failure-dataset`. See
`data/uci_robot_execution_failures/README.md` for format and citation.

## AI-use disclosure

See `DECLARATION_GENERATIVE_AI.md`. Generative-AI tools were used only to
assist with code drafting, figure generation from author-specified experiments
and language editing; they were **not** used to invent or alter any result.

## License

MIT for the source code (see `LICENSE`). The dataset retains its original UCI
terms.
