#!/usr/bin/env python3
"""Regenerate every figure, table and result in the paper from scratch.

    python run_all.py

Runs all experiments with fixed seeds, writes:
  * figures/*.png          -- every manuscript figure
  * results/*.json         -- per-experiment machine-readable results
  * results/summary.json   -- consolidated results
  * results/*.csv          -- the paper tables as CSV

Deterministic: every experiment seeds its own RNG, so repeated runs on the
same machine reproduce identical numbers.
"""
from __future__ import annotations

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "experiments"))

import exp1_anomaly_detection as exp1
import exp2_weight_sensitivity as exp2
import exp3_metric_comparison as exp3
import exp5_highdim as exp5
import exp_runtime as rt
import analysis_figures as anal
import exp_realdata_uci as uci

RES = os.path.join(HERE, "results")


def _csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main():
    summary = {}
    print("[1/6] Experiment 1: anomaly detection ...")
    summary["exp1_table3"] = exp1.run(seed=0)["table3"]
    print("[2/6] Experiment 2: weight sensitivity ...")
    summary["exp2_weights"] = exp2.run(seed=0)
    print("[3/6] Experiment 3: SOTA comparison ...")
    summary["exp3_sota"] = exp3.run(seed=0)["sota_table"]
    print("[4/6] Experiment 5: higher-dimensional ...")
    summary["exp5_highdim"] = exp5.run(seed=0)["highdim_auc_by_sensor_count"]
    print("      runtime scaling ...")
    summary["runtime"] = rt.run(seed=0)["runtime"]
    print("      analysis figures ...")
    anal.run(seed=0)
    print("[5/6] Real-world case study (UCI) ...")
    cached = os.path.join(RES, "exp_realdata_uci.json")
    if "--reuse-uci" in sys.argv and os.path.exists(cached):
        print("      (reusing cached results/exp_realdata_uci.json)")
        with open(cached) as fh:
            summary["uci"] = json.load(fh)
    else:
        print("      note: the dropout sweep takes a few minutes")
        summary["uci"] = uci.run(seed=0)

    print("[6/6] Writing summary + CSVs ...")
    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    _csv(os.path.join(RES, "table3_anomaly_detection.csv"),
         ["method", "AUC_short", "AUC_long", "F1_short", "classif_acc"],
         [[k] + v for k, v in summary["exp1_table3"].items()])

    _csv(os.path.join(RES, "table4_sota.csv"),
         ["method", "AUC", "F1", "classif_acc"],
         [[k] + v for k, v in summary["exp3_sota"].items()])

    _csv(os.path.join(RES, "runtime.csv"),
         ["N", "E", "Kavg", "runtime_ms"],
         [[r["N"], r["E"], r["Kavg"], r["runtime_ms"]] for r in summary["runtime"]])

    _csv(os.path.join(RES, "uci_realdata.csv"),
         ["method", "AUC", "F1", "balanced_acc"],
         [[k] + v for k, v in summary["uci"]["mean_across_lp"].items()])

    d = summary["uci"]["dropout_auc"]
    _csv(os.path.join(RES, "uci_dropout.csv"),
         ["method"] + [f"drop_{int(100*p)}pct" for p in d["rates"]],
         [[m] + v for m, v in d["by_method"].items()])

    print("\nDone. See results/summary.json and figures/.")


if __name__ == "__main__":
    main()
