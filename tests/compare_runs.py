#!/usr/bin/env python3
"""Compare two training output folders (tests): metrics.csv values and checkpoint weights.

    python tests/compare_runs.py RUN_A RUN_B [--columns train_loss,valid_loss,...]

Prints, per shared numeric column, the max absolute difference over epochs and whether the
values are identical as written, and for checkpoint_last.pt / checkpoint_best.pt the epoch,
the max absolute difference over all weights and whether every tensor is bit-identical
(also the Adam state of checkpoint_last.pt).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch

SKIP = {"epoch_time_s", "valid_time_s", "train_subset_time_s", "gpu_peak_allocated_mb", "gpu_peak_reserved_mb"}


def rows(d):
    with (Path(d) / "metrics.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def tensors_diff(a, b):
    worst, identical, n = 0.0, True, 0
    for k in a:
        x, y = a[k], b[k]
        if torch.is_tensor(x):
            n += 1
            if not torch.equal(x, y):
                identical = False
                if x.is_floating_point():
                    worst = max(worst, float((x.double() - y.double()).abs().max()))
    return {"tensors": n, "bit_identical": identical, "max_abs_diff": worst}


def adam_diff(a, b):
    worst, identical = 0.0, True
    for k, st in a["state"].items():
        for name in ("exp_avg", "exp_avg_sq"):
            x, y = st[name], b["state"][k][name]
            if not torch.equal(x, y):
                identical = False
                worst = max(worst, float((x.double() - y.double()).abs().max()))
    return {"bit_identical": identical, "max_abs_diff": worst}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    args = p.parse_args()
    ra, rb = rows(args.a), rows(args.b)
    out = {"epochs": [len(ra), len(rb)], "columns": {}}
    cols = [c for c in ra[0] if c in rb[0] and c not in SKIP]
    for c in cols:
        worst, same = 0.0, True
        for x, y in zip(ra, rb):
            if x[c] != y[c]:
                same = False
                try:
                    fx, fy = float(x[c]), float(y[c])
                    if not (math.isnan(fx) and math.isnan(fy)):
                        worst = max(worst, abs(fx - fy))
                except ValueError:
                    worst = float("inf")
        out["columns"][c] = {"identical": same, "max_abs_diff": worst}
    for name in ("checkpoint_last.pt", "checkpoint_best.pt"):
        ca = torch.load(Path(args.a) / name, map_location="cpu")
        cb = torch.load(Path(args.b) / name, map_location="cpu")
        out[name] = {"epoch": [ca["epoch"], cb["epoch"]],
                     "model": tensors_diff(ca["model_state_dict"], cb["model_state_dict"]),
                     "adam": adam_diff(ca["optimizer_state_dict"], cb["optimizer_state_dict"])}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
