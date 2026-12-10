#!/usr/bin/env python3
"""Unit checks of the urnn-robustness flags (no run outputs; no test events).

    python tests/test_urnn_robustness.py wmse scheduler d2b u2

empty_wet  --empty-wet-policy zero: dry window -> finite loss = dry-cell MSE
wmse       upstream WMSELoss (and the wet-threshold subclass) == explicit float64 formula
scheduler  the extracted upstream WarmUpCosineAnneal: LR per epoch for U1 (lr 1e-2, 10 warm-up, min 1e-4)
d2b        train-subset ids == phd-workflows dno_diagnostics_v01/d2_train_subset_ids.csv
u2         --head-norm groupnorm: forward on 308x328 and, with the same state_dict, on 128x160;
           parameter counts; the published head cannot load into another grid
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import train_stockbridge_urnn_mse as T  # noqa: E402
from stockbridge_urnn.upstream import extract_main_functions, make_wmse  # noqa: E402


def test_wmse():
    g = torch.Generator().manual_seed(0)
    target = torch.rand(1, 8, 37, 41, generator=g, dtype=torch.float64)
    target[target < 0.3] = 0.0  # ~30 % exactly 0, the rest in [0.3, 1)
    pred = torch.randn(1, 8, 37, 41, generator=g, dtype=torch.float64) * 0.1
    out = {}
    for thr in (0.0, 0.6):  # 0.6 moves ~40 % of the cells from wet to dry
        loss = make_wmse(thr)(pred, target)[0]
        wet = target > thr
        d2 = (pred - target) ** 2
        explicit = 20.0 * d2[wet].sum() / wet.sum() + d2[~wet].sum() / (~wet).sum()
        out[f"thr_{thr}"] = {"upstream": float(loss), "explicit": float(explicit),
                             "abs_diff": float((loss - explicit).abs()), "wet_fraction": float(wet.double().mean())}
        assert torch.allclose(loss, explicit, rtol=0, atol=1e-15), out
    assert type(make_wmse(0.0)).__name__ == "WMSELoss"  # threshold 0 = the upstream class itself
    # an all-dry window makes the upstream loss NaN (mean over no wet cell)
    out["all_dry_window_loss"] = float(make_wmse(0.0)(pred, torch.zeros_like(target))[0])
    return out


def test_empty_wet():
    """--empty-wet-policy zero: a fully dry window gives a finite loss equal to the dry-cell MSE;
    a window with wet cells gives the upstream loss unchanged; error keeps the upstream NaN."""
    T_ = T
    g = torch.Generator().manual_seed(1)
    pred = torch.randn(1, 8, 37, 41, generator=g, dtype=torch.float64) * 0.1
    dry = torch.zeros_like(pred)
    zero = T_.make_loss_fn("wmse", 0.0, 5000.0, "zero")
    loss_dry = zero(pred, dry)
    explicit = (pred ** 2).mean()  # every cell dry: MSE over all cells against 0
    target = torch.rand(1, 8, 37, 41, generator=g, dtype=torch.float64)
    target[target < 0.3] = 0.0
    up = make_wmse(0.0)(pred, target)[0]
    loss_wet = zero(pred, target)
    err = T_.make_loss_fn("wmse", 0.0, 5000.0, "error")(pred, dry)
    out = {"dry_window_loss": float(loss_dry), "dry_cell_mse_explicit": float(explicit),
           "abs_diff": float((loss_dry - explicit).abs()), "finite": bool(torch.isfinite(loss_dry)),
           "empty_wet_count": zero.empty_wet, "wet_window_equals_upstream": bool(torch.equal(loss_wet, up)),
           "policy_error_dry_window": float(err)}
    assert out["finite"] and out["abs_diff"] <= 1e-15 and zero.empty_wet == 1
    assert out["wet_window_equals_upstream"] and torch.isnan(err)
    return out


def test_scheduler():
    funcs, sha = extract_main_functions(["WarmUpCosineAnneal"])
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p], lr=1e-2)
    sch = funcs["WarmUpCosineAnneal"](opt, 10, 300, 1e-2, 1e-4)
    lrs = []
    for epoch in range(1, 302):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    pick = {e: lrs[e - 1] for e in (1, 2, 10, 11, 12, 50, 100, 150, 200, 250, 300, 301)}
    # epoch e runs with multiplier lambda(e - 1): 0 in epoch 1, peak in epoch 11, floor only after T_max
    assert lrs[0] == 0.0 and abs(lrs[10] - 1e-2) < 1e-15 and 1e-4 < lrs[299] < 1.01e-4 and abs(lrs[300] - 1e-4) < 1e-15
    return {"lr_by_epoch": pick, "sha256": sha}


def test_d2b():
    man = T.DEFAULT_PT_MANIFEST
    with man.open(newline="") as f:
        train_ids = [r["event_id"] for r in csv.DictReader(f) if r["split"] == "train"]
    ids = T.d2b_train_subset(train_ids)
    ref_path = Path.home() / "flood/03_outputs/comparisons/eval_protocol/dno_diagnostics_v01/d2_train_subset_ids.csv"
    with ref_path.open(newline="") as f:
        ref = [r["event_id"] for r in csv.DictReader(f)]
    assert ids == ref and len(ids) == 45
    return {"n": len(ids), "equal_to_d2_train_subset_ids_csv": ids == ref, "first": ids[:3]}


def test_u2():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = {}
    m, cfg, cin = T.build_model(dev, use_checkpoint=False, head_norm="groupnorm")
    out["groupnorm_params"] = sum(p.numel() for p in m.parameters())
    out["grid_layernorm_params"] = sum(p.numel() for p in T.build_model(
        torch.device("cpu"), use_checkpoint=False, head_norm="grid_layernorm")[0].parameters())
    sd = m.state_dict()
    for grid in ((308, 328), (128, 160)):
        mg, cfg, _ = T.build_model(dev, use_checkpoint=False, head_norm="groupnorm", grid=grid)
        mg.load_state_dict(sd)
        mg.eval()
        states = T.initialize_states(dev, grid[0], grid[1], net_cfg=cfg)
        x = torch.rand(1, 1, cin, *grid, device=dev)
        with torch.no_grad():
            for _ in range(3):
                y, *states = mg(x, *states)
        out[f"forward_{grid[0]}x{grid[1]}"] = {"output_shape": list(y.shape), "finite": bool(torch.isfinite(y).all())}
        assert tuple(y.shape) == (1, 1, *grid)
    try:
        ml, _, _ = T.build_model(torch.device("cpu"), use_checkpoint=False, head_norm="grid_layernorm",
                                 grid=(128, 160))
        ml.load_state_dict(T.build_model(torch.device("cpu"), use_checkpoint=False)[0].state_dict())
        out["grid_layernorm_308x328_into_128x160"] = "loaded (unexpected)"
    except RuntimeError as exc:
        out["grid_layernorm_308x328_into_128x160"] = "refused: " + str(exc).splitlines()[1].strip()[:120]
    out["device"] = str(dev)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or ["wmse", "empty_wet", "scheduler", "d2b", "u2"]
    results = {n: globals()[f"test_{n}"]() for n in names}
    print(json.dumps(results, indent=2, default=str))
    print("ALL PASSED:", ", ".join(names))
