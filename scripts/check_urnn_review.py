#!/usr/bin/env python3
"""Phase A0 re-checks of the 7 Dec U-RNN code review (upstream b3aec27).

    python scripts/check_urnn_review.py grad    --data-root <urnn dataset>   # (b)
    python scripts/check_urnn_review.py params                               # (c)
    python scripts/check_urnn_review.py wetfrac --pt-manifest <csv> --out <json>   # (d)

(b) grad: upstream ED with the published head threshold (cls_thred = 0.5), one
    TRAIN event, upstream SWP pieces taken verbatim from main.py
    (accumulate_predictions as process_window calls it, i.e. with its default
    cls_thred = 0) and the upstream loss FocalBCE_and_WMSE; one real backward.
    Reports the gradient of every head.cls_* tensor.
(c) params: parameter split at 308x328 (grid LayerNorm head) and with the
    GroupNorm fallback (input_height = input_width = None for the head).
(d) wetfrac: share of wet cells on the 210 TRAIN events of the PT manifest
    (H > 0, > 0.001, > 0.01, > 0.05 m) on the active cells and on the whole
    305x326 raster, at T6, T12, T24 and over T1..T24; plus the 8-step windows
    without any wet or dry cell (an empty side makes upstream WMSELoss NaN).
    Only train rows are opened (asserted); every opened path is logged.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_stockbridge_urnn_mse as T  # noqa: E402  (puts the U-RNN code on sys.path)
from stockbridge_urnn.upstream import extract_main_functions  # noqa: E402

THRESHOLDS_M = (0.0, 0.001, 0.01, 0.05)
TIMES = (6, 12, 24)


def param_split(model):
    total = sum(p.numel() for p in model.parameters())
    ln = sum(p.numel() for m in model.modules() if isinstance(m, torch.nn.LayerNorm) for p in m.parameters())
    cls = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("head.cls_convs", "head.cls_preds")))
    cls_ln = sum(p.numel() for n, m in model.named_modules() if isinstance(m, torch.nn.LayerNorm)
                 and n.startswith("head.cls_convs") for p in m.parameters())
    gn = sum(p.numel() for m in model.modules() if isinstance(m, torch.nn.GroupNorm) for p in m.parameters())
    conv = sum(p.numel() for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))
               for p in m.parameters())
    return {"total": total, "grid_tied_layernorm_affine": ln, "cls_branch": cls,
            "cls_branch_layernorm": cls_ln, "rest_not_grid_tied": total - ln,
            "conv_and_deconv": conv, "groupnorm_affine": gn}


def cmd_params(args):
    device = torch.device("cpu")
    out = {}
    for head_norm in ("grid_layernorm", "groupnorm"):
        model, _, _ = T.build_model(device=device, use_checkpoint=False, cls_thred=0.0, head_norm=head_norm)
        out[head_norm] = param_split(model)
    print(json.dumps(out, indent=2))
    return out


def cmd_grad(args):
    from torch.utils.data import DataLoader
    from stockbridge_urnn.dataset import StockbridgeDynamic2DFlood
    from src.lib.model.networks.losses import FocalBCE_and_WMSE

    funcs, shas = extract_main_functions(["classify_outputs", "accumulate_predictions"])
    accumulate_predictions = funcs["accumulate_predictions"]
    # accumulate_predictions calls classify_outputs from its own namespace
    assert accumulate_predictions.__globals__["classify_outputs"] is funcs["classify_outputs"]

    assert torch.cuda.is_available(), "the upstream decoder builds a .cuda() zero input: GPU required"
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    model, net_cfg, _ = T.build_model(device=device, use_checkpoint=args.use_checkpoint, cls_thred=0.5)
    model.train()
    ds = StockbridgeDynamic2DFlood(data_root=str(args.data_root.expanduser()), split="train", duration=T.DURATION)
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    print("event (train):", T.unpack_event_path(batch[2]))
    inputs, label_mm = batch[0], batch[1]
    enc1, enc2, enc3, dec1, dec2, dec3 = T.initialize_states(device, T.PAD_H, T.PAD_W, net_cfg=net_cfg)
    steps = list(range(1, 1 + args.steps))
    pred = None
    for t in steps:
        x = T.preprocess_inputs(t, inputs, device=device, nums=T.HISTORICAL_NUMS, rain_max=60.0,
                                cumsum_rain_max=250.0)
        out, enc1, enc2, enc3, dec1, dec2, dec3 = model(x, enc1, enc2, enc3, dec1, dec2, dec3)
        pred = accumulate_predictions(pred, out, 0)  # process_window's default cls_thred
    target = (label_mm[:, steps] / 5000.0).to(device, dtype=torch.float32)
    losses = FocalBCE_and_WMSE(reduction="mean")(pred, target, epoch=0)
    losses["loss"].backward()
    rows = []
    for n, p in model.named_parameters():
        if n.startswith("head."):
            g = None if p.grad is None else float(p.grad.abs().max())
            rows.append({"name": n, "numel": p.numel(), "grad_is_none": p.grad is None, "max_abs_grad": g})
    cls_rows = [r for r in rows if r["name"].startswith("head.cls_")]
    reg_rows = [r for r in rows if r["name"].startswith(("head.reg_", "head.stems"))]
    zero_cls = [r for r in cls_rows if r["grad_is_none"] or r["max_abs_grad"] == 0.0]
    res = {
        "pred_cls_dtype": str(pred["cls"].dtype), "pred_cls_requires_grad": pred["cls"].requires_grad,
        "loss": float(losses["loss"]), "loss_cls": float(losses["loss_cls"]), "loss_reg": float(losses["loss_reg"]),
        "cls_tensors": len(cls_rows), "cls_tensors_zero_or_none_grad": len(zero_cls),
        "reg_and_stem_tensors_nonzero_grad": sum(1 for r in reg_rows if r["max_abs_grad"]),
        "reg_and_stem_tensors": len(reg_rows), "head_tensors": rows, "upstream_function_sha256": shas,
        "use_checkpoint": args.use_checkpoint, "steps": steps,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "head_tensors"}, indent=2))
    for r in rows:
        print(f"  {r['name']:40s} {r['numel']:>9d}  grad None={r['grad_is_none']!s:5s} max|g|={r['max_abs_grad']}")
    return res


def cmd_wetfrac(args):
    manifest = args.pt_manifest.expanduser()
    with manifest.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert len(rows) == 210, len(rows)
    sys.path.insert(0, str(Path.home() / "flood/01_repositories/phd-workflows/eval"))
    from threshold_sensitivity import active_mask

    opened = []
    keys = [("all_steps", None)] + [(f"T{t}", t) for t in TIMES]
    acc = {(dom, k, th): [0, 0] for dom in ("active", "raster") for k, _ in keys for th in THRESHOLDS_M}
    windows = {th: {"no_wet": 0, "no_dry": 0, "windows": 0} for th in THRESHOLDS_M}
    per_event_active_wet_all = []
    inactive_nonzero = 0
    for i, r in enumerate(rows):
        assert r["split"] == "train"
        path = manifest.parent / "train" / f"{r['event_id']}.pt"
        assert "/test/" not in str(path)
        opened.append(str(path))
        t = torch.load(path, map_location="cpu", weights_only=True)
        active, _, _ = active_mask(t, r["event_id"])
        mask = active.reshape(t.shape[:2])
        H = t[..., 0].numpy().transpose(2, 0, 1)  # (25, 305, 326), T0..T24
        inactive_nonzero += int((H[:, ~mask] != 0).sum())
        for k, step in keys:
            h = H[1:] if step is None else H[step:step + 1]
            for th in THRESHOLDS_M:
                w = h > th
                a = acc[("active", k, th)]
                a[0] += int(w[:, mask].sum()); a[1] += int(mask.sum()) * h.shape[0]
                b = acc[("raster", k, th)]
                b[0] += int(w.sum()); b[1] += w.size
        per_event_active_wet_all.append(float((H[1:][:, mask] > 0).mean()))
        for th in THRESHOLDS_M:
            for s0 in range(1, 25, 8):  # U1 windows T1-8, T9-16, T17-24 (whole cropped raster, as the loss)
                w = H[s0:s0 + 8] > th
                windows[th]["windows"] += 1
                windows[th]["no_wet"] += int(not w.any())
                windows[th]["no_dry"] += int(w.all())
        if (i + 1) % 30 == 0:
            print(f"  {i + 1}/210", flush=True)
    assert not any("/test/" in p or "/valid/" in p for p in opened)
    table = []
    for dom in ("active", "raster"):
        for k, _ in keys:
            table.append({"domain": dom, "time": k,
                          **{f"h>{th:g}": acc[(dom, k, th)][0] / acc[(dom, k, th)][1] for th in THRESHOLDS_M}})
    res = {"events": len(rows), "split": "train", "n_active": int(mask.sum()), "raster_cells": int(mask.size),
           "table": table, "windows_8step_whole_raster": {f"{th:g}": v for th, v in windows.items()},
           "per_event_active_wet_fraction_h>0_T1_T24": {"min": min(per_event_active_wet_all),
                                                        "max": max(per_event_active_wet_all)},
           "inactive_cells_nonzero_H_values": inactive_nonzero, "opened_files": opened}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"{'domain':8s} {'time':10s} " + " ".join(f"{'h>' + format(th, 'g'):>9s}" for th in THRESHOLDS_M))
    for row in table:
        print(f"{row['domain']:8s} {row['time']:10s} " + " ".join(f"{row[f'h>{th:g}']:9.4f}" for th in THRESHOLDS_M))
    print("8-step windows:", json.dumps(res["windows_8step_whole_raster"]))
    print("per-event active wet fraction (h>0, T1..T24):", res["per_event_active_wet_fraction_h>0_T1_T24"])
    print("inactive cells with H != 0:", inactive_nonzero, "| opened files:", len(opened), "(all train)")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grad")
    g.add_argument("--data-root", type=Path, required=True)
    g.add_argument("--steps", type=int, default=2)
    g.add_argument("--use-checkpoint", action="store_true")
    sub.add_parser("params")
    w = sub.add_parser("wetfrac")
    w.add_argument("--pt-manifest", type=Path, required=True)
    w.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    {"grad": cmd_grad, "params": cmd_params, "wetfrac": cmd_wetfrac}[args.cmd](args)


if __name__ == "__main__":
    main()
