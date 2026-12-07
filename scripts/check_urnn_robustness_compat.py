#!/usr/bin/env python3
"""Backward compatibility of the urnn-robustness branch on the published U-RNN 300 run (Comet, GPU).

    python scripts/check_urnn_robustness_compat.py \
        --checkpoint ~/flood/03_outputs/Stockbridge-URNN/comet/full_mse_phase2plus3_300_v01/checkpoint_best.pt \
        --data-root ~/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01 \
        --pt-manifest ~/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv \
        --existing-export ~/flood/03_outputs/comparisons/eval_protocol/predictions/URNN/seed1884_full_mse_100epochs/valid \
        --new-export <scratch>/predictions/URNN/compat/valid \
        --score-summary <scratch>/score_existing/summary.json \
        --out <scratch>/compat_report.json

1. Valid loss: the training script's own valid pass (train_stockbridge_urnn_mse.evaluate_events,
   default flags: MSE, 24 steps, grid LayerNorm head) on the 45 valid events reproduces the
   checkpoint's stored valid loss (1.5037482386e-06).
2. RMSE_A: the per-epoch RMSE_A of that pass (metrics.py via PTScorer) equals the macro RMSE_A
   that score_predictions.py wrote for the existing export (--score-summary, model name URNN);
   per event, the in-memory prediction is compared with the existing export file on the active cells.
3. Export: the files written by export_predictions_urnn.py from this branch (--new-export, run
   before this script) are compared bit for bit with the existing export.
Only valid events are read (asserted); the opened PT files are listed in the report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import train_stockbridge_urnn_mse as T  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--pt-manifest", type=Path, required=True)
    p.add_argument("--existing-export", type=Path, required=True)
    p.add_argument("--new-export", type=Path, default=None)
    p.add_argument("--score-summary", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", default=None, help="keep only manifest valid rows of this phase (local tests)")
    a = p.parse_args(argv)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.checkpoint.expanduser(), map_location=device)
    cfg = ckpt.get("config", {})
    model, net_cfg, _ = T.build_model(device=device, use_checkpoint=cfg.get("use_checkpoint", True), cls_thred=0.0,
                                      head_norm=cfg.get("head_norm", "grid_layernorm"))
    model.load_state_dict(ckpt["model_state_dict"])

    ds = T.StockbridgeDynamic2DFlood(data_root=str(a.data_root.expanduser()), split="valid", duration=T.DURATION)
    names = [Path(str(n)).name for n in ds.event_names]
    scorer = T.PTScorer(a.pt_manifest)
    expected = [e for e in scorer.ids("valid") if a.phase is None or scorer.rows[e]["phase"] == a.phase]
    assert sorted(names) == expected, "U-RNN valid list != manifest valid ids"
    scorer.load(names, "valid")
    loader = T.make_loader(ds, shuffle=False, seed=1884)
    args = argparse.Namespace(flood_max_mm=cfg.get("flood_max_mm", 5000.0), rain_max=cfg.get("rain_max", 60.0),
                              cumsum_rain_max=cfg.get("cumsum_rain_max", 250.0))
    steps = list(range(1, T.DURATION))

    # in-memory predictions for the per-event comparison with the existing export
    preds = {}
    orig = T.PTScorer.event_scores

    def capture(self, eid, pred_m):
        preds[eid] = pred_m
        return orig(self, eid, pred_m)

    T.PTScorer.event_scores = capture
    val = T.evaluate_events(model=model, net_cfg=net_cfg, loader=loader, max_events=0, steps=steps, device=device,
                            args=args, loss_fn=F.mse_loss, scorer=scorer)
    T.PTScorer.event_scores = orig

    rep = {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
           "checkpoint": str(a.checkpoint), "checkpoint_epoch": ckpt.get("epoch"), "events": val["events"]}
    stored = ckpt["valid_loss"]
    rep["1_valid_loss"] = {"stored": stored, "recomputed": val["loss"], "abs_diff": abs(val["loss"] - stored),
                           "ok_1e-10": abs(val["loss"] - stored) <= 1e-10}

    act = scorer.mask
    per = {}
    for eid in names:
        ex = np.load(a.existing_export.expanduser() / f"{eid}.npy")
        d = np.abs(ex[:, act].astype(np.float64) - preds[eid][:, act].astype(np.float64))
        per[eid] = {"max_abs_diff_active_m": float(d.max()), "bit_identical_active": bool(np.array_equal(
            ex[:, act], preds[eid][:, act]))}
    rep["2_rmse_a"] = {"per_epoch_code_macro": val["rmse_a"], "per_epoch_code_pooled": val["rmse_a_pooled"],
                       "per_epoch_code_csi_0.05_macro": val["csi_0p05"],
                       "in_memory_vs_existing_export": {
                           "events_bit_identical": sum(v["bit_identical_active"] for v in per.values()),
                           "max_abs_diff_m": max(v["max_abs_diff_active_m"] for v in per.values())}}
    if a.score_summary:
        s = json.loads(a.score_summary.expanduser().read_text())
        ref = s["aggregates"]["URNN"]["macro"]["rmse_A"]["mean"]
        rep["2_rmse_a"].update({"score_predictions_macro": ref, "abs_diff": abs(ref - val["rmse_a"]),
                                "rel_diff": abs(ref - val["rmse_a"]) / ref})
    if a.new_export:
        ne = a.new_export.expanduser()
        same, worst = 0, 0.0
        for eid in names:
            x, y = np.load(ne / f"{eid}.npy"), np.load(a.existing_export.expanduser() / f"{eid}.npy")
            same += bool(np.array_equal(x, y))
            worst = max(worst, float(np.abs(x.astype(np.float64) - y).max()))
        rep["3_export"] = {"files_bit_identical": same, "files": len(names), "max_abs_diff_m": worst}
    rep["per_event"] = per
    rep["opened_pt_files"] = scorer.opened
    assert not any("/test/" in q or "/train/" in q for q in scorer.opened)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("per_event", "opened_pt_files")}, indent=2))


if __name__ == "__main__":
    main()
