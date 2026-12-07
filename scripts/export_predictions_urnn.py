#!/usr/bin/env python3
"""Export U-RNN water-depth predictions to the common evaluation format (Stockbridge valid).

usage (repository root):
    python scripts/export_predictions_urnn.py \
        --checkpoint ~/flood/03_outputs/Stockbridge-URNN/comet/full_mse_phase2plus3_300_v01/checkpoint_best.pt \
        --data-root ~/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01 \
        --pt-manifest ~/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv \
        --predictions-root ~/flood/03_outputs/comparisons/eval_protocol/predictions \
        --run-id seed1884_full_mse_100epochs \
        [--own-eval-dir DIR]   # evaluate_stockbridge_urnn_mse.py --split valid output, for check (b)

Inference is U-RNN's own evaluation code, imported from
scripts/evaluate_stockbridge_urnn_mse.py: build_model (ED on the padded
308x328 grid), run_inference_event (preprocess_inputs over steps 1..24 with
the recurrent states, crop to 305x326, * flood_max_mm / 1000 -> metres),
with StockbridgeDynamic2DFlood(split="valid") as data loader. The
normalisation (flood_max_mm, rain_max, cumsum_rain_max) defaults to the
evaluator's values and is checked against the run's config.json when it is
next to the checkpoint.

Events: the valid event list of the U-RNN dataset must be exactly the valid
event_ids of the PT manifest (asserted; --phase keeps only one phase of the
manifest, for tests on the phase 2 data). No test event is loaded.

Output: <root>/<model>/<run-id>/valid/<event_id>.npy, float32 (24, 305, 326)
= raw U-RNN depth (m) at T1..T24; inactive cells (PT DEM == max) set to 0 by
this exporter; no clamp (metrics.py clamps at 0). meta.json records it.

Checks (export_report.json; exit 1 if one fails):
  (a) active cells of every file equal the evaluator's prediction bit for bit;
  (b) with --own-eval-dir: the evaluator's own valid metrics (clamped and raw
      RMSE, MAE, NSE, corr, CSI and counts; per event and aggregate) are
      reproduced from the in-memory prediction with its own functions
      (metric_dict, Aggregate) within --tolerance (GPU convolutions are not
      bit-reproducible between runs); the same metrics computed from the
      exported files (inactive = 0) are reported with their differences;
  (c) alignment and crop: the evaluator's target (label[:, 1..24, :305, :326]
      / 1000) equals the PT H[..., 1:25] (max abs difference <= 1e-6 m, the
      mm round trip), files are float32 (24, 305, 326), finite, 0 on inactive
      cells.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import evaluate_stockbridge_urnn_mse as E  # noqa: E402  (also puts the U-RNN code on sys.path)
from stockbridge_urnn.dataset import StockbridgeDynamic2DFlood  # noqa: E402

STEPS = list(range(1, E.DURATION))  # 1..24
THRESHOLDS = [0.05, 0.10, 0.30]
SHAPE = (24, E.ORIG_H, E.ORIG_W)
COMPARE_KEYS = ["clamped_rmse_m", "clamped_mae_m", "clamped_nse", "clamped_corr", "raw_rmse_m", "raw_mae_m",
                "raw_nse", "raw_corr", "csi_0p05m", "csi_0p1m", "csi_0p3m"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--pt-manifest", type=Path, required=True)
    p.add_argument("--phase", default=None, help="keep only manifest rows of this phase (tests)")
    p.add_argument("--predictions-root", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--model-name", default="URNN")
    p.add_argument("--own-eval-dir", type=Path, default=None,
                   help="output of evaluate_stockbridge_urnn_mse.py --split valid (check b)")
    p.add_argument("--tolerance", type=float, default=1e-5)
    p.add_argument("--flood-max-mm", type=float, default=5000.0)
    p.add_argument("--rain-max", type=float, default=60.0)
    p.add_argument("--cumsum-rain-max", type=float, default=250.0)
    p.add_argument("--no-checkpoint", action="store_true", help="as in the evaluator (gradient checkpointing off)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo):
    try:
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return None


def rel(a, b):
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return 0.0
    return abs(a - b) / max(abs(b), 1e-12)


def read_own_eval(d: Path):
    agg = json.loads((d / "aggregate_metrics.json").read_text())
    with (d / "per_event_metrics.csv").open(newline="") as f:
        per = {r["event_name"]: {k: float(v) for k, v in r.items() if k not in ("event_name", "event_index")}
               for r in csv.DictReader(f)}
    cfg = json.loads((d / "eval_config.json").read_text()) if (d / "eval_config.json").is_file() else {}
    return agg, per, cfg


def main(argv=None):
    t0 = time.perf_counter()
    args = parse_args(argv)
    manifest_path = args.pt_manifest.expanduser()
    with manifest_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if args.phase:
        rows = [r for r in rows if r.get("phase") == args.phase]
    valid_ids = sorted(r["event_id"] for r in rows if r["split"] == "valid")
    test_ids = {r["event_id"] for r in rows if r["split"] == "test"}

    # normalisation: the run's config.json, when present, must agree with what is used here
    run_cfg_path = args.checkpoint.expanduser().parent / "config.json"
    run_cfg = json.loads(run_cfg_path.read_text()) if run_cfg_path.is_file() else {}
    norm = {"flood_max_mm": args.flood_max_mm, "rain_max": args.rain_max, "cumsum_rain_max": args.cumsum_rain_max}
    clash = {k: (v, run_cfg[k]) for k, v in norm.items() if k in run_cfg and float(run_cfg[k]) != float(v)}
    if clash:
        sys.exit(f"normalisation differs from the run's config.json {run_cfg_path}: {clash}")

    out = args.predictions_root.expanduser() / args.model_name / args.run_id / "valid"
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        sys.exit(f"{out} is not empty; use --overwrite")

    dataset = StockbridgeDynamic2DFlood(data_root=str(args.data_root.expanduser()), split="valid",
                                        duration=E.DURATION)
    names = [Path(str(n)).name for n in dataset.event_names]
    if sorted(names) != valid_ids:
        sys.exit(f"U-RNN valid list ({len(names)}) differs from the manifest valid events ({len(valid_ids)}): "
                 f"extra {sorted(set(names) - set(valid_ids))[:5]}, missing {sorted(set(valid_ids) - set(names))[:5]}")
    assert not test_ids & set(names), "test events in the U-RNN valid list"
    own = read_own_eval(args.own_eval_dir.expanduser()) if args.own_eval_dir else None
    if own and own[2].get("split") not in (None, "valid"):
        sys.exit(f"--own-eval-dir was evaluated on split {own[2].get('split')!r}, not valid")
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint.expanduser(), map_location=device)
    run_flags = ckpt.get("config", {})
    head_norm = run_flags.get("head_norm", "grid_layernorm")
    model, net_cfg, input_channels = E.build_model(device=device, use_checkpoint=not args.no_checkpoint,
                                                   cls_thred=0.0, head_norm=head_norm)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"U-RNN epoch {ckpt.get('epoch')} valid_loss {ckpt.get('valid_loss')} | device {device} | "
          f"{len(names)} valid events", flush=True)

    manifest_dir = manifest_path.parent
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    agg_mem, agg_npy = E.Aggregate(THRESHOLDS), E.Aggregate(THRESHOLDS)
    report = {"events": {}, "loaded_events": []}
    a_bad, c_bad, b_bad = [], [], []
    worst_b = {k: 0.0 for k in COMPARE_KEYS}
    worst_npy = {k: 0.0 for k in COMPARE_KEYS}
    max_align = 0.0
    for event_index, batch in enumerate(loader):
        inputs, label_mm = batch[0], batch[1]
        eid = Path(E.unpack_event_path(batch[2])).name
        assert eid in valid_ids and eid not in test_ids, f"refusing event {eid}"
        report["loaded_events"].append(eid)
        pred_m, inference_s = E.run_inference_event(
            model=model, net_cfg=net_cfg, inputs=inputs, steps=STEPS, device=device,
            flood_max_mm=args.flood_max_mm, rain_max=args.rain_max, cumsum_rain_max=args.cumsum_rain_max)
        target_m = label_mm[:, STEPS, :E.ORIG_H, :E.ORIG_W].to(device) / 1000.0

        # PT obs and active mask (valid folder next to the manifest)
        pt = torch.load(manifest_dir / "valid" / f"{eid}.pt", map_location="cpu", weights_only=True)
        H = pt[..., 0].permute(2, 0, 1)  # (25, 305, 326)
        dem = pt[..., 0, 4]
        active = (dem < dem.max()).numpy()
        assert pred_m.numel() == target_m.numel() == np.prod(SHAPE), (tuple(pred_m.shape), tuple(target_m.shape))
        align = float((target_m.reshape(SHAPE).cpu().double() - H[1:].double()).abs().max())
        max_align = max(max_align, align)

        pred = pred_m.detach().cpu().numpy().astype(np.float32).reshape(SHAPE)  # raw metres, T1..T24
        inactive_vals = pred[:, ~active]
        export = pred.copy()
        export[:, ~active] = 0.0
        np.save(out / f"{eid}.npy", export)
        back = np.load(out / f"{eid}.npy")
        if not np.array_equal(back[:, active], pred[:, active]):
            a_bad.append(eid)
        if back.dtype != np.float32 or back.shape != SHAPE or not np.isfinite(back).all() or \
                (back[:, ~active] != 0).any() or align > 1e-6:
            c_bad.append(eid)

        m_mem = E.metric_dict(pred_m, target_m, THRESHOLDS)
        back_t = torch.from_numpy(back).reshape(pred_m.shape).to(device)
        m_npy = E.metric_dict(back_t, target_m, THRESHOLDS)
        agg_mem.update(pred_m, target_m, inference_s)
        agg_npy.update(back_t, target_m, 0.0)
        ev = {"from_prediction": {k: m_mem[k] for k in COMPARE_KEYS},
              "from_exported_file": {k: m_npy[k] for k in COMPARE_KEYS},
              "inactive_cells_predicted": {"max_abs_m": float(np.abs(inactive_vals).max()),
                                           "fraction_nonzero": float((inactive_vals != 0).mean())},
              "negative_active_fraction": float((back[:, active] < 0).mean()),
              "target_vs_pt_max_abs_m": align}
        for k in COMPARE_KEYS:
            worst_npy[k] = max(worst_npy[k], rel(m_npy[k], m_mem[k]))
        if own:
            ref = own[1].get(eid)
            if ref is None:
                b_bad.append(f"{eid}: not in own eval")
            else:
                d = {k: rel(m_mem[k], ref[k]) for k in COMPARE_KEYS}
                ev["own_eval"] = {k: ref[k] for k in COMPARE_KEYS}
                ev["relative_diff_vs_own_eval"] = d
                for k in COMPARE_KEYS:
                    worst_b[k] = max(worst_b[k], d[k])
                if any(v > args.tolerance for v in d.values()):
                    b_bad.append(eid)
        report["events"][eid] = ev
        print(f"  {eid}: clamped rmse {m_mem['clamped_rmse_m']:.5f} | file {m_npy['clamped_rmse_m']:.5f} | "
              f"csi0.05 {m_mem['csi_0p05m']:.4f} | inactive max |pred| {np.abs(inactive_vals).max():.4f} m | "
              f"align {align:.1e}", flush=True)

    assert sorted(report["loaded_events"]) == valid_ids and not test_ids & set(report["loaded_events"])
    a_mem, a_npy = agg_mem.finish(), agg_npy.finish()
    checks = {
        "a_active_cells_equal_evaluator_prediction": {"ok": not a_bad, "failed": a_bad},
        "c_alignment_crop_format": {"ok": not c_bad, "failed": c_bad, "max_abs_target_vs_pt_m": max_align},
        "b_from_exported_file_inactive_zero": {
            "ok": None, "note": "differences come only from setting the inactive cells to 0",
            "max_relative_diff_per_event": worst_npy,
            "aggregate": {k: (a_npy[k], a_mem[k]) for k in COMPARE_KEYS}},
    }
    if own:
        agg_d = {k: rel(a_mem[k], own[0][k]) for k in COMPARE_KEYS}
        checks["b_own_valid_metrics_reproduced"] = {
            "ok": not b_bad and all(v <= args.tolerance for v in agg_d.values()), "failed": b_bad,
            "tolerance": args.tolerance, "max_relative_diff_per_event": worst_b,
            "aggregate_relative_diff": agg_d,
            "aggregate_counts": {k: (a_mem[k], own[0][k]) for k in own[0] if k.startswith(("tp_", "fp_", "fn_"))
                                 and k in a_mem}}
    else:
        checks["b_own_valid_metrics_reproduced"] = {"ok": None, "skipped": "no --own-eval-dir"}
    report["checks"] = checks
    report["aggregate_from_prediction"] = a_mem
    report["aggregate_from_exported_files"] = a_npy
    ok = all(v["ok"] in (True, None) for v in checks.values())
    meta = {
        "model": args.model_name, "run_id": args.run_id, "split": "valid", "event_ids": sorted(names),
        "test_events_loaded": 0,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint.expanduser()),
        "checkpoint_epoch": ckpt.get("epoch"), "checkpoint_valid_loss": ckpt.get("valid_loss"),
        "checkpoint_valid_rmse_a": ckpt.get("valid_rmse_a"), "checkpoint_select_metric": ckpt.get("select_metric"),
        "head_norm": head_norm,
        "run_flags": run_flags,
        "git_commit": git_commit(REPO_ROOT), "urnn_code_commit": git_commit(E.U_RNN_CODE.parent),
        "format": "float32 .npy, (24, 305, 326) = (T1..T24, y, x), H in m; inactive cells 0",
        "preprocessing": {
            "data": f"StockbridgeDynamic2DFlood(split='valid') on {args.data_root} (grid zero-padded to "
                    f"{E.PAD_H}x{E.PAD_W} bottom/right; depths and DEM in mm, rainfall mm per step)",
            "inference": "evaluate_stockbridge_urnn_mse.run_inference_event: preprocess_inputs over steps 1..24 "
                         f"(historical_nums {E.HISTORICAL_NUMS}), recurrent ED, crop to {E.ORIG_H}x{E.ORIG_W}, "
                         "* flood_max_mm / 1000 -> m",
            **norm, "input_channels": input_channels,
            "output": "prediction of step t = H at T(t), t = 1..24 (target label[:, 1..24])",
            "exporter": "inactive cells set to 0; no clamp, negatives kept",
        },
        "run_config": str(run_cfg_path) if run_cfg else None,
        "pt_manifest": str(manifest_path), "phase_filter": args.phase,
        "device": str(device), "torch": torch.__version__, "host": platform.node(),
        "checks_ok": ok, "seconds": time.perf_counter() - t0,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out / "export_report.json").write_text(json.dumps(report, indent=2, default=str))
    for name, c in checks.items():
        extra = {k: c[k] for k in ("max_relative_diff_per_event", "aggregate_relative_diff", "max_abs_target_vs_pt_m")
                 if k in c}
        print(f"Check {name}: {c['ok']} {json.dumps(extra, default=str) if extra else ''}")
    print(f"{'OK' if ok else 'FAILED'}: {len(names)} events -> {out} ({meta['seconds']:.0f} s)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
