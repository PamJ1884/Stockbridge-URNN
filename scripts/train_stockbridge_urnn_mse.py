#!/usr/bin/env python3
"""Formal Stockbridge U-RNN training (regression only), with the robustness flags.

Default behaviour (no new flag given) is the original baseline script, unchanged:
- regression-only MSE on normalised water depth, all 24 steps (T1-T24) in one
  backward pass, Adam with a constant learning rate, no gradient clipping;
- the best checkpoint is the lowest valid loss; 100 epochs.

Robustness flags (urnn-robustness branch; each is stored in config.json and in
every checkpoint):

Common stopping rule
  --select-metric {valid_loss, rmse_a}  metric of the best checkpoint and of early
      stopping. rmse_a = mean over the valid events of metrics.py's event RMSE_A
      (eval/metrics.py of phd-workflows, imported; obs and active mask from the PT
      files, as score_predictions.py) on the raw depth in m cropped to 305x326
      (metrics.py clamps at 0).
  --patience N (0 = off), --min-delta-rel r: patience counts epochs since the
      last relative improvement >= r of the selected metric; the best checkpoint
      is always the absolute best value.
  --max-epochs (alias --epochs).
  --pt-manifest: enables valid RMSE_A every epoch (required by rmse_a and by
      --train-subset-every).
  --train-subset-every N: every N epochs, loss and RMSE_A on the 45 D2b train
      events (numpy default_rng(0) draw from the 210 manifest train ids, sorted),
      end-of-epoch weights in eval mode.
  --resume: restart from checkpoint_last.pt (model, optimizer, scheduler, RNG,
      loader generator, early-stopping counters); refused if the stored config
      differs from the new one. Without checkpoint_last.pt it starts from scratch.

Original U-RNN recipe (U1)
  --loss {mse, wmse}: wmse = upstream WMSELoss (20 x MSE on wet cells + MSE on
      dry cells, each a mean over its cells); --wet-threshold-mm (0 = upstream
      target > 0).
  --empty-wet-policy {error, zero}: a window without wet cells makes upstream
      WMSELoss NaN; error (default) stops, zero uses the dry-cell MSE only
      (wet term 0). The windows that used it are counted per epoch.
  --lr-schedule {constant, warmup_cosine}: upstream main.WarmUpCosineAnneal
      (LambdaLR stepped once per epoch, T_max = --max-epochs, --warmup-epochs,
      --lr-min). As upstream, the multiplier is 0 in the first epoch.
  --grad-clip (0 = off): clip_grad_norm_ before every optimizer step.
  --seq-num: SWP windows of seq-num consecutive steps inside the 24 steps;
      hidden states detached and carried between windows, one optimizer step
      per window (upstream process_window with prewarming false, windows in
      time order). 24 = one window = the default behaviour.
  The upstream Focal BCE term is not used: in the published code its input is
  a hard threshold of the predicted depth (no gradient), so dropping it leaves
  the published training unchanged. cls_thred stays 0.0 (mask inactive).

Grid-agnostic head (U2)
  --head-norm {grid_layernorm, groupnorm}: groupnorm builds the head with
      input_height = input_width = None (upstream GroupNorm fallback).
"""

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


REPO_ROOT = Path(__file__).resolve().parents[1]
U_RNN_CODE = Path.home() / "flood/01_repositories/U-RNN/code"
PHD_EVAL = Path.home() / "flood/01_repositories/phd-workflows/eval"

if not U_RNN_CODE.exists():
    raise FileNotFoundError(f"Expected U-RNN code folder not found: {U_RNN_CODE}")

for path in [REPO_ROOT, U_RNN_CODE]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from stockbridge_urnn.dataset import StockbridgeDynamic2DFlood
from src.lib.dataset.Dynamic2DFlood import preprocess_inputs
from src.lib.model.networks.model import ED
from src.lib.model.networks.net_params import get_network_params
from src.lib.utils.general import initialize_states
from src.lib.utils.net_config import get_input_channels, load_net_config


ORIG_H, ORIG_W = 305, 326
PAD_H, PAD_W = 308, 328
DURATION = 25
HISTORICAL_NUMS = 3
TRAIN_SUBSET_SIZE = 45
# metrics.evaluate_event keys also logged per epoch (robustness study; column names in metrics.csv)
EXTRA_SCORE_KEYS = {"csi_0.3": "csi_0p3", "pod_0.05": "pod_0p05", "far_0.05": "far_0p05"}
DEFAULT_PT_MANIFEST = (Path.home() / "flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/"
                       "stockbridge_phase2plus3_300_manifest.csv")
# config keys that may differ between a run and its --resume continuation
RESUME_IGNORED_KEYS = ("resume", "resumed_from_epoch", "result", "interrupt_after_epoch")


class NonFiniteLoss(RuntimeError):
    pass


def parse_steps(text):
    steps = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not steps:
        raise ValueError("At least one timestep is required.")
    for step in steps:
        if step < 1 or step >= DURATION:
            raise ValueError(f"Invalid step {step}; expected 1..24.")
    return steps


def get_git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def grad_norm(parameters):
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return torch.tensor(0.0)
    total = torch.zeros((), device=params[0].device)
    for p in params:
        total = total + p.grad.detach().pow(2).sum()
    return total.sqrt()


def build_model(device, use_checkpoint=True, cls_thred=0.0, head_norm="grid_layernorm", grid=(PAD_H, PAD_W)):
    """U-RNN ED on `grid` (padded H, W).

    head_norm = grid_layernorm: the published head, LayerNorm([C, H, W]) per block
    (a scale and a bias per cell). groupnorm: input_height = input_width = None for
    the head, i.e. the upstream GroupNorm fallback; its parameters do not depend on
    the grid. The ConvGRU cells always take the grid (the deepest decoder stage
    builds its zero input with it), so another grid means another instance loading
    the same state_dict.
    """
    if head_norm not in ("grid_layernorm", "groupnorm"):
        raise ValueError(f"head_norm {head_norm!r}")
    height, width = grid
    net_cfg = load_net_config()
    input_channels = get_input_channels(net_cfg, HISTORICAL_NUMS)

    params = get_network_params(
        use_checkpoint,
        height,
        width,
        input_channels=input_channels,
        net_cfg=net_cfg,
    )

    head_h, head_w = (height, width) if head_norm == "grid_layernorm" else (None, None)
    model = ED(
        clstm_flag=False,
        encoder_params=params[0],
        decoder_params=params[1],
        cls_thred=cls_thred,
        use_checkpoint=use_checkpoint,
        input_height=head_h,
        input_width=head_w,
    ).to(device)

    return model, net_cfg, input_channels


def unpack_event_path(batch_event):
    if isinstance(batch_event, (list, tuple)):
        return str(batch_event[0])
    return str(batch_event)


class WMSEWithPolicy:
    """Upstream WMSELoss with a policy for windows without wet cells.

    error: the upstream loss unchanged (NaN on an empty wet set; the training stops).
    zero:  on an empty wet set the wet term is 0 and the loss is the dry-cell MSE,
           i.e. upstream's own dry term (its cal_mask split, F.mse_loss on the dry cells).
    Windows with wet cells always get the upstream loss itself. `empty_wet` counts the
    windows that used the zero rule since the last reset.
    """

    def __init__(self, wet_threshold_norm, policy):
        from stockbridge_urnn.upstream import make_wmse

        if policy not in ("error", "zero"):
            raise ValueError(f"empty-wet policy {policy!r}")
        self.wmse = make_wmse(wet_threshold_norm)
        self.policy = policy
        self.empty_wet = 0

    def __call__(self, pred, target):
        if self.policy == "zero":
            wet_in, _, dry_in, dry_t = self.wmse.cal_mask(pred, target)
            if wet_in.numel() == 0:
                self.empty_wet += 1
                return F.mse_loss(dry_in, dry_t, reduction=self.wmse.reduction)
        return self.wmse(pred, target)[0]


def make_loss_fn(loss_name, wet_threshold_mm=0.0, flood_max_mm=5000.0, empty_wet_policy="error"):
    """Returns loss(pred_norm, target_norm) -> scalar tensor."""
    if loss_name == "mse":
        if wet_threshold_mm:
            raise ValueError("--wet-threshold-mm only applies to --loss wmse")
        if empty_wet_policy != "error":
            raise ValueError("--empty-wet-policy only applies to --loss wmse")
        return F.mse_loss
    if loss_name == "wmse":
        return WMSEWithPolicy(wet_threshold_mm / flood_max_mm, empty_wet_policy)
    raise ValueError(f"loss {loss_name!r}")


def forward_steps(*, model, net_cfg, inputs, steps, device, rain_max, cumsum_rain_max, states=None):
    """Recurrent forward over `steps` from `states` (zeros when None); returns the
    cropped normalised depth (B, len(steps), 305, 326) and the final states."""
    if states is None:
        states = initialize_states(device, PAD_H, PAD_W, net_cfg=net_cfg)
    enc1, enc2, enc3, dec1, dec2, dec3 = states

    predictions = []

    for t in steps:
        x = preprocess_inputs(
            t,
            inputs,
            device=device,
            nums=HISTORICAL_NUMS,
            rain_max=rain_max,
            cumsum_rain_max=cumsum_rain_max,
        )

        out, enc1, enc2, enc3, dec1, dec2, dec3 = model(
            x,
            enc1,
            enc2,
            enc3,
            dec1,
            dec2,
            dec3,
        )

        out_crop = out[..., :ORIG_H, :ORIG_W]
        predictions.append(out_crop)

    pred = torch.cat(predictions, dim=1)
    return pred, (enc1, enc2, enc3, dec1, dec2, dec3)


def run_one_event(
    *,
    model,
    net_cfg,
    inputs,
    label_mm,
    steps,
    device,
    flood_max_mm,
    rain_max,
    cumsum_rain_max,
    train_mode,
    loss_fn=F.mse_loss,
    states=None,
    return_pred=False,
):
    pred, states = forward_steps(model=model, net_cfg=net_cfg, inputs=inputs, steps=steps, device=device,
                                 rain_max=rain_max, cumsum_rain_max=cumsum_rain_max, states=states)
    target_mm = label_mm[:, steps, :ORIG_H, :ORIG_W].to(device)
    target_norm = target_mm / flood_max_mm

    loss = loss_fn(pred, target_norm)

    if not torch.isfinite(loss):
        raise NonFiniteLoss("Non-finite loss detected.")

    with torch.no_grad():
        pred_min = float(pred.min())
        pred_max = float(pred.max())
        target_min = float(target_norm.min())
        target_max = float(target_norm.max())

    if return_pred:
        return loss, pred_min, pred_max, target_min, target_max, pred, states
    return loss, pred_min, pred_max, target_min, target_max


def make_loader(dataset, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
    )


def split_windows(steps, seq_num):
    if seq_num < 1 or len(steps) % seq_num:
        raise ValueError(f"--seq-num {seq_num} must divide the {len(steps)} steps")
    return [steps[i:i + seq_num] for i in range(0, len(steps), seq_num)]


# ---- PT observations and the metrics.py RMSE_A -----------------------------------------------

class PTScorer:
    """Obs (CityCAT H at T1..T24) and active mask from the PT files, scored with
    phd-workflows eval/metrics.py exactly as score_predictions.py does. Only the
    event ids handed to load() are opened; test rows are refused."""

    def __init__(self, manifest_path):
        if str(PHD_EVAL) not in sys.path:
            sys.path.insert(0, str(PHD_EVAL))
        import metrics as M
        from threshold_sensitivity import active_mask, load_event

        self.M, self._active_mask, self._load_event = M, active_mask, load_event
        self.manifest_path = Path(manifest_path).expanduser()
        with self.manifest_path.open(newline="") as f:
            self.rows = {r["event_id"]: r for r in csv.DictReader(f)}
        self.obs, self.mask, self.opened = {}, None, []

    def ids(self, split):
        assert split in ("train", "valid"), f"split {split!r} is never read"
        return sorted(e for e, r in self.rows.items() if r["split"] == split)

    def load(self, event_ids, split):
        assert split in ("train", "valid"), f"split {split!r} is never read"
        for eid in event_ids:
            if eid in self.obs:
                continue
            row = self.rows[eid]
            assert row["split"] == split, f"{eid} is {row['split']}, not {split}"
            path = self.manifest_path.parent / split / f"{eid}.pt"
            self.opened.append(str(path))
            t, sha_ok = self._load_event(path, row["sha256"])
            if sha_ok is False:
                raise RuntimeError(f"{path}: sha256 differs from the manifest")
            active, _, _ = self._active_mask(t, eid)
            mask = active.reshape(t.shape[:2])
            if self.mask is None:
                self.mask = mask
            elif not np.array_equal(mask, self.mask):
                raise RuntimeError(f"{eid}: active mask differs")
            self.obs[eid] = t[..., 0].numpy().transpose(2, 0, 1)[1:].copy()  # (24, 305, 326) float32

    def event_scores(self, eid, pred_m):
        """pred_m: (24, 305, 326) raw depth in m; metrics.py clamps."""
        res = self.M.evaluate_event(pred_m, self.obs[eid].astype(np.float64), self.mask)
        return res["event"], res["pooled"]

    def pooled(self, pooled_sums):
        return self.M.pooled_scores(pooled_sums)


def evaluate_events(*, model, net_cfg, loader, max_events, steps, device, args, loss_fn, scorer=None):
    """Eval-mode pass (no grad) over the loader: mean loss and, with a scorer,
    mean event RMSE_A / CSI 0.05 (macro) and pooled RMSE_A."""
    model.eval()
    loss_sum, count = 0.0, 0
    pmin, pmax, tmin, tmax = math.inf, -math.inf, math.inf, -math.inf
    ev_rmse, ev_csi, pooled, ids = [], [], [], []
    ev_extra = {k: [] for k in EXTRA_SCORE_KEYS}
    with torch.no_grad():
        for batch in loader:
            if max_events and count >= max_events:
                break
            eid = Path(unpack_event_path(batch[2])).name
            loss, a, b, c, d, pred, _ = run_one_event(
                model=model, net_cfg=net_cfg, inputs=batch[0], label_mm=batch[1], steps=steps, device=device,
                flood_max_mm=args.flood_max_mm, rain_max=args.rain_max, cumsum_rain_max=args.cumsum_rain_max,
                train_mode=False, loss_fn=loss_fn, return_pred=True)
            loss_sum += loss.item()
            count += 1
            ids.append(eid)
            pmin, pmax, tmin, tmax = min(pmin, a), max(pmax, b), min(tmin, c), max(tmax, d)
            if scorer is not None:
                if steps != list(range(1, DURATION)):
                    raise RuntimeError("RMSE_A needs the 24 steps T1..T24")
                # as evaluate_stockbridge_urnn_mse.run_inference_event / export_predictions_urnn.py
                pred_m = ((pred * args.flood_max_mm) / 1000.0).detach().cpu().numpy().astype(np.float32)
                ev, po = scorer.event_scores(eid, pred_m.reshape(24, ORIG_H, ORIG_W))
                ev_rmse.append(ev["rmse_A"])
                ev_csi.append(ev["csi_0.05"])
                for k in EXTRA_SCORE_KEYS:
                    ev_extra[k].append(ev[k])
                pooled.append(po)
    out = {"loss": loss_sum / max(count, 1), "events": count, "ids": ids,
           "pred_min": pmin, "pred_max": pmax, "target_min": tmin, "target_max": tmax,
           "rmse_a": float("nan"), "rmse_a_pooled": float("nan"), "csi_0p05": float("nan"),
           **{EXTRA_SCORE_KEYS[k]: float("nan") for k in EXTRA_SCORE_KEYS}}
    if scorer is not None and count:
        out["rmse_a"] = float(np.mean(ev_rmse))
        out["csi_0p05"] = float(np.nanmean(ev_csi))
        out["rmse_a_pooled"] = scorer.pooled(pooled)["rmse_A"]
        out["per_event_rmse_a"] = dict(zip(ids, ev_rmse))
        for k, name in EXTRA_SCORE_KEYS.items():  # macro means over events with a defined value
            v = np.asarray(ev_extra[k], dtype=np.float64)
            out[name] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out


def d2b_train_subset(train_ids, size=TRAIN_SUBSET_SIZE):
    """The D2b subset of phd-workflows run_dno_raw_inference.py: numpy default_rng(0)
    choice of `size` of the sorted manifest train ids, without replacement, sorted."""
    train_ids = sorted(train_ids)
    rng = np.random.default_rng(0)
    return sorted(rng.choice(train_ids, size=size, replace=False).tolist())


# ---- checkpoint / resume ------------------------------------------------------------------------

def rng_state():
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch_cpu"].cpu())  # map_location may have moved the saved states
    if "torch_cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["torch_cuda"]])


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def write_final_json(path, config, es, stop_reason, epoch, segments, device):
    """final.json (robustness study; its presence means 'done'), same fields as RainMSGNN / DNO-local."""
    wall = sum(s["wall_seconds"] for s in segments)
    peaks = [s["gpu_peak_allocated_mb"] for s in segments if s.get("gpu_peak_allocated_mb") is not None]
    best = es.get("best_scores")
    payload = {
        "model": "URNN", "output_dir": config["output_dir"], "select_metric": config["select_metric"],
        "best_epoch": es["best_epoch"],
        "best_valid_rmse_a": None if best is None else best["rmse_A"],
        "best_valid_scores": best, "best_metric": es["best_metric"], "best_valid_loss": es["best_valid_loss"],
        "stop_reason": {"patience": "patience", "max_epochs": "cap"}[stop_reason], "epochs_run": epoch,
        "max_epochs": config["max_epochs"], "patience": config["patience"], "min_delta_rel": config["min_delta_rel"],
        "wall_seconds": wall, "gpu_hours": wall / 3600.0 if device.type == "cuda" else 0.0,
        "peak_gpu_mem_mb": max(peaks) if peaks else None, "segments": segments,
        "git_commit": get_git_commit(), "git_commits": sorted({s["commit"] for s in segments if s.get("commit")}),
        "valid_event_ids": config["valid_event_ids"], "test_split_used": False, "flags": config,
    }
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False))
    tmp.replace(path)


def config_differences(stored, new):
    keys = (set(stored) | set(new)) - set(RESUME_IGNORED_KEYS)
    return {k: (stored.get(k, "<absent>"), new.get(k, "<absent>")) for k in sorted(keys)
            if stored.get(k, "<absent>") != new.get(k, "<absent>")}


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path.home() / "flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_full_v01",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / "flood/03_outputs/Stockbridge-URNN/comet/full_mse_v01",
    )
    parser.add_argument("--max-epochs", "--epochs", dest="max_epochs", type=int, default=100)
    parser.add_argument("--steps", type=str, default=",".join(str(i) for i in range(1, 25)))
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1884)
    parser.add_argument("--flood-max-mm", type=float, default=5000.0)
    parser.add_argument("--rain-max", type=float, default=60.0)
    parser.add_argument("--cumsum-rain-max", type=float, default=250.0)
    parser.add_argument("--max-train-events", type=int, default=0, help="0 means use full train split.")
    parser.add_argument("--max-valid-events", type=int, default=0, help="0 means use full valid split.")
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    # common stopping rule
    parser.add_argument("--select-metric", choices=["valid_loss", "rmse_a"], default="valid_loss")
    parser.add_argument("--patience", type=int, default=0, help="0 = no early stopping")
    parser.add_argument("--min-delta-rel", type=float, default=0.0)
    parser.add_argument("--pt-manifest", type=Path, default=None,
                        help=f"enables valid RMSE_A every epoch (e.g. {DEFAULT_PT_MANIFEST})")
    parser.add_argument("--train-subset-every", type=int, default=0,
                        help="every N epochs, loss and RMSE_A on the 45 D2b train events (0 = off)")
    parser.add_argument("--allow-partial-train-subset", action="store_true",
                        help="tests only: keep the D2b ids present in the U-RNN train list")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--patience-after-schedule", action="store_true",
                        help="robustness rule for finite schedules: patience counts only once the lr schedule has "
                             "ended (constant: from epoch 1; warmup_cosine, length --max-epochs: never, so the run "
                             "goes to the cap); the best checkpoint is still the best epoch seen")
    parser.add_argument("--interrupt-after-epoch", type=int, default=0,
                        help="tests only: leave after this epoch as a time-out would (resumable)")
    # original recipe (U1)
    parser.add_argument("--loss", choices=["mse", "wmse"], default="mse")
    parser.add_argument("--wet-threshold-mm", type=float, default=0.0)
    parser.add_argument("--empty-wet-policy", choices=["error", "zero"], default="error",
                        help="wmse windows without wet cells: error (upstream NaN, stop) or zero "
                             "(wet term 0, loss = dry-cell MSE)")
    parser.add_argument("--lr-schedule", choices=["constant", "warmup_cosine"], default="constant")
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--seq-num", type=int, default=None,
                        help="steps per SWP window (default: all --steps in one window, i.e. 24)")
    # grid-agnostic head (U2)
    parser.add_argument("--head-norm", choices=["grid_layernorm", "groupnorm"], default="grid_layernorm")
    return parser


def main(argv=None):
    t_script0 = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args(argv)

    steps = parse_steps(args.steps)
    if args.seq_num is None:
        args.seq_num = len(steps)
    windows = split_windows(steps, args.seq_num)
    use_checkpoint = not args.no_checkpoint
    if args.select_metric == "rmse_a" and args.pt_manifest is None:
        parser.error("--select-metric rmse_a needs --pt-manifest")
    if args.train_subset_every and args.pt_manifest is None:
        parser.error("--train-subset-every needs --pt-manifest")
    if args.patience < 0 or args.min_delta_rel < 0:
        parser.error("--patience and --min-delta-rel must be >= 0")
    if args.lr_schedule == "warmup_cosine" and args.lr_min > args.lr:
        parser.error("--lr-min must be <= --lr")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
        torch.cuda.reset_peak_memory_stats(device)
    else:
        print("WARNING: CUDA is not available. This should normally run in a GPU Slurm job.")

    args.output_dir = args.output_dir.expanduser()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = StockbridgeDynamic2DFlood(
        data_root=str(args.data_root.expanduser()),
        split="train",
        duration=DURATION,
    )
    valid_dataset = StockbridgeDynamic2DFlood(
        data_root=str(args.data_root.expanduser()),
        split="valid",
        duration=DURATION,
    )

    train_loader = make_loader(
        train_dataset,
        shuffle=not args.no_shuffle,
        seed=args.seed,
    )
    valid_loader = make_loader(
        valid_dataset,
        shuffle=False,
        seed=args.seed,
    )

    model, net_cfg, input_channels = build_model(
        device=device,
        use_checkpoint=use_checkpoint,
        cls_thred=0.0,
        head_norm=args.head_norm,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = None
    upstream_sha = {}
    if args.lr_schedule == "warmup_cosine":
        from stockbridge_urnn.upstream import extract_main_functions

        funcs, upstream_sha = extract_main_functions(["WarmUpCosineAnneal"])
        scheduler = funcs["WarmUpCosineAnneal"](optimizer, args.warmup_epochs, args.max_epochs, args.lr, args.lr_min)

    try:
        loss_fn = make_loss_fn(args.loss, args.wet_threshold_mm, args.flood_max_mm, args.empty_wet_policy)
    except ValueError as exc:
        parser.error(str(exc))

    # PT obs for RMSE_A (valid every epoch; D2b train subset every N epochs)
    scorer, valid_ids_used, subset_ids, subset_loader = None, [], [], None
    valid_names = [Path(str(n)).name for n in valid_dataset.event_names]
    train_names = [Path(str(n)).name for n in train_dataset.event_names]
    if args.pt_manifest is not None:
        scorer = PTScorer(args.pt_manifest)
        man_valid, man_train = set(scorer.ids("valid")), set(scorer.ids("train"))
        valid_ids_used = valid_names[:args.max_valid_events] if args.max_valid_events else valid_names
        bad = [e for e in valid_ids_used if e not in man_valid]
        if bad:
            sys.exit(f"U-RNN valid events not in the manifest valid split: {bad[:5]}")
        if not args.max_valid_events and set(valid_names) != man_valid:
            sys.exit("U-RNN valid list differs from the manifest valid events")
        if set(train_names) - man_train:
            sys.exit("U-RNN train events not in the manifest train split")
        scorer.load(valid_ids_used, "valid")
        if args.train_subset_every:
            subset_ids = d2b_train_subset(scorer.ids("train"))
            missing = [e for e in subset_ids if e not in train_names]
            if missing and not args.allow_partial_train_subset:
                sys.exit(f"{len(missing)} D2b train-subset events missing in the U-RNN train list, e.g. {missing[:3]}")
            subset_ids = [e for e in subset_ids if e in train_names]
            scorer.load(subset_ids, "train")
            idx = [train_names.index(e) for e in subset_ids]
            subset_loader = DataLoader(Subset(train_dataset, idx), batch_size=1, shuffle=False, num_workers=0)
        assert not any("/test/" in p for p in scorer.opened)

    model_params = sum(p.numel() for p in model.parameters())
    grid_tied_params = sum(p.numel() for m in model.modules() if isinstance(m, torch.nn.LayerNorm)
                           for p in m.parameters())

    config = {
        "script": "train_stockbridge_urnn_mse.py",
        "git_commit": get_git_commit(),
        "data_root": str(args.data_root.expanduser()),
        "output_dir": str(args.output_dir),
        "epochs": args.max_epochs,
        "steps": steps,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "flood_max_mm": args.flood_max_mm,
        "rain_max": args.rain_max,
        "cumsum_rain_max": args.cumsum_rain_max,
        "train_events_available": len(train_dataset),
        "valid_events_available": len(valid_dataset),
        "max_train_events": args.max_train_events,
        "max_valid_events": args.max_valid_events,
        "shuffle_train": not args.no_shuffle,
        "orig_shape": [ORIG_H, ORIG_W],
        "padded_shape": [PAD_H, PAD_W],
        "duration": DURATION,
        "historical_nums": HISTORICAL_NUMS,
        "input_channels": input_channels,
        "model_parameters": model_params,
        "use_checkpoint": use_checkpoint,
        "loss": "MSE on normalised flood depth" if args.loss == "mse" else
                f"upstream WMSELoss on normalised flood depth (x20 wet, wet = target > {args.wet_threshold_mm:g} mm)",
        "note": "Formal baseline MSE training; not wet-weighted and not final evaluation." if args.loss == "mse"
                else "Robustness run (urnn-robustness branch).",
        # robustness flags (defaults reproduce the lines above)
        "max_epochs": args.max_epochs,
        "select_metric": args.select_metric,
        "patience": args.patience,
        "min_delta_rel": args.min_delta_rel,
        "pt_manifest": str(args.pt_manifest.expanduser()) if args.pt_manifest else None,
        "train_subset_every": args.train_subset_every,
        "train_subset_ids": subset_ids,
        "allow_partial_train_subset": args.allow_partial_train_subset,
        "loss_name": args.loss,
        "wet_threshold_mm": args.wet_threshold_mm,
        "empty_wet_policy": args.empty_wet_policy,
        "lr_schedule": args.lr_schedule,
        "warmup_epochs": args.warmup_epochs,
        "lr_min": args.lr_min,
        "grad_clip": args.grad_clip,
        "seq_num": args.seq_num,
        "swp_windows": len(windows),
        "head_norm": args.head_norm,
        "grid_tied_parameters": grid_tied_params,
        "cls_thred": 0.0,
        "focal_bce": "not used (no gradient in the published code)",
        "upstream_function_sha256": upstream_sha,
        "valid_event_ids": valid_ids_used or valid_names,
        "resume": args.resume,
        "interrupt_after_epoch": args.interrupt_after_epoch,
        "patience_after_schedule": args.patience_after_schedule,
    }

    # ---- resume -------------------------------------------------------------------------------
    start_epoch = 1
    segments = []  # one entry per process (start, each resume): wall time, GPU peak, commit
    es = {"best_metric": math.inf, "best_epoch": None, "best_valid_loss": math.inf,
          "patience_ref": math.inf, "since_improvement": 0}
    last_path = args.output_dir / "checkpoint_last.pt"
    metrics_path = args.output_dir / "metrics.csv"
    if args.resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location=device)
        if "early_stopping" not in ckpt:
            sys.exit(f"{last_path} has no resume state (written before the robustness flags)")
        ckpt["config"].setdefault("patience_after_schedule", False)  # checkpoints written before the flag
        diff = config_differences(ckpt["config"], config)
        if diff:
            sys.exit(f"--resume refused: the stored config differs: {json.dumps(diff, default=str)}")
        if ckpt.get("stopped"):
            sys.exit(f"--resume refused: the run already stopped ({ckpt['stopped']})")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        es = ckpt["early_stopping"]
        segments = list(ckpt.get("segments", []))
        set_rng_state(ckpt["rng_state"])
        if train_loader.generator is not None:
            train_loader.generator.set_state(ckpt["train_loader_generator"].cpu())
        start_epoch = ckpt["epoch"] + 1
        config["resumed_from_epoch"] = ckpt["epoch"]
        # drop metric rows written after the checkpoint
        with metrics_path.open(newline="") as f:
            kept = [r for r in csv.DictReader(f) if int(r["epoch"]) <= ckpt["epoch"]]
        print(f"Resuming from {last_path} at epoch {start_epoch} ({len(kept)} metric rows kept)")
    elif args.resume:
        print(f"--resume: no {last_path}, starting from scratch")

    stored_config = {k: v for k, v in config.items() if k not in ("resumed_from_epoch",)}
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    if scorer is not None:
        (args.output_dir / "opened_pt_files.json").write_text(json.dumps(scorer.opened, indent=2))

    print("Output dir:", args.output_dir)
    print("Git commit:", config["git_commit"])
    print("Train events available:", len(train_dataset))
    print("Valid events available:", len(valid_dataset))
    print("Max train events:", args.max_train_events or "full")
    print("Max valid events:", args.max_valid_events or "full")
    print("Model parameters:", model_params, f"(grid-tied LayerNorm affine: {grid_tied_params})")
    print("Input channels:", input_channels)
    print("Steps:", steps, f"| SWP windows: {len(windows)} x {args.seq_num}")
    print("Epochs:", args.max_epochs)
    print("Learning rate:", args.lr, f"| schedule {args.lr_schedule}")
    print("Weight decay:", args.weight_decay)
    print("Use checkpoint:", use_checkpoint)
    print(f"Loss: {args.loss} | grad clip {args.grad_clip} | head {args.head_norm}")
    print(f"Select: {args.select_metric} | patience {args.patience} | min delta rel {args.min_delta_rel}")

    fieldnames = [
        "epoch", "train_loss", "valid_loss", "train_events", "valid_events", "mean_grad_norm", "epoch_time_s",
        "train_pred_min", "train_pred_max", "valid_pred_min", "valid_pred_max", "target_min", "target_max",
        "gpu_peak_allocated_mb", "gpu_peak_reserved_mb", "best_valid_loss", "best_epoch",
        # robustness columns
        "lr", "valid_rmse_a", "valid_rmse_a_pooled", "valid_csi_0p05", "train_subset_loss",
        "train_subset_rmse_a", "train_subset_events", "select_metric", "best_metric",
        "epochs_since_improvement", "optimizer_steps", "valid_time_s", "train_subset_time_s", "stop",
        "empty_wet_windows_train", "empty_wet_windows_valid",
        "valid_csi_0p3", "valid_pod_0p05", "valid_far_0p05",
    ]

    stop_reason = None
    epoch = start_epoch - 1
    seg_gpu_peak = None
    # last epoch of the lr schedule: 0 for constant, --max-epochs for warmup_cosine (T_max = --max-epochs)
    schedule_epochs = 0 if args.lr_schedule == "constant" else args.max_epochs

    def count_patience(ep):
        return not args.patience_after_schedule or ep > schedule_epochs

    def segment_info(last_epoch):
        return {"wall_seconds": time.perf_counter() - t_script0, "gpu_peak_allocated_mb": seg_gpu_peak,
                "commit": config["git_commit"], "first_epoch": start_epoch, "last_epoch": last_epoch,
                "host": __import__("platform").node()}
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        if start_epoch > 1:
            for r in kept:
                writer.writerow({k: r.get(k, "") for k in fieldnames})

        for epoch in range(start_epoch, args.max_epochs + 1):
            epoch_start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            lr_now = optimizer.param_groups[0]["lr"]

            model.train()

            if hasattr(loss_fn, "empty_wet"):
                loss_fn.empty_wet = 0
            train_loss_sum = 0.0
            train_count = 0
            grad_norm_sum = 0.0
            n_steps = 0
            train_pred_min = math.inf
            train_pred_max = -math.inf
            target_min_seen = math.inf
            target_max_seen = -math.inf

            for batch_idx, batch in enumerate(train_loader, start=1):
                if args.max_train_events and train_count >= args.max_train_events:
                    break

                inputs = batch[0]
                label_mm = batch[1]

                states = None
                event_loss = 0.0
                for window in windows:
                    optimizer.zero_grad(set_to_none=True)

                    try:
                        loss, pred_min, pred_max, target_min, target_max, _, states = run_one_event(
                            model=model,
                            net_cfg=net_cfg,
                            inputs=inputs,
                            label_mm=label_mm,
                            steps=window,
                            device=device,
                            flood_max_mm=args.flood_max_mm,
                            rain_max=args.rain_max,
                            cumsum_rain_max=args.cumsum_rain_max,
                            train_mode=True,
                            loss_fn=loss_fn,
                            states=states,
                            return_pred=True,
                        )
                    except NonFiniteLoss as exc:
                        raise RuntimeError(f"epoch {epoch}, event {Path(unpack_event_path(batch[2])).name}, "
                                           f"steps T{window[0]}-T{window[-1]}: {exc} (with --loss wmse, a window "
                                           "without wet or without dry cells makes upstream WMSELoss NaN)") from exc

                    loss.backward()
                    gnorm = grad_norm(model.parameters())
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                    states = tuple(s.detach() for s in states)

                    event_loss += loss.item()
                    grad_norm_sum += gnorm.item()
                    n_steps += 1

                    train_pred_min = min(train_pred_min, pred_min)
                    train_pred_max = max(train_pred_max, pred_max)
                    target_min_seen = min(target_min_seen, target_min)
                    target_max_seen = max(target_max_seen, target_max)

                train_loss_sum += event_loss / len(windows)
                train_count += 1

            train_loss = train_loss_sum / max(train_count, 1)
            mean_grad = grad_norm_sum / max(n_steps, 1)

            empty_wet_train = getattr(loss_fn, "empty_wet", 0)
            if hasattr(loss_fn, "empty_wet"):
                loss_fn.empty_wet = 0
            t_valid = time.perf_counter()
            val = evaluate_events(model=model, net_cfg=net_cfg, loader=valid_loader, max_events=args.max_valid_events,
                                  steps=steps, device=device, args=args, loss_fn=loss_fn, scorer=scorer)
            valid_time = time.perf_counter() - t_valid
            empty_wet_valid = getattr(loss_fn, "empty_wet", 0)
            valid_loss = val["loss"]
            valid_count = val["events"]
            valid_pred_min, valid_pred_max = val["pred_min"], val["pred_max"]
            target_min_seen = min(target_min_seen, val["target_min"])
            target_max_seen = max(target_max_seen, val["target_max"])

            sub, sub_time = None, 0.0
            if subset_loader is not None and epoch % args.train_subset_every == 0:
                t_sub = time.perf_counter()
                sub = evaluate_events(model=model, net_cfg=net_cfg, loader=subset_loader, max_events=0, steps=steps,
                                      device=device, args=args, loss_fn=loss_fn, scorer=scorer)
                sub_time = time.perf_counter() - t_sub

            # learning-rate schedule (upstream steps it once per epoch, after training)
            if scheduler is not None:
                scheduler.step()

            epoch_time = time.perf_counter() - epoch_start

            metric = valid_loss if args.select_metric == "valid_loss" else val["rmse_a"]
            if not math.isfinite(metric):
                raise RuntimeError(f"selected metric {args.select_metric} is not finite: {metric}")
            es["best_valid_loss"] = min(es["best_valid_loss"], valid_loss)
            if metric < es["best_metric"]:
                es["best_metric"] = metric
                es["best_epoch"] = epoch
                es["best_scores"] = {"rmse_A": val["rmse_a"], "rmse_A_pooled": val["rmse_a_pooled"],
                                     "csi_0.05": val["csi_0p05"], "csi_0.3": val["csi_0p3"],
                                     "pod_0.05": val["pod_0p05"], "far_0.05": val["far_0p05"],
                                     "valid_loss": valid_loss}
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_loss,
                        "valid_loss": valid_loss,
                        "valid_rmse_a": val["rmse_a"],
                        "select_metric": args.select_metric,
                        "config": stored_config,
                    },
                    args.output_dir / "checkpoint_best.pt",
                )
            if metric < es["patience_ref"] * (1.0 - args.min_delta_rel):
                es["patience_ref"] = metric
                es["since_improvement"] = 0
            elif count_patience(epoch):
                es["since_improvement"] += 1

            if args.patience and es["since_improvement"] >= args.patience:
                stop_reason = "patience"
            elif epoch == args.max_epochs:
                stop_reason = "max_epochs"

            gpu_peak_alloc = 0.0
            gpu_peak_reserved = 0.0
            if device.type == "cuda":
                gpu_peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**2
                gpu_peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**2
                seg_gpu_peak = max(seg_gpu_peak or 0.0, gpu_peak_alloc)

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "train_events": train_count,
                "valid_events": valid_count,
                "mean_grad_norm": mean_grad,
                "epoch_time_s": epoch_time,
                "train_pred_min": train_pred_min,
                "train_pred_max": train_pred_max,
                "valid_pred_min": valid_pred_min,
                "valid_pred_max": valid_pred_max,
                "target_min": target_min_seen,
                "target_max": target_max_seen,
                "gpu_peak_allocated_mb": gpu_peak_alloc,
                "gpu_peak_reserved_mb": gpu_peak_reserved,
                "best_valid_loss": es["best_valid_loss"],
                "best_epoch": es["best_epoch"],
                "lr": lr_now,
                "valid_rmse_a": val["rmse_a"],
                "valid_rmse_a_pooled": val["rmse_a_pooled"],
                "valid_csi_0p05": val["csi_0p05"],
                "valid_csi_0p3": val["csi_0p3"],
                "valid_pod_0p05": val["pod_0p05"],
                "valid_far_0p05": val["far_0p05"],
                "train_subset_loss": "" if sub is None else sub["loss"],
                "train_subset_rmse_a": "" if sub is None else sub["rmse_a"],
                "train_subset_events": "" if sub is None else sub["events"],
                "select_metric": metric,
                "best_metric": es["best_metric"],
                "epochs_since_improvement": es["since_improvement"],
                "optimizer_steps": n_steps,
                "empty_wet_windows_train": empty_wet_train,
                "empty_wet_windows_valid": empty_wet_valid,
                "valid_time_s": valid_time,
                "train_subset_time_s": sub_time,
                "stop": stop_reason or "",
            }
            writer.writerow(row)
            f.flush()

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    "valid_rmse_a": val["rmse_a"],
                    "config": stored_config,
                    "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
                    "early_stopping": es,
                    "rng_state": rng_state(),
                    "train_loader_generator": None if train_loader.generator is None
                    else train_loader.generator.get_state(),
                    "stopped": stop_reason,
                    "segments": segments + [segment_info(epoch)],
                },
                last_path,
            )

            sub_txt = "" if sub is None else f"subset_loss={sub['loss']:.8f} subset_rmse_a={sub['rmse_a']:.5f} "
            print(
                f"epoch={epoch:04d} "
                f"train_loss={train_loss:.8f} "
                f"valid_loss={valid_loss:.8f} "
                f"valid_rmse_a={val['rmse_a']:.5f} "
                f"{sub_txt}"
                f"lr={lr_now:.3e} "
                f"best_{args.select_metric}={es['best_metric']:.8g} "
                f"best_epoch={es['best_epoch']} "
                f"since_improvement={es['since_improvement']} "
                f"train_events={train_count} "
                f"valid_events={valid_count} "
                f"grad_norm={mean_grad:.6f} "
                f"empty_wet_windows={empty_wet_train}/{empty_wet_valid} "
                f"time={epoch_time:.2f}s "
                f"(valid {valid_time:.1f}s) "
                f"train_pred=[{train_pred_min:.5f},{train_pred_max:.5f}] "
                f"valid_pred=[{valid_pred_min:.5f},{valid_pred_max:.5f}] "
                f"target=[{target_min_seen:.5f},{target_max_seen:.5f}] "
                f"gpu_peak_mb={gpu_peak_alloc:.1f}",
                flush=True,
            )
            if stop_reason:
                break
            if args.interrupt_after_epoch and epoch >= args.interrupt_after_epoch:
                stop_reason = "interrupted (test)"
                print(f"--interrupt-after-epoch {args.interrupt_after_epoch}: leaving as a time-out would")
                break

    config["result"] = {
        "stop_reason": stop_reason,
        "best_epoch": es["best_epoch"],
        "best_metric": es["best_metric"],
        "select_metric": args.select_metric,
        "best_valid_loss": es["best_valid_loss"],
        "epochs_run": epoch,
    }
    with open(args.output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    if stop_reason in ("patience", "max_epochs"):
        write_final_json(args.output_dir / "final.json", config, es, stop_reason, epoch,
                         segments + [segment_info(epoch)], device)

    print()
    print("Formal Stockbridge U-RNN training complete")
    print(f"stop_reason={stop_reason}")
    print(f"best_{args.select_metric}={es['best_metric']:.8g}")
    print(f"best_valid_loss={es['best_valid_loss']:.8f}")
    print(f"best_epoch={es['best_epoch']}")
    print("metrics:", metrics_path)
    print("checkpoint_last:", last_path)
    print("checkpoint_best:", args.output_dir / "checkpoint_best.pt")

    if device.type == "cuda":
        print(f"gpu_peak_allocated_mb={torch.cuda.max_memory_allocated(device) / 1024**2:.3f}")
        print(f"gpu_peak_reserved_mb={torch.cuda.max_memory_reserved(device) / 1024**2:.3f}")
    return config


if __name__ == "__main__":
    main()
