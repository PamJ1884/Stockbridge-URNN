# Stockbridge U-RNN

Independent repository for adapting and testing U-RNN on the Stockbridge CityCAT dataset.

This repository keeps the U-RNN Stockbridge workflow separate from the DNO/TL-DNO UrbanFloodCast work.

## Purpose

Compare U-RNN against the existing Stockbridge DNO baseline using the same dataset, split, forecast horizon, and evaluation metrics.

## Baseline comparison target

- Dataset: 100 CityCAT simulations
- Split: 70 train / 15 validation / 15 test
- Original tensor shape: [305, 326, 25, 5]
- Channels: H, Vx, Vy, rainfall, DEM
- Forecast: T0 input, T1-T24 output
- Evaluation: NSE, correlation, CSI, RMSE, MAE

## Current technical findings

- Original U-RNN can run on the Ubuntu desktop GPU.
- Raw Stockbridge grid 305x326 fails because of encoder-decoder size mismatch.
- Padding to 308x328 and cropping back to 305x326 works.
- Converted Stockbridge mini dataset loads through Dynamic2DFlood.
- preprocess_inputs produces tensors of shape (1, 1, 9, 308, 328).
- Real-data forward pass works.
- One-step training/update smoke test works.
- Multi-step full-resolution local training exceeded RTX 3050 6 GB memory.

## External dependency

This repo assumes the original U-RNN repository is available at:

~/flood/01_repositories/U-RNN

The original U-RNN source code is kept separate and mostly unmodified.

## Robustness flags (branch `urnn-robustness`)

`scripts/train_stockbridge_urnn_mse.py` gained flags for the U-RNN robustness
runs (U0, U1, U2). Every flag is written to `config.json` and to every
checkpoint. Without any new flag the script trains exactly as before (checked
on CPU: same losses and same weights, bit for bit, as the previous version);
old checkpoints load and evaluate unchanged.

| Flag | Default (= previous behaviour) | Meaning |
| --- | --- | --- |
| `--select-metric {valid_loss, rmse_a}` | `valid_loss` | metric of the best checkpoint and of early stopping; `rmse_a` = mean over the valid events of the event RMSE_A of `phd-workflows/eval/metrics.py` (imported), obs and active mask from the PT files, prediction in m cropped to 305x326 (clamped by metrics.py), as `score_predictions.py` |
| `--patience N`, `--min-delta-rel r` | 0 (off), 0 | stop after N epochs without a relative improvement >= r; the best checkpoint is always the absolute best value |
| `--max-epochs` (alias `--epochs`) | 100 | epoch cap |
| `--pt-manifest` | none | enables valid RMSE_A every epoch (needed by `rmse_a`) |
| `--train-subset-every N` | 0 (off) | loss and RMSE_A on the 45 D2b train events (numpy `default_rng(0)` draw of the 210 train ids, as `dno_diagnostics_v01`) with the end-of-epoch weights in eval mode |
| `--resume` | off | continue from `checkpoint_last.pt` (model, optimizer, scheduler, RNG, loader generator, early-stopping counters); refused if the stored config differs; starts from scratch when there is no `checkpoint_last.pt` |
| `--loss {mse, wmse}`, `--wet-threshold-mm` | `mse`, 0 | `wmse` = upstream `WMSELoss`: 20 x MSE over the wet cells + MSE over the dry cells (each a mean over its cells), wet = target > threshold (0 = upstream `target > 0`) |
| `--empty-wet-policy {error, zero}` | `error` | a WMSE window without wet cells: `error` = upstream NaN, the run stops naming the event and window; `zero` = wet term 0, loss = dry-cell MSE (upstream's own dry term). Windows that used it are counted per epoch (`empty_wet_windows_train/valid` in `metrics.csv`) |
| `--lr-schedule {constant, warmup_cosine}`, `--warmup-epochs`, `--lr-min` | `constant`, 10, 1e-4 | upstream `WarmUpCosineAnneal` stepped once per epoch, `T_max = --max-epochs` |
| `--grad-clip` | 0 (off) | `clip_grad_norm_` before each optimizer step |
| `--seq-num` | all steps (24) | SWP windows inside the 24 steps; hidden states detached and carried between windows, one optimizer step per window (upstream `process_window` with `prewarming: false`, windows in time order) |
| `--patience-after-schedule` | off | robustness rule for finite LR schedules: patience counts only once the LR schedule has ended (`constant`: from epoch 1; `warmup_cosine`, length `--max-epochs`: never, so the run goes to the cap). The best checkpoint is still the lowest value over all epochs |
| `--head-norm {grid_layernorm, groupnorm}` | `grid_layernorm` | `groupnorm` = head built with `input_height = input_width = None` (upstream GroupNorm fallback): 420,306 parameters instead of 16,583,986, no per-cell parameter |

`final.json` (robustness study, written when a run ends by patience or cap; its presence
means "done" for `scripts/run_robustness_urnn.sbatch`): best epoch, best valid RMSE_A and
the CSI 0.05 / CSI 0.30 / POD 0.05 / FAR 0.05 of that epoch, stop reason (`patience`,
`cap`), epochs run, wall time and GPU hours summed over the resumed segments, peak GPU
memory, git commits, every flag. `metrics.csv` also logs `valid_csi_0p3`,
`valid_pod_0p05`, `valid_far_0p05` (macro means of metrics.py event values).

Robustness study job: `scripts/run_robustness_urnn.sbatch <design CSV>` (phd-workflows
`robustness/design.py`; one row per array task; skips runs with `final.json`, resumes runs
with `checkpoint_last.pt`; `DRY_RUN=1 TASK_ID=<i>` prints the decision and the command).
Tests: `tests/run_robustness_infra_tests.sbatch` (Comet).

Notes:

- **Focal BCE omitted.** The published loss is `WMSE + 0.1 * FocalBCE`, but in the
  upstream code the "class" fed to the Focal BCE is `torch.where(depth >= thr, 1, 0)`
  (int64, no gradient; `process_window` passes its default threshold 0). The
  classification branch (`head.cls_convs`, `head.cls_preds`) receives exactly zero
  gradient (checked: 8/8 tensors). Dropping the term therefore reproduces the
  published training. `cls_thred` stays 0.0 in every run, so the untrained branch
  never masks depth.
- **Cosine and early stopping (rule of 15 Dec 2026).** `T_max` is the epoch cap (300). As
  upstream, the multiplier is 0 in the first epoch (LR 0), peaks in epoch `warmup + 1`
  and the floor is reached only after `T_max`. LR used in each epoch (U1: lr 1e-2,
  warm-up 10, floor 1e-4, from the upstream function itself): epoch 100 7.87e-3,
  epoch 200 2.78e-3, epoch 300 1.003e-4. Patience alone could stop U1 long before the
  floor, so the robustness runs pass `--patience-after-schedule`: for U1 patience never
  counts and the run goes to the 300 cap (stop reason `cap`); U0 / U2 (constant LR) keep
  patience 30 from epoch 1.
- **Empty wet set (decided 10 Dec).** Upstream `WMSELoss` is NaN when a window has no
  wet cell. With `--seq-num 8`, R202 and R214 (train) are dry over T1–T8 at h > 0.
  U1 uses `--empty-wet-policy zero`: in those windows the wet term is 0 and the loss is
  the dry-cell MSE. A window without dry cells does not occur on Stockbridge (the
  inactive cells are always 0) and still stops the run.
- **Wet threshold (decided 10 Dec).** U1 keeps upstream's `target > 0` (0 mm). On the
  whole 305x326 raster, which is what the loss sees, the train dry:wet split at h > 0 is
  82:18, as in upstream's ~80:20 calibration (55 % of the active cells are wet).
- **Deviation from upstream: windows in time order.** Upstream samples a random window
  start and shuffles the windows (`wind_random: true`) while carrying the hidden states
  between them (`prewarming: false`), so a later window's final state can become the
  initial state of an earlier window. Here the 24 steps are cut into consecutive windows
  taken in time order, so the carried state is the model's own state at the start of
  each window. The first warm-up epoch keeps LR = 0, as upstream.
- **U2 is not the published model** ("U-RNN-GN"). Its parameters do not depend on the
  grid. The ConvGRU cells still take the grid when they are built (the deepest
  decoder stage makes its zero input with it), so another grid means a new
  instance that loads the same `state_dict` (tested on 128x160).
- Upstream functions that live in `code/main.py` (`WarmUpCosineAnneal`) are taken
  verbatim from its source (`stockbridge_urnn/upstream.py`, sha256 of the function
  source recorded in `config.json`), because importing `main.py` needs wandb and
  GitPython.

Checks: `scripts/check_urnn_review.py` (gradient, parameter split, wet fractions),
`tests/test_urnn_robustness.py` (WMSE, scheduler, D2b ids, U2 forward),
`scripts/check_urnn_robustness_compat.py` + `scripts/run_urnn_robustness_compat.sbatch`
(stored valid loss, RMSE_A against `score_predictions.py`, export against the existing
export), `scripts/run_urnn_robustness_probe.sbatch` (timing and memory),
`scripts/stockbridge_urnn_robustness_u{0,1,2}_v01.sbatch` (training runs).
`tests/cpu_shim_run.py` runs the model on CPU for tests (the upstream decoder calls
`.cuda()`).
