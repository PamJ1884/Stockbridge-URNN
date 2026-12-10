#!/bin/bash
#SBATCH --job-name=urnn_robust_probe
#SBATCH --account=comet_smhfs
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.out
#SBATCH --error=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.err

# Timing and memory probe of the three robustness recipes (U0, U1, U2), one after the other:
# 10 train events (dataset order, --no-shuffle), 2 valid events, 2 epochs, valid RMSE_A every epoch
# and the 45-event D2b train subset at epoch 2 (to time it). Prints seconds per epoch, the share
# spent on valid RMSE_A and on the subset, peak GPU memory, and a projection to 210 train / 45 valid.
# --no-shuffle: the same 10 train events for the three recipes.
# Results to /nobackup (not 03_outputs). Launch from the repository root (branch urnn-robustness):
#   sbatch scripts/run_urnn_robustness_probe.sbatch

set -euo pipefail

PYTHON="${PYTHON:-apptainer exec --nv --bind /nobackup $HOME/ResearchPam_HPC/containers/stockbridge_urnn_pytorch_2.1.2_cu121_v01.sif python}"
REPO_DIR="${REPO_DIR:-$HOME/flood/01_repositories/Stockbridge-URNN}"
PHD_EVAL="$HOME/flood/01_repositories/phd-workflows/eval"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01"
PT_MANIFEST="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv"
OUT="${OUT:-/nobackup/proj/comet_smhfs/c4063745/urnn_robustness_probe/probe_${SLURM_JOB_ID:-local}}"

cd "$REPO_DIR"
read -ra PY <<< "$PYTHON"
if [[ "${PY[0]}" == apptainer ]]; then
    module load apptainer/1.4.1
fi

echo "===== U-RNN robustness: timing / memory probe ====="
echo "Date: $(date) | Host: $(hostname) | Job: ${SLURM_JOB_ID:-none}"
echo "Git branch: $(git rev-parse --abbrev-ref HEAD) | commit: $(git rev-parse HEAD)"
git status --short --untracked-files=no
echo "U-RNN code: $(git -C "$HOME/flood/01_repositories/U-RNN" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "phd-workflows: $(git -C "$PHD_EVAL/.." rev-parse --abbrev-ref HEAD 2>/dev/null) $(git -C "$PHD_EVAL/.." rev-parse HEAD 2>/dev/null)"
echo "Python: $PYTHON"
echo "Output: $OUT"

if [ "$(git rev-parse --abbrev-ref HEAD)" != urnn-robustness ]; then
    echo "ERROR: check out the urnn-robustness branch" >&2; exit 1
fi
for f in "$DATA_ROOT/stockbridge_train.txt" "$DATA_ROOT/stockbridge_valid.txt" "$PT_MANIFEST" \
         "$PHD_EVAL/metrics.py" "$PHD_EVAL/threshold_sensitivity.py"; do
    if [ ! -f "$f" ]; then echo "ERROR: $f not found" >&2; exit 1; fi
done
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
    echo "ERROR: $OUT is not empty. Refusing to overwrite." >&2; exit 1
fi
mkdir -p "$OUT"
nvidia-smi || true

COMMON=(--data-root "$DATA_ROOT" --seed 1884 --max-epochs 2 --max-train-events 10 --max-valid-events 2 --no-shuffle
        --flood-max-mm 5000 --rain-max 60 --cumsum-rain-max 250
        --select-metric rmse_a --patience 30 --min-delta-rel 0.005 --pt-manifest "$PT_MANIFEST"
        --train-subset-every 2)
U1_FLAGS=(--loss wmse --wet-threshold-mm 0 --empty-wet-policy zero --lr 1e-2 --lr-schedule warmup_cosine --warmup-epochs 10 --lr-min 1e-4 --grad-clip 1.0 --seq-num 8)

for RUN in u0 u1 u2; do
    case $RUN in
        u0) FLAGS=(--lr 1e-4) ;;
        u1) FLAGS=("${U1_FLAGS[@]}") ;;
        u2) FLAGS=(--lr 1e-4 --head-norm groupnorm) ;;
    esac
    echo "===== $RUN: ${FLAGS[*]} ====="
    "${PY[@]}" scripts/train_stockbridge_urnn_mse.py --output-dir "$OUT/$RUN" "${COMMON[@]}" "${FLAGS[@]}"
done

echo "===== Summary ====="
"${PY[@]}" - "$OUT" <<'EOF'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
print(f"{'run':4s} {'ep':>3s} {'epoch_s':>8s} {'valid_s':>8s} {'subset_s':>8s} {'train_s/ev':>10s} {'valid_s/ev':>10s} "
      f"{'rmse_a':>8s} {'peak_alloc_MiB':>14s} {'peak_res_MiB':>12s} {'proj_epoch_s':>12s} {'params':>9s}")
for run in ("u0", "u1", "u2"):
    rows = list(csv.DictReader((out / run / "metrics.csv").open()))
    cfg = json.loads((out / run / "config.json").read_text())
    for r in rows:
        ep, vt, st = float(r["epoch_time_s"]), float(r["valid_time_s"]), float(r["train_subset_time_s"] or 0)
        tr_ev = (ep - vt - st) / int(r["train_events"])
        va_ev = vt / int(r["valid_events"])
        proj = tr_ev * 210 + va_ev * 45 + (st / 10 if st else 0.0)  # subset every 10 epochs
        print(f"{run:4s} {r['epoch']:>3s} {ep:8.1f} {vt:8.1f} {st:8.1f} {tr_ev:10.2f} {va_ev:10.2f} "
              f"{float(r['valid_rmse_a']):8.5f} {float(r['gpu_peak_allocated_mb']):14.0f} "
              f"{float(r['gpu_peak_reserved_mb']):12.0f} {proj:12.0f} {cfg['model_parameters']:9d}")
print("proj_epoch_s = train s/event x 210 + valid s/event x 45 + (45-event subset time) / 10;"
      " epoch 1 includes CUDA warm-up, use epoch 2.")
EOF

echo "===== Done: $(date) ====="
