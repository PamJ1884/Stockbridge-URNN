#!/bin/bash
#SBATCH --job-name=urnn_robust_u1
#SBATCH --account=comet_smhfs
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=48:00:00   # TO CONFIRM after the probe (job 2573940: ~357 s/epoch for U0 without RMSE_A)
#SBATCH --output=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.out
#SBATCH --error=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.err

# Stockbridge U-RNN robustness run U1 (branch urnn-robustness), seed 1884, 210 train / 45 valid,
# data urnn/stockbridge_urnn_phase2plus3_300_v01, HISTORICAL_NUMS 3, normalisers 5000 / 60 / 250, cls_thred 0.0.
# U1 = original U-RNN recipe: upstream WMSE (x20 wet), lr 1e-2 warm-up 10 + cosine to 1e-4 (T_max = max epochs), grad clip 1.0, SWP seq-num 8 (3 windows, states carried).
# Common stopping rule (proposed 5 Dec, pending Manuel): best checkpoint and early stopping on the mean
# valid RMSE_A (metrics.py), patience 30, min-delta-rel $MIN_DELTA_REL (TO CONFIRM, proposal 0.005), max 300
# epochs; the 45 D2b train events are scored every 10 epochs.
# --resume: a timed-out job is resubmitted with the same command and continues from checkpoint_last.pt.
# Modelled on run_export_predictions_urnn.sbatch; compare with ~/ResearchPam_HPC/jobs/
# stockbridge_urnn_300_full_mse_100epochs_v01.sbatch (container, module, checks) before submitting.
#   sbatch scripts/stockbridge_urnn_robustness_u1_v01.sbatch

set -euo pipefail
# TO CONFIRM after A0d: wet threshold (mm) of the WMSE, and how windows without a wet cell are handled
# (R202 and R214 are dry over T1-T8 at h > 0: upstream WMSELoss is NaN there and the run stops with a
# clear error). Required on purpose:   WET_THRESHOLD_MM=<mm> sbatch scripts/...u1_v01.sbatch
: "${WET_THRESHOLD_MM:?set WET_THRESHOLD_MM (TO CONFIRM after A0d; 0 = upstream target > 0)}"

PYTHON="${PYTHON:-apptainer exec --nv $HOME/ResearchPam_HPC/containers/stockbridge_urnn_pytorch_2.1.2_cu121_v01.sif python}"
REPO_DIR="${REPO_DIR:-$HOME/flood/01_repositories/Stockbridge-URNN}"
PHD_EVAL="$HOME/flood/01_repositories/phd-workflows/eval"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01"
PT_MANIFEST="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv"
OUTPUT_DIR="$HOME/flood/03_outputs/Stockbridge-URNN/comet/robustness_u1_v01"
MIN_DELTA_REL="${MIN_DELTA_REL:-0.005}"   # TO CONFIRM
FLAGS=(--loss wmse --wet-threshold-mm "$WET_THRESHOLD_MM" --lr 1e-2 --lr-schedule warmup_cosine --warmup-epochs 10 --lr-min 1e-4 --grad-clip 1.0 --seq-num 8 --head-norm grid_layernorm)

cd "$REPO_DIR"
read -ra PY <<< "$PYTHON"
if [[ "${PY[0]}" == apptainer ]]; then
    module load apptainer/1.4.1
fi

echo "===== U-RNN robustness U1 ====="
echo "Date: $(date) | Host: $(hostname) | Job: ${SLURM_JOB_ID:-none}"
echo "Git branch: $(git rev-parse --abbrev-ref HEAD) | commit: $(git rev-parse HEAD)"
git status --short --untracked-files=no
echo "U-RNN code: $(git -C "$HOME/flood/01_repositories/U-RNN" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "phd-workflows: $(git -C "$PHD_EVAL/.." rev-parse --abbrev-ref HEAD 2>/dev/null) $(git -C "$PHD_EVAL/.." rev-parse HEAD 2>/dev/null)"
echo "Python: $PYTHON"
echo "Output: $OUTPUT_DIR"
echo "Flags: ${FLAGS[*]} | min-delta-rel $MIN_DELTA_REL"

if [ "$(git rev-parse --abbrev-ref HEAD)" != urnn-robustness ]; then
    echo "ERROR: check out the urnn-robustness branch" >&2; exit 1
fi
for f in "$DATA_ROOT/stockbridge_train.txt" "$DATA_ROOT/stockbridge_valid.txt" "$PT_MANIFEST" \
         "$PHD_EVAL/metrics.py" "$PHD_EVAL/threshold_sensitivity.py"; do
    if [ ! -f "$f" ]; then echo "ERROR: $f not found" >&2; exit 1; fi
done
n_train=$(grep -c . "$DATA_ROOT/stockbridge_train.txt"); n_valid=$(grep -c . "$DATA_ROOT/stockbridge_valid.txt")
if [ "$n_train" -ne 210 ] || [ "$n_valid" -ne 45 ]; then
    echo "ERROR: expected 210 train / 45 valid events, found $n_train / $n_valid" >&2; exit 1
fi
if [ -e "$OUTPUT_DIR" ] && [ -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null)" ] && [ ! -f "$OUTPUT_DIR/checkpoint_last.pt" ]; then
    echo "ERROR: $OUTPUT_DIR is not empty and has no checkpoint_last.pt. Refusing to overwrite." >&2; exit 1
fi
if [ -f "$OUTPUT_DIR/checkpoint_last.pt" ]; then
    echo "Resuming from $OUTPUT_DIR/checkpoint_last.pt"
fi
nvidia-smi || true

"${PY[@]}" scripts/train_stockbridge_urnn_mse.py \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --seed 1884 \
    --flood-max-mm 5000 --rain-max 60 --cumsum-rain-max 250 \
    --max-epochs 300 \
    --select-metric rmse_a --patience 30 --min-delta-rel "$MIN_DELTA_REL" \
    --pt-manifest "$PT_MANIFEST" --train-subset-every 10 \
    --resume \
    "${FLAGS[@]}"

echo "===== Done: $(date) ====="
