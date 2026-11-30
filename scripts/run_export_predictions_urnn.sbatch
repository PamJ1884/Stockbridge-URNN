#!/bin/bash
#SBATCH --job-name=urnn_export_valid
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

# U-RNN (Stockbridge, 300 events, seed 1884) on the 45 valid events:
#   1. its own evaluator, scripts/evaluate_stockbridge_urnn_mse.py --split valid
#      -> $OWN_EVAL (aggregate_metrics.json, per_event_metrics.csv: raw and clamped metrics);
#   2. scripts/export_predictions_urnn.py -> $PRED_ROOT/URNN/$RUN_ID/valid/<event_id>.npy
#      + meta.json + export_report.json, with checks (a) active cells = evaluator
#      prediction, (b) the evaluator's valid metrics of step 1 reproduced from the
#      prediction (tolerance $TOLERANCE), (c) T1..T24 alignment with the PT obs.
# Only valid events are read (asserted). The job fails if a check fails.
#
# PYTHON (required): the command that runs the U-RNN training/evaluation code on
# Comet, e.g. PYTHON="apptainer exec --nv $HOME/ResearchPam_HPC/containers/<urnn>.sif python"
# or PYTHON=$HOME/<env>/bin/python. "module load apptainer/1.4.1" is run when it uses apptainer.
#
# Launch (from the repository root, branch eval-export):
#   PYTHON="..." sbatch scripts/run_export_predictions_urnn.sbatch

set -euo pipefail

: "${PYTHON:?set PYTHON to the python command of the U-RNN environment (see the header)}"
REPO_DIR="${REPO_DIR:-$HOME/flood/01_repositories/Stockbridge-URNN}"
CHECKPOINT="${CHECKPOINT:-$HOME/flood/03_outputs/Stockbridge-URNN/comet/full_mse_phase2plus3_300_v01/checkpoint_best.pt}"
DATA_ROOT="${DATA_ROOT:-$HOME/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01}"
PT_MANIFEST="${PT_MANIFEST:-$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv}"
PRED_ROOT="${PRED_ROOT:-$HOME/flood/03_outputs/comparisons/eval_protocol/predictions}"
RUN_ID="${RUN_ID:-seed1884_full_mse_100epochs}"
OWN_EVAL="${OWN_EVAL:-$HOME/flood/03_outputs/comparisons/eval_protocol/valid_seed1884_v01/urnn_own_valid_eval}"
TOLERANCE="${TOLERANCE:-1e-5}"

cd "$REPO_DIR"
read -ra PY <<< "$PYTHON"
if [[ "${PY[0]}" == apptainer ]]; then
    module load apptainer/1.4.1
fi

echo "===== U-RNN valid export ====="
echo "Date: $(date) | Host: $(hostname) | Job: ${SLURM_JOB_ID:-none}"
echo "Git branch: $(git rev-parse --abbrev-ref HEAD) | commit: $(git rev-parse HEAD)"
git status --short --untracked-files=no
echo "U-RNN code: $(git -C "$HOME/flood/01_repositories/U-RNN" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "Python: $PYTHON"
echo "Checkpoint: $CHECKPOINT"
echo "Data root: $DATA_ROOT"
echo "PT manifest: $PT_MANIFEST"
echo "Own evaluation: $OWN_EVAL"
echo "Predictions: $PRED_ROOT/URNN/$RUN_ID/valid"

if [ ! -f scripts/export_predictions_urnn.py ]; then
    echo "ERROR: $REPO_DIR has no scripts/export_predictions_urnn.py (check out eval-export)" >&2
    exit 1
fi
for f in "$CHECKPOINT" "$DATA_ROOT/stockbridge_valid.txt" "$PT_MANIFEST"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f not found" >&2
        exit 1
    fi
done
if [ -e "$OWN_EVAL" ] && [ -n "$(ls -A "$OWN_EVAL" 2>/dev/null)" ]; then
    echo "ERROR: $OWN_EVAL is not empty. Refusing to overwrite." >&2
    exit 1
fi
nvidia-smi || true

echo "===== 1/2 U-RNN evaluator on valid ====="
"${PY[@]}" scripts/evaluate_stockbridge_urnn_mse.py \
    --data-root "$DATA_ROOT" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$OWN_EVAL" \
    --split valid

echo "===== 2/2 export to the common format ====="
"${PY[@]}" scripts/export_predictions_urnn.py \
    --checkpoint "$CHECKPOINT" \
    --data-root "$DATA_ROOT" \
    --pt-manifest "$PT_MANIFEST" \
    --predictions-root "$PRED_ROOT" \
    --run-id "$RUN_ID" \
    --own-eval-dir "$OWN_EVAL" \
    --tolerance "$TOLERANCE" \
    "$@"

echo "===== Done: $(date) ====="
ls -la "$PRED_ROOT/URNN/$RUN_ID/valid" | head
