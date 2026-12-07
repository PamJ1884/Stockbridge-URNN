#!/bin/bash
#SBATCH --job-name=urnn_robust_compat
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

# Backward-compatibility tests of the urnn-robustness branch on the published U-RNN 300 run
# (full_mse_phase2plus3_300_v01, epoch 100), 45 VALID events only:
#   1. score_predictions.py (phd-workflows) on the existing export -> $OUT/score_existing
#   2. export_predictions_urnn.py of this branch (default flags) -> $OUT/predictions/URNN/compat_defaults/valid
#   3. check_urnn_robustness_compat.py: stored valid loss reproduced (1e-10), per-epoch RMSE_A code ==
#      score_predictions.py, new export vs existing export bit for bit -> $OUT/compat_report.json
# Nothing is written under 03_outputs. Launch from the repository root (branch urnn-robustness):
#   sbatch scripts/run_urnn_robustness_compat.sbatch

set -euo pipefail

PYTHON="${PYTHON:-apptainer exec --nv --bind /nobackup $HOME/ResearchPam_HPC/containers/stockbridge_urnn_pytorch_2.1.2_cu121_v01.sif python}"
REPO_DIR="${REPO_DIR:-$HOME/flood/01_repositories/Stockbridge-URNN}"
PHD_EVAL="$HOME/flood/01_repositories/phd-workflows/eval"
CHECKPOINT="$HOME/flood/03_outputs/Stockbridge-URNN/comet/full_mse_phase2plus3_300_v01/checkpoint_best.pt"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01"
PT_MANIFEST="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv"
EXISTING="$HOME/flood/03_outputs/comparisons/eval_protocol/predictions/URNN/seed1884_full_mse_100epochs/valid"
OUT="${OUT:-/nobackup/proj/comet_smhfs/c4063745/urnn_robustness_probe/compat_${SLURM_JOB_ID:-local}}"

cd "$REPO_DIR"
read -ra PY <<< "$PYTHON"
if [[ "${PY[0]}" == apptainer ]]; then
    module load apptainer/1.4.1
fi

echo "===== U-RNN robustness: backward compatibility ====="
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
for f in "$CHECKPOINT" "$DATA_ROOT/stockbridge_valid.txt" "$PT_MANIFEST" "$EXISTING/meta.json" \
         "$PHD_EVAL/metrics.py" "$PHD_EVAL/threshold_sensitivity.py" "$PHD_EVAL/score_predictions.py"; do
    if [ ! -f "$f" ]; then echo "ERROR: $f not found" >&2; exit 1; fi
done
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
    echo "ERROR: $OUT is not empty. Refusing to overwrite." >&2; exit 1
fi
mkdir -p "$OUT"
nvidia-smi || true

echo "===== 1/3 score_predictions.py on the existing export ====="
"${PY[@]}" "$PHD_EVAL/score_predictions.py" --manifest "$PT_MANIFEST" --split valid \
    --pred URNN="$EXISTING" --out "$OUT/score_existing"

echo "===== 2/3 export with this branch (default flags) ====="
"${PY[@]}" scripts/export_predictions_urnn.py --checkpoint "$CHECKPOINT" --data-root "$DATA_ROOT" \
    --pt-manifest "$PT_MANIFEST" --predictions-root "$OUT/predictions" --run-id compat_defaults

echo "===== 3/3 compatibility checks ====="
"${PY[@]}" scripts/check_urnn_robustness_compat.py --checkpoint "$CHECKPOINT" --data-root "$DATA_ROOT" \
    --pt-manifest "$PT_MANIFEST" --existing-export "$EXISTING" \
    --new-export "$OUT/predictions/URNN/compat_defaults/valid" \
    --score-summary "$OUT/score_existing/summary.json" --out "$OUT/compat_report.json"

echo "===== Done: $(date) ====="
