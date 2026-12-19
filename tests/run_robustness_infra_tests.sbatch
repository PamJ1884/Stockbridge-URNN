#!/bin/bash
#SBATCH --job-name=urnn_robust_tests
#SBATCH --account=comet_smhfs
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.out
#SBATCH --error=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%j.err
# Phase A tests of the U-RNN robustness additions (branch urnn-robustness), one GPU, VALID events only
# (plus train events for training). Results in $OUT/<step>/, summary in $OUT/SUMMARY.txt.
#   compat   : scripts/run_urnn_robustness_compat.sbatch (run with bash): full_mse_phase2plus3_300_v01
#              checkpoint_best.pt reproduces its stored valid loss; per-epoch RMSE_A == score_predictions.py
#              on the existing export seed1884_full_mse_100epochs; new export == existing export
#   defaults : base 49c7e95 vs this branch, default flags, 2 epochs, 2 train / 2 valid
#   resume   : common stopping rule, 4 epochs vs 2 + 2 (--resume)
#   smoke    : U1 + --patience-after-schedule, 3 epochs, 5 train / 2 valid, opened-files log, final.json
# Needs on Comet: Stockbridge-URNN on urnn-robustness, phd-workflows on robustness-study.
#   sbatch tests/run_robustness_infra_tests.sbatch [compat] [defaults] [resume] [smoke]
set -euo pipefail
REPO_DIR="$HOME/flood/01_repositories/Stockbridge-URNN"
PHD="$HOME/flood/01_repositories/phd-workflows"
SIF="$HOME/ResearchPam_HPC/containers/stockbridge_urnn_pytorch_2.1.2_cu121_v01.sif"
export DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01"
export PT_MANIFEST="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv"
OUT_ROOT="$HOME/flood/03_experiments/robustness_tests/urnn/${SLURM_JOB_ID:-local}"
export PHD PY="apptainer exec --nv $SIF python"
STEPS=("${@:-compat defaults resume smoke}")

cd "$REPO_DIR"
module load apptainer/1.4.1
echo "===== U-RNN robustness tests | $(date) | $(hostname) | job ${SLURM_JOB_ID:-none} ====="
echo "Stockbridge-URNN: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse HEAD)"; git status --short --untracked-files=no
echo "phd-workflows: $(git -C "$PHD" rev-parse --abbrev-ref HEAD) $(git -C "$PHD" rev-parse HEAD)"
echo "U-RNN code: $(git -C "$HOME/flood/01_repositories/U-RNN" rev-parse HEAD 2>/dev/null || echo unknown)"
[ "$(git rev-parse --abbrev-ref HEAD)" = urnn-robustness ] || { echo "ERROR: check out urnn-robustness" >&2; exit 1; }
for f in "$SIF" "$DATA_ROOT/stockbridge_train.txt" "$PT_MANIFEST" "$PHD/eval/metrics.py" "$PHD/robustness/open_log_run.py"; do
    [ -f "$f" ] || { echo "ERROR: $f not found" >&2; exit 1; }
done
if [ -e "$OUT_ROOT" ] && [ -n "$(ls -A "$OUT_ROOT" 2>/dev/null)" ]; then echo "ERROR: $OUT_ROOT is not empty" >&2; exit 1; fi
mkdir -p "$OUT_ROOT"
nvidia-smi || true
{
  for s in ${STEPS[*]}; do
    if [ "$s" = compat ]; then
        echo "===== compat ====="
        OUT="$OUT_ROOT/compat" PYTHON="$PY" bash scripts/run_urnn_robustness_compat.sbatch
        cat "$OUT_ROOT/compat/compat_report.json"
    else
        OUT="$OUT_ROOT" bash tests/run_robustness_infra_tests.sh "$s"
    fi
  done
} 2>&1 | tee "$OUT_ROOT/SUMMARY.txt"
echo "===== Done: $(date) ====="
