#!/bin/bash
#SBATCH --job-name=rob_urnn
#SBATCH --account=comet_smhfs
#SBATCH --partition=gpu-s_free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=FILL_ME
#SBATCH --output=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%A_%a.out
#SBATCH --error=/mnt/nfs/home/c4063745/ResearchPam_HPC/logs/%x_%A_%a.err
# Robustness study (Stockbridge), U-RNN: one row of a design CSV of phd-workflows robustness/design.py per array task.
#   sbatch --array=0-2%1 scripts/run_robustness_urnn.sbatch \
#       $HOME/flood/01_repositories/phd-workflows/robustness/designs/runs_urnn_phaseA.csv
#   DRY_RUN=1 TASK_ID=1 bash scripts/run_robustness_urnn.sbatch <csv>   # prints the decision and the command only
# Fixed: data urnn/stockbridge_urnn_phase2plus3_300_v01 (210 train / 45 valid; test never read; every opened file
# logged by robustness/open_log_run.py, exit 3 on a test path), HISTORICAL_NUMS 3, normalisers 5000 / 60 / 250,
# cls_thred 0, the 45 D2b train events scored every 10 epochs.
# Varied per row (U0 current recipe, U1 original recipe, U2 = U0 + GroupNorm head): --loss --wet-threshold-mm
# --empty-wet-policy --lr --lr-schedule --warmup-epochs --lr-min --grad-clip --seq-num --head-norm; seed from the row.
# Stopping rule (14-15 Dec 2026): best checkpoint = lowest valid RMSE_A seen; patience 30 / min-delta-rel 0.005,
# counted only once the lr schedule has ended (--patience-after-schedule): U0 / U2 (constant lr) from epoch 1,
# U1 (warm-up cosine, length --max-epochs) never, so U1 runs to the 300 cap; cap 300.
# Output: $OUT_ROOT/<phase>/<run_id>/ (final.json present -> skipped; checkpoint_last.pt present -> --resume).
# Time: ~358 s/epoch (L40S, ~7 GB) + RMSE_A scoring -> ~30 h for 300 epochs; limit 3 days.
set -euo pipefail
CSV="${1:?usage: sbatch --array=0-2%1 run_robustness_urnn.sbatch <runs_urnn_phaseX.csv>}"
TASK="${SLURM_ARRAY_TASK_ID:-${TASK_ID:?set SLURM_ARRAY_TASK_ID (sbatch --array) or TASK_ID}}"
PHD="${PHD:-$HOME/flood/01_repositories/phd-workflows}"
# shellcheck source=/dev/null
source "$PHD/robustness/sbatch_common.sh"
SIF="$HOME/ResearchPam_HPC/containers/stockbridge_urnn_pytorch_2.1.2_cu121_v01.sif"
REPO_DIR="${REPO_DIR:-$HOME/flood/01_repositories/Stockbridge-URNN}"
DATA_ROOT="$HOME/flood/02_data/CityCAT_Winchester/urnn/stockbridge_urnn_phase2plus3_300_v01"
PT_MANIFEST="$HOME/flood/02_data/CityCAT_Winchester/pt/stockbridge_phase2plus3_300_v01/stockbridge_phase2plus3_300_manifest.csv"
OUT_ROOT="${OUT_ROOT:-$HOME/flood/03_outputs/Stockbridge-URNN/comet/robustness_v01}"

rob_read_row "$CSV" "$TASK" "loss wet-threshold-mm empty-wet-policy lr lr-schedule warmup-epochs lr-min grad-clip seq-num head-norm"
[[ "$ROB_MODEL" == URNN ]] || { echo "ERROR: row model $ROB_MODEL, expected URNN" >&2; exit 1; }
RUN_DIR="$OUT_ROOT/$ROB_PHASE/$ROB_RUN_ID"
OPEN_LOG="$OUT_ROOT/$ROB_PHASE/opened_files/${ROB_RUN_ID}_${SLURM_JOB_ID:-dryrun}.txt"
rob_decide "$RUN_DIR"
RESUME=(); [[ "$ROB_MODE" == resume ]] && RESUME=(--resume)
CMD=(apptainer exec --nv "$SIF" python "$PHD/robustness/open_log_run.py" --log "$OPEN_LOG" --pt-manifest "$PT_MANIFEST" --
     scripts/train_stockbridge_urnn_mse.py
     --data-root "$DATA_ROOT" --output-dir "$RUN_DIR" --seed "$ROB_SEED"
     --flood-max-mm 5000 --rain-max 60 --cumsum-rain-max 250 --max-epochs 300
     --select-metric rmse_a --patience 30 --min-delta-rel 0.005 --patience-after-schedule
     --pt-manifest "$PT_MANIFEST" --train-subset-every 10
     "${ROB_VARIED[@]}" "${ROB_EXTRA[@]}" "${RESUME[@]}")

echo "===== Robustness U-RNN | task $TASK | $ROB_RUN_ID ($ROB_CONFIG_ID, seed $ROB_SEED) | $(date) ====="
echo "CSV: $CSV"
rob_print_mode "$RUN_DIR"
[[ "$ROB_MODE" == done ]] && exit 0
echo "Command: ${CMD[*]}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN=1: not run"; exit 0; fi

module load apptainer/1.4.1
for f in "$SIF" "$DATA_ROOT/stockbridge_train.txt" "$DATA_ROOT/stockbridge_valid.txt" "$PT_MANIFEST" \
         "$PHD/eval/metrics.py" "$PHD/robustness/open_log_run.py"; do
    [[ -f "$f" ]] || { echo "ERROR: $f not found" >&2; exit 1; }
done
n_train=$(grep -c . "$DATA_ROOT/stockbridge_train.txt"); n_valid=$(grep -c . "$DATA_ROOT/stockbridge_valid.txt")
[[ "$n_train" -eq 210 && "$n_valid" -eq 45 ]] || { echo "ERROR: expected 210 / 45 events, found $n_train / $n_valid" >&2; exit 1; }
cd "$REPO_DIR"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[[ "$BRANCH" == urnn-robustness ]] || { echo "ERROR: branch is $BRANCH, expected urnn-robustness" >&2; exit 1; }
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "ERROR: tracked files modified in $REPO_DIR" >&2; git status --short --untracked-files=no >&2; exit 1
fi
echo "Host: $(hostname) | job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}_${SLURM_ARRAY_TASK_ID:-}"
echo "Git: $BRANCH $(git rev-parse HEAD) | U-RNN code: $(git -C "$HOME/flood/01_repositories/U-RNN" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "phd-workflows: $(git -C "$PHD" rev-parse --abbrev-ref HEAD) $(git -C "$PHD" rev-parse HEAD)"
nvidia-smi
[[ "$ROB_MODE" == incomplete ]] && rob_move_incomplete "$RUN_DIR"
mkdir -p "$(dirname "$OPEN_LOG")"
"${CMD[@]}"
[[ -f "$RUN_DIR/final.json" ]] && echo "final.json written" || echo "No final.json (interrupted?): resubmit to resume"
