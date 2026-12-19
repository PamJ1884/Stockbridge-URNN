#!/bin/bash
# Run-level tests of the robustness-infra additions (final.json, extra scores) on top of urnn-robustness.
# Locally (CPU, the phase 2 U-RNN dataset) or inside tests/run_robustness_infra_tests.sbatch (Comet).
#   PY=python DATA_ROOT=... PT_MANIFEST=... OUT=... bash tests/run_robustness_infra_tests.sh [defaults] [resume] [smoke]
# defaults: BASE (default 49c7e95, urnn-robustness before this change) vs this tree, default flags, 2 epochs,
#           2 train / 2 valid: metrics.csv (columns of the base) and checkpoints identical (tests/compare_runs.py).
# resume:   common stopping rule, 4 epochs vs 2 (--interrupt-after-epoch 2) + 2 (--resume), 2 train / 2 valid.
# smoke:    U1 (WMSE, warm-up cosine, clip 1.0, 8-step windows), common stopping rule, 3 epochs, 5 train /
#           2 valid, --patience-after-schedule, under phd-workflows robustness/open_log_run.py; final.json must exist.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
read -ra PYA <<< "${PY:-python}"
: "${DATA_ROOT:?}" "${PT_MANIFEST:?}" "${OUT:?}"
BASE="${BASE:-49c7e95}"
PHD="${PHD:-$HOME/flood/01_repositories/phd-workflows}"
mkdir -p "$OUT"
T="$REPO/scripts/train_stockbridge_urnn_mse.py"
COMMON=(--data-root "$DATA_ROOT" --seed 1884 --flood-max-mm 5000 --rain-max 60 --cumsum-rain-max 250)
STOP=(--select-metric rmse_a --patience 30 --min-delta-rel 0.005 --pt-manifest "$PT_MANIFEST")
U1=(--loss wmse --wet-threshold-mm 0 --empty-wet-policy zero --lr 1e-2 --lr-schedule warmup_cosine --warmup-epochs 10
    --lr-min 1e-4 --grad-clip 1.0 --seq-num 8 --head-norm grid_layernorm)

t_defaults() {
    local d="$OUT/defaults"; rm -rf "$d"; mkdir -p "$d/base_code"
    git -C "$REPO" archive "$BASE" | tar -x -C "$d/base_code"
    local a=("${COMMON[@]}" --max-epochs 2 --max-train-events 2 --max-valid-events 2)
    "${PYA[@]}" "$d/base_code/scripts/train_stockbridge_urnn_mse.py" "${a[@]}" --output-dir "$d/base" > "$d/base.log" 2>&1
    "${PYA[@]}" "$T" "${a[@]}" --output-dir "$d/new" > "$d/new.log" 2>&1
    "${PYA[@]}" "$REPO/tests/compare_runs.py" "$d/base" "$d/new" | tee "$d/compare.txt"
}

t_resume() {
    local d="$OUT/resume"; rm -rf "$d"; mkdir -p "$d"
    local a=("${COMMON[@]}" "${STOP[@]}" --max-epochs 4 --max-train-events 2 --max-valid-events 2)
    "${PYA[@]}" "$T" "${a[@]}" --output-dir "$d/full4" > "$d/full4.log" 2>&1
    "${PYA[@]}" "$T" "${a[@]}" --output-dir "$d/split" --interrupt-after-epoch 2 > "$d/split_a.log" 2>&1
    "${PYA[@]}" "$T" "${a[@]}" --output-dir "$d/split" --resume > "$d/split_b.log" 2>&1
    "${PYA[@]}" "$REPO/tests/compare_runs.py" "$d/full4" "$d/split" | tee "$d/compare.txt"
    "${PYA[@]}" -c "import json;a=json.load(open('$d/full4/final.json'));b=json.load(open('$d/split/final.json'));
print('final.json full4:', {k:a[k] for k in ('best_epoch','best_valid_rmse_a','stop_reason','epochs_run')});
print('final.json split:', {k:b[k] for k in ('best_epoch','best_valid_rmse_a','stop_reason','epochs_run')}, 'segments', len(b['segments']))"
}

t_smoke() {
    local d="$OUT/smoke_U1"; rm -rf "$d" "$OUT/smoke_U1_opened.txt"*
    "${PYA[@]}" "$PHD/robustness/open_log_run.py" --log "$OUT/smoke_U1_opened.txt" --pt-manifest "$PT_MANIFEST" -- \
        "$T" "${COMMON[@]}" "${STOP[@]}" "${U1[@]}" --patience-after-schedule --max-epochs 3 --max-train-events 5 --max-valid-events 2 \
        --output-dir "$d" > "$OUT/smoke_U1.log" 2>&1
    cat "$OUT/smoke_U1_opened.txt.check.json"
    "${PYA[@]}" -c "import json,csv;f=json.load(open('$d/final.json'));
print({k:f[k] for k in ('best_epoch','best_valid_rmse_a','stop_reason','epochs_run','gpu_hours')});
[print(r['epoch'], r['train_loss'], r['valid_loss'], r['valid_rmse_a'], r['lr']) for r in csv.DictReader(open('$d/metrics.csv'))]"
}

for t in "${@:-defaults resume smoke}"; do
    for x in $t; do echo "===== $x ====="; "t_$x"; done
done
