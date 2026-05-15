#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"
LOG_DIR="$PROJECT_ROOT/screen_logs"
QUEUE_FILE="scripts/queues/paper_stage2_remaining_ablation_folders.txt"

mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

RUN_LOG="$LOG_DIR/paper-remaining-ablations.log"
COMPARE_LOG="$LOG_DIR/paper-remaining-ablations-compare.log"

: > "$RUN_LOG"
: > "$COMPARE_LOG"

echo "[$(date '+%F %T')] launch remaining paper ablation scheduler" | tee -a "$RUN_LOG"
SMGSR_PROJECT_ROOT="$PROJECT_ROOT" \
SMGSR_PYTHON_BIN="$PYTHON_BIN" \
SMGSR_FOLDERS_FILE="$QUEUE_FILE" \
SMGSR_TASK_MEMORY_MB=4000 \
SMGSR_GPU_CAPACITY_MB=$((20 * 1024)) \
SMGSR_POLL_SECONDS=20 \
SMGSR_MAX_BATCH_SIZE=10 \
SMGSR_POST_BATCH_GRACE_SECONDS=20 \
SMGSR_AUTO_CONFIRM=true \
"$PYTHON_BIN" scripts/gpu_screen_scheduler.py >> "$RUN_LOG" 2>&1

echo "[$(date '+%F %T')] waiting for remaining ablation screens to finish" | tee -a "$RUN_LOG"
POLL_SECONDS=120 ./scripts/wait_for_screen_patterns.sh 'stage2_post_cross_confidence_d|stage2_post_cross_confidence_f' >> "$RUN_LOG" 2>&1

echo "[$(date '+%F %T')] run remaining ablation comparisons" | tee -a "$COMPARE_LOG"
./scripts/run_paper_remaining_ablation_comparisons.sh >> "$COMPARE_LOG" 2>&1

echo "[$(date '+%F %T')] remaining paper ablations completed" | tee -a "$COMPARE_LOG"
