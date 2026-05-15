#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"

PHASE="${1:?usage: run_paper_phase_scheduler.sh <stage1|stage2>}"

case "$PHASE" in
  stage1)
    FOLDERS_FILE="scripts/queues/paper_stage1_folders.txt"
    TASK_MEMORY_MB=5000
    MAX_BATCH_SIZE=8
    ;;
  stage2)
    FOLDERS_FILE="scripts/queues/paper_stage2_folders.txt"
    TASK_MEMORY_MB=4000
    MAX_BATCH_SIZE=10
    ;;
  *)
    echo "[ERROR] unknown phase: $PHASE" >&2
    exit 1
    ;;
esac

cd "$PROJECT_ROOT"

SMGSR_PROJECT_ROOT="$PROJECT_ROOT" \
SMGSR_PYTHON_BIN="$PYTHON_BIN" \
SMGSR_FOLDERS_FILE="$FOLDERS_FILE" \
SMGSR_TASK_MEMORY_MB="$TASK_MEMORY_MB" \
SMGSR_GPU_CAPACITY_MB=$((20 * 1024)) \
SMGSR_POLL_SECONDS=20 \
SMGSR_MAX_BATCH_SIZE="$MAX_BATCH_SIZE" \
SMGSR_POST_BATCH_GRACE_SECONDS=20 \
SMGSR_AUTO_CONFIRM=true \
"$PYTHON_BIN" scripts/gpu_screen_scheduler.py
