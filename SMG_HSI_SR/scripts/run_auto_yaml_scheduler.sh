#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"

QUEUE_FILE="${1:?usage: run_auto_yaml_scheduler.sh <queue-file> [task-memory-mb] [max-batch-size] [poll-seconds] [post-batch-grace-seconds]}"
TASK_MEMORY_MB="${2:-4000}"
MAX_BATCH_SIZE="${3:-2}"
POLL_SECONDS="${4:-20}"
POST_BATCH_GRACE_SECONDS="${5:-20}"

cd "$PROJECT_ROOT"

SMGSR_PROJECT_ROOT="$PROJECT_ROOT" \
SMGSR_PYTHON_BIN="$PYTHON_BIN" \
SMGSR_INPUTS_FILE="$QUEUE_FILE" \
SMGSR_TASK_MEMORY_MB="$TASK_MEMORY_MB" \
SMGSR_GPU_CAPACITY_MB=$((20 * 1024)) \
SMGSR_POLL_SECONDS="$POLL_SECONDS" \
SMGSR_MAX_BATCH_SIZE="$MAX_BATCH_SIZE" \
SMGSR_POST_BATCH_GRACE_SECONDS="$POST_BATCH_GRACE_SECONDS" \
SMGSR_AUTO_CONFIRM=true \
"$PYTHON_BIN" scripts/gpu_screen_scheduler.py
