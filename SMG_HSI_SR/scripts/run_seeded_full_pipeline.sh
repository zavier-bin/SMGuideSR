#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"

mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

GPU0_LOG="$LOG_DIR/seeded-pipeline-gpu0.log"
GPU1_LOG="$LOG_DIR/seeded-pipeline-gpu1.log"
COMPARE_LOG="$LOG_DIR/seeded-compare.log"

: > "$GPU0_LOG"
: > "$GPU1_LOG"
: > "$COMPARE_LOG"

echo "[$(date '+%F %T')] start gpu0 queue -> $GPU0_LOG"
./scripts/run_yaml_queue.sh scripts/queues/seeded_pipeline_gpu0.txt cuda:0 >> "$GPU0_LOG" 2>&1 &
pid0=$!

echo "[$(date '+%F %T')] start gpu1 queue -> $GPU1_LOG"
./scripts/run_yaml_queue.sh scripts/queues/seeded_pipeline_gpu1.txt cuda:1 >> "$GPU1_LOG" 2>&1 &
pid1=$!

echo "gpu0_pid=$pid0"
echo "gpu1_pid=$pid1"

set +e
wait "$pid0"
status0=$?
wait "$pid1"
status1=$?
set -e

echo "[$(date '+%F %T')] gpu0 status=$status0"
echo "[$(date '+%F %T')] gpu1 status=$status1"

if [[ "$status0" -ne 0 || "$status1" -ne 0 ]]; then
  echo "queue failed, skip comparisons"
  exit 1
fi

echo "[$(date '+%F %T')] start comparisons -> $COMPARE_LOG"
./scripts/run_seeded_stage_comparisons.sh >> "$COMPARE_LOG" 2>&1
echo "[$(date '+%F %T')] pipeline completed"
