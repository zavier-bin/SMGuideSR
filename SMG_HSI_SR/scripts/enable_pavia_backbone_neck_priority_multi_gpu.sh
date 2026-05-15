#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"
QUEUE_FILE="scripts/queues/20260511_pavia_backbone_neck_priority_gpu1.txt"
REMAINING_QUEUE="scripts/queues/20260511_pavia_backbone_neck_priority_remaining.txt"
STATE_DIR="$PROJECT_ROOT/scripts/queue_state/pavia_backbone_neck_priority_remaining"

CURRENT_YAML="config/Pavia/scale_x4/20260511-Pavia-backbone-neck-priority/seed-2026/on-post_guide_cross_head-only_neckadapterlast2_weightedlast2_v1.yaml"
CURRENT_MAIN_PATTERN="main.py -a ${CURRENT_YAML}"
CURRENT_QUEUE_PATTERN="run_yaml_queue.sh ${QUEUE_FILE} cuda:1"

GPU0_WORKER_LOG="$LOG_DIR/pavia-backbone-neck-priority-gpu0-claimed.log"
GPU1_WORKER_LOG="$LOG_DIR/pavia-backbone-neck-priority-gpu1-claimed.log"
GPU0_WATCHER_LOG="$LOG_DIR/pavia-backbone-neck-priority-gpu0-watcher.log"
GPU1_WATCHER_LOG="$LOG_DIR/pavia-backbone-neck-priority-gpu1-watcher.log"

find_host_pid() {
  local pattern="$1"
  ps -ef | grep -F "$pattern" | grep -v grep | awk 'NR==1 {print $2}'
}

mkdir -p "$STATE_DIR" "$LOG_DIR"

QUEUE_PID="$(find_host_pid "$CURRENT_QUEUE_PATTERN" || true)"
CURRENT_MAIN_PID="$(find_host_pid "$CURRENT_MAIN_PATTERN" || true)"

if [[ -z "$CURRENT_MAIN_PID" ]]; then
  echo "[ERROR] current main process not found for pattern: $CURRENT_MAIN_PATTERN" >&2
  exit 1
fi

if [[ -n "$QUEUE_PID" ]]; then
  kill -STOP "$QUEUE_PID"
  echo "paused legacy queue parent pid: $QUEUE_PID"
else
  echo "legacy queue parent not found; proceeding with claimed workers only"
fi

nohup bash -lc "
  cd '$PROJECT_ROOT'
  stdbuf -oL -eL ./scripts/watch_and_launch_claimed_worker.sh 0 '$REMAINING_QUEUE' '$STATE_DIR' cuda:0 '$GPU0_WORKER_LOG'
" > "$GPU0_WATCHER_LOG" 2>&1 < /dev/null &
GPU0_WATCHER_PID=$!

nohup bash -lc "
  while kill -0 '$CURRENT_MAIN_PID' 2>/dev/null; do
    sleep 15
  done
  if [[ -n '$QUEUE_PID' ]]; then
    kill -TERM '$QUEUE_PID' 2>/dev/null || true
  fi
  cd '$PROJECT_ROOT'
  stdbuf -oL -eL ./scripts/run_yaml_queue_claimed.sh '$REMAINING_QUEUE' '$STATE_DIR' cuda:1 >> '$GPU1_WORKER_LOG' 2>&1
" > "$GPU1_WATCHER_LOG" 2>&1 < /dev/null &
GPU1_WATCHER_PID=$!

echo "enabled multi-gpu handoff for pavia backbone/neck priority queue"
echo "current_main_pid=$CURRENT_MAIN_PID"
echo "queue_pid=${QUEUE_PID:-none}"
echo "gpu0_watcher_pid=$GPU0_WATCHER_PID"
echo "gpu1_watcher_pid=$GPU1_WATCHER_PID"
echo "remaining_queue=$REMAINING_QUEUE"
echo "state_dir=$STATE_DIR"
