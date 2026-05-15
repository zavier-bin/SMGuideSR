#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"

GPU_INDEX="${1:?usage: watch_and_launch_claimed_worker.sh <gpu-index> <queue-file> <state-dir> <cuda:0|cuda:1> <worker-log> [mem-threshold] [util-threshold] [poll-seconds]}"
QUEUE_FILE="${2:?usage: watch_and_launch_claimed_worker.sh <gpu-index> <queue-file> <state-dir> <cuda:0|cuda:1> <worker-log> [mem-threshold] [util-threshold] [poll-seconds]}"
STATE_DIR="${3:?usage: watch_and_launch_claimed_worker.sh <gpu-index> <queue-file> <state-dir> <cuda:0|cuda:1> <worker-log> [mem-threshold] [util-threshold] [poll-seconds]}"
TARGET_DEVICE="${4:?usage: watch_and_launch_claimed_worker.sh <gpu-index> <queue-file> <state-dir> <cuda:0|cuda:1> <worker-log> [mem-threshold] [util-threshold] [poll-seconds]}"
WORKER_LOG="${5:?usage: watch_and_launch_claimed_worker.sh <gpu-index> <queue-file> <state-dir> <cuda:0|cuda:1> <worker-log> [mem-threshold] [util-threshold] [poll-seconds]}"
MEM_THRESHOLD_MB="${6:-1024}"
UTIL_THRESHOLD="${7:-10}"
POLL_SECONDS="${8:-60}"

gpu_is_available() {
  local line
  local mem_used
  local util
  line="$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$GPU_INDEX" | head -n 1)"
  mem_used="$(printf '%s' "$line" | cut -d',' -f1 | tr -d ' ')"
  util="$(printf '%s' "$line" | cut -d',' -f2 | tr -d ' ')"
  [[ "$mem_used" =~ ^[0-9]+$ ]] || return 1
  [[ "$util" =~ ^[0-9]+$ ]] || return 1
  [[ "$mem_used" -le "$MEM_THRESHOLD_MB" && "$util" -le "$UTIL_THRESHOLD" ]]
}

cd "$PROJECT_ROOT"

while true; do
  if gpu_is_available; then
    echo "[$(date '+%F %T')] GPU $GPU_INDEX is available, launching claimed worker on $TARGET_DEVICE"
    exec stdbuf -oL -eL ./scripts/run_yaml_queue_claimed.sh "$QUEUE_FILE" "$STATE_DIR" "$TARGET_DEVICE" >> "$WORKER_LOG" 2>&1
  fi
  sleep "$POLL_SECONDS"
done
