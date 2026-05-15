#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"
QUEUE_FILE="scripts/queues/20260511_pavia_backbone_neck_priority_gpu1_v4_v5.txt"
SESSION_NAME="pavia-backbone-neck-priority-gpu1-v4v5"
LOG_FILE="$LOG_DIR/pavia-backbone-neck-priority-gpu1-v4v5-screen.log"

cd "$PROJECT_ROOT"
screen -L -Logfile "$LOG_FILE" -dmS "$SESSION_NAME" bash -lc \
  "cd '$PROJECT_ROOT' && stdbuf -oL -eL ./scripts/run_yaml_queue.sh '$QUEUE_FILE' cuda:1"

echo "launched $SESSION_NAME -> $QUEUE_FILE"
