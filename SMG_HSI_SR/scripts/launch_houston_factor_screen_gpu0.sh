#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"
QUEUE="scripts/queues/houston_stage2_factor_screen_gpu0.txt"
SESSION="houston-factor-screen-gpu0"
LOG_FILE="$LOG_DIR/houston-factor-screen-gpu0-screen.log"

cd "$PROJECT_ROOT"

screen -L -Logfile "$LOG_FILE" -dmS "$SESSION" bash -lc \
  "cd '$PROJECT_ROOT' && stdbuf -oL -eL ./scripts/run_yaml_queue.sh '$QUEUE' cuda:0"

echo "launched $SESSION -> $QUEUE"
