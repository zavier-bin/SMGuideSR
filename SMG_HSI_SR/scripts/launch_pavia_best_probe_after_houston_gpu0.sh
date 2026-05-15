#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"

HOUSTON_LOG_GPU0="$LOG_DIR/houston-factor-screen-gpu0-screen.log"
PAVIA_QUEUE_GPU0="scripts/queues/pavia_best_probe_after_houston_gpu0.txt"

SESSION_GPU0="pavia-best-probe-after-houston-gpu0"
LOG_FILE_GPU0="$LOG_DIR/pavia-best-probe-after-houston-gpu0-screen.log"

cd "$PROJECT_ROOT"

screen -L -Logfile "$LOG_FILE_GPU0" -dmS "$SESSION_GPU0" bash -lc \
  "cd '$PROJECT_ROOT' && \
   while [ \"\$(grep -c '^Epoch 59 finished' '$HOUSTON_LOG_GPU0' 2>/dev/null || true)\" -lt 2 ]; do sleep 60; done && \
   stdbuf -oL -eL ./scripts/run_yaml_queue.sh '$PAVIA_QUEUE_GPU0' cuda:0"

echo \"queued $PAVIA_QUEUE_GPU0 after Houston factor GPU0\"
