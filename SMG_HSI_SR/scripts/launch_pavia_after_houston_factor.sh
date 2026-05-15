#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"

HOUSTON_LOG_GPU0="$LOG_DIR/houston-factor-screen-gpu0-screen.log"
HOUSTON_LOG_GPU1="$LOG_DIR/houston-factor-screen-gpu1-screen.log"

PAVIA_QUEUE_GPU0="scripts/queues/pavia_um_teacher_guide_reward_gpu0.txt"
PAVIA_QUEUE_GPU1="scripts/queues/pavia_um_teacher_guide_reward_gpu1.txt"

WAIT_SESSION_GPU0="pavia-after-houston-factor-gpu0"
WAIT_SESSION_GPU1="pavia-after-houston-factor-gpu1"

WAIT_LOG_GPU0="$LOG_DIR/pavia-after-houston-factor-gpu0-screen.log"
WAIT_LOG_GPU1="$LOG_DIR/pavia-after-houston-factor-gpu1-screen.log"

cd "$PROJECT_ROOT"

screen -L -Logfile "$WAIT_LOG_GPU0" -dmS "$WAIT_SESSION_GPU0" bash -lc \
  "cd '$PROJECT_ROOT' && \
   while [ \"\$(grep -c '^Epoch 59 finished' '$HOUSTON_LOG_GPU0' 2>/dev/null || true)\" -lt 2 ]; do sleep 60; done && \
   stdbuf -oL -eL ./scripts/run_yaml_queue.sh '$PAVIA_QUEUE_GPU0' cuda:0"

screen -L -Logfile "$WAIT_LOG_GPU1" -dmS "$WAIT_SESSION_GPU1" bash -lc \
  "cd '$PROJECT_ROOT' && \
   while [ \"\$(grep -c '^Epoch 59 finished' '$HOUSTON_LOG_GPU1' 2>/dev/null || true)\" -lt 2 ]; do sleep 60; done && \
   stdbuf -oL -eL ./scripts/run_yaml_queue.sh '$PAVIA_QUEUE_GPU1' cuda:1"

echo "queued $PAVIA_QUEUE_GPU0 after Houston factor GPU0"
echo "queued $PAVIA_QUEUE_GPU1 after Houston factor GPU1"
