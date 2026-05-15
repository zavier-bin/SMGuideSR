#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"

QUEUE_GPU0="scripts/queues/houston_stage2_fusion_best20_um_teacher_guide_reward_gpu0.txt"
QUEUE_GPU1="scripts/queues/houston_stage2_fusion_best20_um_teacher_guide_reward_sparsefix_gpu1.txt"

SESSION_GPU0="houston-um-teacher-guide-reward-gpu0"
SESSION_GPU1="houston-um-teacher-guide-reward-sparsefix-gpu1"

LOG_GPU0="$LOG_DIR/houston-um-teacher-guide-reward-gpu0-screen.log"
LOG_GPU1="$LOG_DIR/houston-um-teacher-guide-reward-sparsefix-gpu1-screen.log"

cd "$PROJECT_ROOT"

screen -L -Logfile "$LOG_GPU0" -dmS "$SESSION_GPU0" bash -lc \
  "cd '$PROJECT_ROOT' && stdbuf -oL -eL ./scripts/run_yaml_queue.sh '$QUEUE_GPU0' cuda:0"

screen -L -Logfile "$LOG_GPU1" -dmS "$SESSION_GPU1" bash -lc \
  "cd '$PROJECT_ROOT' && stdbuf -oL -eL ./scripts/run_yaml_queue.sh '$QUEUE_GPU1' cuda:1"

echo "launched $SESSION_GPU0 -> $QUEUE_GPU0"
echo "launched $SESSION_GPU1 -> $QUEUE_GPU1"
