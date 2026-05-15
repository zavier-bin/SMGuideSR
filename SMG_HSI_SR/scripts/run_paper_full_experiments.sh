#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"

mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

STAGE1_LOG="$LOG_DIR/paper-stage1-scheduler.log"
STAGE2_LOG="$LOG_DIR/paper-stage2-scheduler.log"
COMPARE_LOG="$LOG_DIR/paper-compare.log"

: > "$STAGE1_LOG"
: > "$STAGE2_LOG"
: > "$COMPARE_LOG"

echo "[$(date '+%F %T')] launch paper stage1 scheduler"
./scripts/run_paper_phase_scheduler.sh stage1 >> "$STAGE1_LOG" 2>&1
POLL_SECONDS=120 ./scripts/wait_for_screen_patterns.sh 'stage1_sr_baseline|stage1_um_n_end' >> "$STAGE1_LOG" 2>&1

echo "[$(date '+%F %T')] launch paper stage2 scheduler"
./scripts/run_paper_phase_scheduler.sh stage2 >> "$STAGE2_LOG" 2>&1
POLL_SECONDS=120 ./scripts/wait_for_screen_patterns.sh 'stage2_noguide|stage2_post_cross_naive|stage2_post_cross_confidence' >> "$STAGE2_LOG" 2>&1

echo "[$(date '+%F %T')] run paper comparisons"
./scripts/run_paper_mainline_comparisons.sh >> "$COMPARE_LOG" 2>&1

echo "[$(date '+%F %T')] paper experiment pipeline completed"
