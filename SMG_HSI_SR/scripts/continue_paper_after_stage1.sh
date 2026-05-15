#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"

mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

CHAIN_LOG="$LOG_DIR/paper-stage2-chain.log"
COMPARE_LOG="$LOG_DIR/paper-compare.log"

: > "$CHAIN_LOG"
: > "$COMPARE_LOG"

echo "[$(date '+%F %T')] waiting for stage1 screens to finish" | tee -a "$CHAIN_LOG"
POLL_SECONDS=120 ./scripts/wait_for_screen_patterns.sh 'stage1_sr_baseline|stage1_um_n_end' >> "$CHAIN_LOG" 2>&1

echo "[$(date '+%F %T')] stage1 done, launch stage2 scheduler" | tee -a "$CHAIN_LOG"
./scripts/run_paper_phase_scheduler.sh stage2 >> "$CHAIN_LOG" 2>&1

echo "[$(date '+%F %T')] waiting for stage2 screens to finish" | tee -a "$CHAIN_LOG"
POLL_SECONDS=120 ./scripts/wait_for_screen_patterns.sh 'stage2_noguide|stage2_post_cross_naive|stage2_post_cross_confidence' >> "$CHAIN_LOG" 2>&1

echo "[$(date '+%F %T')] stage2 done, run comparisons" | tee -a "$CHAIN_LOG"
./scripts/run_paper_mainline_comparisons.sh >> "$COMPARE_LOG" 2>&1

echo "[$(date '+%F %T')] paper chain completed" | tee -a "$CHAIN_LOG"
