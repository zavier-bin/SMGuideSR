#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
LOG_DIR="$PROJECT_ROOT/screen_logs"
INTERVAL_SECONDS="${1:-60}"

ERROR_PATTERN='Traceback|RuntimeError|AssertionError|ValueError|KeyError|CUDA out of memory|CUBLAS_STATUS|No such file|FileNotFoundError|ModuleNotFoundError|Permission denied|Killed|Segmentation fault'

cd "$PROJECT_ROOT"

echo "[$(date '+%F %T')] watchdog started, interval=${INTERVAL_SECONDS}s"

while true; do
  timestamp="$(date '+%F %T')"
  screen_output="$(screen -ls 2>&1 || true)"
  active_sessions="$(printf '%s\n' "$screen_output" | grep -E 'paper-stage2-resume|stage2_' || true)"

  if [[ -n "$active_sessions" ]]; then
    active_count="$(printf '%s\n' "$active_sessions" | sed '/^[[:space:]]*$/d' | wc -l | awk '{print $1}')"
    echo "[$timestamp] active_sessions=${active_count}"
  else
    echo "[$timestamp] active_sessions=0"
  fi

  alert_count=0

  mapfile -t log_files < <(
    {
      printf '%s\n' \
        "$LOG_DIR/paper-stage2-chain.log" \
        "$LOG_DIR/paper-stage2-resume.log" \
        "$LOG_DIR/paper-compare.log"
      ls -1t "$LOG_DIR"/*stage2*.log 2>/dev/null | head -n 16
    } | awk '!seen[$0]++'
  )

  for file in "${log_files[@]}"; do
    [[ -f "$file" ]] || continue
    matches="$(tail -n 120 "$file" | grep -Ein "$ERROR_PATTERN" || true)"
    if [[ -n "$matches" ]]; then
      alert_count=$((alert_count + 1))
      echo "[$timestamp] ALERT $(basename "$file")"
      printf '%s\n' "$matches"
    fi
  done

  if [[ "$alert_count" -eq 0 ]]; then
    echo "[$timestamp] OK no obvious error signature"
  fi

  sleep "$INTERVAL_SECONDS"
done
