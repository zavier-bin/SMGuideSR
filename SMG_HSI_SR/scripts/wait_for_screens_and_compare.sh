#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
POLL_SECONDS="${POLL_SECONDS:-300}"

if [[ "$#" -lt 1 ]]; then
  echo "usage: wait_for_screens_and_compare.sh <screen-name> [screen-name ...]" >&2
  exit 1
fi

screen_still_running() {
  local name="$1"
  screen -ls 2>&1 | grep -Eq "[.]${name}[[:space:]]"
}

cd "$PROJECT_ROOT"

while true; do
  active=0
  for name in "$@"; do
    if screen_still_running "$name"; then
      active=1
      break
    fi
  done

  if [[ "$active" -eq 0 ]]; then
    break
  fi

  echo "[$(date '+%F %T')] waiting for screens: $*"
  sleep "$POLL_SECONDS"
done

echo "[$(date '+%F %T')] all queue screens finished, running comparisons"
bash scripts/run_seeded_stage_comparisons.sh
