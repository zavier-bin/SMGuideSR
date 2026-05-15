#!/usr/bin/env bash
set -euo pipefail

POLL_SECONDS="${POLL_SECONDS:-60}"

if [[ "$#" -lt 1 ]]; then
  echo "usage: wait_for_screen_patterns.sh <pattern> [pattern ...]" >&2
  exit 1
fi

screen_pid_has_active_children() {
  local root_pid="$1"
  local -a pending=()
  local -a children=()
  local pid
  local comm

  if ! ps -p "$root_pid" >/dev/null 2>&1; then
    return 1
  fi

  mapfile -t pending < <(ps -o pid= --ppid "$root_pid" 2>/dev/null | awk '{print $1}')

  while ((${#pending[@]} > 0)); do
    pid="${pending[0]}"
    pending=("${pending[@]:1}")

    [[ -n "$pid" ]] || continue

    comm="$(ps -p "$pid" -o comm= 2>/dev/null | awk '{print $1}')"
    case "$comm" in
      ""|bash|sh|screen)
        ;;
      *)
        return 0
        ;;
    esac

    mapfile -t children < <(ps -o pid= --ppid "$pid" 2>/dev/null | awk '{print $1}')
    if ((${#children[@]} > 0)); then
      pending+=("${children[@]}")
    fi
  done

  return 1
}

while true; do
  active=0
  screen_output="$(screen -ls 2>&1 || true)"

  while IFS= read -r line; do
    [[ "$line" =~ ^[[:space:]]*([0-9]+)\. ]] || continue
    screen_pid="${BASH_REMATCH[1]}"

    for pattern in "$@"; do
      if [[ "$line" =~ $pattern ]] && screen_pid_has_active_children "$screen_pid"; then
        active=1
        break 2
      fi
    done
  done <<< "$screen_output"

  if [[ "$active" -eq 0 ]]; then
    break
  fi

  echo "[$(date '+%F %T')] waiting for screen patterns: $*"
  sleep "$POLL_SECONDS"
done
