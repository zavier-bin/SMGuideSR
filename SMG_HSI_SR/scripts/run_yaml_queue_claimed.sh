#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"

QUEUE_FILE="${1:?usage: run_yaml_queue_claimed.sh <queue-file> <state-dir> [cuda:0|cuda:1]}"
STATE_DIR="${2:?usage: run_yaml_queue_claimed.sh <queue-file> <state-dir> [cuda:0|cuda:1]}"
TARGET_DEVICE="${3:-}"

LOCK_FILE="$STATE_DIR/.claim.lock"
CLAIMED_FILE="$STATE_DIR/claimed.txt"
COMPLETED_FILE="$STATE_DIR/completed.txt"
FAILED_FILE="$STATE_DIR/failed.txt"

normalize_line() {
  local raw="$1"
  raw="${raw%%#*}"
  printf '%s' "$raw" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'
}

rewrite_training_device() {
  local yaml_file="$1"
  local target_device="$2"
  if [[ -z "$target_device" ]]; then
    return 0
  fi
  sed -i "s|^  device:.*|  device: ${target_device}|" "$yaml_file"
}

ensure_state_dir() {
  mkdir -p "$STATE_DIR"
  touch "$CLAIMED_FILE" "$COMPLETED_FILE" "$FAILED_FILE"
}

claim_next_yaml() {
  local selected=""
  ensure_state_dir

  exec 9>>"$LOCK_FILE"
  flock -x 9
  while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    local line
    line="$(normalize_line "$raw_line")"
    if [[ -z "$line" ]]; then
      continue
    fi
    if grep -Fxq "$line" "$COMPLETED_FILE" || grep -Fxq "$line" "$CLAIMED_FILE" || grep -Fxq "$line" "$FAILED_FILE"; then
      continue
    fi
    printf '%s\n' "$line" >> "$CLAIMED_FILE"
    selected="$line"
    break
  done < "$QUEUE_FILE"
  flock -u 9
  exec 9>&-

  printf '%s' "$selected"
}

mark_yaml_state() {
  local yaml_line="$1"
  local target_file="$2"
  local tmp_file

  ensure_state_dir
  tmp_file="$(mktemp)"

  exec 9>>"$LOCK_FILE"
  flock -x 9
  {
    grep -Fxv "$yaml_line" "$CLAIMED_FILE" || true
  } > "$tmp_file"
  mv "$tmp_file" "$CLAIMED_FILE"
  if ! grep -Fxq "$yaml_line" "$target_file"; then
    printf '%s\n' "$yaml_line" >> "$target_file"
  fi
  flock -u 9
  exec 9>&-
}

if [[ ! -f "$QUEUE_FILE" ]]; then
  echo "[ERROR] queue file not found: $QUEUE_FILE" >&2
  exit 1
fi

cd "$PROJECT_ROOT"

while true; do
  yaml_line="$(claim_next_yaml)"
  if [[ -z "$yaml_line" ]]; then
    echo "[$(date '+%F %T')] no unclaimed yaml left in $QUEUE_FILE"
    break
  fi

  yaml_path="$yaml_line"
  if [[ "$yaml_path" != /* ]]; then
    yaml_path="$PROJECT_ROOT/$yaml_path"
  fi
  if [[ ! -f "$yaml_path" ]]; then
    echo "[ERROR] yaml not found: $yaml_path" >&2
    mark_yaml_state "$yaml_line" "$FAILED_FILE"
    exit 1
  fi

  rewrite_training_device "$yaml_path" "$TARGET_DEVICE"

  yaml_arg="$yaml_path"
  if [[ "$yaml_path" == "$PROJECT_ROOT/"* ]]; then
    yaml_arg="${yaml_path#"$PROJECT_ROOT/"}"
  fi
  tag="$(basename "${yaml_path%.*}")"

  echo
  echo "================================================================================"
  echo "[$(date '+%F %T')] claimed: $yaml_arg"
  if [[ -n "$TARGET_DEVICE" ]]; then
    echo "target device: $TARGET_DEVICE"
  fi

  if SMGSR_TAG="$tag" "$PYTHON_BIN" main.py -a "$yaml_arg"; then
    mark_yaml_state "$yaml_line" "$COMPLETED_FILE"
  else
    mark_yaml_state "$yaml_line" "$FAILED_FILE"
    exit 1
  fi
done
