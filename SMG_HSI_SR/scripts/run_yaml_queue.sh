#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"

QUEUE_FILE="${1:?usage: run_yaml_queue.sh <queue-file> [cuda:0|cuda:1]}"
TARGET_DEVICE="${2:-}"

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

if [[ ! -f "$QUEUE_FILE" ]]; then
  echo "[ERROR] queue file not found: $QUEUE_FILE" >&2
  exit 1
fi

cd "$PROJECT_ROOT"

while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
  line="$(normalize_line "$raw_line")"
  if [[ -z "$line" ]]; then
    continue
  fi

  yaml_path="$line"
  if [[ "$yaml_path" != /* ]]; then
    yaml_path="$PROJECT_ROOT/$yaml_path"
  fi
  if [[ ! -f "$yaml_path" ]]; then
    echo "[ERROR] yaml not found: $yaml_path" >&2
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
  echo "[$(date '+%F %T')] running: $yaml_arg"
  if [[ -n "$TARGET_DEVICE" ]]; then
    echo "target device: $TARGET_DEVICE"
  fi

  SMGSR_TAG="$tag" "$PYTHON_BIN" main.py -a "$yaml_arg"
done < "$QUEUE_FILE"
