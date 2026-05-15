#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"

cd "$PROJECT_ROOT"

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage1_baseline \
  --group stage1_baseline=checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage1-sr::stage1_sr_baseline \
  --group stage2_noguide=checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage2-mainline::stage2_noguide \
  --group stage2_naive=checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage2-mainline::stage2_post_cross_naive \
  --group stage2_conf=checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage2-mainline::stage2_post_cross_confidence \
  --output checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage2-mainline/compare-paper-mainline

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage1_baseline \
  --group stage1_baseline=checkpoints/Houston/scale_x4/20260418-Houston-paper-stage1-sr::stage1_sr_baseline \
  --group stage2_noguide=checkpoints/Houston/scale_x4/20260418-Houston-paper-stage2-mainline::stage2_noguide \
  --group stage2_naive=checkpoints/Houston/scale_x4/20260418-Houston-paper-stage2-mainline::stage2_post_cross_naive \
  --group stage2_conf=checkpoints/Houston/scale_x4/20260418-Houston-paper-stage2-mainline::stage2_post_cross_confidence \
  --output checkpoints/Houston/scale_x4/20260418-Houston-paper-stage2-mainline/compare-paper-mainline
