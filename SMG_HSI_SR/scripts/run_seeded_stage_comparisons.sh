#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"

cd "$PROJECT_ROOT"

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_noguide \
  --group stage2_noguide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::off-post_guide_head-only \
  --group stage2_guide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::on-post_guide_cross_head-only \
  --output checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/compare-noguide-vs-guide-seeded

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage1_baseline \
  --group stage1_baseline=checkpoints/Pavia/Pavia-stage-1-sr \
  --group stage2_noguide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::off-post_guide_head-only \
  --group stage2_guide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::on-post_guide_cross_head-only \
  --output checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/compare-stage1-vs-stage2-seeded

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_noguide \
  --group stage2_noguide=checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only::off-post_guide_head-only \
  --group stage2_guide=checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only::on-post_guide_cross_head-only \
  --output checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only/compare-noguide-vs-guide-seeded

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage1_baseline \
  --group stage1_baseline=checkpoints/Houston/Houston-stage-1-sr \
  --group stage2_noguide=checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only::off-post_guide_head-only \
  --group stage2_guide=checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only::on-post_guide_cross_head-only \
  --output checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only/compare-stage1-vs-stage2-seeded
