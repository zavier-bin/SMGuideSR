#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR"
PYTHON_BIN="/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python"

cd "$PROJECT_ROOT"

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_conf_progressive \
  --group stage2_conf_progressive=checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage2-mainline::stage2_post_cross_confidence \
  --group stage2_conf_direct_joint=checkpoints/Pavia/scale_x4/20260419-Pavia-paper-stage2-ablations::stage2_post_cross_confidence_direct_joint \
  --output checkpoints/Pavia/scale_x4/20260419-Pavia-paper-stage2-ablations/compare-stage2-schedule

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_conf_compact \
  --group stage2_conf_compact=checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage2-mainline::stage2_post_cross_confidence \
  --group stage2_conf_fragmented=checkpoints/Pavia/scale_x4/20260419-Pavia-paper-stage2-ablations::stage2_post_cross_confidence_fragmented \
  --output checkpoints/Pavia/scale_x4/20260419-Pavia-paper-stage2-ablations/compare-optimizer-layout

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_conf_progressive \
  --group stage2_conf_progressive=checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage2-mainline::stage2_post_cross_confidence \
  --group stage2_conf_direct_joint=checkpoints/Pavia/scale_x4/20260419-Pavia-paper-stage2-ablations::stage2_post_cross_confidence_direct_joint \
  --group stage2_conf_fragmented=checkpoints/Pavia/scale_x4/20260419-Pavia-paper-stage2-ablations::stage2_post_cross_confidence_fragmented \
  --output checkpoints/Pavia/scale_x4/20260419-Pavia-paper-stage2-ablations/compare-remaining-ablations

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_conf_progressive \
  --group stage2_conf_progressive=checkpoints/Houston/scale_x4/20260418-Houston-paper-stage2-mainline::stage2_post_cross_confidence \
  --group stage2_conf_direct_joint=checkpoints/Houston/scale_x4/20260419-Houston-paper-stage2-ablations::stage2_post_cross_confidence_direct_joint \
  --output checkpoints/Houston/scale_x4/20260419-Houston-paper-stage2-ablations/compare-stage2-schedule

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_conf_compact \
  --group stage2_conf_compact=checkpoints/Houston/scale_x4/20260418-Houston-paper-stage2-mainline::stage2_post_cross_confidence \
  --group stage2_conf_fragmented=checkpoints/Houston/scale_x4/20260419-Houston-paper-stage2-ablations::stage2_post_cross_confidence_fragmented \
  --output checkpoints/Houston/scale_x4/20260419-Houston-paper-stage2-ablations/compare-optimizer-layout

"$PYTHON_BIN" scripts/compare_experiment_groups.py \
  --baseline stage2_conf_progressive \
  --group stage2_conf_progressive=checkpoints/Houston/scale_x4/20260418-Houston-paper-stage2-mainline::stage2_post_cross_confidence \
  --group stage2_conf_direct_joint=checkpoints/Houston/scale_x4/20260419-Houston-paper-stage2-ablations::stage2_post_cross_confidence_direct_joint \
  --group stage2_conf_fragmented=checkpoints/Houston/scale_x4/20260419-Houston-paper-stage2-ablations::stage2_post_cross_confidence_fragmented \
  --output checkpoints/Houston/scale_x4/20260419-Houston-paper-stage2-ablations/compare-remaining-ablations
