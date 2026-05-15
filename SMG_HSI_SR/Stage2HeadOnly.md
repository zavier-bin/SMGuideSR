# Stage2 Head-Only Guide

## 1. Recommended experiments

- `stage2 no-guide baseline`
- `stage2 post-cross guide`

Current config groups:

- Houston: `config/Houston/scale_x4/20260417-Houston-stage-2-head-only`
- Pavia: `config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only`

Both groups follow the same rule:

- load `stage1` head only
- do not load `neck`
- do not load `backbone`

## 2. Run commands

Example: Houston `seed-42`

```bash
cd /new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR

python3 main.py -a config/Houston/scale_x4/20260417-Houston-stage-2-head-only/seed-42/off-post_guide_head-only.yaml
python3 main.py -a config/Houston/scale_x4/20260417-Houston-stage-2-head-only/seed-42/on-post_guide_cross_head-only.yaml
```

Example: Pavia `seed-42`

```bash
cd /new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR

python3 main.py -a config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/seed-42/off-post_guide_head-only.yaml
python3 main.py -a config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/seed-42/on-post_guide_cross_head-only.yaml
```

Then run `seed-2026` and `seed-3407` the same way.

## 3. In-group comparison

After one dataset finishes all seeds, compare `stage2 no-guide` vs `stage2 guide` with:

Houston:

```bash
cd /new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR

python3 scripts/compare_experiment_groups.py \
  --baseline stage2_noguide \
  --group stage2_noguide=checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only::off-post_guide_head-only \
  --group stage2_guide=checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only::on-post_guide_cross_head-only \
  --output checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only/compare-noguide-vs-guide
```

Pavia:

```bash
cd /new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR

python3 scripts/compare_experiment_groups.py \
  --baseline stage2_noguide \
  --group stage2_noguide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::off-post_guide_head-only \
  --group stage2_guide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::on-post_guide_cross_head-only \
  --output checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/compare-noguide-vs-guide
```

## 4. Cross-group comparison with stage1 baseline

To compare `stage2` against `stage1 baseline`, use:

```bash
cd /new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR

python3 scripts/compare_experiment_groups.py \
  --baseline stage1_baseline \
  --group stage1_baseline=checkpoints/Pavia/scale_x4/20260321-215008-Pavia-stage-1-wo-um::Pavia-stage-1-wo-um-zbh \
  --group stage2_noguide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::off-post_guide_head-only \
  --group stage2_guide=checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only::on-post_guide_cross_head-only \
  --output checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/compare-stage1-vs-stage2
```

Notes:

- all groups should contain matching `seed-*` directories
- if a group has more than one row in `best_metrics.md`, you must specify `::experiment_name`
- current local workspace only shows one ready-made Pavia `stage1` metrics row for `seed-42`; to get paired statistics across seeds, you still need `stage1 baseline` results for `seed-2026` and `seed-3407`
