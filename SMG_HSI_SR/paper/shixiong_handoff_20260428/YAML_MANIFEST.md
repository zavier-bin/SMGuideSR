# YAML Manifest

This folder contains 69 yaml files copied from `config/`.

All yaml files are under:

`yamls/config/...`

The original relative paths are preserved.

## Pavia

| Purpose | Original config root | Files included |
| --- | --- | --- |
| Stage1 SR baseline | `config/Pavia/scale_x4/20260418-Pavia-paper-stage1-sr` | `seed-42/2026/3407/stage1_sr_baseline.yaml` |
| Stage2 no-guide control | `config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only` | `seed-42/2026/3407/off-post_guide_head-only.yaml` |
| Stage2 main result | `config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only` | `seed-42/2026/3407/on-post_guide_cross_head-only.yaml` |
| Residual-confidence consistency follow-up | `config/Pavia/scale_x4/20260428-Pavia-residual-confidence-clean` | `seed-42/2026/3407/on-post_guide_cross_head-only_resconf_on_clean.yaml` |
| Optional close candidate | `config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only` | `seed-2026/3407/on-post_guide_cross_head-only_teacher_guide_reward_stage2fix_sr2_refine.yaml` |
| Optional close ablation | `config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only` | `seed-2026/3407/on-post_guide_cross_head-only_teacher_guide_reward_stage2fix_sr2_keepguide.yaml` |
| Spectral-refine ablations | `config/Pavia/scale_x4/20260427-Pavia-spectral-refine` | `w0001_keepguide`, `w0003_keepguide`, `w0003_guidefade` for seed-42/2026/3407 |
| Low-SAM follow-up | `config/Pavia/scale_x4/20260427-Pavia-spectral-refine` and `config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only` | `w001_keepguide`, `w001_guidefade` missing seeds plus `stage2fix_sr2_refine` seed-42 |

## Houston

| Purpose | Original config root | Files included |
| --- | --- | --- |
| Stage1 SR baseline | `config/Houston/scale_x4/20260418-Houston-paper-stage1-sr` | `seed-42/2026/3407/stage1_sr_baseline.yaml` |
| Head-only controls | `config/Houston/scale_x4/20260417-Houston-stage-2-head-only` | `off-post_guide_head-only.yaml`, `on-post_guide_cross_head-only.yaml` for seed-42/2026/3407 |
| Old paper-stage2 controls | `config/Houston/scale_x4/20260418-Houston-paper-stage2-mainline` | `stage2_noguide`, `stage2_post_cross_confidence`, `stage2_post_cross_naive` for seed-42/2026/3407 |
| Paper ablations | `config/Houston/scale_x4/20260419-Houston-paper-stage2-ablations` | `fragmented_stable_sam`, `fragmented_stable_gain_plus` for seed-42/2026/3407 |
| Best20 branch | `config/Houston/scale_x4/20260422-Houston-stage2-fusion-best20` | `stablelite`, `um_teacher_guide_reward`, `sparsefix`, `stage2fix_samprio` for seed-42/2026/3407 |
| Residual-confidence consistency follow-up | `config/Houston/scale_x4/20260428-Houston-residual-confidence-clean` | `seed-42/2026/3407/stage2_post_cross_confidence_best20_stablelite_um_teacher_guide_reward_stage2fix_samprio_resconf_off_clean.yaml` |

## Main YAMLs

Pavia main result:

`yamls/config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/seed-42/on-post_guide_cross_head-only.yaml`

`yamls/config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/seed-2026/on-post_guide_cross_head-only.yaml`

`yamls/config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/seed-3407/on-post_guide_cross_head-only.yaml`

Houston main result:

`yamls/config/Houston/scale_x4/20260422-Houston-stage2-fusion-best20/seed-42/stage2_post_cross_confidence_best20_stablelite_um_teacher_guide_reward_stage2fix_samprio.yaml`

`yamls/config/Houston/scale_x4/20260422-Houston-stage2-fusion-best20/seed-2026/stage2_post_cross_confidence_best20_stablelite_um_teacher_guide_reward_stage2fix_samprio.yaml`

`yamls/config/Houston/scale_x4/20260422-Houston-stage2-fusion-best20/seed-3407/stage2_post_cross_confidence_best20_stablelite_um_teacher_guide_reward_stage2fix_samprio.yaml`
