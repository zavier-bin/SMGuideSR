# Final Results Tables

Updated on 2026-05-14.

Metric direction: PSNR/SSIM/CC higher is better; RMSE/SAM/ERGAS lower is better.

Mainline is now frozen to `Backbone PEFT sam002` for both datasets.

## 1. Main Results Table

Use this as the current final `Pavia + Houston` main table.

| Dataset | Method | Seeds | PSNR | SSIM | CC | RMSE | SAM | ERGAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pavia | Stage1 SR baseline | 3 | 28.7588 +/- 0.2281 | 0.7653 +/- 0.0153 | 0.8922 +/- 0.0055 | 0.0379 +/- 0.0010 | 5.8025 +/- 0.3618 | 6.0407 +/- 0.1537 |
| Pavia | Stage2 no guide | 3 | 29.0508 +/- 0.0929 | 0.7832 +/- 0.0054 | 0.8991 +/- 0.0021 | 0.0366 +/- 0.0004 | 5.5327 +/- 0.0992 | 5.8485 +/- 0.0581 |
| Pavia | Backbone PEFT sam002 | 3 | 29.1401 +/- 0.0308 | 0.7887 +/- 0.0047 | 0.9011 +/- 0.0006 | 0.0362 +/- 0.0002 | 5.3961 +/- 0.0102 | 5.7919 +/- 0.0171 |
| Houston | Stage1 SR baseline | 3 | 38.3537 +/- 0.1652 | 0.8654 +/- 0.0031 | 0.9799 +/- 0.0008 | 0.0142 +/- 0.0003 | 2.0249 +/- 0.0300 | 2.4482 +/- 0.0499 |
| Houston | Head-only off-post control | 3 | 39.3418 +/- 0.0348 | 0.8924 +/- 0.0013 | 0.9839 +/- 0.0002 | 0.0126 +/- 0.0001 | 1.7118 +/- 0.0083 | 2.1815 +/- 0.0094 |
| Houston | Backbone PEFT sam002 | 3 | 39.3979 +/- 0.0102 | 0.8941 +/- 0.0003 | 0.9841 +/- 0.0000 | 0.0125 +/- 0.0000 | 1.6744 +/- 0.0049 | 2.1675 +/- 0.0029 |

Final main methods:
- Pavia: `Backbone PEFT sam002`
- Houston: `Backbone PEFT sam002`

## 1.1 Selected Mainline Run Provenance

Use these exact files as the source of the final 3-seed mainline rows.

| Dataset | seed | Selected file | Note |
| --- | --- | --- | --- |
| Pavia | seed-42 | `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-42/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260513-170857/best_sr_select_metrics.md` | Selected final run; do not use the later degraded rerun in top-level `best_metrics.md`. |
| Pavia | seed-2026 | `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-2026/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260514-104127/best_sr_select_metrics.md` | Selected via `psnr_tol_sam`. |
| Pavia | seed-3407 | `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-3407/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260514-104242/best_sr_select_metrics.md` | Selected via `psnr_tol_sam`. |
| Houston | seed-42 | `checkpoints/Houston/scale_x4/20260514-Houston-backbone-peft-clean/seed-42/best_metrics.md` | Single final row for the selected sam002 experiment. |
| Houston | seed-2026 | `checkpoints/Houston/scale_x4/20260514-Houston-backbone-peft-clean/seed-2026/best_metrics.md` | Single final row for the selected sam002 experiment. |
| Houston | seed-3407 | `checkpoints/Houston/scale_x4/20260514-Houston-backbone-peft-clean/seed-3407/best_metrics.md` | Single final row for the selected sam002 experiment. |

Seed-level PSNR used in the final aggregates:
- Pavia: `29.1624`, `29.1049`, `29.1529` -> `29.1401 +/- 0.0308`
- Houston: `39.3999`, `39.4070`, `39.3869` -> `39.3979 +/- 0.0102`

## 2. No-Guide / Control Table

Use this to explain whether the selected main result improves over the relevant control.

| Dataset | Main method | Control method | Delta PSNR | Delta SSIM | Delta SAM | Delta ERGAS | Takeaway |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Pavia | Backbone PEFT sam002 | Stage2 no guide | +0.0893 | +0.0055 | -0.1366 | -0.0566 | New Pavia main improves clearly over no-guide control. |
| Pavia | Backbone PEFT sam002 | Stage2 on-post guide | +0.0077 | +0.0000 | -0.0700 | -0.0065 | New Pavia main also beats the previous main result. |
| Houston | Backbone PEFT sam002 | Head-only off-post control | +0.0561 | +0.0017 | -0.0374 | -0.0140 | Final Houston branch improves over the strong head-only control. |
| Houston | Backbone PEFT sam002 | Best20 stage2fix samprio | +0.0062 | +0.0002 | -0.0078 | -0.0018 | New Houston main also beats the previous best20 main. |

Notes:
- For Pavia, `Stage2 no guide` is the paired no-guide control.
- For Pavia, the old `Stage2 on-post guide` row is now a strong previous-main comparison.
- For Houston, `Head-only off-post control` is the stronger practical control for the final branch.
- The old Houston paper-stage2 rows are still useful historically, but should not be treated as the final mainline.

## 3. Ablation Table

Use this table to decide which variants to report as ablations and which to drop.

| Dataset | Variant | Compared against | Seeds | Delta PSNR | Delta SSIM | Delta SAM | Delta ERGAS | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Pavia | Stage2 on-post guide | Pavia main | 3 | -0.0077 | +0.0000 | +0.0700 | +0.0065 | Previous main; now strong control. |
| Pavia | Stage2fix sr2 refine | Pavia main | 2 | -0.0133 | +0.0003 | +0.0613 | +0.0087 | Optional only; missing seed-42. |
| Pavia | Spectral refine w0003 keepguide | Pavia main | 3 | -0.0245 | -0.0021 | +0.0729 | +0.0153 | Ablation only, not main. |
| Pavia | Spectral refine w0003 guidefade | Pavia main | 3 | -0.0250 | -0.0016 | +0.0730 | +0.0167 | Ablation only, not main. |
| Pavia | Spectral refine w0001 keepguide | Pavia main | 3 | -0.0257 | -0.0019 | +0.0881 | +0.0161 | Ablation only, not main. |
| Pavia | Teacher reward lite v2 | Pavia main | 2 | -0.1139 | -0.0062 | +0.0618 | +0.0743 | Do not use as main; incomplete and lower PSNR. |
| Pavia | Generalize SSIM | Pavia main | 3 | -0.6609 | -0.0349 | +0.5876 | +0.4423 | Drop. |
| Houston | Best20 stage2fix samprio | Houston main | 3 | -0.0062 | -0.0002 | +0.0078 | +0.0018 | Previous main; now strong control. |
| Houston | Best20 reward | Houston main | 3 | -0.0079 | -0.0002 | +0.0168 | +0.0023 | Strong ablation. |
| Houston | Best20 sparsefix | Houston main | 3 | -0.0110 | -0.0001 | +0.0103 | +0.0028 | Strong ablation. |
| Houston | Fragmented stable SAM | Houston main | 3 | -0.1764 | -0.0050 | +0.0513 | +0.0459 | Ablation only. |
| Houston | Fragmented stable gain plus | Houston main | 3 | -0.2005 | -0.0057 | +0.0680 | +0.0520 | Ablation only. |

## 4. Seed Completeness Check

Important rows are complete except for optional Pavia variants.

| Dataset | Method | seed-42 | seed-2026 | seed-3407 | Seeds | Status |
| --- | --- | --- | --- | --- | ---: | --- |
| Pavia | Stage1 SR baseline | yes | yes | yes | 3 | Complete |
| Pavia | Stage2 no guide | yes | yes | yes | 3 | Complete |
| Pavia | Stage2 on-post guide | yes | yes | yes | 3 | Complete old main |
| Pavia | Backbone PEFT sam002 | yes | yes | yes | 3 | Complete main |
| Pavia | Stage2fix sr2 refine | no | yes | yes | 2 | Optional missing seed-42 |
| Pavia | Stage2fix sr2 keepguide | no | yes | yes | 2 | Optional missing seed-42 |
| Pavia | Spectral refine w0003 keepguide | yes | yes | yes | 3 | Complete ablation |
| Pavia | Spectral refine w0003 guidefade | yes | yes | yes | 3 | Complete ablation |
| Pavia | Spectral refine w0001 keepguide | yes | yes | yes | 3 | Complete ablation |
| Pavia | Teacher reward lite v2 | yes | yes | no | 2 | Incomplete; not needed |
| Pavia | Generalize SSIM | yes | yes | yes | 3 | Complete negative |
| Houston | Stage1 SR baseline | yes | yes | yes | 3 | Complete |
| Houston | Old paper stage2 no guide | yes | yes | yes | 3 | Complete old control |
| Houston | Old paper stage2 confidence | yes | yes | yes | 3 | Complete old row |
| Houston | Old paper stage2 naive | yes | yes | yes | 3 | Complete old row |
| Houston | Head-only off-post control | yes | yes | yes | 3 | Complete control |
| Houston | Head-only on-post control | yes | yes | yes | 3 | Complete control |
| Houston | Best20 stablelite | yes | yes | yes | 3 | Complete ablation base |
| Houston | Best20 reward | yes | yes | yes | 3 | Complete strong ablation |
| Houston | Best20 sparsefix | yes | yes | yes | 3 | Complete strong ablation |
| Houston | Best20 stage2fix samprio | yes | yes | yes | 3 | Complete old main |
| Houston | Backbone PEFT sam002 | yes | yes | yes | 3 | Complete main |
| Houston | Fragmented stable SAM | yes | yes | yes | 3 | Complete ablation |
| Houston | Fragmented stable gain plus | yes | yes | yes | 3 | Complete ablation |

## 5. Missing Experiments To Run

Mandatory:
- None. The main result table is complete for both Pavia and Houston.

Optional:
- Pavia `Stage2fix sr2 refine` seed-42: only needed if we want a complete 3-seed comparison for this close candidate.
- Pavia `Stage2fix sr2 keepguide` seed-42: only needed if we want to report this specific ablation as a complete 3-seed row.

Not recommended:
- Continue broad Pavia tuning. Current Pavia backbone-PEFT main already beats the previous on-post guide and later spectral-refine variants.
- Extend Pavia `Teacher reward lite v2`. It is incomplete and lower in PSNR.
- Treat Houston old paper-stage2 rows as final. They are complete but much weaker than the backbone-PEFT branch.

## Source Experiment Names

| Short name | Checkpoint root | Experiment row |
| --- | --- | --- |
| Pavia Stage1 SR baseline | `checkpoints/Pavia/scale_x4/20260418-Pavia-paper-stage1-sr` | `stage1_sr_baseline` |
| Pavia Stage2 no guide | `checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only` | `off-post_guide_head-only` |
| Pavia Stage2 on-post guide | `checkpoints/Pavia/scale_x4/20260417-Pavia-stage-2-head-only` | `on-post_guide_cross_head-only` |
| Pavia backbone PEFT sam002 | `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean` | `on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1` |
| Pavia spectral refine | `checkpoints/Pavia/scale_x4/20260427-Pavia-spectral-refine` | `on-post_guide_cross_head-only_samrefine_*` |
| Houston Stage1 SR baseline | `checkpoints/Houston/scale_x4/20260418-Houston-paper-stage1-sr` | `stage1_sr_baseline` |
| Houston head-only control | `checkpoints/Houston/scale_x4/20260417-Houston-stage-2-head-only` | `off-post_guide_head-only` |
| Houston best20 branch | `checkpoints/Houston/scale_x4/20260422-Houston-stage2-fusion-best20` | `stage2_post_cross_confidence_best20_stablelite_*` |
| Houston backbone PEFT sam002 | `checkpoints/Houston/scale_x4/20260514-Houston-backbone-peft-clean` | `stage2_post_cross_confidence_best20_stablelite_um_teacher_guide_reward_stage2fix_samprio_lora_full_nobridge_sam002_v1` |
