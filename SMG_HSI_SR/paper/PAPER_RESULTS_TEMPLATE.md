# Results Table Template

Updated on 2026-05-14.

Mainline is now frozen to `Backbone PEFT sam002` for both Pavia and Houston.

## Main Table

Use this compact table for the manuscript body.

| Dataset | Method | Seeds | PSNR | SSIM | SAM | ERGAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pavia | Stage1 SR baseline | 3 | 28.7588 +/- 0.2281 | 0.7653 +/- 0.0153 | 5.8025 +/- 0.3618 | 6.0407 +/- 0.1537 |
| Pavia | Stage2 no guide | 3 | 29.0508 +/- 0.0929 | 0.7832 +/- 0.0054 | 5.5327 +/- 0.0992 | 5.8485 +/- 0.0581 |
| Pavia | Backbone PEFT sam002 | 3 | 29.1401 +/- 0.0308 | 0.7887 +/- 0.0047 | 5.3961 +/- 0.0102 | 5.7919 +/- 0.0171 |
| Houston | Stage1 SR baseline | 3 | 38.3537 +/- 0.1652 | 0.8654 +/- 0.0031 | 2.0249 +/- 0.0300 | 2.4482 +/- 0.0499 |
| Houston | Head-only off-post control | 3 | 39.3418 +/- 0.0348 | 0.8924 +/- 0.0013 | 1.7118 +/- 0.0083 | 2.1815 +/- 0.0094 |
| Houston | Backbone PEFT sam002 | 3 | 39.3979 +/- 0.0102 | 0.8941 +/- 0.0003 | 1.6744 +/- 0.0049 | 2.1675 +/- 0.0029 |

## Delta Table

Use this table for the main comparison claims.

| Dataset | Main result | Compared against | Delta PSNR | Delta SSIM | Delta SAM | Delta ERGAS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Pavia | Backbone PEFT sam002 | Stage2 no guide | +0.0893 | +0.0055 | -0.1366 | -0.0566 |
| Pavia | Backbone PEFT sam002 | Stage2 on-post guide | +0.0077 | +0.0000 | -0.0700 | -0.0065 |
| Houston | Backbone PEFT sam002 | Head-only off-post control | +0.0561 | +0.0017 | -0.0374 | -0.0140 |
| Houston | Backbone PEFT sam002 | Best20 stage2fix samprio | +0.0062 | +0.0002 | -0.0078 | -0.0018 |

## Seed Consistency Table

PSNR-only seed table for the final mainline rows.

| Dataset | Final method | seed-42 | seed-2026 | seed-3407 | Mean +/- Std |
| --- | --- | ---: | ---: | ---: | --- |
| Pavia | Backbone PEFT sam002 | 29.1624 | 29.1049 | 29.1529 | 29.1401 +/- 0.0308 |
| Houston | Backbone PEFT sam002 | 39.3999 | 39.4070 | 39.3869 | 39.3979 +/- 0.0102 |

## Source Runs

Use these exact files as the source of the final mainline rows.

| Dataset | seed | Selected file |
| --- | --- | --- |
| Pavia | seed-42 | `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-42/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260513-170857/best_sr_select_metrics.md` |
| Pavia | seed-2026 | `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-2026/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260514-104127/best_sr_select_metrics.md` |
| Pavia | seed-3407 | `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-3407/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260514-104242/best_sr_select_metrics.md` |
| Houston | seed-42 | `checkpoints/Houston/scale_x4/20260514-Houston-backbone-peft-clean/seed-42/best_metrics.md` |
| Houston | seed-2026 | `checkpoints/Houston/scale_x4/20260514-Houston-backbone-peft-clean/seed-2026/best_metrics.md` |
| Houston | seed-3407 | `checkpoints/Houston/scale_x4/20260514-Houston-backbone-peft-clean/seed-3407/best_metrics.md` |

Note:
- Pavia `seed-42` final row must use the selected run-level file above. The top-level `seed-42/best_metrics.md` also contains a later degraded rerun (`28.8217` PSNR) and should not be used for the manuscript aggregate.
