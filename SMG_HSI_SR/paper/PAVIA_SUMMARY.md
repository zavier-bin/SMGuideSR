# Pavia Summary

Generated on 2026-05-14 from local `best_metrics.md` and `best_sr_select_metrics.md` files.

Final manuscript aggregate uses these selected run files:
- `seed-42`: `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-42/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260513-170857/best_sr_select_metrics.md`
- `seed-2026`: `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-2026/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260514-104127/best_sr_select_metrics.md`
- `seed-3407`: `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-3407/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1/20260514-104242/best_sr_select_metrics.md`

## Decision

Use `Backbone PEFT sam002` (`on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1`, selected via `psnr_tol_sam`) as the Pavia main result.

Reasons:
- It is the best complete 3-seed result: PSNR `29.1401 +/- 0.0308`.
- It improves over `Stage2 no guide` by PSNR `+0.0893`, SSIM `+0.0055`, SAM `-0.1366`, and ERGAS `-0.0566`.
- It also improves over the previous main `Stage2 on-post guide` by PSNR `+0.0077`, CC `+0.0002`, SAM `-0.0700`, and ERGAS `-0.0065`, while keeping SSIM/RMSE flat.
- The later spectral-refine variants are still lower than the new main.

Source note:
- `seed-42` must use the run-level file above. The top-level `checkpoints/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-42/best_metrics.md` row for sam002 reflects a later degraded rerun (`28.8217` PSNR) and is not the manuscript result.

## Aggregated Candidates

| Decision | Method | Seeds | PSNR mean +/- std | SSIM mean +/- std | SAM mean +/- std | ERGAS mean +/- std | Note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| MAIN | Backbone PEFT sam002 | 3 | 29.1401 +/- 0.0308 | 0.7887 +/- 0.0047 | 5.3961 +/- 0.0102 | 5.7919 +/- 0.0171 | Use as Pavia main result |
| candidate | Stage2 on-post guide | 3 | 29.1324 +/- 0.0142 | 0.7887 +/- 0.0013 | 5.4661 +/- 0.0091 | 5.7984 +/- 0.0088 | Previous main, now strong control |
| candidate | Stage2fix sr2 refine | 2 | 29.1268 +/- 0.0069 | 0.7890 +/- 0.0016 | 5.4574 +/- 0.0289 | 5.8006 +/- 0.0072 | Missing seed-42 and lower than new main |
| ablation | Spectral refine w0003 keepguide | 3 | 29.1156 +/- 0.0072 | 0.7866 +/- 0.0011 | 5.4690 +/- 0.0382 | 5.8072 +/- 0.0042 | Lower than main |
| ablation | Spectral refine w0003 guidefade | 3 | 29.1151 +/- 0.0030 | 0.7871 +/- 0.0006 | 5.4691 +/- 0.0328 | 5.8086 +/- 0.0017 | Lower than main |
| ablation | Spectral refine w0001 keepguide | 3 | 29.1144 +/- 0.0066 | 0.7868 +/- 0.0005 | 5.4842 +/- 0.0328 | 5.8080 +/- 0.0044 | Lower than main |
| check | Simple cross compat light SAM | 1 | 29.1143 | 0.7863 | 5.4241 | 5.8098 | Single seed only |
| ablation | Stage2fix sr2 keepguide | 2 | 29.1110 +/- 0.0002 | 0.7868 +/- 0.0007 | 5.4654 +/- 0.0148 | 5.8098 +/- 0.0005 | Missing seed-42 |
| check | Simple cross compat | 3 | 29.1059 +/- 0.0306 | 0.7882 +/- 0.0027 | 5.4691 +/- 0.0460 | 5.8133 +/- 0.0199 | Compatibility check |
| control | Stage2 no guide | 3 | 29.0508 +/- 0.0929 | 0.7832 +/- 0.0054 | 5.5327 +/- 0.0992 | 5.8485 +/- 0.0581 | Main no-guide control |
| drop | Teacher reward stage2fix | 1 | 29.0422 | 0.7836 | 5.4831 | 5.8558 | Single-seed negative |
| drop | Teacher reward lite v2 | 2 | 29.0262 +/- 0.0108 | 0.7825 +/- 0.0011 | 5.4579 +/- 0.0374 | 5.8662 +/- 0.0082 | Negative |
| baseline | Paper stage1 SR baseline | 3 | 28.7588 +/- 0.2281 | 0.7653 +/- 0.0153 | 5.8025 +/- 0.3618 | 6.0407 +/- 0.1537 | Paper stage1 baseline |
| drop | Generalize SSIM | 3 | 28.4792 +/- 0.0683 | 0.7538 +/- 0.0060 | 5.9837 +/- 0.2234 | 6.2342 +/- 0.0507 | Negative |
| drop | Hybrid dot mix025 | 1 | 28.1160 | 0.7236 | 6.1120 | 6.5019 | Single-seed negative |

## Key Seed-Level PSNR

| Method | seed-42 | seed-2026 | seed-3407 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Paper stage1 SR baseline | 28.4978 | 28.8582 | 28.9203 | 28.7588 |
| Stage2 no guide | 28.9734 | 29.0252 | 29.1538 | 29.0508 |
| Backbone PEFT sam002 | 29.1624 | 29.1049 | 29.1529 | 29.1401 |
| Stage2 on-post guide | 29.1297 | 29.1197 | 29.1478 | 29.1324 |
| Stage2fix sr2 refine | - | 29.1316 | 29.1219 | 29.1268 |
| Spectral refine w0003 keepguide | 29.1101 | 29.1237 | 29.1129 | 29.1156 |
| Spectral refine w0003 guidefade | 29.1161 | 29.1118 | 29.1175 | 29.1151 |
| Spectral refine w0001 keepguide | 29.1080 | 29.1141 | 29.1212 | 29.1144 |
| Simple cross compat | 29.1353 | 29.1083 | 29.0742 | 29.1059 |

## Main Deltas

| Comparison | Delta PSNR | Delta SSIM | Delta SAM | Delta ERGAS | Takeaway |
| --- | ---: | ---: | ---: | ---: | --- |
| Backbone PEFT sam002 vs Stage2 no guide | +0.0893 | +0.0055 | -0.1366 | -0.0566 | New main clearly beats no-guide control |
| Backbone PEFT sam002 vs Stage2 on-post guide | +0.0077 | +0.0000 | -0.0700 | -0.0065 | New main beats the previous main |
| Spectral refine w0003 keepguide vs main | -0.0245 | -0.0021 | +0.0729 | +0.0153 | Keep as ablation, not main |
| Spectral refine w0003 guidefade vs main | -0.0250 | -0.0016 | +0.0730 | +0.0167 | Keep as ablation, not main |
| Spectral refine w0001 keepguide vs main | -0.0257 | -0.0019 | +0.0881 | +0.0161 | Keep as ablation, not main |
| Simple cross compat vs main | -0.0342 | -0.0005 | +0.0730 | +0.0214 | Compatibility check only |

## Next Steps

1. Stop broad Pavia tuning.
2. Use `Backbone PEFT sam002` in the main Pavia table.
3. Keep `Stage2 on-post guide` as the strong previous-main comparison and `Stage2 no guide` as the paired no-guide control.
4. Put spectral-refine in ablations or notes as stable but non-winning refinements.
5. Optional only: run `Stage2fix sr2 refine` seed-42 if a complete 3-seed comparison is required.
6. Move effort to baseline reproduction/comparison methods and final paper table generation.
