# 给师兄的实验汇报

时间：2026-05-14

## 1. 当前结论

Pavia 和 Houston 目前都已经有完整三 seed 的 backbone-PEFT 主结果，主线可以定下来，建议进入表格整理和对比算法阶段，不建议继续大规模补实验。

| Dataset | 建议主结果 | Seeds | PSNR | SSIM | SAM | ERGAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pavia | `Backbone PEFT sam002` | 3 | 29.1401 +/- 0.0308 | 0.7887 +/- 0.0047 | 5.3961 +/- 0.0102 | 5.7919 +/- 0.0171 |
| Houston | `Backbone PEFT sam002` | 3 | 39.3979 +/- 0.0102 | 0.8941 +/- 0.0003 | 1.6744 +/- 0.0049 | 2.1675 +/- 0.0029 |

## 2. Pavia 结果

Pavia 建议主结果切到 `Backbone PEFT sam002`。

| Method | Seeds | PSNR | SSIM | SAM | ERGAS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage1 SR baseline | 3 | 28.7588 +/- 0.2281 | 0.7653 +/- 0.0153 | 5.8025 +/- 0.3618 | 6.0407 +/- 0.1537 |
| Stage2 no guide | 3 | 29.0508 +/- 0.0929 | 0.7832 +/- 0.0054 | 5.5327 +/- 0.0992 | 5.8485 +/- 0.0581 |
| Stage2 on-post guide | 3 | 29.1324 +/- 0.0142 | 0.7887 +/- 0.0013 | 5.4661 +/- 0.0091 | 5.7984 +/- 0.0088 |
| Backbone PEFT sam002 | 3 | 29.1401 +/- 0.0308 | 0.7887 +/- 0.0047 | 5.3961 +/- 0.0102 | 5.7919 +/- 0.0171 |

主要说明：
- `Backbone PEFT sam002` 比 `Stage2 no guide` 高 PSNR `+0.0893`，SAM 降低 `0.1366`。
- 它比旧 `Stage2 on-post guide` 再高 PSNR `+0.0077`，SAM 再降低 `0.0700`。
- 后续补的 spectral-refine 没有超过当前主结果，适合放消融，不建议当主结果。

## 3. Houston 结果

Houston 建议主结果切到 `Backbone PEFT sam002`。

| Method | Seeds | PSNR | SSIM | SAM | ERGAS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage1 SR baseline | 3 | 38.3537 +/- 0.1652 | 0.8654 +/- 0.0031 | 2.0249 +/- 0.0300 | 2.4482 +/- 0.0499 |
| Head-only off-post control | 3 | 39.3418 +/- 0.0348 | 0.8924 +/- 0.0013 | 1.7118 +/- 0.0083 | 2.1815 +/- 0.0094 |
| Best20 stage2fix samprio | 3 | 39.3917 +/- 0.0108 | 0.8939 +/- 0.0004 | 1.6822 +/- 0.0033 | 2.1693 +/- 0.0028 |
| Backbone PEFT sam002 | 3 | 39.3979 +/- 0.0102 | 0.8941 +/- 0.0003 | 1.6744 +/- 0.0049 | 2.1675 +/- 0.0029 |

主要说明：
- `Backbone PEFT sam002` 比强对照 `Head-only off-post control` 高 PSNR `+0.0561`，SAM 降低 `0.0374`。
- 它比旧 `Best20 stage2fix samprio` 再高 PSNR `+0.0062`，SAM 再降低 `0.0078`。
- 旧的 Houston paper-stage2 mainline 分数明显低，不建议作为最终主线。

## 4. 消融结论

Pavia：
- spectral-refine 三个完整变体都低于主结果，放消融即可。
- `Stage2fix sr2 refine` 只有 seed-2026/3407，平均 PSNR `29.1268`，接近但仍低于主结果；可选补 seed-42，不是必须。

Houston：
- `Best20 reward` 和 `Best20 sparsefix` 都是强消融。
- `Best20 stage2fix samprio` 现在退成强对照/旧主线。
- `Backbone PEFT sam002` 是当前 Houston 主结果。
- Fragmented stable SAM / gain plus 比最终主结果低，作为消融或历史探索即可。

## 5. 是否还要补实验

必须补跑：
- 无。Pavia 和 Houston 主表都已经是完整三 seed。

可选补跑：
- Pavia `Stage2fix sr2 refine` seed-42，如果师兄想把这个 close candidate 补成完整三 seed。
- Pavia `Stage2fix sr2 keepguide` seed-42。

不建议继续：
- 不建议继续 Pavia/Houston 大规模调参。
- 不建议把 spectral-refine 当 Pavia 主结果。
- 不建议把 Houston 旧 paper-stage2 mainline 当最终结果。

## 6. YAML 文件

我把本次汇报相关的 yaml 都复制到了：

`paper/shixiong_handoff_20260428/yamls/`

保留了原始相对路径，例如：

`yamls/config/Pavia/scale_x4/20260513-Pavia-backbone-peft-clean/seed-42/on-post_guide_cross_head-only_lora_full_nobridge_sam002_v1.yaml`

`yamls/config/Houston/scale_x4/20260514-Houston-backbone-peft-clean/seed-42/stage2_post_cross_confidence_best20_stablelite_um_teacher_guide_reward_stage2fix_samprio_lora_full_nobridge_sam002_v1.yaml`

完整结果表见：

`paper/FINAL_RESULTS_TABLES.md`
