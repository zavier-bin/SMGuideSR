# Experiment Status

Updated on 2026-05-14.

## 一句话结论

现在主结果可以定了。Pavia 和 Houston 都已经有完整三 seed 的 backbone-PEFT 主结果，下一步应该转到论文总表、对比算法和图表整理。

## 现在主结果用哪两个

| Dataset | Main result to use | Seeds | PSNR | SSIM | SAM | ERGAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pavia | `Backbone PEFT sam002` | 3 | 29.1401 +/- 0.0308 | 0.7887 +/- 0.0047 | 5.3961 +/- 0.0102 | 5.7919 +/- 0.0171 |
| Houston | `Backbone PEFT sam002` | 3 | 39.3979 +/- 0.0102 | 0.8941 +/- 0.0003 | 1.6744 +/- 0.0049 | 2.1675 +/- 0.0029 |

## Pavia 怎么处理

Pavia 结论：主结果切到 `Backbone PEFT sam002`，旧 `Stage2 on-post guide` 退成强对照/旧主线。

| Role | Method | What it means |
| --- | --- | --- |
| Main result | `Backbone PEFT sam002` | 放主表 |
| Strong control | `Stage2 on-post guide` | 旧主线，证明新主线确实更强 |
| Control | `Stage2 no guide` | 证明 guide 有用 |
| Ablation | spectral-refine variants | 放消融或备注，不当主结果 |
| Optional | `Stage2fix sr2 refine` seed-42 | 只有想补完整三 seed 时再跑 |

关键数字：
- `Backbone PEFT sam002` 比 `Stage2 no guide` 高 PSNR `+0.0893`，SAM 降低 `0.1366`。
- 它比旧 `Stage2 on-post guide` 再高 PSNR `+0.0077`，SAM 再降低 `0.0700`。
- spectral-refine 仍然低于当前主结果，所以不做主结果。

详细表见 `paper/PAVIA_SUMMARY.md`。

## Houston 怎么处理

Houston 结论：主结果切到 `Backbone PEFT sam002`，旧 `best20 stage2fix samprio` 退成强对照/旧主线。

| Role | Method | Seeds | What it means |
| --- | --- | ---: | --- |
| Main result | `Houston backbone PEFT sam002` | 3 | 当前最强完整三 seed |
| Strong control | `Houston best20 stage2fix samprio` | 3 | 旧主线，和新主线非常接近 |
| Strong ablation | `Houston best20 reward` | 3 | 和主结果很接近 |
| Strong ablation | `Houston best20 sparsefix` | 3 | 也很接近 |
| Control | `Houston head-only off-post` | 3 | 可作为强对照 |
| Old control | old paper stage2 no-guide/confidence/naive | 3 | 分数明显低，别当最终主线 |

关键数字：
- `Houston backbone PEFT sam002` 平均 PSNR `39.3979`。
- 它比旧 `best20 stage2fix samprio` 高 PSNR `+0.0062`，SAM 再降低 `0.0078`。
- 它比 `Houston head-only off-post` 高 PSNR `+0.0561`。
- 它比旧 `paper stage2 no guide` 高 PSNR 仍然超过 `+1.14 dB` 量级。

## 你现在要干嘛

不用自己操作 GPU。

下一步让我做：

1. 生成最终 `Pavia + Houston` 主结果表。
2. 生成 no-guide/control 对照表。
3. 生成消融表。
4. 检查表格里有没有 seed 不齐的方案。
5. 如果有必须补的实验，再单独列出来。

## 当前不建议做的事

- 不建议继续 Pavia/Houston 大规模调参。
- 不建议把 spectral-refine 当 Pavia 主结果。
- 不建议把 Houston 旧 paper mainline 当最终主线。
- 不建议再为了单 seed 峰值改主线，主结果已经按完整三 seed 定下来了。
