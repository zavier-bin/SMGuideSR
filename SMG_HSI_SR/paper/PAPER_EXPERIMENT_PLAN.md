# Paper Mainline Experiment Plan

## Goal

Build a paper-ready story around a stable SR baseline, a stable full model, and a small set of decisive ablations.

## Mainline

1. `Stage1-SR baseline`
2. `Stage1-UM`
3. `Stage2 no-guide`
4. `Stage2 post-cross naive`
5. `Stage2 post-cross confidence`

## Why this mainline

- Avoid large-scale structure search.
- Keep the method story centered on:
  - decoupled pretraining
  - confidence-aware guidance
  - progressive stage2 optimization

## Ablations

1. `No-guide vs naive guide vs confidence guide`
2. `Direct stage2 coupling vs progressive detach/unfreeze`
3. `Fragmented optimizer vs compact branch-wise optimizer`
4. `Guide regularization on/off`

## Datasets and Seeds

- Datasets: `Pavia`, `Houston`
- Seeds: `42`, `2026`, `3407`

## Metrics

- `mpsnr`
- `mssim`
- `msam`
- `mergas`
- Optional supplementary:
  - `UM recon psnr`
  - `abundance entropy`

## Comparison outputs

- Per-dataset merged CSV
- Mean ± std markdown table
- Paired significance test against `stage1_baseline`

## Expected contribution framing

1. A stable two-stage SR/UM training pipeline.
2. A confidence-aware post-cross guidance mechanism.
3. A progressive stage2 optimization strategy that reduces sensitivity.
