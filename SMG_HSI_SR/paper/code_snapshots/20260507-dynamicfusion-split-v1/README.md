Snapshot: `20260507-dynamicfusion-split-v1`

Purpose:
- Preserve the current code state for the dynamic-fusion ablation round.
- This snapshot covers:
  - `SR-only` dynamic fusion toggle
  - `UM-only` multiscale fusion toggle
  - the earlier `both-on` dynamic fusion implementation that is now controlled by config flags

Included source files:
- `model/config.py`
- `model/net.py`
- `model/model.py`
- `model/sr_net.py`
- `model/um_net.py`

Included configs:
- `config/Pavia/scale_x4/20260507-Pavia-dynamicfusion-best/seed-2026/on-post_guide_cross_head-only_dynamicfusion_v1.yaml`
- `config/Pavia/scale_x4/20260507-Pavia-dynamicfusion-split/seed-2026/on-post_guide_cross_head-only_sr-only_v1.yaml`
- `config/Pavia/scale_x4/20260507-Pavia-dynamicfusion-split/seed-2026/on-post_guide_cross_head-only_um-only_v1.yaml`
- `config/Houston/scale_x4/20260507-Houston-dynamicfusion-best/seed-2026/stage2_post_cross_confidence_best20_stablelite_um_teacher_guide_reward_stage2fix_samprio_dynamicfusion_v1.yaml`

Included queue files:
- `scripts/queues/20260507_pavia_dynamicfusion_best_seed2026.txt`
- `scripts/queues/20260507_pavia_sr_only_seed2026.txt`
- `scripts/queues/20260507_pavia_um_only_seed2026.txt`
- `scripts/queues/20260507_houston_dynamicfusion_best_seed2026.txt`

Notes:
- This is a file-level snapshot for review and rollback reference.
- It is not intended to be an executable standalone package.
