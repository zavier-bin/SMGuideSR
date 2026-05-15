#!/usr/bin/env python3

import argparse
from pathlib import Path

from ruamel.yaml import YAML


PROFILES = {
    "teacher_guide_reward_lite": {
        "Dataset": {
            "normalize_mode": "none",
            "normalize_reference": "lr",
            "normalize_low_percentile": 1.0,
            "normalize_high_percentile": 99.0,
            "normalize_per_channel": True,
            "normalize_clamp": True,
        },
        "Network": {
            "use_guide_confidence": True,
            "guide_confidence_detach": True,
            "guide_confidence_floor": 0.1,
            "guide_max_residual_ratio": 0.3,
            "guide_detach_um": True,
            "detach_um_backbone": True,
            "post_guide_use_selective_gate": False,
        },
        "Training": {
            "um_lr_ratio_stage2": 0.02,
            "tune_um_in_stage2": True,
            "um_sparse_w": 0.003,
            "um_aux_hr_w": 0.10,
            "um_abundance_consistency_w": 0.01,
            "um_hr_branch": True,
            "um_hr_loss_w": 0.3,
            "use_quarter_hr_consistency": True,
            "guide_lr_ratio": 1.2,
            "stage2_unfreeze_um_epoch": 15,
            "stage2_guide_warmup_epochs": 5,
            "stage2_guide_init_scale": 0.2,
            "guide_lowconf_w": 0.0,
            "guide_residual_w": 0.005,
            "guide_advantage_w": 0.3,
            "guide_advantage_margin": 0.0,
            "guide_sam_advantage_w": 0.1,
            "guide_sam_advantage_margin": 0.0,
            "train_num_workers": 0,
            "val_num_workers": 0,
        },
    },
    "generalize_ssim": {
        "Network": {
            "guide_detach_um": False,
            "detach_um_backbone": True,
            "use_guide_confidence": True,
            "guide_confidence_detach": True,
            "guide_confidence_floor": 0.05,
            "guide_max_residual_ratio": 0.0,
            "post_guide_use_selective_gate": False,
        },
        "Training": {
            "sr_ssim_w": 0.05,
            "train_num_workers": 0,
            "val_num_workers": 0,
            "guide_lowconf_w": 0.0,
            "guide_residual_w": 0.005,
            "guide_advantage_w": 0.3,
            "guide_advantage_margin": 0.0,
            "guide_sam_advantage_w": 0.1,
            "guide_sam_advantage_margin": 0.0,
            "um_aux_hr_w": 0.0,
            "um_abundance_consistency_w": 0.0,
            "um_hr_branch": False,
            "use_quarter_hr_consistency": False,
        },
    },
    "generalize_ssim_lr12": {
        "Network": {
            "guide_detach_um": False,
            "detach_um_backbone": True,
            "use_guide_confidence": True,
            "guide_confidence_detach": True,
            "guide_confidence_floor": 0.05,
            "guide_max_residual_ratio": 0.0,
            "post_guide_use_selective_gate": False,
        },
        "Training": {
            "sr_ssim_w": 0.05,
            "train_num_workers": 0,
            "val_num_workers": 0,
            "guide_lr_ratio": 1.2,
            "guide_lowconf_w": 0.0,
            "guide_residual_w": 0.005,
            "guide_advantage_w": 0.3,
            "guide_advantage_margin": 0.0,
            "guide_sam_advantage_w": 0.1,
            "guide_sam_advantage_margin": 0.0,
            "um_aux_hr_w": 0.0,
            "um_abundance_consistency_w": 0.0,
            "um_hr_branch": False,
            "use_quarter_hr_consistency": False,
        },
    },
    "generalize_ssim_lr12_sr2": {
        "Network": {
            "guide_detach_um": False,
            "detach_um_backbone": True,
            "use_guide_confidence": True,
            "guide_confidence_detach": True,
            "guide_confidence_floor": 0.05,
            "guide_max_residual_ratio": 0.0,
            "post_guide_use_selective_gate": False,
        },
        "Training": {
            "sr_ssim_w": 0.05,
            "train_num_workers": 0,
            "val_num_workers": 0,
            "sr_loss_weight": 2.0,
            "guide_lr_ratio": 1.2,
            "guide_lowconf_w": 0.0,
            "guide_residual_w": 0.005,
            "guide_advantage_w": 0.3,
            "guide_advantage_margin": 0.0,
            "guide_sam_advantage_w": 0.1,
            "guide_sam_advantage_margin": 0.0,
            "um_aux_hr_w": 0.0,
            "um_abundance_consistency_w": 0.0,
            "um_hr_branch": False,
            "use_quarter_hr_consistency": False,
        },
    },
    "um_teacher_guide_reward": {
        "Training": {
            "um_lr_ratio_stage2": 0.02,
            "tune_um_in_stage2": True,
            "um_aux_hr_w": 0.15,
            "um_abundance_consistency_w": 0.03,
            "um_hr_branch": True,
            "um_hr_loss_w": 0.5,
            "use_quarter_hr_consistency": True,
            "guide_lr_ratio": 1.0,
            "stage2_unfreeze_um_epoch": 15,
            "stage2_guide_warmup_epochs": 5,
            "stage2_guide_init_scale": 0.2,
            "guide_residual_w": 0.005,
            "guide_advantage_w": 0.3,
            "guide_sam_advantage_w": 0.1,
        },
    },
    "um_teacher_guide_reward_sparsefix": {
        "Network": {
            "guide_confidence_floor": 0.1,
        },
        "Training": {
            "um_lr_ratio_stage2": 0.02,
            "tune_um_in_stage2": True,
            "um_sparse_w": 0.003,
            "um_aux_hr_w": 0.10,
            "um_abundance_consistency_w": 0.01,
            "um_hr_branch": True,
            "um_hr_loss_w": 0.3,
            "use_quarter_hr_consistency": True,
            "guide_lr_ratio": 1.2,
            "stage2_unfreeze_um_epoch": 15,
            "stage2_guide_warmup_epochs": 5,
            "stage2_guide_init_scale": 0.2,
            "guide_lowconf_w": 0.0,
            "guide_residual_w": 0.005,
            "guide_advantage_w": 0.3,
            "guide_sam_advantage_w": 0.1,
        },
    },
    "um_teacher_guide_reward_conf_floor01": {
        "Network": {
            "guide_confidence_floor": 0.1,
        },
    },
    "um_teacher_guide_reward_lowconf0": {
        "Training": {
            "guide_lowconf_w": 0.0,
        },
    },
    "um_teacher_guide_reward_guide_lr12": {
        "Training": {
            "guide_lr_ratio": 1.2,
        },
    },
    "um_teacher_guide_reward_conf_floor01_lowconf0": {
        "Network": {
            "guide_confidence_floor": 0.1,
        },
        "Training": {
            "guide_lowconf_w": 0.0,
        },
    },
    "selective_gate": {
        "Network": {
            "post_guide_use_selective_gate": True,
            "post_guide_selective_gate_init_bias": -2.0,
        },
    },
    "stable_gain": {
        "Network": {
            "guide_confidence_floor": 0.0,
            "guide_max_residual_ratio": 0.35,
        },
        "Training": {
            "train_num_workers": 0,
            "val_num_workers": 0,
            "tune_um_in_stage2": False,
            "guide_lr_ratio": 1.0,
            "stage2_detach_guide_epochs": 5,
            "stage2_unfreeze_um_epoch": 10,
            "stage2_guide_warmup_epochs": 5,
            "stage2_guide_init_scale": 0.2,
            "guide_lowconf_w": 0.1,
            "guide_residual_w": 0.01,
            "guide_advantage_w": 0.5,
            "guide_advantage_margin": 0.0,
            "guide_sam_advantage_w": 0.1,
            "guide_sam_advantage_margin": 0.0,
        },
    },
    "stable_gain_plus": {
        "Network": {
            "guide_confidence_floor": 0.0,
            "guide_max_residual_ratio": 0.45,
        },
        "Training": {
            "train_num_workers": 0,
            "val_num_workers": 0,
            "tune_um_in_stage2": False,
            "guide_lr_ratio": 1.5,
            "stage2_detach_guide_epochs": 5,
            "stage2_unfreeze_um_epoch": 10,
            "stage2_guide_warmup_epochs": 5,
            "stage2_guide_init_scale": 0.3,
            "guide_lowconf_w": 0.1,
            "guide_residual_w": 0.005,
            "guide_advantage_w": 1.0,
            "guide_advantage_margin": 0.0,
            "guide_sam_advantage_w": 0.2,
            "guide_sam_advantage_margin": 0.0,
        },
    },
    "stable_sam": {
        "Network": {
            "guide_confidence_floor": 0.0,
            "guide_max_residual_ratio": 0.30,
        },
        "Training": {
            "train_num_workers": 0,
            "val_num_workers": 0,
            "tune_um_in_stage2": False,
            "guide_lr_ratio": 0.8,
            "stage2_detach_guide_epochs": 8,
            "stage2_unfreeze_um_epoch": 10,
            "stage2_guide_warmup_epochs": 8,
            "stage2_guide_init_scale": 0.1,
            "guide_lowconf_w": 0.15,
            "guide_residual_w": 0.02,
            "guide_advantage_w": 0.5,
            "guide_advantage_margin": 0.0,
            "guide_sam_advantage_w": 0.35,
            "guide_sam_advantage_margin": 0.0,
        },
    },
}


def infer_stage1_um_best_dir(src_path: Path) -> Path:
    parts = src_path.resolve().parts
    try:
        config_index = parts.index("config")
    except ValueError as exc:
        raise ValueError(f"无法从路径推断 config 根目录: {src_path}") from exc

    if len(parts) < config_index + 4:
        raise ValueError(f"配置路径层级不足，无法推断数据集/scale: {src_path}")

    project_root = Path(*parts[:config_index])
    dataset = parts[config_index + 1]
    scale = parts[config_index + 2]
    seed = src_path.parent.name

    checkpoint_root = project_root / "checkpoints" / dataset / scale
    candidates = sorted(
        path.parent
        for path in checkpoint_root.glob(f"*stage1-um*/{seed}/best/_um_stream_best.pth")
    )
    if not candidates:
        raise FileNotFoundError(
            f"未找到 stage1-um best checkpoint: dataset={dataset}, scale={scale}, seed={seed}"
        )
    return candidates[-1]


def apply_profile(config, profile_name):
    profile = PROFILES[profile_name]
    for section_name, overrides in profile.items():
        section = config.setdefault(section_name, {})
        for key, value in overrides.items():
            section[key] = value


def apply_hybrid_um_init(config, src_path: Path):
    best_dir = infer_stage1_um_best_dir(src_path)
    training = config.setdefault("Training", {})
    training["load_um_head_path"] = str(best_dir / "_um_stream_best.pth")
    training["load_um_neck_path"] = str(best_dir / "_um_neck_best.pth")


def build_output_path(src_path: Path, profile_name: str) -> Path:
    return src_path.with_name(f"{src_path.stem}_{profile_name}.yaml")


def main():
    parser = argparse.ArgumentParser(description="Create stage2 YAML variants.")
    parser.add_argument(
        "--profile",
        choices=sorted(list(PROFILES.keys()) + ["hybrid_um_init"]),
        required=True,
    )
    parser.add_argument("sources", nargs="+", help="Source YAML files")
    args = parser.parse_args()

    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096

    for source in args.sources:
        src_path = Path(source).resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"source yaml not found: {src_path}")

        with src_path.open("r", encoding="utf-8") as f:
            config = yaml.load(f)

        if args.profile == "hybrid_um_init":
            apply_hybrid_um_init(config, src_path)
        else:
            apply_profile(config, args.profile)
        out_path = build_output_path(src_path, args.profile)
        with out_path.open("w", encoding="utf-8") as f:
            yaml.dump(config, f)
        print(out_path)


if __name__ == "__main__":
    main()
