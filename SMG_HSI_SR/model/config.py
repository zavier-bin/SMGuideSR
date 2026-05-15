#!/usr/bin/env python
# -*- coding: utf-8 -*-

from ruamel.yaml import YAML
yaml = YAML(typ='safe') # 使用安全加载模式
import os
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, is_dataclass

# 为了支持IDE自动补全，创建配置相关的dataclass结构
@dataclass
class TrainingConfig:
    n_scale: int
    maxEpochs: int
    batchsize: int
    device: str
    lr: float
    lr_ratio_stage2: float
    weight_decay: float
    adapter_lr: float
    adapter_weight_decay: float
    lora_lr: float
    lora_weight_decay: float
    neck_lr: float
    neck_weight_decay: float
    lr_policy: str
    lr_decay_gamma: float
    lr_decay_patience: int
    seed: int
    use_multi_gpu: bool
    test_freq: int
    if_save_epoch: bool
    save_epoch_freq: int
    um_lr: float = 1e-4
    um_weight_decay: float = 1e-4
    um_lr_ratio_stage2: float = 0.05
    tune_um_in_stage2: bool = False
    um_loss_weight: float = 1.0
    sr_loss_weight: float = 1.0
    um_recon_w: float = 1.0
    um_sparse_w: float = 1e-3
    um_endmember_tv_w: float = 1e-4
    um_aux_hr_w: float = 0.0
    um_abundance_consistency_w: float = 0.0
    um_hr_branch: bool = False
    um_hr_loss_w: float = 1.0
    use_quarter_hr_consistency: bool = False
    quarter_hr_patch_size: int = 16
    use_uncertainty_weighting: bool = False
    pre_epoch: int = 0
    load_pre: bool = False
    load_pre_path: str = None
    load_sr_head_path: str = None
    load_um_head_path: str = None
    load_sr_neck_path: str = None
    load_um_neck_path: str = None
    load_backbone_path: str = None
    optimizer_layout: str = "fragmented"
    backbone_lr: float = 1e-5
    backbone_weight_decay: float = 1e-8
    backbone_misc_lr: Optional[float] = None
    backbone_misc_weight_decay: Optional[float] = None
    patch_embed_lr: Optional[float] = None
    patch_embed_weight_decay: Optional[float] = None
    stage2_detach_guide_epochs: int = 0
    stage2_unfreeze_um_epoch: int = 0
    guide_lowconf_w: float = 0.0
    guide_residual_w: float = 0.0
    guide_advantage_w: float = 0.0
    guide_advantage_margin: float = 0.0
    guide_sam_advantage_w: float = 0.0
    guide_sam_advantage_margin: float = 0.0
    guide_lr_ratio: float = 1.0
    stage2_guide_warmup_epochs: int = 0
    stage2_guide_init_scale: float = 1.0
    train_num_workers: int = 8
    val_num_workers: int = 1
    sr_ssim_w: float = 0.0
    sr_ssim_window_size: int = 11
    sr_ssim_data_range: float = 1.0
    sr_sam_w: float = 0.0
    sr_gradient_w: float = 0.0
    sr_select_mode: str = "psnr"
    sr_select_psnr_tolerance: float = 0.0


@dataclass
class TestingConfig:
    gpu_memory_test: bool
    use_cpu_test: bool
    set_visdom: bool
    set_scalar: bool
    set_guide: bool = False

@dataclass
class DatasetConfig:
    data_set_root_path: str
    dataset_name: str = None
    n_colors: int = None
    n_classes: int = None
    show_channel: List[int] = None
    concat_direction: str = None
    normalize_mode: str = "none"
    normalize_reference: str = "lr"
    normalize_low_percentile: float = 1.0
    normalize_high_percentile: float = 99.0
    normalize_per_channel: bool = True
    normalize_clamp: bool = True
    allow_pretrained_input_rescale: bool = False

    def __post_init__(self):
        colors_mapping = {
            'Houston': 48, 'Pavia': 102, 'Chikusei': 128,
            'Washington': 191, 'CAVE': 31, 'Harvard': 31, "OHID-1-2":32
        }
        self.n_colors = colors_mapping.get(self.dataset_name, 32)

        classes_mapping = {
            'Pavia': 10, 'Houston': 21, 'Indian_pines': 17,
            'Salinas': 17, 'KSC': 14, 'Botswana': 15
        }
        self.n_classes = classes_mapping.get(self.dataset_name, 10) # Default to 10 (Pavia with background)
        show_channel_map = {'Houston':[29, 26, 19], 'Pavia':[64, 27, 0], 'Chikusei':[70, 100, 36], 'Washington':[], 'CAVE':[], 'Harvard': [29,26,19]}
        self.show_channel = show_channel_map.get(self.dataset_name, [])

        if self.concat_direction is None:
            concat_map = {'Pavia': 'vertical', 'Houston': 'horizontal'}
            self.concat_direction = concat_map.get(self.dataset_name, 'vertical')

@dataclass
class NetworkConfig:
    backbone_title: str
    backbone_size: str
    freeze_backbone: bool
    load_backbone: bool
    backbone_weight_path: str
    patch_size: int
    fusion: bool
    after_adapter:bool = False
    after_vit_depth: int = 2
    lora_alpha: float = 8.0
    embed_dim: int = None
    use_sspm: bool = False
    use_layer_adapter: bool = False
    use_meta_adapter: bool = False
    use_bridge_adapter: bool = False
    use_um_guide: bool = False
    use_post_um_guide: bool = False
    use_pre_um_guide: bool = False
    post_guide_use_film: bool = True
    post_guide_use_spade: bool = True
    post_guide_use_cross_attn: bool = True
    post_guide_use_endmember_attn: bool = False
    post_guide_use_spatial_gate: bool = True
    post_guide_use_gate: bool = False
    post_guide_use_selective_gate: bool = False
    post_guide_gate_init: float = 1.0
    post_guide_selective_gate_init_bias: float = -2.0

    pre_guide_use_spat_film: bool = True
    pre_guide_use_spat_spade: bool = True
    pre_guide_use_endmember_attn: bool = False
    pre_guide_use_gate: bool = False
    pre_guide_gate_init: float = 1.0
    pre_endmember_warmup_epochs: int = 0
    pre_endmember_warmup_type: str = 'linear'
    pre_endmember_res_scale_init: float = 1.0

    post_endmember_warmup_epochs: int = 0
    post_endmember_warmup_type: str = 'linear'
    post_endmember_res_scale_init: float = 1.0
    n_end:int = 10
    use_lora: bool = False
    lora_rank: int = 4
    lora_dropout: float = 0.0
    lora_target_modules: Union[str, List[str], None] = None
    num_tokens: int = 100
    tune_layer: Optional[List[int]] = None
    lora_tune_layer: Optional[List[int]] = None
    layer_adapter_tune_layer: Optional[List[int]] = None
    bridge_tune_layer: Optional[List[int]] = None
    enable_sr: bool = False
    f_dim: int = 128
    enable_um: bool = False
    backbone_eval: bool = False
    bridge_alpha_spat: float = 1.0
    bridge_alpha_spec: float = 0.0
    bridge_init_scale_spat: float = 0.1
    bridge_init_scale_spec: float = 0.02
    guide_detach_um: bool = True
    use_guide_confidence: bool = False
    guide_confidence_detach: bool = True
    guide_confidence_floor: float = 0.05
    guide_confidence_mode: str = "abundance"
    guide_confidence_temperature: float = 4.0
    guide_confidence_bias: float = 0.0
    guide_confidence_similarity_mix: float = 1.0
    guide_max_residual_ratio: float = 0.0
    use_dynamic_sr_fusion: bool = False
    dynamic_sr_fusion_last_k: int = 4
    dynamic_sr_fusion_use_local: bool = True
    dynamic_sr_fusion_mix_init_logit: float = -4.0
    use_sr_tail_refine: bool = False
    sr_tail_refine_last_k: int = 2
    sr_tail_refine_hidden_ratio: float = 1.0
    sr_tail_refine_use_local_router: bool = True
    sr_tail_refine_mix_init_logit: float = -2.0
    use_aux_residual_head: bool = False
    aux_residual_head_last_k: int = 2
    aux_residual_head_alpha_init: float = 0.0
    aux_residual_head_max_ratio: float = 0.03
    aux_residual_head_hidden_ratio: float = 1.0
    use_multiscale_um_fusion: bool = False
    neck_adapter_last_k: int = 1
    use_neck_weighted_last_fusion: bool = False
    neck_weighted_last_k: int = 2
    neck_weighted_last_init_last_bias: float = 2.0
    use_neck_last2_residual: bool = False
    neck_last2_residual_init_scale: float = 0.1
    pre_guide_last_k: int = 0
    detach_um_backbone: bool = False
    um_input: str = 'lr'
    freeze_patch_embed_in_stage2: bool = False

    def __post_init__(self):
        if self.backbone_title == 'HyperSIGMA' and self.embed_dim is None:
            size_to_embed = {
                'base': 768,
                'large': 1024,
                'huge': 1280
            }
            self.embed_dim = size_to_embed.get(self.backbone_size, 768)

@dataclass
class Config:
    """配置类，支持通过点表示法访问JSON配置，并支持IDE自动补全"""
    config_path: str = None  # 配置文件路径
    Training: Optional[TrainingConfig] = None
    Testing: Optional[TestingConfig] = None
    Dataset: Optional[DatasetConfig] = None
    Network: Optional[NetworkConfig] = None

    def __post_init__(self):
        # 只加载配置文件，不设置默认值
        if self.config_path:
            self._load_config()

    def _load_config(self) -> None:
        """加载配置文件"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.load(f)

        network_data = config_data.get('Network')
        if network_data is not None:
            legacy_pre_spec_attn = network_data.pop('pre_guide_use_spec_attn', None)
            if legacy_pre_spec_attn is not None:
                network_data['pre_guide_use_endmember_attn'] = bool(
                    network_data.get('pre_guide_use_endmember_attn', False) or legacy_pre_spec_attn
                )

            legacy_field_aliases = {
                'pre_ea_warmup_epochs': 'pre_endmember_warmup_epochs',
                'pre_ea_warmup_type': 'pre_endmember_warmup_type',
                'pre_ea_res_scale_init': 'pre_endmember_res_scale_init',
                'post_ea_warmup_epochs': 'post_endmember_warmup_epochs',
                'post_ea_warmup_type': 'post_endmember_warmup_type',
                'post_ea_res_scale_init': 'post_endmember_res_scale_init',
            }
            for legacy_key, new_key in legacy_field_aliases.items():
                if legacy_key in network_data and new_key not in network_data:
                    network_data[new_key] = network_data.pop(legacy_key)

        # 完全重新创建对象而不是更新现有对象
        if 'Training' in config_data:
            self.Training = TrainingConfig(**config_data['Training'])
        if 'Dataset' in config_data:
            self.Dataset = DatasetConfig(**config_data['Dataset'])
        if 'Testing' in config_data:
            self.Testing = TestingConfig(**config_data['Testing'])
        if 'Network' in config_data:
            self.Network = NetworkConfig(**config_data['Network'])



    def to_dict(self) -> Dict[str, Any]:
        """
        将配置转换回字典

        Returns:
            原始配置字典
        """
        result = {}
        for key, value in self.__dict__.items():
            if key != 'config_path':  # 排除非配置属性
                if hasattr(value, '__dict__'):
                    result[key] = {k: v for k, v in value.__dict__.items()}
                else:
                    result[key] = value
        return result

    def to_dict(self) -> Dict[str, Any]:
        """
        将配置转换回字典，递归处理所有嵌套对象

        Returns:
            原始配置字典
        """
        def convert_value(value: Any) -> Any:
            """递归转换值"""
            if value is None:
                return None
            elif is_dataclass(value):
                # 处理 dataclass 对象
                return {k: convert_value(v) for k, v in value.__dict__.items()}
            elif isinstance(value, list):
                # 处理列表
                return [convert_value(item) for item in value]
            elif isinstance(value, dict):
                # 处理字典
                return {k: convert_value(v) for k, v in value.items()}
            elif hasattr(value, 'to_dict') and callable(getattr(value, 'to_dict')):
                # 处理有 to_dict() 方法的对象
                return value.to_dict()
            elif hasattr(value, '__dict__'):
                # 处理其他有 __dict__ 属性的对象
                return convert_value(value.__dict__)
            else:
                # 基本类型直接返回
                return value

        result = {}
        for key, value in self.__dict__.items():
            if key != 'config_path':  # 排除非配置属性
                result[key] = convert_value(value)
        return result

    def save(self, save_path: Optional[str] = None) -> None:
        """
        保存配置到文件

        Args:
            save_path: 保存路径，默认为原配置文件路径
        """
        save_path = save_path or self.config_path
        if not save_path:
            raise ValueError("未指定保存路径")

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)
            print(f"配置已保存到: {save_path}")
        except Exception as e:
            raise Exception(f"保存配置文件时出错: {str(e)}")


def load_config(config_path: str) -> Config:
    """
    加载配置文件的便捷函数

    Args:
        config_path: 配置文件路径

    Returns:
        Config实例
    """
    config = Config()
    config.config_path = config_path
    config._load_config()
    return config


# 示例用法
if __name__ == "__main__":
    pass
