from matplotlib.pylab import f
import torch
import torch.nn as nn
from .spatial_vit import SpatialVisionTransformer
from .spectral_vit import SpectralVisionTransformer
from typing import Optional, Tuple
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
from .layer_adapter import BridgeAdapter
from .lora import LoRALinear
class HyperSIGMABackbone(nn.Module):
    def __init__(self,
                 in_chans=30,
                 patch_size=2,
                 embed_dim=768,
                 depth=12,
                 num_heads=12,
                 num_tokens=100,
                 model_size='base',
                 use_layer_adapter=False,
                 use_meta_adapter=False,
                 use_bridge_adapter=False,
                 n_end=10,
                 use_lora=False,
                 lora_rank=4,
                 lora_alpha=8.0,
                 lora_dropout=0.0,
                 lora_target_modules=None,
                 tune_layer=None,
                 lora_tune_layer=None,
                 layer_adapter_tune_layer=None,
                 bridge_tune_layer=None,
                 bridge_alpha_spat=1.0,
                 bridge_alpha_spec=0.0,
                 bridge_init_scale_spat=0.1,
                 bridge_init_scale_spec=0.02):
        super().__init__()
        self.loaded_keys = set() # Track loaded keys

        self.embed_dim = embed_dim
        self.use_layer_adapter = use_layer_adapter
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.use_bridge_adapter = use_bridge_adapter
        self.bridge_alpha_spat = bridge_alpha_spat
        self.bridge_alpha_spec = bridge_alpha_spec

        # Configure model size parameters if needed
        if model_size == 'base':
            embed_dim = 768
            depth = 12
            num_heads = 12
            out_indices = [2, 5, 8, 11]
        if model_size == 'large':
            embed_dim = 1024
            depth = 24
            num_heads = 16
            out_indices = [5, 11, 17, 23]
        elif model_size == 'huge':
            embed_dim = 1280
            depth = 32
            num_heads = 16
            out_indices = [7, 15, 23, 31]

        # Calculate tune indices
        def _normalize_indices(raw_indices, label, allow_full_default=False):
            if raw_indices is None:
                return list(range(depth)) if allow_full_default else []
            normalized = sorted({int(idx) for idx in raw_indices})
            invalid = [idx for idx in normalized if idx < 0 or idx >= depth]
            if invalid:
                raise ValueError(f"{label} contains invalid layer indices {invalid} for depth={depth}")
            return normalized

        if tune_layer is not None and len(tune_layer) > 0:
            self.tune_indices = _normalize_indices(tune_layer, 'tune_layer')
            print(f"Sparse Fine-tuning enabled. Tuning layers: {self.tune_indices} (Total {depth} layers)")
        else:
            self.tune_indices = list(range(depth))
            print(f"Full Fine-tuning enabled. Tuning all {depth} layers.")

        self.lora_tune_indices = _normalize_indices(
            lora_tune_layer if lora_tune_layer is not None else self.tune_indices,
            'lora_tune_layer',
            allow_full_default=False,
        )
        legacy_shifted_indices = [idx - 1 for idx in self.tune_indices if idx - 1 >= 0]
        self.layer_adapter_tune_indices = _normalize_indices(
            layer_adapter_tune_layer if layer_adapter_tune_layer is not None else legacy_shifted_indices,
            'layer_adapter_tune_layer',
            allow_full_default=False,
        )
        self.bridge_tune_indices = _normalize_indices(
            bridge_tune_layer if bridge_tune_layer is not None else legacy_shifted_indices,
            'bridge_tune_layer',
            allow_full_default=False,
        )

        if self.use_lora:
            print(f"LoRA fine-tuning layers: {self.lora_tune_indices}")
        if self.use_layer_adapter:
            prefix = "LayerAdapter layers"
            if layer_adapter_tune_layer is None:
                prefix += " (legacy fallback)"
            print(f"{prefix}: {self.layer_adapter_tune_indices}")
        if self.use_bridge_adapter:
            prefix = "BridgeAdapter layers"
            if bridge_tune_layer is None:
                prefix += " (legacy fallback)"
            print(f"{prefix}: {self.bridge_tune_indices}")

        self.spat_encoder = SpatialVisionTransformer(
            in_chans=in_chans,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            out_indices=out_indices, # Adjust based on depth
            drop_path_rate=0.1,
            mlp_ratio=4,
            qkv_bias=True,
            use_checkpoint=True,
            use_abs_pos_emb=False,
            interval=3 if depth == 12 else 6,
            use_layer_adapter=use_layer_adapter,
            use_meta_adapter=use_meta_adapter,
            n_end=n_end,
            use_lora=use_lora,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            lora_tune_indices=self.lora_tune_indices,
            adapter_tune_indices=self.layer_adapter_tune_indices,
            use_conv_stem=(patch_size == 1) # Enable Conv Stem if patch_size is 1
        )

        self.spec_encoder = SpectralVisionTransformer(
            NUM_TOKENS=num_tokens,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            out_indices=out_indices,
            drop_path_rate=0.1,
            mlp_ratio=4,
            qkv_bias=True,
            use_checkpoint=True,
            use_abs_pos_emb=False,
            interval=3 if depth == 12 else 6,
            use_layer_adapter=use_layer_adapter,
            use_meta_adapter=use_meta_adapter,
            n_end=n_end,
            use_lora=use_lora,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            lora_tune_indices=self.lora_tune_indices,
            adapter_tune_indices=self.layer_adapter_tune_indices,
        )

        if self.use_bridge_adapter:
            self.bridge_adapters = nn.ModuleDict({
                str(i): BridgeAdapter(
                    dim=embed_dim,
                    num_tokens=num_tokens,
                    init_scale_spat=bridge_init_scale_spat,
                    init_scale_spec=bridge_init_scale_spec,
                )
                for i in self.bridge_tune_indices
            })

        if patch_size == 2:

            self.reshape = nn.ModuleList([nn.Sequential(
                nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),
                nn.GELU()
            ) for _ in range(4)])

    def forward(self, x, abund=None):
        """
        x: [B, C, H, W]
        abund: [B, A, H, W] (可选，用于 MetaAdapter)
        """
        B, C, H, W = x.shape

        # ==========================================
        # Phase 1: Preparation (准备阶段 - 从Encoder搬运逻辑)
        # ==========================================

        # --- 1.1 Spatial Encoder Prep ---
        # 获取 deform attention 的输入信息
        deform_inputs_spat = deform_inputs_func_spat(x, self.spat_encoder.patch_size)

        # Patch Embedding & Positional Embedding
        x_spat, (Hp, Wp) = self.spat_encoder.patch_embed(x)
        if self.spat_encoder.pos_embed is not None:
            if x_spat.shape[1] != self.spat_encoder.pos_embed.shape[1]:
                pos_embed = self.spat_encoder.pos_embed.transpose(1, 2).reshape(1, -1, self.spat_encoder.patch_embed.patch_shape[0], self.spat_encoder.patch_embed.patch_shape[1])
                pos_embed = F.interpolate(pos_embed, size=(Hp, Wp), mode='bilinear', align_corners=False)
                pos_embed = pos_embed.flatten(2).transpose(1, 2)
                x_spat = x_spat + pos_embed
            else:
                x_spat = x_spat + self.spat_encoder.pos_embed
        x_spat = self.spat_encoder.pos_drop(x_spat)

        # --- 1.2 Spectral Encoder Prep ---
        deform_inputs_spec = deform_inputs_func_spec(x, self.spec_encoder.NUM_TOKENS)

        # Patch Embed -> Spec Embed -> Reshape -> Interpolate -> Spat Map
        # 注意：这里直接访问 spec_encoder 的子模块
        x_spec_temp = self.spec_encoder.patch_embed(x)
        x_spec_temp = self.spec_encoder.spec_embed(x_spec_temp)
        _, _, num_tokens = x_spec_temp.shape
        x_spec_temp = x_spec_temp.transpose(1, 2)
        x_in = x_spec_temp.reshape(B, num_tokens, H, W)

        # Resize 到固定尺寸 (fixed_size)
        fixed_size = self.spec_encoder.fixed_size
        if H != fixed_size or W != fixed_size:
            x_in = F.interpolate(x_in, size=(fixed_size, fixed_size), mode='bilinear', align_corners=False)

        x_spec = x_in.flatten(2)
        x_spec = self.spec_encoder.spat_map(x_spec) # [B, N, Embed_Dim]

        if self.spec_encoder.pos_embed is not None:
            x_spec = x_spec + self.spec_encoder.pos_embed
        x_spec = self.spec_encoder.pos_drop(x_spec)

        # ==========================================
        # Phase 2: Coupled Loop (同步循环 - 核心修改)
        # ==========================================
        spat_features = []
        spec_features = []

        # 假设两个 Encoder 的 depth 是一样的，通常 HyperSIGMA 设置都是 12 层
        depth = len(self.spat_encoder.blocks)

        for i in range(depth):
            # ---------------------------
            # A. Spatial Branch Step
            # ---------------------------
            blk_spat = self.spat_encoder.blocks[i]
            if self.spat_encoder.use_checkpoint and x_spat.requires_grad:
                x_spat = checkpoint.checkpoint(blk_spat, x_spat, Hp, Wp, deform_inputs_spat, use_reentrant=False)
            else:
                x_spat = blk_spat(x_spat, Hp, Wp, deform_inputs_spat)

            # # Spatial Internal Adapters (搬运原逻辑)
            if self.spat_encoder.use_layer_adapter and str(i) in self.spat_encoder.adapters:
                x_spat = self.spat_encoder.adapters[str(i)](x_spat)
            # if self.spat_encoder.use_meta_adapter and str(i) in self.spat_encoder.meta_adapters and abund is not None:
            #     x_spat = self.spat_encoder.meta_adapters[str(i)](x_spat, abund)

            # ---------------------------
            # B. Spectral Branch Step
            # ---------------------------
            blk_spec = self.spec_encoder.blocks[i]

            if self.spec_encoder.use_checkpoint and x_spec.requires_grad:
                x_spec = checkpoint.checkpoint(blk_spec, x_spec, H, W, deform_inputs_spec, use_reentrant=False)
            else:
                x_spec = blk_spec(x_spec, H, W, deform_inputs_spec)

            # # Spectral Internal Adapters (搬运原逻辑)
            if self.spec_encoder.use_layer_adapter and str(i) in self.spec_encoder.adapters:
                x_spec = self.spec_encoder.adapters[str(i)](x_spec)
            # if self.spec_encoder.use_meta_adapter and str(i) in self.spec_encoder.meta_adapters and abund is not None:
            #     x_spec = self.spec_encoder.meta_adapters[str(i)](x_spec, abund)

            # ---------------------------
            # C. Bridge Interaction (新功能)
            # ---------------------------
            # 按照你的需求：当当前层是输出层时，进行微调/融合
            # 建议逻辑：先交互，再输出，这样输出的特征包含交互信息

            if hasattr(self, 'bridge_adapters') and str(i) in self.bridge_adapters:
                # 调用 Bridge Adapter 进行空谱特征互增强
                x_spat, x_spec = self.bridge_adapters[str(i)](
                    x_spat,
                    x_spec,
                    alpha_spat=self.bridge_alpha_spat,
                    alpha_spec=self.bridge_alpha_spec,
                )
            else:
                x_spat, x_spec = x_spat, x_spec

            # ---------------------------
            # D. Collect Outputs
            # ---------------------------
            if i in self.spat_encoder.out_indices:
                spat_features.append(x_spat)

            if i in self.spec_encoder.out_indices:
                spec_features.append(x_spec)

        # ==========================================
        # Phase 3: Post-processing (后处理)
        # ==========================================

        # 3.1 Process Spatial Features (Reshape back to image format)
        spat_features = list(map(lambda x: x.permute(0, 2, 1).reshape(B, -1, Hp, Wp), spat_features))

        if self.spat_encoder.patch_size == 2:
            spat_features = [reshape(feat) for reshape, feat in zip(self.reshape, spat_features)]




        return spat_features, spec_features


    def load_weights(self, spat_path=None, spec_path=None):
        if spat_path:
            self._load_checkpoint(self.spat_encoder, spat_path, 'spat_encoder')
        if spec_path:
            self._load_checkpoint(self.spec_encoder, spec_path, 'spec_encoder')

    def _load_checkpoint(self, model, path, name):
        print(f"Loading {name} weights from {path}...")
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint

        # Filter out mismatched keys (e.g. patch_embed, pos_embed if size changed)
        model_dict = model.state_dict()
        filtered_dict = {}
        for k, v in state_dict.items():
            if k in model_dict:
                if v.shape == model_dict[k].shape:
                    filtered_dict[k] = v
                    self.loaded_keys.add(f"{name}.{k}") # Record loaded key with prefix
                else:
                    print(f"Skipping {k} due to shape mismatch: {v.shape} vs {model_dict[k].shape}")
            else:
                # Handle prefix issues if necessary (e.g. if checkpoint has 'module.' prefix)
                if k.startswith('module.') and k[7:] in model_dict:
                     if v.shape == model_dict[k[7:]].shape:
                        filtered_dict[k[7:]] = v
                        self.loaded_keys.add(f"{name}.{k[7:]}")

        msg = model.load_state_dict(filtered_dict, strict=False)
        print(f"Loaded {len(filtered_dict)} keys. Missing keys: {len(msg.missing_keys)}")

    def freeze_backbone(self, freeze_patch_embed=False):
        print("Freezing backbone weights...")
        trainable_summary = {
            'not_loaded': [],
            'lora': [],
            'patch_embed_frozen': [],
        }
        for name, param in self.named_parameters():
            # Default: Freeze
            param.requires_grad = False

            if freeze_patch_embed and 'patch_embed' in name:
                trainable_summary['patch_embed_frozen'].append((name, param.numel()))
                continue

            # 1. Unfreeze if not loaded (Randomly initialized layers must be trained)
            if name not in self.loaded_keys:
                param.requires_grad = True
                trainable_summary['not_loaded'].append((name, param.numel()))
                continue

            # 2. Unfreeze LoRA parameters
            if 'lora_' in name:
                param.requires_grad = True
                trainable_summary['lora'].append((name, param.numel()))
                continue

            # if 'norm' in name.lower() or 'ln' in name.lower():
            #     param.requires_grad = True # 强制开启梯度
            #     print(f"Kept {name} trainable (Normalization Layer).")
            #     continue

            # # 2. Optionally unfreeze patch_embed if input channels changed
            # if not freeze_patch_embed and 'patch_embed' in name:
            #     param.requires_grad = True
            #     print(f"Kept {name} trainable (Patch Embed).")

            # # 3. Keep pos_embed trainable if needed
            # if 'pos_embed' in name:
            #     param.requires_grad = True
            #     print(f"Kept {name} trainable (Pos Embed).")

        total_params = sum(param.numel() for param in self.parameters())
        trainable_params = sum(param.numel() for param in self.parameters() if param.requires_grad)
        print(f"Backbone frozen summary: trainable {trainable_params}/{total_params} params ({100.0 * trainable_params / max(total_params, 1):.2f}%)")
        for tag, items in trainable_summary.items():
            if not items:
                continue
            item_count = len(items)
            item_params = sum(numel for _, numel in items)
            sample_names = ', '.join(name for name, _ in items[:6])
            if item_count > 6:
                sample_names += ', ...'
            print(f"  - {tag}: {item_count} tensors, {item_params} params | {sample_names}")

    def set_peft_train_mode(self):
        if self.use_bridge_adapter and hasattr(self, 'bridge_adapters'):
            self.bridge_adapters.train()
        if self.use_layer_adapter:
            if hasattr(self.spat_encoder, 'adapters'):
                self.spat_encoder.adapters.train()
            if hasattr(self.spec_encoder, 'adapters'):
                self.spec_encoder.adapters.train()
        if self.use_lora:
            for module in self.modules():
                if isinstance(module, LoRALinear):
                    module.train()

def get_reference_points(spatial_shapes, device):
    H_, W_ =  spatial_shapes[0], spatial_shapes[1]
    ref_y, ref_x = torch.meshgrid(
        torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
        torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device), indexing='ij')
    ref_y = ref_y.reshape(-1)[None] / H_
    ref_x = ref_x.reshape(-1)[None] / W_
    ref = torch.stack((ref_x, ref_y), -1)
    return ref

def deform_inputs_func_spat(x, patch_size):
    B, c, h, w = x.shape
    spatial_shapes = torch.as_tensor([h // patch_size, w // patch_size], dtype=torch.long, device=x.device)
    reference_points = get_reference_points([h // patch_size, w // patch_size], x.device)
    deform_inputs = [reference_points, spatial_shapes]
    return deform_inputs

import math
def deform_inputs_func_spec(x, num_tokens):
    spatial_shapes = torch.as_tensor([int(math.sqrt(num_tokens)), int(math.sqrt(num_tokens))], dtype=torch.long, device=x.device)
    reference_points = get_reference_points([int(math.sqrt(num_tokens)), int(math.sqrt(num_tokens))], x.device)
    deform_inputs = [reference_points, spatial_shapes]
    return deform_inputs
