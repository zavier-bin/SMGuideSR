import torch
import torch.nn as nn
import torch.nn.functional as F
from .Spatial_route import Adapter
from .Spectral_route import Adapter_Spectral
from typing import Optional
import math
from timm.layers import trunc_normal_

def get_reference_points(spatial_shapes, device):
    H_, W_ =  spatial_shapes[0], spatial_shapes[1]
    ref_y, ref_x = torch.meshgrid(
        torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
        torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device), indexing='ij')
    ref_y = ref_y.reshape(-1)[None] / H_
    ref_x = ref_x.reshape(-1)[None] / W_
    ref = torch.stack((ref_x, ref_y), -1)
    return ref

def deform_inputs_func(x, num_tokens):
    spatial_shapes = torch.as_tensor([int(math.sqrt(num_tokens)), int(math.sqrt(num_tokens))], dtype=torch.long, device=x.device)
    reference_points = get_reference_points([int(math.sqrt(num_tokens)), int(math.sqrt(num_tokens))], x.device)
    deform_inputs = [reference_points, spatial_shapes]
    return deform_inputs

class SpectralGate(nn.Module):
    """
    光谱门控模块：在 Cross Attention 之前清洗光谱特征。
    作用在 768(in_dim_spec) 维度上是合理的，因为它是计算该波段全局空间结构的显著性，输出一个标量权重。
    """
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, N, C] -> weights: [B, N, 1]
        weights = self.gate(x)
        return x * weights

class SpectralSpatialAttention(nn.Module):
    """
    使用语义一致的跨注意力融合空间像素特征与光谱 token 特征。
    Query 来自空间分支的像素 token，Key/Value 来自光谱分支的 token，
    避免将 embed_dim 误当作 token 维度进行硬性转置。
    """
    def __init__(self, in_dim_spec, in_dim_spat, num_tokens, num_heads=4, qk_scale=None):
        super().__init__()
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        head_dim = in_dim_spat // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.norm_spec_in = nn.LayerNorm(in_dim_spec)
        self.spec_gate = SpectralGate(in_dim_spec)

        self.proj_spec = nn.Linear(in_dim_spec, in_dim_spat, bias=False)

        self.to_q = nn.Linear(in_dim_spat, in_dim_spat, bias=False)
        self.to_k = nn.Linear(in_dim_spat, in_dim_spat, bias=False)
        self.to_v = nn.Linear(in_dim_spat, in_dim_spat, bias=False)

        self.proj_out = nn.Linear(in_dim_spat, in_dim_spat)

        self.norm_q = nn.LayerNorm(in_dim_spat)
        self.norm_spec_proj = nn.LayerNorm(in_dim_spat)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x_spat, x_spec):
        """
        x_spat: [B, C_spat, H, W]，空间分支输出的像素级特征。
        x_spec: [B, N_token, C_spec]，光谱分支输出的 token 特征。
        """
        B, C, H, W = x_spat.shape

        q = x_spat.flatten(2).transpose(1, 2)
        q = self.norm_q(q)
        q_emb = self.to_q(q)

        if x_spec.shape[1] != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} spectral tokens, but got {x_spec.shape[1]}")

        x_spec_clean = self.spec_gate(self.norm_spec_in(x_spec))
        x_spec_proj = self.proj_spec(x_spec_clean)
        x_spec_proj = self.norm_spec_proj(x_spec_proj)

        k_emb = self.to_k(x_spec_proj)
        v_emb = self.to_v(x_spec_proj)

        head_dim = C // self.num_heads

        q_emb = q_emb.reshape(B, -1, self.num_heads, head_dim).permute(0, 2, 1, 3)
        k_emb = k_emb.reshape(B, -1, self.num_heads, head_dim).permute(0, 2, 1, 3)
        v_emb = v_emb.reshape(B, -1, self.num_heads, head_dim).permute(0, 2, 1, 3)

        attn = (q_emb @ k_emb.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = attn @ v_emb

        out = out.transpose(1, 2).reshape(B, -1, C)
        out = self.proj_out(out)

        out = out.transpose(1, 2).reshape(B, C, H, W)

        return x_spat + out


class SpatialAbundanceGuidance(nn.Module):
    def __init__(self, channels, abundance_channels, use_film=True, use_spade=True, use_guide_gate=False, guide_gate_init=1.0):
        super().__init__()
        self.use_film = use_film
        self.use_spade = use_spade
        self.use_guide_gate = use_guide_gate
        self.guide_gate = nn.Parameter(torch.tensor(float(guide_gate_init))) if self.use_guide_gate else None
        hidden = max(channels // 2, 16)
        self.local_proj = nn.Sequential(
            nn.Conv2d(abundance_channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels * 2, kernel_size=1, bias=True),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_proj = nn.Sequential(
            nn.Conv2d(abundance_channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels * 2, kernel_size=1, bias=True),
        )

    def forward(self, feat, abundance):
        if abundance is None or (not self.use_film and not self.use_spade):
            return feat
        if abundance.shape[-2:] != feat.shape[-2:]:
            abundance = F.interpolate(abundance, size=feat.shape[-2:], mode='bilinear', align_corners=False)

        guided_terms = []
        if self.use_spade:
            gamma_local, beta_local = self.local_proj(abundance).chunk(2, dim=1)
            guided_terms.append(feat * (1.0 + torch.tanh(gamma_local)) + beta_local)
        if self.use_film:
            gamma_global, beta_global = self.global_proj(self.global_pool(abundance)).chunk(2, dim=1)
            guided_terms.append(feat * (1.0 + torch.tanh(gamma_global)) + beta_global)

        if not guided_terms:
            return feat
        guided_feat = sum(guided_terms) / len(guided_terms)
        guide_delta = guided_feat - feat
        if self.guide_gate is not None:
            gate = torch.clamp(self.guide_gate, 0.0, 2.0)
            guide_delta = gate * guide_delta
        return feat + guide_delta


class EndmemberTokenCrossAttention(nn.Module):
    def __init__(self, embed_dim, spectral_channels, num_heads=4, res_scale_init=1.0):
        super().__init__()
        self.token_proj = nn.Linear(spectral_channels, embed_dim, bias=False)
        self.query_norm = nn.LayerNorm(embed_dim)
        self.token_norm = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.res_scale = nn.Parameter(torch.tensor(float(res_scale_init)))

    def forward(self, spec_tokens, endmember_matrix, abundance=None, endmember_warmup_weight=1.0):
        if endmember_matrix is None:
            return spec_tokens

        if spec_tokens.dim() != 3:
            raise ValueError(f"Expected spec_tokens to be [B, N, C], but got shape {tuple(spec_tokens.shape)}")
        if endmember_matrix is not None and endmember_matrix.shape[0] != self.token_proj.in_features:
            raise ValueError(
                f"Endmember spectral dimension {endmember_matrix.shape[0]} does not match expected {self.token_proj.in_features}"
            )

        batch_size = spec_tokens.shape[0]
        endmember_tokens = endmember_matrix.t().unsqueeze(0).expand(batch_size, -1, -1)

        if abundance is not None:
            material_weights = F.adaptive_avg_pool2d(abundance, 1).flatten(1).unsqueeze(-1)
            endmember_tokens = endmember_tokens * (1.0 + material_weights)

        endmember_tokens = self.token_proj(endmember_tokens)
        query = self.query_norm(spec_tokens)
        key_value = self.token_norm(endmember_tokens)
        attended_tokens, _ = self.cross_attn(query, key_value, key_value, need_weights=False)

        delta = self.out_proj(attended_tokens)
        scale = self.res_scale * endmember_warmup_weight
        return spec_tokens + scale * delta

class TailFeatureMixer(nn.Module):
    def __init__(self, input_num, init_last_bias=2.0):
        super().__init__()
        if input_num < 2:
            raise ValueError(f"TailFeatureMixer expects at least 2 inputs, but got {input_num}")
        logits = torch.zeros(input_num, dtype=torch.float32)
        logits[-1] = float(init_last_bias)
        self.mix_logits = nn.Parameter(logits)

    def forward(self, features):
        if len(features) != self.mix_logits.numel():
            raise ValueError(
                f"Expected {self.mix_logits.numel()} features, but got {len(features)}"
            )
        weights = torch.softmax(self.mix_logits, dim=0)
        mixed = sum(feature * weights[idx] for idx, feature in enumerate(features))
        return mixed

class TailResidualRefiner(nn.Module):
    def __init__(self, init_scale=0.1):
        super().__init__()
        self.residual_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, last_feature, prev_feature):
        if last_feature.shape != prev_feature.shape:
            raise ValueError(
                f"Expected matching feature shapes, but got {tuple(last_feature.shape)} and {tuple(prev_feature.shape)}"
            )
        scale = torch.clamp(self.residual_scale, 0.0, 1.0)
        return last_feature + scale * (prev_feature - last_feature)

class SpatialSpectralPriorModule(nn.Module):
    """
    HyperAdapter-style spatial-spectral prior refinement.
    The module is intentionally lightweight and default-off so legacy configs
    stay behaviorally identical.
    """
    def __init__(self, spatial_channels, spectral_channels):
        super().__init__()
        spatial_hidden = max(spatial_channels // 2, 16)
        spectral_hidden = max(spectral_channels // 2, 64)

        self.spatial_prior = nn.Sequential(
            nn.Conv2d(
                spatial_channels,
                spatial_channels,
                kernel_size=3,
                padding=1,
                groups=spatial_channels,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(spatial_channels, spatial_channels, kernel_size=1, bias=True),
        )
        self.spatial_norm = nn.BatchNorm2d(spatial_channels)

        self.spectral_token_mixer = nn.Sequential(
            nn.Conv1d(
                spectral_channels,
                spectral_channels,
                kernel_size=3,
                padding=1,
                groups=spectral_channels,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv1d(spectral_channels, spectral_channels, kernel_size=1, bias=True),
        )
        self.spectral_channel_mlp = nn.Sequential(
            nn.LayerNorm(spectral_channels),
            nn.Linear(spectral_channels, spectral_hidden, bias=True),
            nn.GELU(),
            nn.Linear(spectral_hidden, spectral_channels, bias=True),
        )
        self.spectral_norm = nn.LayerNorm(spectral_channels)

        self.spec_to_spatial = nn.Sequential(
            nn.LayerNorm(spectral_channels),
            nn.Linear(spectral_channels, spatial_hidden, bias=True),
            nn.GELU(),
            nn.Linear(spatial_hidden, spatial_channels * 2, bias=True),
        )
        self.spatial_to_spec = nn.Sequential(
            nn.Linear(spatial_channels, spectral_hidden, bias=True),
            nn.GELU(),
            nn.Linear(spectral_hidden, spectral_channels * 2, bias=True),
        )

        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv1d):
                if module.weight is not None:
                    nn.init.kaiming_normal_(module.weight, a=0, mode='fan_in')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, spatial_feature, spectral_feature):
        if spatial_feature.dim() != 4:
            raise ValueError(f"Expected spatial feature [B, C, H, W], got {tuple(spatial_feature.shape)}")
        if spectral_feature.dim() != 3:
            raise ValueError(f"Expected spectral feature [B, N, C], got {tuple(spectral_feature.shape)}")

        spatial_delta = self.spatial_norm(self.spatial_prior(spatial_feature))
        spectral_tokens = spectral_feature.transpose(1, 2)
        spectral_delta = self.spectral_token_mixer(spectral_tokens).transpose(1, 2)
        spectral_delta = spectral_delta + self.spectral_channel_mlp(spectral_feature)
        spectral_delta = self.spectral_norm(spectral_delta)

        spec_summary = spectral_delta.mean(dim=1)
        gamma_spatial, beta_spatial = self.spec_to_spatial(spec_summary).chunk(2, dim=-1)
        gamma_spatial = torch.tanh(gamma_spatial).unsqueeze(-1).unsqueeze(-1)
        beta_spatial = beta_spatial.unsqueeze(-1).unsqueeze(-1)
        spatial_out = spatial_feature + spatial_delta
        spatial_out = spatial_out * (1.0 + gamma_spatial) + beta_spatial

        spatial_summary = F.adaptive_avg_pool2d(spatial_out, 1).flatten(1)
        gamma_spec, beta_spec = self.spatial_to_spec(spatial_summary).chunk(2, dim=-1)
        gamma_spec = torch.tanh(gamma_spec).unsqueeze(1)
        beta_spec = beta_spec.unsqueeze(1)
        spectral_out = spectral_feature + spectral_delta
        spectral_out = spectral_out * (1.0 + gamma_spec) + beta_spec
        return spatial_out, spectral_out

class Fusion(nn.Module):
    def __init__(self, in_channels, embed_dim, num_tokens, out_dim=128, fusion=True, after_adapter=True, only_last_feature=False, depth=4, use_pre_um_guide=False, abundance_channels=10, spectral_channels=31, pre_guide_use_spat_film=True, pre_guide_use_spat_spade=True, pre_guide_use_endmember_attn=False, pre_guide_use_gate=False, pre_guide_gate_init=1.0, pre_endmember_res_scale_init=1.0, adapter_last_k=1, use_weighted_last_fusion=False, weighted_last_k=2, weighted_last_init_last_bias=2.0, use_last2_residual=False, last2_residual_init_scale=0.1, pre_guide_last_k=0, use_sspm=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens
        self.only_last_feature = only_last_feature
        self.fusion = fusion
        self.after_adapter = after_adapter
        self.adapter_last_k = max(1, int(adapter_last_k))
        self.use_weighted_last_fusion = bool(use_weighted_last_fusion and not only_last_feature)
        self.weighted_last_k = max(2, int(weighted_last_k)) if self.use_weighted_last_fusion else 0
        self.use_last2_residual = bool(use_last2_residual and not only_last_feature)
        self.use_pre_um_guide = use_pre_um_guide
        self.pre_guide_last_k = max(0, int(pre_guide_last_k))
        self.pre_guide_use_endmember_attn = pre_guide_use_endmember_attn
        self.use_pre_endmember_guide = self.pre_guide_use_endmember_attn
        self.use_sspm = bool(use_sspm)
        branch_count = (1 if only_last_feature else 4)

        if self.use_weighted_last_fusion and self.use_last2_residual:
            raise ValueError("Weighted last fusion and last2 residual refine are mutually exclusive")

        if after_adapter:
            self.adapter = Adapter(
                img_size=None, in_chans=in_channels, patch_size=1, drop_path_rate=0.0,
                out_indices=[depth - 1], embed_dim=embed_dim, depth=depth, num_heads=12,
                mlp_ratio=4, qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                use_abs_pos_emb=False, interval=3, n_points=8, original_channels=embed_dim
            )
            self.adapter_spec = Adapter_Spectral(
                NUM_TOKENS=num_tokens, img_size=None, in_chans=in_channels, drop_path_rate=0.0,
                out_indices=[depth - 1], embed_dim=embed_dim, depth=depth, num_heads=12,
                mlp_ratio=4, qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                use_checkpoint=False, use_abs_pos_emb=False, interval=3, n_points=8
            )

        # 1. Spatial Dimension Reduction
        self.dr_spatial = nn.ModuleList([
            nn.Conv2d(self.embed_dim, out_dim, kernel_size=1, bias=False)
            for _ in range(branch_count)
        ])
        self.sspm_blocks = None
        if self.use_sspm:
            self.sspm_blocks = nn.ModuleList([
                SpatialSpectralPriorModule(
                    spatial_channels=out_dim,
                    spectral_channels=embed_dim,
                )
                for _ in range(branch_count)
            ])

        if self.use_pre_um_guide:
            self.spatial_guides = nn.ModuleList([
                SpatialAbundanceGuidance(
                    channels=out_dim,
                    abundance_channels=abundance_channels,
                    use_film=pre_guide_use_spat_film,
                    use_spade=pre_guide_use_spat_spade,
                    use_guide_gate=pre_guide_use_gate,
                    guide_gate_init=pre_guide_gate_init,
                )
                for _ in range(branch_count)
            ])
            if self.use_pre_endmember_guide:
                self.spec_guides = nn.ModuleList([
                    EndmemberTokenCrossAttention(
                        embed_dim=embed_dim,
                        spectral_channels=spectral_channels,
                        res_scale_init=pre_endmember_res_scale_init,
                    )
                    for _ in range(branch_count)
                ])

        # 2. Fusion Module (包含对 num_tokens 传参的修复)
        if fusion:
            self.fusion_blocks = nn.ModuleList([
                SpectralSpatialAttention(
                    in_dim_spec=embed_dim, # 768
                    in_dim_spat=out_dim,   # 128
                    num_tokens=num_tokens, # 传入 NUM_TOKENS 进行语义对齐
                    num_heads=4
                )
                for _ in range(branch_count)
            ])
        self.tail_feature_mixer = None
        if self.use_weighted_last_fusion:
            mixer_inputs = min(branch_count, self.weighted_last_k)
            self.tail_feature_mixer = TailFeatureMixer(
                mixer_inputs,
                init_last_bias=weighted_last_init_last_bias,
            )
        self.tail_residual_refiner = None
        if self.use_last2_residual:
            self.tail_residual_refiner = TailResidualRefiner(
                init_scale=last2_residual_init_scale,
            )

    def forward(self, ss_feature, abundance=None, endmember_matrix=None, endmember_warmup_weight=1.0):
        img_feature, spec_feature = ss_feature

        if self.only_last_feature:
            img_feature = [img_feature[-1]]
            spec_feature = [spec_feature[-1]]

        if self.after_adapter:
            start_idx = max(0, len(img_feature) - self.adapter_last_k)
            for idx in range(start_idx, len(img_feature)):
                img_feature[idx] = self.adapter(img_feature[idx])
                b, c, h, w = img_feature[idx].shape
                deform_inputs = deform_inputs_func(spec_feature[idx], self.num_tokens)
                spec_feature[idx] = self.adapter_spec(spec_feature[idx], deform_inputs, h, w)

        # 1. Reduce Spatial Channels
        if self.dr_spatial:
            img_feature = [spatial(feat) for spatial, feat in zip(self.dr_spatial, img_feature)]

        if self.sspm_blocks is not None:
            refined_pairs = [
                block(spat, spec)
                for spat, spec, block in zip(img_feature, spec_feature, self.sspm_blocks)
            ]
            img_feature = [pair[0] for pair in refined_pairs]
            spec_feature = [pair[1] for pair in refined_pairs]

        if self.use_pre_um_guide and abundance is not None:
            guide_start_idx = 0
            if self.pre_guide_last_k > 0:
                guide_start_idx = max(0, len(img_feature) - self.pre_guide_last_k)

            img_feature = [
                guide(feat, abundance) if idx >= guide_start_idx else feat
                for idx, (guide, feat) in enumerate(zip(self.spatial_guides, img_feature))
            ]
            if self.use_pre_endmember_guide:
                spec_feature = [
                    guide(spec, endmember_matrix, abundance, endmember_warmup_weight=endmember_warmup_weight)
                    if idx >= guide_start_idx else spec
                    for idx, (guide, spec) in enumerate(zip(self.spec_guides, spec_feature))
                ]

        # 2. Apply Fusion
        if self.fusion:
            fused_features = []
            for spat, spec, block in zip(img_feature, spec_feature, self.fusion_blocks):
                fused_features.append(block(spat, spec))
            output_features = fused_features
        else:
            output_features = img_feature

        if self.tail_feature_mixer is not None and len(output_features) >= 2:
            tail_count = min(len(output_features), self.weighted_last_k)
            mixed_tail = self.tail_feature_mixer(output_features[-tail_count:])
            output_features = list(output_features)
            output_features[-1] = mixed_tail
        elif self.tail_residual_refiner is not None and len(output_features) >= 2:
            output_features = list(output_features)
            output_features[-1] = self.tail_residual_refiner(
                output_features[-1],
                output_features[-2],
            )

        return output_features
