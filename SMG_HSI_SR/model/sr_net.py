import torch
import torch.nn as nn

import math
import torch.nn.functional as F

class Gate(nn.Module):
    def __init__(self, channels, input_num):
        super(Gate, self).__init__()


        self.final_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.attention_fusion_weight = nn.Parameter(torch.tensor([1.0 / input_num] * input_num).view(1, input_num, 1, 1))

    def forward(self, inputs):

        gates = F.softmax(self.attention_fusion_weight, dim=1)  # [1, input_num, 1, 1]
        fused = sum(inp * gates[:, i:i+1] for i, inp in enumerate(inputs))

        out = self.final_conv(fused)
        return out


class DynamicGate(nn.Module):
    def __init__(self, channels, input_num, hidden_ratio=0.5, use_local_router=True):
        super().__init__()
        self.input_num = input_num
        self.use_local_router = use_local_router
        hidden = max(int(channels * hidden_ratio), 16)
        self.global_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * input_num, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, input_num, kernel_size=1, bias=True),
        )
        self.local_router = None
        if self.use_local_router:
            self.local_router = nn.Sequential(
                nn.Conv2d(channels * input_num, hidden, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden, input_num, kernel_size=1, bias=True),
            )
        nn.init.zeros_(self.global_router[-1].weight)
        nn.init.zeros_(self.global_router[-1].bias)
        if self.local_router is not None:
            nn.init.zeros_(self.local_router[-1].weight)
            nn.init.zeros_(self.local_router[-1].bias)

    def forward(self, inputs):
        if len(inputs) != self.input_num:
            raise ValueError(f"Expected {self.input_num} inputs, but got {len(inputs)}")

        stacked = torch.stack(inputs, dim=1)
        cat_feat = torch.cat(inputs, dim=1)

        global_logits = self.global_router(cat_feat)
        fusion_logits = global_logits
        if self.local_router is not None:
            local_logits = self.local_router(cat_feat)
            fusion_logits = fusion_logits + local_logits
        fusion_weights = torch.softmax(fusion_logits, dim=1).unsqueeze(2)

        fused = (stacked * fusion_weights).sum(dim=1)
        return fused


class AuxResidualHead(nn.Module):
    def __init__(self, channels, n_colors, n_scale, input_num=2, alpha_init=0.0, max_ratio=0.03, hidden_ratio=1.0):
        super().__init__()
        self.input_num = max(2, int(input_num))
        self.max_ratio = float(max_ratio)
        hidden = max(int(channels * hidden_ratio), 16)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.refine = nn.Sequential(
            nn.Conv2d(channels * self.input_num, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        self.upsample = Upsampler(conv=default_conv, scale=n_scale, n_feats=channels, act='relu')
        self.conv_tail = nn.Conv2d(channels, n_colors, kernel_size=3, padding=1)

    def forward(self, features):
        if not isinstance(features, (list, tuple)) or len(features) < 2:
            return None
        tail_count = min(len(features), self.input_num)
        selected = features[-tail_count:]
        if tail_count < self.input_num:
            selected = [selected[0]] * (self.input_num - tail_count) + list(selected)
        residual = self.refine(torch.cat(selected, dim=1))
        residual = self.conv_tail(self.upsample(residual))
        residual = torch.tanh(residual) * self.max_ratio
        return torch.tanh(self.alpha) * residual


class TailRefineBlock(nn.Module):
    def __init__(self, channels, input_num=2, hidden_ratio=1.0, use_local_router=True, init_mix_logit=-2.0):
        super().__init__()
        self.input_num = max(2, int(input_num))
        router_hidden_ratio = max(float(hidden_ratio) * 0.5, 0.25)
        hidden = max(int(channels * hidden_ratio), 16)
        self.tail_router = DynamicGate(
            channels,
            self.input_num,
            hidden_ratio=router_hidden_ratio,
            use_local_router=use_local_router,
        )
        self.mix_logit = nn.Parameter(torch.tensor(float(init_mix_logit)))
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=3, padding=1, bias=True),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, base_feature, features):
        if not isinstance(features, (list, tuple)) or len(features) < 2:
            return base_feature

        tail_count = min(len(features), self.input_num)
        selected = list(features[-tail_count:])
        if tail_count < self.input_num:
            selected = [selected[0]] * (self.input_num - tail_count) + selected

        tail_mix = self.tail_router(selected)
        delta = self.refine(torch.cat([base_feature, tail_mix], dim=1))
        mix = torch.sigmoid(self.mix_logit)
        return base_feature + mix * delta


def default_conv(in_channels, out_channels, kernel_size, stride=1, bias=True, dilation=1, groups=1):
    if dilation==1:
       return nn.Conv2d(
           in_channels, out_channels, kernel_size,
           padding=(kernel_size//2), bias=bias, groups=groups)
    elif dilation==2:
       return nn.Conv2d(
           in_channels, out_channels, kernel_size,
           padding=2, bias=bias, dilation=dilation, groups=groups)
    else:
       padding = int((kernel_size - 1) / 2) * dilation
       return nn.Conv2d(
           in_channels, out_channels, kernel_size,
           stride, padding=padding, bias=bias, dilation=dilation, groups=groups)

class Upsampler(nn.Sequential):
    def __init__(self, conv, scale, n_feats, bn=False, act=False, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:    # Is scale = 2^n?
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act == 'relu':
                    m.append(nn.ReLU(True))
                elif act == 'prelu':
                    m.append(nn.PReLU(n_feats))

        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act == 'relu':
                m.append(nn.ReLU(True))
            elif act == 'prelu':
                m.append(nn.PReLU(n_feats))
        else:
            raise NotImplementedError

        super(Upsampler, self).__init__(*m)

class ResBlock(nn.Module):
    def __init__(self, n_feats, kernel_size=3, bias=True, bn=False, act=nn.ReLU(True), res_scale=1):
        super(ResBlock, self).__init__()
        m = []
        for i in range(2):
            m.append(default_conv(n_feats, n_feats, kernel_size, bias=bias))
            if bn: m.append(nn.BatchNorm2d(n_feats))
            if i == 0: m.append(act)

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        return x + res

class SRNet(nn.Module):
    def __init__(self, embed_dim:int, num_tokens:int, n_colors:int, n_scale:int, fusion:bool=True, after_adapter:bool=False, only_last_feature:bool=False, use_post_um_guide:bool=False, n_classes:int=None, f_dim:int=64, spectral_channels:int=None, post_guide_use_film:bool=True, post_guide_use_spade:bool=True, post_guide_use_cross_attn:bool=True, post_guide_use_endmember_attn:bool=False, post_guide_use_spatial_gate:bool=True, post_guide_use_gate:bool=False, post_guide_use_selective_gate:bool=False, post_guide_gate_init:float=1.0, post_guide_selective_gate_init_bias:float=-2.0, post_endmember_res_scale_init:float=1.0, use_guide_confidence:bool=False, guide_confidence_detach:bool=True, guide_confidence_floor:float=0.05, guide_confidence_mode:str="abundance", guide_confidence_temperature:float=4.0, guide_confidence_bias:float=0.0, guide_confidence_similarity_mix:float=1.0, guide_max_residual_ratio:float=0.0, use_dynamic_fusion:bool=False, dynamic_fusion_last_k:int=4, dynamic_fusion_use_local:bool=True, dynamic_fusion_mix_init_logit:float=-4.0, use_tail_refine:bool=False, tail_refine_last_k:int=2, tail_refine_hidden_ratio:float=1.0, tail_refine_use_local_router:bool=True, tail_refine_mix_init_logit:float=-2.0, use_aux_residual_head:bool=False, aux_residual_head_last_k:int=2, aux_residual_head_alpha_init:float=0.0, aux_residual_head_max_ratio:float=0.03, aux_residual_head_hidden_ratio:float=1.0):
        super(SRNet, self).__init__()
        self.use_post_um_guide = use_post_um_guide
        self.n_scale = n_scale
        self.use_dynamic_fusion = use_dynamic_fusion
        self.dynamic_fusion_last_k = max(1, int(dynamic_fusion_last_k))
        # self.head = nn.Conv2d((2 if only_last_feature else 5)*n_colors, n_feats, kernel_size=3, padding=1)
        input_num = (1 if only_last_feature else 4)
        self.gate = Gate(f_dim, input_num)
        self.dynamic_gate = None
        self.dynamic_gate_mix_logit = None
        if self.use_dynamic_fusion:
            dynamic_input_num = max(1, min(input_num, self.dynamic_fusion_last_k))
            self.dynamic_gate = DynamicGate(
                f_dim,
                dynamic_input_num,
                use_local_router=dynamic_fusion_use_local,
            )
            self.dynamic_gate_mix_logit = nn.Parameter(torch.tensor(float(dynamic_fusion_mix_init_logit)))
        self.tail_refine = None
        if use_tail_refine:
            self.tail_refine = TailRefineBlock(
                channels=f_dim,
                input_num=tail_refine_last_k,
                hidden_ratio=tail_refine_hidden_ratio,
                use_local_router=tail_refine_use_local_router,
                init_mix_logit=tail_refine_mix_init_logit,
            )
        self.aux_residual_head = None
        if use_aux_residual_head:
            self.aux_residual_head = AuxResidualHead(
                channels=f_dim,
                n_colors=n_colors,
                n_scale=n_scale,
                input_num=aux_residual_head_last_k,
                alpha_init=aux_residual_head_alpha_init,
                max_ratio=aux_residual_head_max_ratio,
                hidden_ratio=aux_residual_head_hidden_ratio,
            )

        if self.use_post_um_guide:
            self.abund_guidance = AbundanceFeatureGuidance(
                channels=f_dim,
                abund_channels=n_classes,
                spectral_channels=spectral_channels or n_colors,
                use_film=post_guide_use_film,
                use_spade=post_guide_use_spade,
                use_cross_attn=post_guide_use_cross_attn,
                use_endmember_attn=post_guide_use_endmember_attn,
                use_spatial_gate=post_guide_use_spatial_gate,
                use_guide_gate=post_guide_use_gate,
                use_selective_gate=post_guide_use_selective_gate,
                guide_gate_init=post_guide_gate_init,
                selective_gate_init_bias=post_guide_selective_gate_init_bias,
                endmember_res_scale_init=post_endmember_res_scale_init,
                use_guide_confidence=use_guide_confidence,
                guide_confidence_detach=guide_confidence_detach,
                guide_confidence_floor=guide_confidence_floor,
                guide_confidence_mode=guide_confidence_mode,
                guide_confidence_temperature=guide_confidence_temperature,
                guide_confidence_bias=guide_confidence_bias,
                guide_confidence_similarity_mix=guide_confidence_similarity_mix,
                guide_max_residual_ratio=guide_max_residual_ratio,
            )

        self.upsample = Upsampler(conv=default_conv, scale=n_scale, n_feats=f_dim, act='relu')
        self.global_upsample = nn.Sequential(
            nn.Upsample(scale_factor=n_scale, mode='bicubic', align_corners=False),
            # nn.Conv2d(n_colors, n_colors, kernel_size=3, padding=1)
        )
        self.conv_tail = nn.Conv2d(f_dim, n_colors, kernel_size=3, padding=1)

    def forward(self, x, ss_features, abund=None, endmember_matrix=None, endmember_warmup_weight=1.0, guide_strength=1.0):
        x0 = x
        lms = self.global_upsample(x0)
        x_fixed = self.gate(ss_features)
        if self.use_dynamic_fusion and self.dynamic_gate is not None and self.dynamic_gate_mix_logit is not None:
            dynamic_inputs = ss_features[-self.dynamic_fusion_last_k:] if isinstance(ss_features, (list, tuple)) else ss_features
            x_dynamic = self.gate.final_conv(self.dynamic_gate(dynamic_inputs))
            mix = torch.sigmoid(self.dynamic_gate_mix_logit)
            x = x_fixed + mix * (x_dynamic - x_fixed)
        else:
            x = x_fixed
        if self.use_post_um_guide:
            x = self.abund_guidance(
                x,
                abund,
                endmember_matrix=endmember_matrix,
                endmember_warmup_weight=endmember_warmup_weight,
                guide_strength=guide_strength,
            )
        if self.tail_refine is not None:
            x = self.tail_refine(x, ss_features)

        x = self.upsample(x)
        x = self.conv_tail(x)
        x = x + lms
        if self.aux_residual_head is not None:
            aux_residual = self.aux_residual_head(ss_features)
            if aux_residual is not None:
                x = x + aux_residual
        return x.clamp_(0, 1)

import math
class AbundanceFeatureGuidance(nn.Module):
    def __init__(self, channels=64, abund_channels=10, spectral_channels=102,
                 use_film=True, use_spade=True, use_cross_attn=False,
                 use_spatial_gate=False, use_endmember_attn=False,
                 use_guide_gate=False, use_selective_gate=False, guide_gate_init=1.0,
                 selective_gate_init_bias=-2.0,
                 endmember_res_scale_init=1.0,
                 use_guide_confidence=True, guide_confidence_detach=True,
                 guide_confidence_floor=0.05,
                 guide_confidence_mode="abundance",
                 guide_confidence_temperature=4.0,
                 guide_confidence_bias=0.0,
                 guide_confidence_similarity_mix=1.0,
                 guide_max_residual_ratio=0.0):
        super().__init__()
        self.use_film = use_film
        self.use_spade = use_spade
        self.use_cross_attn = use_cross_attn
        self.use_spatial_gate = use_spatial_gate
        self.use_endmember_attn = use_endmember_attn
        self.use_guide_gate = use_guide_gate
        self.use_selective_gate = use_selective_gate
        self.use_guide_confidence = use_guide_confidence
        self.guide_confidence_detach = guide_confidence_detach
        self.guide_confidence_floor = guide_confidence_floor
        self.guide_confidence_mode = guide_confidence_mode
        self.guide_confidence_temperature = guide_confidence_temperature
        self.guide_confidence_bias = guide_confidence_bias
        self.guide_confidence_similarity_mix = guide_confidence_similarity_mix
        self.guide_max_residual_ratio = guide_max_residual_ratio
        self.selective_gate_init_bias = selective_gate_init_bias
        self.guide_gate = nn.Parameter(torch.tensor(float(guide_gate_init))) if self.use_guide_gate else None
        self.last_confidence_map = None
        self.last_guide_delta = None
        self.last_selective_gate = None

        # Current epoch for warmup logics (updated by training loop)
        self.current_epoch = -1
        hidden = max(channels // 2, 16)
        self.local_cond = None
        if self.use_spade:
            self.local_cond = nn.Sequential(
                nn.Conv2d(abund_channels, hidden, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden, channels * 2, kernel_size=1, bias=True),
            )
            nn.init.zeros_(self.local_cond[-1].weight)
            nn.init.zeros_(self.local_cond[-1].bias)

        self.global_pool = nn.AdaptiveAvgPool2d(1) if self.use_film else None
        self.global_film = None
        if self.use_film:
            self.global_film = nn.Sequential(
                nn.Conv2d(abund_channels, hidden, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden, channels * 2, kernel_size=1, bias=True),
            )
            nn.init.zeros_(self.global_film[-1].weight)
            nn.init.zeros_(self.global_film[-1].bias)

        self.spatial = None
        if self.use_spatial_gate:
            self.spatial = nn.Sequential(
                nn.Conv2d(abund_channels, 1, kernel_size=3, padding=1, bias=True),
                nn.Sigmoid(),
            )
            nn.init.zeros_(self.spatial[0].weight)
            nn.init.zeros_(self.spatial[0].bias)

        self.abund_embed = None
        self.cross_attn = None
        self.out_proj = None
        if self.use_cross_attn:
            self.abund_embed = nn.Sequential(
                nn.Conv2d(abund_channels, channels, kernel_size=1, bias=True),
                nn.GELU(),
            )
            self.cross_attn = nn.MultiheadAttention(embed_dim=channels, num_heads=max(1, min(4, channels // 32 if channels >= 32 else 1)), batch_first=True)
            self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

        self.endmember_token_proj = None
        self.endmember_attn = None
        self.endmember_out_proj = None
        self.endmember_res_scale = None
        if self.use_endmember_attn:
            self.endmember_token_proj = nn.Linear(spectral_channels, channels, bias=False)
            self.endmember_attn = nn.MultiheadAttention(embed_dim=channels, num_heads=max(1, min(4, channels // 32 if channels >= 32 else 1)), batch_first=True)
            self.endmember_out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
            self.endmember_res_scale = nn.Parameter(torch.tensor(float(endmember_res_scale_init)))
            nn.init.zeros_(self.endmember_out_proj.weight)
            nn.init.zeros_(self.endmember_out_proj.bias)

        self.selective_gate_pre = None
        self.selective_gate_out = None
        if self.use_selective_gate:
            selective_gate_in_channels = channels * 2 + 1
            self.selective_gate_pre = nn.Sequential(
                nn.Conv2d(selective_gate_in_channels, hidden, kernel_size=1, bias=True),
                nn.GELU(),
            )
            self.selective_gate_out = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)

    def _compute_abundance_confidence_map(self, abund):
        probs = abund.clamp_min(1e-8)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

        if probs.shape[1] > 1:
            entropy = -(probs * probs.log()).sum(dim=1, keepdim=True) / math.log(probs.shape[1])
            top2 = torch.topk(probs, k=2, dim=1).values
            margin = top2[:, :1] - top2[:, 1:2]
        else:
            entropy = torch.zeros((probs.shape[0], 1, probs.shape[2], probs.shape[3]), device=probs.device, dtype=probs.dtype)
            margin = probs

        confidence = 0.5 * (1.0 - entropy) + 0.5 * margin
        return confidence

    def _compute_similarity_confidence_map(self, feat, guide_proposal):
        feat_norm = F.normalize(feat, p=2, dim=1, eps=1e-6)
        proposal_norm = F.normalize(guide_proposal, p=2, dim=1, eps=1e-6)
        similarity = (feat_norm * proposal_norm).sum(dim=1, keepdim=True)
        confidence = torch.sigmoid(
            self.guide_confidence_temperature * (similarity - self.guide_confidence_bias)
        )
        return confidence

    def _finalize_confidence_map(self, confidence):
        confidence = confidence.clamp(self.guide_confidence_floor, 1.0)
        confidence = F.avg_pool2d(confidence, kernel_size=3, stride=1, padding=1)
        if self.guide_confidence_detach:
            confidence = confidence.detach()
        return confidence

    def _compute_confidence_map(self, abund, feat, guide_proposal):
        mode = str(self.guide_confidence_mode).lower()
        abundance_conf = self._compute_abundance_confidence_map(abund)

        if mode in {"abundance", "entropy", "margin"}:
            confidence = abundance_conf
        elif mode in {"similarity", "dot", "dot_product", "dot-product"}:
            confidence = self._compute_similarity_confidence_map(feat, guide_proposal)
        elif mode in {"hybrid", "hybrid_dot", "hybrid-dot"}:
            similarity_conf = self._compute_similarity_confidence_map(feat, guide_proposal)
            mix = float(max(0.0, min(1.0, self.guide_confidence_similarity_mix)))
            confidence = abundance_conf * ((1.0 - mix) + mix * similarity_conf)
        else:
            raise ValueError(f"Unknown guide_confidence_mode: {self.guide_confidence_mode}")

        return self._finalize_confidence_map(confidence)

    def forward(self, feat, abund, endmember_matrix=None, endmember_warmup_weight=1.0, guide_strength=1.0):
        if abund is None or guide_strength <= 0.0:
            self.last_confidence_map = None
            self.last_guide_delta = torch.zeros_like(feat) if guide_strength <= 0.0 else None
            self.last_selective_gate = None
            return feat

        if abund.shape[-2:] != feat.shape[-2:]:
            abund = F.interpolate(abund, size=feat.shape[-2:], mode='bilinear', align_corners=False)

        mask = self.spatial(abund) if self.spatial is not None else 1.0

        guided_terms = []
        if self.use_film:
            gamma_global, beta_global = self.global_film(self.global_pool(abund)).chunk(2, dim=1)
            film_feat = feat * (1.0 + torch.tanh(gamma_global)) + beta_global
            guided_terms.append(film_feat)
        if self.use_spade:
            gamma_local, beta_local = self.local_cond(abund).chunk(2, dim=1)
            spade_feat = feat * (1.0 + torch.tanh(gamma_local)) + beta_local
            guided_terms.append(spade_feat)

        guided = torch.zeros_like(feat)
        if guided_terms:
            guided = sum(guided_terms) / len(guided_terms)

        attn_feat = torch.zeros_like(feat)
        if self.use_cross_attn:
            feat_tokens = feat.flatten(2).transpose(1, 2)
            abund_tokens = self.abund_embed(abund).flatten(2).transpose(1, 2)
            attn_tokens, _ = self.cross_attn(feat_tokens, abund_tokens, abund_tokens, need_weights=False)
            attn_feat = attn_tokens.transpose(1, 2).reshape_as(feat)
            attn_feat = self.out_proj(attn_feat)

        endmember_feat = torch.zeros_like(feat)
        if self.use_endmember_attn and endmember_matrix is not None:
            endmember_tokens = endmember_matrix.t().unsqueeze(0).expand(feat.shape[0], -1, -1)
            if endmember_tokens.shape[-1] != self.endmember_token_proj.in_features:
                raise ValueError(
                    f"Endmember spectral dimension {endmember_tokens.shape[-1]} does not match expected {self.endmember_token_proj.in_features}"
                )
            material_weights = F.adaptive_avg_pool2d(abund, 1).flatten(1).unsqueeze(-1)
            endmember_tokens = endmember_tokens * (1.0 + material_weights)

            endmember_tokens = self.endmember_token_proj(endmember_tokens)
            feat_tokens = feat.flatten(2).transpose(1, 2)
            endmember_attn_tokens, _ = self.endmember_attn(feat_tokens, endmember_tokens, endmember_tokens, need_weights=False)
            endmember_feat = endmember_attn_tokens.transpose(1, 2).reshape_as(feat)
            endmember_feat = self.endmember_out_proj(endmember_feat)
            endmember_feat = endmember_feat * (self.endmember_res_scale * endmember_warmup_weight)

        guide_proposal = mask * guided + attn_feat + endmember_feat
        confidence = self._compute_confidence_map(abund, feat, guide_proposal) if self.use_guide_confidence else 1.0
        confidence_map = confidence if torch.is_tensor(confidence) else torch.ones(
            (feat.shape[0], 1, feat.shape[2], feat.shape[3]),
            device=feat.device,
            dtype=feat.dtype,
        )

        selective_gate = None
        if self.use_selective_gate:
            selective_input = torch.cat([feat, guide_proposal, confidence_map], dim=1)
            selective_hidden = self.selective_gate_pre(selective_input)
            selective_gate = torch.sigmoid(self.selective_gate_out(selective_hidden))
            guide_proposal = guide_proposal * selective_gate

        guide_delta = confidence_map * guide_proposal
        if self.guide_gate is not None:
            gate = torch.clamp(self.guide_gate, 0.0, 2.0)
            guide_delta = gate * guide_delta

        if guide_strength != 1.0:
            guide_delta = guide_delta * guide_strength

        if self.guide_max_residual_ratio > 0:
            feat_rms = feat.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            delta_rms = guide_delta.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            max_delta_rms = feat_rms * self.guide_max_residual_ratio
            residual_scale = torch.minimum(torch.ones_like(delta_rms), max_delta_rms / delta_rms)
            guide_delta = guide_delta * residual_scale

        self.last_confidence_map = confidence if torch.is_tensor(confidence) else None
        self.last_guide_delta = guide_delta
        self.last_selective_gate = selective_gate
        return feat + guide_delta
