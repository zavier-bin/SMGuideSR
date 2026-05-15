import torch
import torch.nn as nn
from timm.layers import trunc_normal_

class LayerAdapter(nn.Module):
    """ 原有的 LayerAdapter，保持不变 """
    def __init__(self, dim, hidden_dim=None, act_layer=nn.GELU, scale=1.0):
        super().__init__()
        hidden_dim = hidden_dim or max(dim // 4, 1)
        self.down_proj = nn.Linear(dim, hidden_dim)
        self.conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = act_layer()
        self.up_proj = nn.Linear(hidden_dim, dim)
        self.scale = nn.Parameter(torch.tensor(scale)) if isinstance(scale, float) else scale
        self.init_weights()

    def init_weights(self):
        nn.init.kaiming_normal_(self.down_proj.weight, a=0, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.down_proj.bias, 0)
        nn.init.kaiming_normal_(self.conv.weight, a=0, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)
        nn.init.constant_(self.up_proj.weight, 0)
        nn.init.constant_(self.up_proj.bias, 0)

    def forward(self, x):
        B, N, C = x.shape
        import math
        H = int(math.sqrt(N))
        W = int(math.sqrt(N))
        shortcut = x
        x = self.down_proj(x)
        x = x.transpose(1, 2).view(B, -1, H, W)
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        x = self.up_proj(x)
        return shortcut + self.scale * x

class BridgeAdapter(nn.Module):
    def __init__(self, dim, num_tokens, mlp_ratio=0.25, init_scale_spat=0.1, init_scale_spec=0.02, spectral_kernel_size=3):
        super().__init__()

        self.num_tokens = num_tokens
        self.norm_spat = nn.LayerNorm(dim)
        self.norm_spec = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)

        self.spat_pool = nn.Linear(dim, 1)
        self.spec_pool = nn.Linear(dim, 1)

        self.spat_context_enc = nn.Linear(dim, hidden_dim)
        self.spec_context_enc = nn.Linear(dim, hidden_dim)

        self.spec_to_spat_gate = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        self.spat_to_spec_gate = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        self.spat_update = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        self.spec_token_mixer = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=spectral_kernel_size,
            padding=spectral_kernel_size // 2,
            groups=dim,
            bias=True,
        )

        self.spec_update = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        self.gamma_spat = nn.Parameter(init_scale_spat * torch.ones(dim))
        self.gamma_spec = nn.Parameter(init_scale_spec * torch.ones(dim))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

        if isinstance(m, nn.Conv1d):
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        nn.init.zeros_(self.spat_update[-1].weight)
        nn.init.zeros_(self.spec_update[-1].weight)
        nn.init.zeros_(self.spat_update[-1].bias)
        nn.init.zeros_(self.spec_update[-1].bias)

    def forward(self, x_spat, x_spec, alpha_spat=1.0, alpha_spec=0.0):
        feat_spat = self.norm_spat(x_spat)
        feat_spec = self.norm_spec(x_spec)

        weight_spat = torch.softmax(self.spat_pool(feat_spat).squeeze(-1), dim=1)
        ctx_spat = (feat_spat * weight_spat.unsqueeze(-1)).sum(dim=1)

        weight_spec = torch.softmax(self.spec_pool(feat_spec).squeeze(-1), dim=1)
        ctx_spec = (feat_spec * weight_spec.unsqueeze(-1)).sum(dim=1)

        ctx_spat_lat = self.spat_context_enc(ctx_spat)
        ctx_spec_lat = self.spec_context_enc(ctx_spec)

        gate_from_spec = 1.0 + torch.tanh(self.spec_to_spat_gate(ctx_spec_lat)).unsqueeze(1)
        gate_from_spat = 1.0 + torch.tanh(self.spat_to_spec_gate(ctx_spat_lat)).unsqueeze(1)

        out_spat = self.spat_update(feat_spat * gate_from_spec)

        spec_mixed = self.spec_token_mixer(feat_spec.transpose(1, 2)).transpose(1, 2)
        out_spec = self.spec_update((feat_spec + spec_mixed) * gate_from_spat)

        return (
            x_spat + alpha_spat * self.gamma_spat * out_spat,
            x_spec + alpha_spec * self.gamma_spec * out_spec,
        )

