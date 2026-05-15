import torch
import torch.nn as nn
##################### 解混

# 解混网络（端元丰度一致性） 参考：https://github.com/HuQ1an/SNLSR

class SA(nn.Module):
    def __init__(self):
        super(SA, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.sigmoid(self.conv2d(out))
        return out * x


class MultiScaleFusion(nn.Module):
    def __init__(self, channels, input_num, hidden_ratio=0.5):
        super().__init__()
        self.input_num = input_num
        hidden = max(int(channels * hidden_ratio), 16)
        self.global_router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * input_num, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, input_num, kernel_size=1, bias=True),
        )
        self.local_router = nn.Sequential(
            nn.Conv2d(channels * input_num, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, input_num, kernel_size=1, bias=True),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.02, inplace=True),
        )
        nn.init.zeros_(self.global_router[-1].weight)
        nn.init.zeros_(self.global_router[-1].bias)
        nn.init.zeros_(self.local_router[-1].weight)
        nn.init.zeros_(self.local_router[-1].bias)

    def forward(self, features):
        if not isinstance(features, (list, tuple)):
            return features
        if len(features) == 1:
            return features[0]
        if len(features) != self.input_num:
            raise ValueError(f"Expected {self.input_num} features, but got {len(features)}")

        stacked = torch.stack(features, dim=1)
        cat_feat = torch.cat(features, dim=1)
        global_logits = self.global_router(cat_feat)
        local_logits = self.local_router(cat_feat)
        fusion_logits = global_logits + local_logits
        fusion_weights = torch.softmax(fusion_logits, dim=1).unsqueeze(2)
        fused = (stacked * fusion_weights).sum(dim=1)
        return self.out_proj(fused)

class UnmixingNet(nn.Module):
    def __init__(self, n_colors, f_dim = 64, numend=30, feature_inputs=4, use_multiscale_fusion=False):
        super().__init__()
        hidden = max(f_dim, 64)
        self.use_multiscale_fusion = use_multiscale_fusion
        self.feature_fusion = MultiScaleFusion(f_dim, feature_inputs) if self.use_multiscale_fusion else None
        self.abundance_encoder = nn.Sequential(
            nn.Conv2d(f_dim, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.02, inplace=True),
            SA(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.02, inplace=True),
            SA(),
        )

        self.abundance_refine = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=1, bias=False),
            nn.LeakyReLU(0.02, inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(hidden, numend, kernel_size=1, bias=True),
        )

        # 显式端元矩阵 E: [C, K], Y = E @ A
        self.endmember_matrix = nn.Parameter(torch.empty(n_colors, numend))
        nn.init.kaiming_uniform_(self.endmember_matrix, a=0.02)
        self.eps = 1e-8

    def _sum_to_one(self, logits):
        abund = torch.softmax(logits, dim=1)
        abund = abund / (abund.sum(dim=1, keepdim=True) + self.eps)
        return abund

    def decode(self, abundance):
        endmember = self.endmember_matrix.unsqueeze(-1).unsqueeze(-1)
        return nn.functional.conv2d(abundance, endmember, bias=None)

    def get_endmembers(self):
        return self.endmember_matrix.detach()

    def forward(self, ss_features):
        if self.use_multiscale_fusion and self.feature_fusion is not None:
            feat = self.feature_fusion(ss_features)
        elif isinstance(ss_features, (list, tuple)):
            feat = ss_features[-1]
        else:
            feat = ss_features
        feat = self.abundance_encoder(feat)
        logits = self.abundance_refine(feat)
        abundance = self._sum_to_one(logits)
        recon = self.decode(abundance)
        return abundance, recon
