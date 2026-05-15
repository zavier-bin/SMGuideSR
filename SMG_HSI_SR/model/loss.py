import torch
import torch.nn as nn
import torch.nn.functional as F


class EpochLossTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self._sums = {}
        self._counts = {}

    def update(self, name, value):
        if isinstance(value, torch.Tensor):
            value = float(value.detach().mean().item())
        else:
            value = float(value)

        if name not in self._sums:
            self._sums[name] = 0.0
            self._counts[name] = 0

        self._sums[name] += value
        self._counts[name] += 1

    def avg(self, name, default=0.0):
        count = self._counts.get(name, 0)
        if count == 0:
            return default
        return self._sums[name] / count

    def averages(self):
        return {name: self.avg(name) for name in self._sums.keys()}

    def has(self, name):
        return self._counts.get(name, 0) > 0


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, data_range=1.0, k1=0.01, k2=0.03, eps=1e-8):
        super().__init__()
        self.window_size = max(1, int(window_size))
        self.data_range = float(data_range)
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.eps = float(eps)
        self._window_cache = {}

    def _resolve_window_size(self, x):
        window_size = min(self.window_size, x.shape[-2], x.shape[-1])
        if window_size % 2 == 0:
            window_size = max(1, window_size - 1)
        return window_size

    def _get_window(self, channel, window_size, dtype, device):
        key = (channel, window_size, dtype, device)
        window = self._window_cache.get(key)
        if window is not None:
            return window

        sigma = max(float(window_size) / 6.0, 1e-6)
        coords = torch.arange(window_size, dtype=dtype, device=device) - (window_size - 1) / 2.0
        gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum().clamp_min(self.eps)
        kernel_2d = torch.outer(gauss, gauss)
        window = kernel_2d.expand(channel, 1, window_size, window_size).contiguous()
        self._window_cache[key] = window
        return window

    def forward(self, x, y):
        if x.shape != y.shape:
            raise ValueError(f"SSIMLoss expects matching shapes, got {x.shape} and {y.shape}")

        channel = x.shape[1]
        window_size = self._resolve_window_size(x)
        if window_size <= 1:
            return 1.0 - (1.0 - torch.abs(x - y).mean()).clamp(min=0.0, max=1.0)

        window = self._get_window(channel, window_size, x.dtype, x.device)
        pad = window_size // 2

        if pad > 0:
            x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
            y = F.pad(y, (pad, pad, pad, pad), mode='reflect')

        mu_x = F.conv2d(x, window, groups=channel)
        mu_y = F.conv2d(y, window, groups=channel)

        mu_x_sq = mu_x.pow(2)
        mu_y_sq = mu_y.pow(2)
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.conv2d(x * x, window, groups=channel) - mu_x_sq
        sigma_y_sq = F.conv2d(y * y, window, groups=channel) - mu_y_sq
        sigma_xy = F.conv2d(x * y, window, groups=channel) - mu_xy

        sigma_x_sq = sigma_x_sq.clamp_min(0.0)
        sigma_y_sq = sigma_y_sq.clamp_min(0.0)

        c1 = (self.k1 * self.data_range) ** 2
        c2 = (self.k2 * self.data_range) ** 2

        numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        ssim_map = numerator / denominator.clamp_min(self.eps)
        ssim_map = ssim_map.clamp(min=-1.0, max=1.0)
        return 1.0 - ssim_map.mean()


class HybridLoss(nn.Module):
    def __init__(
        self,
        lamd=1e-1,
        spatial_tv=True,
        spectral_tv=True,
        ssim_w=0.0,
        ssim_window_size=11,
        ssim_data_range=1.0,
        sam_w=0.0,
        gradient_w=0.0,
    ):
        super(HybridLoss, self).__init__()
        self.lamd = lamd
        self.use_spatial_TV = spatial_tv
        self.use_spectral_TV = spectral_tv
        self.ssim_w = float(ssim_w)
        self.sam_w = float(sam_w)
        self.gradient_w = float(gradient_w)
        self.fidelity = nn.L1Loss()
        self.spatial = TVLoss(weight=1e-3)
        self.spectral = TVLossSpectral(weight=1e-3)
        self.ssim = None
        if self.ssim_w > 0:
            self.ssim = SSIMLoss(window_size=ssim_window_size, data_range=ssim_data_range)

    def _spectral_angle_loss(self, y, gt):
        dot = (y * gt).sum(dim=1)
        y_norm = y.pow(2).sum(dim=1).sqrt().clamp_min(1e-6)
        gt_norm = gt.pow(2).sum(dim=1).sqrt().clamp_min(1e-6)
        cosine = torch.clamp(dot / (y_norm * gt_norm), -1.0 + 1e-6, 1.0 - 1e-6)
        return torch.acos(cosine).mean()

    def _gradient_loss(self, y, gt):
        # Match the paper's HSI gradient idea by comparing finite differences
        # along horizontal, vertical, and spectral dimensions.
        # Use finite-difference mismatch directly instead of TV regularization,
        # so the target HR image participates in the gradient objective.
        losses = []
        if y.shape[-2] > 1:
            losses.append(F.l1_loss(y[:, :, 1:, :] - y[:, :, :-1, :], gt[:, :, 1:, :] - gt[:, :, :-1, :]))
        if y.shape[-1] > 1:
            losses.append(F.l1_loss(y[:, :, :, 1:] - y[:, :, :, :-1], gt[:, :, :, 1:] - gt[:, :, :, :-1]))
        if y.shape[1] > 1:
            losses.append(F.l1_loss(y[:, 1:, :, :] - y[:, :-1, :, :], gt[:, 1:, :, :] - gt[:, :-1, :, :]))
        if not losses:
            return torch.zeros((), device=y.device, dtype=y.dtype)
        return sum(losses) / len(losses)

    def forward(self, y, gt):
        loss = self.fidelity(y, gt)
        spatial_TV = 0.0
        spectral_TV = 0.0
        ssim_loss = 0.0
        sam_loss = 0.0
        gradient_loss = 0.0
        if self.use_spatial_TV:
            spatial_TV = self.spatial(y)
        if self.use_spectral_TV:
            spectral_TV = self.spectral(y)
        if self.ssim is not None:
            ssim_loss = self.ssim(y, gt)
        if self.sam_w > 0:
            sam_loss = self._spectral_angle_loss(y, gt)
        if self.gradient_w > 0:
            gradient_loss = self._gradient_loss(y, gt)
        total_loss = (
            loss
            + spatial_TV
            + spectral_TV
            + self.ssim_w * ssim_loss
            + self.sam_w * sam_loss
            + self.gradient_w * gradient_loss
        )
        return total_loss


# from https://github.com/jxgu1016/Total_Variation_Loss.pytorch with slight modifications
class TVLoss(nn.Module):
    def __init__(self, weight=1.0):
        super(TVLoss, self).__init__()
        self.TVLoss_weight = weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:, :, 1:, :])
        count_w = self._tensor_size(x[:, :, :, 1:])
        # h_tv = torch.abs(x[:, :, 1:, :] - x[:, :, :h_x - 1, :]).sum()
        # w_tv = torch.abs(x[:, :, :, 1:] - x[:, :, :, :w_x - 1]).sum()
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.TVLoss_weight * (h_tv / count_h + w_tv / count_w) / batch_size

    def _tensor_size(self, t):
        return t.size()[1] * t.size()[2] * t.size()[3]


class TVLossSpectral(nn.Module):
    def __init__(self, weight=1.0):
        super(TVLossSpectral, self).__init__()
        self.TVLoss_weight = weight

    def forward(self, x):
        batch_size = x.size()[0]
        c_x = x.size()[1]
        count_c = self._tensor_size(x[:, 1:, :, :])
        # c_tv = torch.abs((x[:, 1:, :, :] - x[:, :c_x - 1, :, :])).sum()
        c_tv = torch.pow((x[:, 1:, :, :] - x[:, :c_x - 1, :, :]), 2).sum()
        return self.TVLoss_weight * 2 * (c_tv / count_c) / batch_size

    def _tensor_size(self, t):
        return t.size()[1] * t.size()[2] * t.size()[3]

class UncertaintyLoss(nn.Module):

    def __init__(self, v_num):
        super(UncertaintyLoss, self).__init__()
        sigma = torch.tensor([0.5]*v_num)
        self.sigma = nn.Parameter(sigma)
        self.v_num = v_num

    def forward(self, input):
        # 获取设备信息
        device = self.sigma.device

        # 初始化总损失为tensor
        loss = torch.tensor(0.0, device=device)

        if self.v_num != input.__len__():
            raise ValueError("UncertaintyLoss len is {} while input loss len is {}".format(self.v_num, input.__len__()))

        for i in range(self.v_num):
            # 确保损失是tensor且在正确设备上
            if isinstance(input[i], (int, float)):
                loss_i = torch.tensor(float(input[i]), device=device)
            else:
                loss_i = input[i]
                if hasattr(loss_i, 'to'):
                    loss_i = loss_i.to(device)
                # 如果是标量tensor，确保它有正确的形状
                if loss_i.dim() == 0:
                    loss_i = loss_i.unsqueeze(0).mean()  # 转换为可聚合的形式

            # 确保sigma是标量
            sigma_i = self.sigma[i]

            # 计算不确定性损失
            uncertainty_term = loss_i / (2 * sigma_i**2) + torch.log(1 + sigma_i**2)

            # 确保uncertainty_term是标量或可聚合的形式
            if uncertainty_term.dim() == 0:
                uncertainty_term = uncertainty_term.unsqueeze(0).mean()

            loss = loss + uncertainty_term.mean()  # 使用mean确保结果是标量

        return loss


class UnmixingLoss(nn.Module):
    def __init__(self, recon_w=1.0, sparse_w=1e-3, endmember_tv_w=1e-4, aux_hr_w=0.0, eps=1e-8):
        super().__init__()
        self.recon_w = recon_w
        self.sparse_w = sparse_w
        self.endmember_tv_w = endmember_tv_w
        self.aux_hr_w = aux_hr_w
        self.eps = eps
        self.l1 = nn.L1Loss()

    def forward(self, abundance, recon, target_lr, endmember_matrix, target_hr=None):
        loss_recon = self.l1(recon, target_lr)
        loss_sparse = torch.sqrt(abundance + self.eps).mean()
        loss_tv_endmember = torch.abs(endmember_matrix[1:, :] - endmember_matrix[:-1, :]).mean()

        total = self.recon_w * loss_recon + self.sparse_w * loss_sparse + self.endmember_tv_w * loss_tv_endmember

        loss_aux = torch.zeros((), device=recon.device)
        if target_hr is not None and self.aux_hr_w > 0:
            if target_hr.shape[-2:] != recon.shape[-2:]:
                target_hr = F.interpolate(target_hr, size=recon.shape[-2:], mode='bilinear', align_corners=False)
            loss_aux = self.l1(recon, target_hr)
            total = total + self.aux_hr_w * loss_aux

        return {
            'loss_um_total': total,
            'loss_um_recon': loss_recon,
            'loss_um_sparse': loss_sparse,
            'loss_um_endmember_tv': loss_tv_endmember,
            'loss_um_aux_hr': loss_aux,
        }

##################### loss
