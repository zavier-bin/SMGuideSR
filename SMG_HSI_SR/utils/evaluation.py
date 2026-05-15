# Evaluation metrics. All functions accept input shape (C, H, W) or (1, C, H, W), channel-first.

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim


def compute_sam(x_true, x_pred):
    # input: numpy array shape (C,H,W) or (1,C,H,W)
    if x_true.ndim == 4 and x_true.shape[0] == 1:  # (1, C, H, W)
        x_true = x_true[0]
        x_pred = x_pred[0]
    assert x_true.ndim == 3 and x_true.shape == x_pred.shape
    C, H, W = x_true.shape
    # reshape to (H*W, C)
    ref = x_true.transpose(1,2,0).reshape(-1, C)
    tar = x_pred.transpose(1,2,0).reshape(-1, C)

    sam = (ref * tar).sum(axis=1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(tar, axis=1) + 1e-7)
    sam = np.clip(sam, -1.0, 1.0)
    sam = np.arccos(sam) * 180 / np.pi
    mSAM = sam.mean()
    return mSAM

# def compute_psnr(x_true, x_pred):
    # # input shape: (C, H, W)
    # assert x_true.ndim == 3 and x_pred.ndim == 3 and x_true.shape == x_pred.shape
    # C, H, W = x_true.shape
    # # per-channel flatten
    # ref = x_true.reshape(C, -1)
    # tar = x_pred.reshape(C, -1)
    # mse = np.mean((ref - tar)**2, axis=1)
    # max2 = np.max(ref, axis=1)**2
    # psnr = 10 * np.log10(max2 / (mse + 1e-10))
    # return psnr.mean()
def compute_psnr(img1, img2): # input torch: b, c, (h, w)
    mpsnr = 0
    for l in range(img1.shape[0]):

        mpsnr += 10. * np.log10(1. / np.mean((img1[l,:,:] - img2[l,:,:]) ** 2))

    return mpsnr / img1.shape[0]


def compute_ergas(x_true, x_pred, scale_factor):
    # input shape: (C, H, W)
    assert x_true.ndim == 3 and x_pred.ndim == 3 and x_true.shape == x_pred.shape
    C, H, W = x_true.shape
    err = x_true - x_pred
    sum_term = 0
    for c in range(C):
        err_c = err[c]
        mean_true = np.mean(x_true[c])
        sum_term += np.mean(err_c**2) / ((mean_true**2) + 1e-10)
    return (100 / scale_factor) * np.sqrt(sum_term / C)


def compute_cc(x_true, x_pred):
    # input shape: (C, H, W)
    C, H, W = x_true.shape
    result = np.ones((C,))
    for c in range(C):
        ref_flat = x_true[c].flatten()
        tar_flat = x_pred[c].flatten()

        # 检查标准差是否为0，避免除零警告
        ref_std = np.std(ref_flat)
        tar_std = np.std(tar_flat)

        if ref_std == 0 or tar_std == 0:
            # 如果任一通道标准差为0，返回1（完全相关）如果两者相同，否则返回0
            if np.allclose(ref_flat, tar_flat):
                result[c] = 1.0
            else:
                result[c] = 0.0
        else:
            CCi = np.corrcoef(ref_flat, tar_flat)
            result[c] = CCi[0,1]
    return result.mean()

def compute_rmse(x_true, x_pre):
    # input shape: (C, H, W)
    C, H, W = x_true.shape
    return np.sqrt(np.sum((x_true - x_pre)**2) / (C * H * W))



def MetricsCal(x_true, x_pred, scale):# c,w,h
    # allow input shapes: (1,C,H,W) or (C,H,W)
    if isinstance(x_true, torch.Tensor):
        x_true = x_true.detach().cpu().numpy()
    if isinstance(x_pred, torch.Tensor):
        x_pred = x_pred.detach().cpu().numpy()
    # squeeze batch dim if present
    if x_true.ndim == 4 and x_true.shape[0] == 1:
        x_true = x_true[0]
    if x_pred.ndim == 4 and x_pred.shape[0] == 1:
        x_pred = x_pred[0]
    # now x_true, x_pred have shape (C,H,W)
    psnr = compute_psnr(x_true, x_pred)
    ssims = []
    C, H, W = x_true.shape
    for c in range(C):
        # avoid zero-range
        dr = float(x_pred[c].max() - x_pred[c].min())
        ssimi = ssim(x_true[c], x_pred[c], data_range=dr if dr>0 else 1.0)
        ssims.append(ssimi)
    Ssim = np.mean(ssims)
    cc = compute_cc(x_true, x_pred)
    rmse = compute_rmse(x_true, x_pred)
    sam = compute_sam(x_true, x_pred)
    ergas = compute_ergas(x_true, x_pred, scale)

    return psnr, Ssim, cc, rmse, sam, ergas


def abundance_statistics(abundance):
    if isinstance(abundance, torch.Tensor):
        abundance = abundance.detach().cpu().numpy()
    if abundance.ndim == 4 and abundance.shape[0] == 1:
        abundance = abundance[0]
    sum_to_one_error = np.abs(abundance.sum(axis=0) - 1.0).mean()
    sparsity_l1 = np.abs(abundance).mean()
    entropy = -(abundance * np.log(abundance + 1e-8)).sum(axis=0).mean()
    dominance = abundance.max(axis=0).mean()
    return {
        'sum_to_one_error': float(sum_to_one_error),
        'sparsity_l1': float(sparsity_l1),
        'entropy': float(entropy),
        'dominance': float(dominance),
    }




if __name__ == "__main__":
    pass

