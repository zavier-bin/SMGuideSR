import numpy as np
import torch.utils.data as data
import scipy.io as sio
import torch
import os

def data_augmentation(label, mode=0):
    if mode == 0:
        # original
        return label
    elif mode == 1:
        # flip up and down
        return np.flipud(label)
    elif mode == 2:
        # rotate counterwise 90 degree
        return np.rot90(label)
    elif mode == 3:
        # rotate 90 degree and flip up and down
        return np.flipud(np.rot90(label))
    elif mode == 4:
        # rotate 180 degree
        return np.rot90(label, k=2)
    elif mode == 5:
        # rotate 180 degree and flip
        return np.flipud(np.rot90(label, k=2))
    elif mode == 6:
        # rotate 270 degree
        return np.rot90(label, k=3)
    elif mode == 7:
        # rotate 270 degree and flip
        return np.flipud(np.rot90(label, k=3))

def is_mat_file(filename):
    return any(filename.endswith(extension) for extension in [".mat"])


def compute_percentile_bounds(array, low_percentile, high_percentile, per_channel):
    if per_channel:
        low = np.percentile(array, low_percentile, axis=(0, 1), keepdims=True)
        high = np.percentile(array, high_percentile, axis=(0, 1), keepdims=True)
    else:
        low = np.percentile(array, low_percentile)
        high = np.percentile(array, high_percentile)
    return low.astype(np.float32), high.astype(np.float32)


def normalize_with_bounds(array, low, high, clamp):
    scale = np.maximum(high - low, 1e-6).astype(np.float32)
    normalized = (array - low) / scale
    if clamp:
        normalized = np.clip(normalized, 0.0, 1.0)
    return normalized.astype(np.float32)


def robust_normalize_pair(
    gt,
    lr,
    reference="lr",
    low_percentile=1.0,
    high_percentile=99.0,
    per_channel=True,
    clamp=True,
):
    reference = (reference or "lr").lower()
    if reference == "joint":
        gt_low, gt_high = compute_percentile_bounds(gt, low_percentile, high_percentile, per_channel)
        lr_low, lr_high = compute_percentile_bounds(lr, low_percentile, high_percentile, per_channel)
        low = np.minimum(gt_low, lr_low)
        high = np.maximum(gt_high, lr_high)
    elif reference in {"gt", "hr"}:
        low, high = compute_percentile_bounds(gt, low_percentile, high_percentile, per_channel)
    else:
        low, high = compute_percentile_bounds(lr, low_percentile, high_percentile, per_channel)

    gt = normalize_with_bounds(gt, low, high, clamp)
    lr = normalize_with_bounds(lr, low, high, clamp)
    return gt, lr


import torch.nn.functional as F
class HSISRData(data.Dataset):
    def __init__(
        self,
        image_dir,
        n_scale,
        augment=None,
        use_3D=False,
        normalize_mode="none",
        normalize_reference="lr",
        normalize_low_percentile=1.0,
        normalize_high_percentile=99.0,
        normalize_per_channel=True,
        normalize_clamp=True,
    ):
        self.image_folders = [os.path.join(image_dir, x) for x in os.listdir(image_dir)]
        self.image_folders.sort()
        self.image_files = self.image_folders
        self.augment = augment
        self.use_3Dconv = use_3D
        self.n_scale = n_scale
        self.normalize_mode = (normalize_mode or "none").lower()
        self.normalize_reference = normalize_reference
        self.normalize_low_percentile = float(normalize_low_percentile)
        self.normalize_high_percentile = float(normalize_high_percentile)
        self.normalize_per_channel = bool(normalize_per_channel)
        self.normalize_clamp = bool(normalize_clamp)
        if self.augment:
            self.factor = 8
        else:
            self.factor = 1

    def __getitem__(self, index):
        file_index = index
        aug_num = 0
        if self.augment:
            file_index = index // self.factor
            aug_num = int(index % self.factor)
        load_dir = self.image_files[file_index]
        data = sio.loadmat(load_dir)
        gt = np.array(data['hr'][...], dtype=np.float32)
        lr = np.array(data['lrx{}'.format(int(self.n_scale))][...], dtype=np.float32)
        label = np.array(data['gt'][...], dtype=np.int64)

        gt, lr, label = data_augmentation(gt, mode=aug_num), data_augmentation(lr, mode=aug_num), data_augmentation(label, mode=aug_num)
        if self.normalize_mode == "robust":
            gt, lr = robust_normalize_pair(
                gt,
                lr,
                reference=self.normalize_reference,
                low_percentile=self.normalize_low_percentile,
                high_percentile=self.normalize_high_percentile,
                per_channel=self.normalize_per_channel,
                clamp=self.normalize_clamp,
            )
        if self.use_3Dconv:
            gt, lr = gt[np.newaxis, :, :, :], lr[np.newaxis, :, :, :]
            lr = torch.from_numpy(lr.copy()).permute(0, 3, 1, 2)
            gt = torch.from_numpy(gt.copy()).permute(0, 3, 1, 2)
        else:
            gt = torch.from_numpy(gt.copy()).permute(2, 0, 1)
            lr = torch.from_numpy(lr.copy()).permute(2, 0, 1)

        label = torch.from_numpy(label.copy())
        # label = F.interpolate(label.unsqueeze(0).unsqueeze(0).float(), size=lr.size()[1:], mode='nearest').squeeze(0).squeeze(0).long()
        return gt, lr, label

    def __len__(self):
        return len(self.image_files)*self.factor
