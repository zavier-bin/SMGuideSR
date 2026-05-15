import os
import stat
# 设置只读权限（可删除但不可修改）
def set_readonly(path):
    for root, dirs, files in os.walk(path):
        for d in dirs:
            dir_path = os.path.join(root, d)
            os.chmod(dir_path, stat.S_IREAD | stat.S_IEXEC | stat.S_IWRITE)
        for f in files:
            file_path = os.path.join(root, f)
            os.chmod(file_path, stat.S_IREAD)

import torch.nn.functional as F
import torch
def bicubic_upscale(input:torch.Tensor, scale_factor: int) -> torch.Tensor:
    return F.interpolate(input, scale_factor=scale_factor, mode='bicubic', align_corners=False)