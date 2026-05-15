import os
import numpy as np
import visdom
from torch.utils.tensorboard import SummaryWriter

class VisdomVisualizer:
    def __init__(self, env="HSI_SR", port=8097):
        self.vis = visdom.Visdom(env=env, port=port)
        self.env = env
        self.scalar_win = {}
        self.image_win = {}
        self.line_win = {}

    def plot_scalar(self, tag, value, step):
        if tag not in self.scalar_win:
            self.scalar_win[tag] = self.vis.line(
                X=np.array([step]), Y=np.array([value]), win=tag, opts=dict(title=tag, xlabel='step', ylabel=tag)
            )
        else:
            self.vis.line(
                X=np.array([step]), Y=np.array([value]), win=self.scalar_win[tag], update='append'
            )

    def plot_scalars(self, tag, value_dict, step):
        for k, v in value_dict.items():
            self.plot_scalar(f"{tag}/{k}", v, step)

    def display_images(self, visuals, step, resize=None):
        """
        visuals: dict, key为图片名，value为numpy (C,H,W) or (H,W,C)
        resize: (w, h) or None
        """
        for name, img in visuals.items():
            if isinstance(img, np.ndarray):
                if img.ndim == 2:
                    img_show = img[None]
                elif img.shape[0] > 3:
                    img_show = img[:3]
                elif img.shape[0] in [1, 3]:
                    img_show = img
                elif img.shape[-1] in [1, 3]:
                    img_show = np.transpose(img, (2, 0, 1))
                else:
                    img_show = img
                img_show = img_show.astype(np.float32)
                if img_show.max() > 1:
                    img_show = img_show / img_show.max()
                if resize is not None:
                    import cv2
                    c, h, w = img_show.shape
                    img_show = np.stack([
                        cv2.resize(img_show[i], resize, interpolation=cv2.INTER_NEAREST) for i in range(c)
                    ], axis=0)
                win_name = f"{name}_step{step}"
                self.vis.image(img_show, win=win_name, opts=dict(title=win_name))
            else:
                pass  # 只支持numpy

    def plot_spectral_lines(self, real, rec, point, step, tag='spectral'):
        """
        real, rec: numpy (C,H,W)
        point: (h, w)
        """
        real_line = real[:, point[0], point[1]]
        rec_line = rec[:, point[0], point[1]]
        X = np.arange(len(real_line))
        win_name = f"{tag}_step{step}"
        self.vis.line(
            Y=np.stack([real_line, rec_line], axis=1),
            X=np.tile(X[:, None], (1, 2)),
            win=win_name,
            opts=dict(title=win_name, legend=['real', 'rec'], xlabel='Band', ylabel='Value')
        )

    def close(self):
        pass  # visdom不需要关闭

class TBVisualizer:
    def __init__(self, log_dir="runs/HSI_SR"):
        self.writer = SummaryWriter(log_dir=log_dir)
        self.log_dir = log_dir

    def plot_scalar(self, tag, value, step):
        self.writer.add_scalar(tag, value, step)

    def plot_scalars(self, tag, value_dict, step):
        for k, v in value_dict.items():
            self.writer.add_scalar(f"{tag}/{k}", v, step)

    def display_images(self, visuals, step, resize=None):
        for name, img in visuals.items():
            if isinstance(img, np.ndarray):
                if img.ndim == 2:
                    img_show = img[None]
                elif img.shape[0] > 3:
                    img_show = img[:3]
                elif img.shape[0] in [1, 3]:
                    img_show = img
                elif img.shape[-1] in [1, 3]:
                    img_show = np.transpose(img, (2, 0, 1))
                else:
                    img_show = img
                img_show = img_show.astype(np.float32)
                if img_show.max() > 1:
                    img_show = img_show / img_show.max()
                if resize is not None:
                    import cv2
                    c, h, w = img_show.shape
                    img_show = np.stack([
                        cv2.resize(img_show[i], resize, interpolation=cv2.INTER_NEAREST) for i in range(c)
                    ], axis=0)
                self.writer.add_image(name, img_show, step, dataformats='CHW')

    def plot_spectral_lines(self, real, rec, point, step, tag='spectral'):
        import matplotlib.pyplot as plt
        real_line = real[:, point[0], point[1]]
        rec_line = rec[:, point[0], point[1]]
        fig, ax = plt.subplots()
        ax.plot(real_line, label='real')
        ax.plot(rec_line, label='rec')
        ax.legend()
        self.writer.add_figure(tag, fig, step)
        plt.close(fig)

    def add_video(self, tag, imgs_list, fps=2):
        """
        imgs_list: List of numpy arrays (C,H,W), will be stacked as (T,C,H,W)
        tag: str, e.g. 'SR/img1_video'
        fps: int, frames per second for video playback
        """
        import torch
        imgs_tensor = torch.stack([torch.from_numpy(img) for img in imgs_list], dim=0)  # (T,C,H,W)
        imgs_tensor = imgs_tensor.unsqueeze(0)  # (1,T,C,H,W)
        self.writer.add_video(tag, imgs_tensor, global_step=0, fps=fps)

    def add_video_frame(self, tag, img, fps=1, output_dir=None, save_format='gif'):
        """
        每次调用自动叠加帧并立即保存为GIF或MP4，适合VSCode直接查看。
        tag: str，视频分组名（如'SR/random_img_video'），会自动转为合法文件名
        img: numpy (C,H,W)
        fps: 帧率
        output_dir: 保存目录，默认log_dir
        save_format: 'gif' 或 'mp4'
        """
        import torch
        import imageio
        import cv2
        if not hasattr(self, '_video_buffer'):
            self._video_buffer = {}
        if tag not in self._video_buffer:
            self._video_buffer[tag] = []
        self._video_buffer[tag].append(img.astype(np.float32))
        self._video_fps = fps
        # 保存GIF或MP4
        if output_dir is None:
            output_dir = self.log_dir
        os.makedirs(output_dir, exist_ok=True)
        tag_filename = tag.replace('/', '_')
        frames = [np.transpose(frame, (1,2,0)) if frame.shape[0] in [1,3] else frame for frame in self._video_buffer[tag]]
        frames = [((frame - frame.min()) / (frame.max() - frame.min() + 1e-8) * 255).astype(np.uint8) for frame in frames]
        if save_format == 'gif':
            gif_path = os.path.join(output_dir, f"{tag_filename}.gif")
            imageio.mimsave(gif_path, frames, duration=1.0/fps)
        elif save_format == 'mp4':
            mp4_path = os.path.join(output_dir, f"{tag_filename}.mp4")
            if len(frames) > 0:
                h, w, c = frames[0].shape
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(mp4_path, fourcc, fps, (w, h))
                for frame in frames:
                    if c == 1:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    elif c == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    writer.write(frame)
                writer.release()
        else:
            raise ValueError("save_format must be 'gif' or 'mp4'")

    def flush_videos(self):
        """
        将所有累积的视频帧写入TensorBoard（每个tag一个视频），写入后清空缓存。
        修正：frames需转为torch.Tensor列表再stack。
        """
        for tag, frames in getattr(self, '_video_buffer', {}).items():
            if len(frames) == 0:
                continue
            import torch
            tensor_frames = [torch.from_numpy(frame) for frame in frames]
            imgs_tensor = torch.stack(tensor_frames, dim=0).unsqueeze(0)  # (1,T,C,H,W)
            self.writer.add_video(tag, imgs_tensor, global_step=0, fps=getattr(self, '_video_fps', 2))
        self._video_buffer = {}

    def close(self):
        self.writer.close()

if __name__ == "__main__":
    # 示例用法
    # Visdom 示例用法
    # from time import sleep
    # visdom_vis = VisdomVisualizer(env="HSI_SR_Demo")
    # for step in range(200):
    #     visdom_vis.plot_scalar('loss', 1.0/(step+1), step)
    #     visdom_vis.plot_scalars('metrics', {'psnr': 30+step, 'ssim': 0.8+0.01*step}, step)
    #     img = np.random.rand(3, 64, 64)
    #     visdom_vis.display_images({'random_img': img}, step, resize=(128, 128))
    #     real = np.random.rand(10, 16, 16)
    #     rec = np.random.rand(10, 16, 16)
    #     visdom_vis.plot_spectral_lines(real, rec, (8, 8), step)
    #     sleep(1)
    # print("Visdom 可视化示例已完成。请在浏览器访问 http://localhost:8097 查看结果。")

    # TensorBoard 示例用法
    tb_vis = TBVisualizer(log_dir="runs/HSI_SR_Demo")
    for step in range(10):
        tb_vis.plot_scalar('loss', 1.0/(step+1), step)
        tb_vis.plot_scalars('metrics', {'psnr': 30+step, 'ssim': 0.8+0.01*step}, step)
        img = np.random.rand(3, 64, 64)
        tb_vis.display_images({'random_img': img}, step, resize=(128, 128))
        # real = np.random.rand(10, 16, 16)
        # rec = np.random.rand(10, 16, 16)
        # tb_vis.plot_spectral_lines(real, rec, (8, 8), step)
        # 新增：每次加一帧到视频
        tb_vis.add_video_frame('SR/random_img_video', img, fps=1)
    tb_vis.flush_videos()
    tb_vis.close()
    print("TensorBoard 可视化示例已完成。请用: tensorboard --logdir runs/HSI_SR_Demo 查看结果。")

import torch
from typing import List
def tensorHSI2numpyRGB(input_HSI_tensor: torch.Tensor, show_channel: List[int]) -> np.ndarray:
    return input_HSI_tensor.cpu().numpy().squeeze()[show_channel, :, :]


from sklearn.decomposition import PCA

def visualize_feature_map(features: np.ndarray):
    """
    features: Tensor or ndarray of shape (B, C, H, W) or (C, H, W)
    """
    # 统一转为 numpy array (C, H, W)
    if isinstance(features, torch.Tensor):
        if features.ndim == 4:
            feat = features[0]
        else:
            feat = features
        feat = feat.detach().cpu().numpy()
    elif isinstance(features, np.ndarray):
        if features.ndim == 4:
            feat = features[0]
        else:
            feat = features
    else:
        raise TypeError("Input must be torch.Tensor or np.ndarray")

    C, H, W = feat.shape

    # 1. Mean Activation (平均激活)
    mean_map = feat.mean(axis=0)
    mean_map = np.expand_dims(mean_map, axis=0) / max(mean_map.max(), 1e-5)

    # 2. Max Activation (最大激活)
    max_map = feat.max(axis=0)
    max_map = np.expand_dims(max_map, axis=0) / max(max_map.max(), 1e-5)

    # 3. L2 Norm (特征强度)
    # numpy 计算 norm: axis=0 表示沿通道方向
    norm_map = np.linalg.norm(feat, ord=2, axis=0)
    norm_map = np.expand_dims(norm_map, axis=0) / max(norm_map.max(), 1e-5)
    # 4. PCA Visualization (伪彩色)
    # Reshape to (H*W, C) -> (N_samples, N_features)
    # 注意：PCA 是对特征通道进行降维，所以要把 (C, H, W) 变成 (H*W, C)
    feat_flat = feat.transpose(1, 2, 0).reshape(-1, C)

    # PCA 降维到 3 维
    pca = PCA(n_components=3)
    pca_feat = pca.fit_transform(feat_flat)

    # 归一化到 [0, 1] 用于显示 RGB
    pca_feat_min = pca_feat.min(axis=0)
    pca_feat_max = pca_feat.max(axis=0)
    # 防止除以0
    denom = pca_feat_max - pca_feat_min
    denom[denom == 0] = 1e-5
    pca_feat = (pca_feat - pca_feat_min) / denom

    pca_map = pca_feat.reshape(3, H, W)

    return mean_map, max_map, norm_map, pca_map