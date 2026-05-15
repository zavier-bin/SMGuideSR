import torch
import torch.nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
import time
import fcntl
from pathlib import Path
import shutil
import cv2
import random
from sklearn.manifold import TSNE
import torch.nn.functional as F
import subprocess
import time
import skimage

from utils import MetricsCal, TBVisualizer, HSISRData, tensorHSI2numpyRGB, set_readonly, visualize_feature_map, abundance_statistics
from model import Config
import model.net as net
import model.loss as loss
from model.backbone import get_backbone, HyperSIGMABackbone
from sklearn.metrics import accuracy_score, cohen_kappa_score
import math

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def resize_nearest(img, scale):
    # img: (C, H, W)
    img = np.transpose(img, (1, 2, 0))  # (H, W, C)
    h, w, c = img.shape
    img_up = cv2.resize(img, (w*scale, h*scale), interpolation=cv2.INTER_NEAREST)
    img_up = np.transpose(img_up, (2, 0, 1))  # (C, H*scale, W*scale)
    return img_up

class Model():

    def __init__(self, args:Config, args_file_path):
        self.args = args
        self.args_file_path = args_file_path
        setup_seed(self.args.Training.seed)
        #自身初始化
        self.best_psnr = 0
        self.best_um_psnr = 0
        self.best_sr_select_psnr = -float("inf")
        self.best_sr_select_sam = float("inf")
        self.best_sr_select_ergas = float("inf")
        self.epoch = 0

        self.device = torch.device(self.args.Training.device if torch.cuda.is_available() else 'cpu')
        self._resolve_experiment_paths()
        self.init_dir()
        #初始化network
        self.init_network()
        #初始化loss
        self.init_loss()
        #初始化optimizer 和 schedulers
        self.init_optimizer()
        #初始化数据集
        self.read_data()

        self.mpsnr = 0
        self.loss_all = 0

    def _resolve_experiment_paths(self):
        args_path = Path(self.args_file_path)
        config_root = Path("config")
        try:
            config_relative_path = args_path.relative_to(config_root)
        except ValueError:
            try:
                config_relative_path = args_path.resolve().relative_to(config_root.resolve())
            except ValueError:
                config_relative_path = Path(args_path.name)

        experiment_rel_path = config_relative_path.with_suffix("")
        group_rel_path = config_relative_path.parent

        self.config_relative_path = config_relative_path
        self.experiment_name = config_relative_path.stem
        self.checkpoint_root = Path("checkpoints")
        self.experiment_dir = self.checkpoint_root / experiment_rel_path
        self.group_save_dir = self.checkpoint_root if str(group_rel_path) == "." else self.checkpoint_root / group_rel_path
        self.group_metrics_path = self.group_save_dir / "best_metrics.md"
        self.group_metrics_lock_path = self.group_save_dir / ".best_metrics.lock"

    def init_dir(self):
        self.save_dir = f"{self.experiment_dir.as_posix()}/{time.strftime('%Y%m%d-%H%M%S')}/"
        os.makedirs(self.save_dir, exist_ok=True)
        # 拷贝 model 和 config 目录到 save_dir
        src_model = os.path.abspath("model")
        src_config = os.path.abspath(self.args_file_path)

        dst_model = os.path.join(self.save_dir, "model")
        dst_config = os.path.join(self.save_dir, "config")
        os.makedirs(dst_config, exist_ok=True)
        if os.path.exists(src_model):
            shutil.copytree(src_model, dst_model, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        if os.path.exists(src_config):
            shutil.copy2(src_config, dst_config)

        set_readonly(dst_model)
        set_readonly(dst_config)

        if self.args.Testing.set_visdom or self.args.Testing.set_scalar or getattr(self.args.Testing, 'set_guide', False):
            runs_dir = os.path.join(self.save_dir, "runs")
            os.makedirs(runs_dir, exist_ok=True)
            self.vis = TBVisualizer(log_dir=runs_dir)
        # 在 save_dir 下创建 tag 文件，并强制用户输入标签信息（无 .txt 后缀）
        tag_path = os.path.join(self.save_dir, "tag")
        tag_info = os.environ.get("SMGSR_TAG")
        if tag_info is None:
            tag_info = input("请输入本次实验的标签信息（将写入 tag 文件）：")
        else:
            print(f"使用环境变量 SMGSR_TAG 作为实验标签: {tag_info}")
        with open(tag_path, "w", encoding="utf-8") as f:
            f.write(tag_info.strip() + "\n")

    def _load_group_metrics_rows(self):
        rows = {}
        if not self.group_metrics_path.exists():
            return rows

        with open(self.group_metrics_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped.startswith("|"):
                    continue
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                if len(cells) != 7:
                    continue
                if cells[0].lower() == "experiment":
                    continue
                if all(cell and set(cell) <= {"-", ":"} for cell in cells):
                    continue
                rows[cells[0]] = cells[1:]
        return rows

    def _write_group_metrics_rows(self, rows):
        header = [
            "# Best SR Metrics",
            "",
            "| experiment | mpsnr | mssim | mcc | mrmse | msam | mergas |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        body = [
            f"| {experiment_name} | {' | '.join(metric_values)} |"
            for experiment_name, metric_values in sorted(rows.items())
        ]
        content = "\n".join(header + body) + "\n"

        tmp_path = self.group_metrics_path.with_name(
            f".{self.group_metrics_path.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, self.group_metrics_path)

    def _update_group_best_metrics(self, metrics):
        os.makedirs(self.group_save_dir, exist_ok=True)
        metric_values = [
            f"{float(metrics['mpsnr']):.4f}",
            f"{float(metrics['mssim']):.4f}",
            f"{float(metrics['mcc']):.4f}",
            f"{float(metrics['mrmse']):.4f}",
            f"{float(metrics['msam']):.4f}",
            f"{float(metrics['mergas']):.4f}",
        ]

        with open(self.group_metrics_lock_path, "w", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                rows = self._load_group_metrics_rows()
                rows[self.experiment_name] = metric_values
                self._write_group_metrics_rows(rows)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _sr_select_mode(self):
        return str(getattr(self.args.Training, "sr_select_mode", "psnr")).strip().lower()

    def _sr_select_enabled(self):
        return self._sr_select_mode() in {
            "psnr_tol_sam",
            "psnr_tolerance_sam",
            "sam_within_psnr",
        }

    def _should_update_sr_select(self, metrics):
        if not self._sr_select_enabled():
            return False

        psnr = float(metrics["mpsnr"])
        sam = float(metrics["msam"])
        ergas = float(metrics["mergas"])
        tolerance = float(getattr(self.args.Training, "sr_select_psnr_tolerance", 0.0))
        psnr_floor = float(self.best_psnr) - max(0.0, tolerance)

        if psnr + 1e-12 < psnr_floor:
            return False

        current_selection_valid = self.best_sr_select_psnr + 1e-12 >= psnr_floor
        if not current_selection_valid:
            return True

        if sam < self.best_sr_select_sam - 1e-8:
            return True
        if abs(sam - self.best_sr_select_sam) <= 1e-8:
            if psnr > self.best_sr_select_psnr + 1e-8:
                return True
            if abs(psnr - self.best_sr_select_psnr) <= 1e-8 and ergas < self.best_sr_select_ergas - 1e-8:
                return True
        return False

    def _update_sr_select_metrics(self, metrics):
        self.best_sr_select_psnr = float(metrics["mpsnr"])
        self.best_sr_select_sam = float(metrics["msam"])
        self.best_sr_select_ergas = float(metrics["mergas"])

        metrics_path = Path(self.save_dir) / "best_sr_select_metrics.md"
        tolerance = float(getattr(self.args.Training, "sr_select_psnr_tolerance", 0.0))
        content = (
            "| epoch | mode | psnr_tol | mpsnr | mssim | mcc | mrmse | msam | mergas |\n"
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
            f"| {self.epoch} | {self._sr_select_mode()} | {tolerance:.4f} | "
            f"{float(metrics['mpsnr']):.4f} | {float(metrics['mssim']):.4f} | "
            f"{float(metrics['mcc']):.4f} | {float(metrics['mrmse']):.4f} | "
            f"{float(metrics['msam']):.4f} | {float(metrics['mergas']):.4f} |\n"
        )
        metrics_path.write_text(content, encoding="utf-8")


    def init_network(self):
        self.backbone = get_backbone(args=self.args).to(self.device)
        self.sr_neck = None
        self.um_neck = None
        self.neck = None
        if self.args.Network.backbone_weight_path and self.args.Network.load_backbone:
            self.backbone.load_weights(
                spat_path=os.path.join(self.args.Network.backbone_weight_path, 'spat-vit-{}-ultra-checkpoint-1599.pth'.format(self.args.Network.backbone_size)),
                spec_path=os.path.join(self.args.Network.backbone_weight_path, 'spec-vit-{}-ultra-checkpoint-1599.pth'.format(self.args.Network.backbone_size))
            )

        if self.args.Network.freeze_backbone:
            self.backbone.freeze_backbone(
                freeze_patch_embed=getattr(self.args.Network, 'freeze_patch_embed_in_stage2', False)
            )
        self._set_backbone_mode(training=True)

        if self.args.Network.enable_sr:
            self.sr_neck = net.define_Neck(args=self.args, device=self.device, branch='sr')
            self.neck = self.sr_neck
            self.sr_stream = net.define_SRNet(args=self.args, device=self.device)
            if self.args.Training.load_pre:
                self._safe_load_component(
                    self.sr_stream,
                    self._resolve_pretrain_component_path(
                        getattr(self.args.Training, 'load_sr_head_path', None),
                        "_sr_stream_best.pth",
                        allow_fallback=True,
                    ),
                    strict=False,
                )
                self._safe_load_component(
                    self.sr_neck,
                    self._resolve_pretrain_component_path(
                        getattr(self.args.Training, 'load_sr_neck_path', None),
                        "_sr_neck_best.pth",
                        allow_fallback=False,
                    ),
                    strict=False,
                )
            if self.args.Training.use_multi_gpu:
                self.sr_stream = torch.nn.DataParallel(self.sr_stream).to(self.device).train()

        if self.args.Network.enable_um:
            self.um_neck = net.define_Neck(args=self.args, device=self.device, branch='um')
            self.um_stream = net.define_UmNet(args=self.args, device=self.device)
            if self.args.Training.load_pre:
                self._safe_load_component(
                    self.um_stream,
                    self._resolve_pretrain_component_path(
                        getattr(self.args.Training, 'load_um_head_path', None),
                        "_um_stream_best.pth",
                        allow_fallback=True,
                    ),
                    strict=False,
                )
                self._safe_load_component(
                    self.um_neck,
                    self._resolve_pretrain_component_path(
                        getattr(self.args.Training, 'load_um_neck_path', None),
                        "_um_neck_best.pth",
                        allow_fallback=False,
                    ),
                    strict=False,
                )
            if self.args.Training.use_multi_gpu:
                self.um_stream = torch.nn.DataParallel(self.um_stream).to(self.device)

        if self.args.Training.load_pre:
            self._safe_load_component(
                self.backbone,
                self._resolve_pretrain_component_path(
                    getattr(self.args.Training, 'load_backbone_path', None),
                    "_backbone_best.pth",
                    allow_fallback=False,
                ),
                strict=False,
            )


    def init_loss(self):
        if self.args.Network.enable_sr:
            self.cal_sr_loss = loss.HybridLoss(
                spatial_tv=True,
                spectral_tv=True,
                ssim_w=getattr(self.args.Training, 'sr_ssim_w', 0.0),
                ssim_window_size=getattr(self.args.Training, 'sr_ssim_window_size', 11),
                ssim_data_range=getattr(self.args.Training, 'sr_ssim_data_range', 1.0),
                sam_w=getattr(self.args.Training, 'sr_sam_w', 0.0),
                gradient_w=getattr(self.args.Training, 'sr_gradient_w', 0.0),
            )
        if self.args.Network.enable_um:
            self.cal_um_loss = loss.UnmixingLoss(
                recon_w=getattr(self.args.Training, 'um_recon_w', 1.0),
                sparse_w=getattr(self.args.Training, 'um_sparse_w', 1e-3),
                endmember_tv_w=getattr(self.args.Training, 'um_endmember_tv_w', 1e-4),
                aux_hr_w=getattr(self.args.Training, 'um_aux_hr_w', 0.0),
            )
        self.active_uncertainty_task_names = self._build_uncertainty_task_names()
        if getattr(self.args.Training, 'use_uncertainty_weighting', False) and self.active_uncertainty_task_names:
            self.task_uncertainty = loss.UncertaintyLoss(len(self.active_uncertainty_task_names)).to(self.device)
        else:
            self.task_uncertainty = None

    def _resolve_pretrain_component_path(self, explicit_path, default_filename, allow_fallback):
        if explicit_path:
            if os.path.isdir(explicit_path):
                return os.path.join(explicit_path, default_filename)
            return explicit_path

        if not allow_fallback:
            return None
        fallback_dir = getattr(self.args.Training, 'load_pre_path', None)
        if fallback_dir:
            return os.path.join(fallback_dir, default_filename)
        return None

    def _safe_load_component(self, module, ckpt_path, strict=True):
        if module is None or not ckpt_path:
            return
        if not os.path.exists(ckpt_path):
            print(f"[Warn] checkpoint not found: {ckpt_path}")
            return
        state = torch.load(ckpt_path, map_location=self.device)
        module.load_state_dict(state, strict=strict)

    def _set_module_requires_grad(self, module, enabled: bool):
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad = enabled

    def _stage2_detach_guide_active(self):
        return (
            self.args.Training.load_pre
            and self.args.Network.enable_sr
            and self.args.Network.enable_um
            and self.epoch < getattr(self.args.Training, 'stage2_detach_guide_epochs', 0)
        )

    def _should_train_um_head(self):
        if not self.args.Network.enable_um:
            return False
        if not self.args.Training.load_pre:
            return True
        if not bool(getattr(self.args.Training, 'tune_um_in_stage2', False)):
            return False
        return self.epoch >= getattr(self.args.Training, 'stage2_unfreeze_um_epoch', 0)

    def _apply_stage2_train_schedule(self):
        should_train_um = self._should_train_um_head()
        if self.args.Network.enable_um:
            self._set_module_requires_grad(self.um_stream, should_train_um)
            self._set_module_requires_grad(self.um_neck, should_train_um)

        if not hasattr(self, 'optimizers') or not self.optimizers:
            return

        for group in self.optimizers[0].param_groups:
            if group.get('name') in {'um_branch', 'um_head', 'um_neck'}:
                base_lr = group.get('scheduled_lr', group['lr'])
                group['lr'] = base_lr if should_train_um else 0.0

    def _get_um_input(self, batch):
        um_input = getattr(self.args.Network, 'um_input', 'lr')
        if um_input == 'hr':
            return batch[0]
        return batch[1]

    def _select_um_feature(self, ss_features):
        return ss_features

    def _get_neck(self, branch: str):
        if branch == 'sr':
            return self.sr_neck
        if branch == 'um':
            return self.um_neck
        raise ValueError(f'Unknown branch: {branch}')

    def _use_post_um_guide(self):
        return (
            self.args.Network.enable_um
            and getattr(self.args.Network, 'use_um_guide', False)
            and getattr(self.args.Network, 'use_post_um_guide', False)
        )

    def _use_pre_um_guide(self):
        return (
            self.args.Network.enable_um
            and getattr(self.args.Network, 'use_um_guide', False)
            and getattr(self.args.Network, 'use_pre_um_guide', False)
        )

    def _detach_feature_tree(self, features):
        if torch.is_tensor(features):
            return features.detach()
        if isinstance(features, list):
            return [self._detach_feature_tree(feat) for feat in features]
        if isinstance(features, tuple):
            return tuple(self._detach_feature_tree(feat) for feat in features)
        return features

    def _forward_backbone_input(self, x, detach=False):
        if detach:
            with torch.no_grad():
                return self.backbone(x)
        return self.backbone(x)

    def _compute_main_backbone_features(self, sr_input=None, um_input=None):
        sr_backbone_features = None
        um_backbone_features = None
        detach_um_backbone = (
            self.args.Network.enable_sr
            and getattr(self.args.Network, 'detach_um_backbone', False)
        )

        if sr_input is not None and um_input is not None and um_input is sr_input:
            shared_backbone_features = self._forward_backbone_input(sr_input, detach=False)
            sr_backbone_features = shared_backbone_features
            um_backbone_features = self._detach_feature_tree(shared_backbone_features) if detach_um_backbone else shared_backbone_features
            return sr_backbone_features, um_backbone_features

        if sr_input is not None:
            sr_backbone_features = self._forward_backbone_input(sr_input, detach=False)
        if um_input is not None:
            um_backbone_features = self._forward_backbone_input(um_input, detach=detach_um_backbone and sr_input is not None)
        return sr_backbone_features, um_backbone_features

    def _forward_branch_features(self, x, branch: str, abundance=None, endmember_matrix=None, endmember_warmup_weight=1.0):
        neck = self._get_neck(branch)
        if neck is None:
            return None
        backbone_features = self._forward_backbone_input(
            x,
            detach=(branch == 'um' and self.args.Network.enable_sr and getattr(self.args.Network, 'detach_um_backbone', False))
        )
        return self._forward_neck(
            backbone_features,
            branch,
            abundance=abundance,
            endmember_matrix=endmember_matrix,
            endmember_warmup_weight=endmember_warmup_weight,
        )

    def _forward_neck(self, backbone_features, branch: str, abundance=None, endmember_matrix=None, endmember_warmup_weight=1.0):
        neck = self._get_neck(branch)
        if neck is None:
            return None
        if branch == 'sr' and self._use_pre_um_guide():
            return neck(
                backbone_features,
                abundance=abundance,
                endmember_matrix=endmember_matrix,
                endmember_warmup_weight=endmember_warmup_weight,
            )
        return neck(backbone_features)

    def _prepare_guide_context(self, abundance):
        guide_abundance = abundance
        guide_endmember_matrix = None
        if self.args.Network.enable_um:
            um_model = getattr(self.um_stream, 'module', self.um_stream)
            guide_endmember_matrix = getattr(um_model, 'endmember_matrix', None)

        should_detach_guide = getattr(self.args.Network, 'guide_detach_um', True) or self._stage2_detach_guide_active()
        if (self._use_post_um_guide() or self._use_pre_um_guide()) and should_detach_guide:
            if guide_abundance is not None:
                guide_abundance = guide_abundance.detach()
            if guide_endmember_matrix is not None:
                guide_endmember_matrix = guide_endmember_matrix.detach()
        return guide_abundance, guide_endmember_matrix

    def _should_run_um_hr_branch(self):
        return self.args.Network.enable_um and (
            getattr(self.args.Training, 'um_hr_branch', False)
            or getattr(self.args.Training, 'um_aux_hr_w', 0.0) > 0
            or getattr(self.args.Training, 'um_abundance_consistency_w', 0.0) > 0
            or getattr(self.args.Training, 'use_quarter_hr_consistency', False)
        )

    def _aggregate_um_metrics(self, metrics_list):
        if not metrics_list:
            return {}
        keys = metrics_list[0].keys()
        return {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}

    def _sample_aligned_hr_lr_patch(self, hr_tensor, lr_tensor):
        scale = self.args.Training.n_scale
        hr_patch = min(getattr(self.args.Training, 'quarter_hr_patch_size', 16), hr_tensor.shape[-2], hr_tensor.shape[-1])
        hr_patch = max(scale, hr_patch)
        hr_patch = (hr_patch // scale) * scale
        lr_patch = max(1, hr_patch // scale)

        max_top_lr = max(lr_tensor.shape[-2] - lr_patch, 0)
        max_left_lr = max(lr_tensor.shape[-1] - lr_patch, 0)

        top_lr = 0 if max_top_lr == 0 else random.randint(0, max_top_lr)
        left_lr = 0 if max_left_lr == 0 else random.randint(0, max_left_lr)
        top_hr = top_lr * scale
        left_hr = left_lr * scale

        hr_patch_tensor = hr_tensor[:, :, top_hr:top_hr + hr_patch, left_hr:left_hr + hr_patch]
        lr_patch_tensor = lr_tensor[:, :, top_lr:top_lr + lr_patch, left_lr:left_lr + lr_patch]
        return hr_patch_tensor, lr_patch_tensor, (top_lr, left_lr, lr_patch)

    def _make_rgb_abundance_vis(self, abundance):
        abund_show = abundance[0, :min(3, abundance.shape[1])].detach().cpu().numpy()
        if abund_show.shape[0] == 1:
            abund_show = np.repeat(abund_show, 3, axis=0)
        elif abund_show.shape[0] == 2:
            abund_show = np.concatenate([abund_show, abund_show[:1]], axis=0)
        return abund_show

    def _make_heatmap(self, tensor_a, tensor_b):
        diff = (tensor_a - tensor_b).abs().mean(dim=1, keepdim=True)
        diff = diff.detach().cpu().numpy()[0]
        diff = diff / (diff.max() + 1e-8)
        return np.repeat(diff, 3, axis=0)

    def _compute_guide_monitor(self, sr_model, lr_input, sr_backbone_features, abundance, endmember_matrix, gt):
        pre_endmember_warmup_weight = self._get_endmember_warmup_weight(stage='pre')
        post_endmember_warmup_weight = self._get_endmember_warmup_weight(stage='post')
        guide_strength = self._get_stage2_guide_strength()
        guided_features = self._forward_neck(sr_backbone_features, 'sr', abundance=abundance, endmember_matrix=endmember_matrix, endmember_warmup_weight=pre_endmember_warmup_weight)
        noguide_features = self._forward_neck(sr_backbone_features, 'sr', abundance=None, endmember_matrix=None)
        sr_guided = sr_model(
            lr_input,
            guided_features,
            abundance if self._use_post_um_guide() else None,
            endmember_matrix if self._use_post_um_guide() else None,
            endmember_warmup_weight=post_endmember_warmup_weight,
            guide_strength=guide_strength,
        )
        selective_gate = None
        confidence_map = None
        guide_delta = None
        if self._use_post_um_guide():
            sr_module = getattr(sr_model, 'module', sr_model)
            guidance_module = getattr(sr_module, 'abund_guidance', None)
            selective_gate = getattr(guidance_module, 'last_selective_gate', None)
            confidence_map = getattr(guidance_module, 'last_confidence_map', None)
            guide_delta = getattr(guidance_module, 'last_guide_delta', None)
        sr_noguide = sr_model(lr_input, noguide_features, None, None, guide_strength=0.0)

        guided_metrics = dict(zip(['psnr', 'Ssim', 'cc', 'rmse', 'sam', 'ergas'], MetricsCal(gt, sr_guided, self.args.Training.n_scale)))
        no_guide_metrics = dict(zip(['psnr', 'Ssim', 'cc', 'rmse', 'sam', 'ergas'], MetricsCal(gt, sr_noguide, self.args.Training.n_scale)))
        delta_metrics = {f'delta_{k}': float(guided_metrics[k] - no_guide_metrics[k]) for k in guided_metrics.keys()}
        delta_metrics['guide_output_shift_l1'] = float(torch.mean(torch.abs(sr_guided - sr_noguide)).detach().cpu())
        delta_metrics['guide_output_shift_l2'] = float(torch.sqrt(torch.mean((sr_guided - sr_noguide) ** 2)).detach().cpu())
        if confidence_map is not None:
            delta_metrics['guide_conf_mean'] = float(confidence_map.mean().detach().cpu())
            delta_metrics['guide_conf_std'] = float(confidence_map.std(unbiased=False).detach().cpu())
        if guide_delta is not None:
            delta_metrics['guide_delta_abs_mean'] = float(torch.mean(torch.abs(guide_delta)).detach().cpu())
            delta_metrics['guide_delta_rms'] = float(torch.sqrt(torch.mean(guide_delta ** 2)).detach().cpu())
        if selective_gate is not None:
            delta_metrics['selective_gate_mean'] = float(selective_gate.mean().detach().cpu())
            delta_metrics['selective_gate_std'] = float(selective_gate.std(unbiased=False).detach().cpu())
            delta_metrics['selective_gate_min'] = float(selective_gate.min().detach().cpu())
            delta_metrics['selective_gate_max'] = float(selective_gate.max().detach().cpu())
        return sr_guided, sr_noguide, guided_metrics, no_guide_metrics, delta_metrics

    def _build_uncertainty_task_names(self):
        task_names = []
        if self.args.Network.enable_sr:
            task_names.append('sr')
        if self.args.Network.enable_um:
            task_names.append('um')
            if self._should_run_um_hr_branch():
                task_names.append('um_hr')
            if getattr(self.args.Training, 'um_abundance_consistency_w', 0.0) > 0:
                task_names.append('um_consistency')
        return task_names

    def _combine_task_losses(self, task_losses):
        self.active_uncertainty_task_names = [name for name, _ in task_losses]
        if getattr(self.args.Training, 'use_uncertainty_weighting', False) and self.task_uncertainty is not None and task_losses:
            return self.task_uncertainty([value for _, value in task_losses])
        total = torch.zeros((), device=self.device)
        for _, value in task_losses:
            total = total + value
        return total

    def _tensor_finite_ratio(self, value):
        if value is None or not torch.is_tensor(value):
            return 1.0
        finite_mask = torch.isfinite(value.detach())
        return float(finite_mask.float().mean().item())

    def _summarize_tensor_state(self, value):
        if value is None:
            return "none"
        if not torch.is_tensor(value):
            return f"type={type(value).__name__}"

        value = value.detach()
        finite_mask = torch.isfinite(value)
        finite_ratio = float(finite_mask.float().mean().item())
        if not finite_mask.any():
            return f"shape={tuple(value.shape)}, finite_ratio={finite_ratio:.6f}"

        finite_values = value[finite_mask]
        min_val = float(finite_values.min().item())
        max_val = float(finite_values.max().item())
        mean_abs = float(finite_values.abs().mean().item())
        return (
            f"shape={tuple(value.shape)}, finite_ratio={finite_ratio:.6f}, "
            f"min={min_val:.6g}, max={max_val:.6g}, mean_abs={mean_abs:.6g}"
        )

    def _raise_if_nonfinite_state(self, batch_index):
        if torch.isfinite(self.loss_all.detach()).all():
            return

        debug_tensors = [
            ('loss_all', self.loss_all),
            ('loss_sr', getattr(self, 'loss_sr', None)),
            ('loss_um', getattr(self, 'loss_um', None)),
            ('loss_um_recon', getattr(self, 'loss_um_recon', None)),
            ('loss_um_sparse', getattr(self, 'loss_um_sparse', None)),
            ('loss_um_hr', getattr(self, 'loss_um_hr', None)),
            ('loss_um_consistency', getattr(self, 'loss_um_consistency', None)),
            ('loss_guide_lowconf', getattr(self, 'loss_guide_lowconf', None)),
            ('loss_guide_advantage', getattr(self, 'loss_guide_advantage', None)),
            ('loss_guide_sam_advantage', getattr(self, 'loss_guide_sam_advantage', None)),
            ('loss_guide_residual', getattr(self, 'loss_guide_residual', None)),
            ('sr_output', getattr(self, 'sr_output', None)),
            ('sr_noguide_output', getattr(self, 'sr_noguide_output', None)),
            ('um_abund', getattr(self, 'um_abund', None)),
            ('um_recon', getattr(self, 'um_recon', None)),
            ('um_abund_hr', getattr(self, 'um_abund_hr', None)),
            ('um_recon_hr', getattr(self, 'um_recon_hr', None)),
            ('guide_confidence_map', getattr(self, 'guide_confidence_map', None)),
            ('guide_delta', getattr(self, 'guide_delta', None)),
        ]

        nonfinite_names = [
            name for name, value in debug_tensors
            if torch.is_tensor(value) and self._tensor_finite_ratio(value) < 1.0
        ]
        detail_lines = [
            f"  - {name}: {self._summarize_tensor_state(value)}"
            for name, value in debug_tensors
            if value is not None
        ]

        raise FloatingPointError(
            "Non-finite training state detected at "
            f"epoch={self.epoch}, batch={batch_index}, dataset={self.args.Dataset.dataset_name}. "
            f"Non-finite tensors: {', '.join(nonfinite_names) if nonfinite_names else 'unknown'}\n"
            + "\n".join(detail_lines)
        )

    def _spectral_angle_mean(self, pred, target):
        dot = (pred * target).sum(dim=1)
        pred_norm = pred.pow(2).sum(dim=1).sqrt().clamp_min(1e-6)
        target_norm = target.pow(2).sum(dim=1).sqrt().clamp_min(1e-6)
        cosine = torch.clamp(dot / (pred_norm * target_norm), -1.0 + 1e-6, 1.0 - 1e-6)
        return torch.acos(cosine).mean()

    def _get_endmember_warmup_weight(self, stage='post'):
        if stage == 'pre':
            epochs = getattr(self.args.Network, 'pre_endmember_warmup_epochs', 0)
            warmup_type = getattr(self.args.Network, 'pre_endmember_warmup_type', 'linear')
        else:
            epochs = getattr(self.args.Network, 'post_endmember_warmup_epochs', 0)
            warmup_type = getattr(self.args.Network, 'post_endmember_warmup_type', 'linear')

        warmup_weight = 1.0
        if epochs > 0 and self.epoch < epochs:
            if warmup_type == 'step':
                warmup_weight = 0.0
            elif warmup_type == 'linear':
                warmup_weight = self.epoch / epochs
            elif warmup_type == 'exponential':
                warmup_weight = math.exp(5 * (self.epoch / epochs - 1))
        return warmup_weight

    def _get_stage2_guide_strength(self):
        if not (
            self.args.Training.load_pre
            and self.args.Network.enable_um
            and getattr(self.args.Network, 'use_um_guide', False)
        ):
            return 1.0

        warmup_epochs = getattr(self.args.Training, 'stage2_guide_warmup_epochs', 0)
        init_scale = getattr(self.args.Training, 'stage2_guide_init_scale', 0.0)
        if warmup_epochs <= 0:
            return 1.0

        progress = min(max(float(self.epoch) / float(warmup_epochs), 0.0), 1.0)
        return init_scale + (1.0 - init_scale) * progress

    def _set_backbone_mode(self, training: bool):
        if training:
            if self.args.Network.backbone_eval:
                self.backbone.eval()
                self.backbone.set_peft_train_mode()
            else:
                self.backbone.train()
        else:
            self.backbone.eval()


    def init_optimizer(self):
        optimizer_layout = getattr(self.args.Training, 'optimizer_layout', 'compact')
        optim_params = []
        load_pre = self.args.Training.load_pre
        guide_lr_ratio = getattr(self.args.Training, 'guide_lr_ratio', 1.0)

        sr_stream_params = []
        sr_guide_params = []
        if self.args.Network.enable_sr:
            for name, param in self.sr_stream.named_parameters():
                if not param.requires_grad:
                    continue
                if 'abund_guidance.' in name:
                    sr_guide_params.append(param)
                else:
                    sr_stream_params.append(param)

        if optimizer_layout == 'compact':
            backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
            sr_branch_params = []
            um_branch_params = []

            if self.args.Network.enable_sr:
                if self.sr_neck is not None:
                    sr_branch_params.extend([p for p in self.sr_neck.parameters() if p.requires_grad])
                sr_branch_params.extend(sr_stream_params)

            if self.args.Network.enable_um:
                if self.um_neck is not None:
                    um_branch_params.extend([p for p in self.um_neck.parameters() if p.requires_grad])
                um_branch_params.extend([p for p in self.um_stream.parameters() if p.requires_grad])

            sr_lr = self.args.Training.lr * (getattr(self.args.Training, 'lr_ratio_stage2', 0.05) if load_pre else 1.0)
            um_lr = self.args.Training.um_lr * (getattr(self.args.Training, 'um_lr_ratio_stage2', 0.05) if load_pre else 1.0)
            backbone_lr = getattr(
                self.args.Training,
                'backbone_lr',
                self.args.Training.adapter_lr if load_pre else self.args.Training.lr,
            )
            backbone_weight_decay = getattr(
                self.args.Training,
                'backbone_weight_decay',
                self.args.Training.adapter_weight_decay if load_pre else self.args.Training.weight_decay,
            )

            if backbone_params:
                optim_params.append({
                    'name': 'backbone_adapt',
                    'params': backbone_params,
                    'lr': backbone_lr,
                    'scheduled_lr': backbone_lr,
                    'weight_decay': backbone_weight_decay,
                    'betas': (0.9, 0.999),
                })
            if sr_branch_params:
                optim_params.append({
                    'name': 'sr_branch',
                    'params': sr_branch_params,
                    'lr': sr_lr,
                    'scheduled_lr': sr_lr,
                    'weight_decay': self.args.Training.weight_decay,
                    'betas': (0.9, 0.999),
                })
            if sr_guide_params:
                optim_params.append({
                    'name': 'sr_guide',
                    'params': sr_guide_params,
                    'lr': sr_lr * guide_lr_ratio,
                    'scheduled_lr': sr_lr * guide_lr_ratio,
                    'weight_decay': self.args.Training.weight_decay,
                    'betas': (0.9, 0.999),
                })
            if um_branch_params:
                optim_params.append({
                    'name': 'um_branch',
                    'params': um_branch_params,
                    'lr': um_lr,
                    'scheduled_lr': um_lr,
                    'weight_decay': self.args.Training.um_weight_decay,
                    'betas': (0.9, 0.999),
                })
        elif optimizer_layout == 'fragmented':
            backbone_params = []
            backbone_adapter_params = []
            backbone_lora_params = []
            backbone_patch_embed_params = []

            for name, param in self.backbone.named_parameters():
                if not param.requires_grad:
                    continue
                if 'patch_embed' in name:
                    backbone_patch_embed_params.append(param)
                elif 'lora_' in name:
                    backbone_lora_params.append(param)
                elif 'adapters' in name:
                    backbone_adapter_params.append(param)
                else:
                    backbone_params.append(param)

            sr_lr = self.args.Training.lr * (getattr(self.args.Training, 'lr_ratio_stage2', 0.05) if load_pre else 1.0)
            um_lr = self.args.Training.um_lr * (getattr(self.args.Training, 'um_lr_ratio_stage2', 0.05) if load_pre else 1.0)
            backbone_lr = getattr(
                self.args.Training,
                'backbone_lr',
                self.args.Training.adapter_lr if load_pre else self.args.Training.lr,
            )
            backbone_weight_decay = getattr(
                self.args.Training,
                'backbone_weight_decay',
                self.args.Training.adapter_weight_decay if load_pre else self.args.Training.weight_decay,
            )
            backbone_misc_lr = getattr(self.args.Training, 'backbone_misc_lr', None)
            if backbone_misc_lr is None:
                backbone_misc_lr = backbone_lr
            backbone_misc_weight_decay = getattr(self.args.Training, 'backbone_misc_weight_decay', None)
            if backbone_misc_weight_decay is None:
                backbone_misc_weight_decay = backbone_weight_decay
            patch_embed_lr = getattr(self.args.Training, 'patch_embed_lr', None)
            if patch_embed_lr is None:
                patch_embed_lr = backbone_misc_lr
            patch_embed_weight_decay = getattr(self.args.Training, 'patch_embed_weight_decay', None)
            if patch_embed_weight_decay is None:
                patch_embed_weight_decay = backbone_misc_weight_decay

            if self.args.Network.enable_sr:
                if sr_stream_params:
                    optim_params.append({
                        'name': 'sr_head',
                        'params': sr_stream_params,
                        'lr': sr_lr,
                        'scheduled_lr': sr_lr,
                        'weight_decay': self.args.Training.weight_decay,
                        'betas': (0.9, 0.999),
                    })
                if sr_guide_params:
                    optim_params.append({
                        'name': 'sr_guide',
                        'params': sr_guide_params,
                        'lr': sr_lr * guide_lr_ratio,
                        'scheduled_lr': sr_lr * guide_lr_ratio,
                        'weight_decay': self.args.Training.weight_decay,
                        'betas': (0.9, 0.999),
                    })

            if self.args.Network.enable_um:
                um_params = [p for p in self.um_stream.parameters() if p.requires_grad]
                if um_params:
                    optim_params.append({
                        'name': 'um_head',
                        'params': um_params,
                        'lr': um_lr,
                        'scheduled_lr': um_lr,
                        'weight_decay': self.args.Training.um_weight_decay,
                        'betas': (0.9, 0.999),
                    })

            if backbone_params:
                optim_params.append({
                    'name': 'backbone_misc',
                    'params': backbone_params,
                    'lr': backbone_misc_lr,
                    'scheduled_lr': backbone_misc_lr,
                    'weight_decay': backbone_misc_weight_decay,
                    'betas': (0.9, 0.999),
                })
            if backbone_adapter_params:
                optim_params.append({
                    'name': 'adapter',
                    'params': backbone_adapter_params,
                    'lr': self.args.Training.adapter_lr,
                    'scheduled_lr': self.args.Training.adapter_lr,
                    'weight_decay': self.args.Training.adapter_weight_decay,
                    'betas': (0.9, 0.999),
                })
            if backbone_lora_params:
                optim_params.append({
                    'name': 'lora',
                    'params': backbone_lora_params,
                    'lr': self.args.Training.lora_lr,
                    'scheduled_lr': self.args.Training.lora_lr,
                    'weight_decay': self.args.Training.lora_weight_decay,
                    'betas': (0.9, 0.999),
                })
            if backbone_patch_embed_params:
                optim_params.append({
                    'name': 'patch_embed',
                    'params': backbone_patch_embed_params,
                    'lr': patch_embed_lr,
                    'scheduled_lr': patch_embed_lr,
                    'weight_decay': patch_embed_weight_decay,
                    'betas': (0.9, 0.999),
                })

            if self.args.Network.enable_sr and self.sr_neck is not None:
                sr_neck_params = [p for p in self.sr_neck.parameters() if p.requires_grad]
                if sr_neck_params:
                    optim_params.append({
                        'name': 'sr_neck',
                        'params': sr_neck_params,
                        'lr': self.args.Training.neck_lr,
                        'scheduled_lr': self.args.Training.neck_lr,
                        'weight_decay': self.args.Training.neck_weight_decay,
                        'betas': (0.9, 0.999),
                    })
            if self.args.Network.enable_um and self.um_neck is not None:
                um_neck_params = [p for p in self.um_neck.parameters() if p.requires_grad]
                if um_neck_params:
                    optim_params.append({
                        'name': 'um_neck',
                        'params': um_neck_params,
                        'lr': self.args.Training.neck_lr,
                        'scheduled_lr': self.args.Training.neck_lr,
                        'weight_decay': self.args.Training.neck_weight_decay,
                        'betas': (0.9, 0.999),
                    })
        else:
            raise ValueError(f"Unsupported optimizer layout: {optimizer_layout}")

        if self.task_uncertainty is not None:
            optim_params.append({
                'name': 'task_uncertainty',
                'params': list(self.task_uncertainty.parameters()),
                'lr': self.args.Training.lr,
                'scheduled_lr': self.args.Training.lr,
                'weight_decay': 0.0,
                'betas': (0.9, 0.999),
            })

        self.optimizers = [torch.optim.Adam(optim_params)]
        self.schedulers = [net.get_scheduler(optimizer, self.args) for optimizer in self.optimizers]
        self._apply_stage2_train_schedule()

    def read_data(self):
        normalize_mode = getattr(self.args.Dataset, 'normalize_mode', 'none')
        if (
            getattr(self.args.Training, 'load_pre', False)
            and (normalize_mode or 'none').lower() != 'none'
            and not getattr(self.args.Dataset, 'allow_pretrained_input_rescale', False)
        ):
            raise ValueError(
                "Dataset.normalize_mode is enabled while Training.load_pre=True. "
                "This changes the input scale seen by pretrained stage-2 checkpoints and can destabilize SR/UM guidance. "
                "Set normalize_mode: none or explicitly set allow_pretrained_input_rescale: true if you really want to resume with rescaled inputs."
            )

        dataset_kwargs = {
            'normalize_mode': normalize_mode,
            'normalize_reference': getattr(self.args.Dataset, 'normalize_reference', 'lr'),
            'normalize_low_percentile': getattr(self.args.Dataset, 'normalize_low_percentile', 1.0),
            'normalize_high_percentile': getattr(self.args.Dataset, 'normalize_high_percentile', 99.0),
            'normalize_per_channel': getattr(self.args.Dataset, 'normalize_per_channel', True),
            'normalize_clamp': getattr(self.args.Dataset, 'normalize_clamp', True),
        }
        train_set = HSISRData(
            image_dir=os.path.join(self.args.Dataset.data_set_root_path, self.args.Dataset.dataset_name, 'train'),
            n_scale=self.args.Training.n_scale,
            augment=True,
            **dataset_kwargs,
        )
        eval_set = HSISRData(
            image_dir=os.path.join(self.args.Dataset.data_set_root_path, self.args.Dataset.dataset_name, 'eval'),
            n_scale=self.args.Training.n_scale,
            augment=False,
            **dataset_kwargs,
        )
        test_set = HSISRData(
            image_dir=os.path.join(self.args.Dataset.data_set_root_path, self.args.Dataset.dataset_name, 'test'),
            n_scale=self.args.Training.n_scale,
            augment=False,
            **dataset_kwargs,
        )

        self.train_loader = DataLoader(train_set, batch_size=self.args.Training.batchsize, num_workers=getattr(self.args.Training, 'train_num_workers', 8), shuffle=True)
        self.val_loader = DataLoader(eval_set, batch_size=self.args.Training.batchsize, num_workers=getattr(self.args.Training, 'val_num_workers', 1), shuffle=False)
        self.test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

    def optimize_parameters(self, epoch):
        self.epoch = epoch
        epoch_start = time.time()
        self._apply_stage2_train_schedule()
        loop = tqdm(enumerate(self.train_loader),
                    total=len(self.train_loader),
                    leave=True,
                    dynamic_ncols=True)
        loop.set_description(f'{self.args.Dataset.dataset_name}x{self.args.Training.n_scale} Epoch [{epoch}/{self.args.Training.maxEpochs}]')
        self._set_backbone_mode(training=True)
        if self.args.Network.enable_sr and self.sr_neck is not None:
            self.sr_neck.to(self.device).train()
        if self.args.Network.enable_um and self.um_neck is not None:
            self.um_neck.to(self.device).train()
        if self.args.Network.enable_sr:
            self.sr_stream.to(self.device).train()
        if self.args.Network.enable_um:
            if self._should_train_um_head():
                self.um_stream.to(self.device).train()
            else:
                self.um_stream.to(self.device).eval()


        loss_tracker = loss.EpochLossTracker()
        for index, train_data_batch in loop:
            if self.args.Testing.gpu_memory_test and index > 1:
                break

            # load batch
            self.train_data_batch = [data.to(self.device) for data in train_data_batch]

            # forward
            self._forward()

            # backward
            self._backward()
            self._raise_if_nonfinite_state(index)

            # optimize
            for opt in self.optimizers:
                opt.zero_grad()
            self.loss_all.backward()
            for opt in self.optimizers:
                opt.step()

            loss_tracker.update('loss_all', self.loss_all)
            if hasattr(self, 'loss_sr'):
                loss_tracker.update('loss_sr', self.loss_sr)
            if hasattr(self, 'loss_um'):
                loss_tracker.update('loss_um', self.loss_um)
            if hasattr(self, 'loss_um_hr'):
                loss_tracker.update('loss_um_hr', self.loss_um_hr)
            if hasattr(self, 'loss_um_consistency'):
                loss_tracker.update('loss_um_consistency', self.loss_um_consistency)
            if hasattr(self, 'loss_guide_lowconf'):
                loss_tracker.update('loss_guide_lowconf', self.loss_guide_lowconf)
            if hasattr(self, 'loss_guide_advantage'):
                loss_tracker.update('loss_guide_advantage', self.loss_guide_advantage)
            if hasattr(self, 'loss_guide_sam_advantage'):
                loss_tracker.update('loss_guide_sam_advantage', self.loss_guide_sam_advantage)
            if hasattr(self, 'loss_guide_residual'):
                loss_tracker.update('loss_guide_residual', self.loss_guide_residual)

            postfix = {
                'loss_all': loss_tracker.avg('loss_all'),
                "lr": self.optimizers[0].param_groups[0]['lr'],
            }
            if loss_tracker.has('loss_sr'):
                postfix['loss_sr'] = loss_tracker.avg('loss_sr')
            if loss_tracker.has('loss_um'):
                postfix['loss_um'] = loss_tracker.avg('loss_um')
            if loss_tracker.has('loss_um_consistency'):
                postfix['loss_um_cons'] = loss_tracker.avg('loss_um_consistency')
            if loss_tracker.has('loss_guide_lowconf'):
                postfix['loss_g_low'] = loss_tracker.avg('loss_guide_lowconf')
            if loss_tracker.has('loss_guide_advantage'):
                postfix['loss_g_adv'] = loss_tracker.avg('loss_guide_advantage')
            if loss_tracker.has('loss_guide_sam_advantage'):
                postfix['loss_g_sam'] = loss_tracker.avg('loss_guide_sam_advantage')
            if loss_tracker.has('loss_guide_residual'):
                postfix['loss_g_res'] = loss_tracker.avg('loss_guide_residual')
            if self.task_uncertainty is not None:
                postfix['sigma0'] = float(self.task_uncertainty.sigma[0].detach().cpu())
            loop.set_postfix(postfix)

        if self.args.Testing.set_scalar:
            log_dict = {'loss_all': loss_tracker.avg('loss_all')}
            if loss_tracker.has('loss_sr'):
                log_dict['loss_sr'] = loss_tracker.avg('loss_sr')
            if loss_tracker.has('loss_um'):
                log_dict['loss_um'] = loss_tracker.avg('loss_um')
            if loss_tracker.has('loss_um_hr'):
                log_dict['loss_um_hr'] = loss_tracker.avg('loss_um_hr')
            if loss_tracker.has('loss_um_consistency'):
                log_dict['loss_um_consistency'] = loss_tracker.avg('loss_um_consistency')
            if loss_tracker.has('loss_guide_lowconf'):
                log_dict['loss_guide_lowconf'] = loss_tracker.avg('loss_guide_lowconf')
            if loss_tracker.has('loss_guide_advantage'):
                log_dict['loss_guide_advantage'] = loss_tracker.avg('loss_guide_advantage')
            if loss_tracker.has('loss_guide_sam_advantage'):
                log_dict['loss_guide_sam_advantage'] = loss_tracker.avg('loss_guide_sam_advantage')
            if loss_tracker.has('loss_guide_residual'):
                log_dict['loss_guide_residual'] = loss_tracker.avg('loss_guide_residual')
            self.vis.plot_scalars('Train_Loss', log_dict, self.epoch)
            if self.task_uncertainty is not None:
                sigma_dict = {
                    task_name: float(self.task_uncertainty.sigma[idx].detach().cpu())
                    for idx, task_name in enumerate(self.active_uncertainty_task_names)
                }
                self.vis.plot_scalars('TaskUncertainty', sigma_dict, self.epoch)

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch} finished in {epoch_time:.3f}s")
        if self.args.Training.if_save_epoch and epoch % self.args.Training.save_epoch_freq == 0:
            self._save_model('epoch')

    def _forward(self):

        abund = None
        self.sr_features = None
        self.um_features = None
        self.um_abund_hr = None
        self.um_recon_hr = None
        self.um_abund_lr_patch = None
        self.um_hr_patch = None
        self.um_lr_patch = None
        self.um_lr_patch_meta = None
        self.guide_confidence_map = None
        self.guide_delta = None
        self.sr_noguide_output = None

        lr_input = self.train_data_batch[1]
        um_input = self._get_um_input(self.train_data_batch) if self.args.Network.enable_um else None
        sr_backbone_features, um_backbone_features = self._compute_main_backbone_features(
            sr_input=lr_input if self.args.Network.enable_sr else None,
            um_input=um_input,
        )

        guide_abundance = None
        guide_endmember_matrix = None

        if self.args.Network.enable_um:
            self.um_features = self._forward_neck(um_backbone_features, 'um')
            um_feature = self._select_um_feature(self.um_features)
            self.um_abund, self.um_recon = self.um_stream(um_feature)
            guide_abundance, guide_endmember_matrix = self._prepare_guide_context(self.um_abund)

            if self._should_run_um_hr_branch():
                hr_input = self.train_data_batch[0]
                if getattr(self.args.Training, 'use_quarter_hr_consistency', False):
                    self.um_hr_patch, self.um_lr_patch, self.um_lr_patch_meta = self._sample_aligned_hr_lr_patch(self.train_data_batch[0], self.train_data_batch[1])
                    hr_input = self.um_hr_patch
                um_hr_features = self._forward_branch_features(hr_input, 'um')
                um_hr_feature = self._select_um_feature(um_hr_features)
                self.um_abund_hr, self.um_recon_hr = self.um_stream(um_hr_feature)
                if self.um_lr_patch_meta is not None:
                    top_lr, left_lr, lr_patch = self.um_lr_patch_meta
                    self.um_abund_lr_patch = self.um_abund[:, :, top_lr:top_lr + lr_patch, left_lr:left_lr + lr_patch]

        if self.args.Network.enable_sr:
            pre_endmember_warmup_weight = self._get_endmember_warmup_weight(stage='pre')
            post_endmember_warmup_weight = self._get_endmember_warmup_weight(stage='post')
            guide_strength = self._get_stage2_guide_strength()
            self.sr_features = self._forward_neck(
                sr_backbone_features,
                'sr',
                abundance=guide_abundance if self._use_pre_um_guide() else None,
                endmember_matrix=guide_endmember_matrix if self._use_pre_um_guide() else None,
                endmember_warmup_weight=pre_endmember_warmup_weight,
            )
            self.sr_output = self.sr_stream(
                self.train_data_batch[1],
                self.sr_features,
                guide_abundance if self._use_post_um_guide() else None,
                guide_endmember_matrix if self._use_post_um_guide() else None,
                endmember_warmup_weight=post_endmember_warmup_weight,
                guide_strength=guide_strength,
            )
            if self._use_post_um_guide() and hasattr(self.sr_stream, 'abund_guidance'):
                guidance_module = getattr(self.sr_stream, 'abund_guidance')
                self.guide_confidence_map = getattr(guidance_module, 'last_confidence_map', None)
                self.guide_delta = getattr(guidance_module, 'last_guide_delta', None)
                if (
                    (
                        getattr(self.args.Training, 'guide_lowconf_w', 0.0) > 0
                        and self.guide_confidence_map is not None
                    )
                    or getattr(self.args.Training, 'guide_advantage_w', 0.0) > 0
                    or getattr(self.args.Training, 'guide_sam_advantage_w', 0.0) > 0
                ):
                    with torch.no_grad():
                        self.sr_noguide_output = self.sr_stream(
                            self.train_data_batch[1],
                            self.sr_features,
                            None,
                            None,
                            guide_strength=0.0,
                        )

    def _backward(self):
        task_losses = []
        self.loss_all = torch.zeros((), device=self.device)
        self.loss_guide_lowconf = torch.zeros((), device=self.device)
        self.loss_guide_residual = torch.zeros((), device=self.device)
        self.loss_guide_advantage = torch.zeros((), device=self.device)
        self.loss_guide_sam_advantage = torch.zeros((), device=self.device)
        if self.args.Network.enable_sr:
            self.loss_sr = self.cal_sr_loss(self.sr_output, self.train_data_batch[0]) * self.args.Training.sr_loss_weight
            task_losses.append(('sr', self.loss_sr))

        if self.args.Network.enable_um:
            um_input = self._get_um_input(self.train_data_batch)
            target_hr_aux = self.train_data_batch[0] if getattr(self.args.Training, 'um_aux_hr_w', 0.0) > 0 else None
            um_model = getattr(self.um_stream, 'module', self.um_stream)
            um_losses = self.cal_um_loss(
                abundance=self.um_abund,
                recon=self.um_recon,
                target_lr=um_input,
                endmember_matrix=um_model.endmember_matrix,
                target_hr=target_hr_aux
            )
            self.loss_um = um_losses['loss_um_total']
            self.loss_um_recon = um_losses['loss_um_recon']
            self.loss_um_sparse = um_losses['loss_um_sparse']
            self.loss_um_endmember_tv = um_losses['loss_um_endmember_tv']
            self.loss_um_hr = torch.zeros((), device=self.device)
            self.loss_um_consistency = torch.zeros((), device=self.device)

            if self.um_abund_hr is not None and self.um_recon_hr is not None:
                hr_target = self.um_hr_patch if self.um_hr_patch is not None else self.train_data_batch[0]
                hr_losses = self.cal_um_loss(
                    abundance=self.um_abund_hr,
                    recon=self.um_recon_hr,
                    target_lr=hr_target,
                    endmember_matrix=um_model.endmember_matrix,
                    target_hr=None
                )
                self.loss_um_hr = hr_losses['loss_um_total']
                target_abund_lr = self.um_abund_lr_patch if self.um_abund_lr_patch is not None else self.um_abund
                pooled_abund_hr = F.adaptive_avg_pool2d(self.um_abund_hr, target_abund_lr.shape[-2:])
                self.loss_um_consistency = F.l1_loss(target_abund_lr, pooled_abund_hr)

            task_losses.append(('um', getattr(self.args.Training, 'um_loss_weight', 1.0) * self.loss_um))
            if self.um_abund_hr is not None and self.um_recon_hr is not None:
                task_losses.append(('um_hr', getattr(self.args.Training, 'um_hr_loss_w', 1.0) * self.loss_um_hr))
                if getattr(self.args.Training, 'um_abundance_consistency_w', 0.0) > 0:
                    task_losses.append(('um_consistency', getattr(self.args.Training, 'um_abundance_consistency_w', 0.0) * self.loss_um_consistency))

        if self.sr_noguide_output is not None and self.guide_confidence_map is not None:
            confidence = self.guide_confidence_map
            if confidence.shape[-2:] != self.sr_output.shape[-2:]:
                confidence = F.interpolate(confidence, size=self.sr_output.shape[-2:], mode='bilinear', align_corners=False)
            lowconf = 1.0 - confidence
            self.loss_guide_lowconf = (lowconf * torch.abs(self.sr_output - self.sr_noguide_output)).mean()
            if getattr(self.args.Training, 'guide_lowconf_w', 0.0) > 0:
                task_losses.append(('guide_lowconf', getattr(self.args.Training, 'guide_lowconf_w', 0.0) * self.loss_guide_lowconf))

        if self.sr_noguide_output is not None:
            target = self.train_data_batch[0]
            guide_advantage_w = getattr(self.args.Training, 'guide_advantage_w', 0.0)
            if guide_advantage_w > 0:
                guided_l1 = F.l1_loss(self.sr_output, target)
                noguide_l1 = F.l1_loss(self.sr_noguide_output.detach(), target)
                margin = getattr(self.args.Training, 'guide_advantage_margin', 0.0)
                self.loss_guide_advantage = F.relu(guided_l1 - noguide_l1 + margin)
                task_losses.append(('guide_advantage', guide_advantage_w * self.loss_guide_advantage))

            guide_sam_advantage_w = getattr(self.args.Training, 'guide_sam_advantage_w', 0.0)
            if guide_sam_advantage_w > 0:
                guided_sam = self._spectral_angle_mean(self.sr_output, target)
                noguide_sam = self._spectral_angle_mean(self.sr_noguide_output.detach(), target)
                margin = getattr(self.args.Training, 'guide_sam_advantage_margin', 0.0)
                self.loss_guide_sam_advantage = F.relu(guided_sam - noguide_sam + margin)
                task_losses.append(('guide_sam_advantage', guide_sam_advantage_w * self.loss_guide_sam_advantage))

        if self.guide_delta is not None and getattr(self.args.Training, 'guide_residual_w', 0.0) > 0:
            self.loss_guide_residual = self.guide_delta.pow(2).mean()
            task_losses.append(('guide_residual', getattr(self.args.Training, 'guide_residual_w', 0.0) * self.loss_guide_residual))

        self.loss_all = self._combine_task_losses(task_losses)


            # Train on all classes including background (0)
            # No label shifting or masking needed


    def update_lr(self, epoch):
        for scheduler in self.schedulers:
            if self.args.Training.lr_policy == 'plateau':
                scheduler.step(self.mpsnr)
            else:
                scheduler.step()
        pass

    def _save_model(self, mod='best', stream='all'):
        # Determine save directory and suffix based on mod
        if mod == 'epoch':
            save_dir = os.path.join(self.save_dir, 'epochs')
            suffix = f'epoch_{self.epoch}'
        elif mod == 'best':
            save_dir = os.path.join(self.save_dir, 'best')
            suffix = 'best'
        elif mod == 'sr_select':
            save_dir = os.path.join(self.save_dir, 'best_sr_select')
            suffix = 'sr_select'
        else:
            return

        os.makedirs(save_dir, exist_ok=True)
        stable_best_dir = None
        if mod == 'best' and not getattr(self.args.Training, 'load_pre', False):
            stable_best_dir = self.group_save_dir / "best"
            stable_best_dir.mkdir(parents=True, exist_ok=True)

        def save_component(component, name, only_trainable=False):
            # Construct filename: _name_suffix.pth
            filename = f'_{name}_{suffix}.pth'
            if only_trainable:
                state_dict = component.state_dict()
                trainable_keys = {n for n, p in component.named_parameters() if p.requires_grad}
                to_save = {k: v for k, v in state_dict.items() if k in trainable_keys}
                save_path = os.path.join(save_dir, filename)
                torch.save(to_save, save_path)
                if stable_best_dir is not None:
                    torch.save(to_save, stable_best_dir / filename)
            else:
                state_dict = component.state_dict()
                save_path = os.path.join(save_dir, filename)
                torch.save(state_dict, save_path)
                if stable_best_dir is not None:
                    torch.save(state_dict, stable_best_dir / filename)

        # Always save backbone
        save_component(self.backbone, 'backbone', only_trainable=True)
        if self.sr_neck is not None:
            save_component(self.sr_neck, 'sr_neck', only_trainable=True)
            if not self.args.Network.enable_um:
                save_component(self.sr_neck, 'neck', only_trainable=True)
        if self.um_neck is not None:
            save_component(self.um_neck, 'um_neck', only_trainable=True)

        # Save streams based on 'stream' argument and configuration
        if stream in ['sr', 'all'] and self.args.Network.enable_sr:
            save_component(self.sr_stream, 'sr_stream')
        if stream in ['um', 'all'] and self.args.Network.enable_um:
            save_component(self.um_stream, 'um_stream')




    def test(self):
        mpsnr = []
        mSsim = []
        mcc = []
        mrmse = []
        msam = []
        mergas = []
        um_recon_metrics = []
        um_abund_metrics = []
        guide_monitor_guided = []
        guide_monitor_noguide = []
        guide_monitor_delta = []


        if self.args.Testing.set_visdom:
            gt_img = []
            lr_img = []
            sr_img = []
            um_recon_img = []
            abund_vis_img = []
            mean_map_img = []
            max_map_img = []
            norm_map_img = []
            pca_map_img = []
        if getattr(self.args.Testing, 'set_guide', False):
            guide_abund_img = []
            guide_diff_img = []
            guide_err_guided_img = []
            guide_err_noguide_img = []
            guide_sr_noguide_img = []


        # 选择设备
        test_device = torch.device('cpu' if self.args.Testing.use_cpu_test else self.device)
        train_device = self.device  # 保存训练设备

        self.backbone.to(test_device)
        self._set_backbone_mode(training=False)
        if self.sr_neck is not None:
            self.sr_neck.to(test_device).eval()
        if self.um_neck is not None:
            self.um_neck.to(test_device).eval()

        with torch.no_grad():
            # 解包 DataParallel 并切换到测试设备，同时设为 eval 模式
            if self.args.Network.enable_sr:
                if self.args.Training.use_multi_gpu:
                    sr_model = getattr(self.sr_stream, 'module', self.sr_stream).to(test_device).eval()
                else:
                    sr_model = self.sr_stream.to(test_device).eval()
            if self.args.Network.enable_um:
                if self.args.Training.use_multi_gpu:
                    um_model = getattr(self.um_stream, 'module', self.um_stream).to(test_device).eval()
                else:
                    um_model = self.um_stream.to(test_device).eval()



            for index, test_data_batch in enumerate(self.test_loader):
                # 移动输入到目标设备
                test_data_batch : torch.Tensor = [t.to(test_device) for t in test_data_batch]
                # 推理流程
                um_input = self._get_um_input(test_data_batch)
                sr_backbone_features, um_backbone_features = self._compute_main_backbone_features(
                    sr_input=test_data_batch[1] if self.args.Network.enable_sr else None,
                    um_input=um_input if self.args.Network.enable_um else None,
                )
                guide_abundance = None
                guide_endmember_matrix = None
                um_features = self._forward_neck(um_backbone_features, 'um') if self.args.Network.enable_um else None

                if self.args.Network.enable_um:
                    um_feature = self._select_um_feature(um_features)
                    abundance, um_recon = um_model(um_feature)
                    um_recon_metrics.append(dict(zip(
                        ['psnr', 'Ssim', 'cc', 'rmse', 'sam', 'ergas'],
                        MetricsCal(um_input, um_recon, 1)
                    )))
                    um_abund_metrics.append(abundance_statistics(abundance))
                    guide_abundance, guide_endmember_matrix = self._prepare_guide_context(abundance)

                if self.args.Network.enable_sr:
                    pre_endmember_warmup_weight = self._get_endmember_warmup_weight(stage='pre')
                    post_endmember_warmup_weight = self._get_endmember_warmup_weight(stage='post')
                    guide_strength = self._get_stage2_guide_strength()
                    sr_features = self._forward_neck(
                        sr_backbone_features,
                        'sr',
                        abundance=guide_abundance if self._use_pre_um_guide() else None,
                        endmember_matrix=guide_endmember_matrix if self._use_pre_um_guide() else None,
                        endmember_warmup_weight=pre_endmember_warmup_weight,
                    )
                    if getattr(self.args.Testing, 'set_guide', False) and self.args.Network.enable_um and (self._use_pre_um_guide() or self._use_post_um_guide()):
                        sr, sr_noguide, guided_metrics, no_guide_metrics, delta_metrics = self._compute_guide_monitor(
                            sr_model=sr_model,
                            lr_input=test_data_batch[1],
                            sr_backbone_features=sr_backbone_features,
                            abundance=guide_abundance,
                            endmember_matrix=guide_endmember_matrix,
                            gt=test_data_batch[0]
                        )
                        guide_monitor_guided.append(guided_metrics)
                        guide_monitor_noguide.append(no_guide_metrics)
                        guide_monitor_delta.append(delta_metrics)
                    else:
                        sr = sr_model(
                            test_data_batch[1],
                            sr_features,
                            guide_abundance if self._use_post_um_guide() else None,
                            guide_endmember_matrix if self._use_post_um_guide() else None,
                            endmember_warmup_weight=post_endmember_warmup_weight,
                            guide_strength=guide_strength,
                        )
                        sr_noguide = None
                    psnr, Ssim, cc, rmse, sam, ergas = MetricsCal(test_data_batch[0], sr, self.args.Training.n_scale)

                    mpsnr.append(psnr)
                    mSsim.append(Ssim)
                    mcc.append(cc)
                    mrmse.append(rmse)
                    msam.append(sam)
                    mergas.append(ergas)


                if self.args.Testing.set_visdom:
                    gt_img.append(tensorHSI2numpyRGB(test_data_batch[0], self.args.Dataset.show_channel))
                    lr_img.append(tensorHSI2numpyRGB(test_data_batch[1], self.args.Dataset.show_channel))
                    if self.args.Network.enable_sr:
                        sr_img.append(tensorHSI2numpyRGB(sr, self.args.Dataset.show_channel))
                    if self.args.Network.enable_um:
                        um_recon_img.append(tensorHSI2numpyRGB(um_recon, self.args.Dataset.show_channel))
                        abund_show = self._make_rgb_abundance_vis(abundance)
                        abund_vis_img.append(abund_show)
                    cat_mean_map = []
                    cat_max_map = []
                    cat_norm_map = []
                    cat_pca_map = []
                    feature_bank = sr_features if sr_features is not None else um_features
                    for f_index in range(min(4, len(feature_bank))):
                        feat = feature_bank[f_index].cpu().detach().numpy()
                        mean_map, max_map, norm_map, pca_map = visualize_feature_map(feat)
                        cat_mean_map.append(mean_map)
                        cat_max_map.append(max_map)
                        cat_norm_map.append(norm_map)
                        cat_pca_map.append(pca_map)
                    mean_map_img.append(np.concatenate(cat_mean_map, axis=2))
                    max_map_img.append(np.concatenate(cat_max_map, axis=2))
                    norm_map_img.append(np.concatenate(cat_norm_map, axis=2))
                    pca_map_img.append(np.concatenate(cat_pca_map, axis=2))

                if getattr(self.args.Testing, 'set_guide', False) and self.args.Network.enable_sr and self.args.Network.enable_um and (self._use_pre_um_guide() or self._use_post_um_guide()) and sr_noguide is not None:
                    guide_abund_img.append(self._make_rgb_abundance_vis(abundance))
                    guide_diff_img.append(self._make_heatmap(sr, sr_noguide))
                    guide_err_guided_img.append(self._make_heatmap(sr, test_data_batch[0]))
                    guide_err_noguide_img.append(self._make_heatmap(sr_noguide, test_data_batch[0]))
                    guide_sr_noguide_img.append(tensorHSI2numpyRGB(sr_noguide, self.args.Dataset.show_channel))

            if self.args.Network.enable_sr:
                sr_metrics = {
                    'mpsnr': float(np.mean(mpsnr)),
                    'mssim': float(np.mean(mSsim)),
                    'mcc': float(np.mean(mcc)),
                    'mrmse': float(np.mean(mrmse)),
                    'msam': float(np.mean(msam)),
                    'mergas': float(np.mean(mergas)),
                }
                print("SR Metrics: psnr {mpsnr:.4f}, Ssim {mssim:.4f}, cc {mcc:.4f}, rmse {mrmse:.4f}, sam {msam:.4f}, ergas {mergas:.4f}".format(**sr_metrics))
                self.mpsnr = sr_metrics['mpsnr']
                if self.mpsnr > self.best_psnr:
                    self.best_psnr = self.mpsnr
                    self._save_model(mod='best', stream='sr')
                    self._update_group_best_metrics(sr_metrics)
                if self._should_update_sr_select(sr_metrics):
                    self._save_model(mod='sr_select', stream='sr')
                    self._update_sr_select_metrics(sr_metrics)

                if self.args.Testing.set_scalar:
                    self.vis.plot_scalars('SRMetrics', {
                        'psnr': sr_metrics['mpsnr'],
                        'Ssim': sr_metrics['mssim'],
                        'cc': sr_metrics['mcc'],
                        'rmse': sr_metrics['mrmse'],
                        'sam': sr_metrics['msam'],
                        'ergas': sr_metrics['mergas']
                    }, self.epoch)

            if self.args.Network.enable_um:
                um_recon_mean = self._aggregate_um_metrics(um_recon_metrics)
                um_abund_mean = self._aggregate_um_metrics(um_abund_metrics)
                if self.best_um_psnr < um_recon_mean['psnr']:
                    self.best_um_psnr = um_recon_mean['psnr']
                    self._save_model(mod='best', stream='um')
                print("UM Recon Metrics: psnr {psnr:.4f}, Ssim {Ssim:.4f}, cc {cc:.4f}, rmse {rmse:.4f}, sam {sam:.4f}, ergas {ergas:.4f}".format(**um_recon_mean))
                print("UM Abundance Stats: sum_to_one_error {sum_to_one_error:.6f}, sparsity_l1 {sparsity_l1:.6f}, entropy {entropy:.6f}, dominance {dominance:.6f}".format(**um_abund_mean))
                if self.args.Testing.set_scalar:
                    self.vis.plot_scalars('UMReconMetrics', um_recon_mean, self.epoch)
                    self.vis.plot_scalars('UMAbundanceMetrics', um_abund_mean, self.epoch)

            if getattr(self.args.Testing, 'set_guide', False) and guide_monitor_delta:
                guide_guided_mean = self._aggregate_um_metrics(guide_monitor_guided)
                guide_noguide_mean = self._aggregate_um_metrics(guide_monitor_noguide)
                guide_delta_mean = self._aggregate_um_metrics(guide_monitor_delta)
                guide_metrics_line = (
                    "Guide Metrics: guided psnr {psnr:.4f}, no_guide psnr {no_guide_psnr:.4f}, "
                    "delta_psnr {delta_psnr:.4f}, guided sam {sam:.4f}, no_guide sam {no_guide_sam:.4f}, "
                    "delta_sam {delta_sam:.4f}"
                )
                if 'guide_output_shift_l1' in guide_delta_mean:
                    guide_metrics_line += (
                        ", shift_l1 {guide_output_shift_l1:.5f}, shift_l2 {guide_output_shift_l2:.5f}"
                    )
                if 'guide_conf_mean' in guide_delta_mean:
                    guide_metrics_line += (
                        ", conf_mean {guide_conf_mean:.4f}, conf_std {guide_conf_std:.4f}"
                    )
                if 'guide_delta_rms' in guide_delta_mean:
                    guide_metrics_line += (
                        ", delta_abs_mean {guide_delta_abs_mean:.5f}, delta_rms {guide_delta_rms:.5f}"
                    )
                if 'selective_gate_mean' in guide_delta_mean:
                    guide_metrics_line += (
                        ", gate_mean {selective_gate_mean:.4f}, gate_std {selective_gate_std:.4f}, "
                        "gate_min {selective_gate_min:.4f}, "
                        "gate_max {selective_gate_max:.4f}"
                    )
                print(guide_metrics_line.format(
                    psnr=guide_guided_mean['psnr'],
                    no_guide_psnr=guide_noguide_mean['psnr'],
                    delta_psnr=guide_delta_mean['delta_psnr'],
                    sam=guide_guided_mean['sam'],
                    no_guide_sam=guide_noguide_mean['sam'],
                    delta_sam=guide_delta_mean['delta_sam'],
                    guide_output_shift_l1=guide_delta_mean.get('guide_output_shift_l1', 0.0),
                    guide_output_shift_l2=guide_delta_mean.get('guide_output_shift_l2', 0.0),
                    guide_conf_mean=guide_delta_mean.get('guide_conf_mean', 0.0),
                    guide_conf_std=guide_delta_mean.get('guide_conf_std', 0.0),
                    guide_delta_abs_mean=guide_delta_mean.get('guide_delta_abs_mean', 0.0),
                    guide_delta_rms=guide_delta_mean.get('guide_delta_rms', 0.0),
                    selective_gate_mean=guide_delta_mean.get('selective_gate_mean', 0.0),
                    selective_gate_std=guide_delta_mean.get('selective_gate_std', 0.0),
                    selective_gate_min=guide_delta_mean.get('selective_gate_min', 0.0),
                    selective_gate_max=guide_delta_mean.get('selective_gate_max', 0.0),
                ))
                # self.vis.plot_scalars('GuideMetrics/Guided', guide_guided_mean, self.epoch)
                # self.vis.plot_scalars('GuideMetrics/NoGuide', guide_noguide_mean, self.epoch)
                self.vis.plot_scalars('GuideMetrics/Delta', guide_delta_mean, self.epoch)


            if self.args.Network.use_lora:
                fine_tune_param = [p for n, p in self.backbone.named_parameters() if "lora_B" in n]
                self.vis.plot_scalars("NetWorks",{
                    "lora_B_mean": np.mean([p.abs().mean().item() for p in fine_tune_param])
                }, self.epoch)
            if self.args.Network.use_layer_adapter:
                fine_tune_param = [p for n, p in self.backbone.named_parameters() if ("adapters" in n and "fc2" in n)]
                self.vis.plot_scalars("NetWorks",{
                    "adapter_fc2_mean": np.mean([p.abs().mean().item() for p in fine_tune_param])
                }, self.epoch)

            if self.args.Network.use_meta_adapter:
                gamma, beta = sum(np.array([layer.get_gamma_beta_sums() for layer in self.backbone.spat_encoder.meta_adapters.values()]))/len(self.backbone.spat_encoder.meta_adapters)
                self.vis.plot_scalars("NetWorks",{
                    "meta_adapter_gamma_sum": gamma,
                    "meta_adapter_beta_sum": beta
                }, self.epoch)

            if self.args.Network.use_bridge_adapter:
                gamma_spat, gamma_spec = sum(np.array([(layer.gamma_spat.mean().item(), layer.gamma_spec.mean().item()) for layer in self.backbone.bridge_adapters.values()]))
                self.vis.plot_scalars("NetWorks",{
                    "gamma_spat": gamma_spat,
                    "gamma_spec": gamma_spec
                }, self.epoch)
                pass

                # 合并gt_img列表中的所有图片：将每个形状为 (c, h, w) 的图片沿高度方向拼接，
                # 得到一个形状为 (c, n*h, w) 的图像（n 为图片数量）
            if self.args.Testing.set_visdom:
                # Determine concatenation axis
                concat_axis = 1 if self.args.Dataset.concat_direction == 'vertical' else 2

                if self.epoch == 0:
                    gt_img = np.concatenate(gt_img, axis=concat_axis)
                    # print("gt_img shape:", gt_img.shape)
                    lr_img = np.concatenate(lr_img, axis=concat_axis)
                    # lr_img = resize_nearest(lr_img, self.args.n_scale)
                    if self.args.Network.enable_sr:
                        sr_img = np.concatenate(sr_img, axis=concat_axis)


                    mean_map_img = np.concatenate(mean_map_img, axis=concat_axis)
                    max_map_img = np.concatenate(max_map_img, axis=concat_axis)
                    norm_map_img = np.concatenate(norm_map_img, axis=concat_axis)
                    pca_map_img = np.concatenate(pca_map_img, axis=concat_axis)

                    vis_dict = {
                        "gt": gt_img,
                        "lr": lr_img,
                        "zmean": mean_map_img,
                        "zmax": max_map_img,
                        "znorm": norm_map_img,
                        "zpca": pca_map_img
                    }
                    if self.args.Network.enable_sr:
                        vis_dict["sr"] = sr_img
                    if self.args.Network.enable_um:
                        vis_dict["um_recon"] = np.concatenate(um_recon_img, axis=concat_axis)
                        vis_dict["abund"] = np.concatenate(abund_vis_img, axis=concat_axis)


                    self.vis.display_images(vis_dict, self.epoch)
                else:
                    mean_map_img = np.concatenate(mean_map_img, axis=concat_axis)
                    max_map_img = np.concatenate(max_map_img, axis=concat_axis)
                    norm_map_img = np.concatenate(norm_map_img, axis=concat_axis)
                    pca_map_img = np.concatenate(pca_map_img, axis=concat_axis)

                    vis_dict = {
                        "zmean": mean_map_img,
                        "zmax": max_map_img,
                        "znorm": norm_map_img,
                        "zpca": pca_map_img
                    }

                    if self.args.Network.enable_sr:
                        sr_img = np.concatenate(sr_img, axis=concat_axis)
                        vis_dict["sr"] = sr_img
                    if self.args.Network.enable_um:
                        vis_dict["um_recon"] = np.concatenate(um_recon_img, axis=concat_axis)
                        vis_dict["abund"] = np.concatenate(abund_vis_img, axis=concat_axis)



                    self.vis.display_images(vis_dict, self.epoch)

            if getattr(self.args.Testing, 'set_guide', False) and guide_monitor_delta:
                concat_axis = 1 if self.args.Dataset.concat_direction == 'vertical' else 2
                guide_vis = {
                    'guide_abund': np.concatenate(guide_abund_img, axis=concat_axis),
                    'guide_delta': np.concatenate(guide_diff_img, axis=concat_axis),
                    'guide_err_guided': np.concatenate(guide_err_guided_img, axis=concat_axis),
                    # 'guide_err_noguide': np.concatenate(guide_err_noguide_img, axis=concat_axis),
                    # 'guide_sr_noguide': np.concatenate(guide_sr_noguide_img, axis=concat_axis),
                }
                self.vis.display_images(guide_vis, self.epoch)

                # self.vis.add_video_frame('sr', sr_img)

        # 测试完成后，将模型移回训练设备并设为训练模式
        if self.args.Testing.use_cpu_test and test_device != train_device:
            print("正在将模型从CPU移回GPU...")
            # 如果使用多GPU，需要重新包装DataParallel
            if self.args.Training.use_multi_gpu:
                if self.args.Network.enable_sr:
                    self.sr_stream = torch.nn.DataParallel(sr_model).to(train_device).train()
                if self.args.Network.enable_um:
                    self.um_stream = torch.nn.DataParallel(um_model).to(train_device)

            else:
                # 单GPU情况下直接移动
                if self.args.Network.enable_sr:
                    self.sr_stream = sr_model.to(train_device).train()
                if self.args.Network.enable_um:
                    self.um_stream = um_model.to(train_device)

            if self.sr_neck is not None:
                self.sr_neck.to(train_device)
            if self.um_neck is not None:
                self.um_neck.to(train_device)
            self.backbone.to(train_device)


            print("模型已移回训练设备")
        else:
            # 如果没有改变设备，只需要设回训练模式
            if self.args.Network.enable_sr:
                self.sr_stream.train()
            if self.args.Network.enable_um:
                if self._should_train_um_head():
                    self.um_stream.train()
                else:
                    self.um_stream.eval()
        self._set_backbone_mode(training=True)
        if self.sr_neck is not None:
            self.sr_neck.to(train_device).train()
        if self.um_neck is not None:
            self.um_neck.to(train_device).train()



    def model_test(self):
        if self.args.Network.enable_sr:
            self.sr_stream.eval()
        with torch.no_grad():
            train_data_batch = next(iter(self.train_loader))
            self.train_data_batch = [t.to(self.device) for t in train_data_batch]
            self.epoch = 0
            self._model_test_batch()

            self.epoch = 50  # 可选任意合法值
            # 调用 forward 和 backward
            self._model_test_batch()

    def _model_test_batch(self):
        pass
        
if __name__ == "__main__":
    pass
