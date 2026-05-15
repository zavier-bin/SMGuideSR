import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.nn import init
from torch.optim import lr_scheduler
import numpy as np
import random
from typing import Union, List, Optional
from model import Config
from model.backbone import HyperSIGMABackbone



################### 网络定义

def define_SRNet(args:Config, device, init_type='kaiming', init_gain=0.02):
    if 1:
        from model.sr_net import SRNet
        use_post_guide = bool(getattr(args.Network, 'use_um_guide', False) and getattr(args.Network, 'use_post_um_guide', False))
        guide_channels = args.Network.n_end if use_post_guide else args.Dataset.n_classes
        net = SRNet(
            embed_dim=args.Network.embed_dim,
            num_tokens=args.Network.num_tokens,
            n_colors=args.Dataset.n_colors,
            n_scale=args.Training.n_scale,
            fusion=args.Network.fusion,
            after_adapter=args.Network.after_adapter,
            n_classes=guide_channels,
            use_post_um_guide=use_post_guide,
            f_dim=args.Network.f_dim,
            spectral_channels=args.Dataset.n_colors,
            post_guide_use_film=use_post_guide and getattr(args.Network, 'post_guide_use_film', True),
            post_guide_use_spade=use_post_guide and getattr(args.Network, 'post_guide_use_spade', True),
            post_guide_use_cross_attn=use_post_guide and getattr(args.Network, 'post_guide_use_cross_attn', True),
            post_guide_use_endmember_attn=use_post_guide and getattr(args.Network, 'post_guide_use_endmember_attn', False),
            post_guide_use_spatial_gate=use_post_guide and getattr(args.Network, 'post_guide_use_spatial_gate', True),
            post_guide_use_gate=use_post_guide and getattr(args.Network, 'post_guide_use_gate', False),
            post_guide_use_selective_gate=use_post_guide and getattr(args.Network, 'post_guide_use_selective_gate', False),
            post_guide_gate_init=getattr(args.Network, 'post_guide_gate_init', 1.0),
            post_guide_selective_gate_init_bias=getattr(args.Network, 'post_guide_selective_gate_init_bias', -2.0),
            post_endmember_res_scale_init=getattr(args.Network, 'post_endmember_res_scale_init', 1.0),
            use_guide_confidence=use_post_guide and getattr(args.Network, 'use_guide_confidence', False),
            guide_confidence_detach=getattr(args.Network, 'guide_confidence_detach', True),
            guide_confidence_floor=getattr(args.Network, 'guide_confidence_floor', 0.05),
            guide_confidence_mode=getattr(args.Network, 'guide_confidence_mode', 'abundance'),
            guide_confidence_temperature=getattr(args.Network, 'guide_confidence_temperature', 4.0),
            guide_confidence_bias=getattr(args.Network, 'guide_confidence_bias', 0.0),
            guide_confidence_similarity_mix=getattr(args.Network, 'guide_confidence_similarity_mix', 1.0),
            guide_max_residual_ratio=getattr(args.Network, 'guide_max_residual_ratio', 0.0),
            use_dynamic_fusion=getattr(args.Network, 'use_dynamic_sr_fusion', False),
            dynamic_fusion_last_k=getattr(args.Network, 'dynamic_sr_fusion_last_k', 4),
            dynamic_fusion_use_local=getattr(args.Network, 'dynamic_sr_fusion_use_local', True),
            dynamic_fusion_mix_init_logit=getattr(args.Network, 'dynamic_sr_fusion_mix_init_logit', -4.0),
            use_tail_refine=getattr(args.Network, 'use_sr_tail_refine', False),
            tail_refine_last_k=getattr(args.Network, 'sr_tail_refine_last_k', 2),
            tail_refine_hidden_ratio=getattr(args.Network, 'sr_tail_refine_hidden_ratio', 1.0),
            tail_refine_use_local_router=getattr(args.Network, 'sr_tail_refine_use_local_router', True),
            tail_refine_mix_init_logit=getattr(args.Network, 'sr_tail_refine_mix_init_logit', -2.0),
            use_aux_residual_head=getattr(args.Network, 'use_aux_residual_head', False),
            aux_residual_head_last_k=getattr(args.Network, 'aux_residual_head_last_k', 2),
            aux_residual_head_alpha_init=getattr(args.Network, 'aux_residual_head_alpha_init', 0.0),
            aux_residual_head_max_ratio=getattr(args.Network, 'aux_residual_head_max_ratio', 0.03),
            aux_residual_head_hidden_ratio=getattr(args.Network, 'aux_residual_head_hidden_ratio', 1.0),
        )
    else:
        raise ValueError(f"Unknown version: ")

    net = init_net(net, init_type, init_gain, device)

    # Re-initialize conv_tail to 0 for global residual learning
    # This is crucial because init_net overwrites the initialization in SRNet.__init__
    if hasattr(net, 'conv_tail'):
        init.constant_(net.conv_tail.weight, 0)
        if net.conv_tail.bias is not None:
            init.constant_(net.conv_tail.bias, 0)
        print("Re-initialized SRNet.conv_tail to 0 for Global Residual Learning.")

    guidance_module = getattr(net, 'abund_guidance', None)
    selective_gate_out = getattr(guidance_module, 'selective_gate_out', None)
    if selective_gate_out is not None:
        init.constant_(selective_gate_out.weight, 0)
        if selective_gate_out.bias is not None:
            init.constant_(selective_gate_out.bias, guidance_module.selective_gate_init_bias)
        print(
            "Initialized selective post-guide gate with bias "
            f"{guidance_module.selective_gate_init_bias:.2f}."
        )

    return net


def define_UmNet(args:Config, device, init_type='kaiming', init_gain=0.02):
    from model.um_net import UnmixingNet
    net = UnmixingNet(
        numend=args.Network.n_end,
        n_colors=args.Dataset.n_colors,
        f_dim=args.Network.f_dim,
        feature_inputs=4,
        use_multiscale_fusion=getattr(args.Network, 'use_multiscale_um_fusion', False),
    )
    net = init_net(net, init_type, init_gain, device)
    return net

def define_Neck(args:Config, device, init_type='kaiming', init_gain=0.02, branch='sr'):
    from model.backbone.HyperSIGMA.necks import Fusion
    if branch not in ['sr', 'um']:
        raise ValueError(f"Unknown neck branch: {branch}")

    use_pre_guide = bool(
        branch == 'sr'
        and getattr(args.Network, 'use_um_guide', False)
        and getattr(args.Network, 'use_pre_um_guide', False)
    )
    net = Fusion(
        in_channels=args.Dataset.n_colors,
        embed_dim=args.Network.embed_dim,
        num_tokens=args.Network.num_tokens,
        fusion=args.Network.fusion,
        after_adapter=args.Network.after_adapter,
        only_last_feature=False,
        depth=args.Network.after_vit_depth,
        out_dim=args.Network.f_dim,
        use_pre_um_guide=use_pre_guide,
        abundance_channels=args.Network.n_end,
        spectral_channels=args.Dataset.n_colors,
        pre_guide_use_spat_film=use_pre_guide and getattr(args.Network, 'pre_guide_use_spat_film', True),
        pre_guide_use_spat_spade=use_pre_guide and getattr(args.Network, 'pre_guide_use_spat_spade', True),
        pre_guide_use_endmember_attn=use_pre_guide and getattr(args.Network, 'pre_guide_use_endmember_attn', False),
        pre_guide_use_gate=use_pre_guide and getattr(args.Network, 'pre_guide_use_gate', False),
        pre_guide_gate_init=getattr(args.Network, 'pre_guide_gate_init', 1.0),
        pre_endmember_res_scale_init=getattr(args.Network, 'pre_endmember_res_scale_init', 1.0),
        adapter_last_k=getattr(args.Network, 'neck_adapter_last_k', 1),
        use_weighted_last_fusion=getattr(args.Network, 'use_neck_weighted_last_fusion', False),
        weighted_last_k=getattr(args.Network, 'neck_weighted_last_k', 2),
        weighted_last_init_last_bias=getattr(args.Network, 'neck_weighted_last_init_last_bias', 2.0),
        use_last2_residual=getattr(args.Network, 'use_neck_last2_residual', False),
        last2_residual_init_scale=getattr(args.Network, 'neck_last2_residual_init_scale', 0.1),
        pre_guide_last_k=getattr(args.Network, 'pre_guide_last_k', 0),
        use_sspm=getattr(args.Network, 'use_sspm', False),
    )
    net = init_net(net, init_type, init_gain, device)
    return net

################### 网络定义

################# 工具

def get_scheduler(optimizer, opt:Config) -> List[Union[lr_scheduler._LRScheduler, lr_scheduler.ReduceLROnPlateau]]:
    # if opt.Training.lr_policy == 'lambda':
    #     def lambda_rule(epoch):
    #         lr_l = 1.0 - max(0, epoch + 1 + opt.epoch_count - opt.niter) / float(opt.niter_decay + 1)
    #         return lr_l
    #     scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    # elif opt.Training.lr_policy == 'step':
    #     scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.Training.lr_decay_iters, gamma=opt.Training.lr_decay_gamma)
    if opt.Training.lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=opt.Training.lr_decay_gamma, patience=opt.Training.lr_decay_patience, min_lr=1e-6)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented' , opt.Training.lr_policy)
    return scheduler

def init_weights(net:nn.Module, init_type, gain):
    def init_func(m:nn.Module):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            #print('classname',classname)
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=gain)
            elif init_type == 'mean_space':
                batchsize, channel, height, weight = list(m.weight.data.size())
                m.weight.data.fill_(1/(height*weight))
            elif init_type == 'mean_channel':
                batchsize, channel, height, weight = list(m.weight.data.size())
                m.weight.data.fill_(1/(channel))
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                #print('classname',classname)
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)

def init_net(net, init_type, init_gain, device):

    net.to(device)
    init_weights(net, init_type, gain=init_gain)
    return net

########################### 工具
