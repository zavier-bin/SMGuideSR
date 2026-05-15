from .HyperSIGMA.model import HyperSIGMABackbone
from typing import Optional
from model import Config
def get_backbone(img_size=32, args: Config=None) -> Optional[HyperSIGMABackbone]:
    if args.Network.backbone_title == 'HyperSIGMA':
        return HyperSIGMABackbone(
            in_chans=args.Dataset.n_colors,
            patch_size=args.Network.patch_size,
            model_size=args.Network.backbone_size,
            embed_dim=args.Network.embed_dim,
            num_tokens=getattr(args.Network, 'num_tokens', 100),
            use_layer_adapter=getattr(args.Network, 'use_layer_adapter', False),
            use_lora=getattr(args.Network, 'use_lora', False),
            lora_rank=getattr(args.Network, 'lora_rank', 4),
            lora_alpha=getattr(args.Network, 'lora_alpha', 8.0),
            lora_dropout=getattr(args.Network, 'lora_dropout', 0.0),
            lora_target_modules=getattr(args.Network, 'lora_target_modules', None),
            tune_layer=getattr(args.Network, 'tune_layer', None),
            lora_tune_layer=getattr(args.Network, 'lora_tune_layer', None),
            layer_adapter_tune_layer=getattr(args.Network, 'layer_adapter_tune_layer', None),
            bridge_tune_layer=getattr(args.Network, 'bridge_tune_layer', None),
            use_meta_adapter=args.Network.use_meta_adapter,
            n_end=args.Network.n_end,
            use_bridge_adapter=args.Network.use_bridge_adapter,
            bridge_alpha_spat=getattr(args.Network, 'bridge_alpha_spat', 1.0),
            bridge_alpha_spec=getattr(args.Network, 'bridge_alpha_spec', 0.0),
            bridge_init_scale_spat=getattr(args.Network, 'bridge_init_scale_spat', 0.1),
            bridge_init_scale_spec=getattr(args.Network, 'bridge_init_scale_spec', 0.02),
        )
    else:
        raise ValueError(f"Backbone model '{args.Network.backbone_title}' is not supported.")
