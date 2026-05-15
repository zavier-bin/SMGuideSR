import math
from typing import Iterable, Set

import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_lora_targets(targets) -> Set[str]:
    allowed = {"qkv", "proj", "fc1", "fc2"}
    aliases = {
        "all": allowed,
        "attn": {"qkv", "proj"},
        "mlp": {"fc1", "fc2"},
        "attn_mlp": allowed,
        "none": set(),
    }

    if targets is None:
        return set(allowed)

    if isinstance(targets, str):
        normalized = targets.strip().lower()
        if normalized in aliases:
            return set(aliases[normalized])
        items = [item.strip().lower() for item in normalized.replace("+", ",").split(",") if item.strip()]
    elif isinstance(targets, Iterable):
        items = [str(item).strip().lower() for item in targets if str(item).strip()]
    else:
        raise TypeError(f"Unsupported LoRA target spec type: {type(targets)!r}")

    resolved = set()
    for item in items:
        if item in aliases:
            resolved.update(aliases[item])
        elif item in allowed:
            resolved.add(item)
        else:
            raise ValueError(
                f"Unsupported LoRA target module '{item}'. "
                f"Allowed values: {sorted(allowed | set(aliases))}"
            )
    return resolved

class LoRALinear(nn.Linear):
    """
    LoRA implemented in a dense layer
    Attributes:
        rank: LoRA rank.
        alpha: LoRA scaling factor.
        dropout: Dropout probability for LoRA layers.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Actual LoRA parameters
        if rank > 0:
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            self.lora_dropout = nn.Dropout(p=dropout)
            self.init_lora_weights()

    def init_lora_weights(self):
        # Initialize A with Kaiming uniform, B with zeros
        # This ensures that at the beginning, the LoRA output is 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original linear forward
        result = super().forward(x)

        if self.rank > 0:
            # LoRA path: x @ A.T @ B.T * scaling
            # x: [batch, ..., in_features]
            # lora_A: [rank, in_features]
            # lora_B: [out_features, rank]

            lora_term = (self.lora_dropout(x) @ self.lora_A.T) @ self.lora_B.T
            result += lora_term * self.scaling

        return result
