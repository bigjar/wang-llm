"""Parameter-grouped AdamW optimizer and Cosine Warmup learning rate scheduler."""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch
from torch import nn


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    device_type: str = "cpu",
) -> torch.optim.AdamW:
    """Create AdamW with weight decay applied only to 2D+ weight tensors."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    kwargs: dict[str, Any] = {
        "lr": learning_rate,
        "betas": (beta1, beta2),
        "eps": 1e-8,
    }
    if device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        kwargs["fused"] = True

    return torch.optim.AdamW(param_groups, **kwargs)


class CosineWarmupScheduler:
    """Linear warmup followed by cosine decay down to `min_lr`."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
    ) -> None:
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = max(0, warmup_steps)
        self.max_steps = max(1, max_steps)
        self.current_step = 0

    def get_lr(self, step: int | None = None) -> float:
        s = self.current_step if step is None else step
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.max_lr * float(s + 1) / float(self.warmup_steps)
        if s >= self.max_steps:
            return self.min_lr
        decay_steps = max(1, self.max_steps - self.warmup_steps)
        progress = float(s - self.warmup_steps) / float(decay_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + coeff * (self.max_lr - self.min_lr)

    def step(self) -> float:
        lr = self.get_lr(self.current_step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.current_step += 1
        return lr

    def state_dict(self) -> dict[str, Any]:
        return {"current_step": self.current_step}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.current_step = int(state_dict.get("current_step", 0))
