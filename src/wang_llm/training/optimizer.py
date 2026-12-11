"""Optimizers (AdamW, hybrid Muon+AdamW) and LR Schedulers (Cosine Warmup, WSD)."""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch
from torch import nn


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Compute approximate orthogonal matrix polar factor via 5-step Newton-Schulz iteration.

    Uses the optimal quintic coefficients from Keller Jordan's Muon optimizer.
    Runs in bf16 on CUDA for throughput and fp32 on CPU/MPS for numerical safety.
    """
    if g.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D tensor, got shape {tuple(g.shape)}.")

    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if g.device.type == "cuda" else torch.float32
    x = g.to(dtype=work_dtype)

    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon + AdamW optimizer (Keller Jordan / Kimi K2 Moonlight recipe).

    - Hidden 2D linear weight matrices use **Muon** (Nesterov momentum + Newton-Schulz
      orthogonalization + RMS-matched `0.2 * sqrt(max(rows, cols))` scaling + decoupled WD).
    - Embeddings, `lm_head`, and 1D normalization/bias parameters use **AdamW**.

    Implements the standard `torch.optim.Optimizer` interface so `GradScaler`,
    schedulers, and checkpoint save/load work seamlessly.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        lr: float = 1e-3,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        defaults = {
            "lr": lr,
            "use_muon": False,
            "momentum": muon_momentum,
            "ns_steps": muon_ns_steps,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(param_groups, defaults)
        for group in self.param_groups:
            group.setdefault("initial_lr", group["lr"])

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            use_muon = bool(group.get("use_muon", False))

            if use_muon:
                momentum = group["momentum"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    # Nesterov lookahead before orthogonalization
                    update = zeropower_via_newtonschulz5(
                        g + momentum * buf,
                        steps=ns_steps,
                    )
                    # Moonlight RMS-matched scale so Muon LR aligns cleanly with AdamW
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step_t = state["step"]

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)

        return loss


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    device_type: str = "cpu",
    optimizer_type: str = "adamw",
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
) -> torch.optim.Optimizer:
    """Create parameter-grouped AdamW or hybrid MuonAdamW optimizer."""
    optimizer_type = optimizer_type.lower()

    if optimizer_type == "muon":
        muon_params: list[nn.Parameter] = []
        adam_decay_params: list[nn.Parameter] = []
        adam_no_decay_params: list[nn.Parameter] = []
        seen: set[int] = set()

        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            is_emb_or_head = (
                "tok_embeddings" in name or "lm_head" in name or "engram.tables" in name
            )
            if param.ndim == 2 and not is_emb_or_head:
                muon_params.append(param)
            elif param.ndim >= 2:
                adam_decay_params.append(param)
            else:
                adam_no_decay_params.append(param)

        eff_muon_lr = muon_lr if muon_lr is not None else learning_rate
        groups: list[dict[str, Any]] = []
        if muon_params:
            groups.append(
                {
                    "params": muon_params,
                    "lr": eff_muon_lr,
                    "initial_lr": eff_muon_lr,
                    "weight_decay": weight_decay,
                    "use_muon": True,
                    "momentum": muon_momentum,
                }
            )
        if adam_decay_params:
            groups.append(
                {
                    "params": adam_decay_params,
                    "lr": learning_rate,
                    "initial_lr": learning_rate,
                    "weight_decay": weight_decay,
                    "use_muon": False,
                }
            )
        if adam_no_decay_params:
            groups.append(
                {
                    "params": adam_no_decay_params,
                    "lr": learning_rate,
                    "initial_lr": learning_rate,
                    "weight_decay": 0.0,
                    "use_muon": False,
                }
            )
        return MuonAdamW(
            groups,
            lr=learning_rate,
            muon_momentum=muon_momentum,
            betas=(beta1, beta2),
            weight_decay=weight_decay,
        )

    if optimizer_type != "adamw":
        raise ValueError(f"Unsupported optimizer_type: {optimizer_type!r}. Expected 'adamw' or 'muon'.")

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen = set()

    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay, "initial_lr": learning_rate},
        {"params": no_decay_params, "weight_decay": 0.0, "initial_lr": learning_rate},
    ]

    kwargs: dict[str, Any] = {
        "lr": learning_rate,
        "betas": (beta1, beta2),
        "eps": 1e-8,
    }
    if device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        kwargs["fused"] = True

    return torch.optim.AdamW(param_groups, **kwargs)


class _BaseScheduler:
    """Base step-level LR scheduler supporting per-group `initial_lr` scaling."""

    def __init__(self, optimizer: torch.optim.Optimizer, max_lr: float, min_lr: float) -> None:
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.min_ratio = min_lr / max_lr if max_lr > 0 else 0.0
        self.current_step = 0
        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])

    def get_multiplier(self, step: int | None = None) -> float:
        raise NotImplementedError

    def get_lr(self, step: int | None = None) -> float:
        return self.max_lr * self.get_multiplier(step)

    def step(self) -> float:
        mult = self.get_multiplier(self.current_step)
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * mult
        self.current_step += 1
        return self.max_lr * mult

    def state_dict(self) -> dict[str, Any]:
        return {"current_step": self.current_step}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.current_step = int(state_dict.get("current_step", 0))


class CosineWarmupScheduler(_BaseScheduler):
    """Linear warmup followed by cosine decay down to `min_lr`."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
    ) -> None:
        super().__init__(optimizer, max_lr=max_lr, min_lr=min_lr)
        self.warmup_steps = max(0, warmup_steps)
        self.max_steps = max(1, max_steps)

    def get_multiplier(self, step: int | None = None) -> float:
        s = self.current_step if step is None else step
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps)
        if s >= self.max_steps:
            return self.min_ratio
        decay_steps = max(1, self.max_steps - self.warmup_steps)
        progress = float(s - self.warmup_steps) / float(decay_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_ratio + coeff * (1.0 - self.min_ratio)


class WSDScheduler(_BaseScheduler):
    """Warmup-Stable-Decay (WSD) scheduler (MiniCPM / DeepSeek / Qwen3 continual pretraining).

    Phases:
      1. Warmup: linear ramp `0 -> 1.0` over `warmup_steps`.
      2. Stable: constant `1.0` plateau so pretraining can be extended indefinitely.
      3. Decay (Annealing): smooth 1-sqrt (or cosine) decay `1.0 -> min_lr/max_lr` over
         the final `decay_steps`.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
        decay_steps: int | None = None,
        decay_type: str = "1-sqrt",
    ) -> None:
        super().__init__(optimizer, max_lr=max_lr, min_lr=min_lr)
        self.warmup_steps = max(0, warmup_steps)
        self.max_steps = max(1, max_steps)
        default_decay = max(1, int(0.15 * self.max_steps))
        self.decay_steps = min(
            max(0, self.max_steps - self.warmup_steps),
            decay_steps if decay_steps is not None else default_decay,
        )
        self.decay_start = self.max_steps - self.decay_steps
        self.decay_type = decay_type

    def get_multiplier(self, step: int | None = None) -> float:
        s = self.current_step if step is None else step
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps)
        if s < self.decay_start or self.decay_steps == 0:
            return 1.0
        if s >= self.max_steps:
            return self.min_ratio
        progress = float(s - self.decay_start) / float(self.decay_steps)
        if self.decay_type == "cosine":
            coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            # 1 - sqrt(progress) annealing curve (Hägele et al., 2024)
            coeff = 1.0 - math.sqrt(progress)
        return self.min_ratio + coeff * (1.0 - self.min_ratio)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
    wsd_decay_steps: int | None = None,
    wsd_decay_type: str = "1-sqrt",
) -> _BaseScheduler:
    """Factory for `cosine` and `wsd` learning rate schedulers."""
    scheduler_type = scheduler_type.lower()
    if scheduler_type == "cosine":
        return CosineWarmupScheduler(
            optimizer,
            max_lr=max_lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
        )
    if scheduler_type == "wsd":
        return WSDScheduler(
            optimizer,
            max_lr=max_lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            decay_steps=wsd_decay_steps,
            decay_type=wsd_decay_type,
        )
    raise ValueError(f"Unsupported lr_scheduler: {scheduler_type!r}. Expected 'cosine' or 'wsd'.")
