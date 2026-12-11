"""Device selection, mixed precision, and DDP / FSDP distributed training helpers."""

from __future__ import annotations

import contextlib
import functools
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from wang_llm.model.transformer import TransformerBlock


def seed_everything(seed: int, rank: int = 0) -> None:
    """Seed Python, NumPy, and PyTorch deterministically per rank."""
    full_seed = seed + rank
    random.seed(full_seed)
    np.random.seed(full_seed)
    torch.manual_seed(full_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(full_seed)


def resolve_device(local_rank: int = 0) -> torch.device:
    """Automatically select CUDA -> Apple Silicon MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    """Resolve requested dtype string into a safe torch.dtype for the target device."""
    dtype_str = dtype_str.lower()
    if dtype_str == "fp32":
        return torch.float32
    if dtype_str == "bf16":
        return torch.bfloat16
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        # On MPS and CPU, fp32 is the most reliable default for small-scale development
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str!r}. Expected auto | bf16 | fp16 | fp32.")


@dataclass
class DistributedContext:
    """Runtime execution context shared across Trainer and utilities."""

    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    amp_dtype: torch.dtype
    is_distributed: bool

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    def autocast(self) -> contextlib.AbstractContextManager:
        if self.amp_dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def barrier(self) -> None:
        if self.is_distributed and dist.is_initialized():
            dist.barrier()

    def all_reduce_mean(self, value: float) -> float:
        if not self.is_distributed or not dist.is_initialized():
            return value
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return float((tensor / self.world_size).item())


def setup_distributed(dtype: str = "auto", device_override: str | None = None) -> DistributedContext:
    """Initialize single-device or `torchrun`-launched distributed execution."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1

    if device_override:
        device = torch.device(device_override)
    else:
        device = resolve_device(local_rank if is_distributed else 0)

    if is_distributed and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        if device.type == "cuda":
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)

    amp_dtype = resolve_amp_dtype(dtype, device)
    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        amp_dtype=amp_dtype,
        is_distributed=is_distributed,
    )


def wrap_model_distributed(
    model: nn.Module,
    dist_ctx: DistributedContext,
    strategy: str = "ddp",
) -> nn.Module:
    """Wrap model in DDP or FSDP when running across multiple processes."""
    model = model.to(dist_ctx.device)
    if not dist_ctx.is_distributed:
        return model

    strategy = strategy.lower()
    if strategy == "ddp":
        device_ids = [dist_ctx.local_rank] if dist_ctx.device.type == "cuda" else None
        return DDP(model, device_ids=device_ids, output_device=dist_ctx.local_rank if device_ids else None)

    if strategy == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        auto_wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={TransformerBlock},
        )
        return FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            device_id=dist_ctx.local_rank if dist_ctx.device.type == "cuda" else None,
        )

    raise ValueError(f"Unknown distributed_strategy: {strategy!r}. Expected 'ddp' or 'fsdp'.")


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DDP / FSDP / torch.compile wrappers to access the base module."""
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        if hasattr(model, "module"):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
    return model


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
