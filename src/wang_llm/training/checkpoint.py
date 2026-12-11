"""Atomic checkpoint saving, rotation, and loading (full resume or weights-only init)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from wang_llm.model.config import ModelConfig
from wang_llm.model.transformer import WangLLMForCausalLM
from wang_llm.training.distributed import unwrap_model


def _extract_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract clean CPU state_dict from raw, DDP, torch.compile, or FSDP model."""
    try:
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        if isinstance(model, FSDP):
            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
                return model.state_dict()
    except ImportError:
        pass

    base = unwrap_model(model)
    return {k: v.detach().cpu() for k, v in base.state_dict().items()}


def save_checkpoint(
    output_dir: str | Path,
    step: int,
    model: nn.Module,
    model_config: ModelConfig,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    best_val_loss: float | None = None,
    keep_last_n: int = 3,
    is_best: bool = False,
    is_main_process: bool = True,
) -> Path | None:
    """Save checkpoint atomically, update `latest.pt`, and rotate old checkpoints."""
    state_dict = _extract_state_dict(model)
    if not is_main_process:
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "step": step,
        "model_config": model_config.to_dict(),
        "model_state_dict": state_dict,
        "best_val_loss": best_val_loss,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = scheduler.state_dict()

    step_path = output_dir / f"step_{step:07d}.pt"
    tmp_path = output_dir / f".step_{step:07d}.pt.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(step_path)

    # Atomically refresh latest.pt
    latest_tmp = output_dir / ".latest.pt.tmp"
    shutil.copy2(step_path, latest_tmp)
    latest_tmp.replace(output_dir / "latest.pt")

    if is_best:
        best_tmp = output_dir / ".best.pt.tmp"
        shutil.copy2(step_path, best_tmp)
        best_tmp.replace(output_dir / "best.pt")

    # Rotate older step checkpoints
    if keep_last_n > 0:
        existing = sorted(output_dir.glob("step_*.pt"))
        for stale in existing[:-keep_last_n]:
            stale.unlink(missing_ok=True)

    return step_path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
    weights_only_init: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint into `model` (and optionally optimizer/scheduler)."""
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    base = unwrap_model(model)
    base.load_state_dict(ckpt["model_state_dict"], strict=True)

    if not weights_only_init:
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    return ckpt


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[WangLLMForCausalLM, ModelConfig]:
    """Instantiate `WangLLMForCausalLM` directly from a saved checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = ModelConfig.from_dict(ckpt["model_config"])
    model = WangLLMForCausalLM(model_config)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if dtype is not None:
        model = model.to(dtype=dtype)
    model = model.to(device)
    model.eval()
    return model, model_config
