"""Unified console, JSONL, TensorBoard, and Weights & Biases experiment logger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TrainingLogger:
    """Rank-0 metrics logger supporting console, JSONL, TensorBoard, and W&B."""

    def __init__(
        self,
        output_dir: str | Path,
        backend: str = "console",
        is_main_process: bool = True,
        project: str = "wang-llm",
        run_name: str = "run",
        config: dict[str, Any] | None = None,
    ) -> None:
        self.is_main_process = is_main_process
        self.backend = backend.lower()
        self.output_dir = Path(output_dir)
        self._tb_writer = None
        self._wandb = None
        self._jsonl_path: Path | None = None

        if not self.is_main_process:
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._jsonl_path = self.output_dir / "metrics.jsonl"

        if self.backend == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(self.output_dir / "tb"))
            except ImportError:
                print("[warn] tensorboard not installed; falling back to console + metrics.jsonl")
        elif self.backend == "wandb":
            try:
                import wandb

                wandb.init(project=project, name=run_name, config=config)
                self._wandb = wandb
            except ImportError:
                print("[warn] wandb not installed; falling back to console + metrics.jsonl")

    def log(self, step: int, metrics: dict[str, float], prefix: str = "") -> None:
        if not self.is_main_process:
            return

        record = {"step": step, **metrics}
        if self._jsonl_path is not None:
            with open(self._jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        parts = [f"step {step:6d}"]
        for k, v in metrics.items():
            if "lr" in k:
                parts.append(f"{k}={v:.2e}")
            elif "tok/s" in k or "ms" in k:
                parts.append(f"{k}={v:.1f}")
            else:
                parts.append(f"{k}={v:.4f}")
        tag = f"[{prefix}] " if prefix else ""
        print(f"{tag}" + " | ".join(parts), flush=True)

        if self._tb_writer is not None:
            for k, v in metrics.items():
                self._tb_writer.add_scalar(k, v, step)

        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def info(self, msg: str) -> None:
        if self.is_main_process:
            print(msg, flush=True)

    def close(self) -> None:
        if not self.is_main_process:
            return
        if self._tb_writer is not None:
            self._tb_writer.close()
        if self._wandb is not None:
            self._wandb.finish()
