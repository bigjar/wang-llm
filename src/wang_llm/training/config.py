"""Training configuration dataclass loaded from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainConfig:
    """Unified configuration for Pre-training, SFT, DPO, and GRPO stages."""

    stage: str = "pretrain"  # pretrain | sft | dpo | grpo
    output_dir: str = "checkpoints/pretrain"
    init_from: str | None = None
    resume_from: str | None = None
    seed: int = 42

    # Data
    train_data: str = "data/processed/train.bin"
    val_data: str | None = "data/processed/val.bin"
    tokenizer_path: str | None = None
    seq_len: int = 512
    pack_sequences: bool = False
    isolate_documents: bool = False

    # Optimization (AdamW or Muon + Cosine or WSD)
    optimizer: str = "adamw"  # adamw | muon
    muon_lr: float | None = None
    muon_momentum: float = 0.95
    lr_scheduler: str = "cosine"  # cosine | wsd
    wsd_decay_steps: int | None = None
    wsd_decay_type: str = "1-sqrt"  # 1-sqrt | cosine

    max_steps: int = 1000
    batch_size: int = 8
    grad_accum_steps: int = 1
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # DPO specific
    dpo_beta: float = 0.1
    dpo_label_smoothing: float = 0.0

    # GRPO / RLVR specific
    grpo_group_size: int = 4
    grpo_clip_eps: float = 0.2
    grpo_kl_coef: float = 0.04
    grpo_max_new_tokens: int = 128
    grpo_temperature: float = 0.8
    grpo_top_p: float = 0.95
    grpo_verifier: str = "math"  # math | exact

    # Precision & Distributed
    dtype: str = "auto"  # auto | bf16 | fp16 | fp32
    compile: bool = False
    grad_checkpointing: bool = False
    distributed_strategy: str = "ddp"  # ddp | fsdp
    num_workers: int = 0

    # Logging & Checkpointing
    log_interval: int = 10
    eval_interval: int = 200
    eval_steps: int = 20
    save_interval: int = 500
    keep_last_n: int = 3
    log_backend: str = "console"  # console | tensorboard | wandb
    wandb_project: str = "wang-llm"
    run_name: str = "wang-llm-run"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        valid = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)
