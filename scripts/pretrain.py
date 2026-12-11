#!/usr/bin/env python3
"""Pre-train a WangLLM causal language model from scratch (single device, DDP, or FSDP)."""

from __future__ import annotations

import argparse
from pathlib import Path

from wang_llm.data.pretrain_dataset import ShardedMemmapDataset
from wang_llm.model.config import ModelConfig
from wang_llm.model.transformer import WangLLMForCausalLM
from wang_llm.training.config import TrainConfig
from wang_llm.training.distributed import cleanup_distributed, seed_everything, setup_distributed
from wang_llm.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-train WangLLM from scratch.")
    parser.add_argument("--model-config", default="configs/model/nano.yaml")
    parser.add_argument("--train-config", default="configs/train/pretrain.yaml")
    parser.add_argument("--train-data", default=None)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default=None)
    parser.add_argument("--lr-scheduler", choices=["cosine", "wsd"], default=None)
    parser.add_argument("--isolate-documents", action="store_true", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--device", default=None, help="Override device (cpu | mps | cuda:0).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg = ModelConfig.from_yaml(args.model_config)
    train_cfg = TrainConfig.from_yaml(args.train_config)
    train_cfg.stage = "pretrain"

    if args.train_data is not None:
        train_cfg.train_data = args.train_data
    if args.val_data is not None:
        train_cfg.val_data = args.val_data
    if args.output_dir is not None:
        train_cfg.output_dir = args.output_dir
    if args.resume_from is not None:
        train_cfg.resume_from = args.resume_from
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.seq_len is not None:
        train_cfg.seq_len = args.seq_len
    if args.lr is not None:
        train_cfg.learning_rate = args.lr
    if args.optimizer is not None:
        train_cfg.optimizer = args.optimizer
    if args.lr_scheduler is not None:
        train_cfg.lr_scheduler = args.lr_scheduler
    if args.isolate_documents:
        train_cfg.isolate_documents = True
    if args.dtype is not None:
        train_cfg.dtype = args.dtype

    dist_ctx = setup_distributed(dtype=train_cfg.dtype, device_override=args.device)
    try:
        seed_everything(train_cfg.seed, rank=dist_ctx.rank)
        train_ds = ShardedMemmapDataset(
            train_cfg.train_data,
            seq_len=train_cfg.seq_len,
            isolate_documents=train_cfg.isolate_documents,
        )
        val_ds = (
            ShardedMemmapDataset(
                train_cfg.val_data,
                seq_len=train_cfg.seq_len,
                isolate_documents=train_cfg.isolate_documents,
            )
            if train_cfg.val_data and Path(train_cfg.val_data).exists()
            else None
        )
        model = WangLLMForCausalLM(model_cfg)
        trainer = Trainer(
            model=model,
            model_config=model_cfg,
            train_config=train_cfg,
            train_dataset=train_ds,
            val_dataset=val_ds,
            dist_ctx=dist_ctx,
        )
        trainer.train()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
