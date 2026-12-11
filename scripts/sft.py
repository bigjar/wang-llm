#!/usr/bin/env python3
"""Supervised Fine-Tuning (SFT) on ChatML conversation datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wang_llm.data.sft_dataset import SFTCollator, SFTDataset
from wang_llm.model.config import ModelConfig
from wang_llm.model.transformer import WangLLMForCausalLM
from wang_llm.tokenizer.wrapper import WangTokenizer
from wang_llm.training.config import TrainConfig
from wang_llm.training.distributed import cleanup_distributed, seed_everything, setup_distributed
from wang_llm.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SFT on a pretrained WangLLM checkpoint.")
    parser.add_argument("--train-config", default="configs/train/sft.yaml")
    parser.add_argument("--model-config", default=None, help="Optional; inferred from init-from ckpt.")
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--train-data", default=None)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _resolve_model_config(args: argparse.Namespace, train_cfg: TrainConfig) -> ModelConfig:
    if args.model_config:
        return ModelConfig.from_yaml(args.model_config)
    ckpt_path = train_cfg.resume_from or train_cfg.init_from
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return ModelConfig.from_dict(ckpt["model_config"])
    raise ValueError("Provide either `--model-config` or a valid `--init-from` checkpoint.")


def main() -> None:
    args = parse_args()
    train_cfg = TrainConfig.from_yaml(args.train_config)
    train_cfg.stage = "sft"

    if args.init_from is not None:
        train_cfg.init_from = args.init_from
    if args.resume_from is not None:
        train_cfg.resume_from = args.resume_from
    if args.tokenizer is not None:
        train_cfg.tokenizer_path = args.tokenizer
    if args.train_data is not None:
        train_cfg.train_data = args.train_data
    if args.val_data is not None:
        train_cfg.val_data = args.val_data
    if args.output_dir is not None:
        train_cfg.output_dir = args.output_dir
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.seq_len is not None:
        train_cfg.seq_len = args.seq_len
    if args.lr is not None:
        train_cfg.learning_rate = args.lr
    if args.dtype is not None:
        train_cfg.dtype = args.dtype

    assert train_cfg.tokenizer_path, "tokenizer_path must be specified in config or --tokenizer"
    model_cfg = _resolve_model_config(args, train_cfg)
    tokenizer = WangTokenizer.from_file(train_cfg.tokenizer_path)

    dist_ctx = setup_distributed(dtype=train_cfg.dtype, device_override=args.device)
    try:
        seed_everything(train_cfg.seed, rank=dist_ctx.rank)
        train_ds = SFTDataset(
            train_cfg.train_data,
            tokenizer=tokenizer,
            seq_len=train_cfg.seq_len,
            pack_sequences=train_cfg.pack_sequences,
        )
        val_ds = (
            SFTDataset(
                train_cfg.val_data,
                tokenizer=tokenizer,
                seq_len=train_cfg.seq_len,
                pack_sequences=False,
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
            collate_fn=SFTCollator(pad_token_id=tokenizer.pad_token_id),
        )
        trainer.train()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
