#!/usr/bin/env python3
"""Evaluate validation Perplexity (PPL) on a tokenized `.bin` dataset."""

from __future__ import annotations

import argparse
import json

from wang_llm.eval.perplexity import evaluate_perplexity
from wang_llm.training.checkpoint import load_model_from_checkpoint
from wang_llm.training.distributed import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate WangLLM perplexity.")
    parser.add_argument("--checkpoint", required=True, help="Path to `.pt` checkpoint.")
    parser.add_argument("--data", required=True, help="Path to `.bin` memmap evaluation file.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or resolve_device()
    model, _ = load_model_from_checkpoint(args.checkpoint, device=device)
    metrics = evaluate_perplexity(
        model=model,
        bin_path=args.data,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        device=device,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
