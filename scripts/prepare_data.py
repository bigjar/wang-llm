#!/usr/bin/env python3
"""Tokenize raw text/JSONL corpora into zero-copy binary memmap files (`train.bin` / `val.bin`)."""

from __future__ import annotations

import argparse
import json

from wang_llm.data.preprocess import prepare_pretrain_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare binary pretraining datasets for wang-llm.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input `.txt`/`.jsonl` files or directories.",
    )
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer.json or directory.")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory.")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="Document-level validation split.")
    parser.add_argument("--min-chars", type=int, default=10, help="Drop documents shorter than this.")
    parser.add_argument("--no-dedup", action="store_true", help="Disable exact SHA-1 deduplication.")
    parser.add_argument("--text-field", default="text", help="JSONL text field name.")
    parser.add_argument(
        "--shard-size-tokens",
        type=int,
        default=0,
        help="If > 0, stream into multiple shards of this many tokens + manifest.json (for 10B+ corpora).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = prepare_pretrain_data(
        input_paths=args.input,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        min_chars=args.min_chars,
        deduplicate=not args.no_dedup,
        text_field=args.text_field,
        seed=args.seed,
        shard_size_tokens=args.shard_size_tokens,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
