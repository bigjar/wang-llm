#!/usr/bin/env python3
"""Train a Byte-level BPE tokenizer from `.txt` or `.jsonl` corpora."""

from __future__ import annotations

import argparse

from wang_llm.tokenizer.train_bpe import train_bpe_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Byte-level BPE tokenizer for wang-llm.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more input `.txt`/`.jsonl` files or directories.",
    )
    parser.add_argument("--output-dir", default="data/tokenizer", help="Directory to save tokenizer.")
    parser.add_argument("--vocab-size", type=int, default=16384, help="Target vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum token frequency.")
    parser.add_argument("--text-field", default="text", help="JSONL field containing text.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tok = train_bpe_tokenizer(
        input_paths=args.input,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        text_field=args.text_field,
    )
    print(f"Saved tokenizer to {args.output_dir}/tokenizer.json (vocab_size={tok.vocab_size})")


if __name__ == "__main__":
    main()
