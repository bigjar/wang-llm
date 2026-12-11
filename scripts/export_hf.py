#!/usr/bin/env python3
"""Export a WangLLM `.pt` checkpoint to HuggingFace LlamaForCausalLM (`model.safetensors`)."""

from __future__ import annotations

import argparse

from wang_llm.eval.export_hf import export_checkpoint_to_hf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export WangLLM checkpoint to HuggingFace format.")
    parser.add_argument("--checkpoint", required=True, help="Input `.pt` checkpoint.")
    parser.add_argument("--output-dir", required=True, help="Destination HuggingFace directory.")
    parser.add_argument("--tokenizer", default=None, help="Optional tokenizer.json to copy along.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = export_checkpoint_to_hf(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
    )
    print(f"Exported HuggingFace Llama-compatible model to: {out_dir}")


if __name__ == "__main__":
    main()
