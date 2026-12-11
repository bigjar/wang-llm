#!/usr/bin/env python3
"""Download a compact open-source Chinese + English corpus subset from HuggingFace."""

from __future__ import annotations

import argparse
import json

from wang_llm.data.download import download_bilingual_subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream compact bilingual (ZH + EN) pretrain/SFT/DPO subsets from HuggingFace."
    )
    parser.add_argument("--output-root", default="data", help="Root directory for downloaded data.")
    parser.add_argument("--zh-pretrain-mb", type=float, default=8.0, help="MiniMind ZH pretrain MB.")
    parser.add_argument("--en-pretrain-mb", type=float, default=4.0, help="TinyStories EN pretrain MB.")
    parser.add_argument("--sft-mb", type=float, default=4.0, help="MiniMind SFT chat subset MB.")
    parser.add_argument("--dpo-mb", type=float, default=1.0, help="MiniMind DPO subset MB.")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation split for SFT/DPO.")
    parser.add_argument(
        "--hf-endpoint",
        default=None,
        help="Optional HuggingFace mirror URL (e.g. https://hf-mirror.com).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = download_bilingual_subset(
        output_root=args.output_root,
        zh_pretrain_mb=args.zh_pretrain_mb,
        en_pretrain_mb=args.en_pretrain_mb,
        sft_mb=args.sft_mb,
        dpo_mb=args.dpo_mb,
        val_ratio=args.val_ratio,
        hf_endpoint=args.hf_endpoint,
        seed=args.seed,
    )
    print("\n=== Download Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
