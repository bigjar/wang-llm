#!/usr/bin/env python3
"""Interactive CLI chat or OpenAI-compatible HTTP API server for WangLLM."""

from __future__ import annotations

import argparse

from wang_llm.inference.generator import GenerationConfig, TextGenerator
from wang_llm.inference.server import create_openai_app, run_cli_chat
from wang_llm.tokenizer.wrapper import WangTokenizer
from wang_llm.training.checkpoint import load_model_from_checkpoint
from wang_llm.training.distributed import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with or serve a trained WangLLM model.")
    parser.add_argument("--checkpoint", required=True, help="Path to `.pt` checkpoint.")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer.json or directory.")
    parser.add_argument("--mode", choices=["cli", "api"], default="cli")
    parser.add_argument("--raw", action="store_true", help="Use raw text completion instead of ChatML.")
    parser.add_argument("--system", default="You are a helpful AI assistant.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or resolve_device()
    model, model_cfg = load_model_from_checkpoint(args.checkpoint, device=device)
    tokenizer = WangTokenizer.from_file(args.tokenizer)
    generator = TextGenerator(model=model, tokenizer=tokenizer, device=device)

    if args.mode == "api":
        import uvicorn

        app = create_openai_app(generator=generator, model_name=model_cfg.name)
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        gen_cfg = GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        run_cli_chat(
            generator=generator,
            gen_cfg=gen_cfg,
            system_prompt=args.system,
            raw_completion=args.raw,
        )


if __name__ == "__main__":
    main()
