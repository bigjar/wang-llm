"""Byte-level BPE tokenizer training from raw text or JSONL corpora."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from wang_llm.tokenizer.wrapper import SPECIAL_TOKENS, WangTokenizer


def iter_texts_from_paths(
    input_paths: list[str | Path],
    text_field: str = "text",
) -> Iterator[str]:
    """Yield text documents lazily from `.txt`, `.jsonl`, or directories."""
    files: list[Path] = []
    for p in input_paths:
        path = Path(p)
        if path.is_dir():
            files.extend(sorted(path.glob("*.txt")))
            files.extend(sorted(path.glob("*.jsonl")))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")

    for file_path in files:
        if file_path.suffix == ".jsonl":
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    text = record.get(text_field)
                    if isinstance(text, str) and text.strip():
                        yield text
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    text = line.strip()
                    if text:
                        yield text


def train_bpe_tokenizer(
    input_paths: list[str | Path],
    output_dir: str | Path,
    vocab_size: int = 16384,
    min_frequency: int = 2,
    text_field: str = "text",
) -> WangTokenizer:
    """Train a Byte-level BPE tokenizer supporting Chinese/English/Code without OOVs."""
    tokenizer = Tokenizer(models.BPE(byte_fallback=False))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(
        iter_texts_from_paths(input_paths, text_field=text_field),
        trainer=trainer,
    )

    wrapper = WangTokenizer(tokenizer)
    wrapper.save(output_dir)
    return wrapper
