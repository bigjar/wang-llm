"""Raw corpus cleaning, deduplication, tokenization, and binary memmap sharding."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from wang_llm.tokenizer.train_bpe import iter_texts_from_paths
from wang_llm.tokenizer.wrapper import WangTokenizer


def clean_text(text: str) -> str:
    """Lightweight normalization that preserves code and Chinese/English punctuation."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def _write_tokens_bin(
    path: Path,
    token_ids: list[int],
    dtype: np.dtype,
    vocab_size: int,
    num_docs: int,
    eos_token_id: int,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(token_ids, dtype=dtype)
    arr.tofile(path)

    meta = {
        "path": str(path),
        "dtype": str(arr.dtype),
        "vocab_size": vocab_size,
        "num_tokens": int(arr.size),
        "num_docs": num_docs,
        "eos_token_id": eos_token_id,
    }
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def prepare_pretrain_data(
    input_paths: list[str | Path],
    tokenizer_path: str | Path,
    output_dir: str | Path,
    val_ratio: float = 0.02,
    min_chars: int = 10,
    deduplicate: bool = True,
    text_field: str = "text",
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Tokenize raw text/JSONL into zero-copy `train.bin` and `val.bin` memmap files.

    Splitting is performed at the document level to prevent train/val leakage.
    """
    tokenizer = WangTokenizer.from_file(tokenizer_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = np.dtype(np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32)
    rng = random.Random(seed)
    seen_hashes: set[bytes] = set()

    train_tokens: list[int] = []
    val_tokens: list[int] = []
    train_docs = 0
    val_docs = 0

    for raw_text in tqdm(
        iter_texts_from_paths(input_paths, text_field=text_field),
        desc="Tokenizing pretrain corpus",
    ):
        text = clean_text(raw_text)
        if len(text) < min_chars:
            continue

        if deduplicate:
            digest = hashlib.sha1(text.encode("utf-8")).digest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

        ids = tokenizer.encode(text, add_bos=False, add_eos=True)
        if not ids:
            continue

        is_val = val_ratio > 0.0 and rng.random() < val_ratio
        if is_val:
            val_tokens.extend(ids)
            val_docs += 1
        else:
            train_tokens.extend(ids)
            train_docs += 1

    # Ensure val split is non-empty when val_ratio > 0 and enough docs exist
    if val_ratio > 0.0 and val_docs == 0 and train_docs > 1:
        split_idx = max(1, int(len(train_tokens) * (1.0 - val_ratio)))
        val_tokens = train_tokens[split_idx:]
        train_tokens = train_tokens[:split_idx]
        val_docs = 1

    train_meta = _write_tokens_bin(
        output_dir / "train.bin",
        train_tokens,
        dtype=dtype,
        vocab_size=tokenizer.vocab_size,
        num_docs=train_docs,
        eos_token_id=tokenizer.eos_token_id,
    )
    results = {"train": train_meta}

    if val_tokens:
        val_meta = _write_tokens_bin(
            output_dir / "val.bin",
            val_tokens,
            dtype=dtype,
            vocab_size=tokenizer.vocab_size,
            num_docs=val_docs,
            eos_token_id=tokenizer.eos_token_id,
        )
        results["val"] = val_meta

    return results
