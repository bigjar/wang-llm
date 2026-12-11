"""Tokenizer wrapper with ChatML template and exact SFT loss masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
PAD_TOKEN = "<|pad|>"
IM_START_TOKEN = "<|im_start|>"
IM_END_TOKEN = "<|im_end|>"
THINK_START_TOKEN = "<|think|>"
THINK_END_TOKEN = "</|think|>"

SPECIAL_TOKENS: list[str] = [
    BOS_TOKEN,        # id 0
    EOS_TOKEN,        # id 1
    PAD_TOKEN,        # id 2
    IM_START_TOKEN,   # id 3
    IM_END_TOKEN,     # id 4
    THINK_START_TOKEN,  # id 5
    THINK_END_TOKEN,    # id 6
]


class WangTokenizer:
    """Thin, fast wrapper around HuggingFace `tokenizers.Tokenizer` with ChatML support."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_file(cls, path: str | Path) -> WangTokenizer:
        path = Path(path)
        if path.is_dir():
            path = path / "tokenizer.json"
        return cls(Tokenizer.from_file(str(path)))

    def save(self, output_dir: str | Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        tok_path = output_dir / "tokenizer.json"
        self._tokenizer.save(str(tok_path))
        meta = {
            "vocab_size": self.vocab_size,
            "bos_token": BOS_TOKEN,
            "bos_token_id": self.bos_token_id,
            "eos_token": EOS_TOKEN,
            "eos_token_id": self.eos_token_id,
            "pad_token": PAD_TOKEN,
            "pad_token_id": self.pad_token_id,
            "im_start_token": IM_START_TOKEN,
            "im_start_token_id": self.im_start_token_id,
            "im_end_token": IM_END_TOKEN,
            "im_end_token_id": self.im_end_token_id,
        }
        with open(output_dir / "tokenizer_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        return tok_path

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> int:
        tid = self._tokenizer.token_to_id(token)
        if tid is None:
            raise KeyError(f"Special token {token!r} not found in tokenizer vocabulary.")
        return tid

    @property
    def bos_token_id(self) -> int:
        return self.token_to_id(BOS_TOKEN)

    @property
    def eos_token_id(self) -> int:
        return self.token_to_id(EOS_TOKEN)

    @property
    def pad_token_id(self) -> int:
        return self.token_to_id(PAD_TOKEN)

    @property
    def im_start_token_id(self) -> int:
        return self.token_to_id(IM_START_TOKEN)

    @property
    def im_end_token_id(self) -> int:
        return self.token_to_id(IM_END_TOKEN)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        add_generation_prompt: bool = False,
    ) -> str:
        """Render a conversation into ChatML format."""
        parts: list[str] = []
        for msg in messages:
            role = msg["role"].strip()
            content = msg["content"]
            parts.append(f"{IM_START_TOKEN}{role}\n{content}{IM_END_TOKEN}\n")
        if add_generation_prompt:
            parts.append(f"{IM_START_TOKEN}assistant\n")
        return "".join(parts)

    def encode_chat_for_sft(
        self,
        messages: list[dict[str, Any]],
        max_length: int | None = None,
    ) -> tuple[list[int], list[int]]:
        """Encode multi-turn chat into `(input_ids, labels)` with exact Assistant-only mask.

        Only tokens belonging to `assistant` content (plus its closing `<|im_end|>\n`)
        retain their token IDs in `labels`; all system/user/role-header tokens are `-100`.
        """
        input_ids: list[int] = []
        labels: list[int] = []

        for msg in messages:
            role = msg["role"].strip()
            content = msg["content"]
            header_ids = self.encode(f"{IM_START_TOKEN}{role}\n")
            body_ids = self.encode(f"{content}{IM_END_TOKEN}\n")

            input_ids.extend(header_ids)
            labels.extend([-100] * len(header_ids))

            input_ids.extend(body_ids)
            if role == "assistant":
                labels.extend(body_ids)
            else:
                labels.extend([-100] * len(body_ids))

        if max_length is not None and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]

        return input_ids, labels
