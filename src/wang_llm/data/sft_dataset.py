"""Supervised Fine-Tuning (SFT) dataset with Assistant-only Loss Mask and doc-isolated packing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from wang_llm.tokenizer.wrapper import WangTokenizer


def normalize_sft_record(record: dict[str, Any]) -> list[dict[str, str]]:
    """Normalize common SFT JSONL schemas into standard ChatML `messages` list."""
    if "messages" in record and isinstance(record["messages"], list):
        return [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in record["messages"]
        ]
    if "conversations" in record and isinstance(record["conversations"], list):
        role_map = {"human": "user", "gpt": "assistant", "system": "system"}
        msgs: list[dict[str, str]] = []
        for m in record["conversations"]:
            raw_role = str(m.get("role") or m.get("from") or "user")
            content = str(m.get("content") if "content" in m else m.get("value", ""))
            msgs.append({"role": role_map.get(raw_role, raw_role), "content": content})
        return msgs
    if "instruction" in record and "output" in record:
        user_text = str(record["instruction"])
        inp = str(record.get("input", "")).strip()
        if inp:
            user_text = f"{user_text}\n\n{inp}"
        msgs = []
        if record.get("system"):
            msgs.append({"role": "system", "content": str(record["system"])})
        msgs.append({"role": "user", "content": user_text})
        msgs.append({"role": "assistant", "content": str(record["output"])})
        return msgs
    if "prompt" in record and "response" in record:
        return [
            {"role": "user", "content": str(record["prompt"])},
            {"role": "assistant", "content": str(record["response"])},
        ]
    raise ValueError(f"Unsupported SFT record schema: keys={list(record.keys())}")


class SFTDataset(Dataset):
    """Dataset of ChatML conversations with optional document-isolated sequence packing."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: WangTokenizer,
        seq_len: int = 512,
        pack_sequences: bool = False,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"SFT dataset file not found: {self.jsonl_path}")

        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.pack_sequences = pack_sequences
        self.samples: list[tuple[list[int], list[int], list[int] | None]] = []

        raw_samples: list[tuple[list[int], list[int]]] = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                messages = normalize_sft_record(json.loads(line))
                input_ids, labels = tokenizer.encode_chat_for_sft(messages, max_length=seq_len)
                if len(input_ids) >= 2 and any(t != -100 for t in labels[1:]):
                    raw_samples.append((input_ids, labels))

        if not raw_samples:
            raise ValueError(f"No valid supervised SFT samples found in {self.jsonl_path}.")

        if pack_sequences:
            self.samples = self._pack(raw_samples, seq_len)
        else:
            self.samples = [(ids, labs, None) for ids, labs in raw_samples]

    @staticmethod
    def _pack(
        samples: list[tuple[list[int], list[int]]],
        seq_len: int,
    ) -> list[tuple[list[int], list[int], list[int] | None]]:
        """Greedily pack short conversations up to `seq_len` while tracking `doc_ids`."""
        packed: list[tuple[list[int], list[int], list[int] | None]] = []
        cur_ids: list[int] = []
        cur_labels: list[int] = []
        cur_doc_ids: list[int] = []
        doc_counter = 0

        for ids, labs in samples:
            if len(cur_ids) + len(ids) > seq_len and cur_ids:
                packed.append((cur_ids, cur_labels, cur_doc_ids))
                cur_ids, cur_labels, cur_doc_ids = [], [], []
                doc_counter = 0
            cur_ids.extend(ids)
            cur_labels.extend(labs)
            cur_doc_ids.extend([doc_counter] * len(ids))
            doc_counter += 1

        if cur_ids:
            packed.append((cur_ids, cur_labels, cur_doc_ids))
        return packed

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        input_ids, labels, doc_ids = self.samples[idx]
        item: dict[str, list[int]] = {"input_ids": input_ids, "labels": labels}
        if doc_ids is not None:
            item["doc_ids"] = doc_ids
        return item


class SFTCollator:
    """Dynamic right-padding collator for SFT batches (preserves `doc_ids` when packed)."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        if self.pad_to_multiple_of:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        has_doc_ids = any("doc_ids" in item for item in batch)
        doc_ids = torch.full((bsz, max_len), -1, dtype=torch.long) if has_doc_ids else None

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            if doc_ids is not None:
                d_ids = item.get("doc_ids") or ([0] * seq_len)
                doc_ids[i, :seq_len] = torch.tensor(d_ids, dtype=torch.long)

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
        if doc_ids is not None:
            out["doc_ids"] = doc_ids
        return out
