"""Direct Preference Optimization (DPO) dataset and collator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from wang_llm.tokenizer.wrapper import WangTokenizer


def _build_pair_messages(
    record: dict[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Convert a DPO JSONL record into (chosen_messages, rejected_messages)."""
    chosen_val = record["chosen"]
    rejected_val = record["rejected"]

    if "prompt" in record and record["prompt"] is not None:
        prompt = record["prompt"]
        if isinstance(prompt, str):
            prefix = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, list):
            prefix = [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]
        else:
            raise TypeError(f"Unsupported DPO prompt type: {type(prompt)}")
    else:
        prefix = []

    chosen_msgs = (
        [{"role": str(m["role"]), "content": str(m["content"])} for m in chosen_val]
        if isinstance(chosen_val, list)
        else prefix + [{"role": "assistant", "content": str(chosen_val)}]
    )
    rejected_msgs = (
        [{"role": str(m["role"]), "content": str(m["content"])} for m in rejected_val]
        if isinstance(rejected_val, list)
        else prefix + [{"role": "assistant", "content": str(rejected_val)}]
    )
    return chosen_msgs, rejected_msgs


class DPODataset(Dataset):
    """Dataset yielding tokenized `(chosen, rejected)` preference pairs with masked prompt labels."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: WangTokenizer,
        seq_len: int = 512,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"DPO dataset file not found: {self.jsonl_path}")

        self.samples: list[dict[str, list[int]]] = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chosen_msgs, rejected_msgs = _build_pair_messages(json.loads(line))
                c_ids, c_labels = tokenizer.encode_chat_for_sft(chosen_msgs, max_length=seq_len)
                r_ids, r_labels = tokenizer.encode_chat_for_sft(rejected_msgs, max_length=seq_len)
                if (
                    len(c_ids) >= 2
                    and len(r_ids) >= 2
                    and any(t != -100 for t in c_labels[1:])
                    and any(t != -100 for t in r_labels[1:])
                ):
                    self.samples.append(
                        {
                            "chosen_input_ids": c_ids,
                            "chosen_labels": c_labels,
                            "rejected_input_ids": r_ids,
                            "rejected_labels": r_labels,
                        }
                    )

        if not self.samples:
            raise ValueError(f"No valid DPO preference pairs found in {self.jsonl_path}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class DPOCollator:
    """Dynamic padding collator for DPO preference pairs."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def _pad_side(
        self,
        ids_list: list[list[int]],
        labels_list: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(x) for x in ids_list)
        bsz = len(ids_list)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, (ids, labs) in enumerate(zip(ids_list, labels_list)):
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            labels[i, :n] = torch.tensor(labs, dtype=torch.long)
            attention_mask[i, :n] = 1
        return input_ids, labels, attention_mask

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        c_ids, c_labels, c_mask = self._pad_side(
            [b["chosen_input_ids"] for b in batch],
            [b["chosen_labels"] for b in batch],
        )
        r_ids, r_labels, r_mask = self._pad_side(
            [b["rejected_input_ids"] for b in batch],
            [b["rejected_labels"] for b in batch],
        )
        return {
            "chosen_input_ids": c_ids,
            "chosen_labels": c_labels,
            "chosen_attention_mask": c_mask,
            "rejected_input_ids": r_ids,
            "rejected_labels": r_labels,
            "rejected_attention_mask": r_mask,
        }
