"""Perplexity (PPL) evaluation on tokenized memmap datasets."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from wang_llm.data.pretrain_dataset import MemmapPretrainDataset
from wang_llm.model.transformer import WangLLMForCausalLM


@torch.no_grad()
def evaluate_perplexity(
    model: WangLLMForCausalLM,
    bin_path: str | Path,
    seq_len: int,
    batch_size: int = 8,
    max_batches: int | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Evaluate average cross-entropy loss and perplexity over a binary token dataset."""
    dataset = MemmapPretrainDataset(bin_path, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, labels=labels)
        assert out.loss is not None
        # Each sequence contributes (seq_len - 1) shifted next-token predictions
        n_pred = int((labels[:, 1:] != -100).sum().item())
        total_nll += float(out.loss.item()) * n_pred
        total_tokens += n_pred

    mean_loss = total_nll / max(total_tokens, 1)
    return {
        "loss": mean_loss,
        "ppl": math.exp(min(mean_loss, 20.0)),
        "tokens_evaluated": float(total_tokens),
    }
