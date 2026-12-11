"""Zero-copy memory-mapped dataset for causal language model pretraining."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _detect_bin_dtype(bin_path: Path, default_dtype: str = "uint16") -> np.dtype:
    meta_path = bin_path.with_suffix(bin_path.suffix + ".meta.json")
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if "dtype" in meta:
            return np.dtype(meta["dtype"])
    return np.dtype(default_dtype)


class MemmapPretrainDataset(Dataset):
    """Slices contiguous `seq_len` windows from a binary token file via np.memmap."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        dtype: str | None = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Pretrain binary file not found: {self.bin_path}")
        self.seq_len = seq_len
        self.dtype = np.dtype(dtype) if dtype else _detect_bin_dtype(self.bin_path)
        self._data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        self.num_tokens = len(self._data)
        self.num_samples = self.num_tokens // self.seq_len
        if self.num_samples == 0:
            raise ValueError(
                f"Dataset {self.bin_path} has only {self.num_tokens} tokens, "
                f"which is shorter than seq_len={self.seq_len}."
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = idx * self.seq_len
        chunk = np.array(self._data[start : start + self.seq_len], dtype=np.int64)
        tokens = torch.from_numpy(chunk)
        return {"input_ids": tokens, "labels": tokens.clone()}


class MemmapMixtureDataset(Dataset):
    """Weighted deterministic mixture over multiple MemmapPretrainDataset sources."""

    def __init__(
        self,
        sources: list[tuple[str | Path, float]],
        seq_len: int,
        virtual_size: int | None = None,
        seed: int = 42,
    ) -> None:
        if not sources:
            raise ValueError("MemmapMixtureDataset requires at least one source.")
        self.datasets = [MemmapPretrainDataset(path, seq_len=seq_len) for path, _ in sources]
        weights = np.array([w for _, w in sources], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.virtual_size = virtual_size or sum(len(ds) for ds in self.datasets)
        self.seed = seed

        rng = np.random.default_rng(seed)
        self._source_indices = rng.choice(len(self.datasets), size=self.virtual_size, p=self.probs)

    def __len__(self) -> int:
        return self.virtual_size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        src_idx = int(self._source_indices[idx])
        ds = self.datasets[src_idx]
        sample_idx = (idx * 2654435761 + self.seed) % len(ds)
        return ds[sample_idx]
