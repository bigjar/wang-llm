"""Zero-copy single-file, multi-shard, and mixture memory-mapped pretraining datasets."""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _read_bin_meta(bin_path: Path) -> dict:
    meta_path = bin_path.with_suffix(bin_path.suffix + ".meta.json")
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _build_doc_isolated_sample(
    chunk: np.ndarray,
    eos_token_id: int,
) -> dict[str, torch.Tensor]:
    """Compute document IDs and mask cross-document boundary target transitions.

    A new document begins immediately after any `eos_token_id`, preventing packed
    documents in the same window from attending to or predicting across boundaries.
    """
    seq_len = len(chunk)
    is_new_doc = np.zeros(seq_len, dtype=np.int64)
    if seq_len > 1:
        is_new_doc[1:] = (chunk[:-1] == eos_token_id).astype(np.int64)
    doc_ids = np.cumsum(is_new_doc)

    input_ids = torch.from_numpy(chunk)
    labels = input_ids.clone()
    # Mask the first token of each new document so EOS does not predict an unrelated doc start
    labels[torch.from_numpy(is_new_doc.astype(bool))] = -100
    return {
        "input_ids": input_ids,
        "labels": labels,
        "doc_ids": torch.from_numpy(doc_ids),
    }


class MemmapPretrainDataset(Dataset):
    """Slices contiguous `seq_len` windows from a binary token file via np.memmap."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        dtype: str | None = None,
        isolate_documents: bool = False,
        eos_token_id: int | None = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Pretrain binary file not found: {self.bin_path}")
        meta = _read_bin_meta(self.bin_path)
        self.seq_len = seq_len
        self.dtype = np.dtype(dtype or meta.get("dtype", "uint16"))
        self.isolate_documents = isolate_documents
        self.eos_token_id = eos_token_id if eos_token_id is not None else int(meta.get("eos_token_id", 1))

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
        if self.isolate_documents:
            return _build_doc_isolated_sample(chunk, eos_token_id=self.eos_token_id)
        tokens = torch.from_numpy(chunk)
        return {"input_ids": tokens, "labels": tokens.clone()}


class ShardedMemmapDataset(Dataset):
    """Zero-copy dataset spanning a single `.bin`, a `*_manifest.json`, or a directory of shards."""

    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        isolate_documents: bool = False,
        eos_token_id: int | None = None,
    ) -> None:
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Pretrain data path not found: {target}")

        shard_paths: list[Path] = []
        manifest_dtype: str | None = None
        manifest_eos: int | None = eos_token_id

        if target.is_file() and target.suffix == ".json":
            with open(target, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            manifest_dtype = manifest.get("dtype")
            if manifest_eos is None and "eos_token_id" in manifest:
                manifest_eos = int(manifest["eos_token_id"])
            shard_paths = [target.parent / s["filename"] for s in manifest["shards"]]
        elif target.is_dir():
            shard_paths = sorted(target.glob("*.bin"))
        else:
            shard_paths = [target]

        if not shard_paths:
            raise ValueError(f"No `.bin` shards found under {target}.")

        self.shards: list[MemmapPretrainDataset] = []
        self._cum_sizes: list[int] = []
        running = 0
        for sp in shard_paths:
            try:
                ds = MemmapPretrainDataset(
                    sp,
                    seq_len=seq_len,
                    dtype=manifest_dtype,
                    isolate_documents=isolate_documents,
                    eos_token_id=manifest_eos,
                )
            except ValueError:
                # Skip tiny trailing shard shorter than seq_len if other shards exist
                continue
            self.shards.append(ds)
            running += len(ds)
            self._cum_sizes.append(running)

        if not self.shards:
            raise ValueError(f"All shards under {target} are shorter than seq_len={seq_len}.")
        self.total_samples = running

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        shard_idx = bisect.bisect_right(self._cum_sizes, idx)
        prev = self._cum_sizes[shard_idx - 1] if shard_idx > 0 else 0
        return self.shards[shard_idx][idx - prev]


class MemmapMixtureDataset(Dataset):
    """Weighted deterministic mixture over multiple MemmapPretrainDataset / ShardedMemmapDataset sources."""

    def __init__(
        self,
        sources: list[tuple[str | Path, float]],
        seq_len: int,
        virtual_size: int | None = None,
        seed: int = 42,
        isolate_documents: bool = False,
    ) -> None:
        if not sources:
            raise ValueError("MemmapMixtureDataset requires at least one source.")
        self.datasets = [
            ShardedMemmapDataset(path, seq_len=seq_len, isolate_documents=isolate_documents)
            for path, _ in sources
        ]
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
