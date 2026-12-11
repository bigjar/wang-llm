"""Pre-allocated KV-Cache for fast autoregressive decoding."""

from __future__ import annotations

import torch


class KVCache:
    """Static pre-allocated Key-Value cache across all Transformer layers.

    Using fixed-size buffers avoids repeated memory allocations and copies
    during step-by-step decoding.
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim

        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.layer_seq_lens: list[int] = [0] * num_layers

    @property
    def seq_len(self) -> int:
        """Current cached sequence length (based on layer 0)."""
        return self.layer_seq_lens[0]

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new key/value states for `layer_idx` and return the full prefix."""
        new_tokens = k.shape[2]
        start = self.layer_seq_lens[layer_idx]
        end = start + new_tokens
        if end > self.max_seq_len:
            raise ValueError(
                f"KVCache overflow on layer {layer_idx}: requested end={end} > max_seq_len={self.max_seq_len}."
            )

        k_buf = self.k_cache[layer_idx]
        v_buf = self.v_cache[layer_idx]
        k_buf[:, :, start:end, :] = k.to(dtype=k_buf.dtype)
        v_buf[:, :, start:end, :] = v.to(dtype=v_buf.dtype)
        self.layer_seq_lens[layer_idx] = end

        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]

    def reset(self) -> None:
        """Reset cursor positions without reallocating buffers."""
        self.layer_seq_lens = [0] * self.num_layers
