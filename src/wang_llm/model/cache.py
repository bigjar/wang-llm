"""Pre-allocated KV-Cache with optional DSA indexer & Engram incremental decode states."""

from __future__ import annotations

import torch


class KVCache:
    """Static pre-allocated Key-Value cache across all Transformer layers.

    Also maintains lightweight incremental states for DeepSeek-V4 modules:
      - `dsa_k_cache`: per-layer Lightning Indexer key prefix
      - `engram_conv_states`: per-layer Engram causal Conv1d tail states
      - `recent_token_ids`: trailing token IDs for exact incremental N-gram hashing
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

        # DeepSeek-V4 incremental decode states (lazily populated only when enabled)
        self.dsa_k_cache: dict[int, torch.Tensor] = {}
        self.engram_conv_states: dict[int, torch.Tensor] = {}
        self.recent_token_ids: torch.Tensor | None = None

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

    def get_engram_prefix(
        self,
        pad_len: int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return the last `pad_len` token IDs (left-padded with 0) for Engram N-gram hashing."""
        if self.recent_token_ids is None or pad_len <= 0:
            return None
        hist = self.recent_token_ids.to(device=device)
        if hist.shape[1] >= pad_len:
            return hist[:, -pad_len:]
        zeros = torch.zeros((batch_size, pad_len - hist.shape[1]), dtype=torch.long, device=device)
        return torch.cat([zeros, hist], dim=1)

    def update_recent_tokens(self, token_ids: torch.Tensor, pad_len: int) -> None:
        """Record the trailing `pad_len` token IDs for the next incremental decode step."""
        if pad_len <= 0:
            return
        cur = token_ids.detach().to(dtype=torch.long)
        if self.recent_token_ids is not None:
            combined = torch.cat([self.recent_token_ids.to(cur.device), cur], dim=1)
        else:
            combined = cur
        self.recent_token_ids = combined[:, -pad_len:].clone()

    def reset(self) -> None:
        """Reset cursor positions and V4 auxiliary states without reallocating KV buffers."""
        self.layer_seq_lens = [0] * self.num_layers
        self.dsa_k_cache.clear()
        self.engram_conv_states.clear()
        self.recent_token_ids = None
