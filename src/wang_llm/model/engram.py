"""Engram Conditional Memory Module (DeepSeek-V4).

Offloads static multi-token / N-gram pattern memorization from compute-heavy FFN/MoE
layers into O(1) multi-head hashed lookup tables with context-aware sigmoid gating
and causal depthwise Conv1d smoothing.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from wang_llm.model.norm import RMSNorm

# Deterministic large odd multipliers for multi-head multiplicative-XOR N-gram hashing
_HASH_MULTIPLIERS = (
    1315423911,
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    1597334677,
    2051090339,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = math.isqrt(n)
    for d in range(3, limit + 1, 2):
        if n % d == 0:
            return False
    return True


def _next_distinct_primes(start: int, count: int) -> list[int]:
    primes: list[int] = []
    cand = max(3, start)
    while len(primes) < count:
        if _is_prime(cand):
            primes.append(cand)
        cand += 1
    return primes


class EngramMemory(nn.Module):
    """O(1) Multi-Head N-gram Conditional Memory with context-aware gating & causal Conv1d."""

    def __init__(
        self,
        hidden_size: int,
        max_ngram: int = 3,
        num_heads: int = 4,
        table_size: int = 8191,
        head_dim: int = 32,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if max_ngram < 2:
            raise ValueError(f"Engram max_ngram must be >= 2, got {max_ngram}.")
        self.hidden_size = hidden_size
        self.max_ngram = max_ngram
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_kernel_size = conv_kernel_size

        self.ngram_orders = list(range(2, max_ngram + 1))
        total_tables = len(self.ngram_orders) * num_heads
        self.table_sizes = _next_distinct_primes(table_size, total_tables)

        self.tables = nn.ModuleList(
            [nn.Embedding(m_size, head_dim) for m_size in self.table_sizes]
        )
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        mem_dim = total_tables * head_dim
        self.mem_dim = mem_dim

        # Context-aware gating projections (key/value from retrieved memory, query from hidden state)
        self.w_k = nn.Linear(mem_dim, hidden_size, bias=False)
        self.w_v = nn.Linear(mem_dim, hidden_size, bias=False)
        self.h_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.k_norm = RMSNorm(hidden_size, eps=rms_norm_eps)

        # Causal depthwise Conv1d for short-range local smoothing of gated memory
        self.conv_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.short_conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=conv_kernel_size,
            groups=hidden_size,
            bias=False,
        )

    def _compute_ngram_hashes(
        self,
        token_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        prefix_tokens: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Compute deterministic multiplicative-XOR hashes for every `(order, head)` table.

        Args:
            token_ids: `[B, T]` integer token IDs for current step(s).
            doc_ids: Optional `[B, T]` document boundary IDs (masks cross-doc N-grams).
            prefix_tokens: Optional `[B, max_ngram - 1]` previous tokens from KV-Cache.
        """
        bsz, seq_len = token_ids.shape
        device = token_ids.device
        pad_len = self.max_ngram - 1

        if prefix_tokens is not None:
            padded = torch.cat([prefix_tokens.to(device=device, dtype=torch.long), token_ids], dim=1)
        else:
            zeros = torch.zeros((bsz, pad_len), dtype=torch.long, device=device)
            padded = torch.cat([zeros, token_ids], dim=1)

        doc_padded: torch.Tensor | None = None
        if doc_ids is not None:
            neg_pad = torch.full((bsz, pad_len), -1, dtype=torch.long, device=device)
            doc_padded = torch.cat([neg_pad, doc_ids], dim=1)

        indices_list: list[torch.Tensor] = []
        table_idx = 0
        for order in self.ngram_orders:
            # Build shifted views [x_{t-order+1}, ..., x_t] of shape [B, T]
            shifted_tokens: list[torch.Tensor] = []
            for offset in range(order):
                start = pad_len - (order - 1) + offset
                tok_slice = padded[:, start : start + seq_len]
                if doc_padded is not None:
                    same_doc = doc_padded[:, start : start + seq_len] == doc_ids
                    tok_slice = torch.where(same_doc, tok_slice, torch.zeros_like(tok_slice))
                shifted_tokens.append(tok_slice)

            for head in range(self.num_heads):
                mult = _HASH_MULTIPLIERS[(order * 3 + head) % len(_HASH_MULTIPLIERS)]
                m_size = self.table_sizes[table_idx]
                h = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)
                for step_idx, tok_s in enumerate(shifted_tokens):
                    # Keep intermediate integers bounded in int64 to avoid overflow
                    h = ((h * (mult + step_idx * 31)) ^ (tok_s + 1)) % m_size
                indices_list.append(h.abs() % m_size)
                table_idx += 1

        return indices_list

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        prefix_tokens: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve, gate, and smooth Engram memory.

        Returns:
            `(engram_delta, new_conv_state)` where `engram_delta` has shape `[B, T, C]`
            and `new_conv_state` has shape `[B, C, conv_kernel_size - 1]` for KV-Cache decoding.
        """
        hidden = hidden_states.shape[-1]
        hash_indices = self._compute_ngram_hashes(
            token_ids=token_ids,
            doc_ids=doc_ids,
            prefix_tokens=prefix_tokens,
        )
        chunks = [tbl(idx) for tbl, idx in zip(self.tables, hash_indices)]
        mem = torch.cat(chunks, dim=-1).to(dtype=hidden_states.dtype)  # [B, T, mem_dim]

        k = self.k_norm(self.w_k(mem))
        v = self.w_v(mem)
        h_n = self.h_norm(hidden_states)

        # Context-aware scalar gate: suppresses hash collisions / out-of-context patterns
        dot = (h_n * k).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
        gate = torch.sigmoid(dot)
        gated = gate * v  # [B, T, C]

        # Causal depthwise short Conv1d smoothing (exact incremental state supported)
        conv_in = self.conv_norm(gated).transpose(1, 2)  # [B, C, T]
        state_len = self.conv_kernel_size - 1
        if state_len > 0:
            if conv_state is not None:
                conv_padded = torch.cat([conv_state.to(conv_in.dtype), conv_in], dim=-1)
            else:
                conv_padded = F.pad(conv_in, (state_len, 0))
            new_conv_state = conv_padded[:, :, -state_len:].detach()
        else:
            conv_padded = conv_in
            new_conv_state = conv_in[:, :, :0].detach()

        conv_out = F.silu(self.short_conv(conv_padded)).transpose(1, 2)  # [B, T, C]
        return gated + conv_out, new_conv_state
