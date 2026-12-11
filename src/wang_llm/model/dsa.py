"""DeepSeek Sparse Attention (DSA) Lightning Indexer (DeepSeek-V3.2 / V4).

Scores historical key positions with a lightweight ReLU multi-head indexer and
dynamically selects the Top-K most relevant keys per query position, reducing
long-context attention cost from O(L^2) to O(L * K).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from wang_llm.model.rope import RotaryEmbedding, apply_rotary_pos_emb


class LightningIndexer(nn.Module):
    """Lightweight dynamic token selector for DeepSeek Sparse Attention (DSA).

    Computes relevance score:
        I_{t, s} = sum_{j=1}^{H_idx} w_{t, j} * ReLU(q_idx[t, j] . k_idx[s])
    and emits a boolean Top-K attention mask compatible with PyTorch SDPA.
    """

    def __init__(
        self,
        hidden_size: int,
        index_heads: int = 4,
        index_head_dim: int = 32,
        top_k: int = 256,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if index_head_dim % 2 != 0:
            raise ValueError(f"dsa_index_head_dim must be even for RoPE, got {index_head_dim}.")
        self.index_heads = index_heads
        self.index_head_dim = index_head_dim
        self.top_k = top_k
        self.max_position_embeddings = max_position_embeddings

        self.q_proj = nn.Linear(hidden_size, index_heads * index_head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, index_head_dim, bias=False)
        self.w_proj = nn.Linear(hidden_size, index_heads, bias=False)
        self.rotary_emb = RotaryEmbedding(
            head_dim=index_head_dim,
            max_position_embeddings=max_position_embeddings,
            theta=rope_theta,
        )

    def build_sparse_mask(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        base_mask: torch.Tensor | None,
        past_len: int,
        cached_k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compute Top-K sparse boolean mask `[B, 1, q_len, kv_len]` and updated indexer keys.

        When `kv_len <= top_k`, returns `(base_mask, full_k_idx)` without unnecessary overhead.
        """
        bsz, q_len, _ = x.shape
        device = x.device

        q_idx = self.q_proj(x).view(bsz, q_len, self.index_heads, self.index_head_dim).transpose(1, 2)
        k_idx = self.k_proj(x).view(bsz, q_len, 1, self.index_head_dim).transpose(1, 2)
        cos, sin = self.rotary_emb(position_ids, dtype=x.dtype)
        q_idx, k_idx = apply_rotary_pos_emb(q_idx, k_idx, cos, sin)

        if cached_k is not None:
            k_full = torch.cat([cached_k.to(k_idx.dtype), k_idx], dim=2)
        else:
            k_full = k_idx

        kv_len = k_full.shape[2]
        if kv_len <= self.top_k:
            return base_mask, k_full

        # Indexer score: sum_j w_{t,j} * ReLU(q_{t,j} . k_s)  -> [B, q_len, kv_len]
        weights = self.w_proj(x).float().transpose(1, 2).unsqueeze(-1)  # [B, H_idx, q_len, 1]
        dots = torch.matmul(q_idx.float(), k_full.float().transpose(-2, -1))  # [B, H_idx, q_len, kv_len]
        scores = (weights * F.relu(dots)).sum(dim=1)  # [B, q_len, kv_len]

        # Deterministic, length-invariant recency tie-breaker for zero-valued ReLU ties
        k_pos_tie = torch.arange(kv_len, device=device, dtype=torch.float32)
        scores = scores + (1e-5 / max(self.max_position_embeddings, 1)) * k_pos_tie.view(1, 1, kv_len)

        # Build causal/valid eligibility mask
        if base_mask is not None:
            valid = base_mask.squeeze(1)  # [B or 1, q_len, kv_len]
            if valid.shape[0] == 1 and bsz > 1:
                valid = valid.expand(bsz, -1, -1)
        else:
            q_pos = torch.arange(past_len, kv_len, device=device)[:, None]
            k_pos = torch.arange(kv_len, device=device)[None, :]
            valid = (k_pos <= q_pos).unsqueeze(0).expand(bsz, -1, -1)

        masked_scores = scores.masked_fill(~valid, float("-inf"))
        _, topk_idx = torch.topk(masked_scores, k=self.top_k, dim=-1)  # [B, q_len, K]

        sparse_mask = torch.zeros((bsz, q_len, kv_len), dtype=torch.bool, device=device)
        sparse_mask.scatter_(-1, topk_idx, True)
        sparse_mask = sparse_mask & valid

        # Always allow self-attention on current token position so no row is ever all-False
        q_pos_1d = torch.arange(past_len, kv_len, device=device).view(1, q_len, 1).expand(bsz, -1, -1)
        sparse_mask.scatter_(-1, q_pos_1d, True)
        sparse_mask = sparse_mask & valid

        empty_rows = ~sparse_mask.any(dim=-1, keepdim=True)
        if empty_rows.any():
            diag = torch.zeros_like(sparse_mask).scatter_(-1, q_pos_1d, True)
            sparse_mask = torch.where(empty_rows, diag, sparse_mask)

        return sparse_mask.unsqueeze(1), k_full
