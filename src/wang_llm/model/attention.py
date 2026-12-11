"""Grouped-Query Attention (GQA) with optional QK-Norm, DSA Lightning Indexer, SDPA, and KV-Cache."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from wang_llm.model.cache import KVCache
from wang_llm.model.config import ModelConfig
from wang_llm.model.dsa import LightningIndexer
from wang_llm.model.norm import RMSNorm
from wang_llm.model.rope import apply_rotary_pos_emb


def repeat_kv(x: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Repeat KV heads to match the number of query heads.

    Input:  [batch, num_kv_heads, seq_len, head_dim]
    Output: [batch, num_kv_heads * num_groups, seq_len, head_dim]
    """
    if num_groups == 1:
        return x
    bsz, num_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, num_kv_heads, num_groups, seq_len, head_dim)
        .reshape(bsz, num_kv_heads * num_groups, seq_len, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    """Multi-head / Grouped-Query Self-Attention with optional QK-Norm and DeepSeek Sparse Attention."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.attention_dropout = config.attention_dropout
        self.use_qk_norm = config.use_qk_norm

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        if self.use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        if config.use_dsa:
            self.dsa_indexer: LightningIndexer | None = LightningIndexer(
                hidden_size=self.hidden_size,
                index_heads=config.dsa_index_heads,
                index_head_dim=config.dsa_index_head_dim,
                top_k=config.dsa_top_k,
                max_position_embeddings=config.max_position_embeddings,
                rope_theta=config.rope_theta,
            )
        else:
            self.dsa_indexer = None

        self.resid_dropout = (
            nn.Dropout(config.hidden_dropout) if config.hidden_dropout > 0.0 else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        kv_cache: KVCache | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape

        if self.dsa_indexer is not None and position_ids is not None:
            past_len = kv_cache.layer_seq_lens[self.layer_idx] if kv_cache is not None else 0
            cached_k = kv_cache.dsa_k_cache.get(self.layer_idx) if kv_cache is not None else None
            attn_mask, k_idx_full = self.dsa_indexer.build_sparse_mask(
                x=x,
                position_ids=position_ids,
                base_mask=attn_mask,
                past_len=past_len,
                cached_k=cached_k,
            )
            if kv_cache is not None:
                kv_cache.dsa_k_cache[self.layer_idx] = k_idx_full.detach()

        q = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        dropout_p = self.attention_dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal if attn_mask is None else False,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.resid_dropout(self.o_proj(attn_out))
