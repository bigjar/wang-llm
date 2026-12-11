"""WangLLM Transformer Block and Causal Language Model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from wang_llm.model.attention import GroupedQueryAttention
from wang_llm.model.cache import KVCache
from wang_llm.model.config import ModelConfig
from wang_llm.model.mlp import SwiGLU
from wang_llm.model.norm import RMSNorm
from wang_llm.model.rope import RotaryEmbedding


@dataclass
class CausalLMOutput:
    """Structured output returned by WangLLMForCausalLM.forward."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    kv_cache: KVCache | None = None


class TransformerBlock(nn.Module):
    """Single Pre-Norm Decoder Transformer layer."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            dropout=config.hidden_dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            is_causal=is_causal,
            kv_cache=kv_cache,
        )
        x = x + self.mlp(self.ffn_norm(x))
        return x


class WangLLMForCausalLM(nn.Module):
    """Llama-3 / Qwen-2.5 style Decoder-Only Causal Language Model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.emb_dropout = (
            nn.Dropout(config.hidden_dropout) if config.hidden_dropout > 0.0 else nn.Identity()
        )
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        self.apply(self._init_weights)
        self._apply_residual_scaling()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_residual_scaling(self) -> None:
        """Scale residual output projections by 1/sqrt(2*L) for stable deep training."""
        std = 0.02 / math.sqrt(2.0 * self.config.num_hidden_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=std)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for name, param in self.named_parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            if exclude_embeddings and ("tok_embeddings" in name or "lm_head" in name):
                continue
            total += param.numel()
        return total

    @classmethod
    def from_config_yaml(cls, path: str | Path) -> WangLLMForCausalLM:
        return cls(ModelConfig.from_yaml(path))

    def _build_attention_mask(
        self,
        bsz: int,
        q_len: int,
        past_len: int,
        attention_mask: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, bool]:
        """Build optimal SDPA mask arguments: (attn_mask, is_causal).

        Returns `attn_mask=None` whenever the fast built-in SDPA path can be used.
        """
        kv_len = past_len + q_len
        if attention_mask is None:
            if past_len == 0:
                return None, True
            if q_len == 1:
                return None, False
            # Multi-token chunked prefill with existing KV-cache
            q_pos = torch.arange(past_len, kv_len, device=device)[:, None]
            k_pos = torch.arange(kv_len, device=device)[None, :]
            causal = k_pos <= q_pos  # [q_len, kv_len]
            return causal.unsqueeze(0).unsqueeze(0), False

        # Explicit padding mask provided: attention_mask has shape [bsz, kv_len] with 1=keep, 0=pad
        if attention_mask.shape != (bsz, kv_len):
            raise ValueError(
                f"Expected attention_mask shape {(bsz, kv_len)}, got {tuple(attention_mask.shape)}"
            )
        q_pos = torch.arange(past_len, kv_len, device=device)[:, None]
        k_pos = torch.arange(kv_len, device=device)[None, :]
        causal = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, q_len, kv_len]
        key_valid = attention_mask.bool()[:, None, None, :]  # [bsz, 1, 1, kv_len]
        combined = causal & key_valid  # [bsz, 1, q_len, kv_len]

        # Guard against all-False rows (e.g. left-padded query tokens) which cause NaN in softmax
        empty_rows = ~combined.any(dim=-1, keepdim=True)
        if empty_rows.any():
            diag = (k_pos == q_pos).unsqueeze(0).unsqueeze(0)
            combined = torch.where(empty_rows, diag, combined)

        return combined, False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> CausalLMOutput:
        bsz, q_len = input_ids.shape
        device = input_ids.device
        past_len = kv_cache.seq_len if kv_cache is not None else 0

        if position_ids is None:
            position_ids = (
                torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, q_len)
            )

        x = self.emb_dropout(self.tok_embeddings(input_ids))
        cos, sin = self.rotary_emb(position_ids, dtype=x.dtype)
        attn_mask, is_causal = self._build_attention_mask(
            bsz=bsz,
            q_len=q_len,
            past_len=past_len,
            attention_mask=attention_mask,
            device=device,
        )

        use_ckpt = self.gradient_checkpointing and self.training and kv_cache is None
        for layer in self.layers:
            if use_ckpt:
                x = grad_checkpoint(
                    layer,
                    x,
                    cos,
                    sin,
                    attn_mask,
                    is_causal,
                    None,
                    use_reentrant=False,
                )
            else:
                x = layer(
                    x,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                    is_causal=is_causal,
                    kv_cache=kv_cache,
                )

        x = self.norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutput(logits=logits, loss=loss, kv_cache=kv_cache)
