"""WangLLM Transformer Block, Multi-Token Prediction (MTP), and Causal Language Model."""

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
from wang_llm.model.engram import EngramMemory
from wang_llm.model.mhc import MHCConnection
from wang_llm.model.mlp import SwiGLU
from wang_llm.model.moe import DeepSeekMoE
from wang_llm.model.norm import RMSNorm
from wang_llm.model.rope import RotaryEmbedding


@dataclass
class CausalLMOutput:
    """Structured output returned by WangLLMForCausalLM.forward."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    kv_cache: KVCache | None = None
    mtp_loss: torch.Tensor | None = None


def compute_position_ids_from_doc_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Reset RoPE position IDs to 0 at the start of every packed document."""
    bsz, seq_len = doc_ids.shape
    pos_ids = torch.zeros_like(doc_ids, dtype=torch.long)
    for b in range(bsz):
        row = doc_ids[b]
        is_new = torch.ones(seq_len, dtype=torch.bool, device=doc_ids.device)
        if seq_len > 1:
            is_new[1:] = row[1:] != row[:-1]
        starts = torch.where(is_new)[0]
        for idx in range(starts.numel()):
            s = int(starts[idx].item())
            e = int(starts[idx + 1].item()) if idx + 1 < starts.numel() else seq_len
            pos_ids[b, s:e] = torch.arange(e - s, device=doc_ids.device, dtype=torch.long)
    return pos_ids


class TransformerBlock(nn.Module):
    """Single Pre-Norm Decoder Transformer layer supporting Dense/MoE, Engram, DSA, and mHC."""

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        enable_engram: bool = False,
        enable_mhc: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.use_mhc = enable_mhc and config.use_mhc

        self.engram: EngramMemory | None = (
            EngramMemory(
                hidden_size=config.hidden_size,
                max_ngram=config.engram_max_ngram,
                num_heads=config.engram_num_heads,
                table_size=config.engram_table_size,
                head_dim=config.engram_head_dim,
                conv_kernel_size=config.engram_conv_kernel_size,
                rms_norm_eps=config.rms_norm_eps,
            )
            if enable_engram
            else None
        )

        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: nn.Module = (
            DeepSeekMoE(config)
            if config.is_moe
            else SwiGLU(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                dropout=config.hidden_dropout,
            )
        )

        if self.use_mhc:
            self.engram_mhc: MHCConnection | None = (
                MHCConnection(
                    hidden_size=config.hidden_size,
                    num_streams=config.mhc_num_streams,
                    sinkhorn_iters=config.mhc_sinkhorn_iters,
                    rms_norm_eps=config.rms_norm_eps,
                )
                if self.engram is not None
                else None
            )
            self.attn_mhc: MHCConnection | None = MHCConnection(
                hidden_size=config.hidden_size,
                num_streams=config.mhc_num_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
                rms_norm_eps=config.rms_norm_eps,
            )
            self.ffn_mhc: MHCConnection | None = MHCConnection(
                hidden_size=config.hidden_size,
                num_streams=config.mhc_num_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
                rms_norm_eps=config.rms_norm_eps,
            )
        else:
            self.engram_mhc = None
            self.attn_mhc = None
            self.ffn_mhc = None

    def _run_engram(
        self,
        h: torch.Tensor,
        token_ids: torch.Tensor,
        doc_ids: torch.Tensor | None,
        engram_prefix: torch.Tensor | None,
        kv_cache: KVCache | None,
    ) -> torch.Tensor:
        assert self.engram is not None
        conv_state = kv_cache.engram_conv_states.get(self.layer_idx) if kv_cache is not None else None
        delta, new_conv_state = self.engram(
            hidden_states=h,
            token_ids=token_ids,
            doc_ids=doc_ids,
            prefix_tokens=engram_prefix,
            conv_state=conv_state,
        )
        if kv_cache is not None:
            kv_cache.engram_conv_states[self.layer_idx] = new_conv_state
        return delta

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        kv_cache: KVCache | None = None,
        position_ids: torch.Tensor | None = None,
        token_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        engram_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_mhc:
            assert self.attn_mhc is not None and self.ffn_mhc is not None
            if self.engram is not None and token_ids is not None:
                assert self.engram_mhc is not None
                u_e, h_post_e, h_res_e = self.engram_mhc.pre_mix(x)
                delta_e = self._run_engram(u_e, token_ids, doc_ids, engram_prefix, kv_cache)
                x = self.engram_mhc.post_mix(x, delta_e, h_post_e, h_res_e)

            u_a, h_post_a, h_res_a = self.attn_mhc.pre_mix(x)
            y_a = self.attn(
                self.attn_norm(u_a),
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                is_causal=is_causal,
                kv_cache=kv_cache,
                position_ids=position_ids,
            )
            x = self.attn_mhc.post_mix(x, y_a, h_post_a, h_res_a)

            u_f, h_post_f, h_res_f = self.ffn_mhc.pre_mix(x)
            y_f = self.mlp(self.ffn_norm(u_f))
            x = self.ffn_mhc.post_mix(x, y_f, h_post_f, h_res_f)
            return x

        # Standard single-stream residual path
        if self.engram is not None and token_ids is not None:
            x = x + self._run_engram(x, token_ids, doc_ids, engram_prefix, kv_cache)

        x = x + self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            is_causal=is_causal,
            kv_cache=kv_cache,
            position_ids=position_ids,
        )
        x = x + self.mlp(self.ffn_norm(x))
        return x


class MTPModule(nn.Module):
    """DeepSeek-V3/V4 Multi-Token Prediction module for predicting future token `t + 1 + k`."""

    def __init__(self, config: ModelConfig, depth_idx: int) -> None:
        super().__init__()
        self.h_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.emb_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.block = TransformerBlock(
            config,
            layer_idx=config.num_hidden_layers + depth_idx,
            enable_engram=False,
            enable_mhc=False,
        )

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_token_embeds: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fused = torch.cat([self.h_norm(prev_hidden), self.emb_norm(next_token_embeds)], dim=-1)
        x = self.proj(fused)
        return self.block(
            x,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            is_causal=is_causal,
            position_ids=position_ids,
        )


class WangLLMForCausalLM(nn.Module):
    """Modern Decoder-Only Causal LM (Llama-3 / Qwen-3 / DeepSeek-V4 architecture)."""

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
        engram_layers = config.effective_engram_layers
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config,
                    layer_idx=i,
                    enable_engram=(i in engram_layers),
                    enable_mhc=config.use_mhc,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.mtp_modules = nn.ModuleList(
            [MTPModule(config, depth_idx=k) for k in range(config.mtp_num_predict - 1)]
        )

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

        def _scale_block(block: TransformerBlock) -> None:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std)
            if isinstance(block.mlp, SwiGLU):
                nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=std)
            elif isinstance(block.mlp, DeepSeekMoE):
                for exp in block.mlp.experts:
                    nn.init.normal_(exp.down_proj.weight, mean=0.0, std=std)
                for shared in block.mlp.shared_experts:
                    nn.init.normal_(shared.down_proj.weight, mean=0.0, std=std)

        for layer in self.layers:
            _scale_block(layer)
        for mtp in self.mtp_modules:
            _scale_block(mtp.block)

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
        doc_ids: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, bool]:
        kv_len = past_len + q_len
        if attention_mask is None and doc_ids is None:
            if past_len == 0:
                return None, True
            if q_len == 1:
                return None, False
            q_pos = torch.arange(past_len, kv_len, device=device)[:, None]
            k_pos = torch.arange(kv_len, device=device)[None, :]
            causal = k_pos <= q_pos
            return causal.unsqueeze(0).unsqueeze(0), False

        q_pos = torch.arange(past_len, kv_len, device=device)[:, None]
        k_pos = torch.arange(kv_len, device=device)[None, :]
        combined = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0).expand(bsz, 1, q_len, kv_len).clone()

        if doc_ids is not None:
            if past_len != 0 or doc_ids.shape != (bsz, q_len):
                raise ValueError(
                    f"doc_ids requires past_len=0 and shape {(bsz, q_len)}, got {tuple(doc_ids.shape)}"
                )
            same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
            combined = combined & same_doc

        if attention_mask is not None:
            if attention_mask.shape != (bsz, kv_len):
                raise ValueError(
                    f"Expected attention_mask shape {(bsz, kv_len)}, got {tuple(attention_mask.shape)}"
                )
            key_valid = attention_mask.bool()[:, None, None, :]
            combined = combined & key_valid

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
        doc_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> CausalLMOutput:
        bsz, q_len = input_ids.shape
        device = input_ids.device
        past_len = kv_cache.seq_len if kv_cache is not None else 0

        if position_ids is None:
            if doc_ids is not None and past_len == 0:
                position_ids = compute_position_ids_from_doc_ids(doc_ids)
            else:
                position_ids = (
                    torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
                    .unsqueeze(0)
                    .expand(bsz, q_len)
                )

        engram_pad_len = self.config.engram_max_ngram - 1 if self.config.use_engram else 0
        engram_prefix = (
            kv_cache.get_engram_prefix(engram_pad_len, bsz, device)
            if (kv_cache is not None and engram_pad_len > 0)
            else None
        )

        tok_embeds = self.tok_embeddings(input_ids)
        x = self.emb_dropout(tok_embeds)
        if self.config.use_mhc:
            x = x.unsqueeze(2).expand(-1, -1, self.config.mhc_num_streams, -1).contiguous()

        cos, sin = self.rotary_emb(position_ids, dtype=tok_embeds.dtype)
        attn_mask, is_causal = self._build_attention_mask(
            bsz=bsz,
            q_len=q_len,
            past_len=past_len,
            attention_mask=attention_mask,
            doc_ids=doc_ids,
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
                    position_ids,
                    input_ids,
                    doc_ids,
                    engram_prefix,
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
                    position_ids=position_ids,
                    token_ids=input_ids,
                    doc_ids=doc_ids,
                    engram_prefix=engram_prefix,
                )

        if kv_cache is not None and engram_pad_len > 0:
            kv_cache.update_recent_tokens(input_ids, engram_pad_len)

        main_hidden = x.mean(dim=2) if self.config.use_mhc else x
        logits = self.lm_head(self.norm(main_hidden))

        loss: torch.Tensor | None = None
        mtp_loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            main_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = main_loss

            if len(self.mtp_modules) > 0 and q_len > len(self.mtp_modules) + 1:
                mtp_losses: list[torch.Tensor] = []
                prev_h = main_hidden
                for k, mtp in enumerate(self.mtp_modules, start=1):
                    cur_len = q_len - k
                    if cur_len < 2:
                        break
                    h_slice = prev_h[:, :cur_len, :]
                    next_emb = tok_embeds[:, k : k + cur_len, :]
                    cos_k = cos[:, :, :cur_len, :]
                    sin_k = sin[:, :, :cur_len, :]
                    pos_k = position_ids[:, :cur_len]
                    mask_k = (
                        attn_mask[:, :, :cur_len, :cur_len]
                        if attn_mask is not None
                        else None
                    )
                    h_k = mtp(
                        h_slice,
                        next_emb,
                        cos=cos_k,
                        sin=sin_k,
                        attn_mask=mask_k,
                        is_causal=is_causal if mask_k is None else False,
                        position_ids=pos_k,
                    )
                    logits_k = self.lm_head(self.norm(h_k))
                    target_k = labels[:, k + 1 : k + cur_len].contiguous()
                    if doc_ids is not None:
                        same_doc_k = doc_ids[:, : cur_len - 1] == doc_ids[:, k + 1 : k + cur_len]
                        target_k = torch.where(same_doc_k, target_k, torch.full_like(target_k, -100))

                    if (target_k != -100).any():
                        loss_k = F.cross_entropy(
                            logits_k[:, :-1, :].contiguous().view(-1, logits_k.size(-1)),
                            target_k.view(-1),
                            ignore_index=-100,
                        )
                        mtp_losses.append(loss_k)
                    prev_h = h_k

                if mtp_losses:
                    mtp_loss = sum(mtp_losses) / len(mtp_losses)
                    loss = main_loss + self.config.mtp_loss_weight * mtp_loss

        return CausalLMOutput(logits=logits, loss=loss, kv_cache=kv_cache, mtp_loss=mtp_loss)
