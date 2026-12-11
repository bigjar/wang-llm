"""Model configuration dataclass with YAML serialization and exact parameter estimation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from wang_llm.model.engram import _next_distinct_primes


@dataclass
class ModelConfig:
    """Configuration for a modern Llama-3 / Qwen-3 / DeepSeek-V4 style Decoder-Only Transformer."""

    name: str = "wang-llm-nano"
    vocab_size: int = 16384
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    max_position_embeddings: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0
    tie_word_embeddings: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2

    # --- Qwen3 / DeepSeek-V3 Frontier Options ---
    use_qk_norm: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 2
    num_shared_experts: int = 1
    moe_intermediate_size: int | None = None
    moe_bias_update_speed: float = 0.001
    mtp_num_predict: int = 1
    mtp_loss_weight: float = 0.3

    # --- DeepSeek-V4 / V4.1 Frontier Options ---
    # 1. mHC (Manifold-Constrained Hyper-Connections): 1 = standard residual, >1 = multi-stream mHC
    mhc_num_streams: int = 1
    mhc_sinkhorn_iters: int = 20

    # 2. Engram (O(1) Multi-Head N-gram Conditional Memory)
    use_engram: bool = False
    engram_layer_indices: list[int] = field(default_factory=lambda: [1])
    engram_max_ngram: int = 3
    engram_num_heads: int = 4
    engram_table_size: int = 8191
    engram_head_dim: int = 32
    engram_conv_kernel_size: int = 4

    # 3. DSA (DeepSeek Sparse Attention via Lightning Indexer)
    use_dsa: bool = False
    dsa_top_k: int = 256
    dsa_index_heads: int = 4
    dsa_index_head_dim: int = 32

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})."
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
        if self.num_experts < 0:
            raise ValueError(f"num_experts must be >= 0, got {self.num_experts}.")
        if self.num_experts > 0 and not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_experts}]."
            )
        if self.mtp_num_predict < 1:
            raise ValueError(f"mtp_num_predict must be >= 1, got {self.mtp_num_predict}.")
        if self.mhc_num_streams < 1:
            raise ValueError(f"mhc_num_streams must be >= 1, got {self.mhc_num_streams}.")
        if self.use_engram and self.engram_max_ngram < 2:
            raise ValueError(f"engram_max_ngram must be >= 2, got {self.engram_max_ngram}.")
        if self.use_dsa and self.dsa_index_head_dim % 2 != 0:
            raise ValueError(f"dsa_index_head_dim must be even, got {self.dsa_index_head_dim}.")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @property
    def use_mhc(self) -> bool:
        return self.mhc_num_streams > 1

    @property
    def effective_moe_intermediate_size(self) -> int:
        return self.moe_intermediate_size or self.intermediate_size

    @property
    def effective_engram_layers(self) -> set[int]:
        if not self.use_engram:
            return set()
        return {i for i in self.engram_layer_indices if 0 <= i < self.num_hidden_layers}

    def _estimate_mhc_conn_params(self) -> int:
        n = self.mhc_num_streams
        flat = n * self.hidden_size
        # stream_norm (flat) + phi_pre (flat*n) + phi_post (flat*n) + phi_res (flat*n*n)
        # + alpha_pre/post/res (3) + b_pre (n) + b_post (n) + b_res (n*n)
        return flat + flat * (2 * n + n * n) + 3 + (2 * n + n * n)

    def _estimate_engram_params(self) -> int:
        d = self.hidden_size
        total_tables = (self.engram_max_ngram - 1) * self.engram_num_heads
        primes = _next_distinct_primes(self.engram_table_size, total_tables)
        table_params = sum(p * self.engram_head_dim for p in primes)
        mem_dim = total_tables * self.engram_head_dim
        # w_k + w_v + h_norm + k_norm + conv_norm + depthwise short_conv
        proj_params = 2 * mem_dim * d + 3 * d + d * self.engram_conv_kernel_size
        return table_params + proj_params

    def _estimate_block_params(self, has_engram: bool = False, use_mhc: bool = False) -> int:
        d = self.hidden_size
        kv_d = self.num_key_value_heads * self.head_dim
        attn = (d * d) + (d * kv_d) + (d * kv_d) + (d * d)
        if self.use_qk_norm:
            attn += 2 * self.head_dim
        if self.use_dsa:
            idx_h, idx_d = self.dsa_index_heads, self.dsa_index_head_dim
            attn += (d * idx_h * idx_d) + (d * idx_d) + (d * idx_h)
        if self.is_moe:
            moe_inter = self.effective_moe_intermediate_size
            router = d * self.num_experts
            routed = self.num_experts * (3 * d * moe_inter)
            shared = self.num_shared_experts * (3 * d * moe_inter)
            mlp = router + routed + shared
        else:
            mlp = 3 * d * self.intermediate_size
        norms = 2 * d
        extra = 0
        if has_engram:
            extra += self._estimate_engram_params()
        if use_mhc:
            n_wrappers = 3 if has_engram else 2
            extra += n_wrappers * self._estimate_mhc_conn_params()
        return attn + mlp + norms + extra

    def estimate_num_params(self) -> int:
        """Exact analytical parameter count for WangLLMForCausalLM."""
        d = self.hidden_size
        emb = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * d
        engram_layers = self.effective_engram_layers

        main_blocks = sum(
            self._estimate_block_params(
                has_engram=(i in engram_layers),
                use_mhc=self.use_mhc,
            )
            for i in range(self.num_hidden_layers)
        )
        final_norm = d

        mtp_params = 0
        if self.mtp_num_predict > 1:
            mtp_block = self._estimate_block_params(has_engram=False, use_mhc=False)
            per_mtp = (2 * d) + (2 * d * d) + mtp_block
            mtp_params = (self.mtp_num_predict - 1) * per_mtp

        return emb + lm_head + main_blocks + final_norm + mtp_params

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
