"""Model configuration dataclass with YAML serialization and parameter estimation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Configuration for a modern Llama-3 / Qwen-3 / DeepSeek-V3 style Decoder-Only Transformer."""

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

    # --- 2025-2026 Frontier Options ---
    # QK-Norm (Qwen3 / Gemma-3): apply per-head RMSNorm to Q and K before RoPE
    use_qk_norm: bool = False

    # Fine-grained MoE with DeepSeek-V3 Auxiliary-Loss-Free Load Balancing
    # Set num_experts > 0 to replace dense SwiGLU with MoE layers
    num_experts: int = 0
    num_experts_per_tok: int = 2
    num_shared_experts: int = 1
    moe_intermediate_size: int | None = None
    moe_bias_update_speed: float = 0.001

    # Multi-Token Prediction (DeepSeek-V3): 1 = standard NTP, >1 adds (mtp_num_predict - 1) MTP heads
    mtp_num_predict: int = 1
    mtp_loss_weight: float = 0.3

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
    def effective_moe_intermediate_size(self) -> int:
        return self.moe_intermediate_size or self.intermediate_size

    def _estimate_block_params(self) -> int:
        d = self.hidden_size
        kv_d = self.num_key_value_heads * self.head_dim
        attn = (d * d) + (d * kv_d) + (d * kv_d) + (d * d)
        if self.use_qk_norm:
            attn += 2 * self.head_dim
        if self.is_moe:
            moe_inter = self.effective_moe_intermediate_size
            router = d * self.num_experts
            routed = self.num_experts * (3 * d * moe_inter)
            shared = self.num_shared_experts * (3 * d * moe_inter)
            mlp = router + routed + shared
        else:
            mlp = 3 * d * self.intermediate_size
        norms = 2 * d
        return attn + mlp + norms

    def estimate_num_params(self) -> int:
        """Exact analytical parameter count for WangLLMForCausalLM."""
        d = self.hidden_size
        emb = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * d
        block_params = self._estimate_block_params()
        main_blocks = self.num_hidden_layers * block_params
        final_norm = d

        mtp_params = 0
        if self.mtp_num_predict > 1:
            # Each MTP head has: h_norm (d) + emb_norm (d) + proj (2*d*d) + 1 TransformerBlock
            per_mtp = (2 * d) + (2 * d * d) + block_params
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
