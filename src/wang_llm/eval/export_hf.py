"""Export dense WangLLM checkpoints to HuggingFace LlamaForCausalLM / Qwen3ForCausalLM format."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from wang_llm.model.config import ModelConfig


def convert_state_dict_to_hf_llama(
    state_dict: dict[str, torch.Tensor],
    config: ModelConfig,
) -> dict[str, torch.Tensor]:
    """Map dense WangLLM parameter names directly to HuggingFace Llama / Qwen3 names."""
    if config.is_moe:
        raise ValueError(
            "Direct Llama/Qwen3 dense HF export is only supported for dense models (num_experts=0)."
        )

    hf_sd: dict[str, torch.Tensor] = {}

    hf_sd["model.embed_tokens.weight"] = state_dict["tok_embeddings.weight"].contiguous()
    hf_sd["model.norm.weight"] = state_dict["norm.weight"].contiguous()

    if not config.tie_word_embeddings:
        hf_sd["lm_head.weight"] = state_dict["lm_head.weight"].contiguous()
    else:
        hf_sd["lm_head.weight"] = state_dict["tok_embeddings.weight"].clone().contiguous()

    for i in range(config.num_hidden_layers):
        src = f"layers.{i}"
        dst = f"model.layers.{i}"
        hf_sd[f"{dst}.input_layernorm.weight"] = state_dict[f"{src}.attn_norm.weight"].contiguous()
        hf_sd[f"{dst}.self_attn.q_proj.weight"] = state_dict[f"{src}.attn.q_proj.weight"].contiguous()
        hf_sd[f"{dst}.self_attn.k_proj.weight"] = state_dict[f"{src}.attn.k_proj.weight"].contiguous()
        hf_sd[f"{dst}.self_attn.v_proj.weight"] = state_dict[f"{src}.attn.v_proj.weight"].contiguous()
        hf_sd[f"{dst}.self_attn.o_proj.weight"] = state_dict[f"{src}.attn.o_proj.weight"].contiguous()
        if config.use_qk_norm:
            hf_sd[f"{dst}.self_attn.q_norm.weight"] = state_dict[f"{src}.attn.q_norm.weight"].contiguous()
            hf_sd[f"{dst}.self_attn.k_norm.weight"] = state_dict[f"{src}.attn.k_norm.weight"].contiguous()
        hf_sd[f"{dst}.post_attention_layernorm.weight"] = state_dict[f"{src}.ffn_norm.weight"].contiguous()
        hf_sd[f"{dst}.mlp.gate_proj.weight"] = state_dict[f"{src}.mlp.gate_proj.weight"].contiguous()
        hf_sd[f"{dst}.mlp.up_proj.weight"] = state_dict[f"{src}.mlp.up_proj.weight"].contiguous()
        hf_sd[f"{dst}.mlp.down_proj.weight"] = state_dict[f"{src}.mlp.down_proj.weight"].contiguous()

    return hf_sd


def export_checkpoint_to_hf(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    tokenizer_path: str | Path | None = None,
) -> Path:
    """Export a `.pt` checkpoint to a HuggingFace-compatible directory (`model.safetensors`)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(ckpt["model_config"])
    hf_sd = convert_state_dict_to_hf_llama(ckpt["model_state_dict"], config)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_file(hf_sd, str(output_dir / "model.safetensors"))

    is_qwen3 = config.use_qk_norm
    hf_config = {
        "architectures": ["Qwen3ForCausalLM" if is_qwen3 else "LlamaForCausalLM"],
        "model_type": "qwen3" if is_qwen3 else "llama",
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "max_position_embeddings": config.max_position_embeddings,
        "rope_theta": config.rope_theta,
        "rms_norm_eps": config.rms_norm_eps,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": config.tie_word_embeddings,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
        "torch_dtype": "float32",
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(hf_config, f, indent=2)

    if tokenizer_path is not None:
        tok_src = Path(tokenizer_path)
        if tok_src.is_dir():
            tok_src = tok_src / "tokenizer.json"
        if tok_src.exists():
            shutil.copy2(tok_src, output_dir / "tokenizer.json")

    return output_dir
