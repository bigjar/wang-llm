"""Verify strict mathematical equivalence between full forward and KV-Cache decoding."""

from __future__ import annotations

import torch

from wang_llm.inference.kv_cache import KVCache
from wang_llm.model.config import ModelConfig
from wang_llm.model.transformer import WangLLMForCausalLM


def test_kv_cache_matches_full_forward_single_token_decode() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,  # exercise GQA repeat_kv
        max_position_embeddings=64,
    )
    model = WangLLMForCausalLM(cfg)
    model.eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 15))
    with torch.no_grad():
        full_logits = model(input_ids).logits

        cache = KVCache(
            num_layers=cfg.num_hidden_layers,
            batch_size=2,
            num_kv_heads=cfg.num_key_value_heads,
            max_seq_len=32,
            head_dim=cfg.head_dim,
            dtype=torch.float32,
            device="cpu",
        )
        # Prefill first 8 tokens
        prefill_logits = model(input_ids[:, :8], kv_cache=cache).logits
        assert torch.allclose(prefill_logits, full_logits[:, :8, :], atol=1e-5)

        # Decode remaining 7 tokens one by one
        step_logits = [prefill_logits]
        for t in range(8, 15):
            out = model(input_ids[:, t : t + 1], kv_cache=cache).logits
            step_logits.append(out)

        cached_logits = torch.cat(step_logits, dim=1)
        assert cache.seq_len == 15
        assert torch.allclose(cached_logits, full_logits, atol=1e-5)


def test_kv_cache_matches_full_forward_chunked_prefill() -> None:
    torch.manual_seed(99)
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = WangLLMForCausalLM(cfg)
    model.eval()

    input_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        full_logits = model(input_ids).logits
        cache = KVCache(
            num_layers=cfg.num_hidden_layers,
            batch_size=1,
            num_kv_heads=cfg.num_key_value_heads,
            max_seq_len=32,
            head_dim=cfg.head_dim,
            dtype=torch.float32,
            device="cpu",
        )
        c1 = model(input_ids[:, :5], kv_cache=cache).logits
        c2 = model(input_ids[:, 5:9], kv_cache=cache).logits
        c3 = model(input_ids[:, 9:], kv_cache=cache).logits
        chunked = torch.cat([c1, c2, c3], dim=1)

    assert torch.allclose(chunked, full_logits, atol=1e-5)
