"""Unit tests for DeepSeek-V4 / V4.1 innovations: mHC, Engram, and DSA."""

from __future__ import annotations

from pathlib import Path

import torch

from wang_llm.model import (
    KVCache,
    MHCConnection,
    ModelConfig,
    WangLLMForCausalLM,
    sinkhorn_knopp,
)
from wang_llm.training import build_optimizer, build_scheduler

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "model"


def _tiny_v4_config(
    mhc_num_streams: int = 4,
    use_engram: bool = True,
    use_dsa: bool = True,
    dsa_top_k: int = 6,
) -> ModelConfig:
    return ModelConfig(
        name="tiny-v4-test",
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_qk_norm=True,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        moe_intermediate_size=48,
        mtp_num_predict=2,
        mhc_num_streams=mhc_num_streams,
        mhc_sinkhorn_iters=20,
        use_engram=use_engram,
        engram_layer_indices=[0, 1],
        engram_max_ngram=3,
        engram_num_heads=2,
        engram_table_size=127,
        engram_head_dim=16,
        engram_conv_kernel_size=4,
        use_dsa=use_dsa,
        dsa_top_k=dsa_top_k,
        dsa_index_heads=2,
        dsa_index_head_dim=16,
    )


def test_sinkhorn_knopp_birkhoff_polytope_invariants() -> None:
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 4, 4) * 1.5
    m = sinkhorn_knopp(logits, num_iters=40)

    assert (m >= 0).all()
    row_sums = m.sum(dim=-1)
    col_sums = m.sum(dim=-2)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)
    assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-4)

    # Spectral norm of every doubly stochastic matrix must be <= 1.0 (+ numerical tol)
    sv = torch.linalg.svdvals(m)
    assert float(sv.max().item()) <= 1.001


def test_mhc_connection_identity_startup_and_gradients() -> None:
    torch.manual_seed(1)
    mhc = MHCConnection(hidden_size=32, num_streams=4, sinkhorn_iters=20)
    x = torch.randn(2, 8, 4, 32, requires_grad=True)
    u, h_post, h_res = mhc.pre_mix(x)
    assert u.shape == (2, 8, 32)
    # Check doubly stochastic property of produced H_res
    assert torch.allclose(h_res.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-4)
    assert torch.allclose(h_res.sum(dim=-2), torch.ones(2, 8, 4), atol=1e-4)

    out = mhc.post_mix(x, torch.tanh(u), h_post, h_res)
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_v4_exact_param_count_and_nano_v4_yaml() -> None:
    cfg_tiny = _tiny_v4_config()
    model_tiny = WangLLMForCausalLM(cfg_tiny)
    assert model_tiny.num_parameters() == cfg_tiny.estimate_num_params()

    cfg_yaml = ModelConfig.from_yaml(CONFIG_DIR / "nano_v4.yaml")
    model_yaml = WangLLMForCausalLM(cfg_yaml)
    assert model_yaml.num_parameters() == cfg_yaml.estimate_num_params()


def test_v4_full_stack_kv_cache_exact_equivalence() -> None:
    """Verify mHC + Engram (N-gram + Conv1d state) + DSA + QK-Norm + MoE matches full forward."""
    torch.manual_seed(42)
    cfg = _tiny_v4_config(mhc_num_streams=4, use_engram=True, use_dsa=True, dsa_top_k=6)
    model = WangLLMForCausalLM(cfg)
    model.eval()

    # Sequence length 14 > dsa_top_k=6 so DSA sparse Top-K selection is actively exercised!
    x = torch.randint(1, cfg.vocab_size, (2, 14))
    with torch.no_grad():
        full_logits = model(x).logits

        cache = KVCache(
            num_layers=cfg.num_hidden_layers,
            batch_size=2,
            num_kv_heads=cfg.num_key_value_heads,
            max_seq_len=32,
            head_dim=cfg.head_dim,
            dtype=torch.float32,
            device="cpu",
        )
        prefill_logits = model(x[:, :7], kv_cache=cache).logits
        step_logits = [prefill_logits]
        for t in range(7, 14):
            step_logits.append(model(x[:, t : t + 1], kv_cache=cache).logits)
        cached_logits = torch.cat(step_logits, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-4)


def test_v4_engram_and_dsa_document_boundary_isolation() -> None:
    """Confirm Engram N-grams and DSA sparse masks never leak across packed doc boundaries."""
    torch.manual_seed(7)
    cfg = _tiny_v4_config(mhc_num_streams=2, use_engram=True, use_dsa=True, dsa_top_k=4)
    # Use single-stream dense/simple conv kernel 1 to test strict token-level doc isolation
    cfg.engram_conv_kernel_size = 1
    model = WangLLMForCausalLM(cfg)
    model.eval()

    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]])
    doc1 = torch.tensor([[12, 23, 34, 45, 56]])
    x_a = torch.cat([torch.tensor([[3, 4, 5, 6, 7]]), doc1], dim=1)
    x_b = torch.cat([torch.tensor([[90, 81, 72, 63, 54]]), doc1], dim=1)

    with torch.no_grad():
        out_a = model(x_a, doc_ids=doc_ids).logits[:, 5:, :]
        out_b = model(x_b, doc_ids=doc_ids).logits[:, 5:, :]
        out_solo = model(doc1).logits

    assert torch.allclose(out_a, out_b, atol=1e-5)
    assert torch.allclose(out_a, out_solo, atol=1e-5)


def test_v4_full_stack_training_convergence_with_muon_and_wsd() -> None:
    torch.manual_seed(9)
    cfg = _tiny_v4_config(mhc_num_streams=4, use_engram=True, use_dsa=True, dsa_top_k=8)
    model = WangLLMForCausalLM(cfg)
    model.train()

    opt = build_optimizer(model, learning_rate=5e-3, optimizer_type="muon", muon_lr=8e-3)
    sched = build_scheduler(opt, "wsd", max_lr=5e-3, min_lr=5e-4, warmup_steps=2, max_steps=12)

    x = torch.randint(1, cfg.vocab_size, (2, 16))
    losses = []
    for _ in range(10):
        opt.zero_grad()
        out = model(x, labels=x)
        assert out.loss is not None and out.mtp_loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        sched.step()
        opt.step()
        losses.append(float(out.loss.item()))

    assert losses[-1] < losses[0]
