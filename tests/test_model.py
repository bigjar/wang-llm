"""Unit tests for WangLLM model architecture, configs, gradients, and padding invariance."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from wang_llm.model.config import ModelConfig
from wang_llm.model.transformer import WangLLMForCausalLM

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "model"


def _tiny_config(tie_word_embeddings: bool = True) -> ModelConfig:
    return ModelConfig(
        name="tiny-test",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
    )


@pytest.mark.parametrize("tie", [True, False])
def test_param_count_matches_analytical_estimate(tie: bool) -> None:
    cfg = _tiny_config(tie_word_embeddings=tie)
    model = WangLLMForCausalLM(cfg)
    assert model.num_parameters() == cfg.estimate_num_params()


@pytest.mark.parametrize("yaml_name", ["nano.yaml", "small.yaml", "medium.yaml", "1b.yaml"])
def test_preset_yaml_configs_load_cleanly(yaml_name: str) -> None:
    cfg = ModelConfig.from_yaml(CONFIG_DIR / yaml_name)
    assert cfg.estimate_num_params() > 20_000_000


def test_forward_backward_and_gradient_flow() -> None:
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = WangLLMForCausalLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(input_ids=input_ids, labels=input_ids)

    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)

    out.loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"


def test_gradient_checkpointing_matches_standard_forward() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config()
    model = WangLLMForCausalLM(cfg)
    model.train()

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    out_std = model(input_ids=x, labels=x)
    out_std.loss.backward()
    grads_std = {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}

    model.zero_grad()
    model.set_gradient_checkpointing(True)
    out_ckpt = model(input_ids=x, labels=x)
    out_ckpt.loss.backward()

    assert torch.allclose(out_std.loss, out_ckpt.loss, atol=1e-6)
    for name, g in grads_std.items():
        p = dict(model.named_parameters())[name]
        assert torch.allclose(g, p.grad, atol=1e-5), f"Grad mismatch with checkpointing on {name}"


def test_attention_mask_padding_invariance() -> None:
    torch.manual_seed(11)
    cfg = _tiny_config()
    model = WangLLMForCausalLM(cfg)
    model.eval()

    x1 = torch.tensor([[5, 10, 20, 30, 2, 2, 2]])
    x2 = torch.tensor([[5, 10, 20, 30, 99, 88, 77]])
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0]])

    with torch.no_grad():
        y1 = model(input_ids=x1, attention_mask=mask).logits[:, :4, :]
        y2 = model(input_ids=x2, attention_mask=mask).logits[:, :4, :]

    assert torch.isfinite(y1).all()
    assert torch.allclose(y1, y2, atol=1e-6)
