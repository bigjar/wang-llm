"""Tests for 2026 frontier upgrades: QK-Norm, Doc-Isolated Packing, MoE, MTP, Muon, WSD, Shards, GRPO."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from wang_llm.data.preprocess import prepare_pretrain_data
from wang_llm.data.pretrain_dataset import ShardedMemmapDataset
from wang_llm.data.sft_dataset import SFTCollator, SFTDataset
from wang_llm.model import (
    KVCache,
    ModelConfig,
    WangLLMForCausalLM,
    compute_moe_load_stats,
    compute_position_ids_from_doc_ids,
)
from wang_llm.tokenizer import train_bpe_tokenizer
from wang_llm.training import (
    GRPODataset,
    GRPOTrainer,
    MathFormatVerifier,
    MuonAdamW,
    TrainConfig,
    Trainer,
    WSDScheduler,
    build_optimizer,
    compute_per_token_logprobs,
    grpo_loss,
    setup_distributed,
    zeropower_via_newtonschulz5,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "model"


@pytest.mark.parametrize("yaml_name", ["1.5b.yaml", "nano_2026.yaml"])
def test_frontier_yaml_configs_and_param_counts(yaml_name: str) -> None:
    cfg = ModelConfig.from_yaml(CONFIG_DIR / yaml_name)
    assert cfg.estimate_num_params() > 10_000_000
    if yaml_name == "nano_2026.yaml":
        model = WangLLMForCausalLM(cfg)
        assert model.num_parameters() == cfg.estimate_num_params()


def test_qk_norm_kv_cache_equivalence() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_qk_norm=True,
    )
    model = WangLLMForCausalLM(cfg)
    assert model.num_parameters() == cfg.estimate_num_params()
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        full = model(x).logits
        cache = KVCache(2, 1, 2, 32, cfg.head_dim, torch.float32, "cpu")
        p = model(x[:, :6], kv_cache=cache).logits
        rest = [model(x[:, t : t + 1], kv_cache=cache).logits for t in range(6, 12)]
        cached = torch.cat([p, *rest], dim=1)
    assert torch.allclose(full, cached, atol=1e-5)


def test_document_boundary_isolation_and_rope_reset() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_qk_norm=True,
    )
    model = WangLLMForCausalLM(cfg)
    model.eval()

    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    pos_ids = compute_position_ids_from_doc_ids(doc_ids)
    assert pos_ids.tolist() == [[0, 1, 2, 3, 0, 1, 2, 3]]

    # Changing tokens in Doc 0 MUST NOT affect logits of Doc 1, and Doc 1 logits must match standalone Doc 1
    doc1 = torch.tensor([[11, 22, 33, 44]])
    x_a = torch.cat([torch.tensor([[5, 6, 7, 8]]), doc1], dim=1)
    x_b = torch.cat([torch.tensor([[99, 88, 77, 66]]), doc1], dim=1)

    with torch.no_grad():
        out_a = model(x_a, doc_ids=doc_ids).logits[:, 4:, :]
        out_b = model(x_b, doc_ids=doc_ids).logits[:, 4:, :]
        out_standalone = model(doc1).logits

    assert torch.allclose(out_a, out_b, atol=1e-5)
    assert torch.allclose(out_a, out_standalone, atol=1e-5)


def test_deepseek_moe_aux_loss_free_balancing_and_mtp() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_qk_norm=True,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        moe_intermediate_size=64,
        moe_bias_update_speed=0.05,
        mtp_num_predict=2,
        mtp_loss_weight=0.3,
    )
    model = WangLLMForCausalLM(cfg)
    assert model.num_parameters() == cfg.estimate_num_params()
    model.train()

    # Force artificial imbalance on layer 0 bias and confirm aux-loss-free update counteracts it
    moe0 = model.layers[0].mlp
    moe0.expert_bias.copy_(torch.tensor([2.0, -2.0, -2.0, -2.0]))  # type: ignore[attr-defined]
    bias_before = moe0.expert_bias.clone()  # type: ignore[attr-defined]

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(x, labels=x)
    assert out.loss is not None and out.mtp_loss is not None
    assert torch.isfinite(out.loss) and torch.isfinite(out.mtp_loss)

    out.loss.backward()
    # Expert 0 was overloaded so its bias must decrease; underloaded experts must increase
    assert moe0.expert_bias[0] < bias_before[0]  # type: ignore[index]
    assert moe0.expert_bias[1] > bias_before[1]  # type: ignore[index]
    stats = compute_moe_load_stats(model)
    assert "moe/max_load_ratio" in stats

    # Verify KV-cache inference still works cleanly when MTP modules are present
    model.eval()
    with torch.no_grad():
        cache = KVCache(2, 1, 2, 32, cfg.head_dim, torch.float32, "cpu")
        logits = model(x[:1, :5], kv_cache=cache).logits
        next_logits = model(x[:1, 5:6], kv_cache=cache).logits
        assert logits.shape == (1, 5, cfg.vocab_size)
        assert next_logits.shape == (1, 1, cfg.vocab_size)


def test_muon_optimizer_and_wsd_scheduler() -> None:
    torch.manual_seed(3)
    # 1. Newton-Schulz orthogonalization produces nearly orthonormal rows/cols
    mat = torch.randn(32, 64)
    orth = zeropower_via_newtonschulz5(mat, steps=5)
    gram = orth @ orth.T
    eye = torch.eye(32)
    assert (gram - eye).abs().mean().item() < 0.15

    # 2. Hybrid MuonAdamW routes hidden 2D matrices to Muon and embeddings/norms to AdamW
    cfg = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        use_qk_norm=True,
    )
    model = WangLLMForCausalLM(cfg)
    opt = build_optimizer(model, learning_rate=5e-3, optimizer_type="muon", muon_lr=1e-2)
    assert isinstance(opt, MuonAdamW)
    assert any(g.get("use_muon") for g in opt.param_groups)
    assert any(not g.get("use_muon") for g in opt.param_groups)

    # 3. Verify WSD schedule phases: warmup -> constant plateau -> decay
    sched = WSDScheduler(opt, max_lr=1e-2, min_lr=1e-3, warmup_steps=4, max_steps=20, decay_steps=6)
    lrs = [sched.step() for _ in range(20)]
    assert lrs[0] < lrs[3] == pytest.approx(1e-2)  # warmup reaches peak
    assert all(lr == pytest.approx(1e-2) for lr in lrs[4:14])  # stable plateau
    assert lrs[14] > lrs[19] >= 1e-3  # smooth decay

    # 4. Verify MuonAdamW decreases loss cleanly on synthetic sequence
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = model(x, labels=x).loss
        assert loss is not None
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


def test_sharded_streaming_memmap_and_packed_sft_doc_ids(tmp_path: Path) -> None:
    corpus = tmp_path / "docs.jsonl"
    docs = [{"text": f"文档 {i}: Transformer with QK-Norm, Muon, and WSD training."} for i in range(50)]
    corpus.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs), encoding="utf-8")

    tok = train_bpe_tokenizer([corpus], output_dir=tmp_path / "tok", vocab_size=300, min_frequency=1)
    stats = prepare_pretrain_data(
        input_paths=[corpus],
        tokenizer_path=tmp_path / "tok",
        output_dir=tmp_path / "shards",
        val_ratio=0.1,
        shard_size_tokens=300,
    )
    assert stats["train"]["num_shards"] >= 2

    ds = ShardedMemmapDataset(
        tmp_path / "shards" / "train_manifest.json",
        seq_len=64,
        isolate_documents=True,
    )
    sample = ds[0]
    assert "doc_ids" in sample
    assert sample["doc_ids"].shape == (64,)
    assert int(sample["doc_ids"].max().item()) >= 1  # multiple documents packed in one window

    # Packed SFT preserves doc_ids in collator
    sft_path = tmp_path / "sft.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "1+1=?"}, {"role": "assistant", "content": "2"}]},
        {"messages": [{"role": "user", "content": "2+2=?"}, {"role": "assistant", "content": "4"}]},
    ]
    sft_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    sft_ds = SFTDataset(sft_path, tokenizer=tok, seq_len=256, pack_sequences=True)
    batch = SFTCollator(pad_token_id=tok.pad_token_id)([sft_ds[0]])
    assert "doc_ids" in batch
    assert int(batch["doc_ids"].max().item()) == 1


def test_grpo_verifier_loss_and_trainer_e2e(tmp_path: Path) -> None:
    verifier = MathFormatVerifier(format_bonus=0.2)
    r_good, info_good = verifier.score("<|think|>2+3=5</|think|> The answer is \\boxed{5}.", "5")
    r_no_fmt, _ = verifier.score("#### 5", "5")
    r_bad, info_bad = verifier.score("The answer is \\boxed{7}.", "5")
    assert r_good == pytest.approx(1.2) and info_good["accuracy"] == 1.0
    assert r_no_fmt == pytest.approx(1.0)
    assert r_bad == pytest.approx(0.0) and info_bad["accuracy"] == 0.0

    # Unit test grpo_loss numerical stability and zero KL when policy == ref
    logits = torch.randn(4, 10, 32, requires_grad=True)
    labels = torch.randint(0, 32, (4, 10))
    labels[:, :3] = -100
    pi_logps, mask = compute_per_token_logprobs(logits, labels)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    loss, metrics = grpo_loss(pi_logps, pi_logps.detach(), pi_logps.detach(), mask, adv)
    assert torch.isfinite(loss) and metrics["grpo/kl"] == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # End-to-end GRPOTrainer smoke test
    corpus = tmp_path / "tok.txt"
    corpus.write_text("Solve 2+2=4 <|think|>2+2=4</|think|> \\boxed{4}\n" * 20, encoding="utf-8")
    tok = train_bpe_tokenizer([corpus], output_dir=tmp_path / "tok", vocab_size=260, min_frequency=1)

    grpo_jsonl = tmp_path / "grpo.jsonl"
    grpo_rows = [
        {"prompt": "What is 2 + 2?", "answer": "4"},
        {"prompt": "What is 3 + 5?", "answer": "8"},
    ]
    grpo_jsonl.write_text("\n".join(json.dumps(r) for r in grpo_rows), encoding="utf-8")

    cfg = ModelConfig(
        name="tiny-grpo",
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        use_qk_norm=True,
    )
    train_cfg = TrainConfig(
        stage="grpo",
        output_dir=str(tmp_path / "ckpt_grpo"),
        seq_len=96,
        max_steps=2,
        batch_size=1,
        grpo_group_size=2,
        grpo_max_new_tokens=12,
        learning_rate=1e-4,
        min_lr=1e-5,
        warmup_steps=1,
        log_interval=1,
        save_interval=2,
        dtype="fp32",
    )
    dist_ctx = setup_distributed(dtype="fp32", device_override="cpu")
    res = GRPOTrainer(
        model=WangLLMForCausalLM(cfg),
        model_config=cfg,
        train_config=train_cfg,
        train_dataset=GRPODataset(grpo_jsonl),
        tokenizer=tok,
        dist_ctx=dist_ctx,
    ).train()
    assert res["final_step"] == 2
    assert (tmp_path / "ckpt_grpo" / "latest.pt").exists()


def test_trainer_with_muon_wsd_moe_mtp_and_doc_isolation(tmp_path: Path) -> None:
    corpus = tmp_path / "raw.jsonl"
    docs = [{"text": f"Sample {i}: Muon WSD MoE MTP pretraining test."} for i in range(40)]
    corpus.write_text("\n".join(json.dumps(d) for d in docs), encoding="utf-8")
    tok = train_bpe_tokenizer([corpus], output_dir=tmp_path / "tok", vocab_size=280, min_frequency=1)
    prepare_pretrain_data([corpus], tmp_path / "tok", tmp_path / "bin", val_ratio=0.1, deduplicate=False)

    cfg = ModelConfig(
        name="tiny-2026",
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_qk_norm=True,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        moe_intermediate_size=32,
        mtp_num_predict=2,
    )
    train_cfg = TrainConfig(
        stage="pretrain",
        output_dir=str(tmp_path / "ckpt_2026"),
        seq_len=32,
        isolate_documents=True,
        optimizer="muon",
        lr_scheduler="wsd",
        max_steps=8,
        batch_size=4,
        learning_rate=3e-3,
        muon_lr=6e-3,
        min_lr=3e-4,
        warmup_steps=2,
        log_interval=4,
        eval_interval=8,
        eval_steps=2,
        save_interval=8,
        dtype="fp32",
    )
    dist_ctx = setup_distributed(dtype="fp32", device_override="cpu")
    ds = ShardedMemmapDataset(tmp_path / "bin" / "train.bin", seq_len=32, isolate_documents=True)
    res = Trainer(
        model=WangLLMForCausalLM(cfg),
        model_config=cfg,
        train_config=train_cfg,
        train_dataset=ds,
        dist_ctx=dist_ctx,
    ).train()
    assert res["history"][-1]["train/loss"] < res["history"][0]["train/loss"]
    assert "train/mtp_loss" in res["history"][-1]
    assert "moe/max_load_ratio" in res["history"][-1]
