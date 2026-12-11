"""End-to-end smoke test covering Tokenizer -> Pretrain -> Resume -> SFT -> DPO -> Eval -> Chat -> HF Export."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file

from wang_llm.data.dpo_dataset import DPOCollator, DPODataset
from wang_llm.data.preprocess import prepare_pretrain_data
from wang_llm.data.pretrain_dataset import MemmapPretrainDataset
from wang_llm.data.sft_dataset import SFTCollator, SFTDataset
from wang_llm.eval.export_hf import export_checkpoint_to_hf
from wang_llm.eval.perplexity import evaluate_perplexity
from wang_llm.inference.generator import GenerationConfig, TextGenerator
from wang_llm.model.config import ModelConfig
from wang_llm.model.transformer import WangLLMForCausalLM
from wang_llm.tokenizer.train_bpe import train_bpe_tokenizer
from wang_llm.training.checkpoint import load_model_from_checkpoint
from wang_llm.training.config import TrainConfig
from wang_llm.training.distributed import seed_everything, setup_distributed
from wang_llm.training.trainer import DPOTrainer, Trainer


def test_full_end_to_end_pipeline(tmp_path: Path) -> None:
    dist_ctx = setup_distributed(dtype="fp32", device_override="cpu")
    seed_everything(42)

    # 1. Train bilingual BPE tokenizer
    raw_pt = tmp_path / "pretrain.jsonl"
    pt_docs = [
        {"text": f"第{i}条语料：大语言模型通过预测下一个词来学习世界知识与代码推理。Transformer uses RoPE and GQA."}
        for i in range(60)
    ]
    raw_pt.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in pt_docs), encoding="utf-8")

    tok_dir = tmp_path / "tokenizer"
    tok = train_bpe_tokenizer([raw_pt], output_dir=tok_dir, vocab_size=400, min_frequency=1)

    # 2. Prepare binary memmap pretraining shards
    bin_dir = tmp_path / "bin"
    prepare_pretrain_data(
        input_paths=[raw_pt],
        tokenizer_path=tok_dir,
        output_dir=bin_dir,
        val_ratio=0.15,
        min_chars=5,
        deduplicate=False,
    )

    model_cfg = ModelConfig(
        name="wang-llm-smoke",
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )

    # 3. Pre-training (steps 1..15)
    pt_dir = tmp_path / "ckpt_pt"
    pt_train_ds = MemmapPretrainDataset(bin_dir / "train.bin", seq_len=32)
    pt_val_ds = MemmapPretrainDataset(bin_dir / "val.bin", seq_len=32)
    pt_cfg = TrainConfig(
        stage="pretrain",
        output_dir=str(pt_dir),
        seq_len=32,
        max_steps=15,
        batch_size=4,
        grad_accum_steps=1,
        learning_rate=3e-3,
        min_lr=3e-4,
        warmup_steps=3,
        log_interval=5,
        eval_interval=15,
        eval_steps=2,
        save_interval=15,
        dtype="fp32",
    )
    pt_res = Trainer(
        model=WangLLMForCausalLM(model_cfg),
        model_config=model_cfg,
        train_config=pt_cfg,
        train_dataset=pt_train_ds,
        val_dataset=pt_val_ds,
        dist_ctx=dist_ctx,
    ).train()

    assert pt_res["history"][-1]["train/loss"] < pt_res["history"][0]["train/loss"]
    assert (pt_dir / "latest.pt").exists()

    # 3b. Resume pre-training (steps 16..20)
    pt_resume_cfg = TrainConfig(**{**pt_cfg.to_dict(), "max_steps": 20, "resume_from": str(pt_dir / "latest.pt")})
    pt_res2 = Trainer(
        model=WangLLMForCausalLM(model_cfg),
        model_config=model_cfg,
        train_config=pt_resume_cfg,
        train_dataset=pt_train_ds,
        val_dataset=pt_val_ds,
        dist_ctx=dist_ctx,
    ).train()
    assert pt_res2["final_step"] == 20
    assert len(pt_res2["history"]) == 5

    # 4. SFT from pretrained checkpoint
    sft_jsonl = tmp_path / "sft.jsonl"
    sft_rows = [
        {
            "messages": [
                {"role": "user", "content": "什么是大语言模型？"},
                {"role": "assistant", "content": "大语言模型是通过预训练和微调得到的神经网络。"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is GQA?"},
                {"role": "assistant", "content": "GQA stands for Grouped-Query Attention."},
            ]
        },
    ] * 8
    sft_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows),
        encoding="utf-8",
    )
    sft_dir = tmp_path / "ckpt_sft"
    sft_ds = SFTDataset(sft_jsonl, tokenizer=tok, seq_len=64)
    sft_cfg = TrainConfig(
        stage="sft",
        init_from=str(pt_dir / "latest.pt"),
        output_dir=str(sft_dir),
        seq_len=64,
        max_steps=10,
        batch_size=4,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        log_interval=5,
        eval_interval=10,
        eval_steps=2,
        save_interval=10,
        dtype="fp32",
    )
    sft_res = Trainer(
        model=WangLLMForCausalLM(model_cfg),
        model_config=model_cfg,
        train_config=sft_cfg,
        train_dataset=sft_ds,
        val_dataset=sft_ds,
        dist_ctx=dist_ctx,
        collate_fn=SFTCollator(pad_token_id=tok.pad_token_id),
    ).train()
    assert sft_res["history"][-1]["train/loss"] < sft_res["history"][0]["train/loss"]
    assert (sft_dir / "latest.pt").exists()

    # 5. DPO alignment from SFT checkpoint
    dpo_jsonl = tmp_path / "dpo.jsonl"
    dpo_rows = [
        {
            "prompt": "什么是大语言模型？",
            "chosen": "大语言模型是通过预训练和微调得到的神经网络。",
            "rejected": "我不知道。",
        },
        {
            "prompt": "What is GQA?",
            "chosen": "GQA stands for Grouped-Query Attention.",
            "rejected": "No idea.",
        },
    ] * 4
    dpo_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows),
        encoding="utf-8",
    )
    dpo_dir = tmp_path / "ckpt_dpo"
    dpo_ds = DPODataset(dpo_jsonl, tokenizer=tok, seq_len=64)
    dpo_cfg = TrainConfig(
        stage="dpo",
        init_from=str(sft_dir / "latest.pt"),
        output_dir=str(dpo_dir),
        seq_len=64,
        max_steps=6,
        batch_size=2,
        learning_rate=5e-4,
        min_lr=5e-5,
        warmup_steps=1,
        dpo_beta=0.1,
        log_interval=3,
        eval_interval=6,
        eval_steps=2,
        save_interval=6,
        dtype="fp32",
    )
    dpo_res = DPOTrainer(
        model=WangLLMForCausalLM(model_cfg),
        model_config=model_cfg,
        train_config=dpo_cfg,
        train_dataset=dpo_ds,
        val_dataset=dpo_ds,
        dist_ctx=dist_ctx,
        collate_fn=DPOCollator(pad_token_id=tok.pad_token_id),
    ).train()
    assert dpo_res["history"][-1]["dpo/reward_margin"] > 0.0
    assert (dpo_dir / "latest.pt").exists()

    # 6. Perplexity Evaluation
    trained_model, _ = load_model_from_checkpoint(dpo_dir / "latest.pt", device="cpu")
    ppl_metrics = evaluate_perplexity(trained_model, bin_dir / "val.bin", seq_len=32, batch_size=2)
    assert ppl_metrics["ppl"] > 1.0

    # 7. Streaming Inference with KV-Cache
    gen = TextGenerator(model=trained_model, tokenizer=tok, device="cpu")
    reply = gen.chat(
        [{"role": "user", "content": "什么是大语言模型？"}],
        cfg=GenerationConfig(max_new_tokens=16, temperature=0.0),
    )
    assert isinstance(reply, str) and len(reply) > 0

    # 8. Export to HuggingFace LlamaForCausalLM format
    hf_dir = export_checkpoint_to_hf(
        checkpoint_path=dpo_dir / "latest.pt",
        output_dir=tmp_path / "hf_export",
        tokenizer_path=tok_dir,
    )
    assert (hf_dir / "config.json").exists()
    assert (hf_dir / "tokenizer.json").exists()
    hf_weights = load_file(str(hf_dir / "model.safetensors"))
    assert "model.embed_tokens.weight" in hf_weights
    assert "model.layers.0.self_attn.q_proj.weight" in hf_weights
    assert "model.layers.1.mlp.gate_proj.weight" in hf_weights
    assert "lm_head.weight" in hf_weights
