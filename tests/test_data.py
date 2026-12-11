"""Unit tests for BPE tokenizer, ChatML loss masking, Memmap, SFT, and DPO datasets."""

from __future__ import annotations

import json
from pathlib import Path

from wang_llm.data.dpo_dataset import DPOCollator, DPODataset
from wang_llm.data.preprocess import prepare_pretrain_data
from wang_llm.data.pretrain_dataset import MemmapMixtureDataset, MemmapPretrainDataset
from wang_llm.data.sft_dataset import SFTCollator, SFTDataset
from wang_llm.tokenizer.train_bpe import train_bpe_tokenizer


def _make_sample_tokenizer(tmp_path: Path):
    corpus = tmp_path / "corpus.txt"
    lines = [
        "大语言模型是从大量文本数据中学习语言规律的神经网络。",
        "Large language models learn next-token prediction with Transformers.",
        "def attention(q, k, v): return softmax(q @ k.T) @ v",
        "你好，我是基于 PyTorch 从零训练的助手。",
    ] * 25
    corpus.write_text("\n".join(lines), encoding="utf-8")
    return train_bpe_tokenizer([corpus], output_dir=tmp_path / "tok", vocab_size=400, min_frequency=1)


def test_bilingual_bpe_roundtrip_and_sft_loss_mask(tmp_path: Path) -> None:
    tok = _make_sample_tokenizer(tmp_path)
    assert tok.bos_token_id == 0
    assert tok.eos_token_id == 1
    assert tok.pad_token_id == 2

    sample = "你好 World! Transformer 架构。"
    assert tok.decode(tok.encode(sample), skip_special_tokens=True) == sample

    messages = [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "什么是 RoPE？"},
        {"role": "assistant", "content": "RoPE 是旋转位置编码。"},
        {"role": "user", "content": "简短总结"},
        {"role": "assistant", "content": "用于注入相对位置信息。"},
    ]
    input_ids, labels = tok.encode_chat_for_sft(messages)
    assert len(input_ids) == len(labels)

    # Decode ONLY supervised tokens (labels != -100) and confirm prompt/user text is absent
    supervised_ids = [t for t in labels if t != -100]
    supervised_text = tok.decode(supervised_ids, skip_special_tokens=True)
    assert "RoPE 是旋转位置编码。" in supervised_text
    assert "用于注入相对位置信息。" in supervised_text
    assert "什么是 RoPE" not in supervised_text
    assert "你是一个有帮助的助手" not in supervised_text


def test_pretrain_memmap_and_mixture(tmp_path: Path) -> None:
    _make_sample_tokenizer(tmp_path)
    raw = tmp_path / "raw.jsonl"
    with open(raw, "w", encoding="utf-8") as f:
        for i in range(40):
            rec = {"text": f"样本编号 {i}: Transformer models predict the next token accurately."}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = prepare_pretrain_data(
        input_paths=[raw],
        tokenizer_path=tmp_path / "tok",
        output_dir=tmp_path / "bin",
        val_ratio=0.1,
        min_chars=5,
    )
    assert stats["train"]["num_tokens"] > 100
    assert "val" in stats

    ds = MemmapPretrainDataset(tmp_path / "bin" / "train.bin", seq_len=16)
    item = ds[0]
    assert item["input_ids"].shape == (16,)
    assert (item["input_ids"] == item["labels"]).all()

    mix = MemmapMixtureDataset(
        sources=[(tmp_path / "bin" / "train.bin", 0.7), (tmp_path / "bin" / "val.bin", 0.3)],
        seq_len=16,
        virtual_size=10,
    )
    assert len(mix) == 10
    assert mix[0]["input_ids"].shape == (16,)


def test_sft_and_dpo_datasets_and_collators(tmp_path: Path) -> None:
    tok = _make_sample_tokenizer(tmp_path)

    sft_path = tmp_path / "sft.jsonl"
    sft_rows = [
        {
            "messages": [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！请问有什么可以帮你？"},
            ]
        },
        {
            "instruction": "解释 RMSNorm",
            "output": "RMSNorm 通过均方根对激活值做归一化。",
        },
    ]
    sft_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows),
        encoding="utf-8",
    )

    sft_ds = SFTDataset(sft_path, tokenizer=tok, seq_len=128, pack_sequences=False)
    assert len(sft_ds) == 2
    batch = SFTCollator(pad_token_id=tok.pad_token_id)([sft_ds[0], sft_ds[1]])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape

    packed_ds = SFTDataset(sft_path, tokenizer=tok, seq_len=256, pack_sequences=True)
    assert len(packed_ds) == 1

    dpo_path = tmp_path / "dpo.jsonl"
    dpo_rows = [
        {
            "prompt": "什么是深度学习？",
            "chosen": "深度学习是基于多层神经网络的表征学习方法。",
            "rejected": "不知道。",
        },
        {
            "prompt": "Say hello.",
            "chosen": "Hello! How can I assist you today?",
            "rejected": "no.",
        },
    ]
    dpo_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows),
        encoding="utf-8",
    )
    dpo_ds = DPODataset(dpo_path, tokenizer=tok, seq_len=128)
    dpo_batch = DPOCollator(pad_token_id=tok.pad_token_id)([dpo_ds[0], dpo_ds[1]])
    assert dpo_batch["chosen_input_ids"].shape[0] == 2
    assert dpo_batch["rejected_input_ids"].shape[0] == 2
