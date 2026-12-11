# wang-llm

一套**从零开始、端到端、透明可控**的纯 PyTorch 大语言模型（LLM）训练与推理框架，覆盖：

**Tokenizer 训练 → 数据清洗与 Memmap 打包 → 预训练（Pre-training） → 监督微调（SFT） → 偏好对齐（DPO） → 评测（PPL） → KV-Cache 流式推理与 OpenAI API → HuggingFace 格式导出**

---

## 核心特性

- **现代主流架构**：Llama-3 / Qwen-2.5 风格 Decoder-Only Transformer（`RMSNorm` + `RoPE` + `GQA` + PyTorch `SDPA/FlashAttention` + `SwiGLU` + 可选 Weight Tying）。
- **无黑盒封装**：所有核心模块均在 `src/wang_llm/` 下清晰实现，开箱可读、便于研究和二次魔改。
- **一套代码多硬件运行**：自动适配 `CPU`、`Apple Silicon MPS`（Mac 本地调试）和 `CUDA 单卡 / 多卡 DDP / FSDP`（`torchrun` 拉起）。
- **端到端对齐与部署**：支持 ChatML 多轮对话精确 Assistant-only Loss Mask、Sequence Packing、DPO 偏好对齐、静态 KV-Cache 流式推理、OpenAI 兼容 HTTP API，以及无损导出为 HuggingFace `LlamaForCausalLM` (`model.safetensors`)。

---

## 环境安装

推荐使用 [`uv`](https://docs.astral.sh/uv/)：

```bash
# 基础训练与开发测试依赖
uv sync --extra dev

# 如需 OpenAI 兼容 API 服务 / TensorBoard / WandB / HuggingFace 生态
uv sync --extra dev --extra serve --extra logging
```

---

## 预置模型规模（`configs/model/`）

| 配置文件 | 参数量 (约) | 维度 / 层数 / Heads (KV) | 词表 | 上下文 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano.yaml` | ~25M | `512 / 6 / 8 (2)` | 16K | 1024 | Mac (MPS) / CPU 本地全链路验证 |
| `small.yaml` | ~125M | `768 / 16 / 12 (4)` | 32K | 2048 | 单张 RTX 4090 / A100 |
| `medium.yaml` | ~500M | `1280 / 24 / 20 (4)` | 32K | 2048 | 单张 A100 / 多张 4090 |
| `1b.yaml` | ~1.1B | `2048 / 22 / 16 (4)` | 32K | 4096 | 多卡 A100 / H100 (DDP / FSDP) |

---

## 端到端使用流程

### 0. 一键拉取开源中英小语料（推荐起步）

内置脚本支持通过 HTTP Range 多偏移流式采样，无需下载数 GB 全量文件即可快速获取 MiniMind 中文预训练/SFT/DPO + TinyStories 英文子集（国内环境可加 `--hf-endpoint https://hf-mirror.com`）：

```bash
uv run python scripts/download_data.py \
  --zh-pretrain-mb 8 --en-pretrain-mb 4 --sft-mb 4 --dpo-mb 1
```

> Mac Apple Silicon（MPS）上可直接配套使用 `configs/train/demo_mps_pretrain.yaml`、`demo_mps_sft.yaml`、`demo_mps_dpo.yaml` 在 3~4 分钟内跑通完整闭环。

### 1. 训练 Byte-level BPE Tokenizer（中英双语）

支持 `.txt`、`.jsonl`（默认读取 `text` 字段）或目录：

```bash
uv run python scripts/train_tokenizer.py \
  --input data/raw/pretrain.jsonl \
  --output-dir data/tokenizer \
  --vocab-size 16384
```

### 2. 预处理与打包预训练语料（Memmap `.bin`）

```bash
uv run python scripts/prepare_data.py \
  --input data/raw/pretrain.jsonl \
  --tokenizer data/tokenizer \
  --output-dir data/processed \
  --val-ratio 0.02
```

### 3. 预训练（Pre-training）

本地 Mac (MPS) / 单卡：

```bash
uv run python scripts/pretrain.py \
  --model-config configs/model/nano.yaml \
  --train-config configs/train/pretrain.yaml
```

云端多卡 GPU（DDP / FSDP）：

```bash
uv run torchrun --standalone --nproc_per_node=4 scripts/pretrain.py \
  --model-config configs/model/medium.yaml \
  --train-config configs/train/pretrain.yaml \
  --dtype bf16
```

断点续训：

```bash
uv run python scripts/pretrain.py \
  --model-config configs/model/nano.yaml \
  --train-config configs/train/pretrain.yaml \
  --resume-from checkpoints/pretrain/latest.pt
```

### 4. 监督微调（SFT）

准备 JSONL 对话数据（每行 `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`，也兼容 Alpaca `instruction/output` 和 ShareGPT `conversations` 格式）：

```bash
uv run python scripts/sft.py \
  --train-config configs/train/sft.yaml \
  --init-from checkpoints/pretrain/latest.pt \
  --tokenizer data/tokenizer
```

### 5. 偏好对齐（DPO）

准备偏好对 JSONL（每行 `{"prompt": "...", "chosen": "...", "rejected": "..."}`）：

```bash
uv run python scripts/dpo.py \
  --train-config configs/train/dpo.yaml \
  --init-from checkpoints/sft/latest.pt \
  --tokenizer data/tokenizer
```

### 6. 评测、流式对话与 API 服务

```bash
# 验证集 Perplexity (PPL) 评测
uv run python scripts/eval.py \
  --checkpoint checkpoints/pretrain/latest.pt \
  --data data/processed/val.bin

# 交互式 CLI 流式对话
uv run python scripts/chat.py \
  --checkpoint checkpoints/dpo/latest.pt \
  --tokenizer data/tokenizer \
  --mode cli

# 启动 OpenAI 兼容 HTTP API (/v1/chat/completions)
uv run python scripts/chat.py \
  --checkpoint checkpoints/dpo/latest.pt \
  --tokenizer data/tokenizer \
  --mode api --port 8000
```

### 7. 导出为 HuggingFace 格式（兼容 `transformers` / `llama.cpp`）

```bash
uv run python scripts/export_hf.py \
  --checkpoint checkpoints/dpo/latest.pt \
  --tokenizer data/tokenizer \
  --output-dir outputs/wang-llm-hf
```

---

## 运行测试套件

```bash
uv run pytest
```
