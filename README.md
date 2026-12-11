# wang-llm

一套**从零开始、端到端、对齐 2026 前沿范式**的纯 PyTorch 大语言模型（LLM）训练与推理框架，覆盖：

**语料下载 → Tokenizer 训练 → 流式多 Shard 打包 → 预训练（Pre-training） → 监督微调（SFT） → 偏好对齐（DPO） → 推理强化学习（GRPO / RLVR） → 评测（PPL） → KV-Cache 流式推理与 OpenAI API → HuggingFace 格式导出**

---

## 核心特性（2026 前沿对齐）

- **现代主干与 2026 前沿架构（对齐 DeepSeek-V4 / V4.1 & Qwen3）**：
  - 基础组件：Pre-Norm `RMSNorm` + `RoPE` + `GQA` + PyTorch `SDPA / FlashAttention` + `SwiGLU` + 可选 Weight Tying。
  - **mHC（Manifold-Constrained Hyper-Connections）**（DeepSeek-V4）：多流并行残差 + **Sinkhorn-Knopp 双随机矩阵流形投影**（保证 $\|\mathbf{H}_{\text{res}}\|_2 \le 1$，彻底解决超连接深层梯度爆炸）。
  - **Engram 条件记忆**（DeepSeek-V4）：$O(1)$ 多头素数哈希 N-gram 查表记忆 + 上下文 Sigmoid 门控 + 因果深度可分离 `Conv1d`，将静态知识记忆从 MoE 算力中卸载（完整支持 KV-Cache 无损增量推理）。
  - **DSA 稀疏注意力**（DeepSeek-V3.2 / V4）：轻量级 ReLU **Lightning Indexer** 动态筛选 Top-K 历史 Token，将超长上下文注意力复杂度降至 $O(L \cdot K)$。
  - **QK-Norm**（Qwen3 / Gemma-3）：在 RoPE 之前对 Q/K 做 per-head RMSNorm，显著提升高学习率稳定性。
  - **细粒度 MoE + 无辅助损失负载均衡**（DeepSeek-V3/V4）：Shared Expert + Top-K Routed Experts 与非梯度动态偏置均衡。
  - **MTP（Multi-Token Prediction）**（DeepSeek-V3/V4）：多步未来 Token 辅助预测头。
  - **文档边界隔离 Packing**：通过 `doc_ids` 精确屏蔽跨文档注意力并按文档重置 RoPE 位置编码。
- **前沿优化器与调度器**：
  - **Muon + AdamW 混合优化器**（Keller Jordan / Kimi K2 Moonlight 配方）：隐藏层 2D 矩阵权重使用 5 步 Newton-Schulz 正交化 + RMS 对齐缩放，Embedding/Norm 使用 AdamW。
  - **WSD（Warmup-Stable-Decay）调度器**：支持持续预训练平台期与最后阶段高质量数据退火（`1-sqrt` / `cosine`）。
- **完整后训练与推理强化学习**：
  - **SFT**：ChatML 多轮模板 + 精确 Assistant-only Loss Mask + 文档隔离 Sequence Packing。
  - **DPO**：偏好对直接优化与冻结参考策略。
  - **GRPO / RLVR**（DeepSeek-R1 范式）：在线 KV-Cache 组采样 + 可插拔数学/精确匹配/格式验证器（激活 `<|think|>...</|think|>` 推理链）+ PPO-Clip + 无偏 Schulman KL 惩罚。
- **一套代码多端运行**：自动适配 `CPU`、`Apple Silicon MPS`、`CUDA 单卡 / 多卡 DDP / FSDP`，支持流式多 Shard 大数据预处理（10B+ tokens 恒定内存）以及无损导出为 HuggingFace `LlamaForCausalLM` / `Qwen3ForCausalLM`（`model.safetensors`）。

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

| 配置文件 | 参数量 (约) | 架构特性 | 词表 | 上下文 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano.yaml` | ~25M | Dense + GQA + RoPE + SwiGLU | 16K | 1024 | Mac (MPS) / CPU 快速验证 |
| `nano_2026.yaml` | ~30M (~17M 激活) | QK-Norm + DeepSeek MoE + MTP | 16K | 1024 | Mac (MPS) 体验 MoE + MTP |
| `nano_v4.yaml` | ~35M | **DeepSeek-V4 全家桶（mHC + Engram + DSA + MoE + MTP + QK-Norm）** | 16K | 1024 | Mac (MPS) 体验 V4/V4.1 核心架构 |
| `small.yaml` | ~125M | Dense + GQA | 32K | 2048 | 单张 RTX 4090 / A100 |
| `medium.yaml` | ~500M | Dense + GQA | 32K | 2048 | 单张 A100 / 多张 4090 |
| `1b.yaml` | ~1.1B | Dense + GQA (Llama-style) | 32K | 4096 | 多卡 A100 / H100 (DDP / FSDP) |
| `1.5b.yaml` | ~1.51B | **Qwen3-style QK-Norm + MTP** | 64K | 4096 | 多卡 A100 / H100 FSDP 严肃训练 |

---

## 端到端使用流程

### 0. 一键拉取开源中英小语料（推荐起步）

支持通过 HTTP Range 多偏移流式采样，无需下载数 GB 全量文件即可拉取 MiniMind（中文 Pretrain / SFT / DPO）+ TinyStories（英文 Pretrain）紧凑子集（国内可加 `--hf-endpoint https://hf-mirror.com`）：

```bash
uv run python scripts/download_data.py \
  --zh-pretrain-mb 8 --en-pretrain-mb 4 --sft-mb 4 --dpo-mb 1
```

> Mac Apple Silicon（MPS）可配套 `configs/train/demo_mps_pretrain.yaml`、`demo_mps_sft.yaml`、`demo_mps_dpo.yaml` 在 3~4 分钟内跑通完整闭环。

### 1. 训练 Byte-level BPE Tokenizer（中英双语）

```bash
uv run python scripts/train_tokenizer.py \
  --input data/raw/pretrain_bilingual.jsonl \
  --output-dir data/tokenizer \
  --vocab-size 16384
```

### 2. 预处理与打包预训练语料（支持流式多 Shard）

```bash
# 小语料单文件模式
uv run python scripts/prepare_data.py \
  --input data/raw/pretrain_bilingual.jsonl \
  --tokenizer data/tokenizer \
  --output-dir data/processed \
  --val-ratio 0.02

# 大语料流式分片模式（每 1 亿 tokens 一个 shard + manifest.json，低内存占用）
uv run python scripts/prepare_data.py \
  --input data/raw/ \
  --tokenizer data/tokenizer \
  --output-dir data/processed_sharded \
  --shard-size-tokens 100000000
```

### 3. 预训练（Pre-training）

```bash
# DeepSeek-V4 全家桶（mHC + Engram + DSA + QK-Norm + MoE + MTP + Muon + WSD + 文档边界隔离）
uv run python scripts/pretrain.py \
  --model-config configs/model/nano_v4.yaml \
  --train-config configs/train/pretrain_2026.yaml

# 云端多卡 GPU 1.5B FSDP 训练
uv run torchrun --standalone --nproc_per_node=8 scripts/pretrain.py \
  --model-config configs/model/1.5b.yaml \
  --train-config configs/train/pretrain_1.5b_fsdp.yaml
```

### 4. 监督微调（SFT）

```bash
uv run python scripts/sft.py \
  --train-config configs/train/sft.yaml \
  --init-from checkpoints/pretrain/latest.pt \
  --tokenizer data/tokenizer
```

### 5. 偏好对齐（DPO）与推理强化学习（GRPO / RLVR）

```bash
# DPO 偏好对齐
uv run python scripts/dpo.py \
  --train-config configs/train/dpo.yaml \
  --init-from checkpoints/sft/latest.pt \
  --tokenizer data/tokenizer

# GRPO / RLVR 可验证奖励推理强化学习（JSONL 每行 {"prompt": "...", "answer": "..."}）
uv run python scripts/grpo.py \
  --train-config configs/train/grpo.yaml \
  --init-from checkpoints/sft/latest.pt \
  --tokenizer data/tokenizer
```

### 6. 评测、流式对话、OpenAI API 与 HuggingFace 导出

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

# OpenAI 兼容 HTTP API (/v1/chat/completions)
uv run python scripts/chat.py \
  --checkpoint checkpoints/dpo/latest.pt \
  --tokenizer data/tokenizer \
  --mode api --port 8000

# 导出为 HuggingFace LlamaForCausalLM / Qwen3ForCausalLM (model.safetensors)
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
