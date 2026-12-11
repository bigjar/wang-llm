"""GRPO / RLVR (Reinforcement Learning with Verifiable Rewards) trainer and verifiers."""

from __future__ import annotations

import copy
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import torch
from torch.utils.data import Dataset

from wang_llm.inference.generator import GenerationConfig, TextGenerator
from wang_llm.model.config import ModelConfig
from wang_llm.model.transformer import WangLLMForCausalLM
from wang_llm.tokenizer.wrapper import THINK_END_TOKEN, THINK_START_TOKEN, WangTokenizer
from wang_llm.training.checkpoint import load_checkpoint, save_checkpoint
from wang_llm.training.config import TrainConfig
from wang_llm.training.distributed import DistributedContext, unwrap_model, wrap_model_distributed
from wang_llm.training.logger import TrainingLogger
from wang_llm.training.losses import compute_per_token_logprobs, grpo_loss
from wang_llm.training.optimizer import build_optimizer, build_scheduler

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_THINK_RE = re.compile(
    re.escape(THINK_START_TOKEN) + r".+?" + re.escape(THINK_END_TOKEN),
    flags=re.DOTALL,
)


class RewardVerifier(Protocol):
    """Protocol for rule-based / verifiable reward scoring."""

    def score(self, completion: str, ground_truth: str) -> tuple[float, dict[str, float]]:
        ...


def _normalize_number(text: str) -> str:
    cleaned = text.strip().replace(",", "").replace("$", "").strip()
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return cleaned.lower()


def extract_math_answer(text: str) -> str | None:
    """Extract final answer from `\\boxed{...}`, `#### ...`, or trailing number."""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return _normalize_number(boxed[-1])
    hashed = _HASH_ANS_RE.findall(text)
    if hashed:
        return _normalize_number(hashed[-1])
    nums = _NUMBER_RE.findall(text)
    if nums:
        return _normalize_number(nums[-1])
    return None


class MathFormatVerifier:
    """DeepSeek-R1 style verifiable reward: exact math answer + `<|think|>...</|think|>` format."""

    def __init__(self, format_bonus: float = 0.2) -> None:
        self.format_bonus = format_bonus

    def score(self, completion: str, ground_truth: str) -> tuple[float, dict[str, float]]:
        pred = extract_math_answer(completion)
        gold = _normalize_number(ground_truth)
        acc = 1.0 if (pred is not None and pred == gold) else 0.0
        fmt = self.format_bonus if _THINK_RE.search(completion) else 0.0
        return acc + fmt, {"accuracy": acc, "format": fmt}


class ExactMatchVerifier:
    """Exact normalized answer match verifier with optional `<|think|>` format bonus."""

    def __init__(self, format_bonus: float = 0.2) -> None:
        self.format_bonus = format_bonus

    def score(self, completion: str, ground_truth: str) -> tuple[float, dict[str, float]]:
        # Strip reasoning block before comparing final answer
        answer_part = _THINK_RE.sub("", completion).strip()
        boxed = _BOXED_RE.findall(answer_part)
        candidate = boxed[-1].strip() if boxed else answer_part
        acc = 1.0 if candidate.lower() == ground_truth.strip().lower() else 0.0
        fmt = self.format_bonus if _THINK_RE.search(completion) else 0.0
        return acc + fmt, {"accuracy": acc, "format": fmt}


class CallableVerifier:
    """Wrap any custom Python function `(completion, ground_truth) -> float`."""

    def __init__(self, fn: Callable[[str, str], float]) -> None:
        self.fn = fn

    def score(self, completion: str, ground_truth: str) -> tuple[float, dict[str, float]]:
        r = float(self.fn(completion, ground_truth))
        return r, {"accuracy": 1.0 if r > 0 else 0.0}


def build_verifier(name: str) -> RewardVerifier:
    name = name.lower()
    if name == "math":
        return MathFormatVerifier()
    if name == "exact":
        return ExactMatchVerifier()
    raise ValueError(f"Unknown grpo_verifier: {name!r}. Expected 'math' or 'exact'.")


class GRPODataset(Dataset):
    """Prompt + verifiable ground-truth answer dataset for RLVR / GRPO."""

    def __init__(self, jsonl_path: str | Path) -> None:
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"GRPO dataset file not found: {path}")
        self.records: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                prompt = rec.get("prompt") or rec.get("question")
                answer = rec.get("answer") if "answer" in rec else rec.get("ground_truth")
                if prompt is None or answer is None:
                    continue
                self.records.append({"prompt": prompt, "answer": str(answer)})
        if not self.records:
            raise ValueError(f"No valid GRPO records found in {path}.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


class GRPOTrainer:
    """Group Relative Policy Optimization trainer for verifiable reasoning (RLVR)."""

    def __init__(
        self,
        model: WangLLMForCausalLM,
        model_config: ModelConfig,
        train_config: TrainConfig,
        train_dataset: GRPODataset,
        tokenizer: WangTokenizer,
        dist_ctx: DistributedContext,
        verifier: RewardVerifier | None = None,
        system_prompt: str = (
            "Solve the user's question step by step inside <|think|>...</|think|>, "
            "then provide the final answer inside \\boxed{}."
        ),
    ) -> None:
        self.model_config = model_config
        self.cfg = train_config
        self.train_dataset = train_dataset
        self.tokenizer = tokenizer
        self.dist_ctx = dist_ctx
        self.verifier = verifier or build_verifier(self.cfg.grpo_verifier)
        self.system_prompt = system_prompt

        if self.cfg.grad_checkpointing:
            model.set_gradient_checkpointing(True)
        if self.cfg.init_from and not self.cfg.resume_from:
            load_checkpoint(self.cfg.init_from, model, map_location="cpu", weights_only_init=True)

        self.model = wrap_model_distributed(
            model, dist_ctx=dist_ctx, strategy=self.cfg.distributed_strategy
        )
        self.ref_model = copy.deepcopy(unwrap_model(self.model)).to(dist_ctx.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.optimizer = build_optimizer(
            self.model,
            learning_rate=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
            beta1=self.cfg.beta1,
            beta2=self.cfg.beta2,
            device_type=dist_ctx.device.type,
            optimizer_type=self.cfg.optimizer,
            muon_lr=self.cfg.muon_lr,
            muon_momentum=self.cfg.muon_momentum,
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            scheduler_type=self.cfg.lr_scheduler,
            max_lr=self.cfg.learning_rate,
            min_lr=self.cfg.min_lr,
            warmup_steps=self.cfg.warmup_steps,
            max_steps=self.cfg.max_steps,
            wsd_decay_steps=self.cfg.wsd_decay_steps,
            wsd_decay_type=self.cfg.wsd_decay_type,
        )

        self.start_step = 0
        if self.cfg.resume_from:
            ckpt = load_checkpoint(
                self.cfg.resume_from,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                map_location=dist_ctx.device,
            )
            self.start_step = int(ckpt.get("step", 0))

        self.logger = TrainingLogger(
            output_dir=self.cfg.output_dir,
            backend=self.cfg.log_backend,
            is_main_process=dist_ctx.is_main_process,
            project=self.cfg.wandb_project,
            run_name=self.cfg.run_name,
            config={"model": model_config.to_dict(), "train": train_config.to_dict()},
        )

    def _encode_prompt(self, prompt: str | list[dict[str, str]]) -> list[int]:
        if isinstance(prompt, str):
            msgs = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
        else:
            msgs = prompt
        rendered = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
        return self.tokenizer.encode(rendered)

    @torch.no_grad()
    def _rollout_group(
        self,
        prompt_ids: list[int],
        answer: str,
    ) -> tuple[list[list[int]], list[list[int]], list[float], list[float]]:
        """Sample G completions with KV-Cache and score each with the verifiable reward."""
        base_model = unwrap_model(self.model)
        assert isinstance(base_model, WangLLMForCausalLM)
        base_model.eval()
        generator = TextGenerator(base_model, self.tokenizer, device=self.dist_ctx.device)
        gen_cfg = GenerationConfig(
            max_new_tokens=self.cfg.grpo_max_new_tokens,
            temperature=self.cfg.grpo_temperature,
            top_p=self.cfg.grpo_top_p,
            top_k=50,
            repetition_penalty=1.0,
        )

        full_seqs: list[list[int]] = []
        labels_list: list[list[int]] = []
        rewards: list[float] = []
        accs: list[float] = []

        max_len = self.cfg.seq_len
        for _ in range(self.cfg.grpo_group_size):
            comp_ids = list(generator.stream_token_ids(prompt_ids, cfg=gen_cfg))
            if not comp_ids:
                comp_ids = [self.tokenizer.eos_token_id]
            comp_text = self.tokenizer.decode(comp_ids, skip_special_tokens=False)
            reward, info = self.verifier.score(comp_text, answer)

            seq = (prompt_ids + comp_ids)[:max_len]
            prompt_len = min(len(prompt_ids), len(seq))
            labels = [-100] * prompt_len + seq[prompt_len:]
            full_seqs.append(seq)
            labels_list.append(labels)
            rewards.append(reward)
            accs.append(float(info.get("accuracy", 0.0)))

        return full_seqs, labels_list, rewards, accs

    def _collate_rollouts(
        self,
        seqs: list[list[int]],
        labels_list: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        bsz = len(seqs)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.dist_ctx.device)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=self.dist_ctx.device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.dist_ctx.device)
        for i, (s, labs) in enumerate(zip(seqs, labels_list)):
            n = len(s)
            input_ids[i, :n] = torch.tensor(s, dtype=torch.long, device=self.dist_ctx.device)
            labels[i, :n] = torch.tensor(labs, dtype=torch.long, device=self.dist_ctx.device)
            attn_mask[i, :n] = 1
        return input_ids, labels, attn_mask

    def train(self) -> dict[str, Any]:
        """Run online GRPO rollout + policy optimization steps."""
        base_model = unwrap_model(self.model)
        self.logger.info(
            f"Starting GRPO (RLVR) | model={self.model_config.name} "
            f"({base_model.num_parameters() / 1e6:.2f}M params) | "
            f"group_size={self.cfg.grpo_group_size} | kl_coef={self.cfg.grpo_kl_coef} | "
            f"device={self.dist_ctx.device}"
        )

        history: list[dict[str, float]] = []
        n_records = len(self.train_dataset)

        for step in range(self.start_step + 1, self.cfg.max_steps + 1):
            t0 = time.perf_counter()
            all_seqs: list[list[int]] = []
            all_labels: list[list[int]] = []
            all_advantages: list[float] = []
            all_rewards: list[float] = []
            all_accs: list[float] = []

            for b in range(self.cfg.batch_size):
                rec = self.train_dataset[((step - 1) * self.cfg.batch_size + b) % n_records]
                prompt_ids = self._encode_prompt(rec["prompt"])
                seqs, labs, rewards, accs = self._rollout_group(prompt_ids, rec["answer"])

                r_tensor = torch.tensor(rewards, dtype=torch.float32)
                mean_r = float(r_tensor.mean().item())
                std_r = float(r_tensor.std(unbiased=False).item())
                advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

                all_seqs.extend(seqs)
                all_labels.extend(labs)
                all_advantages.extend(advs)
                all_rewards.extend(rewards)
                all_accs.extend(accs)

            input_ids, labels, attn_mask = self._collate_rollouts(all_seqs, all_labels)
            advantages = torch.tensor(all_advantages, dtype=torch.float32, device=self.dist_ctx.device)

            with torch.no_grad():
                self.model.eval()
                old_out = self.model(input_ids=input_ids, attention_mask=attn_mask)
                old_logps, valid_mask = compute_per_token_logprobs(old_out.logits, labels)
                ref_out = self.ref_model(input_ids=input_ids, attention_mask=attn_mask)
                ref_logps, _ = compute_per_token_logprobs(ref_out.logits, labels)

            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            with self.dist_ctx.autocast():
                pi_out = self.model(input_ids=input_ids, attention_mask=attn_mask)
                pi_logps, _ = compute_per_token_logprobs(pi_out.logits, labels)
                loss, extra = grpo_loss(
                    policy_logps=pi_logps,
                    old_logps=old_logps,
                    ref_logps=ref_logps,
                    valid_mask=valid_mask,
                    advantages=advantages,
                    clip_eps=self.cfg.grpo_clip_eps,
                    kl_coef=self.cfg.grpo_kl_coef,
                )

            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip).item()
            )
            lr = self.scheduler.step()
            self.optimizer.step()

            dt = max(time.perf_counter() - t0, 1e-6)
            avg_comp_len = float(valid_mask.sum().item()) / max(len(all_seqs), 1)
            step_metrics = {
                "grpo/loss": float(loss.item()),
                "grpo/reward": sum(all_rewards) / max(len(all_rewards), 1),
                "grpo/accuracy": sum(all_accs) / max(len(all_accs), 1),
                "grpo/avg_len": avg_comp_len,
                "train/lr": lr,
                "train/grad_norm": grad_norm,
                "perf/tok/s": float(input_ids.numel()) / dt,
                **extra,
            }
            history.append(step_metrics)

            if step % self.cfg.log_interval == 0 or step == 1 or step == self.cfg.max_steps:
                self.logger.log(step, step_metrics, prefix="grpo")

            if step % self.cfg.save_interval == 0 or step == self.cfg.max_steps:
                save_checkpoint(
                    output_dir=self.cfg.output_dir,
                    step=step,
                    model=self.model,
                    model_config=self.model_config,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    keep_last_n=self.cfg.keep_last_n,
                    is_main_process=self.dist_ctx.is_main_process,
                )

        self.logger.close()
        return {
            "final_step": self.cfg.max_steps,
            "final_loss": history[-1]["grpo/loss"] if history else float("nan"),
            "history": history,
        }
