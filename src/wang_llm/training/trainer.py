"""Unified training loops for Pre-training, SFT, and DPO."""

from __future__ import annotations

import contextlib
import copy
import math
import time
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from wang_llm.model.config import ModelConfig
from wang_llm.model.moe import compute_moe_load_stats
from wang_llm.model.transformer import WangLLMForCausalLM
from wang_llm.training.checkpoint import load_checkpoint, save_checkpoint
from wang_llm.training.config import TrainConfig
from wang_llm.training.distributed import DistributedContext, unwrap_model, wrap_model_distributed
from wang_llm.training.logger import TrainingLogger
from wang_llm.training.losses import compute_sequence_logprobs, dpo_loss
from wang_llm.training.optimizer import build_optimizer, build_scheduler


def _infinite_loader(
    dataset: Dataset,
    batch_size: int,
    dist_ctx: DistributedContext,
    collate_fn: Callable | None = None,
    num_workers: int = 0,
    seed: int = 42,
    shuffle: bool = True,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield batches indefinitely across epochs with proper distributed shuffling."""
    epoch = 0
    while True:
        sampler = (
            DistributedSampler(
                dataset,
                num_replicas=dist_ctx.world_size,
                rank=dist_ctx.rank,
                shuffle=shuffle,
                seed=seed,
            )
            if dist_ctx.is_distributed
            else None
        )
        if sampler is not None:
            sampler.set_epoch(epoch)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(shuffle and sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=(dist_ctx.device.type == "cuda"),
            collate_fn=collate_fn,
            drop_last=len(dataset) >= batch_size,
        )
        yield from loader
        epoch += 1


class Trainer:
    """End-to-end trainer supporting Causal LM Pre-training and SFT."""

    def __init__(
        self,
        model: WangLLMForCausalLM,
        model_config: ModelConfig,
        train_config: TrainConfig,
        train_dataset: Dataset,
        dist_ctx: DistributedContext,
        val_dataset: Dataset | None = None,
        collate_fn: Callable | None = None,
    ) -> None:
        self.model_config = model_config
        self.cfg = train_config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.dist_ctx = dist_ctx
        self.collate_fn = collate_fn

        if self.cfg.grad_checkpointing:
            model.set_gradient_checkpointing(True)

        # Load pretrained weights for SFT / DPO before wrapping in DDP/FSDP
        if self.cfg.init_from and not self.cfg.resume_from:
            load_checkpoint(self.cfg.init_from, model, map_location="cpu", weights_only_init=True)

        self.model: nn.Module = wrap_model_distributed(
            model, dist_ctx=dist_ctx, strategy=self.cfg.distributed_strategy
        )

        if self.cfg.compile and dist_ctx.device.type == "cuda":
            self.model = torch.compile(self.model)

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

        use_scaler = dist_ctx.device.type == "cuda" and dist_ctx.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.start_step = 0
        self.best_val_loss = float("inf")
        if self.cfg.resume_from:
            ckpt = load_checkpoint(
                self.cfg.resume_from,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                map_location=dist_ctx.device,
                weights_only_init=False,
            )
            self.start_step = int(ckpt.get("step", 0))
            if ckpt.get("best_val_loss") is not None:
                self.best_val_loss = float(ckpt["best_val_loss"])

        self.logger = TrainingLogger(
            output_dir=self.cfg.output_dir,
            backend=self.cfg.log_backend,
            is_main_process=dist_ctx.is_main_process,
            project=self.cfg.wandb_project,
            run_name=self.cfg.run_name,
            config={"model": model_config.to_dict(), "train": train_config.to_dict()},
        )

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            k: v.to(self.dist_ctx.device, non_blocking=(self.dist_ctx.device.type == "cuda"))
            for k, v in batch.items()
        }

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float], int]:
        """Compute forward loss, extra metrics (MTP / MoE), and token count for one micro-batch."""
        out = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            doc_ids=batch.get("doc_ids"),
            labels=batch["labels"],
        )
        assert out.loss is not None
        extra: dict[str, float] = {}
        if out.mtp_loss is not None:
            extra["train/mtp_loss"] = float(out.mtp_loss.item())
        extra.update(compute_moe_load_stats(unwrap_model(self.model)))
        tokens = int(batch["input_ids"].numel())
        return out.loss, extra, tokens

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if self.val_dataset is None:
            return {}
        self.model.eval()
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            collate_fn=self.collate_fn,
        )
        losses: list[float] = []
        extra_sums: dict[str, float] = {}
        for i, batch in enumerate(val_loader):
            if i >= self.cfg.eval_steps:
                break
            batch = self._move_batch(batch)
            with self.dist_ctx.autocast():
                loss, extra, _ = self.compute_loss(batch)
            losses.append(float(loss.item()))
            for k, v in extra.items():
                extra_sums[k] = extra_sums.get(k, 0.0) + v

        self.model.train()
        if not losses:
            return {}
        mean_loss = self.dist_ctx.all_reduce_mean(sum(losses) / len(losses))
        metrics = {
            "val/loss": mean_loss,
            "val/ppl": math.exp(min(mean_loss, 20.0)),
        }
        for k, total in extra_sums.items():
            metrics[f"val/{k}"] = self.dist_ctx.all_reduce_mean(total / len(losses))
        return metrics

    def train(self) -> dict[str, Any]:
        """Run the main training loop from `start_step` to `max_steps`."""
        base_model = unwrap_model(self.model)
        self.logger.info(
            f"Starting {self.cfg.stage.upper()} | model={self.model_config.name} "
            f"({base_model.num_parameters() / 1e6:.2f}M params) | "
            f"opt={self.cfg.optimizer} | sched={self.cfg.lr_scheduler} | "
            f"device={self.dist_ctx.device} | dtype={self.dist_ctx.amp_dtype} | "
            f"world_size={self.dist_ctx.world_size}"
        )

        train_iter = _infinite_loader(
            self.train_dataset,
            batch_size=self.cfg.batch_size,
            dist_ctx=self.dist_ctx,
            collate_fn=self.collate_fn,
            num_workers=self.cfg.num_workers,
            seed=self.cfg.seed,
            shuffle=True,
        )

        self.model.train()
        history: list[dict[str, float]] = []

        for step in range(self.start_step + 1, self.cfg.max_steps + 1):
            t0 = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)

            accum_loss = 0.0
            accum_tokens = 0
            accum_extra: dict[str, float] = {}

            for micro_step in range(self.cfg.grad_accum_steps):
                batch = self._move_batch(next(train_iter))
                is_last_micro = micro_step == self.cfg.grad_accum_steps - 1
                sync_ctx = (
                    contextlib.nullcontext()
                    if (is_last_micro or not hasattr(self.model, "no_sync"))
                    else self.model.no_sync()
                )
                with sync_ctx:
                    with self.dist_ctx.autocast():
                        loss, extra, n_tokens = self.compute_loss(batch)
                        scaled_loss = loss / self.cfg.grad_accum_steps
                    self.scaler.scale(scaled_loss).backward()

                accum_loss += float(loss.item()) / self.cfg.grad_accum_steps
                accum_tokens += n_tokens
                for k, v in extra.items():
                    accum_extra[k] = accum_extra.get(k, 0.0) + v / self.cfg.grad_accum_steps

            self.scaler.unscale_(self.optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip).item()
            )
            lr = self.scheduler.step()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            dt = max(time.perf_counter() - t0, 1e-6)
            step_loss = self.dist_ctx.all_reduce_mean(accum_loss)
            tok_per_sec = (accum_tokens * self.dist_ctx.world_size) / dt

            step_metrics = {
                "train/loss": step_loss,
                "train/lr": lr,
                "train/grad_norm": grad_norm,
                "perf/tok/s": tok_per_sec,
                **accum_extra,
            }
            history.append(step_metrics)

            if step % self.cfg.log_interval == 0 or step == 1 or step == self.cfg.max_steps:
                self.logger.log(step, step_metrics, prefix=self.cfg.stage)

            is_best = False
            if self.val_dataset is not None and (
                step % self.cfg.eval_interval == 0 or step == self.cfg.max_steps
            ):
                val_metrics = self.evaluate()
                if val_metrics:
                    self.logger.log(step, val_metrics, prefix="eval")
                    if val_metrics["val/loss"] < self.best_val_loss:
                        self.best_val_loss = val_metrics["val/loss"]
                        is_best = True

            if step % self.cfg.save_interval == 0 or step == self.cfg.max_steps or is_best:
                save_checkpoint(
                    output_dir=self.cfg.output_dir,
                    step=step,
                    model=self.model,
                    model_config=self.model_config,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    best_val_loss=self.best_val_loss if math.isfinite(self.best_val_loss) else None,
                    keep_last_n=self.cfg.keep_last_n,
                    is_best=is_best,
                    is_main_process=self.dist_ctx.is_main_process,
                )

        self.logger.close()
        return {
            "final_step": self.cfg.max_steps,
            "final_loss": history[-1]["train/loss"] if history else float("nan"),
            "best_val_loss": self.best_val_loss,
            "history": history,
        }


class DPOTrainer(Trainer):
    """Direct Preference Optimization trainer with a frozen reference policy."""

    def __init__(
        self,
        model: WangLLMForCausalLM,
        model_config: ModelConfig,
        train_config: TrainConfig,
        train_dataset: Dataset,
        dist_ctx: DistributedContext,
        val_dataset: Dataset | None = None,
        collate_fn: Callable | None = None,
    ) -> None:
        super().__init__(
            model=model,
            model_config=model_config,
            train_config=train_config,
            train_dataset=train_dataset,
            dist_ctx=dist_ctx,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
        )
        self.ref_model = copy.deepcopy(unwrap_model(self.model)).to(dist_ctx.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

    def _forward_pair_logps(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_out = model(
            input_ids=batch["chosen_input_ids"],
            attention_mask=batch["chosen_attention_mask"],
        )
        r_out = model(
            input_ids=batch["rejected_input_ids"],
            attention_mask=batch["rejected_attention_mask"],
        )
        c_logps = compute_sequence_logprobs(c_out.logits, batch["chosen_labels"])
        r_logps = compute_sequence_logprobs(r_out.logits, batch["rejected_labels"])
        return c_logps, r_logps

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float], int]:
        pi_chosen, pi_rejected = self._forward_pair_logps(self.model, batch)
        with torch.no_grad():
            ref_chosen, ref_rejected = self._forward_pair_logps(self.ref_model, batch)

        loss, metrics = dpo_loss(
            policy_chosen_logps=pi_chosen,
            policy_rejected_logps=pi_rejected,
            ref_chosen_logps=ref_chosen,
            ref_rejected_logps=ref_rejected,
            beta=self.cfg.dpo_beta,
            label_smoothing=self.cfg.dpo_label_smoothing,
        )
        tokens = int(batch["chosen_input_ids"].numel() + batch["rejected_input_ids"].numel())
        return loss, metrics, tokens
