"""Autoregressive text generation with KV-Cache and Top-k / Top-p / Repetition Penalty."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from wang_llm.inference.kv_cache import KVCache
from wang_llm.model.transformer import WangLLMForCausalLM
from wang_llm.tokenizer.wrapper import WangTokenizer


@dataclass
class GenerationConfig:
    """Decoding hyperparameters."""

    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_token_ids: tuple[int, ...] | None = None


def sample_next_token(
    logits: torch.Tensor,
    generated_ids: list[int],
    cfg: GenerationConfig,
) -> int:
    """Sample a single token ID from 1D logits `[vocab_size]`."""
    logits = logits.float().clone()

    # Apply repetition penalty (Keskar et al., 2019)
    if cfg.repetition_penalty != 1.0 and generated_ids:
        unique_ids = torch.tensor(list(set(generated_ids)), dtype=torch.long, device=logits.device)
        scores = logits[unique_ids]
        logits[unique_ids] = torch.where(
            scores > 0,
            scores / cfg.repetition_penalty,
            scores * cfg.repetition_penalty,
        )

    if cfg.temperature <= 0.0:
        return int(torch.argmax(logits).item())

    logits = logits / cfg.temperature

    # Top-k filtering
    if cfg.top_k > 0 and cfg.top_k < logits.size(-1):
        top_vals, _ = torch.topk(logits, cfg.top_k)
        cutoff = top_vals[-1]
        logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)

    # Top-p (nucleus) filtering
    if 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        sorted_remove = cumulative_probs > cfg.top_p
        sorted_remove[1:] = sorted_remove[:-1].clone()
        sorted_remove[0] = False
        remove_indices = sorted_indices[sorted_remove]
        logits[remove_indices] = float("-inf")

    probs = F.softmax(logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    return int(next_id.item())


class TextGenerator:
    """High-efficiency single-sequence generator powered by static KV-Cache."""

    def __init__(
        self,
        model: WangLLMForCausalLM,
        tokenizer: WangTokenizer,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = (
            torch.device(device)
            if device is not None
            else next(model.parameters()).device
        )
        self.dtype = next(model.parameters()).dtype
        self.model.eval()

    @torch.no_grad()
    def stream_token_ids(
        self,
        prompt_ids: list[int],
        cfg: GenerationConfig | None = None,
    ) -> Iterator[int]:
        """Run Prefill + step-by-step Decode with KV-Cache, yielding generated token IDs."""
        cfg = cfg or GenerationConfig()
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_token_id]

        max_ctx = self.model.config.max_position_embeddings
        if len(prompt_ids) >= max_ctx:
            prompt_ids = prompt_ids[-(max_ctx - 1) :]
        max_new = min(cfg.max_new_tokens, max_ctx - len(prompt_ids))
        if max_new <= 0:
            return

        stop_ids = set(
            cfg.stop_token_ids
            if cfg.stop_token_ids is not None
            else (self.tokenizer.eos_token_id, self.tokenizer.im_end_token_id)
        )

        cache = KVCache(
            num_layers=self.model.config.num_hidden_layers,
            batch_size=1,
            num_kv_heads=self.model.config.num_key_value_heads,
            max_seq_len=len(prompt_ids) + max_new,
            head_dim=self.model.config.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        # Prefill phase
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out = self.model(input_tensor, kv_cache=cache)
        next_logits = out.logits[0, -1, :]

        generated: list[int] = list(prompt_ids)
        for _ in range(max_new):
            next_id = sample_next_token(next_logits, generated, cfg)
            if next_id in stop_ids:
                break
            generated.append(next_id)
            yield next_id

            # Incremental Decode phase (single token)
            step_input = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            out = self.model(step_input, kv_cache=cache)
            next_logits = out.logits[0, -1, :]

    def stream_text(
        self,
        prompt: str,
        cfg: GenerationConfig | None = None,
    ) -> Iterator[str]:
        """Stream decoded incremental text deltas for a raw completion prompt."""
        prompt_ids = self.tokenizer.encode(prompt)
        yield from self._stream_decoded(prompt_ids, cfg)

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        cfg: GenerationConfig | None = None,
    ) -> Iterator[str]:
        """Stream decoded incremental assistant text for a ChatML conversation."""
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        prompt_ids = self.tokenizer.encode(prompt)
        yield from self._stream_decoded(prompt_ids, cfg)

    def _stream_decoded(
        self,
        prompt_ids: list[int],
        cfg: GenerationConfig | None,
    ) -> Iterator[str]:
        """Incrementally decode byte-level BPE tokens cleanly without splitting UTF-8 chars."""
        acc_ids: list[int] = []
        printed = ""
        for tid in self.stream_token_ids(prompt_ids, cfg=cfg):
            acc_ids.append(tid)
            decoded = self.tokenizer.decode(acc_ids, skip_special_tokens=True)
            # Wait if trailing replacement char indicates incomplete multi-byte UTF-8 sequence
            if decoded.endswith("\ufffd"):
                continue
            delta = decoded[len(printed) :]
            if delta:
                printed = decoded
                yield delta
        # Flush any remaining text
        final_decoded = self.tokenizer.decode(acc_ids, skip_special_tokens=True)
        if len(final_decoded) > len(printed):
            yield final_decoded[len(printed) :]

    def generate(self, prompt: str, cfg: GenerationConfig | None = None) -> str:
        return "".join(self.stream_text(prompt, cfg=cfg))

    def chat(self, messages: list[dict[str, str]], cfg: GenerationConfig | None = None) -> str:
        return "".join(self.stream_chat(messages, cfg=cfg))
