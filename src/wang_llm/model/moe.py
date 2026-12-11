"""Fine-grained Mixture-of-Experts (MoE) with DeepSeek-V3 Auxiliary-Loss-Free Load Balancing."""

from __future__ import annotations

import torch
from torch import nn

from wang_llm.model.config import ModelConfig
from wang_llm.model.mlp import SwiGLU


class DeepSeekMoE(nn.Module):
    """Sparse MoE FFN with shared experts and auxiliary-loss-free dynamic bias balancing.

    Key design (DeepSeek-V3):
      - Always-active shared expert(s) capture common knowledge across all tokens.
      - Fine-grained routed experts select Top-K via sigmoid affinity scores + `expert_bias`.
      - Only the unbiased sigmoid affinities weight the expert outputs; `expert_bias` affects
        Top-K routing selection and is nudged post-routing without polluting the LM loss gradient.
    """

    expert_bias: torch.Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.num_shared_experts = config.num_shared_experts
        self.bias_update_speed = config.moe_bias_update_speed
        inter = config.effective_moe_intermediate_size

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                SwiGLU(self.hidden_size, inter, dropout=config.hidden_dropout)
                for _ in range(self.num_experts)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [
                SwiGLU(self.hidden_size, inter, dropout=config.hidden_dropout)
                for _ in range(self.num_shared_experts)
            ]
        )
        # Non-differentiable dynamic bias buffer for auxiliary-loss-free load balancing
        self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        self.last_expert_loads: torch.Tensor | None = None

    @torch.no_grad()
    def _update_expert_bias(self, topk_indices: torch.Tensor) -> None:
        """Nudge routing bias up for underloaded experts and down for overloaded experts."""
        flat_idx = topk_indices.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=self.num_experts).float()
        total = counts.sum().clamp(min=1.0)
        loads = counts / total  # sums to 1.0
        self.last_expert_loads = loads.detach().cpu()

        if self.training and self.bias_update_speed > 0.0:
            target = 1.0 / self.num_experts
            delta = torch.sign(target - loads)
            self.expert_bias.add_(self.bias_update_speed * delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        x_flat = x.view(-1, hidden)  # [T, D]

        # Compute routing affinities (DeepSeek-V3 uses sigmoid + bias for selection)
        router_logits = self.gate(x_flat).float()  # [T, E]
        scores = torch.sigmoid(router_logits)
        selection_scores = scores + self.expert_bias.unsqueeze(0)

        _, topk_indices = torch.topk(selection_scores, k=self.top_k, dim=-1)  # [T, K]
        topk_weights = torch.gather(scores, dim=-1, index=topk_indices)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        topk_weights = topk_weights.to(dtype=x.dtype)

        self._update_expert_bias(topk_indices)

        # Dispatch tokens to their selected experts
        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_mask, slot_idx = torch.where(topk_indices == expert_idx)
            if token_mask.numel() == 0:
                continue
            expert_in = x_flat.index_select(0, token_mask)
            expert_out = expert(expert_in)
            weights = topk_weights[token_mask, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_mask, expert_out * weights)

        # Add always-active shared experts
        for shared in self.shared_experts:
            routed_out = routed_out + shared(x_flat)

        return routed_out.view(bsz, seq_len, hidden)


def compute_moe_load_stats(model: nn.Module) -> dict[str, float]:
    """Summarize MoE routing balance across all DeepSeekMoE layers (1.0 = perfectly uniform)."""
    max_ratios: list[float] = []
    for mod in model.modules():
        if isinstance(mod, DeepSeekMoE) and mod.last_expert_loads is not None:
            uniform = 1.0 / mod.num_experts
            max_ratios.append(float(mod.last_expert_loads.max().item() / uniform))
    if not max_ratios:
        return {}
    return {"moe/max_load_ratio": sum(max_ratios) / len(max_ratios)}
