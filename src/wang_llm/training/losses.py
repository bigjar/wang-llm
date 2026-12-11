"""Loss functions for Causal LM, SFT, and Direct Preference Optimization (DPO)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_sequence_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average_log_prob: bool = False,
) -> torch.Tensor:
    """Compute summed (or averaged) token log-probabilities over non-masked labels.

    Args:
        logits: [batch, seq_len, vocab_size]
        labels: [batch, seq_len] with `-100` for prompt/padding tokens.
        average_log_prob: If True, divide by the number of valid tokens.

    Returns:
        Tensor of shape `[batch]` containing log-probabilities per sequence.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]

    valid_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    per_token_logps = per_token_logps * valid_mask

    seq_logps = per_token_logps.sum(dim=-1)
    if average_log_prob:
        seq_logps = seq_logps / valid_mask.sum(dim=-1).clamp(min=1)
    return seq_logps


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the Direct Preference Optimization (DPO) objective and diagnostics."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)

    losses = (
        -(1.0 - label_smoothing) * F.logsigmoid(logits)
        - label_smoothing * F.logsigmoid(-logits)
    )

    with torch.no_grad():
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
        reward_margin = (chosen_rewards - rejected_rewards).mean().item()
        reward_acc = (chosen_rewards > rejected_rewards).float().mean().item()

    metrics = {
        "dpo/chosen_reward": float(chosen_rewards.mean().item()),
        "dpo/rejected_reward": float(rejected_rewards.mean().item()),
        "dpo/reward_margin": float(reward_margin),
        "dpo/reward_acc": float(reward_acc),
    }
    return losses.mean(), metrics
