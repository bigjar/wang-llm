"""Loss functions for Causal LM, SFT, DPO, and GRPO (RLVR)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_per_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute shifted per-token log-probabilities and validity mask.

    Args:
        logits: [batch, seq_len, vocab_size]
        labels: [batch, seq_len] with `-100` for prompt/padding tokens.

    Returns:
        `(per_token_logps, valid_mask)` both shaped `[batch, seq_len - 1]`.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]

    valid_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return per_token_logps * valid_mask, valid_mask


def compute_sequence_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average_log_prob: bool = False,
) -> torch.Tensor:
    """Compute summed (or averaged) token log-probabilities over non-masked labels."""
    per_token_logps, valid_mask = compute_per_token_logprobs(logits, labels)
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


def grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    valid_mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Group Relative Policy Optimization (DeepSeekMath / DeepSeek-R1) token-level loss.

    Combines clipped PPO policy gradient with Schulman's unbiased non-negative KL estimator:
        KL(pi || ref) = exp(log_ref - log_pi) - (log_ref - log_pi) - 1
    """
    mask_f = valid_mask.float()
    denom = mask_f.sum().clamp(min=1.0)

    log_ratio = (policy_logps - old_logps).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(-1)  # [B, 1]

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_loss = -torch.min(surr1, surr2)

    ref_log_diff = (ref_logps - policy_logps).clamp(-20.0, 20.0)
    per_token_kl = torch.exp(ref_log_diff) - ref_log_diff - 1.0

    total_loss = ((pg_loss + kl_coef * per_token_kl) * mask_f).sum() / denom

    with torch.no_grad():
        mean_kl = float(((per_token_kl * mask_f).sum() / denom).item())
        clip_frac = float(
            (((ratio - 1.0).abs() > clip_eps).float() * mask_f).sum().item() / denom.item()
        )

    return total_loss, {
        "grpo/kl": mean_kl,
        "grpo/clip_frac": clip_frac,
    }
