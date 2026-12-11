"""Manifold-Constrained Hyper-Connections (mHC) from DeepSeek-V4.

Replaces single-stream residual connections with `n` parallel streams whose
cross-stream mixing matrix `H_res` is projected onto the Birkhoff polytope
(doubly stochastic matrices) via Sinkhorn-Knopp iterations, guaranteeing
`||H_res||_2 <= 1` and stable deep propagation.
"""

from __future__ import annotations

import torch
from torch import nn

from wang_llm.model.norm import RMSNorm


def sinkhorn_knopp(
    logits: torch.Tensor,
    num_iters: int = 20,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project square matrices `[..., n, n]` onto the Birkhoff polytope (doubly stochastic).

    Uses log-space Sinkhorn-Knopp (`logsumexp`) for numerical stability without underflow.
    Every output matrix has non-negative entries with all row sums = 1 and all column sums = 1.
    """
    _ = eps
    log_m = logits.float()
    for _ in range(num_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m).to(dtype=logits.dtype)


class MHCConnection(nn.Module):
    """Manifold-Constrained Hyper-Connection wrapper around one Transformer sub-layer.

    Given multi-stream state `x` of shape `[B, T, n, C]`:
        u      = sum_i H_pre[i] * x[:, :, i, :]                -> [B, T, C]
        y      = sublayer(u)                                   -> [B, T, C]
        x_next = H_res @ x + H_post^T * y                      -> [B, T, n, C]

    Where:
        H_res  = Sinkhorn-Knopp(tilde_H_res)   (doubly stochastic, spectral norm <= 1)
        H_pre  = sigmoid(tilde_H_pre)          (non-negative stream aggregation)
        H_post = 2 * sigmoid(tilde_H_post)     (non-negative stream distribution)
    """

    def __init__(
        self,
        hidden_size: int,
        num_streams: int = 4,
        sinkhorn_iters: int = 20,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_streams = num_streams
        self.sinkhorn_iters = sinkhorn_iters

        flat_dim = num_streams * hidden_size
        self.stream_norm = RMSNorm(flat_dim, eps=rms_norm_eps)

        # Dynamic routing projections
        self.phi_pre = nn.Linear(flat_dim, num_streams, bias=False)
        self.phi_post = nn.Linear(flat_dim, num_streams, bias=False)
        self.phi_res = nn.Linear(flat_dim, num_streams * num_streams, bias=False)

        # Small gating scales (initialized near 0 for clean identity startup)
        self.alpha_pre = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_post = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_res = nn.Parameter(torch.full((1,), 0.01))

        # Static biases: initialize H_res near identity, H_pre uniform, H_post ~ 1.0
        self.b_pre = nn.Parameter(torch.zeros(num_streams))
        self.b_post = nn.Parameter(torch.zeros(num_streams))
        init_res = torch.full((num_streams, num_streams), -2.0)
        init_res.fill_diagonal_(2.0)
        self.b_res = nn.Parameter(init_res)

    def compute_mappings(
        self,
        x_streams: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(H_pre, H_post, H_res)` from `[B, T, n, C]`."""
        bsz, seq_len, n, c = x_streams.shape
        x_flat = self.stream_norm(x_streams.reshape(bsz, seq_len, n * c))

        h_pre_logits = self.alpha_pre * self.phi_pre(x_flat) + self.b_pre
        h_post_logits = self.alpha_post * self.phi_post(x_flat) + self.b_post
        h_res_logits = (
            self.alpha_res * self.phi_res(x_flat).view(bsz, seq_len, n, n)
            + self.b_res
        )

        h_pre = torch.sigmoid(h_pre_logits)  # [B, T, n]
        h_post = 2.0 * torch.sigmoid(h_post_logits)  # [B, T, n]
        h_res = sinkhorn_knopp(h_res_logits, num_iters=self.sinkhorn_iters)  # [B, T, n, n]
        return h_pre, h_post, h_res

    def pre_mix(self, x_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix `n` streams into a single `[B, T, C]` input for the sub-layer."""
        h_pre, h_post, h_res = self.compute_mappings(x_streams)
        # Normalize pre-weights gently by n so initial signal scale matches standard residual
        sublayer_in = torch.einsum("btn,btnc->btc", h_pre / self.num_streams, x_streams)
        return sublayer_in, h_post, h_res

    def post_mix(
        self,
        x_streams: torch.Tensor,
        sublayer_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        """Apply doubly-stochastic residual mixing + gated sub-layer distribution."""
        res = torch.einsum("btij,btjc->btic", h_res, x_streams)
        add = torch.einsum("btn,btc->btnc", h_post, sublayer_out)
        return res + add
