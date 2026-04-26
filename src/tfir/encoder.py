"""
TFIR conditional encoder + variational prior — shared-backbone design.

Implements (cf. paper/method_section.tex §3.2 / §3.6):

    p_theta(z_t | h_t, o_t)   -- the encoder, conditioned on the FULL state
                                  s_t = (h_t, o_t)
    q_phi  (z_t | h_t)        -- the conditional variational prior, only
                                  conditioned on the reasoning history h_t
                                  (with tool observations o_t masked out)

Both distributions are diagonal Gaussians over R^{z_dim}. Following the
parameter-budget decision in notes/decisions_pending.md, the encoder
and the prior share a single MLP backbone; the only difference between
them at run-time is *which token mask* is used for the masked-mean
pooling step:

    full_mask     : 1 on every token of s_t = (h_t, o_t)
    history_mask  : 1 only on h_t tokens; 0 on every o_t (tool feedback) token

This is "Route A" in the q_phi implementation tradeoff (notes/context.md
"关键决策"): we mask o_t tokens before pooling, so the prior never sees
tool feedback and the KL term in Proposition 1 remains a tight upper
bound on I(z_t; o_t | h_t).

All variable names follow paper/symbols.tex:
    mu_theta, log_sigma_theta   -- p_theta moments
    mu_phi,   log_sigma_phi     -- q_phi   moments
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ConditionalEncoder(nn.Module):
    """Shared-backbone implementation of p_theta(z|h,o) and q_phi(z|h).

    Architecture (per the design spec):
        LayerNorm(hidden_dim)
        -> Linear(hidden_dim, 2*z_dim)
        -> SiLU
        -> Linear(2*z_dim, 2*z_dim)
    The final activation is split along the last dim into (mu, log_sigma).

    The shared backbone halves the parameter count vs. two independent
    heads and (per VIB folklore) tends to keep p_theta and q_phi from
    drifting into incompatible parameterizations early in training.
    """

    def __init__(
        self,
        hidden_dim: int,
        z_dim: int = 512,
        independent: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.independent = independent

        def _make_mlp():
            return nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 2 * z_dim),
                nn.SiLU(),
                nn.Linear(2 * z_dim, 2 * z_dim),
            )

        if independent:
            # Table 8 ablation: two separate MLPs for p_theta and q_phi.
            self.mlp_theta = _make_mlp()
            self.mlp_phi = _make_mlp()
            # Keep self.mlp pointing to mlp_theta for the gradient-norm
            # diagnostics that reference encoder.mlp[1].weight.
            self.mlp = self.mlp_theta
        else:
            # Default shared backbone.
            self.mlp = _make_mlp()

    # ------------------------------------------------------------------
    # Pooling + projection
    # ------------------------------------------------------------------

    def _pool(self, hidden_states: Tensor, mask: Tensor) -> Tensor:
        m = mask.to(hidden_states.dtype).unsqueeze(-1)
        return (hidden_states * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def encode(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        mlp: nn.Module | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Masked mean pool then project to (mu, log_sigma).

        hidden_states  : [B, L, hidden_dim] — LLM hidden states
        attention_mask : [B, L] — 1 on positions to include in the pool
        mlp            : override MLP (used internally for independent mode)
        """
        if attention_mask.dim() != 2:
            raise ValueError(
                f"attention_mask must be [B, L]; got shape {tuple(attention_mask.shape)}"
            )
        if mlp is None:
            mlp = self.mlp
        pooled = self._pool(hidden_states, attention_mask)
        out = mlp(pooled)
        mu, log_sigma = out.chunk(2, dim=-1)
        return mu, log_sigma

    # ------------------------------------------------------------------
    # Joint forward: returns BOTH p_theta and q_phi moments
    # ------------------------------------------------------------------

    def forward(
        self,
        hidden_states: Tensor,
        full_mask: Tensor,
        history_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run the backbone(s) with the two masks.

        Returns (mu_theta, log_sigma_theta, mu_phi, log_sigma_phi),
        in the exact symbol order used by paper/method_section.tex
        Eq. (3.1)–(3.3).
        """
        if self.independent:
            mu_theta, lsig_theta = self.encode(
                hidden_states, full_mask, mlp=self.mlp_theta)
            mu_phi, lsig_phi = self.encode(
                hidden_states, history_mask, mlp=self.mlp_phi)
        else:
            mu_theta, lsig_theta = self.encode(
                hidden_states, full_mask, mlp=self.mlp)
            mu_phi, lsig_phi = self.encode(
                hidden_states, history_mask, mlp=self.mlp)
        return mu_theta, lsig_theta, mu_phi, lsig_phi

    # ------------------------------------------------------------------
    # Reparameterization
    # ------------------------------------------------------------------

    def reparameterize(self, mu: Tensor, log_sigma: Tensor) -> Tensor:
        """z = mu + sigma * eps  during training; z = mu  during eval.

        Using the eval-mode short-circuit (instead of always sampling)
        keeps inference-time decoding deterministic, which we need for
        the OOD log-pi degradation curves to be reproducible.
        """
        if self.training:
            eps = torch.randn_like(mu)
            return mu + eps * torch.exp(log_sigma)
        return mu
