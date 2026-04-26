"""
TFIR Information-Bottleneck losses.

Implements the three terms of paper/method_section.tex Eq. (3.4):

    L_TFIR = L_RL  +  beta * L_compress  +  gamma * L_task

where
    L_compress = E[ KL( p_theta(z_t | h_t, o_t) || q_phi(z_t | h_t) ) ]
                 (Proposition 1: closed-form variational upper bound on
                  I(z_t; o_t | h_t) for diagonal Gaussians)
    L_task     = NLL_psi(y | z_t)   (positive scalar, cross-entropy)
                 (auxiliary token-level NLL of the answer y, used as a
                  variational lower bound on I(z_t; y); does NOT replace
                  the LLM's main language-modeling loss — it only feeds
                  gradient back into the encoder so that z_t retains
                  predictive information about the final answer)

All numerical computations are done in log_sigma space (never sigma)
for stability — the encoder always emits log_sigma, and the KL formula
below uses exp(2*log_sigma) only at the very last step.

Symbol convention follows paper/symbols.tex.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# 1. Closed-form KL between two diagonal Gaussians
# ---------------------------------------------------------------------------


def kl_divergence(
    mu_theta: Tensor,
    log_sigma_theta: Tensor,
    mu_phi: Tensor,
    log_sigma_phi: Tensor,
) -> Tensor:
    """KL( N(mu_theta, sigma_theta^2 I) || N(mu_phi, sigma_phi^2 I) ).

    Closed form (per coordinate, summed over the latent dim):

        KL = 0.5 * sum_j [ sigma_theta_j^2 / sigma_phi_j^2
                           + (mu_theta_j - mu_phi_j)^2 / sigma_phi_j^2
                           - 1
                           + log(sigma_phi_j^2 / sigma_theta_j^2) ]

    For numerical stability we never materialize sigma directly; the
    three terms are computed from log_sigma via:
        sigma_t^2 / sigma_p^2     = exp( 2*(log_sig_t - log_sig_p) )
        (mu_t - mu_p)^2/sigma_p^2 = (mu_t - mu_p)^2 * exp(-2*log_sig_p)
        log(sigma_p^2/sigma_t^2)  = 2*(log_sig_p - log_sig_t)

    Inputs all share shape [..., z_dim]. Returns the per-example KL,
    summed over the z_dim axis only — leading dims (batch, possibly
    sequence) are preserved so the caller can decide how to reduce.
    """
    diff = mu_theta - mu_phi
    log_ratio = log_sigma_theta - log_sigma_phi          # log(sig_t / sig_p)

    var_ratio = torch.exp(2.0 * log_ratio)               # sig_t^2 / sig_p^2
    mean_term = diff.pow(2) * torch.exp(-2.0 * log_sigma_phi)
    log_term  = -2.0 * log_ratio                          # log(sig_p^2 / sig_t^2)

    kl = 0.5 * (var_ratio + mean_term - 1.0 + log_term)  # [..., z_dim]
    return kl.sum(dim=-1)                                # [...]


# ---------------------------------------------------------------------------
# 2. L_compress  (scalar, mean over batch and z_dim)
# ---------------------------------------------------------------------------


def l_compress(
    mu_theta: Tensor,
    log_sigma_theta: Tensor,
    mu_phi: Tensor,
    log_sigma_phi: Tensor,
) -> Tensor:
    """Scalar L_compress = mean_{batch, z_dim} of the per-coord KL.

    kl_divergence already sums over z_dim, so dividing by z_dim recovers
    the per-dim mean — this matches the spec "对 batch 和 z_dim 求均值".
    """
    z_dim = mu_theta.shape[-1]
    kl = kl_divergence(mu_theta, log_sigma_theta, mu_phi, log_sigma_phi)
    return kl.mean() / z_dim


# ---------------------------------------------------------------------------
# 3. L_task  (auxiliary answer-NLL on top of z_t)
# ---------------------------------------------------------------------------


def l_task(
    z_t: Tensor,
    answer_logits: Tensor,
    answer_labels: Tensor,
) -> Tensor:
    """Token-level NLL of the answer under a head conditioned on z_t.

    Parameters
    ----------
    z_t : Tensor, shape [B, z_dim]
        The reparameterized latent at the current reasoning step. The
        caller is expected to have already projected z_t through a
        lightweight linear head to produce ``answer_logits`` (the head
        lives outside this function so it can be reused / regularized
        independently). z_t is kept in the signature for symmetry with
        the paper's symbol order and to make the dependency explicit
        in trace logs.
    answer_logits : Tensor, shape [B, L_y, vocab]
        Per-token logits over the answer span y produced by the head
        (or by the LLM head fed with z_t in the residual stream — see
        notes/decisions_pending.md D2 for the integration variant).
    answer_labels : Tensor, shape [B, L_y]
        Ground-truth answer token ids. Use -100 to mask padding /
        non-answer positions; those positions are ignored.

    Returns
    -------
    Tensor (scalar)
        Mean token NLL over the unmasked answer positions. This is
        SUBTRACTED in tfir_loss with weight gamma — i.e. minimizing
        L_TFIR maximizes the answer log-likelihood, matching Eq. (3.4).
    """
    if answer_logits.dim() != 3:
        raise ValueError(
            f"answer_logits must be [B, L, V]; got {tuple(answer_logits.shape)}"
        )
    if z_t.shape[0] != answer_logits.shape[0]:
        raise ValueError(
            f"batch mismatch: z_t={z_t.shape[0]} vs answer_logits={answer_logits.shape[0]}"
        )
    B, L, V = answer_logits.shape
    return F.cross_entropy(
        answer_logits.reshape(B * L, V),
        answer_labels.reshape(B * L),
        ignore_index=-100,
        reduction="mean",
    )


# ---------------------------------------------------------------------------
# 4. Full TFIR loss assembler
# ---------------------------------------------------------------------------


@dataclass
class TFIRLossOutput:
    """Holds the total loss + every component for logging.

    The convention matches Eq. (3.4) literally:
        total = rl + beta * compress - gamma * task_nll
    """
    total: Tensor
    rl: Tensor
    compress: Tensor
    task: Tensor
    beta: float
    gamma: float


def tfir_loss(
    l_rl: Tensor,
    l_compress_value: Tensor,
    l_task_value: Tensor,
    beta: float,
    gamma: float,
) -> TFIRLossOutput:
    """Assemble L_TFIR = L_RL + beta * L_compress + gamma * L_task.

    Sign convention (D5 closed 2026-04-08).
    Here ``l_task_value`` is the answer **NLL** (positive scalar, returned
    by ``l_task`` via cross-entropy). All three components are quantities
    we want to MINIMIZE, so they enter ``total`` with a plus sign:

        total = L_RL  +  beta * L_compress  +  gamma * L_task

    This is the implementation form of Eq. (3.4) of method_section.tex:
    the paper writes ``- gamma * L_task`` because there ``L_task`` denotes
    the log-likelihood (LL = -NLL); flipping the convention to NLL flips
    the sign in lockstep, so the gradient direction (drive answer NLL
    down) is identical. The paper text will be footnoted accordingly.
    """
    total = l_rl + beta * l_compress_value + gamma * l_task_value
    return TFIRLossOutput(
        total=total,
        rl=l_rl,
        compress=l_compress_value,
        task=l_task_value,
        beta=beta,
        gamma=gamma,
    )
