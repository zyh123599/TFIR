"""
TFIR gradient-norm correction.

Operationalizes the safety valve discussed in paper/method_section.tex
around Corollary 1: when the empirical I(z_t; o_t | h_t) estimate
(i.e. the per-step L_compress) exceeds a threshold epsilon, we down-
scale the gradient that flows back into the policy by

    coeff_t = min(1, epsilon / I_zo_estimate_t)

Intuitively: if compression has temporarily failed (z_t leaked too much
tool-feedback information), do NOT trust the per-step gradient at full
strength — its bound on log-pi degradation has blown past the budget,
and a full-strength step would amplify the OOD-induced collapse that
SimpleTIR observed (notes/literature.md, SimpleTIR §3).

The correction coefficient is always detached: it is a *runtime* gain
applied to the gradient, not a differentiable quantity. We never want
the optimizer to learn to game the threshold.
"""
from __future__ import annotations

import torch
from torch import Tensor


def compute_correction_coeff(
    i_zo_estimate: Tensor | float,
    epsilon: float,
) -> Tensor:
    """coeff = min(1, epsilon / I_zo_estimate), detached.

    Parameters
    ----------
    i_zo_estimate : Tensor | float
        Current per-step estimate of I(z_t; o_t | h_t). In practice
        this is the value of L_compress for the current minibatch
        (Proposition 1: L_compress upper-bounds the mutual information).
        A 0-dim Tensor or a Python float both work.
    epsilon : float
        Compression budget. Must be > 0.

    Returns
    -------
    Tensor (0-dim)
        The correction coefficient on the same device/dtype as
        ``i_zo_estimate`` if it was a Tensor, otherwise CPU float32.
        Always detached: ``requires_grad`` is False and the value
        carries no autograd history.
    """
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0; got {epsilon}")

    if not isinstance(i_zo_estimate, Tensor):
        i_zo_estimate = torch.tensor(float(i_zo_estimate))

    i = i_zo_estimate.detach()
    # Guard against I = 0 (perfect compression): coeff is 1 in that case.
    safe_i = i.clamp_min(torch.finfo(i.dtype).tiny)
    raw = torch.tensor(epsilon, device=i.device, dtype=i.dtype) / safe_i
    coeff = torch.minimum(raw, torch.ones_like(raw))
    return coeff.detach()


def apply_grad_correction(
    model: torch.nn.Module,
    correction_coeff: Tensor | float,
) -> int:
    """Multiply every parameter gradient in ``model`` by ``correction_coeff``.

    Must be called AFTER ``loss.backward()`` and BEFORE ``optimizer.step()``.
    Returns the number of parameters whose gradient was actually
    scaled — useful as a sanity check in tests / unit-validation.

    The coefficient is converted to a plain float (and asserted scalar)
    so that the in-place ``mul_`` is unambiguous regardless of the
    parameter's device or dtype.
    """
    if isinstance(correction_coeff, Tensor):
        if correction_coeff.numel() != 1:
            raise ValueError(
                f"correction_coeff must be scalar; got numel={correction_coeff.numel()}"
            )
        coeff_float = float(correction_coeff.detach().cpu().item())
    else:
        coeff_float = float(correction_coeff)

    n_scaled = 0
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is None:
                continue
            p.grad.mul_(coeff_float)
            n_scaled += 1
    return n_scaled
