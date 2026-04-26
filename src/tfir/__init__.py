"""TFIR: Tool-Feedback Invariant Reasoning via Information Bottleneck.

Public API mirrors the symbols defined in paper/method_section.tex and
paper/symbols.tex. Do not introduce alternative names or rebind these
symbols in downstream code.
"""
from .encoder import ConditionalEncoder
from .ib_loss import (
    TFIRLossOutput,
    kl_divergence,
    l_compress,
    l_task,
    tfir_loss,
)
from .grad_correction import (
    apply_grad_correction,
    compute_correction_coeff,
)
from .masking import build_masks

__all__ = [
    # encoder.py
    "ConditionalEncoder",
    # ib_loss.py
    "kl_divergence",
    "l_compress",
    "l_task",
    "tfir_loss",
    "TFIRLossOutput",
    # grad_correction.py
    "compute_correction_coeff",
    "apply_grad_correction",
    # masking.py
    "build_masks",
]
