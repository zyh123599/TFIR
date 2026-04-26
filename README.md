# TFIR: Tool-Feedback Invariant Reasoning

**Tool-Feedback Invariant Reasoning via Information Bottleneck for Robust Tool-Integrated RL**

Yihui Zhu, East China Normal University



## Abstract

Multi-turn tool-integrated reasoning (TIR) enables language models to solve complex problems by iteratively generating and executing code, yet training these systems is unstable when tool feedback distribution shifts. We propose TFIR, a framework that augments RL with a conditional variational information bottleneck minimizing I(z_t; o_t | h_t), with theoretical guarantees on OOD robustness (Propositions 1-2, Corollary 1).

## Key Results

- Mathematical reasoning: +42.3% +/- 6.7% OOD reward retention (3 seeds)
- Code debugging: +27.3% retention under silent-wrong tool feedback
- Gradient norms decrease under OOD (TFIR: -0.539 vs baseline: +0.222)

## Architecture

TFIR adds a lightweight conditional VIB module (6.3M parameters, <0.1% of base LLM) to any RL-based TIR pipeline:

- Shared-backbone Gaussian encoder for p_theta(z_t|h_t,o_t) and q_phi(z_t|h_t)
- History mask via cumulative-sum boundary detection
- Gradient correction coefficient c_t = min(1, epsilon/I_hat)

## Installation

```bash
pip install torch transformers peft bitsandbytes datasets
```

## Usage

```python
from src.tfir import (
    ConditionalEncoder,
    tfir_loss,
    compute_correction_coeff,
    build_masks,
)

# Initialize encoder
encoder = ConditionalEncoder(hidden_dim=5120, z_dim=512)

# Compute masks
full_mask, history_mask = build_masks(
    input_ids,
    tool_start_token_id=151665,
    tool_end_token_id=151666,
    attention_mask=attention_mask,
)

# Forward pass
mu_th, lsig_th, mu_ph, lsig_ph = encoder(
    hidden_states, full_mask, history_mask
)

# Compute TFIR loss
from src.tfir.ib_loss import l_compress
lc = l_compress(mu_th, lsig_th, mu_ph, lsig_ph)
result = tfir_loss(l_rl, lc, l_task, beta=0.1, gamma=1.0)
```

## Training

```bash
# Set model path (local or HuggingFace hub)
export TFIR_MODEL_PATH="Qwen/Qwen3-14B"

# TFIR training on GSM8K
python experiments/scripts/train_tfir_full.py \
    --dataset gsm8k \
    --steps 500 \
    --beta_target 0.1 \
    --gamma 0.5

# OOD injection experiment
python experiments/scripts/train_ood_inject.py \
    --dataset gsm8k \
    --mode tfir \
    --ood_inject_step 300
```

## Citation

```bibtex
@article{zhu2026tfir,
  title={Tool-Feedback Invariant Reasoning via Information Bottleneck
         for Robust Tool-Integrated RL},
  author={Zhu, Yihui},
  journal={arXiv preprint},
  year={2026}
}
```

## License

MIT
