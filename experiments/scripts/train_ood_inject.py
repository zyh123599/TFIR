"""
W4 OOD-injection main experiment driver (paper §4.3 source data).

This is a thin CLI wrapper around train_tfir_full.py. Its purpose is to
make the OOD-injection experiment a single, named, paper-citable
script — even though both modes (TFIR and baseline) ultimately use the
same training loop. The dispatch is:

  --mode tfir       --beta_target=0.1  --gamma=1.0  --detach_for_task
                    --ood_inject_step=100
  --mode baseline   --beta_target=0    --gamma=0    --detach_for_task
                    --ood_inject_step=100

The "baseline" mode runs the *same* training loop as TFIR but with
β=0 and γ=0, which zeros out both auxiliary losses (L_compress · 0 = 0,
L_task · 0 = 0). The encoder/z_proj forward passes still execute (so
the per-step compute is identical for fair comparison) but their
gradients have no effect on parameter updates. Crucially this means
both modes use the **same prompt template** (Qwen3 native
<tool_response>...</tool_response>), eliminating the
template-confounding that would arise if we routed baseline through
baseline_simpletir.py (which uses <obs>...</obs>).

Output JSONL (per-step) inherits the train_tfir_full.py schema, plus
two new fields added in this round:
  - is_ood : bool      — true once step >= ood_inject_step
  - perturbation_variant : str | None — name of the SyntaxError variant
                                          used at this step (None if clean)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = PROJECT_ROOT / "experiments" / "scripts" / "train_tfir_full.py"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["tfir", "baseline", "simpletir"],
                   required=True)
    p.add_argument("--beta", type=float, default=0.1,
                   help="Only used when --mode=tfir")
    p.add_argument("--gamma", type=float, default=1.0,
                   help="Only used when --mode=tfir")
    p.add_argument("--ood_inject_step", type=int, default=100)
    p.add_argument("--family", type=str, default="syntax_error",
                   choices=["syntax_error", "timeout",
                            "format_drift", "silent_failure",
                            "code_error"])
    p.add_argument("--ood_variant", type=str, default=None,
                   help="Pin OOD to a specific variant (e.g. rust_style)")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--data_source", choices=["inline", "gsm8k", "debug"],
                   default="gsm8k")
    p.add_argument("--dataset", choices=["inline", "gsm8k", "debug"],
                   default=None,
                   help="Alias for --data_source; wins if set.")
    p.add_argument("--n_problems", type=int, default=200)
    p.add_argument("--save_every", type=int, default=50)
    p.add_argument("--output", type=str, required=True,
                   help="Per-step JSONL output path")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Checkpoint directory; defaults to "
                        "<output_jsonl_stem>_ckpts")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.dataset is not None:
        args.data_source = args.dataset
    out_jsonl = Path(args.output)
    out_log = out_jsonl.with_suffix(".log")
    if args.output_dir is None:
        ckpt_dir = out_jsonl.parent / f"{out_jsonl.stem}_ckpts"
    else:
        ckpt_dir = Path(args.output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Mode-specific overrides. β=0 + γ=0 turns the TFIR loop into a
    # pure GRPO loop while keeping the prompt template identical to
    # the TFIR run for fair head-to-head.
    if args.mode == "tfir":
        beta_target = args.beta
        gamma = args.gamma
        # warmup proportional to ood_inject_step so β reaches target
        # well before injection
        beta_warmup = max(20, args.ood_inject_step // 2)
        method = "tfir"
    elif args.mode == "simpletir":
        beta_target = 0.0
        gamma = 0.0
        beta_warmup = 0
        method = "simpletir"
    else:  # baseline
        beta_target = 0.0
        gamma = 0.0
        beta_warmup = 0
        method = "grpo"

    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--steps", str(args.steps),
        "--method", method,
        "--ood_inject_step", str(args.ood_inject_step),
        "--ood_family", args.family,
        "--save_every", str(args.save_every),
        "--data_source", args.data_source,
        "--n_problems", str(args.n_problems),
        "--output_dir", str(ckpt_dir),
        "--out_jsonl", str(out_jsonl),
        "--out_log", str(out_log),
        "--beta_target", str(beta_target),
        "--beta_warmup", str(beta_warmup),
        "--gamma", str(gamma),
        "--seed", str(args.seed),
        "--detach_for_task",  # always on (D11(a) closed)
    ]
    if args.ood_variant:
        cmd += ["--ood_variant", args.ood_variant]

    print("=" * 72)
    print(f"  train_ood_inject  mode={args.mode}")
    print("=" * 72)
    print("  cmd:", " ".join(cmd))
    print(f"  out:  {out_jsonl}")
    print(f"  ckpt: {ckpt_dir}")

    return subprocess.call(cmd, env=os.environ.copy())


if __name__ == "__main__":
    raise SystemExit(main())
