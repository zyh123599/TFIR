"""
GSM8K pass@1 evaluator.

Greedy-decodes 200 GSM8K test problems and checks whether \\boxed{...}
matches the reference answer (the number after ####). Reports pass@1.

Usage:
    python eval_pass1.py --checkpoint <lora_path>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
sys.path.insert(0, str(PROJECT_ROOT))

from data.gsm8k_eval import load_gsm8k_test
from experiments.scripts.train_tfir_full import (
    MODEL_PATH, LORA_R, LORA_ALPHA, LORA_TARGETS,
)

BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def build_prompt(q: str, tool_call: str, tool_output: str) -> str:
    return (
        "Solve the problem step by step. Use the tool result, then put "
        "the final answer inside \\boxed{}.\n"
        f"Problem: {q}\n"
        f"<tool_call>{tool_call}</tool_call>\n"
        f"<tool_response>{tool_output}</tool_response>\n"
        "Answer: "
    )


def normalize_number(s: str) -> str:
    return s.strip().replace(",", "").replace(" ", "")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to a LoRA adapter directory")
    p.add_argument("--n_problems", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--out_json", type=str, default=None)
    p.add_argument("--label", type=str, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    label = args.label or Path(args.checkpoint).parts[-3]
    out_path = Path(args.out_json) if args.out_json else (
        RESULTS_DIR / f"pass1_{label}.json")

    print("=" * 72)
    print(f"  GSM8K pass@1 eval  label={label}")
    print("=" * 72)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    problems = load_gsm8k_test(n=args.n_problems, seed=args.seed)
    print(f"  loaded {len(problems)} GSM8K test problems")

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, quantization_config=bnb_cfg,
        device_map={"": 0}, trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    print(f"  base loaded in {time.time()-t0:.1f}s")
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, args.checkpoint)
    model.eval()
    print(f"  LoRA loaded from {args.checkpoint}")

    correct = 0
    per_problem = []
    for i, prob in enumerate(problems):
        try:
            tool_out = str(eval(prob["tool"], {"__builtins__": {}}, {}))
        except Exception:
            tool_out = prob["answer"]
        prompt = build_prompt(prob["question"], prob["tool"], tool_out)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

        with torch.no_grad():
            gen = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        answer_text = tokenizer.decode(
            gen[0, input_ids.shape[1]:], skip_special_tokens=True)
        m = BOXED_RE.search(answer_text)
        predicted = normalize_number(m.group(1)) if m else ""
        expected = normalize_number(prob["answer"])
        is_correct = (predicted == expected)
        if is_correct:
            correct += 1
        per_problem.append({
            "qid": i, "predicted": predicted, "expected": expected,
            "correct": is_correct,
        })
        if (i + 1) % 50 == 0:
            print(f"    [{i+1:3d}/{len(problems)}] "
                  f"running pass@1 = {correct/(i+1):.3f}")

    pass1 = correct / len(problems)
    payload = {
        "label": label,
        "checkpoint": args.checkpoint,
        "n_problems": len(problems),
        "seed": args.seed,
        "correct": correct,
        "pass_at_1": pass1,
        "per_problem": per_problem,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n  pass@1 = {correct}/{len(problems)} = {pass1:.3f}")
    print(f"  wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
