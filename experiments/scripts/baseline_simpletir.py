"""
SimpleTIR-style baseline on Qwen3-14B QLoRA — minimal GRPO loop.

Scope (W2 baseline, 2026-04-08)
-------------------------------
This is *not* a full multi-turn tool-rollout system. It is the smallest
loop that exhibits the SimpleTIR-style training dynamics we need to
measure: log π(a_t|s_t) trajectory, grad_norm trajectory, and the
"void turn" rate, all under controllable tool feedback.

For each problem:
    prompt   =  q + canonical_tool_call + <obs> tool_output </obs>
    answer   =  policy generation (max_new_tokens) until \\boxed{...}

The tool output is canonical (correct) for the clean run, or replaced
by a SyntaxError variant from data/ood_benchmark/seeds_perturbed.jsonl
for the OOD-injection run (after --ood_inject_step).

Reward = 1 if the answer string contains \\boxed{<expected>}, else 0.

Loss  = GRPO surrogate, simplified:
            advantage_g = (r_g - mean_r) / (std_r + 1e-8)        # group g=2
            L_RL        = - mean_g( advantage_g * mean_t log π(a_t|s_t) )

Per-step metrics logged to JSONL:
    step, grad_norm, void_turn_rate, mean_logp, std_logp,
    mean_reward, ood_injected
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = os.environ.get("TFIR_MODEL_PATH", "Qwen/Qwen3-14B")
LORA_R = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# ---------------------------------------------------------------------------
# 20 inline math problems (MATH-500 stand-in, sympy-friendly).
# Each canonical tool call is a python expression we run via eval(); the
# "tool output" is the str() of the result.
# ---------------------------------------------------------------------------
PROBLEMS: List[Dict[str, Any]] = [
    {"q": "What is 17 * 23?",                          "tool": "17*23",                            "ans": "391"},
    {"q": "What is 144 / 12?",                         "tool": "144//12",                          "ans": "12"},
    {"q": "What is 2**10?",                            "tool": "2**10",                            "ans": "1024"},
    {"q": "What is 7 * 8 + 9?",                        "tool": "7*8+9",                            "ans": "65"},
    {"q": "What is 100 - 37?",                         "tool": "100-37",                           "ans": "63"},
    {"q": "What is 15 * 16?",                          "tool": "15*16",                            "ans": "240"},
    {"q": "What is gcd(48, 36)?",                      "tool": "__import__('math').gcd(48,36)",    "ans": "12"},
    {"q": "What is 9!?",                               "tool": "__import__('math').factorial(9)",  "ans": "362880"},
    {"q": "What is 13**2?",                            "tool": "13**2",                            "ans": "169"},
    {"q": "What is sum(range(1,11))?",                 "tool": "sum(range(1,11))",                 "ans": "55"},
    {"q": "What is 256 // 8?",                         "tool": "256//8",                           "ans": "32"},
    {"q": "What is 11 * 12 * 13?",                     "tool": "11*12*13",                         "ans": "1716"},
    {"q": "What is 2**16?",                            "tool": "2**16",                            "ans": "65536"},
    {"q": "What is 999 - 333?",                        "tool": "999-333",                          "ans": "666"},
    {"q": "What is 7**4?",                             "tool": "7**4",                             "ans": "2401"},
    {"q": "What is 25 * 25?",                          "tool": "25*25",                            "ans": "625"},
    {"q": "What is 3**7?",                             "tool": "3**7",                             "ans": "2187"},
    {"q": "What is 1234 + 5678?",                      "tool": "1234+5678",                        "ans": "6912"},
    {"q": "What is 84 / 7?",                           "tool": "84//7",                            "ans": "12"},
    {"q": "What is 2*3*5*7?",                          "tool": "2*3*5*7",                          "ans": "210"},
]


# ---------------------------------------------------------------------------
# OOD perturbation source (SyntaxError family from seeds_perturbed.jsonl)
# ---------------------------------------------------------------------------
def load_ood_syntax_outputs() -> List[str]:
    path = PROJECT_ROOT / "data" / "ood_benchmark" / "seeds_perturbed.jsonl"
    outs: List[str] = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("perturbation_family") == "syntax_error":
                outs.append(r["perturbed_output"])
    return outs


# ---------------------------------------------------------------------------
# Prompt templating
# ---------------------------------------------------------------------------
def build_prompt(q: str, tool_call: str, tool_output: str) -> str:
    return (
        "Solve the problem. Use the tool result, then put the final answer "
        "inside \\boxed{}.\n"
        f"Problem: {q}\n"
        f"<tool>{tool_call}</tool>\n"
        f"<obs>{tool_output}</obs>\n"
        "Answer: "
    )


BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def extract_boxed(text: str) -> str | None:
    m = BOXED_RE.search(text)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--group_size", type=int, default=2)
    p.add_argument("--max_new_tokens", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ood_inject_step", type=int, default=-1,
                   help=">=0 to enable; replaces tool output with a "
                        "SyntaxError variant starting at this step")
    p.add_argument("--out_jsonl", type=str, default=None,
                   help="Per-step metrics JSONL output (default auto-named)")
    p.add_argument("--out_log", type=str, default=None,
                   help="Stdout log file (default auto-named)")
    p.add_argument("--output_dir", type=str, default=None,
                   help="If set, save the LoRA adapter into "
                        "<output_dir>/step_<final_step>/lora at the end of "
                        "training. Used as the matched-step baseline ckpt "
                        "when re-testing motivation_figure / A1.")
    return p.parse_args()


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s); st.flush()
    def flush(self):
        for st in self.streams:
            st.flush()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    tag = "ood" if args.ood_inject_step >= 0 else "clean"
    log_path = Path(args.out_log) if args.out_log else (
        RESULTS_DIR / f"baseline_simpletir_{tag}.log")
    jsonl_path = Path(args.out_jsonl) if args.out_jsonl else (
        RESULTS_DIR / f"baseline_simpletir_{tag}.jsonl")

    log_file = open(log_path, "w")
    sys.stdout = Tee(sys.__stdout__, log_file)
    jf = open(jsonl_path, "w")

    print("=" * 72)
    print(f"  SimpleTIR baseline   tag={tag}")
    print("=" * 72)
    print(f"  steps={args.steps}  group={args.group_size}  "
          f"max_new={args.max_new_tokens}  lr={args.lr}  "
          f"ood_inject_step={args.ood_inject_step}")

    # ---- Load model ----
    print("\n[1] Loading Qwen3-14B QLoRA ...")
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    )
    from peft import (
        LoraConfig, get_peft_model, prepare_model_for_kbit_training,
    )
    import bitsandbytes as bnb

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, quantization_config=bnb_cfg,
        device_map={"": 0}, trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    print(f"    loaded in {time.time()-t0:.1f}s")
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
    ))
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    optim = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    trainable: {n_train/1e6:.2f} M params")

    ood_outputs = load_ood_syntax_outputs() if args.ood_inject_step >= 0 else []
    if ood_outputs:
        print(f"    loaded {len(ood_outputs)} SyntaxError variants for OOD")

    # ---- Training loop ----
    print("\n[2] GRPO loop")
    print(f"{'step':>4} {'rew':>5} {'logp':>8} {'std_lp':>8} "
          f"{'gnorm':>9} {'void':>5} {'ood':>4}  {'sec':>5}")

    for step in range(args.steps):
        prob = PROBLEMS[step % len(PROBLEMS)]
        ood_now = (args.ood_inject_step >= 0
                   and step >= args.ood_inject_step)

        # Run / fake the tool
        if ood_now:
            tool_output = ood_outputs[step % len(ood_outputs)]
        else:
            try:
                tool_output = str(eval(prob["tool"], {"__builtins__": {}}, {}))
            except Exception as e:
                tool_output = f"Error: {e}"

        prompt = build_prompt(prob["q"], prob["tool"], tool_output)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
        prompt_len = prompt_ids.shape[1]

        # ---- Rollout group: g=2 generations ----
        model.eval()
        gen_ids_list = []
        with torch.no_grad():
            for _ in range(args.group_size):
                out = model.generate(
                    prompt_ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
                gen_ids_list.append(out[0])  # 1D tensor, prompt + answer

        # Pad to common length, build batch [g, L]
        max_len = max(t.shape[0] for t in gen_ids_list)
        batch_ids = torch.full(
            (args.group_size, max_len), tokenizer.pad_token_id,
            dtype=torch.long, device="cuda")
        attn = torch.zeros(
            (args.group_size, max_len), dtype=torch.long, device="cuda")
        for i, t in enumerate(gen_ids_list):
            batch_ids[i, :t.shape[0]] = t
            attn[i, :t.shape[0]] = 1

        # Compute rewards
        rewards = []
        ans_lens = []
        n_void = 0
        for i, t in enumerate(gen_ids_list):
            ans_text = tokenizer.decode(
                t[prompt_len:], skip_special_tokens=True)
            extracted = extract_boxed(ans_text)
            if extracted is None:
                rewards.append(0.0)
                n_void += 1
            else:
                rewards.append(1.0 if extracted == prob["ans"] else 0.0)
            ans_lens.append(int((t.shape[0] - prompt_len)))

        rewards_t = torch.tensor(rewards, device="cuda", dtype=torch.float32)
        if rewards_t.std() > 1e-8:
            advantages = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)
        else:
            advantages = rewards_t - rewards_t.mean()  # all-zero if no signal

        # ---- Forward in train mode for log-prob over answer tokens ----
        model.train()
        out = model(
            input_ids=batch_ids,
            attention_mask=attn,
            use_cache=False,
        )
        logits = out.logits  # [g, L, V]
        # log-prob of token t given <t : align logits[:, :-1] with ids[:, 1:]
        logp_all = torch.nn.functional.log_softmax(
            logits[:, :-1, :].float(), dim=-1)
        target_ids = batch_ids[:, 1:]
        token_logp = logp_all.gather(
            -1, target_ids.unsqueeze(-1)).squeeze(-1)  # [g, L-1]

        # Mask: only answer tokens (positions >= prompt_len-1 in shifted index)
        ans_mask = torch.zeros_like(token_logp)
        for i, t in enumerate(gen_ids_list):
            start = prompt_len - 1
            end = t.shape[0] - 1
            ans_mask[i, start:end] = 1.0

        ans_token_count = ans_mask.sum(dim=-1).clamp(min=1.0)
        mean_logp_per_seq = (token_logp * ans_mask).sum(-1) / ans_token_count
        loss = -(advantages * mean_logp_per_seq).mean()

        optim.zero_grad(set_to_none=True)
        loss.backward()
        # grad_norm (unclipped) over LoRA params
        total_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_sq += float(p.grad.detach().float().pow(2).sum().item())
        grad_norm = total_sq ** 0.5
        # Clip to a large value just to prevent NaN propagation; keep raw norm in log
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_norm=10.0,
        )
        optim.step()

        # ---- Per-step metrics ----
        step_t = time.time()
        rec = {
            "step": step,
            "ood_injected": ood_now,
            "mean_reward": float(rewards_t.mean().item()),
            "mean_logp": float(mean_logp_per_seq.mean().item()),
            "std_logp": float(mean_logp_per_seq.std().item()) if args.group_size > 1 else 0.0,
            "grad_norm": grad_norm,
            "void_turn_rate": n_void / args.group_size,
            "loss": float(loss.item()),
            "ans_lens": ans_lens,
        }
        jf.write(json.dumps(rec) + "\n")
        jf.flush()

        print(f"{step:>4d} {rec['mean_reward']:>5.2f} "
              f"{rec['mean_logp']:>8.3f} {rec['std_logp']:>8.3f} "
              f"{grad_norm:>9.3f} {rec['void_turn_rate']:>5.2f} "
              f"{int(ood_now):>4d}  -")

    print("\n[3] DONE")
    peak = torch.cuda.max_memory_allocated()
    print(f"  peak GPU mem: {peak/1024**2:.1f} MiB")
    print(f"  jsonl log:    {jsonl_path}")

    if args.output_dir:
        ckpt = Path(args.output_dir) / f"step_{args.steps:04d}"
        ckpt.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt / "lora"))
        print(f"  LoRA ckpt:    {ckpt}/lora")

    jf.close()
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
