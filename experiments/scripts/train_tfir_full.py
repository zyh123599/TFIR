"""
TFIR full training loop (W2 smoke) — extends baseline_simpletir.py with the
three TFIR components: ConditionalEncoder, IB compression loss, and the
gradient-correction safety valve.

Scope (W2 smoke, 2026-04-08)
----------------------------
Same minimal GRPO loop as baseline_simpletir.py (20 inline arithmetic
problems, group=2, max_new=48). On top of that we:

  1. Build full_mask / history_mask via tfir.masking.build_masks using
     the Qwen3 NATIVE tool-feedback markers <tool_response> (151665) and
     </tool_response> (151666). The baseline used <obs>/</obs> which
     tokenize to 3 tokens each — useless as single-id boundaries — so
     train_tfir_full.py uses Qwen3's special tool-response tokens
     directly in the prompt template.
  2. Run ConditionalEncoder on hidden_states[-4] of the rollout sequences
     to obtain (mu_theta, log_sigma_theta, mu_phi, log_sigma_phi) and
     compute L_compress.
  3. Assemble L_TFIR via tfir.tfir_loss with a beta warmup
     (target=0.1, warmup=50 steps — so a 50-step smoke run keeps beta=0
     throughout, but L_compress is still computed and logged).
  4. Apply the gradient-correction safety valve coeff = min(1, eps/I_zo)
     to BOTH the LLM LoRA params and the encoder params, then step
     a single merged optimizer.

L_task implementation (D8 closed 2026-04-08):
A lightweight Linear(z_dim, vocab_size) "answer head" projects mu_theta
(the deterministic mean of p_theta(z_t|h_t,o_t)) into vocabulary logits
and is trained with cross-entropy against the FIRST TOKEN of the
\boxed{...} answer span. This is the simplified single-token variant
of D8 option (a) — sufficient to drive a non-zero gradient through the
encoder backbone via L_task and to verify that the auxiliary path is
alive end-to-end. Initial CE should be ≈ log(vocab_size) ≈ 11.93 for
a freshly initialized head.

Per-step metrics → experiments/results/w2_tfir_smoke.jsonl
Stdout log     → experiments/results/w2_tfir_smoke.log
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from src.tfir import (
    ConditionalEncoder,
    tfir_loss,
    l_compress as calc_l_compress,
    compute_correction_coeff,
    apply_grad_correction,
    build_masks,
)

MODEL_PATH = os.environ.get("TFIR_MODEL_PATH", "Qwen/Qwen3-14B")
LORA_R = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Qwen3 native single-token tool-feedback markers (verified 2026-04-08).
TOOL_START_ID = 151665   # <tool_response>
TOOL_END_ID = 151666     # </tool_response>

# Qwen3-14B hidden size
HIDDEN_DIM = 5120
Z_DIM = 512
DEFAULT_HIDDEN_LAYER = -4   # consistent with W2 smoke

# ---------------------------------------------------------------------------
# 20 inline math problems (legacy, kept for backward compat with W2-W4 runs).
# ---------------------------------------------------------------------------
INLINE_PROBLEMS: List[Dict[str, Any]] = [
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


def load_gsm8k_problems(n: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    """Load GSM8K train problems in the same schema as INLINE_PROBLEMS."""
    import re as _re
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    calc_re = _re.compile(r"<<([^>]+)>>")
    problems: List[Dict[str, Any]] = []
    for item in ds:
        ans = item["answer"].split("####")[-1].strip().replace(",", "")
        calcs = calc_re.findall(item["answer"])
        if calcs:
            last = calcs[-1]
            tool_expr = last.split("=")[0].strip() if "=" in last else last
        else:
            tool_expr = f"print({ans})"
        problems.append({"q": item["question"], "tool": tool_expr, "ans": ans})
    return problems


def load_debug_problems(n: int = 164, seed: int = 42) -> List[Dict[str, Any]]:
    """Load humanevalpack python debug problems.

    Returns items in a schema compatible with the rest of the training
    loop (``q``, ``tool``, ``ans``) plus the extra fields the debug
    rollout / reward needs (``prompt`` for the declaration, ``test``,
    ``entry_point``, ``buggy_solution``, ``canonical_solution``,
    ``bug_type``).

    The expected pipeline per step (interpreted as a 2-turn rollout):
      turn 1 (pre-rollout): run buggy code → capture stderr → embed it
                            as ``tool_output`` inside <tool_response>…
      turn 2 (post-rollout): extract fix from model generation → run
                             prompt+fix+test in subprocess → reward.
    """
    path = PROJECT_ROOT / "data" / "humanevalpack" / "python_debug.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"humanevalpack jsonl not found at {path}; run "
            f"data/build_debug_dataset.py or download via "
            f"data/humanevalpack/python_debug.jsonl")
    items: List[Dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            it = json.loads(line)
            full_buggy = it["prompt"] + it["buggy_solution"]
            q = (
                "Fix the following buggy Python function so it passes the "
                "unit tests.\n\n"
                f"Buggy code:\n```python\n{full_buggy.rstrip()}\n```\n\n"
                "Use the Python interpreter output to find the fix."
            )
            items.append({
                "q": q,
                "tool": f"run_tests({it['entry_point']})",
                "ans": it["canonical_solution"],
                "prompt": it["prompt"],
                "buggy_solution": it["buggy_solution"],
                "canonical_solution": it["canonical_solution"],
                "test": it["test"],
                "entry_point": it["entry_point"],
                "bug_type": it["bug_type"],
                "task_id": it["task_id"],
            })
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[: min(n, len(items))]


# ---------------------------------------------------------------------------
# Debug-task helpers (subprocess exec, code extraction, reward)
# ---------------------------------------------------------------------------
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def _run_python_code(
    full_code: str, timeout: float = 10.0,
) -> tuple[int, str]:
    """Execute python source via ``python -c`` and return (rc, stderr)."""
    try:
        r = subprocess.run(
            [sys.executable, "-c", full_code],
            capture_output=True, text=True, timeout=timeout,
        )
        return r.returncode, (r.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "TimeoutError: execution exceeded time limit"
    except Exception as e:
        return 1, f"ExecError: {e}"


def run_buggy_for_feedback(prob: Dict[str, Any]) -> str:
    """Turn-1 tool call: run the buggy code to get the real traceback.

    Returned string is used verbatim as the tool feedback o_t embedded
    inside <tool_response>...</tool_response> in the prompt. If the
    buggy code somehow passes (shouldn't happen for humanevalpack, which
    we've verified 164/164 buggy-fail), we return a fallback string so
    the policy still sees *some* non-empty tool feedback.
    """
    full_code = (
        prob["prompt"] + prob["buggy_solution"] + "\n" + prob["test"]
    )
    rc, err = _run_python_code(full_code)
    if rc == 0:
        return "Tests passed (unexpected — buggy should fail)."
    return err or "Tests failed (no stderr captured)."


def extract_fix_code(
    text: str, entry_point: str | None = None,
) -> str | None:
    """Pull the fix body out of model generation text.

    The debug prompt in ``build_debug_prompt`` ends with an *open*
    ```python fence, so the generated text normally begins **inside**
    the code block without its own opening marker. We handle three
    cases, in order of specificity:

      1. text contains a full fenced block (opening + closing ```):
         take the body of the first such block.
      2. text has no opening ``` but contains a closing ```: the fence
         was opened by the prompt — take everything before the first
         closing ``` as the fix body.
      3. text has neither fence: fall back to a raw ``def <ep>`` block
         (non-greedy until blank line / next def / EOF), with any
         trailing ``` marker stripped.
      4. last resort: treat the whole text as the fix body.
    """
    # Strategy 1: full fenced block in the generation itself.
    m = _CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip() or None

    # Strategy 2: the prompt already opened the fence. The generated
    # text is the body (and possibly a closing ``` marker). Everything
    # before the first ``` is the fix.
    if "```" in text:
        body = text.split("```", 1)[0].strip()
        if body:
            return body

    # Strategy 3: raw def block without fences.
    if entry_point:
        pat = re.compile(
            r"(def\s+" + re.escape(entry_point) +
            r"\s*\(.*?)(?=\n\s*\n|\ndef\s|\Z)",
            re.DOTALL,
        )
        m2 = pat.search(text)
        if m2:
            body = m2.group(1)
            # Strip a trailing ```-fence line if any leaked in.
            body = re.sub(r"\n\s*```.*$", "", body, flags=re.DOTALL)
            body = body.rstrip()
            if body:
                return body

    # Strategy 4: last resort — take everything that looks like python.
    stripped = text.strip()
    return stripped or None


def debug_reward(
    fix_body: str | None, prob: Dict[str, Any], timeout: float = 10.0,
) -> float:
    """Run prompt+fix+test in subprocess; return 1.0 if all tests pass."""
    if fix_body is None:
        return 0.0
    # Two strategies, whichever parses:
    #  (1) If the fix starts with `def <entry_point>(`, it's a full
    #      redefinition — prepend the prompt's *imports* only (first
    #      few lines that look like imports), or just the whole prompt
    #      (safer), and run.
    #  (2) Otherwise treat it as a bare body and splice after the
    #      declaration as `prompt + body + test`.
    ep = prob["entry_point"]
    if re.search(r"^\s*def\s+" + re.escape(ep) + r"\s*\(", fix_body, re.M):
        # Full function: bring in prompt imports/declarations by
        # keeping the prompt's leading lines up to (not including) the
        # function's `def`.
        lines = prob["prompt"].splitlines()
        pre = []
        for ln in lines:
            if re.match(r"\s*def\s+" + re.escape(ep) + r"\s*\(", ln):
                break
            pre.append(ln)
        full_code = "\n".join(pre) + "\n" + fix_body + "\n" + prob["test"]
    else:
        full_code = (
            prob["prompt"] + fix_body + "\n" + prob["test"]
        )
    rc, _ = _run_python_code(full_code, timeout=timeout)
    return 1.0 if rc == 0 else 0.0


def load_ood_syntax_outputs() -> List[str]:
    path = PROJECT_ROOT / "data" / "ood_benchmark" / "seeds_perturbed.jsonl"
    outs: List[str] = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("perturbation_family") == "syntax_error":
                outs.append(r["perturbed_output"])
    return outs


def load_ood_syntax_records() -> List[Dict[str, Any]]:
    """Backwards-compat shim: returns SyntaxError-family records."""
    return load_ood_records("syntax_error")


VALID_OOD_FAMILIES = {
    "syntax_error", "timeout", "format_drift", "silent_failure",
    # code_error is generated on-the-fly from code_debug_perturbations;
    # it has no seeds_perturbed.jsonl records so load_ood_records must
    # skip it.
    "code_error",
}


def load_ood_records(family: str) -> List[Dict[str, Any]]:
    """Returns the full perturbed-record for the requested family.

    The training loop uses this to (a) get the perturbed_output string
    to splice in as the OOD tool feedback and (b) log which variant
    was sampled per step (perturbation_variant field).

    ``code_error`` is not pre-recorded — it's generated per-step from
    the live buggy-code traceback, so this function returns an empty
    list for it and the training loop handles that case inline.
    """
    if family not in VALID_OOD_FAMILIES:
        raise ValueError(
            f"--ood_family must be one of {sorted(VALID_OOD_FAMILIES)}; "
            f"got {family!r}")
    if family == "code_error":
        return []
    path = PROJECT_ROOT / "data" / "ood_benchmark" / "seeds_perturbed.jsonl"
    out: List[Dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("perturbation_family") == family:
                out.append(r)
    if not out:
        raise RuntimeError(
            f"no perturbed records found for family={family!r}")
    return out


def build_prompt(q: str, tool_call: str, tool_output: str) -> str:
    """Use Qwen3 native <tool_response>...</tool_response> so the markers
    tokenize to single ids (151665 / 151666) that build_masks can find."""
    return (
        "Solve the problem. Use the tool result, then put the final answer "
        "inside \\boxed{}.\n"
        f"Problem: {q}\n"
        f"<tool_call>{tool_call}</tool_call>\n"
        f"<tool_response>{tool_output}</tool_response>\n"
        "Answer: "
    )


def build_debug_prompt(q: str, tool_call: str, tool_output: str) -> str:
    """Debug-task prompt. Same <tool_response> markers as GSM8K (so
    build_masks finds the observation span), but the post-response
    instruction asks for fenced ```python code rather than a boxed
    numeric answer."""
    return (
        "You are a Python debugging assistant. Below is a buggy function "
        "and the interpreter error it produces. Rewrite the function so "
        "it passes the tests. Put your fixed function inside a ```python "
        "code block.\n"
        f"Problem: {q}\n"
        f"<tool_call>{tool_call}</tool_call>\n"
        f"<tool_response>{tool_output}</tool_response>\n"
        "Fixed code:\n```python\n"
    )


BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*\.?\d*)")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def is_void_turn(text: str) -> bool:
    """SimpleTIR void-turn detection: a turn is void if it contains
    neither a code block nor a final answer marker."""
    has_code = '```python' in text or '```\n' in text
    has_answer = ('####' in text or r'\boxed{' in text
                  or 'All tests passed' in text)
    return not has_code and not has_answer


def extract_answer(text: str) -> str | None:
    """Extract the model's predicted answer from generated text.

    Tries three strategies in order:
      1. \\boxed{...} (the format our prompt asks for)
      2. #### <number> (GSM8K native format the model might produce)
      3. Last number in the text (fallback)
    Returns a cleaned numeric string or None.
    """
    m = BOXED_RE.search(text)
    if m:
        return m.group(1).strip().replace(",", "")
    m = HASH_RE.search(text)
    if m:
        return m.group(1).strip().replace(",", "")
    nums = NUMBER_RE.findall(text)
    if nums:
        return nums[-1].replace(",", "")
    return None


def answers_match(predicted: str | None, expected: str) -> bool:
    """Numeric comparison with tolerance for float answers."""
    if predicted is None:
        return False
    try:
        return abs(float(predicted) - float(expected)) < 1e-3
    except (ValueError, OverflowError):
        return predicted.strip() == expected.strip()


def get_debug_target_id(
    row_ids: torch.Tensor,
    prompt_len: int,
    tokenizer,
    prob: Dict[str, Any],
    fallback_id: int,
) -> int:
    """Debug-task analogue of get_answer_target_id.

    L_task target = first token of the extracted fix code (what the
    model itself produced). Falls back to the first token of the
    canonical_solution if nothing parseable was generated, so L_task
    always has a supervised signal.
    """
    text = tokenizer.decode(
        row_ids[prompt_len:].tolist(), skip_special_tokens=True)
    fix = extract_fix_code(text, prob.get("entry_point"))
    if fix:
        ids = tokenizer.encode(fix, add_special_tokens=False)
        if ids:
            return int(ids[0])
    # Fallback: first token of canonical_solution
    canon = prob.get("canonical_solution") or ""
    ids = tokenizer.encode(canon, add_special_tokens=False)
    if ids:
        return int(ids[0])
    return int(fallback_id)


def get_answer_target_id(
    row_ids: torch.Tensor,
    prompt_len: int,
    tokenizer,
    fallback_id: int,
) -> int:
    """First token id of the \\boxed{...} content in the generated answer.

    Strategy (kept deliberately simple — see D8 closure note):
      1. Decode the post-prompt slice to text.
      2. Regex-match \\boxed{(.+?)}.
      3. Re-tokenize the matched content and return its first token id.
      4. Fallback: ``fallback_id`` (typically the EOS / pad id) if no
         boxed span exists in the row (void turn).

    Re-tokenizing the boxed content cannot guarantee bytewise-identical
    ids to the original generation (BPE merge boundaries depend on
    surrounding context), but for L_task we only need a single target
    *token id*, not positional alignment in the row, so this round-trip
    is acceptable. The point of L_task is to keep z_t predictive of the
    answer; the exact target token's identity matters less than its
    semantic anchor on the answer string.
    """
    text = tokenizer.decode(
        row_ids[prompt_len:].tolist(), skip_special_tokens=True)
    ans = extract_answer(text)
    if ans:
        ids = tokenizer.encode(ans, add_special_tokens=False)
        if ids:
            return int(ids[0])
    return int(fallback_id)


def get_beta(step: int, warmup_steps: int = 50, target: float = 0.1) -> float:
    """Linear ramp after `warmup_steps`. With warmup=50 + smoke=50 the
    whole smoke run holds beta=0; we still compute and log L_compress so
    we can verify the IB pipeline is alive end-to-end."""
    if step < warmup_steps:
        return 0.0
    progress = (step - warmup_steps) / 50.0
    return min(target, target * progress)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--group_size", type=int, default=2)
    p.add_argument("--max_new_tokens", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ood_inject_step", type=int, default=-1)
    p.add_argument("--ood_family", type=str, default="syntax_error",
                   choices=sorted(VALID_OOD_FAMILIES),
                   help="Which OOD perturbation family to inject "
                        "(only used when --ood_inject_step >= 0)")
    p.add_argument("--beta_target", type=float, default=0.1)
    p.add_argument("--beta_warmup", type=int, default=50)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--epsilon", type=float, default=1.0,
                   help="Gradient correction threshold. Use 'inf' to "
                        "disable gradient correction entirely.")
    p.add_argument("--out_jsonl", type=str, default=None)
    p.add_argument("--out_log", type=str, default=None)
    p.add_argument("--save_every", type=int, default=0,
                   help=">0 to save a checkpoint every N steps "
                        "(also at the final step) into --output_dir")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Checkpoint directory; required if --save_every>0")
    p.add_argument("--detach_for_task", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="D11(a) fix: detach mu_theta before passing to "
                        "answer_head so L_task only updates the head and "
                        "the encoder backbone receives gradients exclusively "
                        "from L_compress. Default ON. Pass --no-detach_for_task "
                        "to reproduce the legacy (pre-D11a) coupling.")
    p.add_argument("--data_source", choices=["inline", "gsm8k", "debug"],
                   default="gsm8k",
                   help="Training problem source. 'inline'=20 legacy "
                        "arithmetic problems; 'gsm8k'=GSM8K train; "
                        "'debug'=humanevalpack python debug tasks.")
    p.add_argument("--dataset", choices=["inline", "gsm8k", "debug"],
                   default=None,
                   help="Alias for --data_source. When set, overrides "
                        "--data_source. Exists so --dataset debug works "
                        "in CLI calls that mirror paper notation.")
    p.add_argument("--n_problems", type=int, default=200,
                   help="Number of problems to load from the chosen "
                        "--data_source (gsm8k→200 default, debug→164 max)")
    p.add_argument("--ood_variant", type=str, default=None,
                   help="Pin OOD to a specific variant within the family "
                        "(e.g. 'rust_style' inside code_error). If None, "
                        "the family's variants are sampled uniformly.")
    p.add_argument("--method", choices=["grpo", "simpletir", "tfir"],
                   default="tfir",
                   help="Training method. 'grpo'=standard GRPO baseline; "
                        "'simpletir'=GRPO + void turn filtering; "
                        "'tfir'=full TFIR (default).")
    p.add_argument("--extraction_layer", type=int, default=-4,
                   help="Which transformer hidden layer to extract for "
                        "the encoder. Negative = from end (default -4). "
                        "Positive = absolute layer index.")
    p.add_argument("--encoder_arch", choices=["shared", "independent"],
                   default="shared",
                   help="Encoder backbone architecture. 'shared'=single MLP "
                        "with two masks (default). 'independent'=two "
                        "separate MLPs for p_theta and q_phi.")
    return p.parse_args()


def save_checkpoint(
    step: int,
    output_dir: Path,
    model,
    encoder,
    z_proj,
) -> None:
    """Save LoRA adapter + encoder + z_proj into output_dir/step_NNNN/."""
    p = Path(output_dir) / f"step_{step:04d}"
    p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(p / "lora"))
    torch.save(encoder.state_dict(), p / "encoder.pt")
    torch.save(z_proj.state_dict(), p / "z_proj.pt")
    print(f"    [ckpt] saved step {step} -> {p}")


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            try:
                st.write(s); st.flush()
            except (ValueError, OSError):
                pass
    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except (ValueError, OSError):
                pass


def main() -> int:
    args = parse_args()
    # --dataset is an alias for --data_source; if set, it wins.
    if args.dataset is not None:
        args.data_source = args.dataset
    # Debug task needs more generation room than arithmetic. Auto-bump
    # the default (48) up to 384 unless the user passed something
    # larger explicitly. 384 covers HumanEvalFix functions with long
    # docstrings (e.g. pluck, ~350 gen tokens needed to complete the
    # body). Still fits under ~35 GiB at group_size=2 on Qwen3-14B QLoRA.
    if args.data_source == "debug" and args.max_new_tokens < 384:
        args.max_new_tokens = 384
    # For non-TFIR methods, zero out the auxiliary losses so the encoder
    # forward pass still runs (fair compute) but has no effect on updates.
    if args.method in ("grpo", "simpletir"):
        args.beta_target = 0.0
        args.gamma = 0.0
        args.beta_warmup = 0
    torch.manual_seed(args.seed)

    log_path = Path(args.out_log) if args.out_log else (
        RESULTS_DIR / "w2_tfir_smoke.log")
    jsonl_path = Path(args.out_jsonl) if args.out_jsonl else (
        RESULTS_DIR / "w2_tfir_smoke.jsonl")

    log_file = open(log_path, "w")
    sys.stdout = Tee(sys.__stdout__, log_file)
    jf = open(jsonl_path, "w")

    print("=" * 72)
    print("  TFIR full smoke   train_tfir_full.py")
    print("=" * 72)
    print(f"  steps={args.steps}  group={args.group_size}  "
          f"max_new={args.max_new_tokens}  lr={args.lr}  "
          f"ood_inject_step={args.ood_inject_step}")
    print(f"  beta_target={args.beta_target}  beta_warmup={args.beta_warmup}  "
          f"gamma={args.gamma}  epsilon={args.epsilon}")
    print(f"  method={args.method}  data_source={args.data_source}  "
          f"extraction_layer={args.extraction_layer}  "
          f"encoder_arch={args.encoder_arch}")
    print(f"  TOOL_START_ID={TOOL_START_ID}  TOOL_END_ID={TOOL_END_ID}")

    # ---- Load problems ----
    if args.data_source == "gsm8k":
        PROBLEMS = load_gsm8k_problems(n=args.n_problems, seed=args.seed)
        print(f"  loaded {len(PROBLEMS)} GSM8K train problems")
    elif args.data_source == "debug":
        PROBLEMS = load_debug_problems(n=args.n_problems, seed=args.seed)
        bugs = {}
        for p in PROBLEMS:
            bugs[p["bug_type"]] = bugs.get(p["bug_type"], 0) + 1
        print(f"  loaded {len(PROBLEMS)} humanevalpack debug problems")
        print(f"  bug_type distribution: {bugs}")
    else:
        PROBLEMS = INLINE_PROBLEMS
        print(f"  using {len(PROBLEMS)} inline arithmetic problems")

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

    # ---- Encoder ----
    # Kept in float32: (a) LayerNorm in bf16 hits a known dtype-mismatch
    # path under peft.prepare_model_for_kbit_training, (b) the KL math in
    # l_compress needs fp32 anyway for numerical stability, (c) 6.3 M
    # params @ fp32 = ~25 MiB, negligible against the 26 GiB headroom.
    encoder = ConditionalEncoder(
        hidden_dim=HIDDEN_DIM, z_dim=Z_DIM,
        independent=(args.encoder_arch == "independent"),
    ).to(model.device).to(torch.float32)
    n_enc = sum(p.numel() for p in encoder.parameters())
    print(f"    encoder params: {n_enc/1e6:.2f} M  (z_dim={Z_DIM})")

    # ---- z_proj (D12(c) replaces the old answer_head) ----
    # The legacy "answer_head = Linear(z_dim, vocab=151936)" had two
    # problems flagged in W3:
    #   (i) 77.79 M params dominated grad_norm → motivated D11 detach
    #   (ii) After detach (D11a) the head was forced to learn from random
    #        encoder features → l_task plateaued at log(vocab) (D12).
    #
    # D12(c) replaces it with a small Linear(z_dim → hidden_dim) followed
    # by the (frozen) base LM head. This recycles the model's pretrained
    # token-embedding geometry as the answer-prediction surface, so even
    # when mu_theta is detached the projection can move z_t into a
    # region of hidden-state space where lm_head's existing rows already
    # decode toward the right answer token. Bias=False; fp32; small init
    # std=0.01 keeps the initial logits close to the LM head's mean
    # response so L_task starts well below log(vocab).
    vocab_size = model.config.vocab_size
    z_proj = torch.nn.Linear(
        Z_DIM, HIDDEN_DIM, bias=False,
    ).to(model.device).to(torch.float32)
    # std=0.1: an earlier smoke with std=0.01 gave initial L_task ≈
    # log(vocab) because z_proj outputs were ~0.23 in norm — far too
    # small to push lm_head off its uniform-prior response. std=0.1
    # gives outputs ~2.3 in norm, which is in the same order as a
    # typical LLM hidden state at the lm_head layer.
    torch.nn.init.normal_(z_proj.weight, std=0.1)
    n_zp = sum(p.numel() for p in z_proj.parameters())
    print(f"    z_proj params: {n_zp/1e6:.2f} M  "
          f"(z_dim={Z_DIM} -> hidden={HIDDEN_DIM})")
    # Sanity: lm_head is frozen (it lives inside the QLoRA base model
    # which has requires_grad=False on every non-LoRA param). We do NOT
    # wrap the lm_head call in torch.no_grad(): that would block the
    # very gradient path z_proj exists for. Freezing is enforced by
    # requires_grad=False on lm_head.weight, not by no_grad.
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        # Fallback for peft proxy
        lm_head = model.lm_head
    print(f"    lm_head: {type(lm_head).__name__} "
          f"weight.dtype={lm_head.weight.dtype} "
          f"requires_grad={lm_head.weight.requires_grad}")

    # ---- Merged optimizer over LoRA + encoder + z_proj ----
    all_params = (
        [p for p in model.parameters() if p.requires_grad]
        + list(encoder.parameters())
        + list(z_proj.parameters())
    )
    optim = torch.optim.AdamW(all_params, lr=args.lr)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    LoRA trainable: {n_train/1e6:.2f} M params")

    ood_records = (load_ood_records(args.ood_family)
                   if args.ood_inject_step >= 0 else [])
    if ood_records:
        print(f"    loaded {len(ood_records)} {args.ood_family} variants for OOD")

    # Debug OOD family is generated on-the-fly from code_debug_perturbations.
    code_debug_pert = None
    if args.data_source == "debug" and args.ood_inject_step >= 0 and args.ood_family == "code_error":
        from data.ood_benchmark import code_debug_perturbations as code_debug_pert  # noqa
        print(f"    code_error OOD: will generate per-step via code_debug_perturbations"
              + (f" (pinned variant={args.ood_variant})" if args.ood_variant else " (uniform over 5 variants)"))

    # ---- Training loop ----
    print("\n[2] TFIR loop")
    print(f"{'step':>4} {'rew':>5} {'logp':>8} {'gnorm':>9} "
          f"{'void':>5} {'beta':>6} {'l_cmp':>10} {'l_tsk':>7} "
          f"{'coef':>6} {'enc_g0':>9} {'sec':>5}")

    loop_t0 = time.time()
    for step in range(args.steps):
        prob = PROBLEMS[step % len(PROBLEMS)]
        ood_now = (args.ood_inject_step >= 0
                   and step >= args.ood_inject_step)

        ood_variant = None
        if args.data_source == "debug":
            # Turn 1: run buggy code to get a *real* Python traceback.
            clean_feedback = run_buggy_for_feedback(prob)
            if ood_now and args.ood_family == "code_error":
                # Perturb the real traceback into OOD dialect.
                rng_step = random.Random(args.seed * 1_000_003 + step)
                if args.ood_variant:
                    variants = dict(code_debug_pert.CODE_ERROR_VARIANTS)
                    if args.ood_variant not in variants:
                        raise ValueError(
                            f"--ood_variant={args.ood_variant!r} not in "
                            f"{list(variants)}")
                    tool_output = variants[args.ood_variant](clean_feedback, rng_step)
                    ood_variant = args.ood_variant
                else:
                    res = code_debug_pert.apply(
                        clean_feedback, rng_step, family="code_error")
                    tool_output = res.perturbed
                    ood_variant = res.variant
            else:
                tool_output = clean_feedback
            prompt = build_debug_prompt(prob["q"], prob["tool"], tool_output)
        else:
            if ood_now:
                rec = ood_records[step % len(ood_records)]
                tool_output = rec["perturbed_output"]
                ood_variant = rec.get("perturbation_variant")
            else:
                try:
                    tool_output = str(eval(prob["tool"], {"__builtins__": {}}, {}))
                except Exception as e:
                    tool_output = f"Error: {e}"
            prompt = build_prompt(prob["q"], prob["tool"], tool_output)

        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
        prompt_len = prompt_ids.shape[1]

        # ---- Rollout group (batch generate) ----
        model.eval()
        with torch.no_grad():
            prompt_batch = prompt_ids.expand(args.group_size, -1)
            attn_for_gen = torch.ones_like(prompt_batch)
            out = model.generate(
                prompt_batch,
                attention_mask=attn_for_gen,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            # Strip trailing padding (pad_token_id == eos_token_id for Qwen)
            gen_ids_list = []
            for i in range(args.group_size):
                seq = out[i]
                # Find the actual length: everything up to and including
                # the first eos AFTER the prompt, or the full sequence
                gen_part = seq[prompt_len:]
                eos_positions = (gen_part == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_positions) > 0:
                    actual_len = prompt_len + eos_positions[0].item() + 1
                else:
                    actual_len = seq.shape[0]
                gen_ids_list.append(seq[:actual_len])

        max_len = max(t.shape[0] for t in gen_ids_list)
        batch_ids = torch.full(
            (args.group_size, max_len), tokenizer.pad_token_id,
            dtype=torch.long, device="cuda")
        attn = torch.zeros(
            (args.group_size, max_len), dtype=torch.long, device="cuda")
        for i, t in enumerate(gen_ids_list):
            batch_ids[i, :t.shape[0]] = t
            attn[i, :t.shape[0]] = 1

        rewards = []
        ans_lens = []
        n_void = 0
        for i, t in enumerate(gen_ids_list):
            ans_text = tokenizer.decode(
                t[prompt_len:], skip_special_tokens=True)
            if args.data_source == "debug":
                # Turn 2: extract fix, run prompt+fix+test in subprocess.
                fix = extract_fix_code(ans_text, prob.get("entry_point"))
                if fix is None:
                    rewards.append(0.0)
                    n_void += 1
                else:
                    rewards.append(debug_reward(fix, prob))
            else:
                extracted = extract_answer(ans_text)
                if extracted is None:
                    rewards.append(0.0)
                    n_void += 1
                else:
                    rewards.append(
                        1.0 if answers_match(extracted, prob["ans"]) else 0.0)
            ans_lens.append(int((t.shape[0] - prompt_len)))

        rewards_t = torch.tensor(rewards, device="cuda", dtype=torch.float32)
        if rewards_t.std() > 1e-8:
            advantages = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)
        else:
            advantages = rewards_t - rewards_t.mean()

        # ---- SimpleTIR: build validity mask (1=non-void, 0=void) ----
        # Advantages are estimated from ALL rollouts (above), but only
        # non-void rollouts contribute to the gradient update.
        if args.method == "simpletir":
            valid_flags = []
            for i, t in enumerate(gen_ids_list):
                txt = tokenizer.decode(
                    t[prompt_len:], skip_special_tokens=True)
                valid_flags.append(0.0 if is_void_turn(txt) else 1.0)
            valid_mask = torch.tensor(
                valid_flags, device="cuda", dtype=torch.float32)
            # If all rollouts are void, keep them all to avoid zero grad.
            if valid_mask.sum() == 0:
                valid_mask = torch.ones_like(valid_mask)
        else:
            valid_mask = None  # no filtering for grpo / tfir

        # ---- Forward in train mode, ALSO request hidden states ----
        model.train()
        out = model(
            input_ids=batch_ids,
            attention_mask=attn,
            use_cache=False,
            output_hidden_states=True,
        )
        logits = out.logits  # [g, L, V]
        # Pick the target hidden layer for the encoder. hidden_states is
        # a tuple of length num_layers+1; -4 matches the W2 smoke setting.
        h_target = out.hidden_states[args.extraction_layer]  # [g, L, 5120]

        # Policy log-probs over answer tokens
        logp_all = torch.nn.functional.log_softmax(
            logits[:, :-1, :].float(), dim=-1)
        target_ids = batch_ids[:, 1:]
        token_logp = logp_all.gather(
            -1, target_ids.unsqueeze(-1)).squeeze(-1)  # [g, L-1]

        ans_mask = torch.zeros_like(token_logp)
        for i, t in enumerate(gen_ids_list):
            start = prompt_len - 1
            end = t.shape[0] - 1
            ans_mask[i, start:end] = 1.0

        ans_token_count = ans_mask.sum(dim=-1).clamp(min=1.0)
        mean_logp_per_seq = (token_logp * ans_mask).sum(-1) / ans_token_count
        if valid_mask is not None:
            # SimpleTIR: weight policy loss by validity mask
            policy_loss = -(advantages * mean_logp_per_seq * valid_mask).sum() / valid_mask.sum()
        else:
            policy_loss = -(advantages * mean_logp_per_seq).mean()

        # ---- TFIR encoder + L_compress ----
        full_mask, history_mask = build_masks(
            batch_ids,
            tool_start_token_id=TOOL_START_ID,
            tool_end_token_id=TOOL_END_ID,
            attention_mask=attn,
        )
        # Sanity: how many tokens are masked out as tool feedback?
        n_obs_tokens = int((full_mask.sum() - history_mask.sum()).item())

        # Cast hidden states to fp32 to match the encoder weight dtype.
        h_target_fp32 = h_target.float()
        mu_th, lsig_th, mu_ph, lsig_ph = encoder(
            h_target_fp32, full_mask, history_mask,
        )
        l_comp = calc_l_compress(mu_th, lsig_th, mu_ph, lsig_ph)

        # ---- L_task: D12(c) — z_proj → frozen lm_head ----
        # Pipeline: mu_theta -[detach?]-> z_proj -> hidden -> lm_head -> logits
        #
        # detach_for_task carries over from D11(a): when ON (default),
        # the encoder backbone receives gradients ONLY from L_compress;
        # z_proj alone learns to map mu_theta into a hidden-state region
        # where the frozen lm_head decodes the right answer token.
        if args.detach_for_task:
            z_for_task = mu_th.detach()
        else:
            z_for_task = mu_th
        z_hidden = z_proj(z_for_task)                         # [g, hidden_dim] fp32
        # Cast into the LM head's dtype, run, then upcast back to fp32
        # for cross_entropy stability.
        z_hidden_lm = z_hidden.to(lm_head.weight.dtype).unsqueeze(1)  # [g, 1, H]
        task_logits_lm = lm_head(z_hidden_lm).squeeze(1)              # [g, vocab]
        task_logits = task_logits_lm.float()
        targets = []
        for i, t in enumerate(gen_ids_list):
            if args.data_source == "debug":
                targets.append(get_debug_target_id(
                    t, prompt_len, tokenizer, prob,
                    fallback_id=tokenizer.pad_token_id,
                ))
            else:
                targets.append(get_answer_target_id(
                    t, prompt_len, tokenizer,
                    fallback_id=tokenizer.pad_token_id,
                ))
        answer_targets = torch.tensor(
            targets, device=task_logits.device, dtype=torch.long)
        l_task_val = torch.nn.functional.cross_entropy(
            task_logits, answer_targets)

        # ---- Assemble L_TFIR ----
        beta = get_beta(step, args.beta_warmup, args.beta_target)
        result = tfir_loss(
            l_rl=policy_loss,
            l_compress_value=l_comp,
            l_task_value=l_task_val,
            beta=beta,
            gamma=args.gamma,
        )
        total_loss = result.total

        if not torch.isfinite(total_loss):
            print(f"!!! step {step}: NON-FINITE total_loss = {total_loss.item()}")
            break

        optim.zero_grad(set_to_none=True)
        total_loss.backward()

        # grad_norm (raw) over LoRA + encoder + answer_head params,
        # plus per-component norms so we can see which path dominates
        # (this is the diagnostic that exposed D11/A2: with detach off,
        # answer_head + encoder via L_task swamped the L_compress signal).
        def _gn(params):
            s = 0.0
            for p in params:
                if p.grad is not None:
                    s += float(p.grad.detach().float().pow(2).sum().item())
            return s ** 0.5
        lora_params = [p for p in model.parameters() if p.requires_grad]
        enc_grad_norm = _gn(encoder.parameters())
        # "head_grad_norm" stays in the jsonl schema for backwards
        # comparability with W3 logs; under D12(c) it tracks z_proj.
        head_grad_norm = _gn(z_proj.parameters())
        lora_grad_norm = _gn(lora_params)
        grad_norm = (lora_grad_norm ** 2
                     + enc_grad_norm ** 2
                     + head_grad_norm ** 2) ** 0.5
        # Encoder backbone "first weight layer" — Linear at index 1 of
        # encoder.mlp (the LayerNorm at index 0 is too small to be a
        # useful signal). This is the metric the D11(a) verification
        # wants to see drop from ~28 (legacy) to ~1e-3 (decoupled).
        enc_first_lin = encoder.mlp[1].weight
        enc_first_lin_grad_norm = (
            float(enc_first_lin.grad.detach().float().pow(2).sum().sqrt().item())
            if enc_first_lin.grad is not None else 0.0
        )

        # ---- Gradient correction (skip if ε=inf) ----
        if math.isinf(args.epsilon):
            coeff = torch.tensor(1.0)
            n_scaled_m = n_scaled_e = n_scaled_h = 0
        else:
            coeff = compute_correction_coeff(l_comp.detach(), epsilon=args.epsilon)
            n_scaled_m = apply_grad_correction(model, coeff)
            n_scaled_e = apply_grad_correction(encoder, coeff)
            n_scaled_h = apply_grad_correction(z_proj, coeff)

        torch.nn.utils.clip_grad_norm_(all_params, max_norm=10.0)
        optim.step()

        sec = time.time() - loop_t0
        rec = {
            "step": step,
            "ood_injected": ood_now,
            "mean_reward": float(rewards_t.mean().item()),
            "mean_logp": float(mean_logp_per_seq.mean().item()),
            "std_logp": float(mean_logp_per_seq.std().item()) if args.group_size > 1 else 0.0,
            "grad_norm": grad_norm,
            "void_turn_rate": n_void / args.group_size,
            "policy_loss": float(policy_loss.item()),
            "l_rl": float(policy_loss.item()),
            "l_compress": float(l_comp.item()),
            "l_task": float(l_task_val.item()),
            "l_tfir": float(total_loss.item()),
            "beta": beta,
            "gamma": args.gamma,
            "correction_coeff": float(coeff.item()),
            "n_obs_tokens": n_obs_tokens,
            "ans_lens": ans_lens,
            "n_grad_scaled_model": n_scaled_m,
            "n_grad_scaled_encoder": n_scaled_e,
            "n_grad_scaled_head": n_scaled_h,
            "lora_grad_norm": lora_grad_norm,
            "enc_grad_norm": enc_grad_norm,
            "head_grad_norm": head_grad_norm,
            "enc_first_lin_grad_norm": enc_first_lin_grad_norm,
            "detach_for_task": bool(args.detach_for_task),
            "is_ood": ood_now,
            "perturbation_variant": ood_variant,
            "ood_family": args.ood_family if ood_now else None,
            "method": args.method,
            "n_void_filtered": int(valid_mask.numel() - valid_mask.sum().item()) if valid_mask is not None else 0,
        }
        jf.write(json.dumps(rec) + "\n")
        jf.flush()

        print(f"{step:>4d} {rec['mean_reward']:>5.2f} "
              f"{rec['mean_logp']:>8.3f} {grad_norm:>9.3f} "
              f"{rec['void_turn_rate']:>5.2f} {beta:>6.3f} "
              f"{rec['l_compress']:>10.3e} {rec['l_task']:>7.3f} "
              f"{rec['correction_coeff']:>6.3f} "
              f"{enc_first_lin_grad_norm:>9.2e} {sec:>5.0f}")

        # ---- Checkpoint ----
        if (args.save_every > 0 and args.output_dir and
                ((step + 1) % args.save_every == 0
                 or step == args.steps - 1)):
            save_checkpoint(
                step + 1, Path(args.output_dir),
                model, encoder, z_proj,
            )

    # ---- Summary ----
    peak = torch.cuda.max_memory_allocated()
    peak_gib = peak / (1024 ** 3)
    print(f"\n[3] DONE  peak GPU mem: {peak_gib:.2f} GiB")
    print(f"  jsonl log:   {jsonl_path}")
    print(f"  stdout log:  {log_path}")

    # Re-read jsonl for steps 25..49 summary, compare against baseline
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            rows.append(json.loads(line))
    window = [r for r in rows if 25 <= r["step"] <= 49]

    def _mean(rs, k):
        vs = [r[k] for r in rs]
        return sum(vs) / max(len(vs), 1)

    tfir_lcomp = _mean(window, "l_compress")
    tfir_void = _mean(window, "void_turn_rate")
    tfir_rew = _mean(window, "mean_reward")
    tfir_gn = _mean(window, "grad_norm")

    # Try to read baseline_simpletir_clean.jsonl for comparison
    base_path = RESULTS_DIR / "baseline_simpletir_clean.jsonl"
    if base_path.exists():
        base_rows = []
        with open(base_path) as f:
            for line in f:
                base_rows.append(json.loads(line))
        base_w = [r for r in base_rows if 25 <= r["step"] <= 49]
        base_void = _mean(base_w, "void_turn_rate")
        base_rew = _mean(base_w, "mean_reward")
        base_gn = _mean(base_w, "grad_norm")
    else:
        base_void = base_rew = base_gn = float("nan")

    print("\n[4] Comparison (window: steps 25..49)")
    print(f"  {'metric':<18} {'baseline':>16} {'TFIR':>16}")
    print(f"  {'l_compress':<18} {'N/A':>16} {tfir_lcomp:>16.3e}")
    print(f"  {'void_turn_rate':<18} {base_void:>16.3f} {tfir_void:>16.3f}")
    print(f"  {'mean_reward':<18} {base_rew:>16.3f} {tfir_rew:>16.3f}")
    print(f"  {'grad_norm':<18} {base_gn:>16.3f} {tfir_gn:>16.3f}")
    print(f"  {'peak_gpu_GiB':<18} {'13.94':>16} {peak_gib:>16.2f}")

    # Assertion checks
    print("\n[5] Smoke assertions")
    nz = [r for r in rows if abs(r["l_compress"]) > 0]
    print(f"  l_compress non-zero in {len(nz)}/{len(rows)} steps  "
          f"(min={min(r['l_compress'] for r in rows):.3e}  "
          f"max={max(r['l_compress'] for r in rows):.3e})")
    nan_or_inf = [r for r in rows
                  if not (abs(r["l_tfir"]) < 1e30) or r["l_tfir"] != r["l_tfir"]]
    print(f"  finite total_loss: {len(rows) - len(nan_or_inf)}/{len(rows)}")
    print(f"  peak GPU < 30 GiB: {'OK' if peak_gib < 30 else 'FAIL'}  ({peak_gib:.2f} GiB)")

    jf.close()
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
