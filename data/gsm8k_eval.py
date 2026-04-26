"""
GSM8K evaluation data loader.

Loads problems from the locally cached GSM8K test split, formats them
into the dict schema used by train_tfir_full.py / eval_gsm8k_ood.py:

    {"question": str, "answer": str, "solution": str, "tool": str}

The ``tool`` field contains a Python expression whose eval() yields the
numeric answer. For GSM8K problems the chain-of-thought solution
contains ``<<calc>>`` annotations — we extract the final one as the
"tool call" so the evaluation pipeline has something to splice into the
<tool_call>...<tool_response>...</tool_response> template.

If no ``<<calc>>`` is found, we fall back to a trivial ``str(<answer>)``
expression so eval() always works.
"""
from __future__ import annotations

import os
import re
from typing import List, Dict, Any

GSM8K_CACHE = os.environ.get("HF_DATASETS_CACHE", None)

# Pattern: <<number1 op number2 = result>>
CALC_RE = re.compile(r"<<([^>]+)>>")


def load_gsm8k_test(n: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    """Load ``n`` problems from GSM8K test (shuffled with ``seed``)."""
    from datasets import load_dataset

    ds = load_dataset(
        "openai/gsm8k", "main", split="test",
        **({"cache_dir": GSM8K_CACHE} if GSM8K_CACHE else {}),
    )
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))

    problems: List[Dict[str, Any]] = []
    for item in ds:
        answer_text = item["answer"]
        # Final answer after "####"
        final_answer = answer_text.split("####")[-1].strip()
        # Sanitize: remove commas from numbers like "1,200"
        final_answer_clean = final_answer.replace(",", "")

        # Extract the last <<calc>> as the tool expression
        calcs = CALC_RE.findall(answer_text)
        if calcs:
            # Take the last calc (usually "expr=result"), use the expr part
            last_calc = calcs[-1]
            if "=" in last_calc:
                tool_expr = last_calc.split("=")[0].strip()
            else:
                tool_expr = last_calc.strip()
        else:
            # Fallback: just print the answer
            tool_expr = f"print({final_answer_clean})"

        problems.append({
            "question": item["question"],
            "answer": final_answer_clean,
            "solution": answer_text,
            "tool": tool_expr,
        })
    return problems


if __name__ == "__main__":
    probs = load_gsm8k_test(n=5, seed=42)
    for i, p in enumerate(probs):
        print(f"[{i}] Q: {p['question'][:60]}...")
        print(f"    A: {p['answer']}")
        print(f"    tool: {p['tool']}")
        try:
            result = str(eval(p["tool"], {"__builtins__": {}}, {}))
            print(f"    eval: {result}")
        except Exception as e:
            print(f"    eval FAILED: {e}")
        print()
