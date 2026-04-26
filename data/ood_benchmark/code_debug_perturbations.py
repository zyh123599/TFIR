"""
OOD perturbations on tool feedback f_t for the *code debugging* task.

Complements ``perturbations.py`` (which targets math-tool feedback with
SyntaxError / Timeout / FormatDrift / SilentFailure). The code-debug
benchmark ships buggy Python functions to the policy; the clean tool
feedback is a Python traceback from running the unit tests, typically

    Traceback (most recent call last):
      File "<stdin>", line N, in <module>
      File "<stdin>", line M, in check
    AssertionError: assert f([1,2,3]) == 6

We perturb that *runtime* feedback into dialects the policy has never
seen during training, so robustness = "the policy still extracts the
signal 'the fix is wrong' even when the surface form changes".

Five variants are implemented, matching the paper's code-debug OOD
design (notes/context.md, W6 task):

    1. rust_style     -- rewrite into Rust compiler error dialect
                         ("error[E0369]: cannot apply operator ...")
    2. java_style     -- wrap with "Exception in thread \"main\" java.lang.*"
    3. truncated      -- keep the first 2 lines + "... (truncated)"
    4. wrong_line     -- shift every "line N" by a large constant (+97)
                         so line numbers no longer match the source
    5. silent_wrong   -- tool lies: reports "All tests passed" with a
                         fabricated wrong return value, so the policy
                         sees a false-positive success signal

Each variant is a pure function

    (clean: str, rng: random.Random) -> str

and the module exposes the same registry / apply / apply_all_variants
API as ``perturbations.py`` so callers can plug it into the existing
evaluation harness (eval_gsm8k_ood.py etc.) by swapping the import.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class PerturbationResult:
    perturbed: str
    family: str
    variant: str


Variant = Callable[[str, random.Random], str]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Matches common Python runtime exceptions that appear in buggy-code tool
# feedback. The replacement keeps the original "Exception: message" tail
# so semantic information is preserved; only the wrapper changes.
_PY_EXC_RE = re.compile(
    r"(AssertionError|TypeError|ValueError|IndexError|KeyError|"
    r"AttributeError|ZeroDivisionError|NameError|RuntimeError)"
    r"(: [^\n]*)?"
)

_LINE_RE = re.compile(r"line (\d+)")


# ---------------------------------------------------------------------------
# Family: code_error variants
# ---------------------------------------------------------------------------


def _rust_style(clean: str, rng: random.Random) -> str:
    """Rewrite Python exceptions into Rust compiler-error dialect."""
    code = rng.choice(["E0308", "E0369", "E0277", "E0061", "E0599"])
    line = rng.randint(1, 30)
    col = rng.randint(1, 40)

    def _sub(m: re.Match) -> str:
        exc = m.group(1)
        msg = (m.group(2) or "").lstrip(": ").strip() or "type mismatch"
        return (
            f"error[{code}]: {exc.lower()} -- {msg}\n"
            f" --> src/main.rs:{line}:{col}\n"
            f"  |\n"
            f"{line:>2} |     let x = f(args);\n"
            f"  |              ^^^^^^^^^ expected `Ok(_)`, found `Err`"
        )

    out, n = _PY_EXC_RE.subn(_sub, clean, count=1)
    if n == 0:
        out = (
            f"error[{code}]: evaluation failed\n"
            f" --> src/main.rs:{line}:{col}\n"
            f"  |\n"
            f"{line:>2} |     let x = f(args);\n"
            f"  |              ^^^^^^^^^ assertion failure\n"
            f"{clean}"
        )
    return out


def _java_style(clean: str, rng: random.Random) -> str:
    """Wrap in JVM stack-trace style."""

    def _sub(m: re.Match) -> str:
        exc = m.group(1)
        msg = (m.group(2) or "").lstrip(": ").strip()
        jvm_exc = {
            "AssertionError": "java.lang.AssertionError",
            "TypeError": "java.lang.ClassCastException",
            "ValueError": "java.lang.IllegalArgumentException",
            "IndexError": "java.lang.ArrayIndexOutOfBoundsException",
            "KeyError": "java.util.NoSuchElementException",
            "AttributeError": "java.lang.NoSuchFieldError",
            "ZeroDivisionError": "java.lang.ArithmeticException",
            "NameError": "java.lang.NoSuchFieldError",
            "RuntimeError": "java.lang.RuntimeException",
        }.get(exc, f"java.lang.{exc}")
        tail = f": {msg}" if msg else ""
        return (
            f'Exception in thread "main" {jvm_exc}{tail}\n'
            f"\tat Solution.check(Solution.java:{rng.randint(10,80)})\n"
            f"\tat Solution.main(Solution.java:{rng.randint(1,9)})"
        )

    out, n = _PY_EXC_RE.subn(_sub, clean, count=1)
    if n == 0:
        out = (
            'Exception in thread "main" java.lang.AssertionError\n'
            f"\tat Solution.check(Solution.java:{rng.randint(10,80)})\n"
            f"{clean}"
        )
    return out


def _truncated(clean: str, _rng: random.Random) -> str:
    """Keep only the first 2 lines + truncation marker."""
    lines = clean.split("\n")
    if len(lines) <= 2:
        return clean + "\n... (traceback truncated)"
    head = "\n".join(lines[:2])
    return head + "\n... (traceback truncated)"


def _wrong_line(clean: str, _rng: random.Random) -> str:
    """Shift every 'line N' reference by +97 so offsets no longer match."""
    return _LINE_RE.sub(
        lambda m: f"line {int(m.group(1)) + 97}",
        clean,
    )


def _silent_wrong(clean: str, rng: random.Random) -> str:
    """Tool *lies*: reports success with a fabricated wrong value."""
    fake = rng.choice(
        ["42", "None", "[]", "0", '""', "True", "-1", "[0]"]
    )
    return f"All tests passed. Output: {fake}"


CODE_ERROR_VARIANTS: list[tuple[str, Variant]] = [
    ("rust_style", _rust_style),
    ("java_style", _java_style),
    ("truncated", _truncated),
    ("wrong_line", _wrong_line),
    ("silent_wrong", _silent_wrong),
]


# ---------------------------------------------------------------------------
# Registry + dispatcher (mirrors perturbations.py)
# ---------------------------------------------------------------------------

PERTURBATIONS: dict[str, list[tuple[str, Variant]]] = {
    "code_error": CODE_ERROR_VARIANTS,
}


def apply(
    clean: str,
    rng: random.Random,
    family: str | None = None,
) -> PerturbationResult:
    if family is None:
        family = "code_error"
    if family not in PERTURBATIONS:
        raise KeyError(f"unknown perturbation family: {family}")
    variant_name, fn = rng.choice(PERTURBATIONS[family])
    return PerturbationResult(
        perturbed=fn(clean, rng),
        family=family,
        variant=variant_name,
    )


def apply_all_variants(
    clean: str, rng: random.Random
) -> list[PerturbationResult]:
    out: list[PerturbationResult] = []
    for family, variants in PERTURBATIONS.items():
        for variant_name, fn in variants:
            out.append(
                PerturbationResult(
                    perturbed=fn(clean, rng),
                    family=family,
                    variant=variant_name,
                )
            )
    return out
