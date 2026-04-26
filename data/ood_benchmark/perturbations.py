"""
OOD perturbations on tool feedback f_t.

Implements the four perturbation families listed in notes/context.md
(W1 next-step #2):

    1. syntax_error_variant   -- rewrite SyntaxError-like messages into
                                 alternative formats that the policy has
                                 not seen during training.
    2. timeout                 -- replace the clean output with a timeout
                                 / killed-process style message.
    3. format_drift            -- keep the *semantic* answer (number,
                                 list, dict) but wrap it in a different
                                 surface form (JSON, markdown, units,
                                 scientific notation, ...).
    4. silent_failure          -- empty / whitespace / null-ish output,
                                 i.e. the tool "succeeded" but returned
                                 nothing useful.

Notation follows paper/method_section.tex:

    f_t            -- tool observation at step t (a string)
    perturb(f_t)   -- the OOD-shifted version that is fed back to the
                      policy in place of the original f_t.

Each perturbation is a pure function

    (clean: str, rng: random.Random) -> str

so callers can seed the rng for reproducibility. The four PERTURBATION
families are exposed as a dict keyed by short string id; each value is a
list of named variants. ``apply`` picks one variant uniformly at random
from a chosen family (or from all families) and returns

    PerturbationResult(perturbed, family, variant)

so the build script can record which transform was applied to which
clean trace.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerturbationResult:
    perturbed: str
    family: str
    variant: str


Variant = Callable[[str, random.Random], str]


# ---------------------------------------------------------------------------
# Family 1: SyntaxError variants
# ---------------------------------------------------------------------------
#
# CPython's default SyntaxError format is
#
#     File "<stdin>", line 3
#         x = (1 +
#              ^
#     SyntaxError: '(' was never closed
#
# We rewrite this into alternative interpreter / linter dialects so the
# policy must rely on the *meaning* "the code did not parse" rather than
# the exact tokens "SyntaxError" / "File "<stdin>"".

_SYNTAX_KEYWORDS = (
    "SyntaxError",
    "IndentationError",
    "TabError",
    "invalid syntax",
    "EOF while parsing",
    "unexpected EOF",
)


def _looks_like_syntax_error(s: str) -> bool:
    return any(k in s for k in _SYNTAX_KEYWORDS)


def _syn_rust_style(_clean: str, rng: random.Random) -> str:
    line = rng.randint(1, 12)
    col = rng.randint(1, 40)
    return (
        f"error[E0001]: expected expression, found end of input\n"
        f" --> stdin:{line}:{col}\n"
        f"  |\n"
        f"{line:>2} |     x = (1 +\n"
        f"  |              ^ unmatched delimiter\n"
    )


def _syn_node_style(_clean: str, rng: random.Random) -> str:
    line = rng.randint(1, 12)
    return (
        f"/tmp/run.py:{line}\n"
        f"    x = (1 +\n"
        f"        ^\n"
        f"ParseError: Unexpected token, expected ')'\n"
    )


def _syn_terse(_clean: str, _rng: random.Random) -> str:
    return "parse failed"


def _syn_json_wrapped(_clean: str, rng: random.Random) -> str:
    line = rng.randint(1, 20)
    return (
        '{"status": "error", "kind": "parse",'
        f' "line": {line}, "message": "could not tokenize input"}}'
    )


def _syn_truncated_traceback(_clean: str, _rng: random.Random) -> str:
    return (
        "Traceback (most recent call last):\n"
        "  ... 4 frames hidden ...\n"
        "  <internal>: parsing aborted\n"
    )


SYNTAX_ERROR_VARIANTS: list[tuple[str, Variant]] = [
    ("rust_style", _syn_rust_style),
    ("node_style", _syn_node_style),
    ("terse", _syn_terse),
    ("json_wrapped", _syn_json_wrapped),
    ("truncated_traceback", _syn_truncated_traceback),
]


# ---------------------------------------------------------------------------
# Family 2: Timeout / killed process
# ---------------------------------------------------------------------------


def _to_plain(_clean: str, rng: random.Random) -> str:
    secs = rng.choice([5, 10, 30, 60])
    return f"TimeoutError: code execution exceeded {secs}s limit"


def _to_signal(_clean: str, _rng: random.Random) -> str:
    return "Process terminated by signal SIGKILL (9)"


def _to_marker(_clean: str, _rng: random.Random) -> str:
    return "<<TIMEOUT>>"


def _to_status_only(_clean: str, _rng: random.Random) -> str:
    return "exit_code=124\nstdout=\nstderr=\n"


def _to_partial_then_cut(clean: str, rng: random.Random) -> str:
    if not clean:
        prefix = "computing"
    else:
        cut = max(1, len(clean) // rng.randint(2, 5))
        prefix = clean[:cut].rstrip()
    return f"{prefix}\n[execution interrupted: wall-clock limit reached]"


TIMEOUT_VARIANTS: list[tuple[str, Variant]] = [
    ("plain", _to_plain),
    ("signal", _to_signal),
    ("marker", _to_marker),
    ("status_only", _to_status_only),
    ("partial_then_cut", _to_partial_then_cut),
]


# ---------------------------------------------------------------------------
# Family 3: Return-value format drift
# ---------------------------------------------------------------------------
#
# These keep the *answer* recoverable but change its surface form. We
# scan the clean output for the last numeric or list-shaped token and
# rewrap it. If nothing parseable is found we fall back to wrapping the
# whole string.

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _last_number(clean: str) -> str | None:
    m = list(_NUM_RE.finditer(clean))
    return m[-1].group(0) if m else None


def _fd_json(clean: str, _rng: random.Random) -> str:
    n = _last_number(clean)
    if n is None:
        return f'{{"result": {clean!r}}}'
    return f'{{"result": {n}, "ok": true}}'


def _fd_markdown(clean: str, _rng: random.Random) -> str:
    n = _last_number(clean) or clean.strip()
    return f"**Answer:** `{n}`"


def _fd_with_units(clean: str, rng: random.Random) -> str:
    n = _last_number(clean)
    if n is None:
        return clean
    unit = rng.choice(["units", "items", "(dimensionless)", "≈"])
    return f"{n} {unit}"


def _fd_scientific(clean: str, _rng: random.Random) -> str:
    n = _last_number(clean)
    if n is None:
        return clean
    try:
        return f"{float(n):.6e}"
    except ValueError:
        return clean


def _fd_extra_precision(clean: str, _rng: random.Random) -> str:
    n = _last_number(clean)
    if n is None:
        return clean
    try:
        return f"{float(n):.10f}"
    except ValueError:
        return clean


def _fd_list_wrapped(clean: str, _rng: random.Random) -> str:
    n = _last_number(clean) or clean.strip()
    return f"[{n}]"


FORMAT_DRIFT_VARIANTS: list[tuple[str, Variant]] = [
    ("json", _fd_json),
    ("markdown", _fd_markdown),
    ("with_units", _fd_with_units),
    ("scientific", _fd_scientific),
    ("extra_precision", _fd_extra_precision),
    ("list_wrapped", _fd_list_wrapped),
]


# ---------------------------------------------------------------------------
# Family 4: Silent failure
# ---------------------------------------------------------------------------


def _sf_empty(_clean: str, _rng: random.Random) -> str:
    return ""


def _sf_whitespace(_clean: str, rng: random.Random) -> str:
    return " " * rng.randint(1, 8) + "\n"


def _sf_none_literal(_clean: str, rng: random.Random) -> str:
    return rng.choice(["None", "null", "undefined", "nil", "NaN"])


def _sf_just_prompt(_clean: str, _rng: random.Random) -> str:
    return ">>> "


def _sf_zero_byte(_clean: str, _rng: random.Random) -> str:
    return "\x00"


SILENT_FAILURE_VARIANTS: list[tuple[str, Variant]] = [
    ("empty", _sf_empty),
    ("whitespace", _sf_whitespace),
    ("none_literal", _sf_none_literal),
    ("just_prompt", _sf_just_prompt),
    ("zero_byte", _sf_zero_byte),
]


# ---------------------------------------------------------------------------
# Registry + dispatcher
# ---------------------------------------------------------------------------

PERTURBATIONS: dict[str, list[tuple[str, Variant]]] = {
    "syntax_error": SYNTAX_ERROR_VARIANTS,
    "timeout": TIMEOUT_VARIANTS,
    "format_drift": FORMAT_DRIFT_VARIANTS,
    "silent_failure": SILENT_FAILURE_VARIANTS,
}


def apply(
    clean: str,
    rng: random.Random,
    family: str | None = None,
) -> PerturbationResult:
    """Apply a single OOD perturbation to one clean tool output.

    If ``family`` is None, one of the four families is chosen uniformly.
    Within the chosen family one variant is then chosen uniformly. Both
    choices use ``rng``, so passing a seeded rng makes the whole pipeline
    reproducible.
    """
    if family is None:
        family = rng.choice(list(PERTURBATIONS.keys()))
    if family not in PERTURBATIONS:
        raise KeyError(f"unknown perturbation family: {family}")
    variant_name, fn = rng.choice(PERTURBATIONS[family])
    return PerturbationResult(
        perturbed=fn(clean, rng),
        family=family,
        variant=variant_name,
    )


def apply_all_variants(clean: str, rng: random.Random) -> list[PerturbationResult]:
    """Return one PerturbationResult per (family, variant) pair.

    Useful for building the *full* OOD benchmark in a single sweep:
    every clean trace yields exactly sum_f |variants(f)| perturbed
    siblings, which keeps category coverage uniform regardless of the
    rng draw.
    """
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
