"""
Build the OOD tool-feedback benchmark.

Reads a JSONL of *clean* tool traces and expands each row into one
perturbed sibling per (family, variant) defined in perturbations.py.
The output JSONL preserves provenance so downstream eval scripts can
group by family/variant.

Input schema (one JSON object per line):

    {
      "id":              str,        # unique trace id
      "q":               str,        # original problem statement
      "tool_call":       str,        # the code / API call the model made
      "clean_output":    str,        # tool feedback f_t under the
                                     #   training distribution
      "expected_answer": str         # ground-truth final answer y
    }

Output schema (one JSON object per perturbed row):

    {
      "id":                  f"{src_id}::{family}::{variant}",
      "src_id":              str,
      "q":                   str,
      "tool_call":           str,
      "clean_output":        str,    # carried through for diff/eval
      "perturbed_output":    str,    # the OOD f_t actually fed to pi
      "perturbation_family": str,    # one of perturbations.PERTURBATIONS
      "perturbation_variant":str,
      "expected_answer":     str
    }

Usage:

    python -m data.ood_benchmark.build \
        --in  data/ood_benchmark/seeds.jsonl \
        --out data/ood_benchmark/seeds_perturbed.jsonl \
        --seed 0

The script is intentionally dependency-free (stdlib only) so it can run
on the training nodes without touching the conda env.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Allow both `python -m data.ood_benchmark.build` (package import) and
# `python data/ood_benchmark/build.py` (script-style import).
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from perturbations import apply_all_variants  # type: ignore
else:
    from .perturbations import apply_all_variants


REQUIRED_FIELDS = ("id", "q", "tool_call", "clean_output", "expected_answer")


def _iter_clean(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            missing = [k for k in REQUIRED_FIELDS if k not in row]
            if missing:
                raise ValueError(
                    f"{path}:{line_no}: missing required fields: {missing}"
                )
            yield row


def build(in_path: Path, out_path: Path, seed: int = 0) -> dict:
    """Expand a clean JSONL into the full OOD benchmark.

    Returns a small stats dict (n_clean, n_perturbed, per-family counts)
    so the caller can print a summary or assert in tests.
    """
    rng = random.Random(seed)
    n_clean = 0
    family_counts: dict[str, int] = {}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for src in _iter_clean(in_path):
            n_clean += 1
            for res in apply_all_variants(src["clean_output"], rng):
                row = {
                    "id": f"{src['id']}::{res.family}::{res.variant}",
                    "src_id": src["id"],
                    "q": src["q"],
                    "tool_call": src["tool_call"],
                    "clean_output": src["clean_output"],
                    "perturbed_output": res.perturbed,
                    "perturbation_family": res.family,
                    "perturbation_variant": res.variant,
                    "expected_answer": src["expected_answer"],
                }
                family_counts[res.family] = family_counts.get(res.family, 0) + 1
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "n_clean": n_clean,
        "n_perturbed": sum(family_counts.values()),
        "per_family": family_counts,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--in", dest="in_path", required=True, type=Path)
    p.add_argument("--out", dest="out_path", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    stats = build(args.in_path, args.out_path, seed=args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
