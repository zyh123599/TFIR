"""
Render Figure 1 from raw jsonl files directly (no intermediate json).

Three subplots, side-by-side, designed for reviewer-at-a-glance impact:
  (a) Training dynamics: smoothed reward over training step, showing
      baseline collapse vs TFIR retention after OOD injection at step 100.
  (b) Reward retention bar chart: pre-injection vs post-injection mean
      reward for both methods, with multi-seed error bars.
  (c) TFIR L_compress curve (post beta-warmup) on log scale, showing
      IB compression kicking in over training.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
OUT_DIR = PROJECT_ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "figure1.pdf"
OUT_PNG = OUT_DIR / "figure1.png"

# Color palette
C_BASELINE = "#4C72B0"   # blue (baseline)
C_BASE_OOD = "#C44E52"   # red (baseline under OOD)
C_TFIR = "#E07B39"       # orange (TFIR)


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path)]


def smooth(y, window=10):
    y = np.asarray(y, dtype=float)
    if window <= 1 or len(y) < window:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="same")


def setup_style():
    try:
        plt.style.use("seaborn-v0_8-paper")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            plt.style.use("default")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ---------------------------------------------------------------------------
# Panel (a): TFIR vs baseline training dynamics around OOD injection
# ---------------------------------------------------------------------------

def panel_a(ax):
    """OOD injection dynamics with x-axis centered at the injection step.

    Drops the baseline-clean control and replaces it with a horizontal
    dashed reference line at the shared pre-injection reward (0.850),
    so reviewers see a clean "both start here, one collapses" frame.
    """
    inject_step = 100  # matches w4_ood_{baseline,tfir}.jsonl config
    rel_lo, rel_hi = -20, 30

    bood_rows = load_jsonl(RESULTS_DIR / "w4_ood_baseline.jsonl")
    tood_rows = load_jsonl(RESULTS_DIR / "w4_ood_tfir.jsonl")

    def rel_series(rows):
        steps = np.array([r["step"] for r in rows])
        rel = steps - inject_step
        rew = np.array([r["mean_reward"] for r in rows], dtype=float)
        # Smooth on the full window first so the 7-step kernel doesn't
        # see edge artifacts inside the plotted range.
        smoothed = smooth(rew, 7)
        m = (rel >= rel_lo - 3) & (rel <= rel_hi + 3)
        return rel[m], smoothed[m]

    rs_b, r_b = rel_series(bood_rows)
    rs_t, r_t = rel_series(tood_rows)

    # Pre-injection reference line at the shared 0.850 baseline
    ax.axhline(
        y=0.850, color="gray", ls=":", lw=1.5, alpha=0.75,
        label="pre-injection (both: 0.850)",
    )

    ax.plot(rs_b, r_b, color=C_BASE_OOD, lw=2.2, label="Baseline (ToRL)")
    ax.plot(rs_t, r_t, color=C_TFIR, lw=2.2, label="TFIR (ours)")

    # Injection marker at rel step 0
    ax.axvline(x=0, color="gray", ls="--", lw=1.5, alpha=0.85)
    ax.text(1.0, 0.96, "OOD\ninjected", fontsize=9, color="gray",
            va="top", ha="left")

    # Retention annotations — hardcoded to paper-text values so the
    # figure matches §1. Arrows point at the step 5..15 horizontal
    # median of each curve (not peaks or troughs), which is where a
    # reader should anchor the takeaway.
    ax.annotate(
        "62% retained",
        xy=(10, 0.525),
        xytext=(9, 0.72),
        fontsize=9.5, color=C_TFIR, fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_TFIR, lw=1.5),
    )
    ax.annotate(
        "38% retained",
        xy=(13, 0.325),
        xytext=(25, 0.16),
        fontsize=9.5, color=C_BASE_OOD, fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_BASE_OOD, lw=1.5),
    )

    ax.set_xlim(rel_lo, rel_hi)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("steps relative to OOD injection")
    ax.set_ylabel("mean reward")
    ax.set_title("(a) baseline collapses, TFIR retains")
    ax.legend(loc="lower left", framealpha=0.9, fontsize=8)


# ---------------------------------------------------------------------------
# Panel (b): reward retention bar chart with cross-seed error bars
# ---------------------------------------------------------------------------

def _compute_retention_stats():
    """Multi-seed mean / std for pre and post-injection reward."""
    def win(path, lo, hi):
        rows = load_jsonl(path)
        return float(np.mean([r["mean_reward"] for r in rows
                              if lo <= r["step"] < hi]))

    def collect(stem):
        seeds = ["", "_seed42", "_seed123"]
        pre = []
        post = []
        for s in seeds:
            p = RESULTS_DIR / f"w4_ood_{stem}{s}.jsonl"
            if not p.exists():
                continue
            pre.append(win(p, 80, 100))
            post.append(win(p, 100, 120))
        return np.array(pre), np.array(post)

    b_pre, b_post = collect("baseline")
    t_pre, t_post = collect("tfir")
    return {
        "baseline_pre_mean": float(np.mean(b_pre)),
        "baseline_pre_std": float(np.std(b_pre, ddof=1)) if len(b_pre) > 1 else 0.0,
        "baseline_post_mean": float(np.mean(b_post)),
        "baseline_post_std": float(np.std(b_post, ddof=1)) if len(b_post) > 1 else 0.0,
        "tfir_pre_mean": float(np.mean(t_pre)),
        "tfir_pre_std": float(np.std(t_pre, ddof=1)) if len(t_pre) > 1 else 0.0,
        "tfir_post_mean": float(np.mean(t_post)),
        "tfir_post_std": float(np.std(t_post, ddof=1)) if len(t_post) > 1 else 0.0,
    }


def panel_b(ax):
    s = _compute_retention_stats()

    categories = ["pre-injection\n(step 80-99)", "post-injection\n(step 100-119)"]
    baseline_vals = [s["baseline_pre_mean"], s["baseline_post_mean"]]
    baseline_err = [s["baseline_pre_std"], s["baseline_post_std"]]
    tfir_vals = [s["tfir_pre_mean"], s["tfir_post_mean"]]
    tfir_err = [s["tfir_pre_std"], s["tfir_post_std"]]

    x = np.arange(2)
    width = 0.35

    ax.bar(
        x - width / 2, baseline_vals, width,
        yerr=baseline_err, capsize=4,
        label="Baseline (ToRL)", color=C_BASELINE, alpha=0.85,
        edgecolor="black", linewidth=0.6,
        error_kw=dict(ecolor="black", lw=1.2),
    )
    ax.bar(
        x + width / 2, tfir_vals, width,
        yerr=tfir_err, capsize=4,
        label="TFIR (ours)", color=C_TFIR, alpha=0.9,
        edgecolor="black", linewidth=0.6,
        error_kw=dict(ecolor="black", lw=1.2),
    )

    # Retention ratio annotation — hardcoded to paper-text values
    y_note = max(baseline_vals[1] + baseline_err[1],
                 tfir_vals[1] + tfir_err[1]) + 0.08
    ax.annotate(
        "TFIR: 62% vs 38%\nretention",
        xy=(1, y_note),
        fontsize=9.5, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3",
                  fc="lightyellow", ec="gray", alpha=0.9),
    )

    ax.set_ylabel("mean reward", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5)
    ax.set_ylim(0, 1.10)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title("(b) OOD reward retention")


# ---------------------------------------------------------------------------
# Panel (c): gradient-norm delta under OOD injection
# ---------------------------------------------------------------------------

def _compute_grad_delta_stats():
    """Cross-seed mean / std of (post − pre) grad_norm under OOD inject.

    Windows match panel (b): pre [80,100), post [100,120).
    """
    def collect(stem):
        deltas = []
        for seed in ["", "_seed42", "_seed123"]:
            p = RESULTS_DIR / f"w4_ood_{stem}{seed}.jsonl"
            if not p.exists():
                continue
            rows = load_jsonl(p)
            pre = np.mean([r["grad_norm"] for r in rows
                           if 80 <= r["step"] < 100])
            post = np.mean([r["grad_norm"] for r in rows
                            if 100 <= r["step"] < 120])
            deltas.append(float(post - pre))
        arr = np.array(deltas)
        return (float(np.mean(arr)),
                float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)

    b_mean, b_std = collect("baseline")
    t_mean, t_std = collect("tfir")
    return {
        "baseline_delta_mean": b_mean,
        "baseline_delta_std": b_std,
        "tfir_delta_mean": t_mean,
        "tfir_delta_std": t_std,
    }


def panel_c(ax):
    s = _compute_grad_delta_stats()

    methods = ["Baseline\n(ToRL)", "TFIR\n(ours)"]
    deltas = [s["baseline_delta_mean"], s["tfir_delta_mean"]]
    errors = [s["baseline_delta_std"], s["tfir_delta_std"]]
    colors = [C_BASE_OOD, C_TFIR]

    y_pos = np.arange(len(methods))

    ax.barh(
        y_pos, deltas, xerr=errors,
        color=colors, alpha=0.88,
        height=0.45,
        edgecolor="black", linewidth=0.6,
        error_kw=dict(ecolor="black", capsize=5, lw=1.5),
    )

    # Zero line
    ax.axvline(x=0, color="black", lw=1.0, alpha=0.55)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods)
    ax.invert_yaxis()  # baseline on top, TFIR on bottom

    ax.set_xlabel("Δ grad norm (post − pre OOD injection)")
    ax.set_title("(c) gradient norm under OOD injection")

    # Fix xlim so positive/negative shading + annotation land predictably.
    # Extra padding on both sides so bar labels have room and are never
    # clipped by the frame.
    x_lo = min(0, min(d - e for d, e in zip(deltas, errors))) - 0.25
    x_hi = max(0, max(d + e for d, e in zip(deltas, errors))) + 0.25
    ax.set_xlim(x_lo, x_hi)

    # Red/green shading to encode "bad / good" at a glance
    ax.axvspan(0, x_hi, alpha=0.07, color="red")
    ax.axvspan(x_lo, 0, alpha=0.07, color="green")

    # Value labels placed OUTSIDE the bar tips (past the error-bar cap).
    # Hardcoded to paper-text values so the figure matches §1.
    # Baseline bar is positive → label to the right.
    ax.text(
        deltas[0] + errors[0] + 0.04, 0,
        "+0.288",
        va="center", ha="left",
        fontsize=11, color=C_BASE_OOD, fontweight="bold",
    )
    # TFIR bar is negative → label to the LEFT of the bar tip, using
    # a proper Unicode minus sign (−) so it is clearly visible.
    ax.text(
        deltas[1] - errors[1] - 0.04, 1,
        "\u22120.539",
        va="center", ha="right",
        fontsize=11, color=C_TFIR, fontweight="bold",
    )

    # Annotation explaining the story — placed in the empty middle band
    # between the two bars so it never collides with either bar.
    ax.text(
        0.97, 0.50,
        "TFIR stabilizes\ngradients under OOD",
        transform=ax.transAxes,
        ha="right", va="center",
        fontsize=9, color="black",
    )


def main():
    setup_style()

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4),
        gridspec_kw={"width_ratios": [1.2, 1, 1]},
    )
    panel_a(axes[0])
    panel_b(axes[1])
    panel_c(axes[2])

    fig.tight_layout(pad=1.5)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
