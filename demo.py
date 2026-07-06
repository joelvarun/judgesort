"""Run the benchmark, write metrics, and render the before and after chart.

Usage:
    python demo.py

Outputs:
    docs/metrics.json        real measured numbers from the Monte Carlo run
    docs/before_after.png    grouped bar chart of judge calls to reach a target
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from judgesort.experiment import run

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")

STRATEGIES = ("round_robin", "random", "active")
STRATEGY_STYLE = {
    "round_robin": ("Full round robin", "#555555"),
    "random": ("Random pairs", "#b23a48"),
    "active": ("judgesort (active)", "#2f6690"),
}

# Metrics shown in the headline chart, with human labels.
CHART_METRICS = [
    ("top3_recall", "Identify the true top 3"),
    ("kendall_tau", "Recover full ranking\n(Kendall tau >= 0.85)"),
]


def main() -> None:
    os.makedirs(DOCS, exist_ok=True)

    summary = run(
        n=16,
        budget=200,
        trials=300,
        noise=0.45,
        beta=0.5,
        spread=1.2,
        strategies=STRATEGIES,
    )

    metrics = {
        "n_items": summary.n,
        "budget": summary.budget,
        "trials": summary.trials,
        "judge_noise": summary.noise,
        "round_robin_full_pass": summary.round_robin_cost,
        "targets": summary.targets,
        "comparisons_to_target": summary.comparisons_to_target,
        "mean_metric_curves": summary.mean_curves,
    }
    with open(os.path.join(DOCS, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    _plot(summary)
    _report(summary)


def _plot(summary) -> None:
    x = np.arange(len(CHART_METRICS))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for offset, strat in zip((-width, 0.0, width), STRATEGIES):
        label, color = STRATEGY_STYLE[strat]
        heights = [summary.comparisons_to_target[m][strat] for m, _ in CHART_METRICS]
        bars = ax.bar(x + offset, heights, width, label=label, color=color)
        for b in bars:
            ax.annotate(
                f"{b.get_height():.0f}",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in CHART_METRICS])
    ax.set_ylabel("Pairwise judge calls needed (lower is better)")
    ax.set_title(
        f"Cost of ranking {summary.n} candidates with an LLM-as-judge\n"
        f"mean of {summary.trials} trials, noisy pairwise judge"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, "before_after.png"), dpi=130)
    plt.close(fig)


def _report(summary) -> None:
    print("judgesort benchmark")
    print(f"  items: {summary.n}   trials: {summary.trials}   judge noise: {summary.noise}")
    print(f"  full round robin pass: {summary.round_robin_cost} comparisons")
    for m in summary.metrics:
        d = summary.comparisons_to_target[m]
        save = 100.0 * (1.0 - d["active"] / d["random"])
        print(
            f"  {m:12s} (target {summary.targets[m]}): "
            f"round_robin {d['round_robin']:.1f}  random {d['random']:.1f}  "
            f"active {d['active']:.1f}  ({save:.0f}% fewer than random)"
        )


if __name__ == "__main__":
    main()
