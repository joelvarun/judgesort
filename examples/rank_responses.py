"""Rank candidate answers with your own judge, spending as few calls as possible.

This shows the shape of real usage. The judge here is a stand in that reads a
hidden quality score, but any callable that decides "is answer A better than
answer B" drops in unchanged, including a single LLM prompt.

Run:
    python examples/rank_responses.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from judgesort import ActiveSelector, rank

CANDIDATES = [
    "Terse answer, correct but no reasoning.",
    "Detailed answer with a worked example and correct final result.",
    "Confident answer that is subtly wrong.",
    "Correct answer, slightly rambling.",
    "Mostly correct, one factual slip.",
    "Clear, correct, well structured answer.",
    "Off topic answer.",
    "Correct answer with a helpful caveat.",
    "Verbose answer that buries the correct point.",
    "Plausible answer with a fabricated citation.",
    "Concise and correct with a short justification.",
    "Partially correct, misses an edge case.",
]

# Hidden qualities the judge is noisily sensitive to. In practice this is the
# LLM forming a preference; here we make it explicit so the example is runnable.
TRUE_QUALITY = np.array(
    [0.1, 1.4, -0.6, 0.7, 0.4, 1.6, -1.5, 1.0, -0.2, -0.9, 1.2, 0.0]
)


class CountingJudge:
    """Wraps a preference function and counts how many comparisons were spent."""

    def __init__(self, quality, noise=0.5, seed=7):
        self.quality = np.asarray(quality, dtype=float)
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def compare(self, i, j):
        self.calls += 1
        gap = (self.quality[i] - self.quality[j]) / self.noise
        p = 1.0 / (1.0 + np.exp(-gap))
        return i if self.rng.random() < p else j


def main() -> None:
    n = len(CANDIDATES)
    judge = CountingJudge(TRUE_QUALITY)

    # Early stop once the ranking has held steady, capped at a modest budget.
    order = rank(
        n,
        judge,
        budget=45,
        selector=ActiveSelector(n),
        stop_patience=5,
    )

    full_round_robin = n * (n - 1) // 2
    print(f"candidates: {n}")
    print(f"full round robin would cost: {full_round_robin} comparisons")
    print(f"judgesort spent: {judge.calls} comparisons")
    print()
    print("ranking, best first:")
    for place, idx in enumerate(order, start=1):
        print(f"  {place:>2}. {CANDIDATES[idx]}")


if __name__ == "__main__":
    main()
