"""Judge abstractions.

A judge is any callable that, given two item indices, returns the index of the
one it considers better. In production this wraps a single LLM prompt of the
form "which answer is better, A or B". For measurement and testing we provide a
simulated Bradley-Terry judge with a known ground truth and tunable noise.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Judge(Protocol):
    """Anything that can decide a pairwise comparison."""

    def compare(self, i: int, j: int) -> int:
        """Return ``i`` or ``j``, whichever is judged better."""
        ...


class BradleyTerryJudge:
    """Simulated noisy judge backed by hidden ground truth qualities.

    The probability that item ``i`` is preferred over item ``j`` follows the
    logistic Bradley-Terry model on the true qualities. ``noise`` scales the
    quality gap: small noise gives an almost perfect judge, large noise gives a
    judge that is barely better than a coin flip on close pairs. This mirrors a
    real LLM judge that is reliable on obvious pairs and shaky on near ties.
    """

    def __init__(self, qualities: np.ndarray, noise: float = 0.6, seed: int = 0):
        self.qualities = np.asarray(qualities, dtype=float)
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    @classmethod
    def random(cls, n: int, spread: float = 1.0, noise: float = 0.6, seed: int = 0):
        rng = np.random.default_rng(seed)
        qualities = rng.normal(0.0, spread, size=n)
        return cls(qualities, noise=noise, seed=seed + 1)

    def true_ranking(self) -> np.ndarray:
        """Ground truth order from best to worst."""
        return np.argsort(-self.qualities)

    def prob_i_beats_j(self, i: int, j: int) -> float:
        gap = (self.qualities[i] - self.qualities[j]) / self.noise
        return 1.0 / (1.0 + np.exp(-gap))

    def compare(self, i: int, j: int) -> int:
        self.calls += 1
        return i if self.rng.random() < self.prob_i_beats_j(i, j) else j
