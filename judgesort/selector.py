"""Pair selection strategies.

A selector decides which pair of items to compare next given the current belief
state. The active selector is the point of this project. The round robin and
random selectors are the baselines it is measured against.
"""

from __future__ import annotations

import numpy as np

from judgesort.model import BeliefState


class RoundRobinSelector:
    """Fixed schedule that walks through every unordered pair once, then repeats.

    This is the naive upper bound most teams reach for: compare everything with
    everything. Cost grows as n squared over two.
    """

    def __init__(self, n: int):
        self.pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        self._k = 0

    def next_pair(self, belief: BeliefState) -> tuple[int, int]:
        pair = self.pairs[self._k % len(self.pairs)]
        self._k += 1
        return pair


class RandomSelector:
    """Uniformly random distinct pair each step.

    A fair budget matched baseline: spend the same number of comparisons as the
    active selector but scatter them at random.
    """

    def __init__(self, n: int, seed: int = 0):
        self.n = n
        self.rng = np.random.default_rng(seed)

    def next_pair(self, belief: BeliefState) -> tuple[int, int]:
        i, j = self.rng.choice(self.n, size=2, replace=False)
        return int(i), int(j)


class ActiveSelector:
    """Information driven pair selection.

    The next pair is chosen to maximise expected information about the ranking.
    We score every pair by the binary entropy of its predicted outcome, which is
    high exactly when the model cannot yet call the winner, and add a small bonus
    for pairs that are adjacent in the current estimated order, since resolving
    neighbours is what actually fixes the ranking. A short cooldown discourages
    hammering the same pair before its update has propagated.
    """

    def __init__(self, n: int, adjacency_bonus: float = 0.35, cooldown: int = 1):
        self.n = n
        self.adjacency_bonus = float(adjacency_bonus)
        self.cooldown = int(cooldown)
        self._recent: list[tuple[int, int]] = []

    def next_pair(self, belief: BeliefState) -> tuple[int, int]:
        score = belief.pair_outcome_entropy()

        order = belief.ranking()
        rank_of = np.empty(self.n, dtype=int)
        rank_of[order] = np.arange(self.n)
        rank_gap = np.abs(rank_of[:, None] - rank_of[None, :])
        adjacency = np.where(rank_gap == 1, self.adjacency_bonus, 0.0)
        score = score + adjacency

        for a, b in self._recent[-self.cooldown:]:
            score[a, b] = -np.inf
            score[b, a] = -np.inf

        i, j = np.unravel_index(np.argmax(score), score.shape)
        pair = (int(i), int(j))
        self._recent.append(pair)
        return pair
