"""High level ranking loop that ties a judge, a belief state, and a selector."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from judgesort.model import BeliefState
from judgesort.selector import ActiveSelector


def rank(
    n: int,
    judge,
    budget: int,
    selector=None,
    beta: float = 0.5,
    sigma0: float = 1.0,
    stop_patience: Optional[int] = None,
    on_step: Optional[Callable[[int, BeliefState], None]] = None,
) -> np.ndarray:
    """Rank ``n`` items using at most ``budget`` pairwise comparisons.

    Parameters
    ----------
    n:
        Number of items.
    judge:
        Object with a ``compare(i, j)`` method returning the better index.
    budget:
        Maximum number of comparisons to spend.
    selector:
        Pair selection strategy. Defaults to :class:`ActiveSelector`.
    beta, sigma0:
        Belief hyperparameters (comparison noise and prior spread).
    stop_patience:
        Optional early stop. If the predicted ranking stays unchanged for this
        many consecutive comparisons, the loop returns before exhausting the
        budget. This is the natural "the answer has settled" signal.
    on_step:
        Optional callback invoked as ``on_step(step_index, belief)`` after each
        comparison. Used by the experiment harness to record learning curves.

    Returns
    -------
    numpy.ndarray
        Item indices ordered from best to worst.
    """
    belief = BeliefState(n, sigma0=sigma0, beta=beta)
    selector = selector or ActiveSelector(n)

    last_order = None
    stable_for = 0
    for step in range(budget):
        i, j = selector.next_pair(belief)
        winner = judge.compare(i, j)
        loser = j if winner == i else i
        belief.observe(winner, loser)
        if on_step is not None:
            on_step(step, belief)

        if stop_patience is not None:
            order = belief.ranking()
            if last_order is not None and np.array_equal(order, last_order):
                stable_for += 1
                if stable_for >= stop_patience:
                    break
            else:
                stable_for = 0
            last_order = order

    return belief.ranking()
