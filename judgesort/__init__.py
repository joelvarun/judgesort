"""judgesort: budget-aware active ranking for LLM-as-judge pairwise comparisons.

The public surface is deliberately small. Bring your own judge (any callable
that decides which of two items is better) and let the scheduler decide which
pairs are worth spending a comparison on.
"""

from judgesort.model import BeliefState
from judgesort.judge import BradleyTerryJudge, Judge
from judgesort.selector import (
    ActiveSelector,
    RandomSelector,
    RoundRobinSelector,
)
from judgesort.rank import rank

__all__ = [
    "BeliefState",
    "BradleyTerryJudge",
    "Judge",
    "ActiveSelector",
    "RandomSelector",
    "RoundRobinSelector",
    "rank",
]

__version__ = "0.1.0"
