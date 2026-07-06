"""Monte Carlo harness that measures ranking quality against comparison budget.

Everything here produces real measured numbers. No value in the README or the
chart is hand written: the demo runs these functions and reads back the output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from judgesort.judge import BradleyTerryJudge
from judgesort.model import BeliefState
from judgesort.selector import ActiveSelector, RandomSelector, RoundRobinSelector


def kendall_tau(order_a: np.ndarray, order_b: np.ndarray) -> float:
    """Kendall rank correlation between two orderings of the same items.

    Returns a value in ``[-1, 1]``: 1 is identical order, -1 is fully reversed.
    """
    n = len(order_a)
    rank_a = np.empty(n, dtype=int)
    rank_b = np.empty(n, dtype=int)
    rank_a[order_a] = np.arange(n)
    rank_b[order_b] = np.arange(n)

    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(rank_a[i] - rank_a[j]) * np.sign(rank_b[i] - rank_b[j])
            if s > 0:
                concordant += 1
            elif s < 0:
                discordant += 1
    total = n * (n - 1) / 2
    return (concordant - discordant) / total


def top_k_recall(pred_order: np.ndarray, true_order: np.ndarray, k: int) -> float:
    """Fraction of the true top ``k`` items that appear in the predicted top ``k``."""
    return len(set(pred_order[:k]) & set(true_order[:k])) / k


def _make_selector(name: str, n: int, seed: int):
    if name == "active":
        return ActiveSelector(n)
    if name == "random":
        return RandomSelector(n, seed=seed)
    if name == "round_robin":
        return RoundRobinSelector(n)
    raise ValueError(f"unknown selector {name!r}")


# Metric registry. Each entry maps a predicted order and the true order to a
# scalar in [0, 1] where higher is better, so "reach target" means ">= target".
METRICS = {
    "top1": lambda pred, true, n: float(pred[0] == true[0]),
    "top3_recall": lambda pred, true, n: top_k_recall(pred, true, 3),
    "kendall_tau": lambda pred, true, n: (kendall_tau(pred, true) + 1.0) / 2.0,
}


def metric_curves(
    strategy: str,
    n: int,
    budget: int,
    noise: float,
    beta: float,
    spread: float,
    seed: int,
) -> dict:
    """Per step value of every metric for one trial of one strategy."""
    judge = BradleyTerryJudge.random(n, spread=spread, noise=noise, seed=seed)
    true_order = judge.true_ranking()
    belief = BeliefState(n, sigma0=1.0, beta=beta)
    selector = _make_selector(strategy, n, seed=seed + 7)

    out = {name: np.empty(budget) for name in METRICS}
    for step in range(budget):
        i, j = selector.next_pair(belief)
        winner = judge.compare(i, j)
        loser = j if winner == i else i
        belief.observe(winner, loser)
        pred = belief.ranking()
        for name, fn in METRICS.items():
            out[name][step] = fn(pred, true_order, n)
    return out


@dataclass
class Summary:
    n: int
    budget: int
    trials: int
    noise: float
    strategies: list
    metrics: list
    mean_curves: dict          # metric -> strategy -> list over budget
    comparisons_to_target: dict  # metric -> strategy -> comparisons (float)
    targets: dict              # metric -> target level
    round_robin_cost: int


def run(
    n: int = 16,
    budget: int = 160,
    trials: int = 300,
    noise: float = 0.45,
    beta: float = 0.5,
    spread: float = 1.2,
    targets=None,
    strategies=("active", "random"),
    base_seed: int = 1000,
) -> Summary:
    """Average learning curves and comparisons to target across many trials.

    ``targets`` maps a metric name to the level that counts as "good enough".
    The reported cost is the mean number of comparisons to first reach it.
    """
    if targets is None:
        # kendall target is expressed on the normalised [0,1] scale, so 0.925
        # here corresponds to a raw Kendall tau of about 0.85.
        targets = {"top1": 1.0, "top3_recall": 1.0, "kendall_tau": 0.925}

    metric_names = list(targets.keys())
    curves = {m: {s: np.zeros(budget) for s in strategies} for m in metric_names}
    hits = {m: {s: [] for s in strategies} for m in metric_names}

    for trial in range(trials):
        seed = base_seed + trial
        for strat in strategies:
            per_metric = metric_curves(strat, n, budget, noise, beta, spread, seed)
            for m in metric_names:
                series = per_metric[m]
                curves[m][strat] += series
                reached = np.argmax(series >= targets[m])
                if series[reached] >= targets[m]:
                    hits[m][strat].append(int(reached + 1))
                else:
                    hits[m][strat].append(budget)

    mean_curves = {
        m: {s: (curves[m][s] / trials).tolist() for s in strategies} for m in metric_names
    }
    comparisons_to_target = {
        m: {s: float(np.mean(hits[m][s])) for s in strategies} for m in metric_names
    }
    return Summary(
        n=n,
        budget=budget,
        trials=trials,
        noise=noise,
        strategies=list(strategies),
        metrics=metric_names,
        mean_curves=mean_curves,
        comparisons_to_target=comparisons_to_target,
        targets=targets,
        round_robin_cost=n * (n - 1) // 2,
    )
