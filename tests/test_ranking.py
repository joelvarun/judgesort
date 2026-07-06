"""Sanity tests for the belief update, the judge, and the ranking loop."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from judgesort import ActiveSelector, BradleyTerryJudge, RandomSelector, rank
from judgesort.experiment import kendall_tau, metric_curves


def test_belief_moves_toward_winner():
    from judgesort.model import BeliefState

    b = BeliefState(2, sigma0=1.0, beta=0.5)
    for _ in range(20):
        b.observe(0, 1)
    assert b.mu[0] > b.mu[1]
    # Variance must shrink from the prior after evidence.
    assert b.var[0] < 1.0


def test_kendall_tau_bounds():
    a = np.array([0, 1, 2, 3])
    assert kendall_tau(a, a) == 1.0
    assert kendall_tau(a, a[::-1]) == -1.0


def test_active_beats_random_on_average():
    budget = 90
    active_final = []
    random_final = []
    for seed in range(40):
        ca = metric_curves("active", 16, budget, 0.45, 0.5, 1.2, seed=seed)
        cr = metric_curves("random", 16, budget, 0.45, 0.5, 1.2, seed=seed)
        active_final.append(ca["kendall_tau"][-1])
        random_final.append(cr["kendall_tau"][-1])
    assert np.mean(active_final) > np.mean(random_final)


def test_rank_recovers_clear_order():
    # Well separated qualities and a low noise judge should recover the top item.
    q = np.array([3.0, 2.0, 1.0, 0.0, -1.0, -2.0])
    judge = BradleyTerryJudge(q, noise=0.3, seed=1)
    order = rank(len(q), judge, budget=60, selector=ActiveSelector(len(q)))
    assert order[0] == 0
    assert order[-1] == len(q) - 1


def test_early_stop_respects_budget():
    q = np.array([2.0, 1.0, 0.0, -1.0])
    judge = BradleyTerryJudge(q, noise=0.3, seed=2)
    order = rank(len(q), judge, budget=200, selector=RandomSelector(len(q)), stop_patience=5)
    assert len(order) == len(q)
    assert judge.calls <= 200


if __name__ == "__main__":
    test_belief_moves_toward_winner()
    test_kendall_tau_bounds()
    test_active_beats_random_on_average()
    test_rank_recovers_clear_order()
    test_early_stop_respects_budget()
    print("all tests passed")
