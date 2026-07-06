"""Bayesian skill belief over a set of items.

Each item holds a Gaussian belief over its latent quality (mean mu, variance
sigma squared). Observing "i beat j" updates both beliefs with a moment matched
Gaussian update. This is the standard TrueSkill one on one update with no draws,
written out explicitly so the ranking logic can read the posterior variances and
decide where an extra comparison would help most.
"""

from __future__ import annotations

import math

import numpy as np

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _std_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def _std_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


class BeliefState:
    """Gaussian beliefs over the latent quality of ``n`` items.

    Parameters
    ----------
    n:
        Number of items being ranked.
    mu0:
        Prior mean for every item.
    sigma0:
        Prior standard deviation for every item. Larger means more uncertain
        at the start, which lets early comparisons move the estimates further.
    beta:
        Comparison noise scale. This models how noisy a single judgement is:
        a larger beta means one comparison carries less information.
    """

    def __init__(self, n: int, mu0: float = 0.0, sigma0: float = 1.0, beta: float = 0.5):
        self.n = n
        self.beta = float(beta)
        self.mu = np.full(n, float(mu0), dtype=float)
        self.var = np.full(n, float(sigma0) ** 2, dtype=float)

    def observe(self, winner: int, loser: int) -> None:
        """Update the beliefs of ``winner`` and ``loser`` after one comparison."""
        mu_w, mu_l = self.mu[winner], self.mu[loser]
        var_w, var_l = self.var[winner], self.var[loser]

        c2 = 2.0 * self.beta * self.beta + var_w + var_l
        c = math.sqrt(c2)
        t = (mu_w - mu_l) / c

        # v and w are the mean and variance multipliers of a truncated Gaussian.
        cdf = 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))
        cdf = min(max(cdf, 1e-12), 1.0 - 1e-12)
        pdf = math.exp(-0.5 * t * t) / _SQRT_2PI
        v = pdf / cdf
        w = v * (v + t)

        self.mu[winner] = mu_w + (var_w / c) * v
        self.mu[loser] = mu_l - (var_l / c) * v
        self.var[winner] = var_w * (1.0 - (var_w / c2) * w)
        self.var[loser] = var_l * (1.0 - (var_l / c2) * w)

    def win_probability(self, i: int, j: int) -> float:
        """Model probability that item ``i`` beats item ``j`` in a comparison."""
        c = math.sqrt(2.0 * self.beta * self.beta + self.var[i] + self.var[j])
        t = (self.mu[i] - self.mu[j]) / c
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))

    def pair_outcome_entropy(self) -> np.ndarray:
        """Binary entropy of the predicted outcome for every pair.

        Returns an ``n by n`` matrix. High entropy means the model cannot yet
        call the outcome, so a comparison there is maximally informative. The
        diagonal is set to negative infinity so a pair is never chosen with
        itself.
        """
        mu = self.mu[:, None] - self.mu[None, :]
        c = np.sqrt(2.0 * self.beta * self.beta + self.var[:, None] + self.var[None, :])
        p = _std_cdf(mu / c)
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        h = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        np.fill_diagonal(h, -np.inf)
        return h

    def ranking(self) -> np.ndarray:
        """Item indices ordered from best to worst by posterior mean."""
        return np.argsort(-self.mu)

    def total_uncertainty(self) -> float:
        """Sum of posterior standard deviations, a scalar progress signal."""
        return float(np.sqrt(self.var).sum())
