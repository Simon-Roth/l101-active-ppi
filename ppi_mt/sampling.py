"""Sampling probabilities from a score, and what a sampling rule saves (paper, Section 3).

A rule gives every segment a score u_i > 0, its guess, up to a constant, of the square root of the expected metric
error R_i of the segment (paper, Eq. 4).
As in batch active inference (Zrnic and Candès, 2024, Algorithm 1), the probabilities are proportional to the
score, mixed with uniform probabilities,

    pi_i  proportional to  (1 - tau) * u_i / mean(u) + tau,                                (paper, Table 10)

scaled so that they sum to the budget n, and capped at one. tau = 1 is uniform sampling; tau > 0 keeps every
probability above tau * n / N, however wrong the score is. The share tau tuned on the development pair is zero
for every rule of the paper, so its probabilities are proportional to the scores (paper, Section 4).

One probability has to serve all system pairs, so, as Schnabel et al. (2016) do when they compare ranking
functions, a rule should make the summed variance of all pair estimates small. The score that makes it
smallest is the square root of the metric error R of `estimator.metric_error` (Imberg et al., 2023,
Proposition 1 and Algorithm 1, which also gives the capping used here; Angelopoulos et al., 2025,
Proposition 6). R needs the human scores, so a rule can only use a prediction of it (`predictor`).

The measure of a rule is the share of annotations it saves: uniform sampling with n annotations reaches a
certain summed variance; the rule reaches the same with fewer, n', and saves 1 - n' / n.
"""
import numpy as np


def probabilities(u: np.ndarray, n: float, tau: float = 0.0) -> np.ndarray:
    """(N,) probabilities by the rule above that sum to n, none above one."""
    u = np.asarray(u, dtype=float)
    assert (u >= 0).all() and u.sum() > 0 and 0 <= tau <= 1 and 0 < n <= len(u)
    v = (1 - tau) * u / u.mean() + tau
    pi = np.zeros(len(v))
    free = np.ones(len(v), dtype=bool)            # segments not yet capped at one
    while True:
        pi[free] = (n - (~free).sum()) * v[free] / v[free].sum()
        over = free & (pi > 1)
        if not over.any():
            return pi
        pi[over] = 1.0
        free &= ~over


def summed_variance(u: np.ndarray, R: np.ndarray, n: float, tau: float = 0.0) -> float:
    """sum_i (1/pi_i - 1) R_i for the rule with score u at budget n: Eq. 2 summed over the pairs, times N^2."""
    return float(((1 / probabilities(u, n, tau) - 1) * R).sum())


def needed(u: np.ndarray, R: np.ndarray, target: float, tau: float = 0.0) -> float:
    """The number of annotations n' with which the rule with score u reaches the summed variance `target` (in
    the units of `summed_variance`), found by bisection. It is an expected number, since each segment is drawn
    independently."""
    N = len(R)
    lo, hi = 1e-6 * N, float(N)                   # with all N annotated the variance is zero, below any target
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if summed_variance(u, R, mid, tau) > target else (lo, mid)
    return hi


def saving(u: np.ndarray, R: np.ndarray, b: float, tau: float = 0.0, cost: np.ndarray = None) -> float:
    """Share of annotations that the rule with score u saves against uniform sampling at the budget share b.

    Uniform sampling annotates n = b * N segments. The rule needs n' annotations for the same summed variance
    (with the true metric error R, `needed`). Returns 1 - n' / n, which is negative if the rule needs more
    annotations than uniform sampling. With a cost per segment (e.g. its length), the saving is in expected
    cost: 1 - sum_i pi'_i cost_i / (b * sum_i cost_i).
    """
    N = len(R)
    cost = np.ones(N) if cost is None else np.asarray(cost, dtype=float)
    n = needed(u, R, (1 / b - 1) * R.sum(), tau)
    return float(1 - (probabilities(u, n, tau) * cost).sum() / (b * cost.sum()))


def tune_tau(u: np.ndarray, R: np.ndarray, b: float, grid=np.round(np.arange(0, 1.01, 0.1), 2)) -> float:
    """The uniform share tau on the grid with the smallest summed variance at budget share b, on a campaign whose
    metric error R is known (Zrnic and Candès, 2024; Eq. 12 of arXiv v3). u must not have been fitted on the same segments."""
    return float(min(grid, key=lambda tau: summed_variance(u, R, b * len(R), tau)))
