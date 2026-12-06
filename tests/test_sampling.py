"""Probabilities from a score, and the saving of a rule."""
import numpy as np

from ppi_mt import sampling


def test_probabilities_sum_to_the_budget_and_stay_below_one():
    u = np.random.default_rng(0).gamma(0.5, 1.0, 500)
    for n in (25, 250, 450):
        pi = sampling.probabilities(u, n)
        assert np.isclose(pi.sum(), n) and pi.max() <= 1 and pi.min() > 0
    pi = sampling.probabilities(u, 25)
    assert np.allclose(pi / pi.sum(), u / u.sum())                      # proportional while nothing is capped
    capped = sampling.probabilities(u, 450)
    assert (capped == 1).any() and np.allclose(capped[capped < 1] / capped[capped < 1].sum(),
                                               u[capped < 1] / u[capped < 1].sum())


def test_uniform_share():
    u = np.random.default_rng(0).gamma(0.5, 1.0, 500)
    assert np.allclose(sampling.probabilities(u, 50, tau=1.0), 0.1)
    assert sampling.probabilities(u, 50, tau=0.3).min() >= 0.3 * 0.1 - 1e-12


def test_saving_of_uniform_and_of_the_best_score():
    R = np.random.default_rng(1).gamma(0.3, 1.0, 2000)
    assert abs(sampling.saving(np.ones(len(R)), R, 0.1)) < 1e-6
    best = 1 - np.sqrt(R).mean() ** 2 / R.mean()                        # known closed form while nothing is capped
    assert np.isclose(sampling.saving(np.sqrt(R), R, 0.01), best, atol=1e-4)
    assert sampling.saving(1 / (R + 0.01), R, 0.1) < 0                  # a score that points the wrong way costs
    assert abs(sampling.saving(np.ones(len(R)), R, 0.1, cost=np.arange(1, len(R) + 1))) < 1e-6


def test_tau_is_one_for_a_harmful_score_and_zero_for_the_best():
    R = np.random.default_rng(1).gamma(0.3, 1.0, 2000)
    assert sampling.tune_tau(1 / (R + 0.01), R, 0.1) == 1.0
    assert sampling.tune_tau(np.sqrt(R), R, 0.1) == 0.0


def test_needed_annotations_for_a_target_variance():
    R = np.random.default_rng(1).gamma(0.3, 1.0, 2000)
    target = (1 / 0.1 - 1) * R.sum()                                    # what a uniform sample of 200 reaches
    assert np.isclose(sampling.needed(np.ones(len(R)), R, target), 200, atol=1e-6)
    n = sampling.needed(np.sqrt(R), R, target)
    assert n < 200 and np.isclose(sampling.saving(np.sqrt(R), R, 0.1), 1 - n / 200)
    assert sampling.needed(np.sqrt(R), R, target / 2) > n               # a smaller variance needs more


def test_budget_for_cost_and_document_scores():
    rng = np.random.default_rng(2)
    N = 400
    u = rng.gamma(1.0, 1.0, N) + 0.1
    cost = rng.uniform(5, 30, N)
    n = sampling.budget_for_cost(u, cost, 0.25 * cost.sum())
    assert np.isclose((sampling.probabilities(u, n) * cost).sum(), 0.25 * cost.sum(), rtol=1e-4)
    # Cost-optimal score sqrt(R / cost) beats sqrt(R) under unequal cost
    R = rng.gamma(0.5, 1.0, N) * cost
    assert sampling.saving(np.sqrt(R / cost), R, 0.25, cost=cost) > sampling.saving(np.sqrt(R), R, 0.25, cost=cost)
    # Document score aggregation
    doc = np.repeat(np.arange(40), 10)
    docs, u_doc, c_doc = sampling.document_scores(u, doc, cost=cost)
    assert len(docs) == 40 and np.allclose(c_doc.sum(), cost.sum())
    d = 3                                                              # u_d = sqrt(sum_{i in d} u_i^2 / c_d)
    assert np.isclose(u_doc[d], np.sqrt((u[doc == d] ** 2).sum() / cost[doc == d].sum()))
    _, u_seg, n_doc = sampling.document_scores(u, doc)                 # without cost, c_d = number of segments
    assert np.allclose(n_doc, 10) and np.isclose(u_seg[d], np.sqrt((u[doc == d] ** 2).sum() / 10))
