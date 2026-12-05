"""Replaying a campaign: the limiting cases, the coverage of the intervals, the bias of selection."""
import numpy as np
import pandas as pd

from ppi_mt import estimator as est
from ppi_mt import evaluate
from ppi_mt.data import Campaign
from tests.test_estimator import campaign


def widening(N=2000, S=5, seed=0):
    """Scores in which the systems differ more on hard segments, as in MT: h = -hardness * (1 + system effect)."""
    rng = np.random.default_rng(seed)
    hard = rng.gamma(1.0, 1.0, (N, 1))
    h = -hard * (1 + np.linspace(0, 1, S)) + rng.normal(0, 0.3, (N, S))
    m = 0.1 * h + rng.normal(0, 0.2, (N, S))
    return h, m


def test_annotating_everything_has_no_error():
    h, m = campaign()
    r = evaluate.simulate(h, m, np.ones(len(h)), reps=3)
    assert r["rmse"] < 1e-12 and r["coverage"] == 1 and r["agree"] == 1
    s = evaluate.selection(h, np.arange(len(h)), 1.0)
    assert s["rmse"] < 1e-12 and np.isclose(s["inflation"], 1)


def test_intervals_cover_and_the_formula_matches():
    h, m = campaign(N=800)
    R = est.metric_error(h, m)
    pi = np.clip(0.25 * np.sqrt(R) / np.sqrt(R).mean(), 0.03, 1)
    r = evaluate.simulate(h, m, pi, reps=1500, seed=3)
    assert 0.93 < r["coverage"] < 0.97 and 0.9 < r["var_ratio"] < 1.1
    plain = evaluate.simulate(h, m, np.full(len(h), 0.25), reps=1500, seed=3, use_metric=False)
    assert 0.93 < plain["coverage"] < 0.97 and plain["rmse"] > r["rmse"]
    # The estimate is centred on full annotation: the mean error over the replays is what their finite number
    # leaves (about rmse / sqrt(1500) = 2.6% of the rmse), far below the error of a single replay.
    assert r["bias"] < 0.06 * r["rmse"] and plain["bias"] < 0.06 * plain["rmse"]


def test_one_slope_per_pair_in_the_replay():
    """With one slope per pair, as Gao et al. fit it, the intervals cover and Eq. 2 matches the replay too."""
    h, m = campaign(N=800)
    r = evaluate.simulate(h, m, np.full(len(h), 0.25), reps=1000, seed=3, per_pair=True)
    assert 0.93 < r["coverage"] < 0.97 and 0.9 < r["var_ratio"] < 1.1


def test_selection_by_hardness_inflates_the_differences():
    """Where the systems differ more on hard segments, the hard half overstates their differences."""
    h, m = widening()
    hardness = -h.mean(1)
    s = evaluate.selection(h, hardness, 0.5)
    assert s["inflation"] > 1.2 and s["coverage"] < 0.9
    random = evaluate.selection(h, np.random.default_rng(0).random(len(h)), 0.5)
    assert random["rmse"] < s["rmse"]


def test_bootstrap_and_strategy_table():
    h, m = widening(N=600)
    N = len(h)
    doc = np.arange(N) // 6
    R = est.metric_error(h, m)
    rules = {"good": (np.sqrt(R), 0.0), "none": (np.ones(N), 0.0)}
    b = evaluate.bootstrap(h, m, doc, rules, 0.25, reps=50)
    assert b.loc["good", "lo"] > 0.1 and abs(b.loc["none", "saving"]) < 1e-6
    assert b.loc["good", "lo"] <= b.loc["good", "saving"] <= b.loc["good", "hi"]
    c = Campaign(lp="en-de", systems=list("abcde"), seg=np.arange(N), h=h, m=m, doc=doc, domain=doc, source=[""] * N,
                 outputs=np.empty((N, 5), dtype=object))
    signals = pd.DataFrame({"diversity": -h.mean(1), "spread": m.var(1)})
    t = evaluate.strategies(c, signals, rules, budgets=(0.25,), reps=50, boot=20)
    assert len(t) == 6 and t.loc[(0.25, "uniform sample, PPI++"), "saving"] == 0
    assert t.loc[(0.25, "uniform sample, human scores only"), "saving"] < 0
    assert t.loc[(0.25, "sample by good"), "rmse"] < t.loc[(0.25, "uniform sample, PPI++"), "rmse"]
    assert t.loc[(0.25, "select by diversity"), "inflation"] > 1


def test_resamples_draw_whole_documents():
    doc = np.repeat(np.arange(20), 5)                                   # 20 documents of 5 segments
    draws = list(evaluate.resamples(doc, reps=30, seed=1))
    assert len(draws) == 30 and all(len(idx) == 100 for idx in draws)
    assert all((np.bincount(idx, minlength=100).reshape(20, 5).std(1) == 0).all() for idx in draws)
    assert any(len(np.unique(doc[idx])) < 20 for idx in draws)          # with replacement: some documents are left out
    assert all(np.array_equal(x, y) for x, y in zip(draws, evaluate.resamples(doc, reps=30, seed=1)))


def test_decomposition_separates_correction_and_sampling():
    h, m = campaign(N=800)
    N, b = len(h), 0.25
    R, R_human = est.metric_error(h, m), est.metric_error(h)
    flat = evaluate.decomposition(h, m, np.ones(N), b)                  # a rule without information: uniform
    assert np.isclose(flat.loc["human scores only", "segments"], b * N) and flat.loc["human scores only", "saving"] == 0
    # uniform PPI++ needs n' with (N / n' - 1) sum(R) = (1 / b - 1) sum(R_human)
    assert np.isclose(flat.loc["correction only", "segments"], N / (1 + (1 / b - 1) * R_human.sum() / R.sum()), atol=1e-6)
    assert abs(flat.loc["sampling only", "saving"]) < 1e-9
    assert np.isclose(flat.loc["both", "segments"], flat.loc["correction only", "segments"])
    # a rule that knows where the human scores vary helps the human mean; one that knows the metric error helps PPI++
    assert evaluate.decomposition(h, m, np.sqrt(R_human), b).loc["sampling only", "saving"] > 0.1
    best = evaluate.decomposition(h, m, np.sqrt(R), b)
    assert best.loc["both", "segments"] < best.loc["correction only", "segments"] == flat.loc["correction only", "segments"]
    # an ablation is one more "sampling only" row: the uniform rule saves nothing, the rule itself repeats its row
    extra = evaluate.decomposition(h, m, np.sqrt(R_human), b, ablations={"uniform": np.ones(N), "same": np.sqrt(R_human)})
    assert abs(extra.loc["sampling only, uniform", "saving"]) < 1e-9
    assert np.isclose(extra.loc["sampling only, same", "segments"], extra.loc["sampling only", "segments"])


def test_document_replay_and_bootstrap():
    h, m = widening(N=800)
    doc = np.repeat(np.arange(160), 5)
    _, R_doc, counts = est.document_metric_error(h, m, doc)
    pi_doc = np.full(160, 0.25)
    res = evaluate.simulate_documents(h, m, doc, pi_doc, reps=600, seed=4)
    assert 0.90 < res["coverage"] < 0.98 and 0.85 < res["var_ratio"] < 1.15
    assert res["bias"] < 0.08 * res["rmse"]
    rules_doc = {"good": (np.sqrt(R_doc / counts), 0.0), "uni": (np.ones(160), 0.0)}
    boot = evaluate.bootstrap_documents(h, m, doc, rules_doc, 0.25, reps=40, cost_doc=counts)
    assert boot.loc["good", "lo"] > 0.05 and abs(boot.loc["uni", "saving"]) < 1e-6
