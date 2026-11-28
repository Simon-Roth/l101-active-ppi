"""The log-linear predictor: it recovers a known model, and cross-fitting keeps documents apart."""
import numpy as np
import pytest

from ppi_mt import predictor


def data(N=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 3))
    beta = np.array([0.8, -0.4, 0.0])
    R = rng.gamma(0.5, 2.0, N) * np.exp(1.0 + X @ beta)                 # E[R | x] = exp(1 + x . beta)
    return X, R, beta


def test_fit_recovers_the_coefficients():
    X, R, beta = data()
    assert np.allclose(predictor.fit(X, R), beta, atol=0.08)
    assert np.allclose(predictor.fit(X, 100 * R), predictor.fit(X, R), atol=1e-5)   # the scale of R does not matter


def test_score_is_the_root_of_the_predicted_error():
    X, _, beta = data(N=10)
    assert np.allclose(predictor.score(beta, X) ** 2, np.exp(X @ beta))


def test_cross_fit_scores_follow_the_truth():
    X, R, beta = data(N=1500)
    groups = np.arange(len(R)) // 15
    u = predictor.cross_fit(X, R, groups)
    assert np.corrcoef(np.log(u), 0.5 * X @ beta)[0, 1] > 0.98


def test_freeze_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "FROZEN", tmp_path / "frozen.json")
    sha = predictor.freeze({"beta": [0.1, 0.2], "tau": 0.0})
    content = predictor.frozen()
    assert content["sha256"] == sha and content["beta"] == [0.1, 0.2]


def test_found_tells_a_good_score_from_a_blind_one():
    _, R, _ = data(N=2000)
    best = predictor.found(np.sqrt(R), R, share=0.2)
    assert np.isclose(best["rank correlation"], 1) and np.isclose(best["top"], best["best"])
    blind = predictor.found(np.random.default_rng(1).random(len(R)), R, share=0.2)
    assert abs(blind["rank correlation"]) < 0.1 and abs(blind["top"] - 0.2) < 0.08 and blind["best"] > 0.5


def test_extremes_come_from_the_two_ends():
    u = np.random.default_rng(0).random(500)
    high, low = predictor.extremes(u, k=20, share=0.1, seed=0)
    assert len(set(high)) == len(set(low)) == 20
    assert u[high].min() >= np.quantile(u, 0.9) - 1e-12 and u[low].max() <= np.quantile(u, 0.1) + 1e-12
    again = predictor.extremes(u, k=20, share=0.1, seed=0)
    assert (again[0] == high).all() and (again[1] == low).all()              # the seed fixes the draw


def test_cross_fit_needs_a_stable_group_kfold():
    for old in ["1.7.2", "1.8.0"]:
        with pytest.raises(RuntimeError, match="1.9"):
            predictor._check_group_kfold(old)
    for new in ["1.9.0", "1.9.1", "1.10.0.dev0", "2.0"]:
        predictor._check_group_kfold(new)
    predictor._check_group_kfold()                     # the installed version
