"""Agreement, equal-length tests, and blind human-check worksheets: hand-checked cases."""
import numpy as np
import pandas as pd

from ppi_mt import agreement
from ppi_mt.data import Campaign


def test_perfect_agreement_and_pi_by_hand():
    a = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    r = agreement.agreement(a, a, reps=500)
    assert r["agreement"] == 1 and r["pi"] == 1
    r2 = agreement.agreement([1, 1, 0, 0], [1, 0, 0, 0], reps=500)
    assert np.isclose(r2["agreement"], 0.75) and np.isclose(r2["pi"], 14 / 30)


def test_bins_and_exact_equal_length():
    assert agreement.bins([1, 5, 6, 10, 11, 23], 5).tolist() == [1, 1, 2, 2, 3, 5]
    y = np.array([1, 1, 1, 0, 0, 0, 1])
    group = np.array([True, True, True, False, False, False, True])
    r = agreement.at_equal_length(y, group, [3, 4, 5, 2, 3, 4, 30], width=5, n_perm=5000, seed=0)
    assert np.isclose(r["p exact"], 0.1) and r["within"] == 1
    # Pure length difference gives within = 0 and p_exact = 1
    y2 = np.array([1, 0, 0, 0] + [1, 1, 1, 0] * 3 + [1, 1, 1, 0] + [1, 0, 0, 0] * 3)
    g2 = np.array([True] * 16 + [False] * 16)
    l2 = np.array([3] * 4 + [12] * 12 + [12] * 4 + [3] * 12)
    r2 = agreement.at_equal_length(y2, g2, l2, width=5, n_perm=500)
    assert abs(r2["within"]) < 1e-12 and np.isclose(r2["p exact"], 1)


def test_blind_sample_and_evaluate_human_check():
    N, S = 100, 3
    rng = np.random.default_rng(0)
    m = rng.normal(0.7, 0.1, (N, S))
    src = ["word " * (i % 10 + 2) for i in range(N)]
    out = np.array([[f"t_{i}_{s}" for s in range(S)] for i in range(N)], dtype=object)
    c = Campaign(lp="en-ru", systems=["s0", "s1", "s2"], seg=np.arange(N), h=None, m=m,
                 doc=np.arange(N) // 5, domain=np.array(["news"] * N), source=src, outputs=out)
    u = np.arange(1, N + 1, dtype=float)
    blind, key = agreement.blind_sample(c, u, k=5, share=0.1, seed=0)
    assert list(blind.columns) == ["id", "source", "translation_a", "translation_b"]
    assert len(blind) == 10 and set(key["group"]) == {"highest", "lowest"}
    assert (key["group"] == "highest").sum() == 5 and (key["group"] == "lowest").sum() == 5
    # Perfect separation labels
    labels = pd.DataFrame({
        "id": key["id"],
        "hard_source": (key["group"] == "highest").astype(int),
        "major_error": (key["group"] == "highest").astype(int),
    })
    ev = agreement.evaluate_human_check(key, labels, width=5, mqm_major=(key["group"] == "highest").astype(int))
    assert ev.loc["hard_source", "rate_high"] == 1.0 and ev.loc["hard_source", "rate_low"] == 0.0
    assert ev.loc["hard_source", "p_fisher"] < 0.01 and ev.loc["major_error", "mqm_agreement"] == 1.0
    assert np.isclose(ev.loc["major_error", "mqm_pi"], 1.0)


def test_blind_sample_shows_only_allowed_outputs():
    N, S = 40, 4
    rng = np.random.default_rng(1)
    m = rng.normal(0.7, 0.1, (N, S))
    m[:, 0] = 0.99                                       # system 0 scores highest everywhere ...
    out = np.array([[f"t_{i}_{s}" for s in range(S)] for i in range(N)], dtype=object)
    c = Campaign(lp="en-el", systems=["s0", "s1", "s2", "s3"], seg=np.arange(N), h=None, m=m,
                 doc=np.arange(N), domain=np.array(["x"] * N), source=["a b c"] * N, outputs=out)
    u = np.arange(1, N + 1, dtype=float)
    ok = np.ones((N, S), dtype=bool)
    ok[:, 0] = False                                     # ... but may never be shown
    blind, key = agreement.blind_sample(c, u, k=4, share=0.2, seed=0, shown_ok=ok)
    assert "s0" not in set(key.sys_a) | set(key.sys_b)
    for r in key.itertuples():                           # the shown pair: highest and lowest among s1..s3
        allowed = m[r.segment, 1:]
        shown = {r.sys_a, r.sys_b}
        assert shown == {f"s{1 + int(np.argmax(allowed))}", f"s{1 + int(np.argmin(allowed))}"}
    # without shown_ok the result is the unfiltered choice, unchanged
    _, key_all = agreement.blind_sample(c, u, k=4, share=0.2, seed=0)
    assert all("s0" in {r.sys_a, r.sys_b} for r in key_all.itertuples())
