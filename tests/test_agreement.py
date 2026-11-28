"""Agreement between two readers and the difference of a label's rate at equal length: hand-checked cases."""
import numpy as np

from ppi_mt import agreement


def test_perfect_agreement_gives_pi_one():
    a = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    r = agreement.agreement(a, a, reps=500)
    assert r["agreement"] == 1 and r["pi"] == 1 and r["pi lo"] == 1 and r["pi hi"] == 1
    assert r["positive a"] == r["positive b"] == 4 and r["n"] == 8


def test_pi_by_hand():
    # p_o = 3/4; pooled share q = 3/8; p_e = (3/8)^2 + (5/8)^2 = 34/64; pi = (48/64 - 34/64) / (30/64) = 14/30
    r = agreement.agreement([1, 1, 0, 0], [1, 0, 0, 0], reps=500)
    assert np.isclose(r["agreement"], 0.75) and np.isclose(r["pi"], 14 / 30)
    assert r["positive a"] == 2 and r["positive b"] == 1
    assert r["pi lo"] <= r["pi"] <= r["pi hi"] and r["agreement lo"] <= 0.75 <= r["agreement hi"]


def test_independent_readers_give_pi_near_zero():
    rng = np.random.default_rng(0)
    a, b = rng.random(20_000) < 0.3, rng.random(20_000) < 0.3
    r = agreement.agreement(a, b, reps=200)
    assert abs(r["pi"]) < 0.03 and r["pi lo"] < 0 < r["pi hi"]


def test_pi_is_undefined_when_every_label_is_the_same():
    r = agreement.agreement([0, 0, 0], [0, 0, 0], reps=100)
    assert r["agreement"] == 1 and np.isnan(r["pi"]) and np.isnan(r["pi lo"])


def test_bins_of_five_words():
    assert agreement.bins([1, 5, 6, 10, 11, 23], 5).tolist() == [1, 1, 2, 2, 3, 5]
    assert agreement.bins([15, 16, 45], 15).tolist() == [1, 2, 3]


def test_exact_p_in_one_bin():
    # One bin of six texts, three of each group; group A has the three positives. Of the 20 ways to choose which
    # three texts are A, one gives A all three positives and one gives A none: two-sided p = 2 / 20.
    # A seventh text of group A lies alone in a longer bin and is not used.
    y = np.array([1, 1, 1, 0, 0, 0, 1])
    group = np.array([True, True, True, False, False, False, True])
    length = np.array([3, 4, 5, 2, 3, 4, 30])
    r = agreement.at_equal_length(y, group, length, width=5, n_perm=20_000, seed=0)
    assert r["n a"] == 3 and r["n b"] == 3 and r["rate a"] == 1 and r["rate b"] == 0 and r["within"] == 1
    assert abs(r["p"] - 0.1) < 0.01


def test_a_difference_due_to_length_alone_is_not_significant():
    # Short texts (bin 1) rarely have the label, long ones (bin 3) often, at the same rate in both groups.
    # Group A is mostly long, B mostly short, so the plain difference of the rates is large; within the bins it
    # is zero, and so every permutation is as far from the expectation as the observed one: p = 1.
    y = np.array([1, 0, 0, 0] + [1, 1, 1, 0] * 3 + [1, 1, 1, 0] + [1, 0, 0, 0] * 3)
    group = np.array([True] * 4 + [True] * 12 + [False] * 4 + [False] * 12)
    length = np.array([3] * 4 + [12] * 12 + [12] * 4 + [3] * 12)
    r = agreement.at_equal_length(y, group, length, width=5, n_perm=5000, seed=1)
    assert np.isclose(r["rate a"], 10 / 16) and np.isclose(r["rate b"], 6 / 16)     # unstratified: 0.25 apart
    assert abs(r["within"]) < 1e-12 and r["p"] > 0.99


def test_a_difference_at_equal_length_is_found():
    rng = np.random.default_rng(2)
    length = rng.integers(1, 30, 400)
    group = rng.random(400) < 0.5
    y = (rng.random(400) < np.where(group, 0.6, 0.3)).astype(int)
    r = agreement.at_equal_length(y, group, length, width=5, n_perm=2000)
    assert r["p"] < 0.01 and 0.15 < r["within"] < 0.45
    flipped = agreement.at_equal_length(y, ~group, length, width=5, n_perm=2000)
    assert np.isclose(flipped["within"], -r["within"]) and np.isclose(flipped["p"], r["p"], atol=0.01)
    null = agreement.at_equal_length(rng.permutation(y), group, length, width=5, n_perm=2000)
    assert null["p"] > 0.01
    again = agreement.at_equal_length(y, group, length, width=5, n_perm=2000)
    assert again == r                                                          # the seed fixes the permutations


def test_exact_p_matches_the_hand_count_and_the_permutations():
    # the case of test_exact_p_in_one_bin: exactly 2 of the 20 ways
    y = np.array([1, 1, 1, 0, 0, 0, 1])
    group = np.array([True, True, True, False, False, False, True])
    r = agreement.at_equal_length(y, group, [3, 4, 5, 2, 3, 4, 30], width=5, n_perm=2000)
    assert np.isclose(r["p exact"], 0.1)
    rng = np.random.default_rng(3)
    length = rng.integers(1, 30, 120)
    group = rng.random(120) < 0.5
    y = (rng.random(120) < np.where(group, 0.5, 0.35)).astype(int)
    r = agreement.at_equal_length(y, group, length, width=5, n_perm=20_000)
    assert abs(r["p"] - r["p exact"]) < 4 * np.sqrt(r["p exact"] * (1 - r["p exact"]) / 20_000) + 1e-4


def test_exact_p_is_one_for_a_difference_due_to_length_alone():
    y = np.array([1, 0, 0, 0] + [1, 1, 1, 0] * 3 + [1, 1, 1, 0] + [1, 0, 0, 0] * 3)
    group = np.array([True] * 16 + [False] * 16)
    length = np.array([3] * 4 + [12] * 12 + [12] * 4 + [3] * 12)
    assert np.isclose(agreement.at_equal_length(y, group, length, width=5, n_perm=100)["p exact"], 1)


def test_ppi_rate_by_hand():
    # model rate over N = 4 texts: 1/2, variance (1/4) / 4; on the n = 2 labelled texts the model says 1, 0 and
    # the reader 1, 1: differences 0, 1, mean 1/2, variance (1/4) / 2. Rate 1/2 + 1/2 = 1, variance 3/16.
    r = agreement.ppi_rate([1, 1, 0, 0], [1, 0], [1, 1])
    assert np.isclose(r["rate"], 1) and np.isclose(r["variance"], 1 / 16 + 1 / 8)
    assert r["model rate"] == 0.5 and r["human rate"] == 1 and (r["N"], r["n"]) == (4, 2)


def test_ppi_rate_is_the_model_rate_when_the_reader_agrees():
    r = agreement.ppi_rate([1, 0, 0, 1, 1], [1, 0], [1, 0])
    assert np.isclose(r["rate"], 0.6) and np.isclose(r["variance"], 0.24 / 5)


def test_ppi_rate_is_unbiased_and_its_interval_covers():
    # 200 texts, the reader's labels Y, a model that is wrong on a fifth of them; 30 labelled at random
    rng = np.random.default_rng(4)
    Y = (rng.random(200) < 0.3).astype(int)
    f = np.where(rng.random(200) < 0.2, 1 - Y, Y)
    rates, cover = [], []
    for _ in range(4000):
        j = rng.choice(200, 30, replace=False)
        r = agreement.ppi_rate(f, f[j], Y[j])
        rates.append(r["rate"])
        cover.append(abs(r["rate"] - Y.mean()) <= 1.96 * np.sqrt(r["variance"]))
    assert abs(np.mean(rates) - Y.mean()) < 0.005 and np.mean(cover) > 0.93


def test_ppi_difference_by_hand():
    d = agreement.ppi_difference({"rate": 0.6, "variance": 0.01}, {"rate": 0.2, "variance": 0.03})
    assert np.isclose(d["difference"], 0.4) and np.isclose(d["se"], 0.2)
    assert np.isclose(d["lo"], 0.4 - 1.959964 * 0.2) and np.isclose(d["hi"], 0.4 + 1.959964 * 0.2)


def test_the_rule():
    model = {"p": 0.001, "within": 0.4}
    human = {"difference": 0.3, "lo": 0.1, "hi": 0.5}
    assert agreement.meets_rule(model, human)                                          # (a), (b), (c) hold
    assert not agreement.meets_rule(model, {"difference": -0.3, "lo": -0.5, "hi": -0.1})   # opposite signs
    assert not agreement.meets_rule({"p": 0.05, "within": 0.4}, human)                  # (a) fails: p >= 0.05
    assert not agreement.meets_rule(model, {"difference": 0.3, "lo": -0.02, "hi": 0.62})   # (b): 0 in the interval
    assert agreement.meets_rule({"p": 0.01, "within": -0.6}, {"difference": -0.5, "lo": -0.7, "hi": -0.3})
