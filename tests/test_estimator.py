"""The estimator: its special cases, its centring, and the published results it is an instance of."""
import numpy as np

from ppi_mt import estimator as est


def campaign(N=400, S=5, seed=0):
    """Synthetic scores: a hard-segment effect, a system effect, a metric that sees part of the rest."""
    rng = np.random.default_rng(seed)
    hard = rng.gamma(1.0, 1.0, (N, 1))
    quality = rng.normal(0, 1, (N, S)) * hard
    h = -hard + quality - np.linspace(0, 1, S)
    m = 0.2 * (-hard + 0.5 * quality) + rng.normal(0, 0.1, (N, S)) + 0.7
    return h, m


def test_centre_removes_system_and_segment_means():
    x = centre = est.centre(campaign()[0])
    assert np.allclose(x.mean(0), 0) and np.allclose(centre.mean(1), 0)


def test_metric_error_is_the_sum_over_pairs():
    h, m = campaign()
    a, b = est.pairs(h.shape[1])
    lam = est.slope(h, m)
    d, g = h[:, a] - h[:, b], m[:, a] - m[:, b]
    e = (d - d.mean(0)) - lam * (g - g.mean(0))                         # residual of every pair difference
    assert np.allclose(est.metric_error(h, m), (e ** 2).sum(1))
    # and lam is the least-squares slope of the pair differences on the metric differences, pooled over pairs
    dc, gc = d - d.mean(0), g - g.mean(0)
    assert np.isclose(lam, (dc * gc).sum() / (gc ** 2).sum())


def test_full_annotation_is_recovered():
    h, m = campaign()
    a, b = est.pairs(h.shape[1])
    diff, var, _ = est.estimate(h, m, np.ones(len(h)), m.mean(0))
    assert np.allclose(diff, h.mean(0)[a] - h.mean(0)[b]) and np.allclose(var, 0)


def test_equal_probabilities_give_ppi_plus_plus():
    """Two systems, a uniform sample: Eq. 1 is the estimator of Gao et al. (2026, Eq. 4), written with the mean
    of the metric over all segments, lam being the sample covariance over the sample variance."""
    h, m = campaign(S=2)
    s = np.random.default_rng(1).random(len(h)) < 0.3
    diff, _, lam = est.estimate(h[s], m[s], np.full(s.sum(), 0.3), m.mean(0))
    d, g = h[:, 0] - h[:, 1], m[:, 0] - m[:, 1]
    lam_ppi = np.cov(d[s], g[s])[0, 1] / np.var(g[s], ddof=1)
    assert np.isclose(lam, lam_ppi)
    assert np.isclose(diff[0], d[s].mean() + lam_ppi * (g.mean() - g[s].mean()))


def test_eq_1_and_the_interval_variance_are_those_of_datta_and_polson():
    """Unequal probabilities: for every pair, Eq. 1 is the Hajek form of prediction-powered inference of Datta and
    Polson (2026, arXiv v2, Sec. 2.2), the mean prediction over all N segments minus the weighted mean prediction
    error, with the label Y the human difference of the pair and the prediction the rescaled metric difference
    (fitted slope). The variance that `estimate` returns for the intervals is their Eq. 2.13 with xi_i = pi_i and
    R_i = 1 on the annotated segments."""
    h, m = campaign(N=400)
    N, S = h.shape
    rng = np.random.default_rng(5)
    pi = rng.uniform(0.1, 0.9, N)
    s = rng.random(N) < pi
    diff, var, lam = est.estimate(h[s], m[s], pi[s], m.mean(0))
    xi = pi[s]
    for k, (a, b) in enumerate(zip(*est.pairs(S))):
        Y = h[s, a] - h[s, b]
        e = lam * (m[s, a] - m[s, b]) - Y                                # prediction minus label, their e_i
        delta = (e / xi).sum() / (1 / xi).sum()                          # their Hajek rectifier
        assert np.isclose(diff[k], lam * (m[:, a] - m[:, b]).mean() - delta)
        eq_2_13 = ((1 - xi) / xi ** 2 * (e - delta) ** 2).sum() / (1 / xi).sum() ** 2
        assert np.isclose(var[k], eq_2_13)


def test_one_slope_per_pair_is_the_estimator_of_gao_et_al():
    """per_pair=True, a uniform sample: for every pair Gao et al.'s Eq. 4 with that pair's own slope. With two
    systems there is one pair, and one slope per pair is the one slope."""
    h, m = campaign(S=4)
    s = np.random.default_rng(1).random(len(h)) < 0.3
    pi = np.full(s.sum(), 0.3)
    a, b = est.pairs(4)
    diff, _, lam = est.estimate(h[s], m[s], pi, m.mean(0), per_pair=True)
    d, g = h[:, a] - h[:, b], m[:, a] - m[:, b]
    for k in range(len(a)):
        lam_k = np.cov(d[s, k], g[s, k])[0, 1] / np.var(g[s, k], ddof=1)
        assert np.isclose(lam[k], lam_k)
        assert np.isclose(diff[k], d[s, k].mean() + lam_k * (g[:, k].mean() - g[s, k].mean()))
    one = est.estimate(h[s][:, :2], m[s][:, :2], pi, m.mean(0)[:2])
    per = est.estimate(h[s][:, :2], m[s][:, :2], pi, m.mean(0)[:2], per_pair=True)
    assert np.allclose(one[0], per[0]) and np.allclose(one[1], per[1]) and np.isclose(one[2], per[2][0])


def test_metric_error_variants():
    """centred=False: the residuals of the pairs are not measured from their mean, as when the sums are divided
    by N and the slope is fixed. per_pair=True: one slope per pair. Both agree with their definitions, and one
    slope per pair is the one slope when there are two systems."""
    h, m = campaign()
    a, b = est.pairs(h.shape[1])
    d, g = h[:, a] - h[:, b], m[:, a] - m[:, b]
    assert np.allclose(est.metric_error(h, m, centred=False), ((d - est.slope(h, m) * g) ** 2).sum(1))
    dc, gc = d - d.mean(0), g - g.mean(0)
    lam_pair = (dc * gc).sum(0) / (gc ** 2).sum(0)
    assert np.allclose(est.pair_slopes(h, m), lam_pair)
    assert np.allclose(est.metric_error(h, m, per_pair=True), ((dc - lam_pair * gc) ** 2).sum(1))
    assert np.allclose(est.metric_error(h[:, :2], m[:, :2], per_pair=True), est.metric_error(h[:, :2], m[:, :2]))
    assert np.allclose(est.metric_error(h, per_pair=True), est.metric_error(h))           # without a metric


def test_estimates_are_centred_and_the_variance_formula_holds():
    """Unequal probabilities that are related to the error: the mean of many estimates is the full-annotation
    difference, and their spread is Eq. 2."""
    h, m = campaign(N=600)
    N, S = h.shape
    a, b = est.pairs(S)
    truth = h.mean(0)[a] - h.mean(0)[b]
    R = est.metric_error(h, m)
    pi = np.clip(0.3 * np.sqrt(R) / np.sqrt(R).mean(), 0.05, 1)
    rng = np.random.default_rng(2)
    draws = np.array([est.estimate(h[s], m[s], pi[s], m.mean(0))[0] for s in (rng.random(N) < pi for _ in range(3000))])
    formula = ((1 / pi - 1) * R).sum() / N ** 2 / len(a)
    assert np.abs(draws.mean(0) - truth).max() < 4 * draws.std(0).max() / np.sqrt(len(draws))
    assert abs(((draws - truth) ** 2).mean() / formula - 1) < 0.1


def test_metric_error_is_the_coefficient_of_imberg_et_al():
    """Our setting as a case of Imberg, Axelson-Fisk and Jonasson (2023): the full-data problem is the regression
    of every pair's human difference d on its metric difference g with one intercept per pair and one slope,
    theta = (a_1..a_K, lam); the target of pair p is the linear combination a_p + lam * mean(g_p). Their optimal
    probabilities are proportional to sqrt(c_i), c_i = || L' H^-1 psi_i ||^2 (their Eq. 12, Algorithm 1). The
    test computes c_i from their general formula and finds R_i / N^2."""
    h, m = campaign(N=120, S=4)
    N, S = h.shape
    a, b = est.pairs(S)
    K = len(a)
    d, g = h[:, a] - h[:, b], m[:, a] - m[:, b]
    lam = est.slope(h, m)
    resid = (d - d.mean(0)) - lam * (g - g.mean(0))                     # residuals at the full-data fit
    psi = -2 * np.column_stack([resid, (resid * g).sum(1)])             # gradient of segment i's loss, (N, K+1)
    H = np.zeros((K + 1, K + 1))                                        # Hessian of the summed loss
    H[:K, :K] = 2 * N * np.eye(K)
    H[:K, K] = H[K, :K] = 2 * g.sum(0)
    H[K, K] = 2 * (g ** 2).sum()
    L = np.vstack([np.eye(K), g.mean(0)])                               # column p: a_p + lam * mean(g_p)
    c = ((psi @ np.linalg.inv(H) @ L) ** 2).sum(1)
    assert np.allclose(c, est.metric_error(h, m) / N ** 2)


def test_document_level_estimator():
    """Document-level cluster estimation agrees with full annotation when every document is annotated and
    matches segment-level when each segment is its own document."""
    h, m = campaign(N=120, S=4)
    N, S = h.shape
    a, b = est.pairs(S)
    truth = h.mean(0)[a] - h.mean(0)[b]
    # Single-segment documents reproduce segment-level metric_error and estimate
    seg_doc = np.arange(N)
    docs, R_doc, counts = est.document_metric_error(h, m, seg_doc)
    assert np.array_equal(docs, seg_doc) and np.allclose(counts, 1) and np.allclose(R_doc, est.metric_error(h, m))
    pi = np.full(N, 0.4)
    sel = np.random.default_rng(7).random(N) < pi
    d1, v1, l1 = est.estimate(h[sel], m[sel], pi[sel], m.mean(0))
    d2, v2, l2 = est.document_estimate(h[sel], m[sel], seg_doc[sel], pi[sel], m.mean(0))
    assert np.allclose(d1, d2) and np.allclose(v1, v2) and np.isclose(l1, l2)
    # Multi-segment documents recover truth with zero variance when pi_doc = 1
    doc = np.arange(N) // 6
    d_full, v_full, _ = est.document_estimate(h, m, doc, np.ones(N), m.mean(0))
    assert np.allclose(d_full, truth) and np.allclose(v_full, 0)
