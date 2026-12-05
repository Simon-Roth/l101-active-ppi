"""The estimate of the system differences, its variance, and the error of the metric (paper, Section 3).

A campaign has N segments and S systems; h[i, s] is the human score of system s on segment i and m[i, s] its
metric score. Segment i is annotated with probability pi[i], independently of the other segments, and then has
human scores for all S systems. An annotated segment gets the weight w_i = 1 / pi_i, a segment that is not
annotated the weight 0. The estimate of the mean human score of system s over all N segments is

    theta_s = lam * mbar_s + sum_i w_i (h_is - lam * m_is) / sum_i w_i
            = hw_s + lam * (mbar_s - mw_s),                                                          (Eq. 1)

where hw_s and mw_s are the weighted means of the human and the metric scores over the annotated segments (the
weighted sum divided by the sum of the weights), mbar_s is the mean of the metric over all N segments, and lam is
the weighted least-squares slope of the human on the metric differences between two systems, pooled over all
pairs (`slope`). The estimate of the difference between systems a and b is theta_a - theta_b.

Nothing here is new. Eq. 1 is prediction-powered inference in the form that Datta and Polson (2026, arXiv v2,
Sec. 2.2) give for unequal probabilities: the weighted sums are divided by the sum of the weights (the Hájek form,
the weighted sample mean of Särndal et al., 1992, Sec. 5.7). Zrnic and Candès (2024, Eq. 1) divide by N and keep
the model fixed; their estimate is then exactly unbiased. Here the model is the metric rescaled by lam, fitted on
the sample as in PPI++ (Angelopoulos et al., 2026) and Gao et al. (2026); with the fitted slope, and with the
division by the sum of the weights, which adds a bias of order 1/n (Datta and Polson, Sec. 2.3), the estimate is
unbiased only approximately. With equal
probabilities the weighted means are the plain means of the sample (Datta and Polson, Eq. 2.5), as in the
estimator of Gao et al.; with their unlabelled set taken to be the rest of the test set, and their slope written
for the metric mean over all segments, `estimate` with per_pair=True is their estimator (tests/test_estimator.py).
For a fixed test set the variance for the pair (a, b) is approximately (Särndal et al., 1992, Result 5.7.1, for
independent sampling)

    V_ab = 1/N^2 * sum_i (1/pi_i - 1) * (r_ia - r_ib)^2,                                             (Eq. 2)

with r the residuals of the fit on all N segments (`residuals`), so that the residuals of a pair are measured
from their mean: a part that is the same on every segment is recovered exactly, because the weighted mean of a
constant is that constant (Särndal et al., Example 5.7.1), as in the variance of Sawade et al. (2012, Lemma 3). `estimate` returns the
estimate of V_ab from the annotated segments, Eq. 2.13 of Datta and Polson, which the paper uses for the intervals.
Summed over all pairs,

    sum_ab V_ab = 1/N^2 * sum_i (1/pi_i - 1) * R_i,     R_i = sum_ab (r_ia - r_ib)^2 = S * sum_s r_is^2,

and R_i is what the paper calls the metric error of segment i (`metric_error`). Divided by N with lam fixed, the
residuals in Eq. 2 would not be measured from their mean (`metric_error` with centred=False).
"""
import numpy as np


def pairs(S: int):
    """Index arrays (a, b) of all S(S-1)/2 system pairs with a < b."""
    return np.triu_indices(S, k=1)


def centre(x: np.ndarray, w: np.ndarray = None) -> np.ndarray:
    """Remove from an (n, S) table the mean of each system (weighted by w over the segments) and then the mean of
    each segment over the systems. What is left is how a system deviates on a segment from what the system and
    the segment would lead one to expect; only this part matters when two systems are compared."""
    w = np.ones(len(x)) if w is None else w
    x = x - (w[:, None] * x).sum(0) / w.sum()
    return x - x.mean(1, keepdims=True)


def slope(h: np.ndarray, m: np.ndarray, w: np.ndarray = None) -> float:
    """Least-squares slope lam of the centred human scores on the centred metric scores (weights w per segment).
    It is the same number as the least-squares slope of the human differences between two systems on their metric
    differences, pooled over all pairs, each pair measured from its mean. With w = 1/pi on a sample it estimates
    the least-squares slope on all N segments. That slope makes the summed variance of all pair estimates (Eq. 2)
    smallest under uniform sampling; with unequal probabilities Eq. 2 weights segment i by 1/pi_i - 1, so it is
    close to the smallest-variance slope, not equal to it."""
    w = np.ones(len(h)) if w is None else w
    hc, mc = centre(h, w), centre(m, w)
    return float((w[:, None] * hc * mc).sum() / (w[:, None] * mc * mc).sum())


def pair_slopes(h: np.ndarray, m: np.ndarray, w: np.ndarray = None) -> np.ndarray:
    """(K,) one least-squares slope per pair of systems, in the order of `pairs`: the human difference on the
    metric difference, each measured from its mean (weights w per segment). With a uniform sample these are the
    slopes of Gao et al. (2026, Theorem 2), covariance and variance both on the annotated segments, written for the
    metric mean over all segments (their factor 1 + L/U then drops out). Their Algorithm 3 takes the variance over
    all segments instead; in the replay of uniform PPI++ on en-de that changes the mean squared error by at most
    0.5%, against 0.2% here. The paper uses these slopes only to check what one slope for all pairs costs."""
    w = np.ones(len(h)) if w is None else w
    a, b = pairs(h.shape[1])
    d, g = h[:, a] - h[:, b], m[:, a] - m[:, b]
    d = d - (w[:, None] * d).sum(0) / w.sum()
    g = g - (w[:, None] * g).sum(0) / w.sum()
    return (w[:, None] * d * g).sum(0) / (w[:, None] * g * g).sum(0)


def residuals(h: np.ndarray, m: np.ndarray = None):
    """(r, lam) on all N segments: r[i, s] = centred human score minus lam times centred metric score, the part
    of the human score that the rescaled metric does not explain. Without a metric (m=None), lam = 0."""
    if m is None:
        return centre(h), 0.0
    lam = slope(h, m)
    return centre(h) - lam * centre(m), lam


def metric_error(h: np.ndarray, m: np.ndarray = None, centred: bool = True, per_pair: bool = False) -> np.ndarray:
    """(N,) R_i = S * sum_s r_is^2: the squared error of the rescaled metric about the differences between the
    systems on segment i, summed over all pairs. Without a metric (m=None) it is the same sum for the human
    scores alone, which is what human-only evaluation has to average out.

    Two variants for the checks of the estimate: per_pair=True for one slope per pair (paper, Table 10) and
    centred=False for the division by N (paper, Section 3). per_pair=True rescales the metric with one
    slope per pair (`pair_slopes`) and sums the squared residuals of the pairs. centred=False does not measure the
    residuals from their mean over the test set: R_i = sum_ab e_iab^2, the metric error of an estimate that divides
    by N with the slope fixed (Zrnic and Candès, 2024, Eq. 1)."""
    if per_pair or not centred:
        a, b = pairs(h.shape[1])
        e = h[:, a] - h[:, b]
        if m is not None:
            e = e - (pair_slopes(h, m) if per_pair else slope(h, m)) * (m[:, a] - m[:, b])
        return ((e - e.mean(0) if centred else e) ** 2).sum(1)
    r, _ = residuals(h, m)
    return h.shape[1] * (r ** 2).sum(1)


def estimate(h: np.ndarray, m: np.ndarray, pi: np.ndarray, m_bar: np.ndarray, use_metric: bool = True,
             per_pair: bool = False):
    """Weighted PPI++ from the annotated segments only (Eq. 1).

        h, m     (n, S) human and metric scores of the n annotated segments
        pi       (n,) the probabilities with which these segments were drawn
        m_bar    (S,) mean metric score of each system over all N segments of the campaign

    Returns (diff, var, lam): the estimated difference of every pair (a, b) in the order of `pairs`, the estimate
    of its variance (Eq. 2 with the residuals of the annotated segments, each counted 1/pi_i times, measured from
    their weighted mean and divided by the squared sum of the weights: Datta and Polson, 2026, Eq. 2.13), and the
    slope. With use_metric=False the slope is zero and the estimate is the weighted mean of the human scores.
    With per_pair=True every pair gets its own slope (`pair_slopes`), as in Gao et al. (2026, Eq. 4 with the slope
    of their Theorem 2), and lam is the (K,) array of these slopes.
    """
    assert len(h) >= 2 and (pi > 0).all(), "at least two annotated segments with positive probabilities"
    w = 1.0 / pi
    a, b = pairs(h.shape[1])
    h_w = (w[:, None] * h).sum(0) / w.sum()
    m_w = (w[:, None] * m).sum(0) / w.sum()
    if per_pair:
        lam = pair_slopes(h, m, w) if use_metric else np.zeros(len(a))
        d_w, g_w = h_w[a] - h_w[b], m_w[a] - m_w[b]
        diff = d_w + lam * ((m_bar[a] - m_bar[b]) - g_w)
        e = (h[:, a] - h[:, b] - d_w) - lam * (m[:, a] - m[:, b] - g_w)
    else:
        lam = slope(h, m, w) if use_metric else 0.0
        theta = h_w + lam * (m_bar - m_w)
        r = (h - h_w) - lam * (m - m_w)
        diff, e = theta[a] - theta[b], r[:, a] - r[:, b]
    var = (((1 - pi) * w ** 2)[:, None] * e ** 2).sum(0) / w.sum() ** 2
    return diff, var, lam


def document_metric_error(h: np.ndarray, m: np.ndarray, doc: np.ndarray):
    """Document-level metric error R_d for single-stage cluster sampling of whole documents (Sarndal et al., 1992,
    Sec. 4.2 and Result 5.7.1; paper, Section 6).

    With r_is the segment residual on all N segments (`residuals`), the residual of document d is the sum
    E_ds = sum_{i in d} r_is, and its metric error is R_d = S * sum_s E_ds^2 = sum_{a<b} (E_da - E_db)^2.
    For independent document sampling with probabilities pi_d, the approximate summed variance over all pairs is
    (1 / N^2) * sum_d (1 / pi_d - 1) * R_d.

    Returns (docs, R_doc, counts): sorted unique document identifiers, (D,) metric error per document, and (D,)
    number of segments in each document.
    """
    r, _ = residuals(h, m)
    docs, inv = np.unique(doc, return_inverse=True)
    D, S = len(docs), h.shape[1]
    E = np.zeros((D, S))
    np.add.at(E, inv, r)
    counts = np.bincount(inv, minlength=D).astype(float)
    return docs, S * (E ** 2).sum(1), counts


def document_estimate(h: np.ndarray, m: np.ndarray, doc: np.ndarray, pi_doc: np.ndarray, m_bar: np.ndarray,
                      use_metric: bool = True):
    """Weighted PPI++ from annotated documents (cluster ratio estimator; Sarndal et al., 1992, Sec. 4.2, 5.7).

        h, m     (n_seg, S) human and metric scores of all segments in the annotated documents
        doc      (n_seg,) document identifier of each annotated segment
        pi_doc   (n_seg,) inclusion probability of each segment's document
        m_bar    (S,) mean metric score of each system over all N segments

    Returns (diff, var, lam), where `var` sums residuals within each annotated document before squaring,
    matching Datta and Polson (2026, Eq. 2.13) at the document level.
    """
    assert len(h) >= 2 and (pi_doc > 0).all(), "at least two segments with positive document probabilities"
    w = 1.0 / pi_doc
    a, b = pairs(h.shape[1])
    h_w = (w[:, None] * h).sum(0) / w.sum()
    m_w = (w[:, None] * m).sum(0) / w.sum()
    lam = slope(h, m, w) if use_metric else 0.0
    theta = h_w + lam * (m_bar - m_w)
    r = (h - h_w) - lam * (m - m_w)
    docs, inv = np.unique(doc, return_inverse=True)
    D = len(docs)
    E = np.zeros((D, h.shape[1]))
    np.add.at(E, inv, r)
    p_d = np.empty(D)
    p_d[inv] = pi_doc
    e_doc = E[:, a] - E[:, b]
    var = (((1 - p_d) / p_d ** 2)[:, None] * e_doc ** 2).sum(0) / w.sum() ** 2
    return theta[a] - theta[b], var, lam
