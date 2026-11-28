"""Binary labels of texts from a language model and a human reader: how well the two agree, whether a label is
more frequent in one group of texts than in another at equal length, and the rate of a label in a group estimated
from the model's labels of all texts and the reader's labels of a random part of them (appendix Table 12;
notebook 05; docs/llm_check.md).

    agreement             percent agreement and Scott's pi between two readers, with bootstrap intervals
    bins                  the length bin of each text
    at_equal_length       the difference of a label's rate between two groups of texts, with a permutation test
                          that keeps the length of the texts fixed
    ppi_rate              the prediction-powered rate of a label in one group of texts, and its variance
    ppi_difference        the difference of two such rates, with a normal interval
    meets_rule            the rule of docs/llm_check.md that decides whether a label is named

The labels are 0/1 answers to one question about each text (for example, "does it contain an idiom?").
"""
import numpy as np
from scipy.stats import hypergeom, norm


def agreement(a, b, reps: int = 2000, seed: int = 0) -> dict:
    """How well two readers agree on a binary label, given as two 0/1 vectors a and b over the same n texts.

        p_o = (1/n) sum_i [a_i = b_i]                        observed agreement
        q   = (sum_i a_i + sum_i b_i) / (2 n)                 share of positive labels, pooled over both readers
        p_e = q^2 + (1 - q)^2                                 agreement expected by chance from the pooled share
        pi  = (p_o - p_e) / (1 - p_e)                         Scott's pi (Scott, 1955)

    pi is 1 if the readers agree on every text, about 0 if their labels are independent, and undefined (nan) if
    both readers give the same label to every text (p_e = 1). The 95% intervals are the 2.5th and 97.5th
    percentiles over `reps` bootstrap resamples of the texts (n texts drawn with replacement, one draw of
    reps x n indices with `seed`); resamples in which pi is undefined are left out of its interval.

        n                     number of texts
        positive a, positive b   how many texts each reader labelled 1
        agreement             p_o, with "agreement lo" and "agreement hi"
        pi                    Scott's pi, with "pi lo" and "pi hi"
    """
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0, "two label vectors of the same length"
    assert np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all(), "labels must be 0 or 1"

    def both(x, y):
        p_o = (x == y).mean(-1)
        q = (x.mean(-1) + y.mean(-1)) / 2
        p_e = q ** 2 + (1 - q) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            pi = np.where(p_e < 1, (p_o - p_e) / (1 - p_e), np.nan)
        return p_o, pi

    p_o, pi = both(a, b)
    idx = np.random.default_rng(seed).integers(0, len(a), (reps, len(a)))
    boot_o, boot_pi = both(a[idx], b[idx])
    boot_pi = boot_pi[np.isfinite(boot_pi)]
    lo_pi, hi_pi = np.percentile(boot_pi, [2.5, 97.5]) if len(boot_pi) else (np.nan, np.nan)
    lo_o, hi_o = np.percentile(boot_o, [2.5, 97.5])
    return {"n": len(a), "positive a": int(a.sum()), "positive b": int(b.sum()),
            "agreement": float(p_o), "agreement lo": float(lo_o), "agreement hi": float(hi_o),
            "pi": float(pi), "pi lo": float(lo_pi), "pi hi": float(hi_pi)}


def bins(length, width: int) -> np.ndarray:
    """The length bin of each text: bin k holds the texts with (k - 1) * width < length <= k * width, so with a
    width of 5 words bin 1 holds texts of 1 to 5 words, bin 2 texts of 6 to 10 words, and so on."""
    return np.ceil(np.asarray(length, dtype=float) / width).astype(int)


def at_equal_length(y, group, length, width: int, n_perm: int = 20_000, seed: int = 0) -> dict:
    """Is the label y (0/1 per text) more frequent in group A (group True) than in group B (group False) among
    texts of the same length?

    The texts are put in length bins (`bins`); only the bins that hold texts of both groups are used. In such a
    bin b there are n_Ab texts of group A, n_Bb of group B and n_b = n_Ab + n_Bb in all, and V_b of them have
    y = 1. The statistic is the difference of the label's rates over the texts used,

        T = rate_A - rate_B = x_A / n_A - (V - x_A) / n_B,

    where x_A is the number of texts of group A with y = 1, n_A = sum_b n_Ab, n_B = sum_b n_Bb and V = sum_b V_b.
    Under the null hypothesis that, within a bin, the label does not depend on the group, the group labels can be
    permuted within each bin. The permutations keep every n_Ab, n_Bb and V_b, so T changes only through x_A, whose
    mean over the permutations is E[x_A] = sum_b n_Ab V_b / n_b. If the groups differ in length within the bins
    that they share, E[T] is not zero: part of the difference is due to length alone. The test therefore asks how
    far T is from E[T]. The two-sided p is the share of `n_perm` random within-bin permutations whose T is at
    least as far from E[T] as the observed one, counting the observed one:

        p = (1 + #{permutations with |T* - E[T]| >= |T - E[T]|}) / (n_perm + 1).

    Under the permutations the x_Ab of the bins are independent and hypergeometric (n_Ab draws from n_b texts of
    which V_b have y = 1), so the exact p is the same share under the distribution of x_A = sum_b x_Ab, the
    convolution of the hypergeometric distributions of the bins ("p exact"; p estimates it).

    x_A - E[x_A] = sum_b (x_Ab - n_Ab V_b / n_b) is the statistic of the Mantel-Haenszel test (Mantel and
    Haenszel, 1959), and T - E[T] = (1/n_A + 1/n_B) (x_A - E[x_A]). Divided by the sum of the weights below, it is
    the difference of the rates within the bins,

        within = sum_b w_b (rate_Ab - rate_Bb) / sum_b w_b,      w_b = n_Ab n_Bb / n_b,

    which is zero if the rates of the two groups are equal in every bin. Its sign is the direction of the
    difference at equal length.

        rate a, rate b    the label's rate in each group, over the texts in the bins that hold both groups
        n a, n b          the number of texts of each group in those bins
        within            the within-bin difference of the rates (rate of A minus rate of B)
        p                 the two-sided p of the permutation test
        p exact           the same p from the exact distribution of x_A
    """
    y, group = np.asarray(y, dtype=int), np.asarray(group, dtype=bool)
    assert np.isin(y, (0, 1)).all(), "labels must be 0 or 1"
    b = bins(length, width)
    shared = [k for k in np.unique(b) if group[b == k].any() and (~group[b == k]).any()]
    if not shared:
        return {"rate a": np.nan, "rate b": np.nan, "n a": 0, "n b": 0, "within": np.nan, "p": np.nan,
                "p exact": np.nan}
    rng = np.random.default_rng(seed)
    x_obs, x_mean, x_perm, x_dist = 0, 0.0, np.zeros(n_perm), np.array([1.0])
    n_a = n_b = V = 0
    weights, differences = [], []
    for k in shared:
        yk, gk = y[b == k], group[b == k]
        nk, nak, vk = len(yk), int(gk.sum()), int(yk.sum())
        x_obs += int(yk[gk].sum())
        x_mean += nak * vk / nk
        # a random permutation of the group labels within the bin: the first nak texts of a random order are A
        order = np.argsort(rng.random((n_perm, nk)), axis=1)
        x_perm += yk[order[:, :nak]].sum(1)
        x_dist = np.convolve(x_dist, hypergeom(nk, vk, nak).pmf(np.arange(nak + 1)))
        n_a, n_b, V = n_a + nak, n_b + nk - nak, V + vk
        weights.append(nak * (nk - nak) / nk)
        differences.append(yk[gk].mean() - yk[~gk].mean())
    far = np.abs(x_obs - x_mean) - 1e-9
    p = (1 + np.sum(np.abs(x_perm - x_mean) >= far)) / (n_perm + 1)
    p_exact = x_dist[np.abs(np.arange(len(x_dist)) - x_mean) >= far].sum()
    return {"rate a": x_obs / n_a, "rate b": (V - x_obs) / n_b, "n a": n_a, "n b": n_b,
            "within": float(np.dot(weights, differences) / np.sum(weights)), "p": float(p),
            "p exact": float(min(p_exact, 1.0))}


def ppi_rate(model, model_labelled, human) -> dict:
    """The rate of a label in a group of N texts, from the model's labels f of all N texts and the reader's labels
    Y of n of them, drawn at random: prediction-powered inference for a mean (Angelopoulos et al., 2023,
    Algorithm 1),

        rate     = (1/N) sum_{i<=N} f_i  +  (1/n) sum_{j<=n} (Y_j - f_j)
        variance = s_f^2 / N  +  s_d^2 / n,

    with s_f^2 = (1/N) sum_i (f_i - mean f)^2 the variance of the model's labels over the N texts and s_d^2 =
    (1/n) sum_j (d_j - mean d)^2 that of the differences d_j = Y_j - f_j over the n labelled texts (as in the
    algorithm, divided by N and n). The second term corrects the model's rate by its mean error on the labelled
    texts. `model` holds f for all N texts (the labelled ones included); `model_labelled` and `human` hold f and
    Y for the n labelled texts, in the same order.

        rate, variance    the estimate and its variance
        model rate        (1/N) sum_i f_i
        human rate        (1/n) sum_j Y_j, the reader's rate on the labelled texts
        N, n              the number of texts and of labelled texts
    """
    f, f_n, Y = (np.asarray(x, dtype=float) for x in (model, model_labelled, human))
    assert f_n.shape == Y.shape and len(Y) > 0 and len(f) >= len(Y), "the labelled texts are part of all texts"
    assert all(np.isin(x, (0, 1)).all() for x in (f, f_n, Y)), "labels must be 0 or 1"
    d = Y - f_n
    return {"rate": float(f.mean() + d.mean()), "variance": float(f.var() / len(f) + d.var() / len(d)),
            "model rate": float(f.mean()), "human rate": float(Y.mean()), "N": len(f), "n": len(Y)}


def ppi_difference(first: dict, second: dict, level: float = 0.95) -> dict:
    """The difference of two prediction-powered rates (`ppi_rate`) of independent groups of texts, with a normal
    interval:

        difference = rate_1 - rate_2,     se = sqrt(variance_1 + variance_2),
        interval   = difference -/+ z se,  z = Phi^{-1}((1 + level) / 2)   (1.96 for 95%).

        difference, se, lo, hi
    """
    difference = first["rate"] - second["rate"]
    se = float(np.sqrt(first["variance"] + second["variance"]))
    z = norm.ppf((1 + level) / 2)
    return {"difference": float(difference), "se": se, "lo": float(difference - z * se),
            "hi": float(difference + z * se)}


def meets_rule(model_test: dict, human_estimate: dict, alpha: float = 0.05) -> bool:
    """The rule of docs/llm_check.md, fixed before the reader labelled the texts. A label is named as a property
    of what the predictor picks only if

        (a) the model's labels differ between the two tenths at equal length: p < alpha in the permutation test
            of `at_equal_length` (model_test, on all texts of the check);
        (b) the interval of the prediction-powered difference between the tenths excludes zero (human_estimate,
            from `ppi_difference`): lo > 0 or hi < 0;
        (c) both differences have the same sign: sign(within) of (a) = sign(difference) of (b), and neither is 0.
    """
    a = model_test["p"] < alpha
    b = human_estimate["lo"] > 0 or human_estimate["hi"] < 0
    c = np.sign(model_test["within"]) == np.sign(human_estimate["difference"]) != 0
    return bool(a and b and c)
