"""Replaying a fully annotated campaign at a fixed budget (paper, Sections 4 and 5).

Every strategy is judged against the result of full annotation: the difference of the mean human scores of two
systems over all N segments, for every pair of systems.

    simulate        sampling strategies: draw the annotated segments many times, estimate, compare
    selection       the alternative without weights: annotate the segments with the highest utility, average them
    resamples       whole documents drawn with replacement, the basis of every bootstrap interval
    bootstrap       interval for the savings of sampling rules
    decomposition   what a saving is made of: the correction by the metric, the unequal sampling, or both
    strategies      the table of all eight strategies for one language pair
"""
import numpy as np
import pandas as pd

from ppi_mt.data import Campaign
from ppi_mt.estimator import document_estimate, document_metric_error, estimate, metric_error, pairs
from ppi_mt.sampling import needed, probabilities, saving


def simulate(h: np.ndarray, m: np.ndarray, pi: np.ndarray, reps: int = 2000, seed: int = 0,
             use_metric: bool = True, per_pair: bool = False) -> dict:
    """Replay a campaign `reps` times: annotate segment i with probability pi_i, estimate every system difference
    from the annotated segments (`estimator.estimate`), and compare with the difference under full annotation.
    With per_pair=True every pair of systems gets its own slope, as Gao et al. (2026) fit it.

        rmse        root mean squared error of the estimates, over all pairs and replays, in MQM points
        bias        root mean square, over the pairs, of the mean error of a pair's estimate across the replays.
                    An unbiased estimate still gives about rmse / sqrt(reps) here, because the number of
                    replays is finite
        agree       share of estimated differences with the sign of the full-annotation difference
        coverage    share of the 95% intervals (estimate +- 1.96 standard errors) that contain the
                    full-annotation difference, over all pairs and replays
        var_ratio   mean squared error over all pairs and replays divided by the mean over the pairs of the
                    variance formula (Eq. 2)
        n           mean number of annotated segments
    """
    rng = np.random.default_rng(seed)
    N, S = h.shape
    a, b = pairs(S)
    truth = h.mean(0)[a] - h.mean(0)[b]
    m_bar = m.mean(0)
    R = metric_error(h, m if use_metric else None, per_pair=per_pair)
    formula = ((1 / pi - 1) * R).sum() / (N ** 2 * len(a))          # Eq. 2, mean over the pairs
    sq_err, err = np.zeros(len(a)), np.zeros(len(a))
    covered = agree = n = 0.0
    for _ in range(reps):
        s = rng.random(N) < pi
        diff, var, _ = estimate(h[s], m[s], pi[s], m_bar, use_metric, per_pair)
        sq_err += (diff - truth) ** 2
        err += diff - truth
        covered += (np.abs(diff - truth) <= 1.96 * np.sqrt(var)).mean()
        agree += (np.sign(diff) == np.sign(truth)).mean()
        n += s.sum()
    return {"rmse": float(np.sqrt(sq_err.mean() / reps)), "bias": float(np.sqrt(((err / reps) ** 2).mean())),
            "agree": agree / reps, "coverage": covered / reps,
            "var_ratio": sq_err.mean() / reps / formula if formula > 0 else np.nan, "n": n / reps}


def simulate_documents(h: np.ndarray, m: np.ndarray, doc: np.ndarray, pi_doc: np.ndarray,
                       reps: int = 2000, seed: int = 0, use_metric: bool = True) -> dict:
    """Replay whole-document sampling `reps` times: document d (in sorted unique `doc` order) is annotated in
    full with probability `pi_doc[d]`, and differences are estimated by `estimator.document_estimate`."""
    rng = np.random.default_rng(seed)
    N, S = h.shape
    a, b = pairs(S)
    truth = h.mean(0)[a] - h.mean(0)[b]
    m_bar = m.mean(0)
    docs, inv = np.unique(doc, return_inverse=True)
    D = len(docs)
    assert len(pi_doc) == D
    _, R_doc, _ = document_metric_error(h, m if use_metric else None, doc)
    formula = ((1 / pi_doc - 1) * R_doc).sum() / (N ** 2 * len(a))
    sq_err, err = np.zeros(len(a)), np.zeros(len(a))
    covered = agree = n_docs = n_segs = 0.0
    used = 0
    for _ in range(reps):
        sel_d = rng.random(D) < pi_doc
        if sel_d.sum() < 2:
            continue
        sel_seg = sel_d[inv]
        if sel_seg.sum() < 2:
            continue
        diff, var, _ = document_estimate(h[sel_seg], m[sel_seg], doc[sel_seg], pi_doc[inv[sel_seg]], m_bar, use_metric)
        sq_err += (diff - truth) ** 2
        err += diff - truth
        covered += (np.abs(diff - truth) <= 1.96 * np.sqrt(var)).mean()
        agree += (np.sign(diff) == np.sign(truth)).mean()
        n_docs += sel_d.sum()
        n_segs += sel_seg.sum()
        used += 1
    return {"rmse": float(np.sqrt(sq_err.mean() / used)), "bias": float(np.sqrt(((err / used) ** 2).mean())),
            "agree": agree / used, "coverage": covered / used,
            "var_ratio": sq_err.mean() / used / formula if formula > 0 else np.nan,
            "n_docs": n_docs / used, "n_segs": n_segs / used}


def bootstrap_documents(h: np.ndarray, m: np.ndarray, doc: np.ndarray, rules_doc: dict, b: float,
                        reps: int = 1000, seed: int = 0, cost_doc: np.ndarray = None, draws: bool = False):
    """Savings of document-level sampling rules against uniform document PPI++ at budget share `b`, with 95%
    percentile intervals from resampling whole documents with replacement.

    rules_doc: {name: (u_doc, tau)} aligned with sorted unique `doc`. In each resample, the slope and
    document-level metric errors R_d are computed afresh on the resampled documents.
    """
    docs, inv = np.unique(doc, return_inverse=True)
    D = len(docs)
    members = [np.flatnonzero(inv == d) for d in range(D)]
    rng = np.random.default_rng(seed)

    def eval_docs(doc_ids):
        idx = np.concatenate([members[d] for d in doc_ids])
        # Assign fresh unique cluster ids so repeated documents stay distinct units in the resample
        rep_doc = np.concatenate([np.full(len(members[d]), k) for k, d in enumerate(doc_ids)])
        _, R_d, _ = document_metric_error(h[idx], m[idx], rep_doc)
        c = None if cost_doc is None else cost_doc[doc_ids]
        return [saving(u[doc_ids], R_d, b, tau, c) for u, tau in rules_doc.values()]

    point = eval_docs(np.arange(D))
    resampled = np.array([eval_docs(rng.integers(D, size=D)) for _ in range(reps)])
    lo, hi = np.percentile(resampled, [2.5, 97.5], axis=0)
    table = pd.DataFrame({"saving": point, "lo": lo, "hi": hi}, index=list(rules_doc))
    return (table, pd.DataFrame(resampled, columns=list(rules_doc))) if draws else table


def selection(h: np.ndarray, utility: np.ndarray, b: float) -> dict:
    """Selecting instead of sampling: the b * N segments with the highest utility are annotated and their human
    scores averaged without weights (Zouhar et al., 2025; the WMT25 campaign). Nothing is random, so the error
    is a bias.

        rmse        root mean squared difference between the selected and the full-annotation differences
        inflation   least-squares slope of the selected on the full-annotation differences: 1.3 means that
                    the differences between systems come out 30% too large
        agree       share of pairs whose difference has the same sign as under full annotation
        coverage    share of pairs whose usual 95% interval of a mean (difference +- 1.96 standard errors, with
                    the finite population correction) contains the full-annotation difference
        selected, full   the two sets of differences, for plotting
    """
    N, S = h.shape
    a, bb = pairs(S)
    n = int(round(b * N))
    top = np.argsort(-utility, kind="stable")[:n]
    d = h[top][:, a] - h[top][:, bb]
    selected, full = d.mean(0), h.mean(0)[a] - h.mean(0)[bb]
    se = d.std(0, ddof=1) / np.sqrt(n) * np.sqrt(1 - n / N)
    return {"rmse": float(np.sqrt(((selected - full) ** 2).mean())),
            "inflation": float((selected * full).sum() / (full ** 2).sum()),
            "agree": float((np.sign(selected) == np.sign(full)).mean()),
            "coverage": float((np.abs(selected - full) <= 1.96 * se).mean()),
            "selected": selected, "full": full}


def resamples(doc: np.ndarray, reps: int = 1000, seed: int = 0):
    """`reps` bootstrap resamples of a campaign, each as the positions of its segments: whole documents are drawn
    with replacement, as many as the campaign has, because the segments of a document are not independent."""
    rng = np.random.default_rng(seed)
    docs = np.unique(doc)
    members = [np.flatnonzero(doc == d) for d in docs]
    for _ in range(reps):
        yield np.concatenate([members[j] for j in rng.integers(len(docs), size=len(docs))])


def bootstrap(h: np.ndarray, m: np.ndarray, doc: np.ndarray, rules: dict, b: float, reps: int = 1000,
              seed: int = 0, cost: np.ndarray = None, draws: bool = False):
    """Savings of several sampling rules with 95% percentile intervals from resampling documents.

    rules: {name: (u, tau)} with u the (N,) scores of the rule and tau its uniform share. Documents are drawn
    with replacement; in each resample the slope and the metric error are computed afresh and every rule's
    saving with them. Columns: saving (on the campaign itself), lo, hi. With `cost` (N,), savings are in cost.
    With draws=True the (reps, rules) table of resampled savings is returned as well, to compare two rules.
    """
    def savings(idx):
        R = metric_error(h[idx], m[idx])
        c = None if cost is None else cost[idx]
        return [saving(u[idx], R, b, tau, c) for u, tau in rules.values()]

    point = savings(np.arange(len(h)))
    resampled = np.array([savings(idx) for idx in resamples(doc, reps, seed)])
    lo, hi = np.percentile(resampled, [2.5, 97.5], axis=0)
    table = pd.DataFrame({"saving": point, "lo": lo, "hi": hi}, index=list(rules))
    return (table, pd.DataFrame(resampled, columns=list(rules))) if draws else table


def decomposition(h: np.ndarray, m: np.ndarray, u: np.ndarray, b: float, tau: float = 0.0,
                  ablations: dict = None) -> pd.DataFrame:
    """What a saving is made of: the correction of the estimate by the metric, the unequal sampling, or both.

    The reference is a uniform sample of n = b * N segments whose human scores are averaged. Each further row
    is another design, with the number of segments at which it reaches the same summed variance
    (`sampling.needed`) and the share of the n segments that it saves:

        correction only   uniform sample; the metric corrects the estimate (PPI++)
        sampling only     segments drawn by the rule with score u; weighted mean of the human scores
        both              segments drawn by the rule; the metric corrects the estimate (Eq. 1)

    Without the correction, what the sample has to average out is the human scores themselves
    (`estimator.metric_error` without a metric). "Sampling only" keeps the rule as it is, including the signals
    that it takes from the metric, and removes the metric from the estimate only. The comparison is therefore
    between two uses of the metric, and the names say which one a design has.

    ablations: {name: (N,) scores} of other rules, for example a predictor without the signals that come from the
    metric. Each adds a row "sampling only, <name>": segments drawn by that rule, weighted mean of the human
    scores. With a rule that uses no metric at all, such a row is a design without any metric, and its distance
    to "sampling only" is what the metric adds as a sampling signal.
    """
    N = len(h)
    R, R_human = metric_error(h, m), metric_error(h)
    target = (1 / b - 1) * R_human.sum()
    rows = {"human scores only": b * N,
            "correction only": needed(np.ones(N), R, target),
            "sampling only": needed(u, R_human, target, tau),
            "both": needed(u, R, target, tau)}
    for name, other in (ablations or {}).items():
        rows[f"sampling only, {name}"] = needed(other, R_human, target, tau)
    out = pd.DataFrame({"segments": rows})
    out["saving"] = 1 - out["segments"] / (b * N)
    return out


def strategies(c: Campaign, signals: pd.DataFrame, rules: dict, budgets=(0.25, 0.5), reps: int = 2000,
               boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """The eight strategies of the paper (Tables 2 and 4) for one language pair, one row per strategy and budget.

    signals: the label-free signals of the pair (`signals.cached`). rules: {name: (u, tau)} for the sampling
    rules, e.g. "diversity", "MetricVar", "generic", "detectors". Columns: rmse, inflation (selection only),
    agree, coverage, and for sampling rules the saving against uniform PPI++ with its bootstrap interval. The
    saving of the human-only mean is negative: it needs more annotations than PPI++ for the same precision.
    """
    h, m = c.h, c.m
    N = len(h)
    R, R_human = metric_error(h, m), metric_error(h)
    rows = []
    for b in budgets:
        uniform = np.full(N, b)
        # human-only needs the budget share b' with (1/b' - 1) sum(R_human) = (1/b - 1) sum(R)
        b_human = 1 / (1 + (1 / b - 1) * R.sum() / R_human.sum())
        rows.append({"strategy": "uniform sample, human scores only", "budget": b,
                     **simulate(h, m, uniform, reps, seed, use_metric=False), "saving": 1 - b_human / b})
        rows.append({"strategy": "uniform sample, PPI++", "budget": b, **simulate(h, m, uniform, reps, seed),
                     "saving": 0.0})
        for name, utility in [("diversity", signals["diversity"]), ("MetricVar", signals["spread"])]:
            sel = selection(h, utility.to_numpy(), b)
            rows.append({"strategy": f"select by {name}", "budget": b,
                         **{k: sel[k] for k in ("rmse", "inflation", "agree", "coverage")}})
        boots = bootstrap(h, m, c.doc, rules, b, boot, seed)
        for name, (u, tau) in rules.items():
            rows.append({"strategy": f"sample by {name}", "budget": b,
                         **simulate(h, m, probabilities(u, b * N, tau), reps, seed),
                         "saving": boots.loc[name, "saving"], "lo": boots.loc[name, "lo"],
                         "hi": boots.loc[name, "hi"]})
    return pd.DataFrame(rows).set_index(["budget", "strategy"])
