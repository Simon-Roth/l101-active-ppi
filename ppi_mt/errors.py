"""What the metric registers of each MQM error type, and how well detectors find the types (paper, Section 6).

`registered` asks, for one kind of error at a time: MQM takes off a fixed number of points for it; by how much
does the metric lower its score? The comparison is made inside a source segment, between a translation with
exactly one marked error and the error-free translations of the same source, so that the difficulty of the
segment cancels. The metric's drop is put on the MQM scale with the slope lam of the whole test set, which the
slope of the estimator (Eq. 1) estimates, because that is the scale on which prediction-powered inference uses
the metric: what the rescaled metric does not register of a penalty is left for the human annotations to
correct.

lam is fitted to all translations at once. The share registered, averaged over all errors, is therefore tied to
the overall fit; what the table shows is which error types lie above and which below that average.

How small is small? `compare` puts a second predictor of the human scores through the same analysis, for example
the MQM scores that another rater gave to the same translations, and sets it beside the metric. `severity_ratio`
puts the reaction to major and to minor errors into one number.

The other functions describe an error type by the translations that have a major error of it: how much of the
metric's error they carry (`shares`), how well a label-free detector separates them from all other translations
(`detectability`), how many of the translations that a detector flags have the error (`precision`), and what
knowledge of them would add to a sampling rule (`worth_scores`, `worth`). `confirmed` asks how often another
annotation of the same translations marks a major error where the target annotation does.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ppi_mt import predictor, sampling
from ppi_mt.data import Campaign
from ppi_mt.estimator import metric_error, residuals, slope
from ppi_mt.evaluate import resamples
from ppi_mt.signals import normal_scores

TYPES = ["mistranslation", "untranslated", "omission", "addition"]      # accuracy errors, the ones with detectors


def _single(c: Campaign, errors: pd.DataFrame, keep: np.ndarray = None) -> pd.DataFrame:
    """One row per translation with exactly one marked error that has an error-free translation of the same
    source (with a different text) to compare with: its segment i, the severity, type and penalty of the error,
    and the drop, the mean metric score of the error-free translations minus that of the translation. A critical
    error (only en-ru has them) counts as major, as in the official scores (Freitag et al., 2022) and in `major`."""
    errors = errors[errors.penalty > 0]
    count = errors.groupby(["i", "s"]).size()
    rows = []
    for e in errors.itertuples():
        if count[(e.i, e.s)] != 1 or (keep is not None and not keep[e.i, e.s]):
            continue
        free = (c.h[e.i] == 0) & (c.outputs[e.i] != c.outputs[e.i, e.s])
        if free.any():
            severity = "major" if e.severity == "critical" else e.severity
            rows.append((e.i, severity, e.type, e.penalty, c.m[e.i, free].mean() - c.m[e.i, e.s]))
    return pd.DataFrame(rows, columns=["i", "severity", "type", "penalty", "drop"])


def _resampled(c: Campaign, d: pd.DataFrame, codes: np.ndarray, k: int, reps: int, seed: int):
    """Resamples of whole documents (`evaluate.resamples`) for the rows d of `_single`: the (reps,) slopes fitted
    afresh on each resample, and the (reps, k) mean drops of the rows with group code 0..k-1 (rows with code k are
    left out). A row counts as often as its segment is drawn; its drop is a comparison inside its segment, so it
    does not change when the segment is drawn again."""
    seg, drop = d["i"].to_numpy(), d["drop"].to_numpy()
    slopes, means = [], []
    for idx in resamples(c.doc, reps, seed):
        w = np.bincount(idx, minlength=len(c.h))[seg].astype(float)
        total = np.bincount(codes, weights=w * drop, minlength=k + 1)[:k]
        count = np.bincount(codes, weights=w, minlength=k + 1)[:k]
        with np.errstate(divide="ignore", invalid="ignore"):
            means.append(total / count)                      # nan for a group that the resample does not contain
        slopes.append(slope(c.h[idx], c.m[idx]))
    return np.array(slopes), np.array(means)


def registered(c: Campaign, errors: pd.DataFrame, min_n: int = 30, keep: np.ndarray = None, reps: int = 0,
               seed: int = 0, draws: bool = False):
    """One row per (severity, error type) with at least `min_n` usable translations. With `keep`, an (N, S)
    mask, only the translations where it is True are used as translations with an error.

        n           translations with exactly this one error that have an error-free translation of the same
                    source (with a different text) to compare with
        penalty     mean MQM points the error costs
        drop        mean COMET-22 score of the error-free translations minus the score of the translation with
                    the error (a positive drop means that the metric sees the error)
        below       share of these translations that the metric scores below the error-free ones (drop > 0):
                    the direction of the reaction, whatever its size
        registered  lam * drop: the drop on the MQM scale
        share       registered / penalty
        se          standard error of `registered`. With reps > 0 it is the standard deviation over `reps`
                    resamples of whole documents, with the slope fitted afresh in each (`_resampled`), as for every
                    other interval of the paper. With reps = 0 it is lam * sd / sqrt(n), which treats the
                    translations as independent; several translations of one source share their comparison, so
                    this is too small (on en-de by a factor of 1.2 to 2.1).

    With draws=True and reps > 0, also returns the (reps, rows) table of the resampled `registered`, from which
    intervals for comparisons between rows follow (e.g. the ratio of two rows in each resample).
    """
    _, lam = residuals(c.h, c.m)
    d = _single(c, errors, keep)
    out = d.groupby(["severity", "type"]).agg(n=("drop", "size"), penalty=("penalty", "mean"), drop=("drop", "mean"),
                                              sd=("drop", "std"), below=("drop", lambda x: (x > 0).mean()))
    out["registered"] = lam * out["drop"]
    out["share"] = out["registered"] / out["penalty"]
    out["se"] = lam * out.pop("sd") / np.sqrt(out["n"])
    out = out[out.n >= min_n].sort_values(["severity", "n"], ascending=[True, False])
    if not reps:
        return out
    rows = list(out.index)
    code = {key: j for j, key in enumerate(rows)}
    codes = np.array([code.get((sev, typ), len(rows)) for sev, typ in zip(d.severity, d.type)])
    slopes, means = _resampled(c, d, codes, len(rows), reps, seed)
    boot = pd.DataFrame(slopes[:, None] * means, columns=out.index)
    out["se"] = boot.std(ddof=1).to_numpy()
    return (out, boot) if draws else out


def contrast(table: pd.DataFrame, draws: pd.DataFrame, num: tuple, den: tuple, kind: str = "ratio"):
    """(value, lo, hi): the ratio (kind="ratio") or the difference (kind="difference") of the rows `num` and `den`
    of `registered`, with its 95% percentile interval over the resampled values in `draws` (`registered` with
    draws=True); None if either row is missing."""
    if num not in table.index or den not in table.index:
        return None
    a, b = table.loc[num, "registered"], table.loc[den, "registered"]
    value, resampled = (a / b, draws[num] / draws[den]) if kind == "ratio" else (a - b, draws[num] - draws[den])
    lo, hi = np.nanpercentile(resampled, [2.5, 97.5])
    return float(value), float(lo), float(hi)


def severity_ratio(c: Campaign, errors: pd.DataFrame, reps: int = 0, seed: int = 0) -> dict:
    """Major against minor errors, over all error types. For the translations with exactly one major error, and
    for those with exactly one minor error: the mean drop of the metric on the MQM scale (registered) and the
    mean penalty. `ratio metric` says how many times as much the metric lowers its score for a major as for a
    minor error, `ratio MQM` how many times as much the penalties take off. With reps > 0, also the 95%
    percentile interval of `ratio metric` over resamples of whole documents (`ratio metric lo`, `... hi`)."""
    every = registered(c, errors, min_n=1)
    _, lam = residuals(c.h, c.m)
    mean = lambda sev, col: np.average(every.loc[sev, col], weights=every.loc[sev, "n"])
    out = {"major registered": lam * mean("major", "drop"), "major penalty": mean("major", "penalty"),
           "minor registered": lam * mean("minor", "drop"), "minor penalty": mean("minor", "penalty"),
           "ratio metric": mean("major", "drop") / mean("minor", "drop"),
           "ratio MQM": mean("major", "penalty") / mean("minor", "penalty")}
    if reps:
        # the same rows as `every`: translations with one major or one minor error of any category (a category
        # without an error type keeps its own name as its type); critical errors count as major (`_single`)
        d = _single(c, errors)
        codes = np.where((d.severity == "major").to_numpy(), 0, np.where((d.severity == "minor").to_numpy(), 1, 2))
        _, means = _resampled(c, d, codes, 2, reps, seed)
        out["ratio metric lo"], out["ratio metric hi"] = np.percentile(means[:, 0] / means[:, 1], [2.5, 97.5])
    return out


def compare(c: Campaign, errors: pd.DataFrame, other: np.ndarray, classes: list, reps: int = 1000,
            seed: int = 0) -> pd.DataFrame:
    """The metric beside a second predictor of the human scores, `other` (N, S, higher = better), which is put
    through the same analysis: for example the MQM scores that another rater gave to the same translations.

    One row per class in `classes`, e.g. ("major", "mistranslation"), with the MQM points that each of the two
    registers of it (as in `registered`, each with its own slope), and a last row "major / minor" with the
    `ratio metric` of `severity_ratio` for each of the two.

        n               translations of the class that enter (one marked error, an error-free translation
                        of the same source to compare with)
        metric, other   the two values
        gap             metric minus other
        lo, hi          95% percentile interval of the gap from `reps` resamples of whole documents; in every
                        resample both slopes are fitted afresh
    """
    d = _single(c, errors)
    i = d["i"].to_numpy()
    drops = [d["drop"].to_numpy(), _single(replace(c, m=other), errors)["drop"].to_numpy()]
    masks = [((d.severity == sev) & (d.type == typ)).to_numpy() for sev, typ in classes]
    major_, minor_ = (d.severity == "major").to_numpy(), (d.severity == "minor").to_numpy()

    def values(idx):
        """(2, classes + 1) values of the metric and of the other predictor on the segments idx."""
        w = np.bincount(idx, minlength=len(c.h))[i]                 # how often each translation's segment was drawn
        mean = lambda x, mask: (w[mask] * x[mask]).sum() / w[mask].sum()
        slopes = [slope(c.h[idx], c.m[idx]), slope(c.h[idx], other[idx])]
        return np.array([[lam * mean(x, mask) for mask in masks] + [mean(x, major_) / mean(x, minor_)]
                         for lam, x in zip(slopes, drops)])

    point = values(np.arange(len(c.h)))
    gaps = np.array([v[0] - v[1] for v in map(values, resamples(c.doc, reps, seed))])
    lo, hi = np.percentile(gaps, [2.5, 97.5], axis=0)
    index = [" ".join(k) for k in classes] + ["major / minor"]
    return pd.DataFrame({"n": [mask.sum() for mask in masks] + [np.nan], "metric": point[0], "other": point[1],
                         "gap": point[0] - point[1], "lo": lo, "hi": hi}, index=index)


def major(c: Campaign, errors: pd.DataFrame, error_type: str = None) -> np.ndarray:
    """(N, S) True where the translation has a major (or critical) error, of `error_type` if one is given."""
    e = errors[errors.severity.isin(["major", "critical"]) & (errors.penalty > 0)]
    if error_type is not None:
        e = e[e.type == error_type]
    out = np.zeros(c.m.shape, dtype=bool)
    out[e.i.to_numpy(), e.s.to_numpy()] = True
    return out


def confirmed(c: Campaign, errors: pd.DataFrame, others: dict, reps: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Of the translations in which the target annotation marks a major error, the share in which another
    annotation of the same translations marks one too.

    `errors` are the marks of the target annotation and `others` is {name: marks of another annotation}. With
    A_is = 1 if the target marks a major error of any category in the translation of segment i by system s, and
    B_is the same for another annotation,

        share(B) = sum_is A_is B_is / sum_is A_is .

    The last row, "none", is the share of these translations in which no other annotation marks a major error.
    Columns: share, and lo, hi, its 95% percentile interval from `reps` resamples of whole documents.
    """
    target = major(c, errors)
    marks = {name: major(c, e) for name, e in others.items()}
    marks["none"] = ~np.any(list(marks.values()), axis=0)

    def shares(idx):
        return [(target[idx] & m[idx]).sum() / target[idx].sum() for m in marks.values()]

    point = shares(np.arange(len(c.h)))
    lo, hi = np.percentile([shares(idx) for idx in resamples(c.doc, reps, seed)], [2.5, 97.5], axis=0)
    return pd.DataFrame({"share": point, "lo": lo, "hi": hi}, index=list(marks))


def shares(c: Campaign, errors: pd.DataFrame, types=TYPES) -> pd.DataFrame:
    """Per error type, for the translations with a major error of it: their share of all translations, their
    share of the metric's squared error (sum of r^2, see `estimator.residuals`), and the share of segments in
    which at least one system has such an error. The last row counts major errors of any type."""
    r, _ = residuals(c.h, c.m)
    rows = {}
    for t in list(types) + [None]:
        mask = major(c, errors, t)
        rows[t or "any major error"] = {"translations": mask.mean(), "error": (r[mask] ** 2).sum() / (r ** 2).sum(),
                                        "segments": mask.any(1).mean()}
    return pd.DataFrame(rows).T


def detectors(c: Campaign, per_translation: dict) -> dict:
    """Per-translation detector scores, each relative to the other translations of the same segment where that
    makes sense, plus the metric's own score for comparison. A high score should mean "error of this kind"."""
    relative = lambda x: x - x.mean(1, keepdims=True)
    return {"copied": relative(per_translation["kept"]),
            "shortened": -per_translation["rel_length"],
            "lengthened": per_translation["rel_length"],
            "COMET-22": -relative(c.m)}


def detectability(c: Campaign, errors: pd.DataFrame, per_translation: dict, types=TYPES) -> pd.DataFrame:
    """AUC of each detector (columns) for telling the translations with a major error of a type (rows) from all
    other translations: the probability that a translation with the error gets the higher score. 0.5 is chance."""
    scores = detectors(c, per_translation)
    rows = {}
    for t in list(types) + [None]:
        target = major(c, errors, t).ravel()
        rows[t or "any major error"] = {k: roc_auc_score(target, v.ravel()) for k, v in scores.items()}
    return pd.DataFrame(rows).T


def precision(c: Campaign, errors: pd.DataFrame, per_translation: dict, share: float = 0.01,
              types=TYPES) -> pd.DataFrame:
    """Of the `share` of all translations that a detector (columns, as in `detectability`) scores highest, the
    part that has a major error of a type (rows). The AUC does not depend on how rare an error is; this does: if
    the error is rare, a detector with a high AUC still flags mostly translations without it. Translations that
    tie with the last one flagged count in proportion."""
    scores = detectors(c, per_translation)
    k = int(round(share * c.m.size))

    def top(target, score):
        threshold = np.sort(score)[-k]
        above, tied = score > threshold, score == threshold
        return (target[above].sum() + (k - above.sum()) * target[tied].mean()) / k

    rows = {}
    for t in list(types) + [None]:
        target = major(c, errors, t).ravel()
        rows[t or "any major error"] = {name: top(target, v.ravel()) for name, v in scores.items()}
    return pd.DataFrame(rows).T


def worth_scores(c: Campaign, errors, generic: np.ndarray, types=TYPES) -> dict:
    """{name: (N,) sampling scores} of rules that are told where the major errors of a type are: the predictor of
    the generic signals (normal scores, (N, k)) plus the number of systems with a major error of the type on each
    segment, taken from a human annotation. Cross-fitted by document like every predictor. The first rule,
    "generic signals", is the generic predictor alone; the last, "any major error", counts major errors of any
    type.

    `errors` is the annotation that supplies the counts. With the annotation behind the scores c.h it is exact
    knowledge of the labels' own error marks, which nothing computed before the annotation can have. With the
    annotation of another rater, or a list of several (one count each), it is what a second look at the same
    translations knows about them.
    """
    R = metric_error(c.h, c.m)
    annotations = errors if isinstance(errors, list) else [errors]
    out = {"generic signals": predictor.cross_fit(generic, R, c.doc)}
    for t in list(types) + [None]:
        counts = [normal_scores(major(c, e, t).sum(1).astype(float)) for e in annotations]
        out[t or "any major error"] = predictor.cross_fit(np.column_stack([generic] + counts), R, c.doc)
    return out


def worth(c: Campaign, errors, generic: np.ndarray, b: float, types=TYPES) -> pd.Series:
    """Saving against uniform sampling, at the budget share b, of each rule of `worth_scores`: what knowledge of
    an error type would add to the generic signals."""
    R = metric_error(c.h, c.m)
    return pd.Series({name: sampling.saving(u, R, b) for name, u in worth_scores(c, errors, generic, types).items()})
