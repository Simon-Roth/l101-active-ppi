"""MQM error analysis: severity registration (Appendix, Table `tab_metrics`) and agreement between repeat
annotations of the same translations (Section 6).

`registered` and `severity_ratio` measure how much a metric lowers its score for a single major or minor MQM
error compared with the error-free translations of the same source segment. `major`, `confirmed`, `shares`,
`worth_scores` and `worth` measure how far major errors concentrate the metric error and how often independent
annotations of the same translations agree on them.
"""
import numpy as np
import pandas as pd

from ppi_mt import predictor, sampling
from ppi_mt.data import Campaign
from ppi_mt.estimator import metric_error, residuals, slope
from ppi_mt.evaluate import resamples
from ppi_mt.signals import normal_scores

TYPES = ["mistranslation", "untranslated", "omission", "addition"]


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
    """Resamples of whole documents (`evaluate.resamples`) for the rows d of `_single`."""
    seg, drop = d["i"].to_numpy(), d["drop"].to_numpy()
    slopes, means = [], []
    for idx in resamples(c.doc, reps, seed):
        w = np.bincount(idx, minlength=len(c.h))[seg].astype(float)
        total = np.bincount(codes, weights=w * drop, minlength=k + 1)[:k]
        count = np.bincount(codes, weights=w, minlength=k + 1)[:k]
        with np.errstate(divide="ignore", invalid="ignore"):
            means.append(total / count)
        slopes.append(slope(c.h[idx], c.m[idx]))
    return np.array(slopes), np.array(means)


def registered(c: Campaign, errors: pd.DataFrame, min_n: int = 30, keep: np.ndarray = None, reps: int = 0,
               seed: int = 0, draws: bool = False):
    """One row per (severity, error type) with at least `min_n` usable translations."""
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


def severity_ratio(c: Campaign, errors: pd.DataFrame, reps: int = 0, seed: int = 0) -> dict:
    """Major against minor errors, over all error types."""
    every = registered(c, errors, min_n=1)
    _, lam = residuals(c.h, c.m)
    mean = lambda sev, col: np.average(every.loc[sev, col], weights=every.loc[sev, "n"])
    out = {"major registered": lam * mean("major", "drop"), "major penalty": mean("major", "penalty"),
           "minor registered": lam * mean("minor", "drop"), "minor penalty": mean("minor", "penalty"),
           "ratio metric": mean("major", "drop") / mean("minor", "drop"),
           "ratio MQM": mean("major", "penalty") / mean("minor", "penalty")}
    if reps:
        d = _single(c, errors)
        codes = np.where((d.severity == "major").to_numpy(), 0, np.where((d.severity == "minor").to_numpy(), 1, 2))
        _, means = _resampled(c, d, codes, 2, reps, seed)
        out["ratio metric lo"], out["ratio metric hi"] = np.percentile(means[:, 0] / means[:, 1], [2.5, 97.5])
    return out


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
    annotation of the same translations marks one too, with 95% document-bootstrap intervals."""
    target = major(c, errors)
    marks = {name: major(c, e) for name, e in others.items()}
    marks["none"] = ~np.any(list(marks.values()), axis=0)

    def shares(idx):
        return [(target[idx] & m[idx]).sum() / target[idx].sum() for m in marks.values()]

    point = shares(np.arange(len(c.h)))
    lo, hi = np.percentile([shares(idx) for idx in resamples(c.doc, reps, seed)], [2.5, 97.5], axis=0)
    return pd.DataFrame({"share": point, "lo": lo, "hi": hi}, index=list(marks))


def shares(c: Campaign, errors: pd.DataFrame, types=TYPES) -> pd.DataFrame:
    """Per error type (and any major error), share of translations, share of summed r^2, and share of segments."""
    r, _ = residuals(c.h, c.m)
    rows = {}
    for t in list(types) + [None]:
        mask = major(c, errors, t)
        rows[t or "any major error"] = {"translations": mask.mean(), "error": (r[mask] ** 2).sum() / (r ** 2).sum(),
                                        "segments": mask.any(1).mean()}
    return pd.DataFrame(rows).T


def worth_scores(c: Campaign, errors, generic: np.ndarray, types=()) -> dict:
    """{name: (N,) sampling scores} adding the number of systems with a major error on each segment to `generic`
    (normal scores, cross-fitted by document). `types=()` evaluates only generic signals and any major error."""
    R = metric_error(c.h, c.m)
    annotations = errors if isinstance(errors, list) else [errors]
    out = {"generic signals": predictor.cross_fit(generic, R, c.doc)}
    for t in list(types) + [None]:
        counts = [normal_scores(major(c, e, t).sum(1).astype(float)) for e in annotations]
        out[t or "any major error"] = predictor.cross_fit(np.column_stack([generic] + counts), R, c.doc)
    return out


def worth(c: Campaign, errors, generic: np.ndarray, b: float, types=()) -> pd.Series:
    """Saving against uniform sampling at budget share `b` of each rule of `worth_scores`."""
    R = metric_error(c.h, c.m)
    return pd.Series({name: sampling.saving(u, R, b) for name, u in worth_scores(c, errors, generic, types).items()})
