"""The predictor of the metric error (paper, Section 3, Eq. 4; used in Sections 4 to 6).

Batch active inference asks for a model, trained on historical data, that predicts how large the error of the
prediction is on each data point (Zrnic and Candès, 2024, Section 4). Here the historical data is a fully
annotated language pair, the target is the metric error R_i of a segment (`estimator.metric_error`) or its error
density per unit cost R_i / c_i (Section 6), and the model is log-linear in the signals x_i (normal scores,
`signals.normal_scores`):

    E[R_i | x_i] = exp(beta_0 + beta . x_i),        u_i = sqrt(exp(beta . x_i)).                    (Eq. 4)

The sampling score u_i is the square root because optimal probabilities are proportional to sqrt(R_i / c_i)
(`sampling`). beta_0 drops out: only the relative size of the scores matters. The model is fitted by Poisson
regression, which fits the expected value of R directly and copes with segments whose R is nearly zero
(McCullagh and Nelder, 1989). There is no penalty and nothing to tune.
"""
import hashlib
import json
import re

import numpy as np
import sklearn
from scipy.stats import spearmanr
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold

from ppi_mt import RESULTS

FROZEN = RESULTS / "frozen.json"


def fit(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Coefficients beta of Eq. 4 (without the intercept), fitted on the signals X (N, k) and metric errors R."""
    model = PoissonRegressor(alpha=0.0, max_iter=10_000, tol=1e-10).fit(X, R / R.mean())
    return model.coef_


def score(beta, X: np.ndarray) -> np.ndarray:
    """Sampling scores u_i of Eq. 4 for the signals X."""
    return np.exp(0.5 * X @ np.asarray(beta, dtype=float))


def _check_group_kfold(version: str = None) -> None:
    """Stop unless scikit-learn is 1.9 or later. GroupKFold deals the documents into folds in the order of their
    size; up to 1.8 it sorts them with an unstable sort, so documents of the same size (on en-de, all 181 share
    their size with another) can land in other folds, and the cross-fitted scores and every number that depends
    on them change. requirements.txt pins the version the results were produced with."""
    version = sklearn.__version__ if version is None else version
    major, minor = (int(x) for x in re.match(r"(\d+)\.(\d+)", version).groups())
    if (major, minor) < (1, 9):
        raise RuntimeError(f"scikit-learn >= 1.9 is needed, found {version}: older versions assign documents of "
                           "equal size to other folds (pip install -r requirements.txt)")


def cross_fit(X: np.ndarray, R: np.ndarray, groups: np.ndarray, folds: int = 5) -> np.ndarray:
    """Scores for every segment from a model that has not seen its document: the segments are split by document
    into `folds` parts, and each part is scored by the model fitted on the others."""
    _check_group_kfold()
    u = np.empty(len(R))
    for train, test in GroupKFold(n_splits=folds).split(X, R, groups):
        u[test] = score(fit(X[train], R[train]), X[test])
    return u


def found(u: np.ndarray, R: np.ndarray, share: float = 0.2) -> dict:
    """Does a score find the segments with a large metric error? Three numbers for the scores u against the
    metric errors R of the same segments, which are known on a fully annotated test set:

        rank correlation   Spearman's correlation of u with R
        top                the part of the summed metric error that lies in the `share` of segments with the
                           highest scores; a score that knows nothing gives `share`
        best               the same for the `share` of segments with the largest R, the most any score can reach
    """
    k = int(round(share * len(R)))
    by_score, by_error = np.argsort(-u, kind="stable")[:k], np.argsort(-R, kind="stable")[:k]
    return {"rank correlation": float(spearmanr(u, R)[0]),
            "top": float(R[by_score].sum() / R.sum()), "best": float(R[by_error].sum() / R.sum())}


def extremes(u: np.ndarray, k: int = 40, share: float = 0.1, seed: int = 0):
    """(high, low): k segments drawn at random from the `share` of segments with the highest scores, and k from
    the `share` with the lowest. They are the segments that are read in the check of what the predictor picks
    (paper, Appendix Table 14; docs/human_check.md)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(-u, kind="stable")
    n = int(round(share * len(u)))
    return np.sort(rng.choice(order[:n], k, replace=False)), np.sort(rng.choice(order[-n:], k, replace=False))


def freeze(content: dict) -> str:
    """Write everything that is applied to the test pairs and return the sha256 of the file."""
    FROZEN.parent.mkdir(exist_ok=True)
    FROZEN.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
    return hashlib.sha256(FROZEN.read_bytes()).hexdigest()


def frozen() -> dict:
    """The frozen content together with the sha256 of its file."""
    content = json.loads(FROZEN.read_text())
    content["sha256"] = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    return content
