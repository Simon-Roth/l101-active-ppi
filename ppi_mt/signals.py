"""Label-free signals per segment (paper, Section 4, Table 3).

Each signal is computed from the source, the system outputs and the metric scores of one language pair, never
from human scores, so it is available before any annotation.

    length      length of the source segment (words; characters for Chinese and Japanese)
    level       minus the mean COMET-22 score of the segment's translations (MetricAvg of Zouhar et al., 2025)
    spread      variance of the COMET-22 scores across the systems (MetricVar of Zouhar et al., 2025)
    diversity   one minus the mean chrF between the outputs of two systems (the criterion of the WMT25 campaign)

A pair's signals enter the predictor as normal scores of their ranks within the pair (`normal_scores`), so that
a predictor fitted on one language pair can be applied to another whose segments are longer or easier.
"""
import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF
from scipy.stats import norm, rankdata

from ppi_mt import RESULTS
from ppi_mt.data import YEAR, Campaign
from ppi_mt.estimator import pairs

GENERIC = ["length", "level", "spread", "diversity"]
NON_LENGTH = ["level", "spread", "diversity"]


def diversity(outputs: np.ndarray) -> np.ndarray:
    """(N,) one minus the mean chrF (0 to 1) over all pairs of systems; identical outputs have chrF 1."""
    chrf = CHRF()
    a, b = pairs(outputs.shape[1])
    out = np.empty(len(outputs))
    for i, row in enumerate(outputs):
        texts = list(dict.fromkeys(row))                  # distinct outputs of the segment
        k = [texts.index(t) for t in row]
        sim = np.ones((len(texts), len(texts)))
        for x in range(len(texts)):
            for y in range(x + 1, len(texts)):
                score = (chrf.sentence_score(texts[x], [texts[y]]).score
                         + chrf.sentence_score(texts[y], [texts[x]]).score) / 200
                sim[x, y] = sim[y, x] = score
        out[i] = 1 - np.mean([sim[k[x], k[y]] for x, y in zip(a, b)])
    return out


def signals(c: Campaign) -> pd.DataFrame:
    """(N, 4) table of the generic signals of the language pair `c`."""
    return pd.DataFrame({
        "length": c.words,
        "level": -c.m.mean(1),
        "spread": c.m.var(1),
        "diversity": diversity(c.outputs),
    })[GENERIC]


def cached(c: Campaign) -> pd.DataFrame:
    """`signals(c)`, stored in results/signals_<lp>.csv (or signals_<year>_<lp>.csv for other years)."""
    name = f"signals_{c.lp}.csv" if c.year == YEAR else f"signals_{c.year}_{c.lp}.csv"
    path = RESULTS / name
    if not path.exists():
        RESULTS.mkdir(exist_ok=True)
        signals(c).to_csv(path, index=False)
    return pd.read_csv(path)[GENERIC]


def normal_scores(x) -> np.ndarray:
    """Replace each column by the normal scores of its ranks: the value a standard normal variable would have at
    the same rank (ties share their mean rank). Works on a vector or on the columns of a table."""
    x = np.asarray(x, dtype=float)
    return norm.ppf((rankdata(x, axis=0) - 0.5) / x.shape[0])
