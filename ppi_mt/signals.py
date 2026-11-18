"""Label-free signals per segment (paper, Section 4, Table 3).

Each signal is computed from the source, the system outputs and the metric scores of one language pair, never
from human scores, so it is available before any annotation.

Generic signals: what the literature on choosing segments for human evaluation uses.

    length      length of the source segment (words; characters for Chinese)
    level       minus the mean COMET-22 score of the segment's translations (MetricAvg of Zouhar et al., 2025)
    spread      variance of the COMET-22 scores across the systems (MetricVar of Zouhar et al., 2025)
    diversity   one minus the mean chrF between the outputs of two systems (the criterion of the WMT25 campaign)

Detectors: one per error type that COMET-22 under-registers and that leaves a trace in the text (Section 6).

    copied      spread across the systems of the number of source words kept verbatim (untranslated text)
    shortened   how much shorter the shortest output is than the median output of the segment (omission)
    lengthened  how much longer the longest output is than the median output (addition)

A pair's signals enter the predictor as normal scores of their ranks within the pair (`normal_scores`), so that
a predictor fitted on one language pair can be applied to another whose segments are longer or easier.
"""
import re

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF
from scipy.stats import norm, rankdata

from ppi_mt import RESULTS
from ppi_mt.data import Campaign
from ppi_mt.estimator import pairs

GENERIC = ["length", "level", "spread", "diversity"]
DETECTORS = ["copied", "shortened", "lengthened"]

_WORD = re.compile(r"[^\W\d_]+")          # a run of letters
_CJK = re.compile(r"[一-鿿]")     # one Chinese character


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


def per_translation(c: Campaign) -> dict:
    """Two (N, S) tables that describe each translation without a human score.

        kept        number of source words that occur verbatim in the output. Source words are runs of at least
                    four letters (lower-cased); for a Chinese source, single Chinese characters.
        rel_length  log of the output's length in characters over the median length of the segment's outputs
    """
    N, S = c.outputs.shape
    kept, rel_length = np.zeros((N, S)), np.zeros((N, S))
    chinese = c.lp.startswith("zh")
    for i in range(N):
        src = c.source[i]
        src_words = set(_CJK.findall(src)) if chinese else {w for w in _WORD.findall(src.lower()) if len(w) >= 4}
        lengths = np.array([max(len(o), 1) for o in c.outputs[i]], dtype=float)
        rel_length[i] = np.log(lengths / np.median(lengths))
        for s in range(S):
            out = c.outputs[i, s]
            out_words = set(_CJK.findall(out)) if chinese else set(_WORD.findall(out.lower()))
            kept[i, s] = len(src_words & out_words)
    return {"kept": kept, "rel_length": rel_length}


def signals(c: Campaign) -> pd.DataFrame:
    """(N, 7) table of the generic signals and the detectors of the language pair `c`."""
    t = per_translation(c)
    return pd.DataFrame({
        "length": c.words,
        "level": -c.m.mean(1),
        "spread": c.m.var(1),
        "diversity": diversity(c.outputs),
        "copied": t["kept"].std(1),
        "shortened": -t["rel_length"].min(1),
        "lengthened": t["rel_length"].max(1),
    })[GENERIC + DETECTORS]


def cached(c: Campaign) -> pd.DataFrame:
    """`signals(c)`, stored in results/signals_<lp>.csv after the first call (chrF takes about a minute)."""
    path = RESULTS / f"signals_{c.lp}.csv"
    if not path.exists():
        RESULTS.mkdir(exist_ok=True)
        signals(c).to_csv(path, index=False)
    return pd.read_csv(path)


def normal_scores(x) -> np.ndarray:
    """Replace each column by the normal scores of its ranks: the value a standard normal variable would have at
    the same rank (ties share their mean rank). Works on a vector or on the columns of a table."""
    x = np.asarray(x, dtype=float)
    return norm.ppf((rankdata(x, axis=0) - 0.5) / x.shape[0])
