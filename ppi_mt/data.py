"""Load one language pair with MQM ratings from the mt-metrics-eval bundle (paper, Section 4).

The bundle stores plain text files; this module reads them directly and needs no other package:

    <year>/sources/<lp>.txt                         one source segment per line
    <year>/documents/<lp>.docs                      domain and document of each segment
    <year>/system-outputs/<lp>/<system>.txt         one translation per line
    <year>/human-scores/<lp>.mqm.seg.score          "<system>\t<MQM score or None>", one line per system and segment
    <year>/human-scores/<lp>.mqm.merged.seg.rating  the marked errors of each translation as JSON
    <year>/metric-scores/<lp>/<metric>.seg.score    "<system>\t<score>"

WMT22 is the main campaign: English-German is the development pair on which everything is explored, chosen and
fitted; Chinese-English and English-Russian are its held-out pairs, whose human scores and error annotations are
returned only if the environment variable PPI_MT_UNSEAL is "1" (set by notebook 04, after the predictors are
frozen in results/frozen.json, and by notebook 05 for the blind check). Two pairs from later campaigns, WMT23 Hebrew-English and WMT24 Japanese-Chinese
(`EXTRA`), serve as a cross-year check of the frozen predictors. Three pairs in the bundle also hold two repeat
MQM annotations by other raters (`REPEATS`: WMT22 en-de, WMT23 en-de and WMT23 zh-en).
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ppi_mt import DATA

YEAR = "wmt22"
DEV = "en-de"
TEST = ("zh-en", "en-ru")
PAIRS = (DEV,) + TEST
EXTRA = (("wmt23", "he-en", "COMET-refA"), ("wmt24", "ja-zh", "COMET-22-refA"))
REPEATS = (("wmt22", "en-de", "COMET-22-refA"), ("wmt23", "en-de", "COMET-refA"), ("wmt23", "zh-en", "COMET-refA"))
NAMES = {"en-de": "en→de", "zh-en": "zh→en", "en-ru": "en→ru", "he-en": "he→en", "ja-zh": "ja→zh", "en-el": "en→el"}
TEX = {lp: name.replace("→", r"$\rightarrow$") for lp, name in NAMES.items()}       # the same for LaTeX tables

# The metric that the estimator corrects: COMET-22, scored against the standard reference.
METRIC = "COMET-22-refA"

# MQM category names differ between the two annotation schemes of WMT22 (Google: en-de, zh-en; Unbabel: en-ru)
# and between years. They are mapped to nine error types so that the language pairs can be compared. Categories
# that are not listed (locale conventions, source errors, "other", ...) keep their own name.
ERROR_TYPE = {
    "accuracy/mistranslation": "mistranslation", "mistranslation": "mistranslation",
    "wrong_named_entity": "mistranslation",
    "accuracy/untranslated": "untranslated", "accuracy/source language fragment": "untranslated",
    "untranslated": "untranslated",
    "accuracy/omission": "omission", "omission": "omission",
    "accuracy/addition": "addition", "addition": "addition", "mt_hallucination": "addition",
    "fluency/grammar": "grammar", "grammar": "grammar", "agreement": "grammar", "word_order": "grammar",
    "fluency/spelling": "spelling", "spelling": "spelling", "capitalization": "spelling",
    "fluency/punctuation": "punctuation", "punctuation": "punctuation", "whitespace": "punctuation",
    "style/awkward": "style", "style/unnatural or awkward": "style", "unnatural_flow": "style",
    "lacks_creativity": "style",
    "terminology/inappropriate": "terminology", "terminology/inappropriate for context": "terminology",
    "terminology/inconsistent": "terminology",
}


def unsealed() -> bool:
    """True if the human labels of the test pairs may be read (notebooks 04 and 05 set PPI_MT_UNSEAL=1)."""
    return os.environ.get("PPI_MT_UNSEAL") == "1"


@dataclass
class Campaign:
    """One language pair: N source segments, each translated by S systems and scored by humans and the metric."""
    lp: str                 # "en-de"
    systems: list           # the S MT systems
    seg: np.ndarray         # (N,) positions of the segments in the full WMT22 test set
    h: np.ndarray           # (N, S) human MQM scores: 0 = no error, more negative = worse; None while sealed
    m: np.ndarray           # (N, S) COMET-22 scores, higher = better
    doc: np.ndarray         # (N,) document of each segment
    domain: np.ndarray      # (N,) domain of each segment
    source: list            # (N,) source texts
    outputs: np.ndarray     # (N, S) translations
    year: str = YEAR        # campaign folder in mt-metrics-eval-v2

    @property
    def sealed(self) -> bool:
        return self.h is None

    @property
    def words(self) -> np.ndarray:
        """(N,) length of each source segment: whitespace-separated words, or characters for Chinese and Japanese."""
        if self.lp.startswith(("zh", "ja")):
            return np.array([len(s.replace(" ", "")) for s in self.source], dtype=float)
        return np.array([len(s.split()) for s in self.source], dtype=float)


def _lines(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def _scores(path) -> dict:
    """{system: [score or None, ...]} from a file with one "<system>\t<score>" line per system and segment."""
    out = {}
    for line in _lines(path):
        system, value = line.split("\t")[:2]
        out.setdefault(system, []).append(None if value == "None" else float(value))
    return out


def load(lp: str, year: str = YEAR, metric: str = None) -> Campaign:
    """Load one language pair `lp` from campaign `year` (default WMT22) with metric `metric` (default COMET-22).

    Kept: the MT systems that have both MQM and metric scores (human translations, whose names start with "ref",
    are left out) and the segments that have an MQM and metric score for every one of them, leaving out any WMT
    canary segment. Which systems and segments these are depends only on where scores exist, not on their values,
    so it is known for a sealed pair too.
    """
    if year == YEAR:
        assert lp in PAIRS, f"unknown WMT22 language pair {lp!r}; one of {PAIRS}"
    metric = METRIC if metric is None else metric
    folder = DATA / year
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found: run ./scripts/download_data.sh first.")
    human = _scores(folder / "human-scores" / f"{lp}.mqm.seg.score")
    metric_dict = _scores(folder / "metric-scores" / lp / f"{metric}.seg.score")
    source = _lines(folder / "sources" / f"{lp}.txt")
    domain, doc = zip(*(line.split("\t")[:2] for line in _lines(folder / "documents" / f"{lp}.docs")))
    sys_dir = folder / "system-outputs" / lp
    systems = sorted(s for s, v in human.items()
                     if any(x is not None for x in v) and not s.startswith("ref")
                     and s in metric_dict and (sys_dir / f"{s}.txt").exists())
    seg = np.array([i for i in range(len(source))
                    if domain[i] != "canary"
                    and all(human[s][i] is not None and metric_dict[s][i] is not None for s in systems)])

    def table(scores):
        return np.array([[scores[s][i] for s in systems] for i in seg], dtype=float)

    outputs = {s: _lines(sys_dir / f"{s}.txt") for s in systems}
    sealed = year == YEAR and lp in TEST and not unsealed()
    return Campaign(
        lp=lp, systems=systems, seg=seg,
        h=None if sealed else table(human),
        m=table(metric_dict),
        doc=np.array(doc)[seg], domain=np.array(domain)[seg],
        source=[source[i] for i in seg],
        outputs=np.array([[outputs[s][i] for s in systems] for i in seg], dtype=object),
        year=year,
    )


WMT24PP = DATA.parent / "wmt24pp"                 # scripts/download_wmt24pp.sh
WMT24PP_SYSTEMS = ("Aya23", "CommandR-plus", "DeepL", "Gemini-1.5-Flash", "Gemini-1.5-Pro", "Google", "Microsoft",
                   "Yandex")                        # refA and posteditA in system-outputs/ are references
WMT24PP_REF = "posteditA"                           # the bundle's standard reference for WMT24++
MAX_WORDS, MIN_CONTENT_WORDS = 40, 3                # sentence-like segments only (docs/human_check.md)


def _jsonl(path, key: str) -> list:
    return [json.loads(line)[key] for line in _lines(path)]


def content_words(text: str) -> list:
    """Words with a letter that are not @handles, #hashtags or links."""
    return [t for t in text.split() if any(ch.isalpha() for ch in t) and not t.startswith(("@", "#", "http", "www."))]


def _plain(text: str) -> str:
    """`text` without @handles, #hashtags and links."""
    return " ".join(t for t in text.split() if not t.startswith(("@", "#", "http", "www.")))


def greek_share(text: str) -> float:
    """Share of the letters of `text` (handles, hashtags and links left out) that are Greek."""
    letters = [ch for ch in _plain(text) if ch.isalpha()]
    return sum("\u0370" <= ch <= "\u03ff" or "\u1f00" <= ch <= "\u1fff" for ch in letters) / max(1, len(letters))


def output_ok(source: str, output: str) -> bool:
    """False for an output that cannot be judged as a Greek translation of `source`: empty, a copy of the source,
    mostly not Greek, holding a "<binary data, N bytes>" placeholder (an emoji lost when the outputs were stored),
    or, handles, hashtags and links left out, under half or over 2.5 times the source's length in characters."""
    ratio = len(_plain(output)) / max(1, len(_plain(source)))
    return bool(output.strip()) and output.strip() != source.strip() and greek_share(output) >= 0.5 \
        and "<binary data" not in output and 0.5 <= ratio <= 2.5


def outputs_ok(c: Campaign) -> np.ndarray:
    """(N, S) `output_ok` of every output of `c`: which outputs may be shown in the blind check (notebook 05)."""
    return np.array([[output_ok(c.source[i], c.outputs[i, s]) for s in range(len(c.systems))]
                     for i in range(len(c.source))])


def wmt24pp_raw(lp: str = "en-el_GR") -> dict:
    """Every line of WMT24++ `lp` in the bundle: source, reference, domain, document, bad-source flag, outputs."""
    folder = WMT24PP
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found: run ./scripts/download_wmt24pp.sh first.")
    domain, doc = zip(*(line.split("\t")[:2] for line in _lines(folder / "documents" / f"{lp}.docs")))
    return {
        "source": _jsonl(folder / "sources" / f"{lp}.jsonl", "source"),
        "reference": _jsonl(folder / "references" / f"{lp}.{WMT24PP_REF}.jsonl", "target"),
        "domain": list(domain), "doc": list(doc),
        "bad": _jsonl(folder / "metadata" / lp / "src.jsonl", "is_bad_source"),
        "outputs": {s: _jsonl(folder / "system-outputs" / lp / f"{s}.jsonl", "hypothesis") for s in WMT24PP_SYSTEMS},
    }


def wmt24pp_keep(raw: dict) -> np.ndarray:
    """Lines kept: not the canary, not flagged as a bad source, at most MAX_WORDS words and at least
    MIN_CONTENT_WORDS content words."""
    return np.array([i for i, s in enumerate(raw["source"])
                     if raw["domain"][i] != "canary" and not raw["bad"][i]
                     and len(s.split()) <= MAX_WORDS and len(content_words(s)) >= MIN_CONTENT_WORDS])


def load_wmt24pp(lp: str = "en-el_GR", scores_csv=None) -> Campaign:
    """English-Greek of WMT24++ (Deutsch et al., 2025) for the blind check of notebook 05: the kept lines
    (`wmt24pp_keep`), the eight MT systems, and COMET-22 against posteditA as computed by
    scripts/comet22_wmt24pp.py (the bundle stores no COMET-22). No human scores: `h` is None."""
    from ppi_mt import RESULTS
    raw = wmt24pp_raw(lp)
    seg = wmt24pp_keep(raw)
    systems = list(WMT24PP_SYSTEMS)
    path = RESULTS / "comet22_wmt24pp_en-el.csv" if scores_csv is None else scores_csv
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/comet22_wmt24pp.py first.")
    table = pd.read_csv(path).pivot(index="line", columns="system", values="COMET-22")
    assert list(table.index) == list(seg) and set(table.columns) == set(systems), "scores do not match the kept lines"
    return Campaign(
        lp="en-el", systems=systems, seg=seg, h=None, m=table[systems].to_numpy(dtype=float),
        doc=np.array(raw["doc"])[seg], domain=np.array(raw["domain"])[seg],
        source=[raw["source"][i] for i in seg],
        outputs=np.array([[raw["outputs"][s][i] for s in systems] for i in seg], dtype=object),
        year="wmt24pp",
    )


def _ratings(c: Campaign, round_: int) -> dict:
    """{system: [the rating of each segment of the test set, as JSON text or "None"]} of one annotation round."""
    if c.year == YEAR and c.lp in TEST and not unsealed():
        raise PermissionError(f"{c.lp} is a test pair: its annotations are read only by the final run (notebooks 04 and 05)")
    ratings = {}
    file = f"{c.lp}.mqm.merged.seg.rating" if round_ == 1 else f"{c.lp}.round{round_}.mqm.merged.seg.rating"
    for line in _lines(DATA / c.year / "human-scores" / file):
        system, rating = line.split("\t")[:2]
        ratings.setdefault(system, []).append(rating)
    return ratings


def mqm_errors(c: Campaign, round_: int = 1) -> pd.DataFrame:
    """Every error the MQM raters marked in the translations of `c`, one row per error.

    round_=1 is the annotation behind the official scores. For en-de the bundle also holds two repeat
    annotations of the same translations, each by another rater (round_=2 or 3).

        i, s       segment and system (positions in c.seg and c.systems)
        category   the rater's category, e.g. "accuracy/mistranslation"
        type       the category mapped to one of nine error types (ERROR_TYPE), else the category itself
        severity   "major" or "minor" (en-ru also has "critical" and "neutral")
        penalty    the points the error costs (major 5, minor 1, minor punctuation 0.1 in the Google scheme)
        text       the marked span of the translation (of the source if the rater marked it there)
    """
    ratings = _ratings(c, round_)
    rows = []
    for s, system in enumerate(c.systems):
        for i, seg in enumerate(c.seg):
            if ratings[system][seg] == "None":
                continue
            for e in json.loads(ratings[system][seg])["errors"]:
                category = e["category"].strip().lower()
                text = (c.source[i] if e.get("is_source_error") else c.outputs[i, s])[e["start"]:e["end"]]
                rows.append({"i": i, "s": s, "category": category, "type": ERROR_TYPE.get(category, category),
                             "severity": str(e["severity"]).strip().lower(), "penalty": float(e["score"]),
                             "text": text})
    return pd.DataFrame(rows)


def mqm_scores(c: Campaign, round_: int) -> np.ndarray:
    """(N, S) MQM scores of one annotation round: minus the sum of the penalties of the errors that the rater of
    the round marked in each translation (`mqm_errors`).

    The bundle stores scores only for the official round. Rebuilt in this way, the scores of round 1 equal the
    stored ones for 99.9% of the en-de translations. Rounds 2 and 3 give the scores of two other raters for the
    same translations, which the paper puts in the place of the metric (Section 6).
    """
    ratings = _ratings(c, round_)
    assert all(ratings[system][seg] != "None" for system in c.systems for seg in c.seg), "translation without a rating"
    e = mqm_errors(c, round_)
    h = np.zeros(c.m.shape)
    np.subtract.at(h, (e.i.to_numpy(), e.s.to_numpy()), e.penalty.to_numpy())
    return h


def metric_names(lp: str, year: str = YEAR) -> list:
    """The metrics of the bundle with segment scores for the pair `lp`, by the names that `metric_scores` takes:
    those computed against the standard reference ("...-refA") and those that use no reference ("...-src")."""
    folder = DATA / year / "metric-scores" / lp
    return sorted(path.name[:-len(".seg.score")] for path in folder.glob("*.seg.score")
                  if path.name.endswith(("-refA.seg.score", "-src.seg.score")))


def metric_scores(c: Campaign, name: str) -> np.ndarray:
    """(N, S) segment scores of another metric of the bundle for the systems and segments of `c`. `name` is the
    name of its file without the ending, for example "chrF-refA" or "COMETKiwi-src"."""
    scores = _scores(DATA / c.year / "metric-scores" / c.lp / f"{name}.seg.score")
    return np.array([[scores[system][seg] for system in c.systems] for seg in c.seg], dtype=float)
