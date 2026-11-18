"""The error-type analysis on a constructed campaign in which the answers are known."""
import numpy as np
import pandas as pd

from ppi_mt import errors as er
from ppi_mt.data import Campaign


def constructed(N=300, S=4, seed=0, major_drop=0.2, minors=True):
    """One system, a different one from segment to segment, has one major mistranslation (5 points) on the
    first third of the segments and, with `minors`, one minor style error (1 point) on the second third; all
    other translations are error-free. The metric drops by `major_drop` for the major and by 0.1 for the minor
    error."""
    rng = np.random.default_rng(seed)
    h, m = np.zeros((N, S)), 0.8 + rng.normal(0, 0.001, (N, S))
    rows = []
    for i in range(N):
        s = i % S
        if i < N // 3:
            h[i, s], m[i, s] = -5, m[i, s] - major_drop
            rows.append(dict(i=i, s=s, category="accuracy/mistranslation", type="mistranslation", severity="major",
                             penalty=5.0, text="x"))
        elif minors and i < 2 * N // 3:
            h[i, s], m[i, s] = -1, m[i, s] - 0.1
            rows.append(dict(i=i, s=s, category="style/awkward", type="style", severity="minor", penalty=1.0,
                             text="x"))
    outputs = np.array([[f"output {i} of system {s}" for s in range(S)] for i in range(N)], dtype=object)
    c = Campaign(lp="en-de", systems=list("abcd"), seg=np.arange(N), h=h, m=m, doc=np.arange(N) // 10,
                 domain=np.array(["news"] * N), source=["source"] * N, outputs=outputs)
    return c, pd.DataFrame(rows)


def test_registered_compares_with_error_free_translations_of_the_same_source():
    c, e = constructed()
    t = er.registered(c, e)
    assert t.loc[("major", "mistranslation"), "n"] == 100 and t.loc[("minor", "style"), "n"] == 100
    assert np.isclose(t.loc[("major", "mistranslation"), "drop"], 0.2, atol=0.001)
    assert np.isclose(t.loc[("minor", "style"), "drop"], 0.1, atol=0.001)
    # the metric halves the ratio of the two penalties: 2 to 1 where MQM says 5 to 1
    ratio = t.loc[("major", "mistranslation"), "registered"] / t.loc[("minor", "style"), "registered"]
    assert np.isclose(ratio, 2, atol=0.05)
    assert t.loc[("major", "mistranslation"), "share"] < t.loc[("minor", "style"), "share"]


def test_identical_outputs_are_not_used_for_comparison():
    c, e = constructed()
    c.outputs[:] = "the same text"
    assert len(er.registered(c, e)) == 0


def test_shares_and_detectability():
    c, e = constructed()
    s = er.shares(c, e)
    assert np.isclose(s.loc["mistranslation", "translations"], 100 / 1200)
    assert np.isclose(s.loc["mistranslation", "segments"], 1 / 3)
    assert 0 < s.loc["mistranslation", "error"] < 1 and s.loc["omission", "error"] == 0
    assert s.loc["any major error"].equals(s.loc["mistranslation"])    # the only major errors are mistranslations
    # A metric that sees no error at all: the whole error sits in the segments with a major error. The share of
    # the erroneous translation itself is (S - 1) / S, because its error-free neighbours carry the rest.
    blind, e_blind = constructed(major_drop=0.0, minors=False)
    assert np.isclose(er.shares(blind, e_blind).loc["mistranslation", "error"], 3 / 4, atol=0.01)
    flag = er.major(c, e, "mistranslation").astype(float)
    per_translation = {"kept": flag, "rel_length": np.zeros_like(flag)}
    d = er.detectability(c, e, per_translation, types=["mistranslation"])
    assert d.loc["mistranslation", "copied"] == 1.0                     # a detector that is the label itself
    assert d.loc["mistranslation", "shortened"] == 0.5                  # a constant detector is chance
    assert d.loc["mistranslation", "COMET-22"] == 1.0                   # here the metric sees every major error


def test_worth_of_knowing_an_error_type():
    c, e = constructed(major_drop=0.0, minors=False)                    # the metric's error sits in a third of the segments
    generic = np.random.default_rng(0).normal(size=(len(c.h), 1))       # a signal without information
    w = er.worth(c, e, generic, 0.2, types=["mistranslation"])
    assert abs(w["generic signals"]) < 0.05 and w["mistranslation"] > 0.3


def test_severity_ratio():
    c, e = constructed()
    r = er.severity_ratio(c, e)
    assert np.isclose(r["ratio MQM"], 5) and np.isclose(r["ratio metric"], 2, atol=0.05)
    assert np.isclose(r["major registered"] / r["minor registered"], r["ratio metric"])
    assert r["major registered"] < r["major penalty"]


def test_compare_with_a_second_predictor():
    c, e = constructed()
    classes = [("major", "mistranslation"), ("minor", "style")]
    same = er.compare(c, e, c.m, classes, reps=20)                      # the metric beside itself
    assert np.allclose(same["gap"], 0) and np.allclose(same["lo"], 0) and np.allclose(same["hi"], 0)
    assert same.loc["major mistranslation", "n"] == 100 and same.loc["minor style", "n"] == 100
    assert np.isclose(same.loc["major mistranslation", "metric"], er.registered(c, e).loc[("major", "mistranslation"), "registered"])
    assert np.isclose(same.loc["major / minor", "metric"], er.severity_ratio(c, e)["ratio metric"])
    full = er.compare(c, e, c.h, classes, reps=50)                      # a predictor that is the human score itself
    assert np.isclose(full.loc["major mistranslation", "other"], 5) and np.isclose(full.loc["minor style", "other"], 1)
    assert np.isclose(full.loc["major / minor", "other"], 5)
    assert full.loc["major mistranslation", "hi"] < 0                   # the metric registers less, beyond the noise
    assert (full["lo"] <= full["gap"]).all() and (full["gap"] <= full["hi"]).all()


def test_precision_among_the_translations_a_detector_flags():
    c, e = constructed()
    flag = er.major(c, e, "mistranslation").astype(float)               # 100 of 1,200 translations
    per_translation = {"kept": flag, "rel_length": np.zeros_like(flag)}
    p = er.precision(c, e, per_translation, share=0.05, types=["mistranslation"])
    assert p.loc["mistranslation", "copied"] == 1.0                     # a detector that is the label itself
    assert np.isclose(p.loc["mistranslation", "shortened"], 100 / 1200) # a constant detector: the rate of the error
    wide = er.precision(c, e, per_translation, share=0.25, types=["mistranslation"])
    assert np.isclose(wide.loc["mistranslation", "copied"], 100 / 300)  # more flagged than there are errors


def test_worth_of_another_raters_marks():
    c, e = constructed(major_drop=0.0, minors=False)
    generic = np.random.default_rng(0).normal(size=(len(c.h), 1))
    elsewhere = e.assign(i=(e.i + 150) % len(c.h))                      # a rater who marks other segments
    w = er.worth(c, elsewhere, generic, 0.2, types=["mistranslation"])
    assert w["mistranslation"] < er.worth(c, e, generic, 0.2, types=["mistranslation"])["mistranslation"] - 0.2
    both = er.worth(c, [e, elsewhere], generic, 0.2, types=["mistranslation"])
    assert both["mistranslation"] > 0.3                                 # a list of annotations: one count each
    scores = er.worth_scores(c, e, generic, types=["mistranslation"])   # the sampling scores behind the savings
    assert list(scores) == ["generic signals", "mistranslation", "any major error"]
    assert all(u.shape == (len(c.h),) and (u > 0).all() for u in scores.values())
