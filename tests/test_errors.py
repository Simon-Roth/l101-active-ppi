"""MQM error registration, severity ratio, shares, worth and rater confirmation on a constructed campaign."""
import numpy as np
import pandas as pd

from ppi_mt import errors as er
from ppi_mt.data import Campaign


def constructed(N=300, S=4, seed=0, major_drop=0.2, minors=True):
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


def test_registered_and_severity_ratio():
    c, e = constructed()
    t = er.registered(c, e)
    assert t.loc[("major", "mistranslation"), "n"] == 100 and t.loc[("minor", "style"), "n"] == 100
    r = er.severity_ratio(c, e)
    assert np.isclose(r["ratio MQM"], 5) and np.isclose(r["ratio metric"], 2, atol=0.05)
    boot = er.severity_ratio(c, e, reps=50)
    assert boot["ratio metric lo"] <= r["ratio metric"] <= boot["ratio metric hi"]


def test_critical_errors_count_as_major():
    c, e = constructed()
    first = e.index[e.severity == "major"][:10]
    e.loc[first, "severity"] = "critical"
    t = er.registered(c, e)
    assert ("critical", "mistranslation") not in t.index and t.loc[("major", "mistranslation"), "n"] == 100


def test_shares_and_worth_of_another_raters_marks():
    c, e = constructed(major_drop=0.0, minors=False)
    s = er.shares(c, e)
    assert np.isclose(s.loc["any major error", "segments"], 1 / 3)
    assert np.isclose(s.loc["any major error", "error"], 3 / 4, atol=0.01)
    generic = np.random.default_rng(0).normal(size=(len(c.h), 1))
    elsewhere = e.assign(i=(e.i + 150) % len(c.h))
    w_own = er.worth(c, e, generic, 0.2)
    w_oth = er.worth(c, elsewhere, generic, 0.2)
    assert w_own["any major error"] > w_oth["any major error"] + 0.2
    w_both = er.worth(c, [e, elsewhere], generic, 0.2)
    assert w_both["any major error"] > 0.3


def test_how_often_another_annotation_confirms_a_major_error():
    c, e = constructed()
    half = e[(e.severity != "major") | (e.i % 2 == 0)]
    none = e[e.severity != "major"]
    t = er.confirmed(c, e, {"B": half, "C": none}, reps=200)
    assert np.isclose(t.loc["B", "share"], 0.5) and t.loc["C", "share"] == 0 and np.isclose(t.loc["none", "share"], 0.5)
    same = er.confirmed(c, e, {"B": e}, reps=50)
    assert same.loc["B", "share"] == 1 and same.loc["none", "share"] == 0
