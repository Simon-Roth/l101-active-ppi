"""The loader: what is kept, the seal on the test pairs, the error annotations of the development pair."""
import numpy as np
import pytest

from ppi_mt import data


def test_development_pair_loads_in_full():
    c = data.load("en-de")
    assert c.h.shape == c.m.shape == c.outputs.shape == (1315, 14)      # the counts of Gao et al. (2026), Table 1
    assert not any(s.startswith("ref") for s in c.systems)
    assert c.h.max() <= 0 and np.isfinite(c.m).all()
    assert len(c.source) == len(c.doc) == len(c.domain) == 1315 and (c.words > 0).all()


def test_test_pairs_are_sealed(monkeypatch):
    monkeypatch.delenv("PPI_MT_UNSEAL", raising=False)
    for lp, shape in [("zh-en", (1875, 14)), ("en-ru", (1315, 15))]:
        c = data.load(lp)
        assert c.sealed and c.h is None and c.m.shape == shape
        with pytest.raises(PermissionError):
            data.mqm_errors(c)


def test_errors_add_up_to_the_scores():
    c = data.load("en-de")
    e = data.mqm_errors(c)
    total = np.zeros(c.h.shape)
    np.add.at(total, (e.i.to_numpy(), e.s.to_numpy()), e.penalty.to_numpy())
    assert np.mean(np.isclose(-total, c.h)) > 0.99                      # a handful of scores were capped by WMT
    assert set(e.severity) == {"major", "minor"}
    assert {"mistranslation", "untranslated", "omission", "addition"} <= set(e.type)
    assert all(e.text.str.len() >= 0)


def test_scores_of_an_annotation_round_are_minus_the_penalties():
    c = data.load("en-de")
    assert np.mean(np.isclose(data.mqm_scores(c, 1), c.h)) > 0.99       # the official scores, rebuilt
    second = data.mqm_scores(c, 2)                                      # the same translations, another rater
    assert second.shape == c.h.shape and second.max() <= 0 and not np.allclose(second, c.h)
    assert np.corrcoef(second.mean(0), c.h.mean(0))[0, 1] > 0.9         # the two raters agree about the systems


def test_another_metric_of_the_bundle():
    c = data.load("en-de")
    assert np.array_equal(data.metric_scores(c, data.METRIC), c.m)
    chrf = data.metric_scores(c, "chrF-refA")
    assert chrf.shape == c.m.shape and np.isfinite(chrf).all() and not np.allclose(chrf, c.m)
    names = data.metric_names("en-de")
    assert data.METRIC in names and "chrF-refA" in names and "COMETKiwi-src" in names
    assert not any(name.endswith("-refB") for name in names)            # one reference only


def test_cross_year_pairs_load_without_canary():
    he = data.load("he-en", year="wmt23", metric="COMET-refA")
    assert he.year == "wmt23" and he.h.shape == (820, 12) and (he.words > 0).all()
    ja = data.load("ja-zh", year="wmt24", metric="COMET-22-refA")
    assert ja.year == "wmt24" and ja.h.shape == (559, 14) and "canary" not in set(ja.domain)
    assert ja.words.mean() > 50                                          # Japanese counted in characters


@pytest.mark.skipif(not data.WMT24PP.exists(), reason="run ./scripts/download_wmt24pp.sh first")
def test_wmt24pp_english_greek_lines_kept():
    raw = data.wmt24pp_raw()
    assert len(raw["source"]) == len(raw["reference"]) == len(raw["doc"]) == 998
    assert all(len(v) == 998 for v in raw["outputs"].values()) and len(raw["outputs"]) == 8
    keep = data.wmt24pp_keep(raw)
    assert len(keep) == 606 and 0 not in keep                           # line 0 is the canary
    assert max(len(raw["source"][i].split()) for i in keep) <= data.MAX_WORDS


def test_output_checks():
    assert data.output_ok("A cat sat on the mat.", "Μια γάτα κάθισε στο χαλί.")
    assert not data.output_ok("A cat sat on the mat.", "A cat sat on the mat.")         # a copy
    assert not data.output_ok("A cat sat on the mat.", "一只猫坐在垫子上。")             # not Greek
    assert not data.output_ok("A cat sat on the mat.", "")                              # empty
    assert not data.output_ok("A cat sat on the mat.", "Μια γάτα. " * 20)               # far too long
    assert not data.output_ok("A cat sat on the mat 🐈", "Μια γάτα κάθισε στο χαλί <binary data, 1 bytes>")
    assert data.output_ok("Down again http://example.com/a/very/long/link/to/a/news/story/about/it", "Έπεσε πάλι.")
    c = data.Campaign(lp="en-el", systems=["x", "y"], seg=np.arange(1), h=None, m=np.zeros((1, 2)), doc=np.array(["d"]),
                      domain=np.array(["social"]), source=["A cat sat on the mat."],
                      outputs=np.array([["Μια γάτα κάθισε στο χαλί.", "A cat sat on the mat."]], dtype=object))
    assert data.outputs_ok(c).tolist() == [[True, False]]
    assert data.content_words("@user #tag http://x.y hello there friend") == ["hello", "there", "friend"]
