"""The label-free signals on a small hand-made campaign."""
import numpy as np

from ppi_mt import signals as sg
from ppi_mt.data import Campaign


def tiny(lp="en-de"):
    source = ["The red house has 12 windows .", "She opened the door ."]
    outputs = np.array([["Das rote Haus hat 12 Fenster .", "Das rote house hat Fenster .", "Das Haus ."],
                        ["Sie öffnete die Tür .", "Sie öffnete die Tür .", "Sie öffnete die Tür ."]], dtype=object)
    m = np.array([[0.9, 0.6, 0.3], [0.8, 0.8, 0.8]])
    return Campaign(lp=lp, systems=["a", "b", "c"], seg=np.arange(2), h=None, m=m, doc=np.array(["d1", "d2"]),
                    domain=np.array(["news", "news"]), source=source, outputs=outputs)


def test_per_translation():
    t = sg.per_translation(tiny())
    assert t["kept"][0].tolist() == [0, 1, 0]                           # "house" is left untranslated by system b
    assert t["rel_length"][0, 2] < 0 and np.allclose(t["rel_length"][1], 0)


def test_signals():
    s = sg.signals(tiny())
    assert list(s.columns) == sg.GENERIC + sg.DETECTORS
    assert s.length.tolist() == [7, 5]
    assert np.isclose(s.spread[1], 0) and np.isclose(s.diversity[1], 0) and s.diversity[0] > 0.1
    assert s.copied[0] > 0 and s.shortened[0] > 0


def test_chinese_sources_are_counted_in_characters():
    c = tiny("zh-en")
    c.source = ["红房子有12扇窗户", "她打开了门"]
    c.outputs[0, 1] = "The red 房子 has windows ."
    assert c.words.tolist() == [9, 5]
    assert sg.per_translation(c)["kept"][0].tolist() == [0, 2, 0]


def test_normal_scores():
    x = np.array([3.0, 1.0, 2.0, 10.0])
    z = sg.normal_scores(x)
    assert np.argsort(z).tolist() == np.argsort(x).tolist() and np.isclose(z.sum(), 0)
    assert sg.normal_scores(np.column_stack([x, -x])).shape == (4, 2)
