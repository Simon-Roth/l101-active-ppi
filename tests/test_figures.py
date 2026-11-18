"""Numbers and tables reach the paper through files."""
import pandas as pd

from ppi_mt import figures


def test_numbers_and_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(figures, "PAPER", tmp_path)
    figures.save_numbers({"saving-generic": "16.0"}, "a")
    figures.save_numbers({"n-segments": "1,315", "gain": "-1.1", "no-gain": "-0.0"}, "b")
    tex = (tmp_path / "numbers.tex").read_text()
    assert r"\csname val@saving-generic\endcsname{16.0}" in tex and "val@n-segments" in tex
    assert r"val@gain\endcsname{$-$1.1}" in tex and r"val@no-gain\endcsname{0.0}" in tex      # signs for running text
    figures.save_table(pd.DataFrame({"x": ["1"]}, index=["row"]), "tab_test")
    assert "toprule" in (tmp_path / "tables" / "tab_test.tex").read_text()
    assert (tmp_path / "results" / "tab_test.csv").exists()
