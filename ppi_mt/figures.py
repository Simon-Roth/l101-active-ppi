"""Numbers, tables and figures on their way into the paper.

No result is typed into paper.tex by hand. A notebook passes its numbers to `save_numbers`, and the text uses
them as \\val{key}; tables are written by `save_table` and included with \\input; figures are written by `save`.
"""
import json
import re

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from ppi_mt import PAPER, RESULTS

COLUMN, PAGE = 3.03, 6.3          # widths in inches of one column and of the page in the ACL style

# Colours: three series colours that stay apart for colour-blind readers (checked with a palette validator), each
# paired with its own marker so that the figures also work in grey; text and axes in ink, never in a series colour.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e2e1dc"

matplotlib.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "legend.frameon": False, "figure.dpi": 150,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "grid.color": GRID, "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def escape(text: str) -> str:
    """A piece of running text made safe for LaTeX."""
    for char in "&%$#_{}":
        text = text.replace(char, "\\" + char)
    return text.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")


def signed(value: str) -> str:
    """The text of a number as LaTeX prints it in running text: a leading sign becomes a proper plus or minus
    sign, and a negative zero ("-0.0") loses its sign."""
    if re.fullmatch(r"[-+]0(\.0+)?", value):
        return value[1:]
    return f"${value[0]}${value[1:]}" if re.match(r"[-+][\d.]", value) else value


def save_numbers(numbers: dict, name: str) -> None:
    """Store {key: text} of one notebook in results/numbers_<name>.json and rebuild paper/numbers.tex from all
    such files, so that \\val{key} prints the text (paper.tex defines \\val and flags a missing key). Keys are
    lower-case words joined by hyphens."""
    RESULTS.mkdir(exist_ok=True)
    content = json.dumps({k: str(v) for k, v in numbers.items()}, indent=1, ensure_ascii=False)
    (RESULTS / f"numbers_{name}.json").write_text(content + "\n", encoding="utf-8")
    merged = {}
    for file in sorted(RESULTS.glob("numbers_*.json")):
        for key, value in json.loads(file.read_text(encoding="utf-8")).items():
            assert key not in merged, f"number {key!r} is written by two notebooks"
            merged[key] = value
    lines = ["% Written by ppi_mt.figures.save_numbers from results/numbers_*.json. Do not edit."]
    lines += [rf"\expandafter\def\csname val@{k}\endcsname{{{signed(v)}}}" for k, v in sorted(merged.items())]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_table(table: pd.DataFrame, name: str, index: bool = True, column_format: str = None) -> None:
    """Write a table of ready-made cells to paper/tables/<name>.tex (booktabs) and to results/<name>.csv."""
    (PAPER / "tables").mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv", index=index)
    tex = table.to_latex(index=index, escape=False, column_format=column_format, multicolumn_format="c")
    (PAPER / "tables" / f"{name}.tex").write_text(tex, encoding="utf-8")


def save_tex(lines: list, name: str) -> None:
    """Write a table that was put together line by line to paper/tables/<name>.tex."""
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(fig: plt.Figure, name: str) -> None:
    """Write a figure to paper/figures/<name>.pdf."""
    (PAPER / "figures").mkdir(exist_ok=True)
    fig.savefig(PAPER / "figures" / f"{name}.pdf")
