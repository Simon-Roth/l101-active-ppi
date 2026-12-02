#!/usr/bin/env python3
"""Count the words of paper/paper.tex.

Counted: the abstract and the main text (Introduction to Conclusion), section by section. Not counted: tables,
figures and their captions (reported separately), displayed equations, the references and the appendix.
A number (\\val{key}) and an inline formula count as one word each. A citation is counted twice over: as one
word, and as the three to four words it prints ("Zouhar et al., 2025"). texcount counts a citation, a \\ref
and an inline formula as no word, and headings not at all, so its count is lower.

The table printed here is a cautious count. The count that the paper states follows the department's definition
for project reports: the main text without the abstract, with the captions of the main-text floats and the
footnotes, as texcount counts them (texcount -sum=1,0,1 on the paper with the abstract removed; headings,
formulas, references and the appendix are not counted). It is printed below the table when texcount is installed,
together with texcount's count of abstract and main text and the number of words in headings.

    python scripts/wordcount.py            print the table
    python scripts/wordcount.py --write    also write paper/wordcount.tex, from which the title block of the
                                           paper prints "Word count" (texcount if installed, else the first column)
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "paper" / "paper.tex"
tex = re.sub(r"(?<!\\)%.*", "", path.read_text(encoding="utf-8"))
body = tex.split(r"\begin{document}")[1].split(r"\bibliography")[0]
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S).group(1)
main = body.split(r"\end{abstract}")[1]
captions = re.findall(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", main, re.S)
main = re.sub(r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}", " ", main, flags=re.S)
CITE = r"\\cite[a-z]*\*?(\[[^\]]*\])*\{[^}]*\}"


def words(text: str, per_citation: int) -> int:
    text = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", text, flags=re.S)
    text = re.sub(CITE, " cite " * per_citation, text)
    text = re.sub(r"\\(val|ref|label)\{[^}]*\}", " 0 ", text)
    text = re.sub(r"\$[^$]*\$", " x ", text)
    text = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\[A-Za-z]+\*?(\[[^\]]*\])?", " ", text)
    return len([w for w in re.sub(r"[{}~]", " ", text).split() if re.search(r"[A-Za-z0-9]", w)])


rows = [("Abstract", abstract)]
rows += [(re.match(r"\\section\{([^}]*)\}", part).group(1), part)
         for part in re.split(r"(?=\\section\{)", main) if part.startswith(r"\section{")]
print(f"{'':42s}{'citation = 1 word':>18s}{'citation as printed':>21s}")
total = [0, 0]
for name, text in rows:
    one, printed = words(text, 1), words(text, 4)
    if name != "Abstract":
        total = [total[0] + one, total[1] + printed]
    print(f"{name[:40]:42s}{one:18d}{printed:21d}")
a1, a4 = words(abstract, 1), words(abstract, 4)
print(f"{'Main text':42s}{total[0]:18d}{total[1]:21d}")
print(f"{'Main text and abstract':42s}{total[0] + a1:18d}{total[1] + a4:21d}")
print(f"{'Captions (not included above)':42s}{sum(words(c, 1) for c in captions):18d}")
stated = total[0] + a1
if shutil.which("texcount"):
    out = subprocess.run(["texcount", "-1", "-sum=1,0,0", path.name], cwd=path.parent, capture_output=True, text=True).stdout
    print(f"{'texcount, abstract and main text':42s}{int(re.match(r'\d+', out.strip()).group(0)):18d}")
    # the department's definition: no abstract; captions of the main-text floats and footnotes included
    full = path.read_text(encoding="utf-8")
    cut = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", full, flags=re.S)
    tmp = path.parent / "_wordcount_noabstract.tex"
    tmp.write_text(cut, encoding="utf-8")
    try:
        out = subprocess.run(["texcount", "-1", "-sum=1,0,1", tmp.name], cwd=path.parent, capture_output=True, text=True).stdout
        heads = subprocess.run(["texcount", "-1", "-sum=0,1,0", tmp.name], cwd=path.parent, capture_output=True, text=True).stdout
    finally:
        tmp.unlink()
    stated = int(re.match(r"\d+", out.strip()).group(0))
    print(f"{'department: main text, captions, footnotes':42s}{stated:18d}   (stated in the paper)")
    print(f"{'  headings, not included':42s}{int(re.match(r'\d+', heads.strip()).group(0)):18d}")
if "--write" in sys.argv:
    (path.parent / "wordcount.tex").write_text(
        "% Written by scripts/wordcount.py --write. Do not edit.\n"
        f"\\newcommand{{\\wordcount}}{{{stated:,}}}\n", encoding="utf-8")
    print("written: paper/wordcount.tex")
