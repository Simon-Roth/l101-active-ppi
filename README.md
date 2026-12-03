# Active Prediction-Powered Human Evaluation for Machine Translation

Code, results and paper of an L101 project (MPhil in Advanced Computer Science, University of Cambridge).

**Paper:** [`paper/paper.pdf`](paper/paper.pdf)

When machine translation systems are compared, human raters can annotate only part of the test set. The project
adapts active statistical inference (Zrnic & Candès, 2024) to this setting: segments are sampled with unequal
probabilities, set by a predictor of where the metric is wrong about the differences between the systems, and
each annotated segment is weighted by the inverse of its probability. On the three language pairs of WMT22 with
MQM annotations, this design is replayed against uniform sampling with the metric correction (PPI++, Gao et al.,
2026) and against selecting segments without weights (Zouhar et al., 2025; WMT25). A second part asks what
limits the predictor: how much of an MQM penalty COMET-22 registers, by error type and severity, beside a second
human rater, and whether detectors of error types help.

Everything was explored, chosen and fitted on English→German. The human scores of Chinese→English and
English→Russian are read by one notebook only (`04_test`), with the predictors as frozen in
`results/frozen.json`:

    sha256  db91d8f6ce50a0d9b9f98ca7b1186bfb9782d994c36f2def9f70e17020710f13

## Install

Python 3.13 on Linux or macOS. Use the pinned versions: cross-fitted numbers depend on the scikit-learn version,
because `GroupKFold` assigns documents to folds differently across versions.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # also installs this repository's package, ppi_mt
```

No GPU and no API are needed, and no model is run: the metric scores come with the data.

## Data

```bash
./scripts/download_data.sh           # mt-metrics-eval-v2 into data/ (0.3 GB to download, 3.4 GB on disk)
```

Only WMT22, the pairs `en-de`, `zh-en` and `en-ru`, the MQM scores and annotations and the metric scores are
read (`ppi_mt/data.py`).

## Tests

```bash
python -m pytest -q                  # 64 tests, under a minute
```

## Reproduce the paper

Run the five notebooks in this order, each from top to bottom. Notebook 03 writes `results/frozen.json`, and
notebook 04 refuses to run if its sha256 is not the one above. Notebook 03 also writes
`results/ablation_rules.json`, two predictors that notebook 04 needs for the ablation in Table 5.

```bash
for n in 01_select_or_sample 02_error_types 03_predictor 04_test 05_llm_check; do
    jupyter nbconvert --to notebook --execute --inplace notebooks/$n.ipynb
done
cd paper
latexmk -pdf paper.tex               # builds paper.pdf; needs a LaTeX installation with latexmk
python ../scripts/wordcount.py --write   # prints the word count and updates the one on the title block (needs texcount)
```

The notebooks take about four minutes on a laptop and about sixteen on a small cloud machine with four cores
(notebook 03, with its bootstrap fits, takes most of it). They write every number, table and figure of the paper:
no result is typed into `paper.tex`. Numbers in the text are `\val{key}` and come from `paper/numbers.tex`.
A re-run reproduces `paper/tables/` and `paper/numbers.tex` exactly; the cached tables in `results/` can differ
in the last digits of a floating-point number between machines.

| In the paper | Written by | File |
|---|---|---|
| Table 1, the three test sets | `04_test` §1 | `paper/tables/tab_data.tex` |
| Table 2, the strategies; Table 3, the signals | typed, no result | `paper/paper.tex` |
| Table 4, the replay at both budgets | `04_test` §2 | `tab_replay.tex` |
| Figure 1, selection against full annotation | `04_test` §2 | `paper/figures/fig_selection.pdf` |
| Figure 2, the savings | `04_test` §3 | `fig_savings.pdf` |
| Table 5, the saving split into correction and sampling, with the ablation of the metric signals | `04_test` §7 | `tab_decomposition.tex` |
| Table 6, examples of what the predictor picks on en→de | `04_test` §8 | `tab_pick_examples.tex` |
| Table 7, error types and detectors on en→de | `03_predictor` §3 | `tab_types.tex` |
| Table 8, the settings; Table 9, the mapping of categories | typed; numbers from `01`, `03`, `04` | `paper/paper.tex` |
| Table 10, other metrics on en→de | `03_predictor` §7 | `tab_metrics.tex` |
| Table 11, the savings in segments, time and words | `04_test` §3 | `tab_savings.tex` |
| Table 12, what the predictor picks | `04_test` §8 | `tab_picks.tex` |
| Table 13, the language model's labels of Table 12 against human readers | `05_llm_check` §4 | `tab_llm_check.tex` |
| Table 14, error types on the held-out pairs | `04_test` §5 | `tab_types_test.tex` |
| Table 15, the coefficients | `03_predictor` §5 | `tab_coefficients.tex` |
| Table 16, what COMET-22 registers | `04_test` §4 | `tab_registered.tex` |
| Not in the paper: COMET-22 beside a second rater per error class (dropped, LOG #091) | `02_error_types` §3 | `tab_reference.tex` |
| Numbers in the text | all five, `figures.save_numbers` | `results/numbers_*.json`, `paper/numbers.tex` |

One input of Table 12 is not computed by the notebooks: the labels that a language model, used as a judge, gave
to 240 source segments (`results/predictor_labels.csv`). How the segments were drawn, the prompt and what the
judge saw are in [`docs/llm_check.md`](docs/llm_check.md); notebook 04 checks that the labels belong to the
sample it draws. Notebook 05 checks two of these labels, idiom and routine, against five native speakers of German who labelled a random 60
of the English source texts blind (`results/human_check_en_subset_blind.csv`, the file the readers were given, and
`results/human_check_en_subset.csv`, their majority labels); the texts and the rule were fixed in `docs/llm_check.md` before
the labelling.

## Layout

```
ppi_mt/          the code, one module per step, each with its formula in the docstring
   data          loader of one language pair; keeps the held-out pairs sealed (PPI_MT_UNSEAL)
   estimator     the estimate of the system differences (Eq. 1), its variance (Eq. 2), the metric error (Eq. 3)
   sampling      probabilities from a score; the annotations a sampling rule saves
   signals       four generic signals and three detectors per segment
   predictor     the log-linear predictor (Eq. 4), the freeze, and what the predictor finds
   errors        what the metric registers of each MQM error type; detectors; a second rater
   evaluate      the replay, selection, bootstrap over documents, the split of the saving
   agreement     a language model against human readers: agreement, rates at equal length, prediction-powered rates
   figures       numbers, tables and figures on their way into the paper
tests/           pytest checks of every module
notebooks/       01 select or sample (en→de) · 02 error types (en→de) · 03 predictor and freeze (en→de) ·
                 04 all three pairs; the only notebook that reads the held-out human scores ·
                 05 the language model's labels of Table 12 against human readers (Table 13)
results/         cached signals, the frozen predictors, the numbers and tables behind the paper (tracked)
paper/           paper.tex, paper.pdf, custom.bib; numbers.tex, tables/ and figures/ are written by the notebooks
docs/            llm_check.md: the LLM-as-a-judge evaluation behind Table 12 (sample, prompt, what the judge saw,
                 the check against human readers)
scripts/         download_data.sh, wordcount.py
data/            the downloaded data (not tracked)
```
