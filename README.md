# Active Prediction-Powered Human Evaluation for Machine Translation

Code, results and paper of an L101 project (MPhil in Advanced Computer Science, University of Cambridge).

**Paper:** [`paper/paper.pdf`](paper/paper.pdf)

When machine translation systems are compared, human raters can annotate only part of the test set. The project
adapts active statistical inference (Zrnic & Candès, 2024) to this setting: segments are sampled with unequal
probabilities, set by a predictor of where the metric misjudges the differences between systems, and each
annotated segment is weighted by the inverse of its probability. On the three language pairs of WMT22 with MQM
annotations, plus two cross-year MQM pairs from WMT23 (Hebrew→English) and WMT24 (Japanese→Chinese), this design
is replayed against uniform PPI++ (Gao et al., 2026) and deterministic selection without weights (Zouhar et al.,
2025; WMT25). A second part tests whether those savings survive unequal annotation costs (time and words) and
whole-document annotation, introduces a length-free error-density predictor, and uses repeat MQM annotations
across WMT22 and WMT23 to examine how rater disagreement limits further savings.

Everything was explored, chosen and fitted on WMT22 English→German. The human scores of WMT22 Chinese→English and
English→Russian are read only by `04_test` and by `05_human_check` (for the blind check), with the predictors frozen in
`results/frozen.json`:

    sha256  60bfc421caac2d3f58275a88c685cfeb9c6d5afe377202a984761e021ab2d1cc

## Install

Python 3.13 on Linux or macOS. Use the pinned versions: cross-fitted numbers depend on the scikit-learn version,
because `GroupKFold` assigns documents to folds differently across versions.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # also installs this repository's package, ppi_mt
```

No GPU and no API are needed. No neural model is run except COMET-22 on WMT24++ en→el, whose scores are stored in
`results/comet22_wmt24pp_en-el.csv` (to recompute: `scripts/comet22_wmt24pp.py`, which needs `unbabel-comet`).

## Data

```bash
./scripts/download_data.sh           # mt-metrics-eval-v2 into data/ (0.3 GB to download, 3.4 GB on disk)
./scripts/download_wmt24pp.sh        # WMT24++ en→el into data/wmt24pp, for notebook 05 (pinned by sha256)
```

Read from the bundle (`ppi_mt/data.py`): WMT22 MQM (`en-de`, `zh-en`, `en-ru`), cross-year WMT23 `he-en` and
WMT24 `ja-zh` MQM, repeat MQM rounds 2 and 3 on WMT22 `en-de`, WMT23 `en-de` and WMT23 `zh-en`, and the other
WMT22 `en-de` metrics (`data.metric_scores`).

## Tests

```bash
python -m pytest -q                  # 51 tests, under a minute
```

## Reproduce the paper

Run the five notebooks in this order, each from top to bottom. Notebook 03 writes `results/frozen.json`, and
notebook 04 refuses to run if its sha256 is not the one above. Notebook 03 also writes
`results/ablation_rules.json` for Table 5.

```bash
for n in 01_select_or_sample 02_cost_and_documents 03_predictor 04_test 05_human_check; do
    jupyter nbconvert --to notebook --execute --inplace notebooks/$n.ipynb
done
cd paper
latexmk -pdf paper.tex                   # builds paper.pdf; needs a LaTeX installation with latexmk
python ../scripts/wordcount.py --write   # prints the word count and updates the title block (needs texcount)
```

Every number in the running text is `\val{key}` from `paper/numbers.tex`, and every results table and figure is
written by the notebooks.

| In the paper | Written by | File |
|---|---|---|
| Table 1, the five MQM test sets | `04_test` §1 | `paper/tables/tab_data.tex` |
| Table 2, strategies; Table 3, signals; Table 9, settings | typed, no result | `paper/paper.tex` |
| Table 4, Q1 replay on WMT22; Figure 1, selection bias | `04_test` §2 | `tab_replay.tex`, `fig_selection.pdf` |
| Figure 2, Q1 segment savings; Figure 3, Q2 word savings | `04_test` §3 | `fig_savings.pdf`, `fig_cost.pdf` |
| Table 5, complementarity split on WMT22 | `04_test` §4 | `tab_decomposition.tex` |
| Table 6, en→de examples; Appendix Table 13, picks & domains | `04_test` §5 | `tab_pick_examples.tex`, `tab_picks.tex` |
| Table 7, Q2 cost-aware comparison; Appendix Table 10, full savings | `04_test` §3 | `tab_cost.tex`, `tab_savings.tex` |
| Table 8, whole-document active PPI | `04_test` §6 | `tab_documents.tex` |
| Appendix Table 11, other WMT22 metrics; Table 12, coefficients | `03_predictor` | `tab_metrics.tex`, `tab_coefficients.tex` |
| Appendix Table 14, blind check on zh→en, en→ru and en→el | `05_human_check` | `tab_human_check.tex` |
| Appendix Table 15, en→el examples | `05_human_check` | `tab_examples_en_el.tex` |
| Appendix Table 16, repeat-annotation transfer (WMT22 & WMT23) | `04_test` §7 | `tab_raters.tex` |
| Numbers in the text | all five, `figures.save_numbers` | `results/numbers_*.json`, `paper/numbers.tex` |

For the blind human check (Tables 14 and 15), notebook 05 draws the blind worksheets again and verifies them
(`results/human_check_zh_en_blind.csv`, `results/human_check_en_ru_blind.csv` and `results/human_check_en_el_blind.csv`)
and evaluates the judgements (`results/human_check_zh_en.csv`, `results/human_check_en_ru.csv` and
`results/human_check_en_el.csv`), following [`docs/human_check.md`](docs/human_check.md). English→Greek comes from
WMT24++ (data: `scripts/download_wmt24pp.sh`; COMET-22: `scripts/comet22_wmt24pp.py`, which needs `unbabel-comet`).

## Layout

```
ppi_mt/          code, one module per step, each with its formula in the docstring
   data          loader for WMT22 MQM (sealed test pairs via PPI_MT_UNSEAL), cross-year MQM pairs and WMT24++ en→el
   estimator     system-difference estimate (Eq. 1), variance (Eq. 2), metric error (Eq. 3), document cluster variant
   sampling      probabilities from a score, cost-matched budgets, document aggregation, savings
   signals       four label-free generic signals per segment (length, MetricAvg, MetricVar, diversity)
   predictor     log-linear predictor (Eq. 4) for R_i and R_i / length_i, freeze, what the predictor finds
   errors        severity ratio (for other-metrics table) and repeat-annotation major-error confirmation
   evaluate      segment and whole-document replay, selection, document bootstrap, complementarity split
   agreement     blind human-check worksheets, Fisher and equal-length Mantel-Haenszel tests
   figures       numbers, tables and figures on their way into the paper
tests/           pytest checks of every module (51 tests)
notebooks/       01 select or sample · 02 cost and documents (dev) · 03 predictor and freeze ·
                 04 held-out, cross-year, cost, document and repeat evaluation · 05 blind human check
results/         cached signals, frozen predictors, blind-check CSVs, numbers and tables behind the paper
paper/           paper.tex, paper.pdf, custom.bib; numbers.tex, tables/ and figures/ written by the notebooks
docs/            human_check.md (protocol of the blind check)
scripts/         download_data.sh, download_wmt24pp.sh, comet22_wmt24pp.py, wordcount.py
```
