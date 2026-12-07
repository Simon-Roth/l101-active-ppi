# Blind human check of what the generic predictor picks (Appendix, Tables `tab:human-check` and `tab:examples-el`)

On English$\rightarrow$German, we inspect segments from the highest and lowest tenths of sampling scores directly (Table 6). For the two held-out pairs of WMT22 (Chinese$\rightarrow$English and English$\rightarrow$Russian) and for English$\rightarrow$Greek of WMT24++, a native speaker of each pair checked a blind sample of segments and translations to verify whether the predictor separates hard, error-prone segments from routine ones (for English$\rightarrow$Greek, source difficulty was judged by the author).

## Sample

`agreement.blind_sample` (seed 0): for each pair (`zh-en`, `en-ru` and `en-el`), 15 segments are drawn at random from the tenth of segments with the highest sampling scores of the frozen generic predictor and 15 from the tenth with the lowest (30 segments per pair). Each segment is shown with two system outputs chosen without human scores (the systems with the highest and lowest COMET-22 scores on that segment, for English$\rightarrow$Greek among the outputs that pass `data.output_ok`, see below, placed in random order as `translation_a` and `translation_b`). The 30 rows are shuffled and written to:

- `results/human_check_zh_en_blind.csv`
- `results/human_check_en_ru_blind.csv`
- `results/human_check_en_el_blind.csv`

None of the files holds sampling scores, tenths, system names or human scores.

## Instructions to the native speakers

The native speakers of Chinese and Russian gave the judgements in person, in a one-to-one session with the author. The native speaker of Greek received the same instructions in writing, with the remark that names, usernames, hashtags, links and emoji may rightly stay as they are, and filled in the sheet alone. The instructions were: read each source segment together with `translation_a` and `translation_b`, one row at a time, and give two binary (1/0) judgements and a short note:

- `hard_source` (1/0): 1 if the source segment is difficult to translate reliably (idioms, colloquialisms, specialised terminology, proper names needing domain knowledge, missing context or dense multi-clause syntax); 0 if it is a plain or routine utterance (greeting, stock customer-service reply, simple everyday statement). For English$\rightarrow$Greek, this judgement was made by the author, blind to the tenth of each row.
- `major_error` (1/0): 1 if at least one of the two translations contains a clear meaning error (mistranslation, omission, addition, untranslated fragment or severe grammatical breakdown that obscures meaning); 0 if both translations convey the meaning adequately (error-free or only minor stylistic differences).
- `note`: which translation has the error (A, B or A and B) and why, and what makes a difficult source difficult.

The completed judgements are stored in `results/human_check_zh_en.csv`, `results/human_check_en_ru.csv` and `results/human_check_en_el.csv`. The short notes were condensed by an LLM for readability, in the same form for the three pairs (the Greek notes give no reasons for source difficulty, which the author judged).

## Analysis

Notebook 05 (`notebooks/05_human_check.ipynb`) draws the blind samples again, verifies that they match the blind worksheets, joins the labels, and compares the rates in the highest and lowest tenths by a two-sided Fisher exact test and by a Mantel--Haenszel test stratified by segment length (`agreement.at_equal_length`, bins of 5 words for English and 15 characters for Chinese). For the two WMT22 pairs, it also measures observed agreement between the speaker's `major_error` flag and whether MQM marked a major error in either shown translation; English$\rightarrow$Greek has no MQM ratings. The example table for English$\rightarrow$Greek (`tab_examples_en_el.tex`) shows eight short segments of the blind sample, chosen by the author, as Table 6 does for English$\rightarrow$German.

## Data and metric for English$\rightarrow$Greek

The WMT22 pairs come from the same data and COMET-22 scores as the rest of the paper (Section 4). English$\rightarrow$Greek comes from WMT24++ (`en-el_GR`; Deutsch et al., 2025), which is not part of that data:

- **Data** (`data.load_wmt24pp`, files pinned by sha256 in `scripts/download_wmt24pp.sh`): the eight MT systems; segments that are not the canary and not flagged as bad sources, with at most 40 words and at least three content words (606 segments), close in length to English$\rightarrow$Russian.
- **Metric**: COMET-22 (`wmt22-comet-da`) against the post-edited reference (`posteditA`), computed by `scripts/comet22_wmt24pp.py` (`results/comet22_wmt24pp_en-el.csv`), because the bundle stores no COMET-22 scores for WMT24++.
- **Shown outputs**: the highest- and lowest-scoring among the outputs that pass `data.output_ok` (not empty, not a copy of the source, mostly Greek, no lost-emoji placeholder, plausible length), so that a broken output cannot decide a judgement. The predictor still uses all eight outputs.
