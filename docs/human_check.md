# Blind human check of what the generic predictor picks on the held-out pairs (Appendix, Table `tab:human-check`)

On English$\rightarrow$German, we inspect segments from the highest and lowest tenths of sampling scores directly (Table 6). For the two held-out pairs of WMT22 (Chinese$\rightarrow$English and English$\rightarrow$Russian), a native speaker of each pair checked a blind sample of segments and translations to verify whether the predictor separates hard, error-prone segments from routine ones.

## Sample

`agreement.blind_sample` (seed 0): for each held-out pair (`zh-en` and `en-ru`), 15 segments are drawn at random from the tenth of segments with the highest sampling scores of the frozen generic predictor and 15 from the tenth with the lowest (30 segments per pair). Each segment is shown with two system outputs chosen without human scores (the systems with the highest and lowest COMET-22 scores on that segment, placed in random order as `translation_a` and `translation_b`). The 30 rows are shuffled and written to:

- `results/human_check_zh_en_blind.csv`
- `results/human_check_en_ru_blind.csv`

Neither file holds sampling scores, tenths, system names or MQM scores.

## Instructions to the native speakers

Each native speaker gave the judgements in person, in a one-to-one session with the author, and the short notes were then condensed by an LLM for readability. The instructions were: read each source segment together with `translation_a` and `translation_b`, one row at a time, and give two binary (1/0) judgements and a short note:

- `hard_source` (1/0): 1 if the source segment is difficult to translate reliably (idioms, colloquialisms, specialised terminology, proper names needing domain knowledge, missing context or dense multi-clause syntax); 0 if it is a plain or routine utterance (greeting, stock customer-service reply, simple everyday statement).
- `major_error` (1/0): 1 if at least one of the two translations contains a clear meaning error (mistranslation, omission, addition, untranslated fragment or severe grammatical breakdown that obscures meaning); 0 if both translations convey the meaning adequately (error-free or only minor stylistic differences).

The completed judgements are stored in `results/human_check_zh_en.csv` and `results/human_check_en_ru.csv`.

## Analysis

Notebook 05 (`notebooks/05_human_check.ipynb`) recomputes the blind sample, verifies that it matches the blind worksheets, joins the speakers' labels, and compares the rates in the highest and lowest tenths by a two-sided Fisher exact test and by a Mantel--Haenszel test stratified by segment length (`agreement.at_equal_length`, bins of 5 words for English and 15 characters for Chinese). It also measures observed agreement between the speaker's `major_error` flag and whether MQM marked a major error in either shown translation.
