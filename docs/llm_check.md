# The LLM-as-a-judge evaluation of what the predictor picks (paper, appendix Table 12)

The paper asks whether the generic predictor gives high sampling scores to the kind of segment on which a metric
is likely to be wrong. Besides the check with the MQM annotations (notebook 04, §8), a language model judged a
sample of source segments: an LLM-as-a-judge evaluation in the sense of Zheng et al. (2023), with single-item
grading against a fixed list of questions. This file records the sample, the judge, the prompt and what the judge
saw.

## The sample

`predictor.extremes` (seed 0): for each of the three language pairs, 40 segments drawn at random from the tenth
of segments with the highest sampling score of the frozen generic predictor and 40 from the tenth with the
lowest. The 240 source segments were shuffled and written to `results/predictor_sample.csv` (columns `id`,
`pair`, `segment`, `source`) by notebook 04. The file holds no score and does not say from which tenth a segment
comes.

## The judge

A large language model (Opus 5.5), used in separate sessions. It saw only the instructions below
and the sample file: not the sampling scores, not the group of a segment, not the human or
metric scores, not the translations, and not the paper. It read the Chinese sources in Chinese. Its labels are
in `results/predictor_labels.csv`; notebook 04 joins them with the groups and writes the table of the paper.
The labels were made once and were not revised after the groups were joined.

## The instructions, verbatim

You are given a source segment from a machine translation test set (English or Chinese; the target language is
German or Russian for the English sources and English for the Chinese ones). Read a segment as a translator
would and label it. You see only the source text. Label every segment on its own; do not guess what the labels
will be used for.

For a segment give:

- `complete` (1/0): 1 if the segment is one or more complete grammatical sentences; 0 if it is a fragment, a
  heading or title, a list item, a product listing or a string of keywords.
- `routine` (1/0): 1 if it is a stock phrase or a plain routine statement of the kind a translation system has
  seen many times (a greeting, thanks, an apology, a standard customer-service sentence, a simple one-step
  instruction, a plain factual statement in everyday words).
- `names` (1/0): 1 if it contains proper names, brands, product names or titles of works.
- `terms` (1/0): 1 if it contains specialised terminology or jargon (technical, legal, medical, sports,
  commerce, politics).
- `idiom` (1/0): 1 if it contains an idiomatic, figurative, colloquial or slang expression whose word-for-word
  translation would be wrong or odd.
- `nonstandard` (1/0): 1 if the writing is non-standard: typos, missing punctuation or spaces, run-on
  sentences, emoji, placeholders, mixed languages.
- `context` (1/0): 1 if the segment cannot be translated correctly without context from outside it (an
  ambiguous reference, an ellipsis, an unclear speaker or object).
- `complex` (1/0): 1 if it is long or syntactically complex (several clauses, a long enumeration).
- `difficulty` (1, 2 or 3): 1 = easy, a competent system will almost surely translate it correctly; 2 = medium;
  3 = hard, there are several plausible ways to get it wrong.
- `reason`: at most twelve words on what makes it easy or hard.

Write the result as a CSV file with the columns `id, complete, routine, names, terms, idiom, nonstandard,
context, complex, difficulty, reason`, one row per segment.

## Check against human readers (fixed before any human label was made)

The labels of the language model are checked against blind human readers on the English sources; en→de and en→ru
share their sources, so one check covers both pairs. The Chinese sources of zh→en are not checked unless a reader of
Chinese labels them in the same way.

**Texts.** The distinct English sources of the judged en→de and en→ru segments (142), without the eight of the
examples table, which the author has seen with their tenth: 134 texts, 66 from the tenth with the highest sampling
scores and 68 from the tenth with the lowest. Of these, a random 30 from each tenth are labelled: within each tenth
the texts are sorted by their source text and 30 are drawn with `numpy.random.default_rng(0).choice` (highest tenth
first), and the 60 are then shuffled with `pandas.DataFrame.sample(frac=1, random_state=0)`. The file
`results/human_check_en_subset_blind.csv` holds only a running number and the source text: no pair, segment number,
tenth or label.

**Readers and instructions.** Five native speakers of German label the 60 texts one at a time from the blind file,
with the definitions of `idiom` and `routine` from the prompt above, without any other tool and without seeing
`results/predictor_labels.csv`. No reader sees the tenth or the language model's labels of any single text. Each
text takes, for each label, the value that the majority of the five give (at least three of five). The majority
labels are written to `results/human_check_en_subset.csv` and not changed afterwards. Difficulty is not checked and is not
used as evidence.

**Statistics.** For each of the two labels: percent agreement and Scott's π between the readers' majority and the language model
on the 60 texts, with 95% bootstrap intervals (2,000 resamples of texts, seed 0). The rate of a label in a tenth is
estimated as in prediction-powered inference for a mean (Angelopoulos et al., 2023): the language model's rate over
all texts of that tenth among the 134, plus the mean of (majority label minus model label) over the labelled texts of
that tenth; its variance is the variance of the model's labels over the tenth divided by their number, plus the
variance of the differences divided by the number of labelled texts. The difference between the two tenths gets a
95% normal interval from the sum of the two variances.

**Rule.** A label is named as a property of what the predictor picks only if (a) the language model's labels differ
between the two tenths at equal length on the 134 texts (texts binned by length in steps of five words, the tenth
permuted within each bin, 20,000 permutations, seed 0, p < 0.05), (b) the 95% interval of the prediction-powered
difference between the tenths excludes zero, and (c) both differences have the same sign.

## Added after the labelling

Notebook 05 (`notebooks/05_llm_check.ipynb`) carries out the check above. It recomputes the two tenths, the 134
texts and the draw of the 60, and checks them against `results/human_check_en_subset_blind.csv`; it joins the
readers' majority labels by running number and source text, computes the statistics and applies the rule. It writes the
appendix table `paper/tables/tab_llm_check.tex` and its numbers under keys that start with `llmcheck`. Three details
that the text above leaves open are fixed there: the 30 texts drawn from a tenth keep their sorted order before the
60 are shuffled; the variances divide by the number of texts, as in Algorithm 1 of Angelopoulos et al. (2023); and
the permutation test is two-sided around the mean of the difference under the permutations, which is not zero when
the tenths differ in length within a bin.

Three of the 60 texts had been shown to the author with their tenth before the labelling, among seven candidates
for the examples table that the paper does not show; for some of these candidates the language model's difficulty and
its short reason had been shown as well. The notebook therefore also reports the statistics and the
rule without these seven texts: 127 texts, of which 57 are labelled. The rule above, on the 134 texts, decides;
the second result is printed by the notebook and saved in `results/tab_llm_check.csv`, and both labels meet the
rule there too.
