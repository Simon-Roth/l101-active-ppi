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

A large language model, used in an interactive session without a paid API. It saw only the instructions below
and the sample file: not the sampling scores, not the group of a segment, not the human or
metric scores, not the translations, and not the paper. It read the Chinese sources in Chinese. Its labels are
in `results/predictor_labels.csv`; notebook 04 joins them with the groups and writes the table of the paper.
The labels were made once and were not revised after the groups were joined.

## The instructions, verbatim

You are given source segments from a machine translation test set (English or Chinese; the target language is
German or Russian for the English sources and English for the Chinese ones). Read each segment as a translator
would and label it. You see only the source text. Label every segment on its own; do not guess what the labels
will be used for.

For each segment give:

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
context, complex, difficulty, reason`, one row per segment, all 240 segments, in the order of the ids.
