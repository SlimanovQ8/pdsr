# Contribution 1 on sentences: analysis plan (Phase 16b, part 1)

Written and committed on 8 November 2026, before any sentence recording is decoded by the unadapted recognisers.
Every setting below is also in `c1_sentences_config.json`, which the analysis script reads. If anything changes after
this commit, the change, its date and its reason go in the deviation log at the end of this file.

## In plain words

Chapter 5 built a confusion graph from the mistakes that two off-the-shelf recognisers (Whisper-medium and
wav2vec2-large, no adaptation) made on this speaker's single words. For example, if *now* was heard as *no*, the graph
has an edge from *now* to *no*. This analysis asks whether the same confusions come back when the words are said
inside sentences, and counts the kinds of mistake that only sentences can have: two words heard as one (a merge), one
word heard as two (a split), and a sound that moves from one word to its neighbour (a boundary shift).

It uses only the training and development sentence recordings. The test partition is not decoded and no test output is
read, so this analysis is not a contact with the test set and adds no row to the test-set log.

## Why the unadapted recognisers, not the sentence model

Phase 16b in `EXTENSION_PLAN.md` planned to use the outputs that Phase 16 already produced. Those outputs come from the
adapted sentence model, which makes very few mistakes: on the 28 real development sentences D1 made 8, 12 and 8 word
errors on the three seeds of the chosen data, and the test showed one error repeated in all four runs. That is too few
to compare with a graph of 2,156 edges. The graph itself was built from the mistakes of the two unadapted recognisers,
so the matched comparison decodes the sentence recordings with the same two recognisers at the same settings. The
sentence model's own development errors are still listed, as a description only (Q4).

## Data

- `data/processed_sentences`, splits `train` (192 recordings, 640 words) and `dev` (28 recordings, 92 words): 220
  recordings, 732 reference words, all 60 sentence texts (44 texts with four recordings, 13 with three, 2 with two,
  1 with one), 667.9 seconds of audio.
- The files are used as they are (16 kHz mono, leading and trailing silence removed), with no peak normalisation, as in
  the word zero-shot runs that built the graph.
- Single words for Q3: the saved zero-shot outputs on the training and development word recordings
  (`runs/whisper_medium_zeroshot_1337/` and `runs/wav2vec2_large_zeroshot_1337/`, `predictions_train.jsonl` and
  `predictions_dev.jsonl`), the same files the graph was built from.
- Frozen inputs, with their SHA-256 in the config: `reports/contribution1/confusion_graph.json` (183 rows, 2,156 edges),
  `reports/contribution1/confusion_pairs.jsonl` (1,190 rows) and `analysis/contribution1/vocab_phonemes.json`. The
  graph is not rebuilt, and `build_confusion_graph.py` is not imported, because importing it would rewrite the graph.

## Step 2: decoding

Six commands, one at a time, with no other GPU job running:

1. Software check: `pdsr eval --config configs/whisper_medium_zeroshot.yaml --split dev --runs runs/zeroshot_recheck`
   and the same for `configs/wav2vec2_large_zeroshot.yaml`. They decode the 80 development words again with today's
   software. Each output is compared with the saved `predictions_dev.jsonl` of the same recogniser, after the text
   preparation below, and the number that differ is reported. Nothing is changed because of it: the graph stays as
   built.
2. `pdsr eval --config configs/whisper_medium_zeroshot_sentences.yaml --split train`, then
   `pdsr eval --run runs/whisper_medium_zeroshot_sentences_1337 --split dev`.
3. The same two commands for `configs/wav2vec2_large_zeroshot_sentences.yaml`.

The two sentence configs are copies of the word zero-shot configs with only `run_id` and `processed_dir` changed:
Whisper-medium with language `en`, beam 5, no sampling and at most 128 new tokens; wav2vec2-large-960h with greedy CTC;
`pdsr/evaluate.py` unchanged. Expected time on the RTX 2070 Super: about 15 to 20 minutes in all. A command that is
interrupted is restarted from zero and the interruption is logged here.

## Text preparation

The same for every hypothesis in this analysis, sentences and single words alike:

1. Hyphens become spaces.
2. Digit tokens that stand for a vocabulary number become the word: 1 to 10, 20 and 50 (for example *3* becomes
   *three*), and *1st* becomes *first*. Any other token with digits is left to the next step, which removes the digits,
   as in Chapter 5. The number of tokens changed by this step is reported.
3. The Chapter 5 normaliser (`reranker.norm`): lowercase, every character other than a to z, the apostrophe and the
   space becomes a space, and spaces are collapsed.

A word is correct only if the hypothesis has exactly the same spelling after these steps, as in Chapter 5. Words with
the same pronunciation but a different spelling (for example *right* for *write*) therefore count as substitutions;
Q1 reports how many there are and the result without them.

## Phonemes and distance

- Hypothesis tokens: `reranker.text_phonemes` (the first CMUdict pronunciation with stress digits removed, otherwise
  the rule-based fallback). It gives the same phonemes as the graph builder on all 1,188 non-empty single-word errors
  (checked on 8 November 2026).
- Vocabulary words: `phoneme_distance.word_phonemes`.
- Distance: `phoneme_distance.phoneme_distance`, the weighted edit distance of Chapter 5 divided by the longer length.
- Targets of a hypothesis token: its three nearest vocabulary words, kept if the distance is at most 0.65, with ties
  broken alphabetically. This is exactly how the graph builder turned each single-word mistake into edges.

## Alignment and error types

Each reference sentence is aligned with its normalised hypothesis by `jiwer.process_words` (jiwer 4.0.0), the standard
word alignment behind WER. Substitution chunks are paired word by word in order. An empty hypothesis makes every
reference word a deletion. Then, going through the reference words from left to right, each substituted word is
tested in this order, and the first rule that holds is used; each deleted or inserted word is used at most once.

- **Merge** (two words heard as one): word *i* is replaced by token *h*, and a neighbouring reference word *j* (the
  one before, then the one after) is deleted. It is a merge if the distance from *h* to the phonemes of the two words
  joined in order is at most 0.65 and lower than the distance from *h* to either word alone. Example: *bigscreen* for
  *big screen* (distance 0).
- **Split** (one word heard as two): word *i* is replaced by token *h*, and a token *g* next to *h* (the one before,
  then the one after) is inserted. It is a split if the distance from the joined phonemes of *h* and *g* to word *i* is
  at most 0.65 and lower than the distance of either token alone.
- **Boundary shift**: a substitution that is not part of a merge or split, where adding the last phoneme of the previous
  reference word at the start of word *i*, or the first phoneme of the next reference word at its end, brings it closer
  to *h* (lower distance, and at most 0.65). For example, *snow* for *now* after *is*.
- Everything else is a plain substitution, deletion or insertion.

These are rules on text, not listening judgments. They miss merges whose output does not sound like the joined words:
*time* for *thanks no*, seen in the development check, is not a merge under this rule (distance 0.8).

## Q1 (primary): do the single-word confusions come back in sentences?

For every in-sentence substitution that is not part of a merge or split, with both recognisers pooled:

- The substitution **matches the graph** if at least one of its targets, other than the true word itself, is an edge
  of the true word in the frozen graph. This is the same rule that made the edges.
- **Measure**: the share of matching substitutions among those with at least one target (projectable).
- **Interval**: 95% percentile bootstrap that resamples the 60 sentence texts with all their recordings and both
  recognisers, 10,000 resamples, `numpy.random.default_rng(1337)`. Recordings of the same text are not independent,
  so the text is the unit that is resampled.
- **Chance level**: the graph is dense (about 12 edges per word), so some matches happen by chance. Within each
  recogniser, the true words are shuffled among its substitutions while each token keeps its targets, and the share is
  computed again; 10,000 permutations, `default_rng(1337)`. The chance level is the mean shuffled share, and the
  one-sided p value is (1 + the number of shuffled shares at or above the observed share) / 10,001.
- **Reading**: the in-sentence confusions are said to overlap with the single-word graph more than chance if p < 0.05.
  The result is reported as the share, its interval and the chance level, as an association. If p is 0.05 or more, the
  result is that the overlap was not shown to be above chance.
- If there are fewer than 30 projectable substitutions, only the counts are reported, with no test.

Secondary parts of Q1, reported but not used for the reading above:

- The same measure for each recogniser separately, with its own interval and permutation.
- Same pronunciation: the number of substitutions whose token is at distance 0 from the true word (such as *right*
  for *write*), and the Q1 share with them left out.
- **Q1b, exact recurrence**: the share of in-sentence substitutions whose true word and token also appear as a
  single-word mistake of the same recogniser in `confusion_pairs.jsonl` (true word and normalised output). This is the
  plain question "is *now* still heard as *no*?". Descriptive, no test.
- The most frequent in-sentence substitutions (up to 15), each with its graph status.

## Q2: the mistakes that only sentences have

For each recogniser: the WER over the 732 words; the reference words that are correct, substituted, deleted, part of
a merge and part of a split; the inserted words; and up to five of the most frequent examples of each type. Boundary
shifts are compared with a shuffle of the neighbours: within each recogniser, the (previous word, next word) phoneme
contexts of the plain substitutions are shuffled among them, the count is taken again, 10,000 times with
`default_rng(1337)`, and a one-sided p value is reported. Merges and splits have no chance level; their counts and
examples are reported as they are.

## Q3: are words harder alone or inside sentences?

For each recogniser and the 154 vocabulary words that the sentences use:

- Exact-word accuracy alone, on their training and development word recordings, against the share of their
  in-sentence occurrences aligned as correct (a word in a merge or split is not correct). The difference has a 95%
  bootstrap interval that resamples words with all their recordings in both conditions (10,000, `default_rng(1337)`).
- The Spearman correlation between each word's error rate alone and in sentences, with the same bootstrap. This asks
  whether the words that fail alone are the ones that fail in sentences.

Both are exploratory. The unadapted recognisers get few single words right (Whisper 109 and wav2vec2 45 of 672 on
training and development), so many words have an error rate of 1 alone, and the correlation can only be weak.

## Q4: the sentence model's own mistakes (description only)

Every in-sentence word error of the three random sentence runs (seeds 1337, 2024 and 42) on the 28 real development
sentences, for D1 at each run's own bonus (0) and for free decoding, from the saved `real_sentences.jsonl` files. Each
error is aligned and classified with the rules above and listed with its graph status. No statistics: there are too
few errors, and the development partition chose the checkpoints, so these errors are optimistic. The test errors
already reported in the sentence chapter are not analysed again.

## Limits, written before the results

- The analysis is exploratory and was planned after the sentence test results were known. It uses no test data and
  tunes nothing that is later scored, and no result here changes any earlier result.
- One speaker, and 60 fixed texts recorded up to four times each, so the same mistake can repeat across recordings of
  one text. The bootstrap over texts allows for this only approximately.
- The graph comes from very noisy outputs and is dense, which is why Q1 is read against a chance level, not on its own.
- The unadapted recognisers are not the system used in the application. Q1 to Q3 ask whether this speaker's
  single-word confusion pattern also describes mistakes inside sentences; they do not show how the adapted model fails.
- Whisper's language model can turn a misheard word into a fluent phrase, so its mistakes mix sound and language, as
  in Chapter 5.
- Merges, splits and boundary shifts are found by rules on text, without listening, so the counts are approximate.
- The results describe these recordings as prepared for the corpus, not live speech.

## Outputs

- Step 2: `runs/zeroshot_recheck/`, `runs/whisper_medium_zeroshot_sentences_1337/` and
  `runs/wav2vec2_large_zeroshot_sentences_1337/` (predictions and metrics for `train` and `dev`).
- Step 3: `analysis/sentences/c1_sentences.py`, which implements this plan and reads `c1_sentences_config.json`; results in
  `reports/sentences/c1_sentences_results.json` and every aligned sentence in
  `reports/sentences/c1_sentences_alignments.jsonl`.
- A Word report in English and in Arabic (`reports/sentences/c1_sentences.docx` and `c1_sentences_ar.docx`), with
  offensive outputs masked; the raw files stay as they are.
- One short section in the sentence chapter, written together with the Contribution 2 part of Phase 16b.

## Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-11-08 | Clarification, no change of method: every bootstrap and permutation draws from its own fresh `default_rng(1337)`; the Q1 shuffle runs over all of a recogniser's substitutions (as written), and the share is taken over the projectable ones | How the script reads the plan, written down before the script was run |
| 2026-11-08 | Added one descriptive count to Q2: the outputs at least three times longer than their sentence and the inserted words they hold. Nothing else changed | After the run, Whisper's inserted words were seen to come mostly from a few long repeated outputs, which the report should say |
| 2026-11-08 | The report section on Contribution 1 is written now, and the Contribution 2 part will be added to it later, not written together | Sulaiman asked for steps 2 to 4 in full on 8 November |
| 2026-11-19 | Supervisor decision, no change to the analysis: the results go in the report (Section 9.7), with the section titled as exploratory | Dr. Lulwah (email 48): "Contribution 1 sounds worth including, clearly labelled exploratory" |
