# Contribution 2 on sentences: analysis plan (Phase 16b, part 2)

Written and committed on 8 November 2026, before any word boundary or F1 value inside a sentence is measured. Every
setting below is also in `c2_sentences_config.json`, which the analysis script reads. Any change after this commit
goes in the deviation log at the end of this file, with its date and reason.

## In plain words

Chapter 6 found that recordings which both unadapted recognisers got wrong in the same way had a lower mean F1 (the
first formant, which follows how open the mouth is) than recordings both got right. This analysis asks three things
about the same words said inside sentences:

1. Is a word's F1 different inside a sentence from when it is said alone? (the primary question)
2. Are the words whose F1 changes most the ones that are misheard more often in sentences?
3. Does the Chapter 6 pattern, lower F1 where both recognisers fail in the same way, appear inside sentences too?

It also looks at word duration, because words said in a sentence are shorter, and a shorter word may not reach its
full vowel.

To measure F1 inside a sentence, each word's start and end must be found first. This is done by forced alignment:
the recogniser is given the known sentence text and only has to place each word in time, which is much easier than
recognising it. The aligner is tested first on the 200 joined development sequences, where each word's true position
is known.

Only training and development recordings are used. No test recording, test output or test feature is read, so this is
not a contact with the test set and adds no row to the test-set log.

## Data

- Sentences: `data/processed_sentences`, `train` and `dev`, 220 recordings with 732 word occurrences of 154 words.
- Words alone: the 560 training and development recordings in `data/processed` of those 154 words.
- Joined sequences: `runs/sentences_dev/audio/D001.wav` to `D200.wav`, built from the 80 development word recordings
  by `sentence_dev.py`. Each word's true interval is rebuilt with the same join rules (the word's active part by the
  D2 threshold). The rebuilt audio must equal the saved file sample for sample, otherwise the script stops.
- Recognition outcomes: the Contribution 1 alignments of the two unadapted recognisers on the same 220 recordings and
  their per-word counts (`reports/sentences/c1_sentences_alignments.jsonl`, `c1_sentences_results.json`).
- Chapter 6's saved features (`reports/contribution2/acoustic_features.jsonl`), only its 672 training and development
  rows, to check that F1 alone is reproduced; the test rows are skipped while reading.
- All frozen inputs carry their SHA-256 in the config.

## Word boundaries

- Aligner: the unadapted `facebook/wav2vec2-large-960h`, the Chapter 5 and 6 recogniser, with its own processor; CTC
  log-probabilities; `torchaudio.functional.forced_align` (torchaudio 2.6.0, blank id 0) on the reference text in
  capitals with `|` between words, then `merge_tokens`. One frame is 20 ms.
- A word's interval runs from the start of its first letter to the end of its last letter.
- The same aligner places the single word inside each of the 560 word recordings, for the symmetric checks below.

## F1 and duration

- **F1 alone** is the Chapter 6 measure: Praat through Parselmouth, pitch with a 10 ms step and 60 to 400 Hz, Burg
  formants with a 10 ms step and a 5,000 Hz ceiling, and the mean F1 over all voiced frames of the whole word
  recording. It is recomputed and compared with the saved Chapter 6 values; the largest difference is reported.
- **F1 in a sentence**: the same two Praat analyses on the whole sentence recording, and the mean F1 over the voiced
  frames whose time lies inside the word's aligned interval.
- Sensitivity: F1 alone measured inside the aligned interval of the word recording, so both conditions use the aligner.
- An occurrence with no voiced frame that has an F1 value is missing; the number is reported.
- Duration: the length of the aligned interval, in both conditions.

## Validation of the aligner (before any result is read)

On the 200 joined sequences:

- **V1**: for each word, the overlap of the aligned and true intervals (intersection over union, IoU) and the start and
  end errors. Reported: the median IoU, the share of words with IoU of at least 0.5, and the median start and end errors.
- **V2**: for each word, F1 inside the aligned interval against F1 inside the true interval, from the same Praat pass.
  Reported: the Spearman correlation and the median absolute difference in Hz.
- **Rule**: the alignment is adequate if at least 80% of words have an IoU of at least 0.5 and the V2 correlation is at
  least 0.8. If not, every F1 result inside sentences is reported as unreliable, and the report says so instead of
  reading them.
- The joined sequences have pauses between the words, so this check is easier than real connected speech and its
  numbers are optimistic. On the real sentences, the median aligned word duration and the share of missing F1 values
  are reported as a plausibility check.

## Q1 (primary): is F1 different inside sentences?

- For each word with a value in both conditions: D = F1 in sentences minus F1 alone (the mean over its occurrences
  minus the mean over its recordings).
- Reported: the median D with a 95% percentile bootstrap interval resampling words (10,000 resamples, a fresh
  `numpy.random.default_rng(1337)`), the mean D, and how many words have a lower F1 in sentences.
- Test: Wilcoxon signed-rank test on the per-word pairs, two-sided (`scipy.stats.wilcoxon`, `zero_method="wilcox"`).
- Reading: F1 is said to differ inside sentences if p < 0.05, in the direction of the median.
- Sensitivity: the same with F1 alone measured inside the aligned interval.

## Q2: do the words whose F1 changes most get misheard more in sentences?

For each word, E = its error rate in sentences minus its error rate alone, averaged over the two recognisers, from the
Contribution 1 per-word counts. Reported: the Spearman correlation between D and E over words, with a 95% bootstrap
interval resampling words and the two-sided p value. A negative correlation would mean that words whose F1 drops more
are misheard more often in sentences.

## Q3: the Chapter 6 contrast inside sentences

Each word occurrence is placed in a group by the two recognisers' outputs at its position, as in Chapter 6: both
correct (CC), both wrong with identical output (WW-same; a deletion is the empty output, a word in a merge or split has
that output), both wrong with different outputs (WW-diff), or only one correct. The group sizes were counted from the
recognition outputs before this plan was written, and no F1 value was seen: CC 38 occurrences of 21 words, WW-same 12
of 9 words, WW-diff 536, only Whisper correct 133, only wav2vec2 correct 13.

- **Contrast A** (the Chapter 6 contrast): WW-same against CC. Mann-Whitney U test, two-sided; Cliff's delta with a 95%
  bootstrap interval resampling words with all their occurrences. With 12 and 38 occurrences only a large effect can
  be seen.
- **Contrast B**: all both-wrong occurrences (WW-same and WW-diff) against CC, with the same statistics.
- **Vowel check**, as in Chapter 6: each word's expected F1 is the mean of the Hillenbrand et al. (1995) adult male
  values for the vowels of its CMUdict pronunciation; the residual is the observed F1 minus a straight-line fit of
  observed on expected over all in-sentence occurrences. Contrasts A and B are repeated on the residuals.

## Q4: duration

For each word, R = its duration in sentences divided by its duration alone, both from the aligned intervals. Reported:
the median R with a 95% bootstrap interval, and the Spearman correlation between D and log R over words with a 95%
bootstrap interval. This asks whether words that shrink more in sentences also change their F1 more.

## Multiplicity and reading

Q1 is the one primary test. The Q1 sensitivity, Q2, Q3 and Q4 are exploratory, reported without correction, and
labelled so. Every result is an association for this speaker and these recognisers, not a cause or a clinical measure.

## Limits, written before the results

- The analysis is exploratory and was planned after the sentence test results and the Contribution 1 results were
  known. It uses no test data and tunes nothing that is later scored.
- The aligner is an unadapted recogniser on dysarthric speech, so word boundaries are approximate, and the validation
  on joined sequences is easier than connected speech.
- Neighbouring sounds blend at word edges in connected speech, so part of a word's interval may carry its neighbour.
- Formant values are automatic estimates, not checked by hand, and short words give few voiced frames.
- A whole-word mean F1 is not a validated clinical measure such as the vowel space area.
- One speaker, and 60 fixed texts recorded up to four times; the word-level statistics treat each word once, but the
  same text can repeat a word's context.
- The results describe these recordings as prepared for the corpus, not live speech.

## Outputs

- `analysis/sentences/c2_sentences.py`, which reads `c2_sentences_config.json`.
- `reports/sentences/c2_sentences_results.json`, `c2_sentences_occurrences.jsonl` (every word occurrence with its
  interval, F1, duration and group) and `c2_sentences_alignment.jsonl` (the validation details).
- A Word report in English and in Arabic (`reports/sentences/c2_sentences.docx` and `c2_sentences_ar.docx`).
- One short section in the sentence chapter, after the Contribution 1 section.

## Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-11-08 | Outcome of the rule, no change: the aligner did not pass its check (60.2% of words with IoU of at least 0.5 against the 80% required; V2 correlation 0.74 against 0.8), so every F1 and duration result inside sentences is reported as unreliable and not read | The rule above, applied as written. Durations come from the same intervals, so they are treated the same way |
| 2026-11-08 | Added `c2_sentences_diagnosis.py`, a description of how the placed intervals differ from the true ones (shorter, starting late, worst for the last word). It reads only the validation file and changes no result or rule | To explain the failed check in the report |
| 2026-11-19 | Supervisor decision, no new analysis: the word boundaries are not marked by hand and Contribution 2 on sentences is left as an open question for future work; the failed check stays reported and the F1 results stay uninterpreted, as planned | Dr. Lulwah (email 48): with only 12 shared-error words (against 38 both right) the comparison would remain weak, and manual alignment would not address that |
