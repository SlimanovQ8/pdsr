# Extension Plan (October 2026, round 2)

What we add after the improvement round of `IMPROVEMENT_PLAN.md` (Phases 0 to 11): closing the seed gap that
reviewers may ask about, three ways to make the recogniser better, and recording sentences. Phases continue the
numbering of `IMPROVEMENT_PLAN.md`, and all of its rules still apply.
Written 25 October 2026; approved by Dr. Lulwah in the meeting of 25 October, which also fixed the order below.
Update the status board whenever a step changes state, and keep the decision log at the end.

## Status board

Legend: **Done**, **In progress**, **Next**, **Waiting** (blocked on someone), **Later**, **Decide** (needs a decision
from Sulaiman).

| Order | Phase | What | Status | Owner | Next step |
|---|---|---|---|---|---|
| 1 | 12 | Close gap B ("the remaining tests"): seeds 2024 and 42 through Chapters 5, 7 and 8; the gate on the unadapted model | **Done** | this session | 12a done (P16, 26 October; Word report `reports/followup/seed_gap_test{,_ar}.docx`); report edits and 12b done 28 October (Chapters 5, 7, 8, appendix); only the optional development check of 12b is left |
| 2 | 16 + 16b | Sentences, option A (60 sentences, 4 sessions, as for the words), with Contributions 1 and 2 applied to the sentences | **Done** | Sulaiman, then this session | list approved (27 October), protocol and split committed; all four sessions recorded and organized into `data/raw_sentences/` (240 files, checks clean, split reproduced); data prepared; `plain` and `random` seed 1337 done and the rule chose `random`; the decoder for the test is D1; all four runs done and tested once each (P20 to P23, 8 November); the sentence chapter (9) and the app's Sentences screen done; 16b done: Contribution 1 above chance, in the report as exploratory (Section 9.7), and Contribution 2 left open after the aligner failed its check (Section 9.8; Dr. Lulwah, email 48, 19 November) |
| 3 | 14 | Data augmentation: LoRA trained with the existing augmentation pipeline | **Done** | this session | all three seeds done (P17: test WER 20.6%, dev 10.0; P18: test WER 16.2%, dev 6.25; P19, 28 October 19:28: test WER 16.2%, dev 10.0). Sentence-model rule settled: mean best dev 8.75, below 11.25, so the sentence model uses augmentation. Three-seed report done (exact-word accuracy +2.0 points, 95% interval -2.5 to +6.9). Chapter 4 section 4.6 written 28 October |
| 4 | 15 | Two-stage training: public dysarthric data first, then the speaker | **Waiting** | Sulaiman | request access to UA-Speech and download TORGO now, so the data is ready when step 4 starts |
| 5 | 13 | App: full-vocabulary scoring, the best model, and a phrase board for the 60 sentences | **Later** | this session | last |
| - | 17 | Report and supervisor | **In progress** | both | 28 October: Chapters 4, 5, 7, 8, 10 (small), Introduction (one sentence) and appendix updated; email 44 drafted; Overleaf upload by Sulaiman |
| - | 18 | Explainer videos for the changed chapters | **Later** | both | after Phase 17 |

Order agreed with Dr. Lulwah on 25 October: (1) the remaining tests, (2) sentences with Contributions 1 and 2 applied
to them, (3) and (4) augmentation and the downloaded dysarthric speech, in an order Sulaiman chooses, (5) the app.
For (3) and (4) the recommendation is augmentation first: it needs no data, the code is ready and it takes about
5 hours, while the external data needs an access request that can take days or weeks. The request is sent at the
start, so the waiting overlaps steps 1 to 3. Recording sessions (step 2) are Sulaiman's time, not the computer's, so
they can run in parallel with step 1.

Sulaiman chose augmentation first (26 October). Because its runs use only computer time and the sentence model
cannot be trained before the four sessions are recorded, the augmentation runs are done while the sentences are
being recorded. This does not change the agreed order of the results: the sentence model is still step 2, and how
augmentation enters it is fixed in advance (Phase 14, "Augmentation and the sentence model").

## Rules (in addition to those of IMPROVEMENT_PLAN.md)

- **Every contact with the test partition goes into the test-set log**, even when its result is not reported in a
  chapter. This includes P15 (full-vocabulary scoring, 20 October), which is held out of the chapters until
  Dr. Lulwah decides but must appear in the appendix.
- Each experiment is run on the test partition **once**, at settings fixed on development data and committed first.
- The training script scores the test partition automatically at the end of every run (as for P1 to P11). Each new
  training run is therefore a test contact and gets a P row, and its settings are committed before it starts.
- External datasets are used under their licences, are not redistributed, and are cited.
- Chapters 5, 7 and 8 stay analyses of the LoRA system of Chapter 4 (see "Which model is the system?" below).

## Which model is "the system"?

Phases 14, 15 and 16 may produce a better recogniser. The report does not swap it into Chapters 5 to 8, which would
mean redoing them. Instead:

- Chapters 5, 7 and 8 remain analyses of the LoRA system of Chapter 4 (seed 1337, and after Phase 12 also seeds 2024
  and 42).
- New models are reported where they are made: augmentation and two-stage training as extensions of Chapter 4, and
  the sentence work in its own section or chapter.
- The Nutq app can use the best model, and Chapter 9 says which one.
- Repeating Chapters 5 to 8 on a new model is future work unless Dr. Lulwah asks for it.

## Do sentences mean redoing Contributions 1 and 2?

No. Both contributions are about the 740 single-word recordings and the two unadapted recognisers, and their
results stay valid unchanged:

- **Contribution 1 (Chapter 5)** builds the confusion graph from the unadapted recognisers' errors on single words and
  tests the re-ranker on single words. Sentences add new data but do not change those errors or those tests.
- **Contribution 2 (Chapter 6)** measures single-word recordings. Sentence recordings are connected speech, with
  different acoustics (words blend into each other), so adding them would mix two kinds of recording. They are kept
  separate.

What sentences do change: the Corpus chapter (a second, separate set of recordings), Chapter 4 or a new chapter (the
model trained with sentences), Chapter 9 (the app's sentence mode), the Introduction (scope) and the Conclusion.
Applying the confusion graph and the acoustic analysis to sentences is an extension (Phase 16b, approved on
25 October as part of step 2), not a redo.

---

## Phase 12: Close gap B

### In plain words

Chapters 5, 7 and 8 test their ideas on one of the three LoRA runs (seed 1337). A reviewer can fairly ask whether
the other two runs would give the same answer. Running the same frozen analyses on seeds 2024 and 42 answers that.
Chapter 8 also suggests, without testing it, that its gate would help the unadapted model too; that was measured on
20 October (P15) and needs to be reported.

### 12a. Seeds 2024 and 42 through Chapters 5, 7 and 8

Nothing is tuned; every setting is the frozen one from the original analysis.

| Chapter | Analysis for seeds 2024 and 42 | Frozen settings |
|---|---|---|
| 5 | Re-ranker on the adapted model: exact words, WER, fixed and broken; graph switched off | gamma 1.0 (P12), 5 candidates |
| 7 | Acoustic contrast: errors against correct outputs on the 148 development and test recordings; Cliff's delta, Holm, recording- and word-resampled intervals | the ten measurements already extracted (L2), the same procedure |
| 8 | Free, Vocabulary and Auto modes; leave-word-out simulation; dictionary extension, flag-only | gate threshold 0.18 (P13, not re-tuned); extension frozen in db58db2 |

Steps:

- [x] Export the 5-best candidate lists of LoRA seeds 2024 and 42 on development, with the settings of
      `analysis/contribution1/export_beams.py` (the same decoding as P12): already done on 19 October for the P15
      development step
- [x] Script `analysis/followup/seed_gap.py`: imports or copies the frozen analysis code; only the run is a
      parameter. Its `anchor` command reproduces every reported seed-1337 number (P12, L5, P13, P14, L6, L8, L10)
      from the saved lists, and it stops if one differs
- [x] Development check (26 October): the three analyses on development only run unchanged for seeds 2024 and 42
      (`reports/followup/seed_gap_dev.json`)
- [x] Commit the scripts and the frozen settings (1a3292c); then export the test candidate lists (21:27 to 21:46 on
      26 October) and run the three analyses once (P16, 21:55; the anchor passed again first)
- [x] Word report (English and Arabic): `analysis/followup/build_seed_gap_report.py`

Results of P16 (test, 68 recordings; seeds 1337, 2024, 42):

| Chapter | Seed 1337 | Seed 2024 | Seed 42 |
|---|---|---|---|
| 5: free to re-ranked exact (fixed, broken) | 55 to 55 (0, 0) | 54 to 54 (0, 0) | 55 to 55 (0, 0) |
| 5: decisions changed with the graph off | 0 | 0 | 0 |
| 7: errors of 148 (wrong-agree, wrong-differ) | 22 (17, 5) | 23 (17, 6) | 21 (15, 6) |
| 7: adapted F1 delta, 95% interval (words) | -0.16 [-0.45, 0.14] | -0.12 [-0.39, 0.17] | -0.01 [-0.31, 0.32] |
| 8: gate balanced accuracy | 0.904 | 0.897 | 0.904 |
| 8: Auto, in-vocab / simulated OOV | 55 / 55 | 54 / 54 | 55 / 55 |
| 8: extension (flag-only), in-vocab / OOV | 55 / 55 | 54 / 54 | 55 / 55 |

Chapters 5 and 8 hold on every seed. Chapter 7: no seed shows an F1 association after adaptation (every interval
contains zero); the unadapted estimate of Chapter 6 (-0.40) lies inside seed 1337's interval but just outside seed
2024's and outside seed 42's, so Chapter 7's sentence that the data cannot tell whether the association weakened is
qualified by seed in the report.
- [x] Report: per-seed results in Chapters 5, 7 and 8; the sentences "only seed 1337 was used" become "all three
      seeds"; appendix row (28 October)

Pre-declared outputs: each chapter's main number for each of the three seeds, and their range. Whatever the seeds
show is reported; a difference between seeds is a finding, not a reason to choose one.

Cost: about half a day of computer time. Risk: low.

### 12b. The gate on the unadapted model (already measured)

P15 (20 October) computed Chapter 8's Auto mode on the unadapted model at the frozen threshold 0.18:

| Unadapted Whisper, 68 test recordings | Exact words |
|---|---|
| First candidate (Free Mode) | 5 |
| Re-ranker alone (Vocabulary Mode) | 10 |
| Auto Mode (gate 0.18), in vocabulary | 6 |
| Auto Mode, simulated out-of-vocabulary | 5 |

So, at the threshold calibrated on the adapted model, the gate does **not** carry the re-ranker's gain over to the
unadapted model (6, not 10). Chapter 8's sentence "the same gate would allow that gain without the out-of-vocabulary
cost; this was not tested" must be corrected when P15 enters the appendix.

- [x] Add P15 to the test-set log (whatever is decided about reporting full-vocabulary scoring), 28 October
- [x] Correct the Chapter 8 sentence with the measured result, as a secondary output of P15 (28 October)
- [ ] Optional, development only: what threshold would suit the unadapted model (an explanation, not a new test)

---

## Phase 13: App: switch to full-vocabulary scoring

Step 5 of the agreed order (the last). Coming last, it can also give the app the best model from Phases 14 to 16
and a phrase board: closed-phrase scoring over the 60 sentences of Phase 16.

### In plain words

The app now picks the word with the re-ranker (55 of 68 test words). Full-vocabulary scoring, which asks the model
how well each of the 185 words fits the recording, got 57 of 68 (P15). The app should use the better one. Its
ranking of all 185 words also gives better alternatives on the "unsure" screen.

### Technically

- The server's word: the top word of the frozen V1 score (`analysis/contribution1/vocab_scoring_config.json`),
  computed with the fast scorer of `analysis/sentences/sentence_decoder.py` (same numbers, unit-tested).
- Alternatives: the next three words by V1 score.
- Strong or unsure, decided in advance without new tuning: **strong** only when the model's own first guess equals
  the V1 word and its log-probability is at least -0.1 (the server's current development-tuned rule); otherwise
  **unsure**. (The margin threshold chosen in Phase 3 was 0.0, which marks everything strong, so it is not useful for
  the screen.)
- Didn't catch: unchanged (silence gate; no candidate near any vocabulary word).

Steps:

- [ ] Server change with unit tests (decision rule, alternatives, no-answer cases)
- [ ] Same-output check: the 80 development recordings sent through the server give the same V1 word as the saved
      development scores (72 of 80 right)
- [ ] Time per word on the PC
- [ ] Rebuild the app only if the reply format changes (it should not)
- [ ] Optional: phrase-board mode in the app (the closed-phrase scoring of Phase 16) and the best model of Phases 14
      to 16, with Chapter 9 saying which model the app uses

Cost: half a day. No test-partition contact.

---

## Phase 14: Data augmentation

### In plain words

Train on slightly changed copies of the recordings, so the model sees more variety than was recorded: a little
background hiss, speech a little faster or slower, the voice a little higher or lower, a different room. It is like
practising someone's handwriting in different pens and lighting, so it can still be read on a bad day.

### Technically

The pipeline already in the repository since July is used unchanged (`pdsr/data/augment.py`), so it is fixed in
advance. Each time a training recording is used, it may get:

| Change | Probability | Setting |
|---|---|---|
| Gaussian noise | 0.3 | amplitude 0.001 to 0.01 |
| Time stretch | 0.3 | rate 0.9 to 1.1 |
| Pitch shift | 0.2 | -2 to +2 semitones |
| Room simulation | 0.2 | audiomentations defaults |

Development and test recordings are never augmented. The runs train on the 592 word recordings only, exactly as
Chapter 4, so the comparison with Chapter 4's LoRA is clean even though the sentence recordings exist by then. Adding
augmentation to the sentence model is optional and decided after these runs.

- Configuration: `configs/whisper_medium_lora_aug.yaml`, identical to the LoRA configuration of Chapter 4 except
  `augment: true` (same rank, schedule, early stopping on development WER every 40 steps).
- Seeds 1337, 2024 and 42.
- Pre-declared comparison: exact-word accuracy and WER against LoRA with the same seed; paired difference with a
  word-resampled bootstrap interval (as L9). All three runs are reported whatever the development result.

Steps:

- [x] `audiomentations` 0.43.1 is installed and the pipeline runs on a training recording
- [x] Commit the configuration (`configs/whisper_medium_lora_aug.yaml`) before the first run (1a3292c)
- [x] Runner `analysis/adaptation/run_augmentation.sh` (train, then `pdsr eval` on test, as for P3 to P5),
      committed in b4cb649 before the first run
- [x] Three training runs, one at a time (each scores the test partition at the end: P17, P18, P19). Kept exactly as
      planned, room simulation with ray tracing included (Sulaiman, 26 October), although it makes each run about 4
      to 5 hours on this laptop (about 5 s per simulated room). Split by his choice: seed 1337 started 26 October
      21:56; seeds 2024 and 42 later, each started with `bash analysis/adaptation/run_augmentation.sh <seed>`. A run
      is never stopped half-way; an interrupted run is deleted and restarted from zero and noted in the log
  - [x] Seed 1337 (P17): trained 26 October 21:56 to 27 October 02:43, early stop at step 440, checkpoint of step
        320 kept; test scored once at 02:46. Word report `reports/augmentation/lora_aug_1337_report{,_ar}.docx`
        (`analysis/adaptation/build_augmentation_report.py --seed 1337`)
  - [x] Seed 2024 (P18): trained 27 October 18:36 to 28 October 02:27, early stop at step 560, checkpoint of step
        440 kept; test scored once at 02:31. Word report `reports/augmentation/lora_aug_2024_report{,_ar}.docx`
  - [x] Seed 42 (P19): second attempt (the first was stopped at 11:06, see the decision log), trained 28 October
        12:44 to 19:26, early stop at step 440, checkpoint of step 320 kept; test scored once at 19:28. Word report
        `reports/augmentation/lora_aug_42_report{,_ar}.docx`
- [x] Analysis across the three seeds and Word report (English and Arabic), 28 October:
      `reports/augmentation/lora_aug_summary_report{,_ar}.docx` (`analysis/adaptation/build_augmentation_summary.py`).
      Pre-declared comparison: exact-word accuracy against LoRA with the same seed, averaged over the seeds,
      +2.0 points, 95% word-bootstrap interval -2.5 to +6.9 (as L9, its random seed 20261014); WER the same with the
      opposite sign. No new test-set contact
- [x] Report: a subsection in Chapter 4 (Section 4.6, Table 4.3; 28 October)

Cost: about 1 to 1.75 hours per run, so about 5 hours. Risk: low; "no gain" is a valid result.

Results (test, 68 recordings; July LoRA runs from Chapter 4 for comparison):

| Run | Best dev WER (step) | Test WER | Test CER | Exact | Training |
|---|---|---|---|---|---|
| LoRA 1337 (July) | 12.5 (280) | 19.1% | 15.6% | 55/68 | 81 min |
| LoRA 2024 (July) | 11.25 (360) | 20.6% | 16.9% | 54/68 | 104 min |
| LoRA 42 (July) | 10.0 (360) | 19.1% | 14.9% | 55/68 | 72 min |
| LoRA + augmentation 1337 (P17) | 10.0 (320) | 20.6% | 14.3% | 54/68 | 281 min |
| LoRA + augmentation 2024 (P18) | 6.25 (440) | 16.2% | 14.3% | 57/68 | 471 min |
| LoRA + augmentation 42 (P19) | 10.0 (320) | 16.2% | 12.7% | 57/68 | 401 min |

Seed 1337: development improved (12.5 to 10.0, about two recordings) but test did not (19.1% to 20.6%, one
recording; 4 fixed and 5 broken against the July run with the same seed, exact McNemar p = 1.00). Both differences
are inside the spread of the three July seeds.

Seed 2024: development improved (11.25 to 6.25, four recordings) and test improved (20.6% to 16.2%, three
recordings; 3 fixed and 0 broken, exact McNemar p = 0.25). Both values are outside the spread of the three July
seeds, but three recordings are too few for the test to rule out chance.

Seed 42: development unchanged (10.0 against 10.0) and test improved (19.1% to 16.2%, two recordings; 5 fixed and
3 broken, exact McNemar p = 0.73). Test is outside the spread of the July seeds, development is not. Mean best
development WER of the three augmented runs: 8.75 (10.0, 6.25, 10.0).

Across the three seeds (the comparison declared above): test WER 19.1, 20.6 and 19.1 became 20.6, 16.2 and 16.2
(mean 19.6% to 17.7%; exact words 54.7 to 56.0 of 68). Exact-word accuracy against LoRA with the same seed, averaged
over the seeds: +2.0 points, 95% interval -2.5 to +6.9, so the test partition does not show that augmentation helps
or harms. 12 recordings changed their number of correct seeds (7 gained 10, 5 lost 6).

The same seed does not repeat a run exactly: the stopped first attempt of seed 42 followed a different development
path (116.25 against 115 at step 40; best 8.75 at step 360 against 10.0 at step 320), although random, numpy and
torch are seeded and cuDNN is set to deterministic. The cause was not investigated; only the completed run is used.

Run time: the augmentation runs on the CPU (the GPU was nearly idle), and the Windows event log shows the laptop in
Modern Standby with the screen off for 176 of the 281 training minutes of seed 1337 and 371 of the 471 of seed 2024,
and during both test scorings (`reports/augmentation/laptop_standby.txt`). Steps took a median of about 20 s awake
and about 65 s in standby, so standby explains the long runs; the real-time factors of these two test scorings
(3.45 and 4.79) are not used. The first P17 report blamed other programs for the slowdown; it was rebuilt on
28 October with the standby record, and the builder now reads it for every seed. Seed 42 ran without the keep-awake
helper (Sulaiman's choice) and was in standby for 319 of its 401 training minutes (steps about 20 s awake, 71 s in
standby); its test scoring ran awake (real-time factor 0.43, against 0.30 to 0.34 in July).

### Augmentation and the sentence model

Augmentation does not have to be redone for sentences. Phase 14 answers its own question once, on words, against
Chapter 4. The sentence model of Phase 16 is trained anyway (three new runs), and whether those runs use
augmentation is one setting, fixed now by a development rule: **the sentence model uses augmentation if the mean
best development WER of the three augmented runs is lower than that of the three LoRA runs of Chapter 4 (12.5, 11.25
and 10.0, mean 11.25); otherwise it does not.** The test results of P17 to P19 play no part in that choice.

Outcome (28 October, after P19): the mean is 8.75 (10.0, 6.25 and 10.0), below 11.25, so the sentence model is
trained with augmentation. With the stopped first attempt's 8.75 in place of 10.0 for seed 42 the answer would be the
same.

---

## Phase 15: Two-stage training on public dysarthric data

### In plain words

Nothing new is recorded by Sulaiman. Recordings that other researchers collected from people with dysarthria are
downloaded. The model first learns what dysarthric speech sounds like in general, from many speakers, and is then
tailored to Sulaiman, as in Chapter 4. Like a doctor who has worked with many patients with cerebral palsy before
meeting a new one.

### Data

- **UA-Speech** (University of Illinois): isolated words from speakers with cerebral palsy, including digits,
  letters, computer commands and common words. Access by request, for research.
- **TORGO** (University of Toronto): words and sentences from speakers with dysarthria. Research use.
- Only the dysarthric speakers are used. Their vocabulary differs from the 185 words; that is fine, because stage 1
  teaches the sound of dysarthric speech, not this speaker's words.

### Technically

- **Stage 1:** LoRA on Whisper-medium with the external dysarthric recordings, prepared like the corpus (16 kHz
  mono, same trimming). A held-out set of external utterances is used to stop training. Nothing from Sulaiman's
  corpus is used in stage 1.
- **Stage 2:** the stage-1 adapter is merged into the model, and a new LoRA adapter is trained on the 592 training
  recordings with exactly Chapter 4's recipe (seeds 1337, 2024, 42), selected on development as before; word
  recordings only, as in Phase 14.
- Pre-declared comparison: against Chapter 4's LoRA with the same seed (exact words, WER, paired bootstrap).
  Optional: stage 1 alone, scored on development only, to show what stage 1 contributes.
- Settings of stage 1 (which speakers, how many steps, stopping rule) are written into a configuration and committed
  before stage 1 starts.

Steps:

- [ ] Sulaiman requests access to UA-Speech (and TORGO) and records the licence terms
- [ ] Data download and preparation script; counts of speakers, words, hours
- [ ] Stage-1 configuration committed; stage-1 training
- [ ] Stage-2 runs (three P rows); analysis; Word report
- [ ] Report: related work on multi-speaker dysarthric pre-training in Chapter 2 (sources to be checked one by one),
      the external data in Chapter 3, the method and results in Chapter 4

Cost: the data request (days or weeks), disk space, many hours of stage-1 training on the 8 GB GPU, then about 5 hours
for stage 2. Risk: medium; the external microphones and words differ, and stage 1 may help or not, which is reported
either way.

---

## Phase 16: Sentences

### The decision: option A (25 October)

Dr. Lulwah chose **option A** in the meeting of 25 October: the 60 sentences, each recorded in four sessions, the same
as the word corpus. The comparison below is kept as the record of why.

In both options every word is one of the 185, every test recording is new audio, and the model is trained on the
training part of the sentence recordings. The difference is whether the exact sentence was practised in training.

| | **A. 60 fixed sentences, 4 sessions** | **B. About 150 varied sentences, 2 sessions** |
|---|---|---|
| Question it answers | Can the model recognise a fixed set of phrases, said on a new day? | Can the model recognise sentences it never saw as a whole (new combinations of known words)? |
| Sentence list | The 60 already written and committed (`analysis/sentences/live_sentences.json`, b329b5c) | About 150 new sentences, to be written and checked |
| Recordings | 240 | About 300 |
| Split | By session: sessions 1 and 2 train (120), session 3 development (60), session 4 test (60) | By sentence: about 110 sentences train, 20 development, 20 test; both takes of a sentence in the same part |
| Test sentences seen in training? | Yes, as other recordings of the same phrase | No |
| Matches in the app | A phrase board: a fixed list of common phrases | Free speech with the 185 words |
| Extra decoder | Closed-phrase scoring: score all 60 phrases and pick the best (the phrase version of full-vocabulary scoring) | The sentence decoders of Phase 10 (D1, D2) |
| Expected accuracy | High | Lower |
| Fits the project | Very well: the same design as the word corpus (185 words, 4 sessions) | Needs a new split design |

**Option A, pros:**
- The same design as the word corpus, so Chapter 3's method and argument carry over.
- The sentence list is ready and already committed.
- Four sessions on different days capture day-to-day variation, as for the words.
- A phrase board is realistic for AAC, and closed-phrase scoring should be strong.
- Larger test set (60 recordings).

**Option A, cons:**
- It says nothing about sentences outside the list.
- The test phrases were practised in training, so the result is easier than free speech.
- The 60 sentences were written for this project, not chosen by the user; Sulaiman should review them first.

**Option B, pros:**
- It tests real generalisation: new word orders.
- Closer to free speech with the 185 words.
- The stronger claim if it works.

**Option B, cons:**
- About 150 new sentences must be written and checked.
- Only two takes per sentence, so less day-to-day variation.
- Small test set (about 40 recordings).
- Harder, so the numbers will be lower.
- A new split design to justify.

Recommendation before the meeting: **A**. Chosen: **A** (Dr. Lulwah, 25 October).

### Split rule (decided 26 October: S1)

"The same as the word model" fixes the recording design (each sentence said once in each of four sessions on
different days). The word corpus was split with `pdsr/data/splits.py`: within each (session, category) group,
80/10/10 by a stable SHA-1 order (592 / 80 / 68). Two ways to split the 240 sentence recordings:

| | **S1. The word corpus splitter** | **S2. By session** |
|---|---|---|
| Rule | `pdsr/data/splits.py` unchanged, with the sentence length (2 to 5 words) as the category | Sessions 1 and 2 train, session 3 development, session 4 test |
| Sizes | 192 / 28 / 20 (computed 27 October from the fixed file names; 640 / 92 / 68 words) | 120 / 60 / 60 |
| Pros | Literally the same design as the words, so Chapter 3's argument carries over; more training data | Larger test and development sets; the test is a whole new day |
| Cons | Small test (about 24 sentences, about 80 words) | A different split from the words, to be justified |

Chosen: **S1** (Sulaiman, 26 October), because it is what "the same as the word model" means for the split and keeps
one design in the report; the small test is reported with its bootstrap interval, as for the 68 words.

### Sentences do not have to be natural (Sulaiman, 5 November)

The 60 recording sentences are written as short natural phrases, but that was a choice made when writing the list, not
a requirement of the system. A sentence here is any sequence of the 185 words, natural or not. At the defense a
reviewer may ask Sulaiman to say one live, for example "dark three big small". So the report must not present natural
phrases or the 60 listed sentences as the limit of the system, and "hard to fit into a natural phrase" is not a
justification for the 31 words the list does not use: it only describes how the list was written.

What each decoder can do with such a sequence:

| Decoder | Uses word order? | On "dark three big small" |
|---|---|---|
| Closed-phrase scoring (planned, Phase 16) | It chooses among the 60 phrases | Cannot answer it: it always returns one of the 60. Not for this demo |
| Free decoding | Yes, through the model's language prior | Can write it, but does badly on random sequences (below) |
| D1, constrained beam search | Yes, through the decoder's context | Can write it |
| D2, split at pauses (frozen; the app's Sentences screen) | No, each part is scored alone | Can write it, so word order costs nothing. It needs a pause of at least 0.15 s between words, and a pause inside a word gives an extra word |

What is known today, from the development check of Phase 10: its 200 sentences are random sequences of distinct words
(for example "two dark", "water room how"), LoRA seed 1337, joined from single-word development recordings with gaps
of 0.1 to 0.4 s. They are not live connected speech, and there is still no measured live accuracy.

| Development, 200 random sequences | Free | D1 | D2 |
|---|---|---|---|
| All: WER, fully right | 86.8%, 4 of 200 | 34.3%, 76 | 31.2%, 74 |
| 4 words: WER, fully right | 89.0%, 1 of 50 | 42.0%, 13 | 37.5%, 11 |
| Holding a word the list does not use: WER, fully right | 85.6%, 2 of 113 | 37.4%, 36 | 31.4%, 36 |
| Holding "dark" (no sequence held "small"): WER, fully right | 69.2%, 0 of 9 | 61.5%, 0 | 53.8%, 0 |

The "dark" sequences show the risk in D2. It usually finds "dark" but puts an extra word before it ("two dark" became
"two and dark"), which points to a pause inside the recording of the word. "dark" also has only one word training
recording. This is a limit of the decoder's pause rule, not a fault in the speech.

Before the defense:

- [ ] The live demo of a sequence the reviewer chooses uses D2 (or the better free-sequence decoder after the sentence
      model), never closed-phrase scoring
- [ ] Re-decode the 200 development sequences with the sentence model. It is trained on 59 fixed phrases and may lean
      towards them, so this decides, on development data only, which model serves the demo. No new recording is needed
- [x] Decide (Sulaiman): random-order training examples, below. Chosen on 6 November
- [ ] Rehearse live with unnatural sequences before the defense (informal, not an evaluation)
- [ ] The sentence chapter says what each decoder can and cannot do, and what was and was not measured live

Training requirement (Sulaiman, 6 November): the sentences do not have to mean anything. A sequence such as "video
medicine bed" should be recognised if possible. Development facts for this, from the same 200 joined sequences:

| Three-word random sequences (67) | Free | D1 | D2 |
|---|---|---|---|
| WER | 89.1% | 31.3% | 27.9% |
| Fully right | 0 | 24 | 28 |

D2 ignores word order and meaning, so it can already write such a sequence, but it depends on finding the pauses: it
gets the number of words right on 126 of the 200. D1 and free decoding do not need pauses, but they use word order. With
the word model, free decoding often joins the words without spaces ("video open happy" became "videoopenhappy"). The
exact sequence "video medicine bed" cannot be built for development, because `medicine` and `bed` have no development
word recordings.

Random-order training examples (chosen by Sulaiman on 6 November, fixed here before training):

- **The examples.** 177 sequences joined only from the 592 training word recordings, each recording used exactly once,
  so every one of the 185 words appears and nothing reaches development or test. Lengths follow the mix of the 60
  sentences (43, 60, 44 and 30 sequences of 2 to 5 words), words are distinct within a sequence, and the gaps are 0.1 to
  0.4 s filled with background sound, by the same join as the development check. Seed 20261106. Built by
  `analysis/sentences/build_sentence_model_data.py`; the record is `analysis/sentences/random_order_train.json`.
- **Two runs, both seed 1337 and both with augmentation.** `plain` trains on 784 recordings (592 words, 192 sentences)
  and `random` on 961 (the same plus the 177 examples). Everything else is the augmented LoRA configuration, unchanged.
  In both, the checkpoint is chosen on the WER of the 108 development recordings (80 words, 28 sentences).
- **The rule, on development data only** (`analysis/sentences/sentence_model_dev.py`). The examples are used only if
  both hold: (1) on the 200 joined sequences, the lowest WER among free decoding, D1 and D2 is lower with the examples;
  (2) on the real development recordings, the examples add at most 3 word errors on the 28 sentences and at most 3 on
  the 80 words (free decoding). 3 is how much the same setup moved between seeds on development (6.25% to 10.0% of 80
  words, the augmented word runs). Part 2 is needed because the joined sequences are the same kind of audio as the
  examples, so they favour them. A tie on (1) keeps `plain`.
- **Then** seeds 2024 and 42 of the chosen data, and only after that the test partitions, once per run.
- **The decoder for the test, on development data only** (`analysis/sentences/sentence_decoder_real_dev.py`). D2 was
  named for the test before this model existed, and on seed 1337 of the chosen data it is the worst of the three on the
  sequences (26.67% against 9.27% and 10.08%). So the decoder is chosen again, by a rule fixed on 6 November before the
  three decoders were run on real sentences: on seed 1337 of the chosen data, count the word errors of free decoding, D1
  and D2 on the 28 real development sentences; keep the methods within 3 word errors of the fewest; of those, take the
  lowest WER on the 200 joined sequences (tie: D1, then free). D1 uses the bonus chosen on the run's own sequences, not
  one tuned on the 28 sentences, which are too few. Part 1 uses real speech, and part 2 tests word order the model has no
  reason to expect, which the real sentences cannot. Seeds 2024 and 42 get the same numbers for the report, but they do
  not reopen the choice.

Not done (Sulaiman, 6 November): the held-out set of random sequences proposed earlier, and the split of results into
words the list uses and does not use. Both may be mentioned as future work in the Conclusion, with sentence practice for
the 31 unused words. So the report has no measured number for unnatural sequences said live, and it says so.

### Steps (option A)

- [x] A better recording list (26 October): `analysis/sentences/recording_sentences.json` (and `.txt`), built and
      checked by `build_recording_sentences.py`. The live list of Phase 10 used only 100 of the 185 words and
      "please" 17 times. The new list uses 154 words, none more than 5 times, with lengths 15 x 2, 20 x 3, 15 x 4 and
      10 x 5 words, and it contains every one of the 25 most fragile words (Chapter 6), every word the adapted model
      got wrong (Chapter 7) and both words of the 12 most frequent in-vocabulary confusion pairs (Chapter 5), so
      Phase 16b has the words it needs. The live list stays unchanged as the Phase 10 record
- [x] Sulaiman reviews the 60 recording sentences (27 October: approved, with R11 changed to "loud music"; because
      that removed "stop", one of the adapted model's error words, R48 "listen music with friend" became "please stop
      music now", his choice; still 154 words, every priority word, no word more than 5 times)
- [x] Split rule chosen: S1
- [x] The sentence list, the protocol (AirPods as in the corpus, the order within a session, file names, retake rule)
      and the split rule are committed before the first recording: `analysis/sentences/RECORDING_PROTOCOL.md`,
      `recording_plan.json` and the session sheets `recording_sessions.txt` (built by `build_recording_plan.py`).
      S1's splitter uses only session, category and file name, so the split itself is fixed now: 192 / 28 / 20
      recordings, `assignment_sha1` 124c66cc05b8194cc0aeff0173f5f39d3984408f
- [x] Four recording sessions on different days (60 sentences each, 240 recordings, about 20 minutes each);
      preparation with the corpus pipeline (16 kHz mono, same trimming)
  - [x] Session 1: 60 recordings made 26 to 28 October, not in one sitting (accepted by Sulaiman, see the decision
        log); organized 28 October with `build_recording_plan.py --organize audios/sentences`, 0 problems. Same
        format and levels as the word corpus (44.1 kHz mono; noise floor about -47 dBFS, signal-to-noise about 38 dB)
  - [x] Session 2 (R60 to R01): R60 on 28 October (during the last sitting of session 1), R59 to R31 on 2 November,
        R30 to R01 on 3 November; organized 3 November, 0 problems; same levels as session 1 (noise floor about
        -47.5 dBFS, signal-to-noise about 39 dB). Three long files confirmed by Sulaiman on 6 November: the sounds are
        his stuttering, and the files stay unchanged
  - [x] Session 3 (R01 to R60): R01 to R11 on 4 November, R12 to R60 on 5 November; organized 5 November, 0 problems;
        same levels as sessions 1 and 2 (noise floor about -47.8 dBFS, signal-to-noise about 40 dB)
  - [x] Session 4 (R60 to R01): one sitting on 6 November, 03:51 to 04:59; organized 6 November, 0 problems after one
        file name was corrected; same levels as sessions 1 to 3 (noise floor about -48 dBFS, signal-to-noise about
        40 dB). With all 240 files: no duplicate audio, and the split from the real files gives 192 / 28 / 20 with the
        frozen `assignment_sha1`
- [x] Preparation (6 November): `pdsr prepare` on the 240 recordings gives 192 / 28 / 20 with the frozen
      `assignment_sha1`; `build_sentence_model_data.py` builds the splits and the 177 examples, and checks that no
      audio crosses between training, development and test. The shared join rebuilds the 200 development sequences
      byte for byte. One training step and the whole development chain ran on the GPU with a throwaway model (peak
      5.1 GB) and no test data. The examples run at 1.49 s per word against 0.92 s for the real sentences, because they
      are made of isolated words (2.32 s per word with their edges), so they teach word order on slower speech
- [ ] Training: LoRA with augmentation on the 592 word recordings plus the training sentences, with and without the
      random-order examples on seed 1337, chosen by the rule above, then seeds 2024 and 42 of the chosen data. Each run
      is one command, `bash analysis/sentences/run_sentence_model.sh <plain or random> <seed>`, which trains and scores
      development only. 6 November: both seed 1337 runs done and the rule chose the examples
      (`reports/sentences/sentence_model_choice.json`); seeds 2024 and 42 of `random` wait for Sulaiman
- [ ] Evaluation, once, at frozen settings: the sentence test (WER, sentences fully right, by length; the decoder
      chosen by the rule above and closed-phrase scoring over the 60 phrases) and the 68-word test, to see whether single
      words got better or worse
- [x] The app's sentence mode uses the new model and the chosen decoder (D1, not D2), plus a phrase mode with closed-phrase scoring (8 November; `analysis/sentences/app_sentence_config.json`)
- [ ] Word report; report changes (Corpus, Chapter 4 or a new chapter, Chapter 9, Introduction, Conclusion)

Cost: Sulaiman's recording time (four sessions of about 20 minutes), then one or two days of computer time.

### 16b. Extend Contributions 1 and 2 to sentences (add, not redo; approved 25 October)

In plain words: check whether the two findings of the word chapters still hold when the words are said in
sentences. Chapters 5 and 6 stay as they are; a short new section asks "does this carry over to connected speech?".
That makes the report stronger, because a reviewer's natural next question is whether single-word findings apply
to real use.

- **Contribution 1 in sentences:** are the sentence errors the same confusions as the single-word ones? Compare the
  word errors inside sentences with the confusion graph built from single words (for example, is *now* still heard
  as *no*?), and count the error types that only sentences have: two words merged into one (in the development
  check, *thanks no* became *time*), one word split in two, and errors at word boundaries. Cheap: it uses outputs
  that Phase 16 already produces.
- **Contribution 2 in sentences:** does F1 change when a word is said inside a sentence? Measure the mean F1 of the
  same words alone (the corpus) and inside sentences, and ask whether the words whose F1 drops most are the ones
  misrecognised more in sentences. This links directly to Chapter 6's F1 finding. It needs the word boundaries inside
  each sentence (from the decoder's word timings or the D2 parts), which are approximate in connected speech.

Limits: the numbers are small (option A has 240 sentence recordings, 20 of them in the test partition), so these analyses are
exploratory and reported as such; the word boundaries are estimates; and they run after the results are known.
Dr. Lulwah asked for this as part of step 2. It runs after the core sentence results of Phase 16, as one short
section, and its analyses are written down and committed before they are run.

- [x] Contribution 1 extension: error-type counts and overlap with the single-word confusion graph
      (plan and settings committed before decoding: `40c8503`, `analysis/sentences/C1_SENTENCES_PLAN.md`)
- [x] Contribution 2 extension: F1 of words alone against inside sentences, and its relation to sentence errors
      (attempted: plan `d0b4aee`; the forced aligner failed the check fixed in advance, so the F1 results are not read)
      (19 November: Dr. Lulwah, email 48: no hand marking; left as an open question for future work)
- [x] One short section in the sentence chapter or section; Word report (Sections 9.7 and 9.8; c1 and c2 Word reports)

---

## Phase 17: Report and supervisor

- [x] Dr. Lulwah approved the plan and its order (meeting, 25 October)
- [x] Answered in her email 45: full-vocabulary scoring (P15) goes into Chapter 5, described as a modest gain whose
      interval reaches zero; limitations stay brief per chapter where they help, plus a concise summary in the
      Conclusion; augmentation reported as inconclusive, with the development rule explaining its use for sentences;
      Chapters 9 and 10 are drafted after the sentence feature is complete and tested
- [ ] Still open: sentences as a section of Chapter 9 or their own chapter
- [x] P15 in the test-set log in any case (Rule 1)
- [x] Chapter 8 corrected with the measured gate result on the unadapted model (12b)
- [x] Chapters 5, 7, 8 updated with seeds 2024 and 42 (12a)
- [ ] Introduction (scope), Corpus (new recordings or external data), Chapter 9 (which model the app uses),
      Conclusion and future work; abstracts last; cross-references checked
- [ ] `REPORT_FACTS.md`, `CHANGES.md`, PDF and Overleaf zip rebuilt

## Phase 18: Videos

- [ ] Re-render or rewrite the videos of the chapters that change (5, 7, 8, and 3 and 4 if the corpus or models
      change), after their text is final

---

## Decision log

| Date | Decision |
|---|---|
| 2026-10-25 | Plan written. Contributions 1 and 2 are not redone for sentences. Chapters 5, 7 and 8 stay analyses of the Chapter 4 LoRA system; new models are reported as extensions. P15 must enter the test-set log. Found while planning: P15 already measured the gate on the unadapted model (Auto 6 of 68, against 10 for the re-ranker alone), which contradicts the untested suggestion in Chapter 8 |
| 2026-10-25 | Meeting with Dr. Lulwah: plan approved. Sentences are option A (60 sentences, four sessions, the same as the word corpus). Order: (1) the remaining tests (Phase 12), (2) sentences with Contributions 1 and 2 applied to them (16 and 16b), (3) and (4) augmentation and the downloaded dysarthric speech in Sulaiman's chosen order (14, 15), (5) the app (13). 16b is now part of step 2, not optional |
| 2026-10-26 | Sulaiman: augmentation first (step 3), its runs done while the sentences are recorded; split rule S1; option B list of 150 sentences kept in the repository but not used; the other questions of the brief may be answered by Dr. Lulwah by email. A new 60-sentence recording list proposed (154 of 185 words), waiting for his review. Augmentation is not redone for sentences: the sentence model uses it only if it lowers the mean development WER (rule in Phase 14) |
| 2026-10-27 | Sentence list approved by Sulaiman (R11 "loud music"; R48 "please stop music now" to keep "stop"). Protocol, session orders and the S1 split committed before any recording (corrected 28 October: eight session 1 recordings came earlier, see below): 192 / 28 / 20 recordings, not the 24 / 24 estimated, because the splitter's tie rule gives the spare recording of each 15-sentence group to development |
| 2026-10-27 | Before any recording (corrected 28 October, see below), Sulaiman chose the session order: sessions 1 and 3 R01 to R60, sessions 2 and 4 R60 to R01 (replacing the shuffled order of cead148). He saves files as `<session>/thirsty_now01.wav`; `build_recording_plan.py --organize` copies them into the prepared layout, so file names in that layout and the split are unchanged (same assignment_sha1) |
| 2026-10-27 | Augmented LoRA seed 1337 finished and scored once on test (P17): WER 20.6% against 19.1% for the July run with the same seed; development 10.0 against 12.5. The chain stopped at the hold folder as intended; seeds 2024 and 42 wait for Sulaiman |
| 2026-10-28 | Augmented LoRA seed 2024 finished and scored once on test (P18): WER 16.2% against 20.6% for the July run with the same seed (3 fixed, 0 broken, exact McNemar p = 0.25); development 6.25 against 11.25. The Windows event log shows the laptop in Modern Standby for most of this run and for the second half of seed 1337, which explains both long run times; the P17 report's run-time section was corrected and both reports were rebuilt (numbers unchanged). Seed 42 waits for Sulaiman and runs with the laptop kept awake |
| 2026-10-28 | Session 1 of the sentences checked and organized. File times show it was recorded over three days, not in one sitting: 7 recordings on 26 October and R02 at 06:47 on 27 October (all before the protocol commit cead148, 06:49), 27 more later on 27 October and 25 on 28 October. Sulaiman accepts this deviation from the protocol; the split is unaffected because it depends only on the file names. Two file names with typos were renamed by him (R24 `pull_table-corner01`, R27 `wait_twenty_mnute01`). R15 `goodbye_friend01.wav`: the first 1.5 s removed at his request (the sentence starts at about 2.95 s; the original is kept in `audios/sentences/originals/1/`). R42 `when_mother_come_home01.wav` kept unchanged: the sound at its start is his stuttering, part of his natural speech. The protocol is unchanged for sessions 2 to 4 |
| 2026-10-28 | Augmented LoRA seed 42 (P19), started 07:42, stopped by hand at 11:06 at step 468 of 740, still training (best dev WER 8.75 at step 360, then two evaluations without improvement; corrected in the evening from "dev WER still improving", which was read from the log while it lagged one evaluation behind; the test partition was not touched), because Sulaiman had to take the laptop. As the plan requires, it restarts from zero; the interrupted run and its log are kept for the record in `runs/_interrupted/` (not used). Seed 42 restarts in the evening with the laptop kept awake |
| 2026-10-28 | Seed 42 restarted from zero at 12:44 (`runs/whisper_medium_lora_aug_42`). Sulaiman chose to run it without the keep-awake helper, so standby can slow it down; that changes only the run time, which the report reads from the Windows event log as for seeds 1337 and 2024 |
| 2026-10-28 | Augmented LoRA seed 42 finished and scored once on test (P19, 19:28): WER 16.2% against 19.1% for the July run with the same seed (5 fixed, 3 broken, exact McNemar p = 0.73); development 10.0 against 10.0. In standby for 319 of 401 training minutes. The sentence-model rule is settled by development alone: mean best development WER of the three augmented runs 8.75, below 11.25, so the sentence model uses augmentation. The report also records that the stopped first attempt followed a different development path with the same seed (best 8.75 against 10.0), so these runs are not exactly repeatable; only the completed run is used, and the rule's answer would be the same with either. Report builder: the figure's y axis now extends to 60 when an evaluation after step 40 is above 55 (seed 42, step 80: 57.5); the P17 and P18 figures are unchanged |
| 2026-10-28 | Three-seed augmentation report built from the saved predictions (no test-set contact): exact-word accuracy +2.0 points against LoRA with the same seed, 95% word-bootstrap interval -2.5 to +6.9, so no measurable test difference; development favours augmentation (8.75 against 11.25). Next for Phase 14: the Chapter 4 subsection |
| 2026-10-28 | Report updated from the finished work (builders in `reports/thesis/_builders/`, change list in `reports/thesis/CHANGES.md`): Chapter 4 new Section 4.6 on augmentation; Chapters 5, 7 and 8 give all three seeds (P16), and Chapter 7's reading is qualified by seed; Chapter 8's untested sentence about the gate on the unadapted model replaced by the P15 result; Conclusion and Introduction adjusted in one or two sentences; appendix Table A.3 with P15 to P19 and three notes. P15 enters the log as Rule 1 requires; full-vocabulary scoring itself is still not in a chapter. The Nutq parts of Chapters 9 and 10 wait for the sentence feature. 115 pages, no errors. Email 44 to Dr. Lulwah drafted (augmentation results, next step sentences) |
| 2026-11-03 | Session 2 of the sentences checked and organized (60 files, 0 problems). Not in one sitting: R60 was recorded on 28 October at 08:51, between the last recordings of session 1 (08:50 and 09:27), so it is not a day apart from session 1; R59 to R31 on 2 November and R30 to R01 on 3 November. Same deviation as session 1, reported to Sulaiman. Three files are much longer than in session 1 and are left for him to confirm by ear, unchanged meanwhile: R04 `good_night02` (about 5.9 s of sound against 0.9 s, many short bursts before the words, probably his stuttering), R22 `read_message_again02` (short bursts over about 3 s, a 0.8 s pause, then 1.4 s of speech), R60 `volume_high_turn_down_please02` (an extra sound of about 0.6 s after the sentence). Dr. Lulwah's email 45 answered the open report questions (Phase 17); the report was changed the same day: Chapter 4 calls the augmentation test result inconclusive and explains the development rule (new paragraph), Chapter 5 has a new section on full-vocabulary scoring (P15, Table 5.3), and Chapters 8, 10, the Introduction and the P15 note follow; 118 pages, no errors |
| 2026-11-05 | Session 3 of the sentences checked and organized (60 files, 0 problems; order R01 to R60; R01 to R11 on 4 November and R12 to R60 on 5 November, so again not one sitting, about a day after session 2 ended). Three recordings are much longer than in sessions 1 and 2 and stay unchanged (`close_kitchen_light03`, `clean_keyboard_and_mouse_please03`, `why_computer_slow_this_morning03`, the last with a pause of about 1.4 s). Sulaiman asked about the words the list does not use. Facts, from the list, the frozen split and the word manifests (test labels only, no test output opened, so no test contact): 31 of 185 words are unused, 9 of them numbers; `yes` and `sure` are in the list but have no training sentence, because all four recordings of R10 fall in development or test. Under the planned training the unused words keep their word recordings (mean 2.9 per word, `dark` only 1) while the other words go from 3.3 to 7.4, so the unused words' share of training word tokens falls from 15.4% to 7.4%. On development all 21 recordings of unused words are right on all three LoRA runs (other words 50 to 51 of 59), partly by construction, because every word seed 1337 got wrong was put in the list. 12 of the 68 word test recordings are of unused words |
| 2026-11-05 | Sulaiman: the sentences do not have to be natural; a reviewer may ask at the defense for a live sequence such as "dark three big small". Recorded in Phase 16 ("Sentences do not have to be natural"), with what each decoder can do, the development numbers on random sequences and the steps before the defense. The 60 sentences, the sessions and the split do not change |
| 2026-11-06 | Sulaiman agreed to the held-out set of random sequences, to be recorded later, and to the split of word results into words the list uses and does not use. Recording was preferred over a no-recording test: sequences joined from word recordings have added gaps and no connected speech, and they are development data, so they choose the model but cannot give a live number. Dr. Lulwah still has to be told |
| 2026-11-06 | Session 4 of the sentences checked and organized (60 files, 0 problems; order R60 to R01; one sitting, 03:51 to 04:59 on 6 November, the first session recorded in one sitting). One file name had a stray space (`when_mother_come_home04 .wav`), corrected in `audios/sentences/4`; the audio is unchanged. No recording is much longer than in sessions 1 to 3 (`clean_keyboard_and_mouse_please04`, 5.51 s kept, matches session 3's 5.50 s), and the longest pause is 0.86 s (`search_internet_find_new_music04`). All 240 recordings are now in `data/raw_sentences/`: no duplicate audio, and the split rebuilt from the real files is 192 / 28 / 20 with `assignment_sha1` 124c66cc05b8194cc0aeff0173f5f39d3984408f, the frozen value. Recording of the 240 is finished |
| 2026-11-06 | Sulaiman listened to the three long session 2 files (`good_night02`, `read_message_again02`, `volume_high_turn_down_please02`): the sounds are his stuttering, and the files stay unchanged. He also said that most files first had stuttering like these, mostly silent, and that he cut it in Audacity before saving. This departs from the protocol ("nothing inside the sentence is edited"), so it is recorded here and must be reported. Which files were cut, and how much, was not logged. Consequence: results on the sentence partitions describe speech with most stuttering removed, while live speech at the defense is not cut. Nothing is re-recorded. Open question to Sulaiman: whether the 740 word recordings were cut the same way, because the Corpus chapter says that nothing inside the word was edited and that pauses and voiced disfluencies inside the word were kept |
| 2026-11-06 | Sulaiman dropped the held-out set of random sequences and the split of results into words the list uses and does not use, which he had agreed to earlier the same day; both may go in future work. He added a training requirement: sentences do not have to mean anything ("video medicine bed"). Recorded in Phase 16, with a proposal for random-order training examples joined from the training word recordings, waiting for his decision |
| 2026-11-06 | Sulaiman's decision on the Audacity cuts: they stay out of the report for now, and the two sentences in the Corpus chapter stay as they are; he may remove them later. He left open whether the word recordings were cut. The advice given to him was one plain sentence in the report and telling Dr. Lulwah. New report text will not say or imply that the sentence recordings are unedited |
| 2026-11-06 | Sulaiman chose the random-order training examples. Their design, the two seed 1337 runs and the rule that chooses between them are in Phase 16, fixed before any sentence model was trained |
| 2026-11-06 | The first attempt at `plain` seed 1337 (started 06:12) stopped at step 29 of 980 with "CUDA error: out of memory", before any evaluation or checkpoint and with no test contact. The likely cause is other programs on the 8 GB GPU, because training peaks near 5 GB, the error came in a very small operation, and new Chrome processes had started about 25 seconds earlier with the Android emulator already running; this is not proven. Moved to `runs/_interrupted/whisper_medium_lora_sentences_1337_oom_2026-11-06`. Restarted from zero with the same settings at 06:29; the training processes were set from BelowNormal to Normal priority, as in the earlier runs |
| 2026-11-06 | `plain` seed 1337 finished, development only (training 06:29 to 12:40, stopped at step 600 of 980, checkpoint of step 480, in standby for 179 of 368 training minutes). Real sentences 8.7% WER (8 word errors of 92, 23 of 28 fully right), real words 10.0% (73 of 80 right). The 200 sequences: free 21.95%, D1 17.72% (bonus 3), D2 22.6%, against 86.83%, 34.31% and 31.22% for the word model, which had no augmentation, so the gain cannot be split between sentences and augmentation. The real-sentence figure is not a figure for new sentences: 25 of the 28 recordings have the same text in training (3.49% WER), and "yes sure", the one text with no training recording, was wrong in 3 of 3. `random` seed 1337 started by itself at 13:31, as Sulaiman asked. Word report: `reports/sentences/whisper_medium_lora_sentences_1337_report{,_ar}.docx`, builder `analysis/sentences/build_sentence_model_report.py` |
| 2026-11-06 | `random` seed 1337 finished, development only (training 13:31 to 17:15, stopped at step 440 of 1220, checkpoint of step 320, no standby). Real sentences 9.8% WER (9 word errors of 92, 22 of 28 fully right), real words 10.0% (73 of 80 right). The 200 sequences: free 10.08%, D1 9.27% (bonus 0, 150 fully right), D2 26.67%. The rule fixed before training chose the examples: best sequence WER 9.27 against 17.72, and on the real recordings 9 against 8 word errors on sentences and 8 against 8 on words, within the margin of 3. The gain is on joined audio, the same kind of audio as the examples, and the real recordings show no gain; "yes sure", the one real text not in training, was wrong in 3 of 3 in both runs, so whether the examples help with word order in real speech is not measured. Open before the test: the plan names D2 for the sentence test, but on this model D2 is the worst of the three on the sequences, so the decoder has to be chosen again on development. Word report: `reports/sentences/whisper_medium_lora_sentences_random_1337_report{,_ar}.docx` |
| 2026-11-06 | Sulaiman agreed to the decoder check and to seeds 2024 and 42. The check ran 18:37 to 18:57 on `random` seed 1337, by the rule in Phase 16, fixed before it ran and with no test contact. On the 28 real development sentences (92 words): D1 8 word errors (8.7%, bonus 0, 22 fully right), free 9 (9.78%, 22 fully right), D2 65 (70.65%, 2 fully right). D1 and free are within the margin of 3 and D1 is lower on the sequences (9.27% against 10.08%), so **the decoder for the test is D1**. D1 and free differ on one recording. D2 returned fewer words than were said in 24 of the 28, which suggests real connected speech has too few pauses for its split; its Phase 10 numbers came from joined audio with added gaps, on the word model, and D2 was never measured on real sentences before this. So D2 no longer fits the app's sentence mode or a live demo. D2 did get "yes sure" right in 2 of 3, where D1 and free got none. The check took 20 minutes, not the 10 estimated, and its times are not used: the Windows event log shows the laptop in standby from 18:06:39 on 6 November to 03:48:36 on 7 November, which covers the whole check. Seed 2024 started at 18:57, in that same standby, and seed 42 follows it; each is followed by the same check, for the report only |
| 2026-11-07 | Sulaiman asked to hold seed 42 after seed 2024, because the PC is needed for something else. A marker file, `runs/whisper_medium_lora_sentences_random_42/train_summary.json`, makes `pdsr train` refuse, so the chain stops there with nothing trained and nothing interrupted. The folder holds no results and is deleted before seed 42 starts |
| 2026-11-07 | `random` seed 2024 finished, development only (training 18:57 on 6 November to 05:07, stopped at step 640 of 1220, checkpoint of step 520, in standby for 530 of 607 training minutes). Real sentences: free 11 word errors of 92 (11.96%, 20 of 28 fully right), D1 12 (13.04%, 20), D2 66 (71.74%, 2). Real words 5.0% (76 of 80 right). Sequences: D1 7.48% (bonus 0, 160 fully right), free 9.11% (156), D2 23.09% (102). D1 and free swapped order on the real sentences compared with seed 1337, so those sentences do not separate them; D1 stands because the choice was fixed on seed 1337. The hold worked: `pdsr train` refused at 05:45:47 and nothing trained. The chain still printed "seed 42 complete", because `set -e` has no effect in the Bash tool's shell, so the next chain checks each step explicitly. The marker folder and the two error logs were deleted |
| 2026-11-08 | `random` seed 42 finished, development only (started 20:39 on 7 November when Sulaiman said go; training to 04:43, stopped at step 600 of 1220, checkpoint of step 480, in standby from 21:50 to 04:10). Real sentences, real sentence check: D1 8 word errors of 92 (8.7%, 21 of 28 fully right), free 10 (10.87%, 20), D2 61 (66.3%, 2). pdsr eval gives free decoding 12 errors (19 of 28): the check peak-normalises the audio to -1 dBFS as the app's server does, and that changed one recording, yes_sure_s03 ("yesterday" in pdsr eval, "yes sure" in the check); on seeds 1337 and 2024 the two agree on all 28. Real words 8.75% (7 errors, 73 of 80). Sequences: D1 8.46% (bonus 0, 152 fully right), free 11.38% (136), D2 26.02% (90). Across the three seeds of `random`: D1 on the real sentences 8, 12 and 8 errors, real words 8, 4 and 7, D1 on the sequences 9.27%, 7.48% and 8.46%. "yes sure" with D1: right once in 9. All development; no test contact |
| 2026-11-08 | Sulaiman approved the test of all four sentence runs, and a local commit of only the test script and its settings (no other file, no push). Fixed before any test recording is decoded (`analysis/sentences/sentence_test.py`, `analysis/sentences/sentence_test_config.json`): on the 20 test sentences, D1 is primary (each run's own bonus from its development sequences), free decoding and D2 are secondary and come from the same pass, and closed-phrase scoring picks one of the 60 phrases; the audio is prepared as the app's server does (peak -1 dBFS), as in the real sentence check. Then `pdsr eval` on the 68 test words, compared with the augmented word run of the same seed (exact McNemar on exact-word correctness; `plain` 1337 against augmented 1337). Sentence WER gets a 95% bootstrap interval over recordings (10,000 resamples, seed 20261108). The closed-phrase variant is chosen first, on development only: V1 (sum of token log-probabilities) or V2 (per scored token), whichever gets more of the 28 real development sentences fully right with `random` seed 1337; a tie keeps V1, the frozen variant of full-vocabulary scoring. Test-set log P20 to P23, one per run |
| 2026-11-08 | Closed-phrase variant chosen on development: V1, 28 of 28 real development sentences fully right (V2 27). Settings frozen and committed in 8a7c7d5 (the script and its settings only). The first start of the test chain, 06:15, stopped at once with a KeyError: the script looked for the phrase variant at the top of the settings file instead of under `sentences`. It failed before the model loaded or any test recording was opened, so it was no test contact. The one-line fix is commit {sha}; a dry run of the scoring on the 28 development sentences, with the word step blocked, reproduced the earlier development check exactly (D1, free and D2 28 of 28 the same) and closed-phrase scoring got 28 of 28. Then the test restarted |
| 2026-11-08 | Test passes P20 (`plain` 1337, 06:19 to 06:25) and P21 (`random` 1337, 06:25 to 06:30) completed and saved. P22 (`random` 2024) started 06:30:54 and was cut off during the decoding of its test sentences when Sulaiman had to shut the PC down (restarted 07:34). Its outputs are written only at the end of the sentence loop, so nothing of that attempt was saved or seen, and its log holds only library warnings. It restarts from zero with the same frozen settings, then P23 (`random` 42) and the evaluation. Logged as an interrupted attempt in the test-set log notes |
| 2026-11-08 | Test done, once per run (P20 to P23; evaluation 07:55). 20 test sentences (68 words; 19 of the 20 have their text in training, the other is "yes sure"), D1: `plain` 1337 4.41% WER (3 errors, 18 of 20 fully right), `random` 1337 4.41% (3, 17), 2024 5.88% (4, 16), 42 1.47% (1, 19); mean of the three `random` seeds 3.92%, 17.33 of 20. Closed-phrase scoring 20 of 20 in all four runs. Free decoding close to D1 (mean 4.9%); D2 64.7% to 73.5%. 68 test words: `plain` 1337 16.2% (57 of 68; against augmented 1337: 5 fixed, 2 broken, p = 0.45), `random` 1337 17.6% (56; 5 fixed, 3 broken, p = 0.73), 2024 16.2% (57; 4 and 4, p = 1.0), 42 11.8% (61; 5 and 1, p = 0.22); mean of the three `random` seeds 15.2%. Word report `reports/sentences/sentence_test_report{,_ar}.docx`; test-set log rows and note added in `reports/thesis/_builders/latex_text.py` and the two appendix files regenerated |
| 2026-11-08 | App Sentences screen done (Sulaiman asked for it in full). The server loads a second model, the sentence model `random` seed 1337 (the seed both rules were applied on, and the seed of the app's word model; seeds 2024 and 42 load with `--sentence-run`), set in `analysis/sentences/app_sentence_config.json`: D1 at the run's own bonus (0) for any sentence, and a new `POST /phrase` with closed-phrase scoring (V1) over the 60 phrases and the next three as alternatives, with no confidence threshold. The word screen keeps the word model. The app has two modes, Any sentence and My phrases (tappable phrase list, tappable alternatives). Same-output check through HTTP on the 28 real development sentences only (`nutq_server/check_dev_sentences.py`): D1 28 of 28 the same as saved (22 fully right), phrases 28 of 28 (28 right); D1 median 3.9 s per take, phrase 0.9 s. Server tests 21 passed, app tests 38 passed, `flutter analyze` clean; golden screenshots 21 to 23. Nothing committed (Sulaiman's instruction) |
| 2026-11-08 | Contribution 1 on sentences planned and committed before anything was decoded (`40c8503`: `analysis/sentences/C1_SENTENCES_PLAN.md`, `c1_sentences_config.json`, two zero-shot sentence configs). Changed from this phase's first idea of using the Phase 16 outputs: the sentence model makes too few errors (D1 8, 12 and 8 on the 28 development sentences) to compare with a graph of 2,156 edges, so the two unadapted recognisers that built the graph decode the 220 training and development sentence recordings at the same settings; the test partition is not decoded or read. Primary: the share of in-sentence substitutions that match a graph edge, against a permutation chance level; secondary: merges, splits, boundary shifts, words alone against in sentences, and the sentence model's development errors as a description |
| 2026-11-08 | Contribution 1 on sentences run (steps 2 to 4, Sulaiman's request). Software check: both unadapted recognisers gave 80 of 80 development-word outputs identical to July. Decoding 12:34 to 12:49, train and dev only. Primary: 382 of 1,102 in-sentence substitutions match a graph edge (34.7%, 95% CI 30.3 to 39.1), chance 19.7%, p = 0.0001; exact recurrence 20; merges 4 and 19, splits 27 and 18; boundary shifts 56 vs 45.7 (p 0.04) and 74 vs 69.9 (p 0.29); Whisper right on 23.4% of words in sentences vs 16.2% alone. One descriptive count added after the run (deviation log). Word report `reports/sentences/c1_sentences{,_ar}.docx`; Section 9.7 added to the report; nothing committed after 40c8503 |
| 2026-11-08 | Contribution 2 on sentences (Sulaiman: start it fully). Plan and settings committed before measuring (`d0b4aee`). Word boundaries by forced alignment with the unadapted wav2vec2-large (torchaudio forced_align). The aligner check on the 200 joined dev sequences failed the rule fixed in advance: 60.2% of words with IoU >= 0.5 (80% needed), F1 agreement 0.74 (0.8 needed). By the rule, every F1 and duration result inside sentences is reported as unreliable and not read; the question stays open. Diagnosis added after the run (deviation log): placed spans too short (cover 70% of the word, start about 73 ms late), 7% no overlap, last word worst. F1 alone reproduced Chapter 6 exactly (560 recordings). Section 9.8 added; Word report `reports/sentences/c2_sentences{,_ar}.docx`; nothing committed after d0b4aee |
| 2026-11-19 | Dr. Lulwah (email 48, answering the shortened email 47): Contribution 2 on sentences stays an open question for future work, with no hand marking of word boundaries (only 12 shared-error words, so the comparison would stay weak); report the failed alignment check and leave F1 uninterpreted; include Contribution 1 on sentences, clearly labelled exploratory. Applied to Chapters 1, 9 and 11; upload set `reports/thesis/overleaf_update_2026-11-19/` |
