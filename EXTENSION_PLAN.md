# Extension Plan (October 2026, round 2)

What we add after the improvement round of `IMPROVEMENT_PLAN.md` (Phases 0 to 11): closing the seed gap that
reviewers may ask about, three ways to make the recogniser better, and recording sentences. Phases continue the
numbering of `IMPROVEMENT_PLAN.md`, and all of its rules still apply.
Written 25 October 2026. Update the status board whenever a step changes state, and keep the decision log at the end.

## Status board

Legend: **Done**, **In progress**, **Next**, **Waiting** (blocked on someone), **Later**, **Decide** (needs a decision
from Sulaiman).

| Phase | What | Status | Owner | Next step |
|---|---|---|---|---|
| 12 | Close gap B: seeds 2024 and 42 through Chapters 5, 7 and 8; the gate on the unadapted model | **Next** | this session | approve and commit this plan, then export the candidate lists of the two seeds |
| 13 | App: switch the recogniser to full-vocabulary scoring | **Next** | this session | after Phase 12 (no test data needed) |
| 14 | Data augmentation: LoRA trained with the existing augmentation pipeline | **Next** | this session | three training runs (about 5 hours) |
| 15 | Two-stage training: public dysarthric data first, then the speaker | **Waiting** | Sulaiman | request access to UA-Speech (and TORGO) today; the wait is the slow part |
| 16 | Sentences: record, train, test (option A or B) | **Decide** | Sulaiman | choose A or B; then the list and the protocol are committed before recording |
| 17 | Report and supervisor | **Later** | both | ask Dr. Lulwah what goes into the report (see Phase 17) |
| 18 | Explainer videos for the changed chapters | **Later** | both | after Phase 17 |

Suggested order: request the external data on day 1 (Phase 15 waits on it); then 12, 13 and 14 (computer time only);
Phase 16 recording sessions run in parallel on different days; then 15 when the data arrives; 17 and 18 last. If time
runs short, the priority is 12, 13, 14, 16, 15.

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
Applying the confusion graph or the acoustic analysis to sentences would be an optional extension, not a redo.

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

- [ ] Export the 5-best candidate lists of LoRA seeds 2024 and 42 on development, with the settings of
      `analysis/contribution1/export_beams.py` (the same decoding as P12)
- [ ] Development check: the three analyses on development only, to confirm the code runs unchanged for these seeds
- [ ] Commit the scripts and the frozen settings; then export the test candidate lists and run the three analyses
      once (one new P row: "seeds 2024 and 42 through Chapters 5, 7 and 8")
- [ ] Word report (English and Arabic)
- [ ] Report: per-seed results in Chapters 5, 7 and 8; the sentences "only seed 1337 was used" become "all three
      seeds"; appendix row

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

- [ ] Add P15 to the test-set log (whatever is decided about reporting full-vocabulary scoring)
- [ ] Correct the Chapter 8 sentence with the measured result, as a secondary output of P15
- [ ] Optional, development only: what threshold would suit the unadapted model (an explanation, not a new test)

---

## Phase 13: App: switch to full-vocabulary scoring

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

Development and test recordings are never augmented.

- Configuration: `configs/whisper_medium_lora_aug.yaml`, identical to the LoRA configuration of Chapter 4 except
  `augment: true` (same rank, schedule, early stopping on development WER every 40 steps).
- Seeds 1337, 2024 and 42.
- Pre-declared comparison: exact-word accuracy and WER against LoRA with the same seed; paired difference with a
  word-resampled bootstrap interval (as L9). All three runs are reported whatever the development result.

Steps:

- [ ] Check that `audiomentations` is installed; write and commit the configuration before the first run
- [ ] Three training runs (each scores the test partition at the end: three P rows)
- [ ] Analysis and Word report (English and Arabic)
- [ ] Report: a subsection in Chapter 4

Cost: about 1 to 1.75 hours per run, so about 5 hours. Risk: low; "no gain" is a valid result.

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
  recordings with exactly Chapter 4's recipe (seeds 1337, 2024, 42), selected on development as before.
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

### The decision: option A or B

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

Recommendation: **A**, for consistency with the corpus and the app's phrase board, unless the aim is a claim about
free speech, which needs B.

### Steps (either option)

- [ ] Sulaiman chooses A or B (and, for A, reviews the 60 sentences)
- [ ] The sentence list, the protocol (AirPods as in the corpus, sessions on different days, file names, retake rule)
      and the split rule are committed before the first recording
- [ ] Recording sessions; preparation with the corpus pipeline (16 kHz mono, same trimming)
- [ ] Training: LoRA on the 592 word recordings plus the training sentences (three seeds), development selection as
      before
- [ ] Evaluation, once, at frozen settings: the sentence test (WER, sentences fully right, by length; for A also
      closed-phrase scoring) and the 68-word test, to see whether single words got better or worse
- [ ] The app's sentence mode uses the new model
- [ ] Word report; report changes (Corpus, Chapter 4 or a new chapter, Chapter 9, Introduction, Conclusion)

Cost: Sulaiman's recording time (A: four sessions of about 20 minutes; B: two sessions of about 50 minutes), then one
or two days of computer time.

### 16b. Optional: extend Contributions 1 and 2 to sentences (add, not redo)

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

Limits: the numbers are small (option A has 240 sentence recordings, 60 in the test session), so these analyses are
exploratory and reported as such; the word boundaries are estimates; and they run after the results are known.
Do them only after the core sentence results of Phase 16, as one short section, if time allows.

- [ ] Contribution 1 extension: error-type counts and overlap with the single-word confusion graph
- [ ] Contribution 2 extension: F1 of words alone against inside sentences, and its relation to sentence errors
- [ ] One short section in the sentence chapter or section; Word report

---

## Phase 17: Report and supervisor

- [ ] Ask Dr. Lulwah: report full-vocabulary scoring (P15)? include augmentation, two-stage training and sentences?
      as sections of Chapter 4 or a new chapter? (one short email with the results that exist by then)
- [ ] P15 in the test-set log in any case (Rule 1)
- [ ] Chapter 8 corrected with the measured gate result on the unadapted model (12b)
- [ ] Chapters 5, 7, 8 updated with seeds 2024 and 42 (12a)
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
