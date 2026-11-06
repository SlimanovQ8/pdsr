# Improvement Plan (October 2026)

What we will change and improve before the report is finished, in phases, with a status board.
Written 19 October 2026. Update the status board whenever a step changes state, and keep the decision log at the end.

## Status board

Legend: **Done**, **In progress**, **Next**, **Waiting** (blocked on someone), **Later** (planned, not started),
**Decide** (needs a decision from Sulaiman).

| Phase | What | Status | Owner | Next step |
|---|---|---|---|---|
| 0 | Housekeeping: commit the L7 to L10 scripts, commit IDs in the appendix | **Done** (19 Oct) | this session | none |
| 1 | This plan, committed before any new experiment touches data | **Done** (`b329b5c`, 19 Oct) | Sulaiman | none |
| 2 | Full-vocabulary scoring: code and unit tests | **Done** (19 Oct) | this session | none (greedy check runs in Phase 3) |
| 3 | Full-vocabulary scoring: development evaluation, then freeze | **Done**: V1 frozen (20 Oct, approved by Sulaiman) | this session | none |
| 4 | Full-vocabulary scoring: one frozen pass on the test partition (P15) | **Done** (20 Oct): LoRA 1337 55 to 57 of 68; in the report since 3 Nov (her email 45) | - | done; P15 in the appendix log since 28 Octrt |
| 5 | Report update for the new results | **Done** (3 Nov) | - | Chapter 5 section on full-vocabulary scoring, as Dr. Lulwah asked in email 45; Chapter 9 waits for the sentence feature |
| 6 | Nutq connected to the real recogniser (PC server) | **In progress**: connected, live demo 19 Oct | other session (`pdsr-c3`) | cleanup and formal checks |
| 7 | New recording session of the 185 words (time-separated test) | **Decide** | Sulaiman | can run as a live session in the app, like Phase 10 |
| 8 | Explainer videos in the plain-words style | **Waiting** | both | Ch3 can start; the rest wait for Phases 5, 10 and 11 |
| 9 | Supervisor | **Next** | Sulaiman | send the email that Chapters 7 and 8 are ready (asks: limitations per chapter or one section in the Conclusion; Ch9 and Ch10 after the sentence feature); mention full-vocabulary scoring |
| 10 | Sentences in Nutq (section of Chapter 9) | **Done** (21 Oct): sentence mode in the app, D2 frozen; no logged session (his decision) | Sulaiman | use it; a logged test stays possible later |
| 11 | Report finishing from her email 42 | **Waiting**: Ch7, Ch8 and summary removal done | this session | her answer on limitations; Ch9 and Ch10 after Phase 10 (his email); abstracts last |
| 12 to 18 | Next round: seed gap, app word scoring, augmentation, two-stage training, sentences | see `EXTENSION_PLAN.md` | both | its own status board |

Suggested order: 1, 2, 3, 4 (full-vocabulary scoring is also the building block for sentences), then 10, with 6
finishing in parallel; 5 and 11 together once the results are in; videos last.

## Why this plan exists

The report is nearly complete, but these things can still make it stronger while keeping it about one speaker:

1. **An algorithm that attacks the errors the report could not fix.** Chapter 5 shows that the adapted model's errors
   cannot be repaired by re-ranking, because the correct word is never among Whisper's five candidates.
2. **A working app.** Chapter 9 says no model runs in Nutq. Since 19 October the app sends each recording to the
   adapted model on the laptop and shows the result (informal live demo, Teams T1).
3. **Sentences.** Planned since the 21 June meeting ("This will be extended to sentences in the future") and approved
   by Dr. Lulwah on 19 October ("sure let's do that"); tested live in the app and reported in Chapter 9.
4. **Her structural requests (email 42):** tested app separate from the intended system, Chapter 8 wording, a short
   limitations section, a clear discussion of the contributions, scoped claims, correct cross-references.

## Rules that apply to every phase

- The test partition is used **once per experiment**, only after the configuration is frozen and committed. Every
  contact with test data gets a row in the test-set log (Appendix, `_builders/latex_text.py`): a **P** row for a
  planned evaluation, an **L** row for a later analysis.
- Every choice (variant, threshold, setting) is made on **development data only**.
- Null or negative results are reported as they are. "No improvement" is a valid outcome.
- Results are reported with the supervisor's standards: exact-word accuracy and WER, paired differences with
  resampled bootstrap 95% intervals, the unit of analysis stated, every aggregation labelled.
- Claims are scoped to this speaker and the evaluated setup; established results are kept apart from interpretations
  and proposed future work (email 42).
- Informal demonstrations (such as the 19 October video) are never reported as results.
- Each completed run gets a full Word report in `reports/` (per-run report convention).
- Plans, protocols and frozen configurations are committed **before** the runs or recordings they govern, so their
  dates are provable (the Contribution 1 and 2 plans were not in git; this time they are).
- No em dashes or en dashes in any file. Report text says "this report", never "thesis".

## Phase 0: Housekeeping (Done)

- [x] `analysis/contribution2/robustness_checks.py` committed in `56e661e` (log rows L7, L8)
- [x] `analysis/adaptation/seed_analysis.py` committed in `d7dfd2e` (L9)
- [x] `analysis/contribution1/graph_free_check.py` committed in `367c838` (L10)
- [x] Appendix: "pending" replaced by the commit IDs; notes say the code was committed after the analyses ran, with no
      change to the analysis code
- [x] `report_full.pdf` (111 pages, no errors), `report_overleaf.zip` and `reports/thesis/CHANGES.md` updated

## Phase 1: This plan

- [x] Sulaiman reads and approves this plan
- [x] Commit this file (its commit date is the pre-registration date of Phases 2 to 4): `b329b5c`, 19 October 2026 22:10

## Phases 2 to 5: Full-vocabulary scoring

### The idea in plain words

Today the system works in two steps: Whisper writes down its five best guesses, then the re-ranker picks the
vocabulary word closest to those guesses. If all five guesses are wrong, the re-ranker cannot help. On the
development partition the adapted model (LoRA seed 1337) is right on 71 of 80 recordings, and for **all 9 errors the
correct word is in none of the five guesses**. The five guesses are usually the same word five times.

Full-vocabulary scoring skips the guessing. For each recording it asks the model a different question 185 times:
*"how well does this word fit this audio?"*, once for every word in the vocabulary, and picks the word that fits best.
For example, if Whisper's five guesses are all *bedroom*, the old method can only choose between words that sound like
*bedroom*; the new method also scores *bathroom* directly, and picks it if the model finds it a better fit.

### The idea technically

- For a recording with encoder output `E`, and for each vocabulary word `w`, compute the decoder's log-probability of
  the exact token sequence that was used as the training label for `w` (same tokenizer call as
  `pdsr/data/dataset.py`, same forced prompt as decoding, ending with `<|endoftext|>`), by teacher forcing.
- The prediction is `argmax_w score(w)`. The encoder runs once; the 185 label sequences go through the decoder as one
  padded batch, with log-probabilities gathered only on real tokens. Log-softmax in fp32.
- This is constrained recognition over a closed vocabulary (forced-alignment style scoring), not re-ranking: it does
  not depend on beam search at all.
- Leave-word-out (Chapter 8) needs no new computation: drop the held-out word from the 185 saved scores and take the
  argmax of the rest.
- A confidence signal comes for free: the margin between the best and second-best score.
- For sentences (Phase 10) the same scorer becomes one step of a vocabulary-constrained beam search: at each step the
  next word is one of the 185 words, scored by the same model.

### What it can and cannot show

- It can recover errors where the right word was never in the beam. It can also **break** recordings that are right
  today, if another word scores higher. The paired counts (fixed and broken) are reported either way.
- Like the re-ranker, it always returns a vocabulary word, so words outside the vocabulary still need the routing gate
  of Chapter 8.
- It does not change the model. Adaptation results (Chapter 4) stay as they are.

### Phase 2: Code and unit tests

Files (all committed):

| File | Purpose |
|---|---|
| `analysis/contribution1/vocab_scoring.py` | `score_vocab(model, processor, features, words) -> scores`; label sequences built with the training tokenizer |
| `tests/test_vocab_scoring.py` | unit tests below |
| `analysis/contribution1/vocab_scoring_dev.py` | development evaluation (Phase 3) |
| `analysis/contribution1/vocab_scoring_config.json` | frozen configuration (end of Phase 3) |
| `analysis/contribution1/vocab_scoring_test.py` | the single test pass (Phase 4) |

Saved outputs: `runs/<run>/vocab_scores_<split>.jsonl`, all 185 scores per recording, so later analyses never need to
run the model again.

Unit tests:

- [x] The label sequence used for each word equals the training label ids from `pdsr/data/dataset.py`
- [x] Batched scores equal one-word-at-a-time scores (checks padding and masking)
- [x] Scores equal a manual teacher-forced forward pass on a small fixture
- [x] Same input twice gives identical scores (determinism)
- [x] Leave-word-out helper returns the argmax over the remaining words
- [x] On development clips where greedy decoding outputs a vocabulary word, that word's score matches the greedy
      sequence log-probability within fp16 tolerance (sanity check, run in Phase 3: largest difference 0.009)

### Phase 3: Development evaluation, then freeze

Systems (development partition only): unadapted Whisper-medium (`whisper_medium_zeroshot_1337`) and LoRA seed 1337
(`whisper_medium_lora_1337`), as in Chapter 5; LoRA seeds 2024 and 42 as a stability check.

Pre-declared variants (no others will be tried):

- **V1**: sum of token log-probabilities of the label sequence.
- **V2**: V1 divided by the number of label tokens (the same length normalisation as the beam scores already saved).

Selection rule: the variant with the higher exact-word accuracy for LoRA seed 1337 on the development partition; on a
tie, V2 (it matches how the system already scores its beams).

Steps:

- [x] Run both variants on the development partition for all four systems; save all scores
- [x] Report on development: exact-word accuracy, WER, fixed and broken against beam 1 and against the re-ranker,
      time per recording
- [x] Leave-word-out on development (from the saved scores)
- [x] Margin threshold for the strong / unsure outcomes, chosen on development only (for Nutq; reported as a
      development result)
- [x] Word report: `reports/contribution1/vocab_scoring_dev.docx` (and `_ar`)
- [x] Write the chosen variant into `vocab_scoring_config.json` and **commit it** (the freeze): V1, approved by Sulaiman on 20 October

### Phase 4: One frozen test pass (test-set log P15)

Pre-declared outputs, all from one run of `vocab_scoring_test.py` at the frozen configuration:

- **Primary**: exact-word accuracy of LoRA seed 1337 on the 68 test recordings with full-vocabulary scoring, against
  the same model's beam 1 (55 of 68). Paired difference with a word-resampled bootstrap 95% interval (10,000
  resamples, fixed seed), plus counts fixed and broken.
- **Secondary**: the same for unadapted Whisper (against the re-ranker's 5 to 10 of 68) and for LoRA seeds 2024 and 42;
  WER for all; Auto mode of Chapter 8 with full-vocabulary scoring in place of the re-ranker (gate unchanged,
  threshold 0.18), in-vocabulary and under the leave-word-out simulation.

Steps:

- [x] Run once; save the scores and the summary (20 October, 02:34 to 03:05; `reports/contribution1/vocab_scoring_test_results.json`)
- [x] Add row P15 to `_builders/latex_text.py` (28 October, Table A.3 with the extension rows; EXTENSION_PLAN Rule 1)
- [x] Commit the results with the script: the script was committed with the freeze (`0eba951`) before the run; the
      result files stay local (`reports/` and `runs/` are not in git)
- [x] Word report: `reports/contribution1/vocab_scoring_test.docx` (and `_ar`)

### Phase 5: Report update

- [x] Chapter 5: a new section on full-vocabulary scoring (method, development choice, test result, what it fixes and
      breaks). The finding "the correct word is never among the candidates" becomes the motivation. (3 November,
      Section 5.8 and Table 5.3; gain called modest, interval reaching zero, as she asked)
- [x] Chapter 8: Auto mode with the new scorer, if Phase 4 reports it (stated in the Chapter 5 section: unchanged,
      55 of 68; Chapter 8 cites the section for the gate on the unadapted model)
- [ ] Chapter 9: which scorer the server uses, once Phase 6 settles it
- [ ] Chapter 10 (Conclusion): findings and future work. The item "candidate lists with more variety" is partly
      addressed and is reworded.
- [x] Appendix: row P15
- [ ] `REPORT_FACTS.md`, `CHANGES.md`, rebuild the PDF and the Overleaf zip, `check_tex.py` clean

## Phase 6: Nutq connected to the real recogniser (In progress, other session)

Owned by the other session working in this repo (`pdsr-c3`). This plan does not edit `nutq/` or `nutq_server/` while
that work is open. Seen on 19 October 2026:

- [x] `nutq_server/server.py`: PC server with LoRA seed 1337 merged in fp16, 5 beams, the Chapter 5 re-ranker at
      gamma 1.0; strong / unsure / didn't-catch from a beam log-probability threshold of -0.1 chosen on development
      data; uploads deleted after decoding; adds peak normalisation to -1 dBFS for live audio (not part of the
      offline pipeline)
- [x] `tests/test_nutq_server.py` exists
- [x] App records real 16 kHz mono WAV and asks for the microphone permission (`nutq/lib/services/recorder.dart`)
- [x] App sends each recording to the server (`nutq/lib/services/server_asr.dart`)
- [x] Informal live demo on the phone, 19 October about 9:35 (video `09-35-46.mp4`, sent to Dr. Lulwah on Teams):
      four strong results (Always, Brother, Drink, Thirsty) and two unsure results with alternatives (That; Kitchen).
      Not an evaluation; not reported as a result.
- [ ] App text: the transcribing screen says "whisper-medium · AdaLoRA · on-device"; it should name LoRA and say the
      recognition runs on the laptop. Same fix in the README and `pubspec.yaml` description
- [ ] App: remove the demo history seed; show real numbers on the model card
- [ ] Code tests for the HTTP engine (slow or failed connection) and the recorder
- [ ] Same-output check: the 80 development recordings sent through the server give the same words as the offline
      pipeline (with and without the peak normalisation, to show its effect)
- [ ] Latency on the phone: time from tapping stop to the result, median and 90th percentile
- [ ] If Phase 4 supports it, switch the server from the re-ranker to full-vocabulary scoring, using the margin
      threshold from Phase 3
- [ ] The report must say that audio leaves the phone in this setup (it breaks the design rule "audio stays on the
      device"), and keep on-device recognition as future work

## Phase 7: New recording session of the 185 words (Decide)

A fresh session of the 185 words, recorded weeks after the corpus, tests what matters for daily use: does the system
still work on a new day? It needs no retraining. If recorded through the Nutq app, it is also the formal live test.
It can share recording days with Phase 10.

If chosen, before recording:

- [ ] Write the protocol (words, order, number of takes, microphone: AirPods as in the corpus; optionally a second
      round on the phone microphone) and commit it
- [ ] Keep these recordings out of the existing split; they are a new, separate evaluation set
- [ ] Report: exact-word accuracy, the mix of strong / unsure / didn't catch, corrections, latency

## Phase 8: Explainer videos

- [x] Chapter 4 in the plain-words style (EN and KW, 19 Oct)
- [ ] Chapter 3 rewrite: can start now (her comments on Chapter 3 are already handled); also removes the three scenes
      that quote text cut from the report
- [ ] Chapters 5 to 8: after Phase 5 and her comments (the videos quote the report word for word)
- [ ] Chapters 9 and 10: after Phases 6, 10 and 11
- [ ] Background video scene 24 says 283 words; the report says 291
- [ ] Chapter 8 video: scenes 2, 6, 10, 17, 18 and 19 quote wording changed on 19 Oct (scope edits); the rewrite
      in the new style must quote the new text
- Chapter summaries are no longer in the report (19 Oct) but the videos keep their summary scenes; the quotes are
  checked against `video/summaries/` (written by `build_report.py`)

## Phase 9: Supervisor

- [x] Her reply to email 41 (email 42): chapter list broadly complete; requests collected in Phase 11
- [x] Teams T1 and T2 (19 Oct): live demo shown; sentences approved
- [x] The "two additions" email drafted on 19 October is dropped (his decision). Mention full-vocabulary scoring in
      the next update instead, with the Phase 4 result if it is ready
- [x] Where the sentence work goes: a section of Chapter 9, so the chapter list she approved stays as it is (his
      decision, 19 Oct)
- [ ] Tell her when Chapters 7 to 10 are ready for review (her request in email 42)
- [ ] Add every email and Teams message to `reports/thesis/SUPERVISOR_EMAILS.md`

## Phase 10: Sentences, tested live in Nutq (approved by Dr. Lulwah, Teams, 19 October 2026)

His decisions (19 October):

- The sentence work is a **section of Chapter 9** (The Nutq Mobile App), not a new chapter, so the chapter list she
  approved in email 42 stays as it is.
- Sentences are tested **live in the app**, with **no audio saved**: each take is decoded on the laptop and only the
  text results are logged.
- The 60 test sentences are fixed in advance: `analysis/sentences/live_sentences.json`, built and checked by
  `analysis/sentences/build_live_sentences.py`.

### In plain words

Today every recording holds one word. A sentence holds several, for example *"bring water please"*. The adapted model
learned from single words only, and it writes exactly one word for every test recording, so on a sentence it will
most likely write one word and miss the rest. A new decoder lets the same model write several vocabulary words in a
row.

The 185 words have no "I", "want", "the", "my", "is", "on", "off" or "you", so a sentence like *"I want water"* cannot be
recognised in full. The test sentences are therefore short telegraphic phrases, as often used in AAC.

### The 60 sentences

- 20 of two words, 20 of three, 15 of four and 5 of five (185 words in total, 100 different vocabulary words), from
  all 9 categories, in the style of daily communication.
- Every word is checked against the 185-word vocabulary by the build script.
- The test order is shuffled once with a fixed seed (20261019), so the long sentences are not all at the end.
- Five practice sentences, not among the 60, are for checking the app before the session: hello brother, open door
  please, call sister later, drink water now, turn right here.

### Technically

- **Sentence decoder (no new training).** A vocabulary-constrained beam search: each step appends one of the 185 words,
  scored by the adapted model with the Phase 2 scorer, until the end token wins. This is why Phases 2 to 4 come first.
- **Paired comparison on the same take.** Each live take is decoded twice on the laptop: free decoding (the adapted
  model's own text) and the constrained sentence decoder. Both outputs are logged, so the two are compared on
  identical audio without saving it.
- **Settings chosen on development data only, before the live session.** No sentence recordings exist, so the
  development sentences are built by joining development-partition word recordings with a short pause. Joined words
  differ from connected speech, and the report says so. Test-partition recordings are never used for this.
- **Metrics.** WER over the 185 words of the 60 sentences (substitutions, deletions, insertions), sentences fully right
  out of 60, results by sentence length, latency; paired difference (constrained minus free) with a
  sentence-resampled bootstrap 95% interval.
- **What not saving the audio means.** Each take is decoded once, live, by the decoders fixed before the session. The
  results cannot be recomputed later with another decoder, and training on sentences (which would need saved
  recordings) stays future work. The report states both.

### Decoder design (pre-declared on 20 October 2026, before any sentence audio was decoded)

Two designs are compared on development data; the better one is frozen and used live.

- **D1, constrained beam search (the design named above).** A hypothesis is a sequence of vocabulary words. It is
  scored as the decoder log-probability of `processor.tokenizer(" ".join(words)).input_ids` after the forced prompt,
  the multi-word form of the frozen V1 label score (the first word without a leading space, as in training; later
  words with one, as the tokenizer writes them). At each step every kept prefix is extended by each of the 185 words;
  the 4 best prefixes (beam width 4, fixed) are kept, scored without the end token, and every extension is also a
  finished hypothesis, scored with the end token. At most 6 words (fixed). The output maximises the finished score
  plus lambda times the number of words. The adapted model only ever saw one word per clip, so its end token is
  likely to win after the first word; lambda, a word insertion bonus, is the only tuned setting, chosen on
  development data from {0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20}; ties go to the smaller value.
- **D2, split at pauses, then score each part.** The take is cut into parts at pauses with the corpus trimming
  criterion (librosa `effects.split`, 40 dB below the take's peak, frame 512, hop 128). Parts less than 0.15 s apart
  are merged, parts shorter than 0.15 s are dropped, each part gets up to 0.2 s of the take's own audio on each side
  (as the training clips), and each part is recognised with the frozen V1 single-word scorer. Nothing in D2 is tuned.
- **Free decoding**, the adapted model's own text (the Nutq server's beam search, width 5), is the baseline and is
  logged for every live take.

**Amendment before any decoding (20 October 2026).** Building the development sentences showed that the corpus
trimming rule (40 dB below the clip's peak) hears the background of most clips as sound: it finds background at both
edges of only 168 of the 592 training clips (which is also why trimming shortened only 202 of the 740 corpus files).
With it, D2 could not find pauses and the sentence builder could not find the words' edges. The threshold is
therefore chosen from the training clips by a rule written before the count (`analysis/sentences/pause_threshold.py`):
the value, among 40, 35, 30, 25 and 20 dB, with the most clips that give exactly one part with at least 0.1 s of
background before and after it. 20 dB won (493 of 592; 30 dB 489, 25 dB 492, 40 dB 137). It replaces 40 dB in D2 and
is used to find the words' edges when building the development sentences. Nothing else changed, and no sentence had
been decoded.

**Development sentences.** No sentence recordings exist, so 200 development sentences are built from the 80
development recordings (71 words): 67 of two words, 67 of three, 50 of four and 16 of five (the proportions of the
live list), with distinct words within a sentence, drawn with seed 20261020. The recordings are joined end to end,
and the gap between two words is drawn uniformly from 0.1 to 0.4 s and filled with the recordings' own background
sound (each clip keeps 0.2 s of its padding at each end, so 0.4 s is the most available). Joined isolated words are
not connected speech: the live session is the real test, and the report says so. No training or test recordings are
used.

**Selection rule.** Lower WER over the 200 development sentences (lambda chosen for D1 first); a tie goes to D1.
Reported on development: WER, sentences fully right, results by sentence length, time per sentence, and the
free-decoding baseline. Word report: `reports/sentences/sentence_decoder_dev.docx`. The chosen design and its
settings are written to `analysis/sentences/sentence_config.json` and committed before the live session.

**Live outputs** (from the session's text log, `runs/live_sentences/<session>.jsonl`). Primary: WER and sentences
fully right for the frozen decoder against free decoding on the same takes, with a paired, sentence-resampled 95%
bootstrap interval (10,000 resamples, seed 20261021). Secondary: the other design (also logged on every take,
exploratory), results by sentence length, latency. The app shows the frozen decoder's result after each take, as in
normal use.

### Protocol (fixed and committed before the session)

- AirPods, as in the word corpus.
- The app's test mode shows the target sentence (ID and text), so the reference is known. The server logs, per take:
  sentence ID, reference, the output of each decoder, the app outcome, latency and time. Text only, no audio.
- One take per sentence, in the listed order. One retake only if a take was cut off by a tap error, and the retake is
  logged.
- Practice only on the five practice sentences, never on the 60.
- No setting changes during the session. If something must change, stop, log it, start a new session, and report every
  session.

**Change of plan (21 October 2026, his decision).** He does not want the fixed 60-sentence session with a
log: he wants to say any sentence in the app and see whether it is recognised. The app's Sentence test screen was
replaced by a plain **Sentences** screen (Settings, then Sentences): tap, say a sentence, tap, and the frozen D2
result is shown with Speak it and Hear my recording; nothing is logged, and the server skips the logging-only
decoders. Consequence for the report: Chapter 9 can describe the sentence mode and report the development check
(200 joined sentences), but there is no measured live accuracy for sentences; any live use is informal. The
server still supports a logged session (`/sentence` with a session header, `live_results.py`) and the fixed list
stays in `analysis/sentences/live_sentences.json`, so a formal test can still be run later.

### Steps

- [x] 60 sentences and 5 practice sentences written and checked (19 Oct)
- [x] Commit the list with this plan, before any decoder code (`b329b5c`)
- [x] Phase 2 scorer (done by the Phase 2 session; V1 frozen)
- [x] Decoder design pre-declared above and committed before any sentence audio was decoded
- [x] Sentence decoders D1 and D2 with unit tests (`analysis/sentences/sentence_decoder.py`,
      `tests/test_sentence_decoder.py`; committed in 00854c4 before decoding)
- [x] Speed fixes during the development check, all giving identical outputs (checked on the first 10
      development sentences against the first run, every bonus value and D2): one cross-attention call for a
      whole batch instead of one per sequence, the output layer only where a token is scored, one batch per
      D1 step, and an opt-out of Windows power throttling for the decoding process
- [x] Nutq server sentence mode (`/sentence`, text-only log, reference looked up from the fixed list) and the
      app's Sentence test screen (Settings, then Sentence test); the server answers with the frozen design
      first and logs free decoding and the other design after the reply
- [x] Development check on the 200 joined development sentences (20 Oct): free decoding WER 86.8% (4 of 200
      fully right; one word written for 173), D1 with bonus 4 (chosen from the grid) 34.3% (76 fully right),
      D2 31.2% (74 fully right). By the rule (lower WER), **D2 is frozen** in `sentence_config.json`
      (commit 057b072). Word reports: `reports/sentences/sentence_decoder_dev.docx` and `_ar.docx`
- [x] Server: sentence mode and the text-only log (commit de7ac44); app: Sentence test screen (Settings, then
      Sentence test), 22 app tests pass, analyzer clean
- [~] Live session with a log: dropped on 21 Oct (his decision); sentence mode is used informally instead
- [ ] Report: Chapter 9 section (protocol, results, limits); Introduction (scope); Conclusion; abstracts

## Phase 11: Report finishing, from her email 42

- [ ] Contents and Chapter 9: clearly separate the **tested** Nutq app (what ran live, how it was checked) from the
      **intended** system (on-device recognition, calibrated outcomes, daily use). Chapter 9 changes anyway, because
      the app is now connected (Phase 6).
- [x] Chapter 8: it is a dictionary-expanded extension tested with simulated OOV words, not newly recorded unseen
      words. Title, Introduction and Chapter 8 say so (her wording added 19 Oct); the Conclusion and abstracts are
      checked again when they are revised
- [ ] Conclusion: keep the existing Limitations section short; add a clear final discussion of the contributions
      (the Conclusion now has Findings, Limitations, Future Work and Closing Remarks)
- [x] Chapters 7 and 8: claims scoped to this speaker and the evaluated setup; established results separate from
      interpretations and future work; Chapter 7 gained a Limitations section (19 Oct, see `CHANGES.md`)
- [ ] Chapters 9 and 10: the same, when they are revised
- [ ] Chapter numbering and cross-references match the final structure
- [ ] Abstracts (English and Arabic) rewritten last, once the report is settled
- [ ] Email her that Chapters 7 to 10 are ready for review

## Improvements considered (decision log)

| Improvement | Decision | Reason |
|---|---|---|
| Full-vocabulary scoring | **Do** (Phases 2 to 5) | Targets the errors re-ranking cannot fix; cheap; fits the app's closed vocabulary, gives a confidence signal, and is the building block for sentences |
| Nutq on a PC server | **Doing** (Phase 6) | Fastest way to a real end-to-end system and real latency numbers; connected and shown live on 19 Oct |
| Sentences | **Do** (Phase 10), changed on 19 Oct | Approved by Dr. Lulwah on Teams ("sure let's do that"); planned since 21 June. Tested live in Nutq with no audio saved and reported in Chapter 9 (his choice). Earlier this plan said no because everything is built for single words; that is why the sentences use only vocabulary words and the decoder needs no new training |
| New session of the 185 words | **Decide** | Larger, time-separated test; about an hour of recording; no retraining; can share days with Phase 10 |
| Data augmentation or tuning on development data | **No** | `pdsr/data/augment.py` exists but every reported run had it off; using it rewrites Chapter 4 and its new video, and 80 development recordings make small gains hard to trust |
| LoRA on wav2vec2 (matched comparison) | **No**, future work | Already scoped as "fixed, untuned settings"; would need three runs, new log rows and a Chapter 4 rewrite |
| Smaller Whisper (small or base) with LoRA | **Only if** Nutq goes on-device | Needed only to run on the phone |

## Change log of this plan

| Date | Change |
|---|---|
| 2026-10-19 | Plan written; Phase 0 done; Phase 6 status taken from the files of the other session |
| 2026-10-19 | Her email 42 and the Teams messages added: Phase 6 connected with a live demo; sentences approved (new Phase 10, decision changed from no to do); her structural requests (new Phase 11); Phase 9 updated; the two-additions email was not sent |
| 2026-10-19 | His decisions: two-additions email dropped; her email 42 is dated 19 Oct; sentences tested live in Nutq with no audio saved, as a section of Chapter 9; the 60 sentences written and checked (`analysis/sentences/`) |
| 2026-10-19 | Chapters 7 and 8 adjusted to her email 42; chapter summaries removed from the report (kept for the videos) |
| 2026-10-20 | Phase 3 frozen: V1, approved by Sulaiman (`0eba951`). Phase 4 single test pass run (test contact P15, 02:34 to 03:05): LoRA seed 1337 55 to 57 of 68, none broken. By his decision the result is kept out of the report (no P15 row in the appendix, no chapter text, no facts files) until he checks with Dr. Lulwah; it is recorded only here and in `reports/contribution1/vocab_scoring_test.docx` |
| 2026-10-20 | Phase 10 decoder design pre-declared (D1 constrained beam search with a tuned word bonus; D2 split at pauses with the frozen V1 scorer; joined development sentences; selection rule; live outputs) |
| 2026-10-20 | Phase 10 amendment before decoding: pause threshold 20 dB (chosen on training clips by a fixed rule) instead of the 40 dB trimming rule, for D2 and for building the development sentences |
| 2026-10-20 | Phase 10: decoders, server sentence mode and app test screen built; speed fixes with identical outputs |
| 2026-10-20 | Phase 10 development check done; D2 frozen (057b072); server committed (de7ac44); app built for the live session |
| 2026-10-21 | Phase 10 changed by his decision: plain sentence mode in the app instead of the logged 60-sentence session; back button to cancel a take on the dictation screen |
| 2026-11-03 | Phase 5 done after Dr. Lulwah's email 45 asked for full-vocabulary scoring in Contribution 1: Chapter 5 new section (method, V1 chosen on development, test 55 to 57 of 68 for seed 1337, +2.9 points with interval 0.0 to 7.5, described as modest; seeds 2024 and 42; unadapted 5 to 14; top-3 63 of 68; Auto unchanged); Introduction, Conclusion, Chapter 8 and the P15 note updated. Chapter 9 (which scorer the server uses) waits for the sentence feature |
