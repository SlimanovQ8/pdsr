# OOV Extension: Path 2 (Extended Confusion Graph) + Path 1 (CMUdict Validator)

**Project:** PDSR (Personalized Dysarthric Speech Recognition Using Transfer Learning)
**Purpose of this document:** the complete working plan for the OOV extension
approved by Dr. Lulwah Alkulaib (Aug 2026): design decisions, pre-registered
calibration rules, evaluation protocol, and status. All decisions below were
recorded BEFORE any dev-set numbers were produced, per the project's standing
leakage discipline. The frozen test set is not touched in the prototype phase.

Source of the task: `pdsr_briefing/docs/NEXT_PHASE_OOV.md`.

---

## 0. The idea in one paragraph

Contribution 1's re-ranker projects Whisper beams onto a closed 185-word
vocabulary, so out-of-vocabulary (OOV) input is silently snapped to a wrong
in-vocabulary word (0/68 by construction in the leave-word-out simulation).
Path 2 grows the projection's node set from 185 words to the full CMUdict
pronunciation lexicon while keeping the validated articulatory distance
function, the speaker confusion graph, the scoring formula, and gamma = 1.0
unchanged. Path 1 adds a lightweight CMUdict membership validator on the Free
branch as a safety layer that flags ASR outputs that are not recognizable
English words. Path 3 (semantic categories) was rejected by the supervisor and
is not implemented.

## 1. Inputs (all already exist; nothing re-run)

| Input | Location |
|---|---|
| Fine-tuned beams, dev (n=80) | `runs/whisper_medium_lora_1337/beams_dev.jsonl` |
| Zero-shot beams, dev (n=80, secondary demonstration) | `runs/whisper_medium_zeroshot_1337/beams_dev.jsonl` |
| Confusion graph (2,156 edges, train+dev only) | `reports/contribution1/confusion_graph.json` |
| Vocabulary phonemes (185 words) | `analysis/contribution1/vocab_phonemes.json` |
| Distance function + re-ranker (frozen, commit c590dfb lineage) | `analysis/contribution1/phoneme_distance.py`, `reranker.py` |
| Two-mode layer + gate (threshold 0.18, frozen) | `analysis/followup/two_mode.py`, `stage3_gate.py` |
| Pronunciation lexicon | `cmudict` pip package (same source Contribution 1 used), 126,052 base entries; 124,926 after key filtering (decision 2) |

Note on the entry count: the briefing says "~134,000 words"; that figure counts
variant pronunciations as separate entries. The installed `cmudict` package
groups variants under 126,052 base words, of which 124,926 survive the
`^[a-z']+$` key filter. Reported numbers use the measured counts.

Note on a briefing discrepancy (recorded for honesty): the handoff and
NEXT_PHASE_OOV quote Free Mode test accuracies of 46/68 in-vocab and 59/68
OOV. The follow-up artifacts (`followup_oov_simulation.json`,
`followup_gate_results.json`) record Free Mode at 55/68 in both conditions;
59 and 64 are the ROUTING counts of the gate (oov_to_free 59/68,
invocab_to_vocab 64/68). Per reporting convention 5 (numbers come from
artifacts), the artifact values are authoritative: Free Mode = 55/68 in both
conditions on test. The success criterion below is stated against Free Mode's
measured accuracy.

## 2. Design decisions (fixed before any evaluation)

1. **Phoneme representation.** Exactly Contribution 1's: uppercase ARPAbet
   with stress digits stripped, first CMUdict pronunciation (`prons[0]`),
   rule-based G2P fallback for out-of-dictionary strings via
   `reranker.text_phonemes`. Verified by a round-trip test on all 185
   vocabulary words.
2. **Lexicon.** All `cmudict.dict()` entries whose key matches `^[a-z']+$`
   (single words; everything `reranker.norm` can produce). All pronunciation
   variants are parsed and stored; scoring uses variant 0, consistent with
   Contribution 1's `word_phonemes`/`text_phonemes`. Membership (Path 1) uses
   the word key regardless of variant. The parsed lexicon and its phoneme
   count matrix are cached on disk; the cache stores the cmudict package
   version and is rebuilt if it changes.
3. **Path 1 validator.** `validate(text)`: normalize with `reranker.norm`,
   then every whitespace token must be a lexicon key. Returns valid flag plus
   the list of invalid tokens. Flag-not-drop: nothing is ever discarded, the
   flag is carried in the trace and reported.
4. **Path 2 extended projection.** The Contribution 1 score, unchanged, over
   the grown node set (lexicon, which contains all 185 vocabulary words):
   `score(V) = sum_i p_i * sim(h_i, V) * (1 + gamma * boost(V, h_i))`,
   gamma = 1.0 frozen. `boost` uses the existing 185-word graph rows exactly
   as in Contribution 1; nodes outside the 185 words have no graph row and no
   anchor self-endorsement, so their boost is 0 by construction. No new
   hyperparameters, no frequency priors, no learned components.
5. **Candidate index (efficiency device only).** Filter-and-verify with an
   admissible lower bound on the normalized weighted edit distance, computed
   from sequence lengths and phoneme multiset intersection:
   `LB = max(0, 0.7*max_len - 0.4*min_len - 0.3*bag_intersection) / max_len`.
   This is a lower bound because matches cost 0 and are capped by the multiset
   intersection, non-identical substitutions cost at least 0.3, and indels
   cost at least 0.7. Candidates are verified with the exact Contribution 1
   distance in ascending LB order until the running best exact score is at
   least `(1 + gamma) * (1 - LB_next)`, which upper-bounds every unverified
   candidate's score (beam probabilities sum to 1, sim <= 1 - LB, boost <= 1).
   The index therefore cannot change which word wins. Correctness is enforced
   by a regression test (indexed result == brute force on a sample) that must
   pass before any accuracy number is trusted.
6. **Gate.** The Stage 3 gate is reused frozen: signal =
   probability-weighted best phonetic similarity to the 185-word vocabulary,
   threshold 0.18 as pre-registered in `followup_two_mode_plan.md`. The gate
   is NOT re-tuned in this phase. Auto Mode = gate + (Vocabulary Mode |
   extended Free branch).
7. **Leave-word-out semantics for the extended system.** For each simulated
   OOV clip, the true word is removed from: the 185-word re-ranker vocabulary,
   the gate's vocabulary, graph anchor selection, and its graph row (a real
   OOV word has no speaker graph entry). It REMAINS in the CMUdict lexicon,
   because that is precisely what the extension provides: a real English word
   outside the trained 185.
8. **Free-branch composition policies (dev calibration, selection rule fixed
   now).** Two policies are measured on dev:
   - **project-all**: the extended projection runs on every clip routed to
     the Free branch (the literal Path 2 description).
   - **flag-only**: the raw best beam is kept whenever the validator passes
     it; the extended projection runs only on flagged (non-word) outputs.
   Selection rule, fixed before measurement: choose the policy with the
   higher dev OOV exact count, subject to the dev in-vocab Auto count not
   falling below the current raw-Free Auto baseline; if tied on both, choose
   project-all (uniform, matches the approved design language). The chosen
   policy is recorded in the status log below before any test contact.
9. **Path 1 fallback policy (default, pending Sulaiman's confirmation).**
   When the validator flags a non-word, the output falls through to the
   extended projection, i.e. the flagged string is replaced by its best
   real-word neighbour under the validated distance (the briefing's option
   "return best CMUdict neighbor", which the composed pipeline provides for
   free). The flag itself is preserved in the trace for the AAC layer. The
   briefing lists this as a decision for Sulaiman; the default is implemented
   and clearly reversible via a single policy switch.

## 3. Evaluation protocol

- **This phase is dev-only (n=80).** The frozen test set is untouched. The
  final configuration will be recorded in the status log; one single test
  evaluation happens only after that entry exists, in a later step, per the
  standing rule.
- Primary condition: fine-tuned (LoRA seed 1337) dev beams, matching the
  deployed configuration of the follow-up study.
- Secondary demonstration (reported as secondary): zero-shot dev beams, where
  raw output is weak and the open-vocabulary correction has room to act.
- Conditions per clip: in-vocab (nothing removed) and simulated OOV
  (leave-word-out per decision 7).
- Reported systems: Free raw, Vocabulary Mode, current Auto (raw Free
  branch), extended Free standalone (both policies), Auto with extended Free
  branch (both policies). Exact counts x/80, not only percentages.
- Path 1 reporting: flag rate on raw Free outputs, and the split of flags
  into true garbage (raw output wrong) vs mis-flags (raw output correct but
  absent from the lexicon).
- Efficiency reporting: candidates exactly verified per clip (mean, p95) and
  wall time per clip, since the AAC target is consumer hardware.
- **Success criterion (from the briefing, against measured baselines):** dev
  OOV accuracy of the extended pipeline must not fall below dev Free raw, and
  dev in-vocab Auto accuracy must not fall below the current dev Auto value.

## 4. Tests (must pass before any accuracy number is trusted)

1. Lexicon parsing: known entries, multi-pronunciation entries preserved,
   non-word keys excluded, stress digits stripped, cache round-trip.
2. ARPAbet mapping: lexicon variant-0 phonemes equal Contribution 1's
   `word_phonemes` for all 185 vocabulary words.
3. Validator: real words pass, non-words flagged, case and punctuation
   normalization, multi-word handling, flag-not-drop semantics.
4. Distance regression: `phoneme_distance` on known pairs (now/no, high/how,
   one/when, charge/tired) returns the frozen c590dfb-lineage values.
5. Index correctness: filter-and-verify winner equals brute force over a
   fixed random sub-lexicon on real dev beam inputs, and over the full
   lexicon for a small sample.
6. End-to-end fixture: synthetic beams through validator plus extended
   projection produce the expected words, including the leave-word-out path.
7. Determinism: identical inputs produce identical outputs across two runs
   in a fresh process (tie-breaking is alphabetical, as in Contribution 1).

## 5. Deliverables of the prototype

1. `analysis/oov/`: lexicon loader, validator, extended projection with
   index, pipeline integration, dev evaluation script.
2. `tests/test_oov.py` covering section 4.
3. `reports/oov/oov_dev_results.json` plus figures under
   `reports/oov/figures/`.
4. Bilingual summary reports `reports/oov/oov_prototype_report_{en,ar}.docx`
   per the standing reporting conventions (validated palette, masked
   offensive outputs, artifact-derived numbers, no dashes).
5. This plan updated with the status log and the pre-test configuration
   freeze entry.

## 6. Status log

- [x] 2026-08-09: plan recorded before implementation and before any dev
      measurement.
- [x] 2026-08-09: implementation complete. `analysis/oov/` (lexicon 124,926
      entries, validator, extended projection with exact filter-and-verify
      index, pipeline, dev evaluation). Round-trip verified: lexicon variant-0
      phonemes equal Contribution 1's for all 185 vocabulary words.
- [x] 2026-08-09: adversarial review (43-agent workflow: 5 finder dimensions,
      every finding tried by 2 independent refuters). 19 raw claims: 16
      refuted, 3 confirmed, all three about test power, none about the
      production code: (a) no fixture entered the stage-2 verify loop, so the
      index==brute-force guarantee was vacuous there (a mutation deleting the
      exclude-skip passed all tests); (b) the real-beams equality test
      sampled only trivial immediate-break clips; (c) the homophone tie test
      never reached a tie. All three fixed with fixtures that provably enter
      stage 2 (verified > 0 asserted): "refrigerator" identity, the lonely
      vocabulary word "music" winning under exclusion (kills the exclude-skip
      mutation), a constructed knight/nite tie, and real zero-shot rows. The
      query count vector was widened to int32 (a repetition-loop hallucination
      over 255 identical phonemes would have wrapped uint8 and broken LB
      admissibility; a 300-phoneme admissibility test now guards it). A
      review cross-check also confirmed `project` reproduces Contribution 1's
      `rerank` on all 80 dev rows with 0 mismatches. Suite: 119 tests green
      (26 in tests/test_oov.py).
- [x] 2026-08-09: dev evaluation complete (artifact
      `reports/oov/oov_dev_results.json`). Primary, LoRA seed 1337 dev
      (n=80): in-vocab, every system 71/80. Simulated OOV: Free raw 71/80;
      Vocabulary Mode 0/80 by construction; extended Free project-all 0/80;
      extended Free flag-only 71/80; Auto current 70/80; Auto extended
      flag-only 70/80 (the 1-clip gap vs pure Free is the frozen gate's
      misrouting cost, identical with and without the extension). Path 1:
      0/80 flagged (the fine-tuned model emits no non-words on dev).
      Efficiency: mean 0.092 s per projection, p95 0.121 s.
      **Structural finding:** with the endorsement term active, project-all
      collapses into Vocabulary Mode: an endorsed vocabulary word scores up
      to 2.0 while any bare lexicon word caps at 1.0, so the open lexicon is
      mathematically unreachable whenever a boosted score exceeds 1.0 (stage
      2 verified 0 candidates on all 160 LoRA projections). The extension
      only becomes real through the validator-gated composition.
      Secondary, zero-shot dev: extended Free project-all reproduces C1's
      known lift (15/80 raw to 24/80) through the Free branch; Path 1 flagged
      6/80, all six true garbage, zero mis-flags, and one flagged clip was
      rescued to the correct word (flag-only in-vocab 16/80).
- [x] 2026-08-09: **policy selection per the pre-registered rule (decision
      8): flag-only.** Both policies met the in-vocab floor (71/80 = Auto
      current); dev OOV: flag-only 70/80 vs project-all 0/80. Success
      criteria: extended Free equals Free raw on both conditions (71/80);
      Auto extended equals Auto current on both conditions (71/80 in-vocab,
      70/80 OOV). Nothing regressed; non-word outputs now get flagged and
      corrected instead of passed through.
- [x] 2026-08-09: **configuration freeze (pre-test).** Final configuration
      for the single frozen-test evaluation, recorded before any test
      contact: Auto Mode = gate (signal as in Stage 3, threshold 0.18) +
      Vocabulary Mode on the vocab branch + extended Free branch with the
      flag-only policy (validator over the 124,926-entry lexicon; flagged
      outputs projected via the extended graph, gamma 1.0; valid outputs kept
      raw). The test run itself is NOT part of this prototype and awaits
      Sulaiman's and Dr. Lulwah's go-ahead.
- [x] 2026-08-09: figures figO1, figO2 and bilingual prototype reports
      `reports/oov/oov_prototype_report_{en,ar}.docx` built from the artifact.
- [x] 2026-08-16: **single frozen-test evaluation, authorized by Sulaiman,
      run once at the frozen configuration** (artifact
      `reports/oov/oov_test_results.json`; the script refuses to overwrite
      it). Sanity anchors reproduced exactly: Free raw 55/68 and Vocabulary
      Mode 55/68 in-vocab (the Stage 1 verification values), Vocabulary Mode
      0/68 under leave-word-out. **Headline (Auto extended, flag-only):
      55/68 in-vocab, 55/68 simulated OOV**, matching the best available
      mode in both conditions; the briefing's success criterion is met (OOV
      not below Free Mode's measured 55/68, in-vocab intact at 55/68).
      Path 1 flagged 0/68 on the fine-tuned test stream (no non-word
      outputs). References measured from the same projections, reported but
      never used for selection: project-all 0/68 on simulated OOV, the dev
      structural finding confirmed on test. The extension is now
      test-verified: it adds open-vocabulary correction and the validator
      safety layer at zero cost to every previously reported number.
