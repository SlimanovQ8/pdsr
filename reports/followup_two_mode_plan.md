# Follow-up: Two-Mode Re-Ranker Deployment (plan section 8 of Contribution 2)

**Purpose:** resolve the closed-vocabulary limitation of the Contribution 1
re-ranker (any out-of-vocabulary utterance is forced onto a phonetic
neighbour) with a two-mode design, quantify the OOV failure mode honestly,
build the optional automatic gate, and re-run Contribution 2 Phases A and B on
the deployed configuration. The original Contribution 1 artifacts and results
are never modified.

## The core problem, restated

The constrained re-ranker always outputs one of the 185 vocabulary words. On
in-vocabulary input this is provably safe (0 broken decisions in 296) and
valuable on weak models. On OOV input (a word like elephant) it must produce a
wrong vocabulary word, even when the fine-tuned model alone would transcribe
the input correctly.

## Evaluation trick: simulated OOV by leave-word-out

The corpus contains no true OOV recordings. OOV behaviour is therefore
simulated: for each test clip, the clip's true word is temporarily removed
from the re-ranker's vocabulary. From the layer's perspective the input is
then exactly an OOV utterance (a real word it does not know), so its forced
projection, and the gate's ability to detect the situation, can be measured
on real audio without new recordings. This simulation choice is recorded here
before any threshold tuning.

## Stages

### Stage 1: the two-mode module
`analysis/followup/two_mode.py` with three entry points over a beams file:
Free Mode (raw best beam of the fine-tuned model), Vocabulary Mode (the
frozen Contribution 1 re-ranker, gamma 1.0), and Auto Mode (gate scaffold,
Stage 3). Verification: Vocabulary Mode must reproduce the Phase D result
(55/68 on test) and Free Mode the baseline (55/68) exactly.

### Stage 2: quantify the OOV harm
Leave-word-out over the test beams: measure what Vocabulary Mode outputs when
the truth is not in its vocabulary (wrong by construction; the interesting
data is what it picks and how confidently) versus Free Mode on the same clips
(retains the fine-tuned model's accuracy). Deliverable: the harm numbers plus
concrete demonstrations for the write-up.

### Stage 3: the automatic gate (optional third mode)
Gate signal: the best vocabulary candidate's phonetic similarity to the beam
list. Threshold tuned on DEV only (in-vocabulary dev clips vs leave-word-out
simulated-OOV dev clips), pre-registered here before test contact, then
evaluated once on test: detection quality and end-to-end Auto Mode accuracy
on a mixed in-vocabulary + simulated-OOV stream.

### Stage 4: Contribution 2 Phases A and B re-run on the deployed configuration
The deployment taxonomy compares the two modes on the same clips (both right,
both wrong, only-Vocabulary right = the constraint's rescues, only-Free right
= the constraint's cost), plus the acoustic contrast of the disagreement
classes. Reported as a deployment appendix beside, never replacing, the
original frozen-test numbers.

### Stage 5: bilingual reports and figures
Per the standing conventions: English + Arabic reports, validated-palette
figures, masked outputs, artifact-derived numbers.

## Status log

- [x] Stage 1: **complete.** `analysis/followup/two_mode.py` (committed).
      Verification passed: Free Mode reproduces the fine-tuned baseline
      (55/68) and Vocabulary Mode reproduces the frozen Phase D re-ranker
      result (55/68) exactly.
- [x] Stage 2: **complete.** Leave-word-out simulation over the 68 test
      clips: with the truth removed from its vocabulary, Vocabulary Mode is
      wrong on all 68 by construction while Free Mode keeps 55/68. The
      forced picks are phonetic near neighbours (mean distance to the truth
      0.392): the failure is quiet and plausible-looking, which is exactly
      why an explicit mode switch (or gate) is required rather than trusting
      users to notice. Per-clip gate signals were recorded alongside for
      Stage 3. Artifact: `reports/contribution2/followup_oov_simulation.json`.
- [x] Stage 3: **complete.** Threshold 0.18 selected on dev by balanced
      accuracy (0.938; grid 0.10 to 0.24) and pre-registered before test
      contact. Single test evaluation: routing balanced accuracy 0.904
      (in-vocab to Vocabulary Mode 64/68; OOV to Free Mode 59/68); end to
      end, Auto Mode matches the best available mode in BOTH situations
      (55/68 in-vocab, 55/68 on simulated OOV where pure Vocabulary Mode
      scores 0/68). The nine misrouted OOV clips cost nothing: they are
      exactly clips the fine-tuned model already misrecognizes. Honest
      framing recorded in the Stage 3 reports: on this strong model Auto
      equals Free in raw accuracy; the gate's value is safety, portability
      to weaker models, and interpretability. Artifacts:
      followup_gate_results.json, figF3, followup_s3_report_{en,ar}.docx.
      Stage 1-2 reports also delivered per stage:
      followup_s12_report_{en,ar}.docx, figures figF1 and figF2 (gate signal
      corrected to exclude the OOV word, as deployment requires).
- [x] Stage 4: **complete.** Deployment taxonomy over 148 dev+test clips
      with the two modes as probes: both correct 126 (85.1 percent), both
      wrong same output 17, both wrong different 5, and the rescue and cost
      classes are BOTH EMPTY, extending Phase D to every individual clip.
      Acoustic re-run: the zero-shot F1 signature (delta -0.404, significant)
      fades to -0.157 (not significant) on the fine-tuned model's 22 residual
      errors; no feature separates them. Both readings reported: adaptation
      absorbed the centralized-vowel fragility, and n=22 limits power. The
      fading itself is evidence the adaptation targeted the right acoustic
      property. Artifacts: followup_stage4.json, figures figF4 and figF5,
      reports followup_s4_report_{en,ar}.docx.
- [x] Stage 5: **complete. Follow-up finished.** Summary write-up stitching
      the five stages into one narrative for the appendix:
      followup_writeup_en.docx and followup_writeup_ar.docx in
      reports/contribution2/. Structure: the limitation demonstrated by
      leave-word-out (0/68 vs 55/68, quiet failure, mean forced-pick
      distance 0.392), the two modes plus the pre-registered gate (test
      balanced accuracy 0.904, Auto matches the best mode on both input
      types), the deployment re-run (empty rescue and cost classes; the F1
      signature fades from -0.404 significant to -0.157 not significant,
      diagnosis and treatment validating each other), the deployment
      recommendation (Auto default with manual override), and boundaries
      (simulated OOV, single seed 1337, pre-registration discipline).
