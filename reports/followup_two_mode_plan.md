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
- [~] Stage 3 in progress. **Pre-registration (before any test contact):**
      gate threshold 0.18, selected on dev by balanced accuracy (0.938; grid
      0.10 to 0.24 in steps of 0.01; in-vocab routing 98.8 percent, OOV
      routing 88.7 percent on dev). The test set will be evaluated once at
      exactly this threshold.
- [ ] Stage 4: deployment taxonomy + acoustics
- [ ] Stage 5: reports and figures
