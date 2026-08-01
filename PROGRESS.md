# PROGRESS - pdsr (Personalized Dysarthric Speech Recognition Using Transfer Learning)

**Status:** **THE REQUIRED FIVE-ROW RESULTS TABLE IS COMPLETE** (all fine-tuned rows: 3 seeds each). Whisper zero-shot 420.6 % / wav2vec2 zero-shot 148.5 % / **LoRA 19.6 ± 0.9 %** / AdaLoRA 37.2 ± 1.7 % / wav2vec2 top-4 FT 92.6 ± 3.0 %. Headline findings: (1) LoRA personalization reduces WER by ~95 % relative with 0.6 % trainable parameters; (2) AdaLoRA's literature advantage inverts at n=1 scale (Wagner 2025 does not transfer; consistent with Huber 2026); (3) conventional top-4 CTC fine-tuning is not competitive - its frozen lower layers cannot adapt to dysarthric acoustics (row-5 result far outside the 03 §7 guess band; investigated - full schedule, converged trajectory). All training ran locally on the 8 GB RTX 2070 Super. Per-run reports in `reports/*.docx`. Remaining: optional augmentation row 6, supervisor contributions (confusion graph + re-ranker; cross-model acoustic analysis).
**Last updated:** 2026-07-25 (build finished 2026-07-05)

## Zero-shot results (real, test split n=68, single seed - deterministic)

| Model | Test WER | Test CER | Semantic | RTF |
|---|---|---|---|---|
| Whisper-medium zero-shot | 420.6 % | 397.1 % | 0.266 | 0.48 |
| wav2vec2-large zero-shot | 148.5 % | 101.9 % | 0.262 | 0.02 |

These are far outside the guess-bands in `03_EXPERIMENTS.md` §7 (30-55 % / 40-70 %),
so per that section I investigated before accepting them:

- The `wav2vec2.masked_spec_embed MISSING` load warning is a train-time-only
  parameter, unused at inference - harmless.
- `predictions.jsonl` shows phonetically plausible errors ("corner"→"CROINE",
  "bathroom"→"BY HIOM", "about"→"About…" scored 0 %), proving the
  audio→model→metric chain is correct. The models genuinely fail on the speech.
- WER >100 % is expected with single-word references: Whisper hallucinates
  multi-word phrases for short/unclear audio ("always"→"I wish."), and every
  extra word is an insertion. The §7 bands were optimistic for this severity.

Interpretation for the results chapter: off-the-shelf models are unusable on
this speaker (semantic ≈ 0.26 is near-random) - this is the personalization
gap the fine-tuned rows must close.

## Adversarial review outcome (2026-07-05)

A 30-agent adversarial review (5 review dimensions, every finding independently
verified against the installed library source) confirmed 17 distinct defects;
all are fixed and each has a regression test where practical
(`tests/test_review_regressions.py`). The ones that would have corrupted
thesis numbers:

1. **Whisper fine-tune collator double-SOT** - the BOS-strip compared against
   `bos_token_id` (50257) instead of `decoder_start_token_id` (50258) and
   never fired, so every LoRA/AdaLoRA step would have trained on a
   `[SOT, SOT, …]` prompt that never occurs at inference.
2. **wav2vec2 dev WER inflated by eval-loop padding** - cross-batch `-100`
   padding decoded to literal `<unk>` words, corrupting early stopping and
   best-checkpoint selection for the top-4 FT row.
3. **AdaLoRA trained without its orthogonal regularization** (generic PEFT
   wrapper bypassed the tuner forward) **and its rank masks were undone every
   step** (update hook fired before `optimizer.step()` instead of after) -
   row 4 would not have been a faithful Wagner 2025 replication.
4. **Run configs stored Windows path strings** (`data\processed`), which
   would have broken every run directory the moment it was copied to
   Kaggle/Colab; report grouping by raw path string would likewise have split
   one experiment into multiple table rows.
5. Smaller: `augment: true` crashed (pyroomacoustics missing - now installed
   and pinned), CTC loss used `sum` reduction instead of the standard `mean`,
   RTF had no CUDA warm-up, punctuation-only hypotheses bypassed the semantic
   zero-guard, `train.log` handlers leaked across runs, a finished wav2vec2
   run could be silently overwritten, `.WAV` files would be found on Windows
   but skipped on Linux, and the fully-silent-file warning was unreachable.

Three review claims were rejected as not-real during verification.

## Build-time decisions not spelled out in the docs (06_CONSTRAINTS.md §1)

1. **Training schedules made coherent with the real data size.** The example
   train block in `03_EXPERIMENTS.md` §2 (epochs 3, eval_every 200) is
   internally inconsistent at our scale: 592 train files at effective batch 16
   gives ~37 optimizer steps/epoch, so 3 epochs ≈ 111 steps - `eval_every: 200`
   would never fire (no dev evals, no early stopping, no best-checkpoint
   selection) and AdaLoRA's calibrated `tinit=200/tfinal=1000` schedule from
   `02_MODELS.md` §4 could never run. The configs now use: LoRA/top-4 FT →
   epochs 20, eval_every 40, patience 3; AdaLoRA → epochs 35 (~1295 steps so
   tfinal=1000 fits), eval_every 40, early stopping disabled so the budget
   schedule always completes (best checkpoint still picked by dev WER). All
   PEFT hyperparameters from `02_MODELS.md` are unchanged.
2. **AdaLoRA schedule fields added to the config schema** (`tinit`, `tfinal`,
   `delta_t`, `beta1`, `beta2`) with the exact `02_MODELS.md` §4 values as
   defaults, so they are visible and overridable per config instead of buried
   in code. `total_step` is always computed at runtime.
3. **Zero-shot rows bootstrap their run dir via `pdsr eval --config`** -
   they have no training step, but `report` needs a `runs/<id>/metrics.json`
   for every row. `pdsr train` on a zero-shot config creates the dir and
   politely refuses to train.
4. **Dev WER for the results table** comes from the best dev WER recorded
   during training (`train_summary.json`); an explicit `pdsr eval --split dev`
   writes `metrics_dev.json` which takes precedence. `metrics.json` always
   holds the frozen-test numbers.
5. **`transformers 5.13` / `datasets 5.0` / `peft 0.19`** (latest stable per
   `04_PIPELINE.md` §9 guidance) instead of the doc's 2024-era minimums; the
   whole suite is tested against them. `pyarrow` is pinned to 21.x because
   24.0 crashes with a Windows access violation when imported after torch
   (found while testing; comment in requirements.txt).
6. **Resample warnings follow the doc's letter** (one warning per offending
   file, ~695 lines on the first real `prepare`) *plus* a machine-readable
   `resample_report.json`. Say the word if you want the summary-only form.
7. **wav2vec2 loads with `ctc_zero_infinity=True`** - numerics guard against
   infinite CTC loss on very short (single-word) inputs; not an ML change.
8. **Silence trim uses frame_length=512/hop=128** at 16 kHz instead of
   librosa defaults (2048/512), which quantize the trim boundary by up to
   128 ms and would blur the spec's exact 200 ms pad.
9. **`pdsr train` refuses to overwrite a finished run dir** (no `--force` on
   train per the CLI spec) - delete the dir or change run_id/seed.

## Historical status (pre-build)

---

## (a) Goal, in my own words

Take a strong pre-trained ASR model and make it reliably transcribe *your* voice - English isolated words spoken with dysarthria - using parameter-efficient fine-tuning on the ~740 recordings you made, since off-the-shelf models are trained on typical speech and fail on yours. Whisper-medium is the primary backbone (adapted with LoRA and AdaLoRA, ~1 % trainable params), wav2vec2-large-960h is the secondary comparison (zero-shot, plus a top-4-layer conventional fine-tune as the non-PEFT reference guarding against Huber 2026's finding that LoRA can underperform full FT at n=1). Every configuration is measured on WER, CER, semantic similarity, and real-time factor, with fine-tuned rows run over three seeds, and the pipeline emits a ready-to-paste results table for your KU project chapter. Voiced disfluencies are part of the target signal and are never removed; only leading/trailing silence is trimmed.

## (b) The five experimental configurations (+ one optional)

| # | Config | Model | Adaptation | Trainable | Role |
|---|---|---|---|---|---|
| 1 | `whisper_medium_zeroshot.yaml` | openai/whisper-medium | none | 0 % | Reference point for everything |
| 2 | `wav2vec2_large_zeroshot.yaml` | facebook/wav2vec2-large-960h | none | 0 % | Justifies Whisper as primary |
| 3 | `whisper_medium_lora.yaml` | openai/whisper-medium | LoRA r=8, α=16, q/k/v/out proj, encoder+decoder | ≈1 % | Standard PEFT baseline |
| 4 | `whisper_medium_adalora.yaml` | openai/whisper-medium | AdaLoRA init_r=12→target_r=8, `total_step` set at runtime | ≈1 % | Wagner 2025 replication - expected best |
| 5 | `wav2vec2_large_top4ft.yaml` | facebook/wav2vec2-large-960h | top-4 Transformer layers + CTC head, conv encoder + bottom 20 layers frozen | ≈15 % | Non-PEFT reference (Huber 2026 guard) |
| 6 (optional, week 4) | `whisper_medium_adalora_aug.yaml` | whisper-medium + AdaLoRA | + audiomentations (train only) | ≈1 % | Does augmentation add anything? |

Every fine-tuned row (3, 4, 5, and 6 if run) uses seeds 1337 / 2024 / 42, reported mean ± std. Zero-shot rows run once (deterministic at temperature 0).

**Split design** (`01_DATA.md` §6): 80 % train / 10 % dev / 10 % test (~592/74/74 at 740 files), stratified by category **and** session, assigned by a stable hash of `(session, category, filename)` - no RNG - so re-running `prepare` always reproduces the same split. Hashes logged to `data/processed/split_hashes.json`; test is frozen and never used for tuning.

## (c) File structure I will create

At this workspace root (see open question 1):

```
├── pyproject.toml / requirements.txt / .gitignore / .env.example / README.md
├── configs/                  # the 6 YAMLs above
├── data/
│   ├── raw/                  # gitignored; audios/ is consumed read-only via --raw
│   └── processed/{train,dev,test}/  + manifests + split_hashes.json
├── pdsr/
│   ├── __main__.py, cli.py   # typer: prepare / train / eval / report / inspect / export
│   ├── config.py             # pydantic RunConfig, extra="forbid"
│   ├── data/                 # prepare.py, dataset.py, augment.py, splits.py
│   ├── models/               # registry.py, whisper_peft.py, wav2vec2_finetune.py
│   ├── train.py, evaluate.py, report.py
│   ├── metrics/              # wer_cer.py, semantic.py, rtf.py
│   └── utils/                # seeding.py, logging.py, io.py
├── tests/                    # test_config.py, test_splits.py, test_metrics.py, fixtures/tiny.wav
├── runs/                     # gitignored
└── reports/                  # gitignored
```

Build order = `04_PIPELINE.md` §12 exactly: utils → config → data → models → metrics → train/eval → report → CLI → configs → README, tests green before each next step.

## (d) Open questions

1. ~~**Repo root.**~~ **Resolved 2026-07-05:** git repo initialized at the workspace root. `pdsr_briefing/` and `audios/` are gitignored. No remote configured; nothing gets pushed.
2. ~~**`charge` vs `charger`.**~~ **Resolved 2026-07-05:** intended word is `charge`. `audios/1/technology_and_devices/charger_01.wav` renamed to `charge_01.wav` (rename authorized by Sulaiman - the read-only rule for `audios/` remains in force for the *pipeline code*).
3. ~~**Python version.**~~ **Resolved 2026-07-05:** Python 3.12 installed via winget. Code targets 3.11+ as the constraints require.
4. **Resample warnings** - still open. `01_DATA.md` §2 says to "log a warning listing the offending file" for every non-16 kHz WAV, but 695 of 740 files are offending, i.e. 695 warning lines on every `prepare` run. Default is what the doc says. My proposal: one summary warning with the count + the full per-file list written to `data/processed/resample_report.json`. Silence = doc behavior.

## Data audit - what's actually on disk vs `01_DATA.md`

Verified before writing this file:

- ✅ Exactly **740 WAVs**: 185 per session × 4 sessions, all 9 canonical categories present in every session, no rogue category directories.
- ⚠️ **Sample rates don't match the spec.** Only 45 files are 16 kHz mono as specified. **689 files are 44.1 kHz mono**, 5 are 16 kHz *stereo*, 1 is 44.1 kHz stereo. The spec already mandates resampling in `prepare` (`01_DATA.md` §2), so no design change - but see open question 4 about how to log 695 offending files.
- ✅ **Filename anomalies - all repaired 2026-07-05** (renames authorized by Sulaiman):
  - `1/technology_and_devices/charger_01.wav` → `charge_01.wav` (intended word: charge)
  - `1/time/week_014.wav` → `week_01.wav` (malformed suffix)
  - `3/numbers/fifty.wav` → `fifty_03.wav` (missing suffix)
  - `4/questions_and_connectors/because.wav` → `because_04.wav` (missing suffix)
  - `4/time/now_04 .wav` → `now_04.wav` (trailing space)
  - `2/technology_and_devices/buttion_02.wav` → `button_02.wav` (typo, found in second audit pass)
  - `4/greetings_and_social/nsme_04.wav` → `name_04.wav` (typo, found in second audit pass)

  Post-repair verification: all 740 stems match `word_0N`, all 4 sessions contain the identical 185 words, and every word sits in the same category in all sessions.
- ⚠️ Take-number suffixes do **not** consistently match the session directory (e.g. session 1 contains `_02`/`_03`/`_04` suffixes; session 3 contains `_05`). Per `01_DATA.md` §4 the session comes from the directory name, so suffixes are ignored as metadata.
- ✅ All stems are single words after suffix stripping - no multi-word transcripts to worry about yet.

## Decisions made without asking (conservative picks, per `06_CONSTRAINTS.md` §1)

- **Transcript rule:** filename stem → trim whitespace → strip one trailing `_<digits>` → lowercase. (The anomalies it was designed around are now repaired, but the rule stays as a safety net for future recordings.)
- **Resample conversion:** everything converted to 16 kHz mono 16-bit in `prepare` - this part is spec-mandated. (Only the *logging format* is open - question 4.)
- **`audios/` treated as read-only** in every code path, as required.

## What happens on "go"

Steps 1-10 of `04_PIPELINE.md` §12, tests before/alongside code at each step, pytest output pasted in chat after each step, logical commits, this file updated as steps complete.
