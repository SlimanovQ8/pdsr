#!/usr/bin/env bash
# Phase 16b, Contribution 1 on sentences, step 2 (analysis/sentences/C1_SENTENCES_PLAN.md):
# the software check on the 80 development words, then the two unadapted recognisers on the
# training and development sentence recordings. One command at a time; the test split is never decoded.
# `pdsr eval --config` refuses to overwrite a finished run. An interrupted run restarts from zero
# and goes in the plan's deviation log.
#
#   bash analysis/sentences/run_c1_sentences_decode.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
mkdir -p runs/_logs
log=runs/_logs/c1_sentences_decode_out.log
{
  echo "=== START $(date '+%F %T') ==="
  echo "=== software check: whisper words dev $(date '+%F %T') ==="
  "$PY" -m pdsr eval --config configs/whisper_medium_zeroshot.yaml --split dev --runs runs/zeroshot_recheck
  echo "=== software check: wav2vec2 words dev $(date '+%F %T') ==="
  "$PY" -m pdsr eval --config configs/wav2vec2_large_zeroshot.yaml --split dev --runs runs/zeroshot_recheck
  echo "=== whisper sentences train $(date '+%F %T') ==="
  "$PY" -m pdsr eval --config configs/whisper_medium_zeroshot_sentences.yaml --split train
  echo "=== whisper sentences dev $(date '+%F %T') ==="
  "$PY" -m pdsr eval --run runs/whisper_medium_zeroshot_sentences_1337 --split dev
  echo "=== wav2vec2 sentences train $(date '+%F %T') ==="
  "$PY" -m pdsr eval --config configs/wav2vec2_large_zeroshot_sentences.yaml --split train
  echo "=== wav2vec2 sentences dev $(date '+%F %T') ==="
  "$PY" -m pdsr eval --run runs/wav2vec2_large_zeroshot_sentences_1337 --split dev
  echo "=== ALL DONE $(date '+%F %T') ==="
} >"$log" 2>&1
