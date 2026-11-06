#!/usr/bin/env bash
# Phase 16 of EXTENSION_PLAN.md: train one sentence model run, then score it on development data only.
# The test partitions are not touched here: they are scored once, by a separate step, after the data is chosen.
# `pdsr train` refuses to overwrite a finished run. An interrupted run restarts from zero and goes in the decision log.
#
#   bash analysis/sentences/run_sentence_model.sh plain 1337     # words and sentences
#   bash analysis/sentences/run_sentence_model.sh random 1337    # words, sentences and random-order examples
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
arm=$1
seed=$2
case "$arm" in
  plain) name=whisper_medium_lora_sentences ;;
  random) name=whisper_medium_lora_sentences_random ;;
  *) echo "the first argument must be plain or random" >&2; exit 2 ;;
esac
run=${name}_${seed}
mkdir -p runs/_logs
log=runs/_logs/${run}_out.log
{
  echo "=== TRAIN start $(date '+%F %T'): $name seed $seed ==="
  "$PY" -m pdsr train --config "configs/$name.yaml" --seed "$seed"
  echo "=== TRAIN done $(date '+%F %T') ==="
  "$PY" -m pdsr eval --run "runs/$run" --split dev_sentences
  "$PY" -m pdsr eval --run "runs/$run" --split dev_words
  echo "=== DEV SEQUENCES start $(date '+%F %T') ==="
  "$PY" analysis/sentences/sentence_model_dev.py decode "$run"
  echo "=== RUN COMPLETE $(date '+%F %T'): $name seed $seed ==="
} >"$log" 2>&1
