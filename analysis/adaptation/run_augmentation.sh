#!/usr/bin/env bash
# Phase 14 of EXTENSION_PLAN.md: the three augmented LoRA runs, one at a time on the GPU.
# Same procedure as the July runs P3 to P5: train (checkpoint chosen on development WER), then score the test
# partition once with `pdsr eval`. Each run is one test contact (P17 to P19). `pdsr train` refuses to overwrite a
# finished run directory, so a run cannot be repeated by accident.
#
#   bash analysis/adaptation/run_augmentation.sh            # seeds 1337 2024 42
#   bash analysis/adaptation/run_augmentation.sh 2024 42     # resume with the remaining seeds
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
CONFIG=configs/whisper_medium_lora_aug.yaml
mkdir -p runs/_logs
for seed in "${@:-1337 2024 42}"; do
  for s in $seed; do
    log=runs/_logs/lora_aug_${s}_out.log
    {
      echo "=== TRAIN start $(date '+%F %T'): whisper_medium_lora_aug seed $s ==="
      "$PY" -m pdsr train --config "$CONFIG" --seed "$s"
      echo "=== TRAIN done $(date '+%F %T') ==="
      "$PY" -m pdsr eval --run "runs/whisper_medium_lora_aug_$s" --split test
      echo "=== RUN COMPLETE $(date '+%F %T'): whisper_medium_lora_aug seed $s ==="
    } >"$log" 2>&1
  done
done
