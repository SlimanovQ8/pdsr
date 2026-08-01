"""Contribution 1, Phase C - export Whisper's top-5 beam candidates.

Usage: python export_beams.py <run_dir_name> <split>
e.g.:  python export_beams.py whisper_medium_lora_1337 dev

Loads the run's model exactly as `pdsr eval` does (adapter merged for PEFT
runs), then for every clip in the split saves the 5 best beam-search
transcriptions with their sequence scores to `<run>/beams_<split>.jsonl`.
The pipeline itself is untouched - this is contribution-side tooling.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, r"c:\Users\sms_7\Desktop\pdsr")

import numpy as np
import soundfile as sf
import torch

from pdsr.data.dataset import load_split
from pdsr.evaluate import _load_model_for_eval, _load_run_config
from pdsr.utils.seeding import set_all_seeds

RUN_NAME, SPLIT = sys.argv[1], sys.argv[2]
ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
RUN = ROOT / "runs" / RUN_NAME
OUT = RUN / f"beams_{SPLIT}.jsonl"
N_BEAMS = 5

cfg, _ = _load_run_config(RUN)
set_all_seeds(cfg.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
model, processor, family = _load_model_for_eval(cfg, RUN)
assert family == "whisper", "beam export is defined for Whisper runs"
model = model.to(device).eval()
if device == "cuda":
    # fp16 halves weight memory; with output_scores buffers this keeps the
    # job inside 8 GB VRAM (fp32 spilled to shared memory: ~90 s/clip).
    model = model.half()

dataset = load_split(cfg.data.processed_dir, SPLIT)
rows_out = []
for i, row in enumerate(dataset):
    waveform, _sr = sf.read(row["audio_path"], dtype="float32")
    inputs = processor.feature_extractor(
        [np.asarray(waveform)], sampling_rate=16_000, return_tensors="pt"
    ).input_features.to(device=device, dtype=model.dtype)
    with torch.no_grad():
        out = model.generate(
            inputs,
            num_beams=N_BEAMS,
            num_return_sequences=N_BEAMS,
            do_sample=False,
            max_new_tokens=64,  # single-word targets; caps the scores buffer
            output_scores=True,
            return_dict_in_generate=True,
        )
    texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
    scores = out.sequences_scores.tolist()
    rows_out.append(
        {
            "audio": row["audio_path"],
            "ref": row["text"],
            "beams": [
                {"text": t.strip(), "score": round(s, 4)}
                for t, s in zip(texts, scores)
            ],
        }
    )
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(dataset)}", flush=True)

with OUT.open("w", encoding="utf-8") as f:
    for r in rows_out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {OUT} ({len(rows_out)} clips x {N_BEAMS} beams)")
