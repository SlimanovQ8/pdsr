# pdsr — Personalized Dysarthric Speech Recognition Using Transfer Learning

Fine-tunes pre-trained speech recognition models (OpenAI Whisper, Meta
wav2vec 2.0) on a single speaker's dysarthric English speech using
parameter-efficient transfer learning (LoRA, AdaLoRA), so the resulting
system transcribes that speaker significantly better than the off-the-shelf
models. Built as the MSc project of Sulaiman Almaamari at Kuwait University
(supervisor: Dr. Lulwah Alkulaib). The target speaker is the author: the
recordings keep voiced disfluencies intact — only silent gaps are trimmed —
because those disfluencies are part of the speech the model must learn.

## Install

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use source .venv/bin/activate on Linux
pip install -r requirements.txt
# or: pip install -e .
```

Python 3.11+ required. A CUDA GPU (16 GB for the default configs) is assumed
for training; evaluation also runs on CPU.

Copy `.env.example` to `.env` and adjust if needed (optional W&B logging).

## Data preparation

Drop the raw recordings under `data/raw/` (or point `--raw` at the
`audios/` folder directly). Expected layout: `audios/<session>/<category>/<word>_<take>.wav`
with sessions `1..4` and the 9 canonical categories.

```bash
python -m pdsr prepare --raw data/raw --out data/processed
```

This resamples everything to 16 kHz mono 16-bit, trims leading/trailing
silence at −40 dB (200 ms pad, internal pauses preserved), splits 80/10/10
stratified by category and session with a deterministic hash, and writes
JSONL manifests plus `split_hashes.json`. The raw directory is never
modified.

## Running the five experiments

```bash
# Rows 1-2: zero-shot baselines (no training; eval bootstraps the run dir)
python -m pdsr eval --config configs/whisper_medium_zeroshot.yaml
python -m pdsr eval --config configs/wav2vec2_large_zeroshot.yaml

# Rows 3-5: fine-tuned configs, three seeds each (03_EXPERIMENTS.md §5)
for seed in 1337 2024 42; do
  python -m pdsr train --config configs/whisper_medium_lora.yaml    --seed $seed
  python -m pdsr train --config configs/whisper_medium_adalora.yaml --seed $seed
  python -m pdsr train --config configs/wav2vec2_large_top4ft.yaml  --seed $seed
done

# then evaluate each finished run on the frozen test split
python -m pdsr eval --run runs/whisper_medium_lora_1337
# ... etc. for every runs/<run_id>_<seed> directory

# Optional row 6: augmentation on top of the best PEFT config
python -m pdsr train --config configs/whisper_medium_adalora_aug.yaml
```

Each run directory (`runs/<run_id>_<seed>/`) contains the resolved
`config.yaml`, `git_sha.txt`, `dataset_card.md`, adapter or model weights,
`train_summary.json`, `metrics.json`, `predictions.jsonl`, and TensorBoard
logs under `tb/`.

## Reproducing the results table

```bash
python -m pdsr report --runs runs/ --out reports/results.md
```

`results.md` is the paper-ready table (mean ± std across seeds);
`details.md` holds the per-seed appendix. Useful extras:

```bash
python -m pdsr inspect --run runs/whisper_medium_adalora_1337 --n 20   # worst predictions
python -m pdsr export  --run runs/whisper_medium_adalora_1337 --merge --out deploy/
```

## Citation

This pipeline builds directly on:

- Radford et al., 2022. *Robust Speech Recognition via Large-Scale Weak
  Supervision* (Whisper). arXiv:2212.04356
- Baevski et al., 2020. *wav2vec 2.0: A Framework for Self-Supervised
  Learning of Speech Representations*. arXiv:2006.11477
- Hu et al., 2021. *LoRA: Low-Rank Adaptation of Large Language Models*.
  arXiv:2106.09685
- Zhang et al., 2023. *AdaLoRA: Adaptive Budget Allocation for
  Parameter-Efficient Fine-Tuning*. arXiv:2303.10512
- Wagner et al., 2025. INTERSPEECH SAP-Challenge submission (AdaLoRA vs
  LoRA for dysarthric ASR). arXiv:2505.12991

If you use this code, please cite:

> Almaamari, S. (2026). *Personalized Dysarthric Speech Recognition Using
> Transfer Learning*. MSc Project, Department of Computer Science, Kuwait
> University.

## License

MIT for the code. The speech recordings are not part of this repository and
are governed separately.
