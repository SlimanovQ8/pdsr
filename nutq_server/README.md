# Nutq recognition server

Runs the trained model on this PC so the Nutq phone app recognises the
speaker's real voice. The app records one word, sends the WAV over the home
network, and gets back the closest of the 185 vocabulary words.

Pipeline, unchanged from the report:

1. `pdsr.data.prepare.process_audio`: 16 kHz mono and the training silence trim
2. whisper-medium + LoRA seed 1337 (`runs/whisper_medium_lora_1337`), merged, fp16, beam width 5
3. the Contribution 1 re-ranker at the pre-registered gamma = 1.0

Added for live audio only: peak normalisation to -1 dBFS, and a silence gate
(loudest 30 ms frame below -45 dBFS gives "didn't catch"). Uploaded audio goes
to a temporary file that is deleted straight after decoding.

## Run

From the repo root:

```sh
.venv\Scripts\python.exe nutq_server\server.py
```

Loading takes about 30 s. When it prints `ready`, it also prints the address
to type in the app under Settings → Recognition, e.g. `172.20.10.2:8765`.
The phone and the PC must be on the same Wi-Fi or hotspot. In the Android
emulator, use `10.0.2.2:8765`.

Options: `--run <run dir under runs/>` (default `whisper_medium_lora_1337`, the
word model), `--sentence-run <run>` (default: the sentence model in
`analysis/sentences/app_sentence_config.json`), `--port <n>` (default 8765).
Loading both models takes about two minutes.

## What the app shows

| Server decision | Rule |
| --- | --- |
| Strong match | the first beam is itself a vocabulary word, the re-ranker agrees, and its log-probability is at least -0.1 |
| Not sure + 3 alternatives | anything else close to the vocabulary; alternatives are the next-best re-ranker words |
| Didn't catch | silence, or no beam within the re-ranker's 0.65 phoneme-distance cutoff of any word |

The -0.1 cut-off was set on the development split only (80 clips): 70 pass
and 65 of those are right; 6 of the other 10 are right. No test-partition
data was used.

Measured on the 80 development clips through HTTP on an RTX 2070 Super: same
re-ranker word as the exported beams on all 80 (71 correct), 0.5 s median
per word, 0.9 s worst.

## Endpoints

- `GET /health`: `{"ok": true, "run": ..., "device": ..., "vocab": 185}`
- `POST /transcribe` with the WAV as the body:
  `{"kind": "strong" | "unsure" | "didntCatch", "word", "alternatives", "heard", "logprob", "level_dbfs", "ms"}`

- `POST /phrase` with the WAV as the body:
  `{"kind": "phrase" | "didntCatch", "text", "alternatives", "level_dbfs", "ms"}`; the closest
  of the 60 recorded phrases and the next three. Nothing is logged.
- `POST /sentence` with the WAV as the body, and optionally the headers
  `X-Nutq-Session` (letters, digits, `_`, `-`), `X-Nutq-Item` (an ID from
  `analysis/sentences/live_sentences.json`, e.g. `S07`) and `X-Nutq-Retake: 1`:
  `{"kind": "sentence" | "didntCatch", "design", "text", "words", "free", "outputs": {"D1", "D2"}, "reference", "level_dbfs", "ms", "ms_parts"}`

## Sentences screen (EXTENSION_PLAN.md, Phase 16)

The Sentences screen uses a second model, the sentence model trained on the
speaker's words, sentences and random-order examples
(`whisper_medium_lora_sentences_random_1337`), set in
`analysis/sentences/app_sentence_config.json` with the decoder chosen on
development data: D1 at the run's own bonus. The word screen keeps the word
model. Two modes:

| Mode | Endpoint | What it does |
| --- | --- | --- |
| Any sentence | `/sentence` | D1: any sequence of the 185 words, in any order |
| My phrases | `/phrase` | closed-phrase scoring: the closest of the 60 recorded phrases, plus the next three |

Same-output check on the 28 real development sentences through HTTP
(`nutq_server/check_dev_sentences.py`, development only): D1 gave the saved
development output on 28 of 28 (22 fully right), phrase mode
28 of 28 (28 fully right). Time per take on an RTX 2070 Super:
D1 median 3.9 s (worst 8.5 s), phrase median 0.9 s
(worst 3.5 s).

The Phase 10 live test path is kept: with a session header, `/sentence` also
logs free decoding and D2 (on the sentence model) after the reply, text only.
The Phase 10 record stays in `analysis/sentences/sentence_config.json`.

Results of a logged session:
`.venv\Scripts\python.exe analysis\sentences\live_results.py <session>`.

There is no authentication: anyone on the same network can send audio to it
while it runs.

Tests: `.venv\Scripts\python.exe -m pytest tests/test_nutq_server.py`.
