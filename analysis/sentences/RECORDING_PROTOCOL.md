# Phase 16: recording protocol for the 60 sentences

Fixed and committed before the first recording (EXTENSION_PLAN.md, Phase 16: option A, split S1). Any change after
the first recording is written in the plan's decision log and reported.

## What is recorded

- The 60 sentences of `recording_sentences.txt` (R01 to R60): 15 of two words, 20 of three, 15 of four and 10 of
  five. Every word is one of the 185 vocabulary words.
- Four sessions. Each session is one complete pass through the 60 sentences, and one recording of each sentence is
  kept per session, as for the words: 240 recordings in total.

## When

- The four sessions on four different days, at least one day apart, at the speaker's usual times (no special effort
  to be rested or tired).
- One sitting per session where possible (about 20 minutes). If a session is interrupted, it is finished on the same
  day, and this is noted at the top of the session sheet.

## Equipment and room (as in the word corpus)

- Bluetooth AirPods as the microphone, in a quiet room.
- The sentence is read from the laptop screen (`recording_sessions.txt`).
- Files are saved as WAV, at whatever rate and channel count the recording program uses (44.1 or 16 kHz, mono or
  stereo); preparation converts them.

## Order

- Each session has its own fixed order in `recording_sessions.txt`: the 60 sentences shuffled with seed 20261027 plus
  the session number. Long and short sentences are mixed, so no sentence is always said at the end of a sitting.
  Follow the sheet.

## How each sentence is said

- As it would be said to the app: at the usual pace, words in the order shown, nothing added, no forced pauses
  between words.
- Start recording, wait a moment, say the sentence, stop. The silence at the start may be shortened by hand, as for
  the words; nothing inside the sentence is edited.

## Retake rule (the word corpus rule, plus one rule for sentences)

- A take is rejected and the sentence is said again when it is cut off, when noise covers part of it, or when it
  contains a disfluency much longer than is usual in the speaker's speech (as for the words), or when a word is
  skipped, added, swapped or misread (new for sentences).
- The take kept is the one closest to the speaker's usual way of saying the sentence.
- New compared with the words: the number of takes is written on the session sheet (`takes: __`), so the report can
  say how many attempts were needed. Rejected takes do not have to be kept.

## File names and folders

- `data/raw_sentences/<session>/<folder>/<words joined by underscores>_<session as two digits>.wav`, exactly as on
  the session sheet; for example `data/raw_sentences/1/two_words/loud_music_01.wav`. The folder is the sentence
  length: `two_words`, `three_words`, `four_words` or `five_words`.
- This is the corpus convention, so the transcript is read from the file name (`stem_to_text` in
  `pdsr/data/prepare.py`).
- After each session, `python analysis/sentences/build_recording_plan.py --check data/raw_sentences` lists missing or
  misnamed files.

## Preparation

- The corpus pipeline, unchanged: 16 kHz mono with the soxr resampler; leading and trailing silence trimmed at 40 dB
  below the file's own peak, keeping 200 ms on each side; no noise reduction and no amplitude normalisation.

## Split (S1, fixed now)

- `pdsr/data/splits.py` unchanged, with the sentence length as the category: within each (session, length) group,
  80/10/10 by the SHA-1 of session, category and file name, with largest-remainder quotas. The assignment depends
  only on the file names, so it is computed now and stored in `recording_plan.json`.
- 240 recordings: 192 training, 28 development, 20 test (640, 92 and 68 words). The 20 test recordings are 4
  two-word, 8 three-word, 4 four-word and 4 five-word recordings of 16 different sentences.
- The plan expected about 24 development and 24 test. In each group of 15 sentences the splitter's tie rule gives the
  spare recording to development, so the result is 28 and 20.
- As for the words, a test sentence usually also has recordings from other sessions in training; the exception is
  R10, whose other three recordings are all in development.
- Fingerprint: `assignment_sha1` 124c66cc05b8194cc0aeff0173f5f39d3984408f. Preparation must reproduce it; if it
  does not, stop and find out why before training.
