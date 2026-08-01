# Nutq

Flutter implementation of the `design_handoff_nutq` bundle: a personalized
speech-to-text app for a single user with dysarthria. Single English words,
a closed 185-word vocabulary in 9 categories, whisper-medium + AdaLoRA
on-device (mocked in this build).

## Run

```sh
flutter pub get
flutter run            # phone (Android/iOS) — the design target
flutter run -d windows # desktop preview
flutter test           # widget tests
```

## What's here vs. the handoff

- All 8 screen groups, pixel-matched to `Nutq - Dictation UI.dc.html`:
  onboarding (3), dictation (idle / listening / transcribing / result-strong /
  result-unsure / didn't-catch / sent+undo), history, word board (categories +
  category), settings, model card, weekly report, dark mode.
- The three palettes (Paper/Slate/Clay), Soft/Sharp corners, and the word-size
  scale from the design's Tweaks panel are real settings (Settings →
  Appearance / Text). Dark mode follows the system.
- The word board uses the **real** 185-word vocabulary extracted from the pdsr
  training data (`audios/<session>/<category>/<word>_NN.wav`), not the mock's
  sample words, so counts per category differ slightly from the static mock.
- The weekly report is computed from history; corrections (wrong → right) are
  logged exactly as the handoff specifies.
- One addition not in the mocks: Settings → Report row, as the entry point to
  the weekly report (the handoff specifies the screen but no navigation path).

## Architecture

| Piece | Where |
| --- | --- |
| Design tokens (3 palettes + dark, radii, type) | `lib/theme/` |
| Real 185-word vocabulary | `lib/data/vocabulary.dart` |
| Dictation state machine | `lib/state/dictation_controller.dart` |
| History + weekly aggregates + demo seed | `lib/state/history_controller.dart` |
| ASR interface + mock (≈1.7 s latency) | `lib/services/asr.dart` |
| TTS (flutter_tts, fully guarded) | `lib/services/tts.dart` |
| Hand-drawn 2px line icons | `lib/ui/nutq_icons.dart` |
| Mic button, waveform, shimmer, undo toast… | `lib/ui/widgets.dart` |
| Screens | `lib/ui/screens/` |

## Swapping in the real ASR

Implement `AsrEngine` (`lib/services/asr.dart`) over the exported
whisper-medium + AdaLoRA model and pass it to `DictationController` in
`main.dart` instead of `MockWhisperAsr`. That is the only integration point;
also request the real microphone permission in onboarding step 2, and remove
`seedDemoData: true` so history starts empty.

IBM Plex Sans/Mono are bundled in `assets/fonts/` (no runtime font fetching —
"everything runs on this phone").
