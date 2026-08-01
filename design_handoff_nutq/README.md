# Handoff: Nutq, an Assistive Dictation App (Flutter)

## Overview
Nutq (Arabic نُطق, "articulation") is a personalized speech-to-text app for a single user with dysarthria and cerebral palsy. He speaks single English words; a fine-tuned Whisper-medium model (AdaLoRA adapter, on-device) transcribes them from a closed vocabulary of 185 words in 9 semantic categories. The transcription can be spoken aloud (TTS), copied, or sent as a message.

Design principles baked into every screen:
- Ruthlessly minimal interaction: max 3 primary actions per screen.
- Tap-to-start, tap-to-stop. **No press-and-hold gestures anywhere.** Every tap target is at least 44px, most are 52px+.
- The mic never times out mid-word.
- Confidence-aware, never shaming: low confidence shows alternatives as one-tap chips; no red, no error styling on the word itself.
- Latency-honest: the transcribing state names the model and typical latency.
- Send/clear actions are undoable for about 6 seconds.
- Tone: warm, calm, competent. A respectful assistant, not a chatbot and not a medical device.

## About the Design Files
The file in this bundle (`Nutq - Dictation UI.dc.html`, plus the self-contained `Nutq - Standalone.html`) is a **design reference created in HTML**. It is a static hi-fi mockup canvas, not production code. Your task is to **recreate these screens in Flutter** using idiomatic Flutter patterns (Material 3 as a base is fine, but override theming completely to match the tokens below). Do not port the HTML/CSS directly.

Open `Nutq - Standalone.html` in any browser to see all screens side by side. It includes a floating "Tweaks" demo panel (bottom-right); that panel is a design-exploration tool, NOT part of the app UI. Do not implement it as a screen; its three controls map to app settings (theme palette, corner-radius style, transcript text size).

## Fidelity
**High-fidelity.** Colors, typography, spacing, radii, and copy are final. Recreate pixel-perfectly. All copy text in the mocks is the intended production copy (note: the microcopy voice deliberately avoids blame; keep it exactly).

## Suggested Flutter Architecture
- One `ThemeExtension` (or simple token class) holding the palette below; three palette variants exist (Paper/green default, Slate/blue, Clay/rust) plus a dark theme.
- State machine for the dictation screen: `idle → listening → transcribing → result(strong | unsure) | didntCatch`, plus a transient `sent` overlay with undo countdown. Use a sealed class / enum with a `ChangeNotifier`, Riverpod, or Bloc, whatever the codebase prefers.
- TTS via `flutter_tts`; ASR is the user's own on-device Whisper pipeline (out of scope for UI work; mock it behind an interface with adjustable fake latency ~1.7 s).
- Local persistence (history, settings) via sqflite/Isar/Hive.

## Screens / Views

### 1. Onboarding (3 screens, PageView or simple Navigator pushes)
- **O1 Welcome**: green logo square (22px, radius 7), app name "Nutq" 52px/700, tagline "Your voice, in writing." 21px, body paragraph 16px muted. Bottom: full-width primary button "Get started" (64px tall, radius 20), caption "Everything runs on this phone." in mono 12px.
- **O2 Microphone permission**: 76px rounded-square icon container (accent at 12% on white) with mic icon, headline "Nutq needs the microphone" 30px/700, body explains on-device processing and that audio is deleted after each word unless kept. Primary "Allow microphone", text button "Not now" (52px).
- **O3 First word**: centered headline "Say any word" 30px/700, body "Take your time. The mic waits for you and never cuts off mid-word." Bottom: the mic button (see component) with "TAP TO SPEAK" mono caption and a "Skip for now" text button.

### 2. Dictation (main screen, 95% of usage)
Header: logo + name left; three 44px icon buttons right (word board grid icon, history clock icon, settings sliders icon).
States:
- **Idle**: centered "Ready when you are." 27px/600 + hint 16px muted. Mic button bottom-center with mono caption "TAP TO SPEAK".
- **Listening**: status pill top-center (coral dot + "Listening" + elapsed mm:ss in mono, on coral-tinted pill bg). Center: 9-bar animated waveform in the live coral color (bars scaleY 0.25 to 1.0, 0.9 s ease-in-out, staggered ~0.15 s). Hint: "Take your time. The mic stays on until you tap stop." Mic button becomes coral with a white rounded-square stop glyph and a soft expanding pulse ring (1.6 s). Caption "TAP TO STOP". **No auto-stop timer.**
- **Transcribing**: status pill (accent dot + "Transcribing"). Center: shimmering placeholder block 230x72 radius 18 (gradient sweep 1.2 s linear). Texts: "Usually under two seconds." and mono "whisper-medium · AdaLoRA · on-device". Mic button disabled/dimmed, caption "ONE MOMENT".
- **Result, strong match**: mono overline "HEARD", the word at 84px/650 (user-adjustable 64/84/104), three filled accent confidence dots + "Strong match" 13.5px. Link-style "Not right? Tap to fix" (44px hit area). Bottom action stack: primary full-width "Speak it" with speaker icon (72px), then a 2-col grid "Copy" / "Send" (64px, raised bg, 1px border), then a 64px circular outline mic button ("next word").
- **Result, unsure**: overline "HEARD", word with dotted amber underline (3px, offset 10px), one amber + two empty confidence dots, label "Not sure. Did you mean:". Three alternative chips full-width (58px, white, 1.5px border, 21px/600 text). Bottom: primary "Keep \u201cChair\u201d" + text row with mic icon "None of these, say it again" (56px).
- **Didn't catch**: small static gray waveform glyph, headline "I didn't catch that." 27px/600, body "No rush. Tap the mic when you're ready, or pick the word from the board." Mic button + caption "TRY AGAIN", secondary chip button "Open word board" (52px).
- **Sent + undo**: check-in-circle + mono overline "SENT TO MESSAGES" in accent, the word 56px in muted color, "Ready for the next word." Mic button available immediately. Undo toast: full-width dark bar (64px, bg #26241F, radius 20): left "\u201cWater\u201d sent", right pill button "Undo" with a circular countdown ring showing seconds remaining (6 → 0). Tapping Undo restores the pre-send state.

### 3. History
- Header: 44px back button + "History" 24px/700. Search field 52px (raised bg, magnifier icon, placeholder "Search words").
- Rows grouped by day with mono uppercase section labels ("TODAY", "YESTERDAY"). Each row (62px min): 10px category color square (radius 3), word 19px/600, time in mono 12px right-aligned, 44px "speak again" icon button (accent at 10% bg, speaker icon). Tap the speaker: phone speaks the word. Row tap can reopen the word in the result state for copy/send.
- **Empty state**: clock outline glyph 44px in faint color, "Nothing here yet." 22px/600, body "Every word you dictate is kept here, so you can say it again with one tap."

### 4. Word Board (low-energy fallback; no voice required)
- **Categories screen**: header + subtitle "185 words · tap any word and the phone speaks it." Grid 2-col of 9 category cards (118px tall, white, 1px border, radius 20): 12px color square top, name 17px/600 + "N words" mono caption bottom. Category colors listed under Design Tokens.
- **Category detail** (e.g. Basic needs): header with color square + name + count. Wrapped chips (min 56px tall, padding 0 22px, white, 1.5px border, radius 16, 19px/600). Active/speaking chip: accent 10% bg, accent border and text, small speaker icon. Footer caption: "Tap once to speak aloud. Nothing here needs a long-press."

### 5. Settings
Sections with mono uppercase labels:
- **TEXT**: card with "Word size" + live preview of the word at chosen size + slider (32px knob, accent track).
- **SPEECH**: "Voice" row with current value + chevron; "Speaking rate" slider with mono value (e.g. 0.9x).
- **MODEL**: dark card (#26241F): mono "whisper-medium + AdaLoRA" + caption "Tuned to your voice · updated <date>", chevron to Model screen.
- **DATA**: rows "Export history" (CSV) and "Export audio clips" (WAV).
- Footer mono caption: "Nutq 1.0 · everything stays on this phone".

### 6. Model card (from Settings)
Dark spec card: overline "PERSONALIZED ASR" in mint (#7BAF9E), title mono 17px. 2-col mono spec grid: BASE PARAMS 769 M, TRAINABLE 12.4 M, VOCABULARY 185 words · 9 cat., TRAINING CLIPS 2,220, WER · HELD-OUT 8.4 % (mint), MEDIAN LATENCY 1.7 s. Divider, then mono details (adapter config, last fine-tune date, "Runs fully on-device"). Below card: explanation paragraph, button "Export model card (PDF)" (60px raised), dashed-border button "Record new training clips" (60px).

### 7. Weekly error-analysis report ("This week")
- Header "This week" + mono date range "13 to 19 July" + prev/next week 36px chevron buttons.
- Stat cards row (3-col): WORDS 312, FIRST-TRY 91% (accent), CORRECTED 28. 24px/650 numbers, mono 10px labels.
- "First-try accuracy" card: 7 vertical day bars (M..S), past days in hairline gray, latest in accent; caption "up 3% vs last week" in accent mono.
- "Most-corrected pairs" card: rows of `wrong-word (strikethrough, muted) → right-word` with count "7×" mono right-aligned. Footer note inside card: "These pairs are queued for the next fine-tune. Corrections you make are the training data."
- Bottom button: "Export report (CSV)" 56px raised.

### 8. Dark mode
Full dark theme (system-following). Background #16140F (warm charcoal, never pure black), surfaces #221F18, borders #333026, text #F2EFE8 / #97917F. Accent lightens (mix accent 55% toward white for text/icons; primary buttons use accent mixed 80% toward white with dark text). Live coral becomes #E08560 on rgba(214,109,73,0.14) pill.

## Interactions & Behavior
- Mic button: single tap toggles listening. While listening there is **no timeout**; only a tap stops it.
- Alternatives chips (unsure state): tapping a chip replaces the word and goes straight to the strong-match result layout; log the (wrong → right) pair for retraining and the weekly report.
- "Speak it": TTS of the word at the configured voice/rate. "Copy": clipboard + brief confirmation. "Send": share sheet / Messages intent, then the sent state with 6 s undo.
- Undo toast: counts down visibly each second; auto-dismisses at 0.
- Animations: waveform bars 0.9 s ease-in-out staggered; mic pulse ring 1.6 s ease-out; shimmer 1.2 s linear; undo countdown 1 s steps. Everything else is instant or a subtle 150-200 ms fade. No decorative motion.
- History search filters as you type over word text.
- All screens portrait phone-first (design frame 390x844).

## State Management
- Dictation: `enum DictationState { idle, listening, transcribing, resultStrong, resultUnsure, didntCatch, sent }` + current word, alternatives list, confidence tier (3-step), elapsed listen time, undo deadline.
- Settings: wordSize (64/84/104 px), ttsVoice, ttsRate, theme palette (paper/slate/clay + dark), corner style (soft = 1.0x radii, sharp = 0.22x radii).
- History: list of { word, categoryId, timestamp, wasCorrected, correctedFrom? }.
- Report: derived weekly aggregates from history.

## Design Tokens

### Typography
- Family: **IBM Plex Sans** (UI) and **IBM Plex Mono** (machine facts: timestamps, model specs, overlines, counters). Both available via google_fonts. Plex has an Arabic companion for a future bilingual build.
- Scale: transcribed word 84px/650 (settable 64/104); screen titles 24px/700; headlines 27-30px/700; primary buttons 18-19px/600; chips 19-21px/600; body 16px/400 lh 1.6; captions 13-14px; mono overlines 11-12px, letter-spacing 0.12-0.14em, uppercase.

### Color, light "Paper" palette (default)
- accent (primary green) #1E6F5C
- live (mic recording coral) #C75B39; live pill bg #F6E4DC; live text #9A4425 / #B0623F
- unsure amber #C29A3B (dots + dotted underline only; never red anywhere)
- paper (screen bg) #F7F5F0; card #FFFFFF; raised (secondary bg) #EFEBE1; border #E0DBCF; hairline #ECE8DD; desk/canvas #E8E5DD
- ink #1C1B18; ink2 #3C3930; ink3 #55524A; muted #6B675E; faint #8A8478; faint2 #A29B8B; faint3 #B7B1A2
- dark card #26241F with text #F2EFE8, captions #A9A392, mint highlight #7BAF9E

### Alternate palettes (user-selectable theme)
- Slate: accent #3E5C9A, live #C0584D, bg #F1F3F6, raised #E6EAEF, border #D3D9E1, ink #14171C (full ramp mirrors Paper).
- Clay: accent #8C4A2F, live #3E7B8C, bg #F7F1E8, raised #F0E6D6, border #E3D4BC, ink #241E14.

### Category colors (word board + history dots)
Basic needs #5B8FB9 · Actions #6FA083 · Descriptors #C29A3B · Directions & places #B9705B · Greetings & social #B9855B · Numbers #7D9A4E · Questions & connectors #6FA083 · Technology #5B8FB9 · Time #8B6FAE

### Spacing & shape
- Screen padding 24px horizontal; section gaps 16-22px.
- Radii: cards 20, buttons 18-20, chips 16, icon buttons 14, status pill 999. "Sharp" setting multiplies all radii by 0.22.
- Tap targets: minimum 44px, primary flows 52-108px. Mic button 108px circle.
- Shadows: mic button `0 12px 28px -10px accent@60%`; phone frame shadow only in mocks (ignore).

## Assets
- No raster images. All icons are simple 2px-stroke line icons (mic, stop square, speaker, copy, send-arrow, grid, clock, sliders, chevron, check, search, download). Use lucide_icons or hand-drawn `CustomPaint`/SVG to match the mock geometry.
- Fonts from Google Fonts: IBM Plex Sans (400-700), IBM Plex Mono (400-600).

## Screenshots
The `screenshots/` folder contains one PNG per screen (01 rationale through 20 dark-result), named by screen. Use them as the visual ground truth alongside the HTML.

## Files
- `Nutq - Dictation UI.dc.html`: the source design canvas (all screens, light + dark, all states). Rationale panel at the top documents design intent.
- `Nutq - Standalone.html`: same canvas as a single self-contained file; open directly in a browser, works offline.
