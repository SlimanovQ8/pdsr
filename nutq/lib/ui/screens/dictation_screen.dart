import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';
import 'package:share_plus/share_plus.dart';

import '../../data/vocabulary.dart';
import '../../services/tts.dart';
import '../../state/dictation_controller.dart';
import '../../state/settings_controller.dart';
import '../../theme/tokens.dart';
import '../../theme/typography.dart';
import '../nutq_icons.dart';
import '../widgets.dart';
import 'history_screen.dart';
import 'settings_screen.dart';
import 'wordboard_screen.dart';

/// The main dictation screen — where 95% of use happens.
class DictationScreen extends StatefulWidget {
  const DictationScreen({super.key});

  @override
  State<DictationScreen> createState() => _DictationScreenState();
}

class _DictationScreenState extends State<DictationScreen> {
  String? _toast;
  Timer? _toastTimer;

  void _showToast(String message) {
    _toastTimer?.cancel();
    setState(() => _toast = message);
    _toastTimer = Timer(const Duration(milliseconds: 1800), () {
      if (mounted) setState(() => _toast = null);
    });
  }

  @override
  void dispose() {
    _toastTimer?.cancel();
    super.dispose();
  }

  void _speak(String word) {
    final settings = context.read<SettingsController>();
    context.read<TtsService>().speak(
      displayWord(word),
      rate: settings.ttsRate,
      voiceName: settings.voiceName,
      voiceLocale: settings.voiceLocale,
    );
  }

  Future<void> _copy(String word) async {
    await Clipboard.setData(ClipboardData(text: displayWord(word)));
    if (mounted) _showToast('“${displayWord(word)}” copied');
  }

  Future<void> _send(DictationController c) async {
    final word = c.word;
    if (word == null) return;
    try {
      await Share.share(displayWord(word));
    } catch (_) {
      // No share target on this platform: fall back to the clipboard so the
      // word still reaches the messaging app.
      await Clipboard.setData(ClipboardData(text: displayWord(word)));
    }
    c.markSent();
  }

  @override
  Widget build(BuildContext context) {
    final c = context.watch<DictationController>();
    final t = NutqTokens.of(context);
    return Scaffold(
      body: SafeArea(
        child: Stack(
          children: [
            AnimatedSwitcher(
              duration: const Duration(milliseconds: 180),
              child: KeyedSubtree(
                key: ValueKey(c.state),
                child: _buildState(context, c, t),
              ),
            ),
            if (_toast != null)
              Positioned(
                left: 24,
                right: 24,
                bottom: 190,
                child: Center(child: MiniToast(_toast!)),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildState(
    BuildContext context,
    DictationController c,
    NutqTokens t,
  ) {
    return switch (c.state) {
      DictationState.idle => _idle(context, c, t),
      DictationState.listening => _listening(context, c, t),
      DictationState.transcribing => _transcribing(context, t),
      DictationState.resultStrong => _resultStrong(context, c, t),
      DictationState.resultUnsure => _resultUnsure(context, c, t),
      DictationState.didntCatch => _didntCatch(context, c, t),
      DictationState.sent => _sent(context, c, t),
    };
  }

  // ---- idle --------------------------------------------------------------

  Widget _idle(BuildContext context, DictationController c, NutqTokens t) {
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 10, 24, 0),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Row(
                children: [
                  Container(
                    width: 12,
                    height: 12,
                    decoration: BoxDecoration(
                      color: t.accentText,
                      borderRadius: BorderRadius.circular(4),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    'Nutq',
                    style: sans(
                      18,
                      w: FontWeight.w700,
                      color: t.ink,
                      em: -0.01,
                    ),
                  ),
                ],
              ),
              Row(
                children: [
                  HeaderIconButton(
                    key: const Key('wordboardButton'),
                    icon: NutqIcon.grid,
                    onTap: () => Navigator.of(
                      context,
                    ).push(nutqRoute(const WordboardScreen())),
                  ),
                  const SizedBox(width: 10),
                  HeaderIconButton(
                    key: const Key('historyButton'),
                    icon: NutqIcon.clock,
                    onTap: () => Navigator.of(
                      context,
                    ).push(nutqRoute(const HistoryScreen())),
                  ),
                  const SizedBox(width: 10),
                  HeaderIconButton(
                    key: const Key('settingsButton'),
                    icon: NutqIcon.sliders,
                    onTap: () => Navigator.of(
                      context,
                    ).push(nutqRoute(const SettingsScreen())),
                  ),
                ],
              ),
            ],
          ),
        ),
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 36),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Text(
                  'Ready when you are.',
                  style: sans(27, w: FontWeight.w600, color: t.ink, em: -0.01),
                ),
                const SizedBox(height: 14),
                ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 280),
                  child: Text(
                    "Tap the mic, say one word, tap again when you're done.",
                    textAlign: TextAlign.center,
                    style: sans(16, color: t.muted, height: 1.6),
                  ),
                ),
              ],
            ),
          ),
        ),
        _micBottom(
          mic: MicButton(
            key: const Key('micButton'),
            mode: MicMode.primary,
            onTap: c.startListening,
          ),
          caption: Text('TAP TO SPEAK', style: overline(12, t.faint)),
        ),
      ],
    );
  }

  // ---- listening ---------------------------------------------------------

  Widget _listening(BuildContext context, DictationController c, NutqTokens t) {
    final e = c.elapsed;
    final mm = e.inMinutes;
    final ss = (e.inSeconds % 60).toString().padLeft(2, '0');
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.only(top: 14),
          child: Center(
            child: StatusPill(
              dotColor: t.isDark ? t.liveInk : t.live,
              text: 'Listening',
              textColor: t.liveInk,
              background: t.liveBg,
              trailing: Text('$mm:$ss', style: mono(13, color: t.liveInk2)),
            ),
          ),
        ),
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 36),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Waveform(color: t.waveformColor),
                const SizedBox(height: 32),
                ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 260),
                  child: Text(
                    'Take your time. The mic stays on until you tap stop.',
                    textAlign: TextAlign.center,
                    style: sans(16, color: t.muted, height: 1.6),
                  ),
                ),
              ],
            ),
          ),
        ),
        _micBottom(
          mic: MicButton(
            key: const Key('micButton'),
            mode: MicMode.live,
            onTap: c.stopListening,
          ),
          caption: Text('TAP TO STOP', style: overline(12, t.liveInk2)),
        ),
      ],
    );
  }

  // ---- transcribing ------------------------------------------------------

  Widget _transcribing(BuildContext context, NutqTokens t) {
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.only(top: 14),
          child: Center(
            child: StatusPill(
              dotColor: t.accentText,
              text: 'Transcribing',
              textColor: t.accentText,
              background: t.transcribePillBg,
            ),
          ),
        ),
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 36),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                const ShimmerBlock(),
                const SizedBox(height: 26),
                Text(
                  'Usually under two seconds.',
                  style: sans(16, color: t.muted),
                ),
                const SizedBox(height: 26),
                Text(
                  'whisper-medium · AdaLoRA · on-device',
                  style: mono(12, color: t.faint2),
                ),
              ],
            ),
          ),
        ),
        _micBottom(
          mic: const MicButton(mode: MicMode.disabled, onTap: null),
          caption: Text('ONE MOMENT', style: overline(12, t.faint3)),
        ),
      ],
    );
  }

  // ---- result: strong match ----------------------------------------------

  Widget _resultStrong(
    BuildContext context,
    DictationController c,
    NutqTokens t,
  ) {
    final settings = context.watch<SettingsController>();
    final word = displayWord(c.word ?? '');
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 32),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Text('HEARD', style: overline(12, t.faint, em: 0.14)),
                const SizedBox(height: 18),
                WordDisplay(
                  text: word,
                  fontSize: settings.wordSize,
                  color: t.ink,
                ),
                const SizedBox(height: 18),
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const ConfidenceDots(strong: true),
                    const SizedBox(width: 8),
                    Text('Strong match', style: sans(13.5, color: t.muted)),
                  ],
                ),
                const SizedBox(height: 6),
                LinkText('Not right? Tap to fix', onTap: c.startFix),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 44),
          child: Column(
            children: [
              PrimaryButton(
                label: 'Speak it',
                height: 72,
                fontSize: 19,
                icon: NutqIconW(
                  NutqIcon.speaker,
                  size: 24,
                  color: t.primaryBtnFg,
                ),
                onTap: () => _speak(c.word!),
              ),
              const SizedBox(height: 12),
              Row(
                children: [
                  Expanded(
                    child: RaisedButtonN(
                      label: 'Copy',
                      icon: NutqIcon.copy,
                      onTap: () => _copy(c.word!),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: RaisedButtonN(
                      label: 'Send',
                      icon: NutqIcon.send,
                      onTap: () => _send(c),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 12),
              Padding(
                padding: const EdgeInsets.only(top: 8),
                child: OutlineMicButton(onTap: c.startListening),
              ),
            ],
          ),
        ),
      ],
    );
  }

  // ---- result: unsure ----------------------------------------------------

  Widget _resultUnsure(
    BuildContext context,
    DictationController c,
    NutqTokens t,
  ) {
    final settings = context.watch<SettingsController>();
    final word = displayWord(c.word ?? '');
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 32),
            child: Center(
              child: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text('HEARD', style: overline(12, t.faint, em: 0.14)),
                    const SizedBox(height: 18),
                    WordDisplay(
                      text: word,
                      fontSize: settings.wordSize,
                      color: t.ink,
                      underline: true,
                    ),
                    const SizedBox(height: 18),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const ConfidenceDots(strong: false),
                        const SizedBox(width: 8),
                        Text(
                          'Not sure. Did you mean:',
                          style: sans(13.5, color: t.muted),
                        ),
                      ],
                    ),
                    const SizedBox(height: 24),
                    for (final alt in c.alternatives) ...[
                      Tappable(
                        onTap: () => c.chooseAlternative(alt),
                        child: Container(
                          height: 58,
                          width: double.infinity,
                          decoration: BoxDecoration(
                            color: t.card,
                            borderRadius: t.br(16),
                            border: Border.all(color: t.border, width: 1.5),
                          ),
                          alignment: Alignment.center,
                          child: Text(
                            displayWord(alt),
                            style: sans(21, w: FontWeight.w600, color: t.ink),
                          ),
                        ),
                      ),
                      const SizedBox(height: 10),
                    ],
                  ],
                ),
              ),
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 44),
          child: Column(
            children: [
              PrimaryButton(label: 'Keep “$word”', onTap: c.acceptUnsure),
              const SizedBox(height: 12),
              Tappable(
                onTap: c.sayItAgain,
                child: Container(
                  height: 56,
                  alignment: Alignment.center,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      NutqIconW(NutqIcon.mic, size: 18, color: t.muted),
                      const SizedBox(width: 10),
                      Text(
                        'None of these, say it again',
                        style: sans(16, w: FontWeight.w500, color: t.muted),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  // ---- didn't catch ------------------------------------------------------

  Widget _didntCatch(
    BuildContext context,
    DictationController c,
    NutqTokens t,
  ) {
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 36),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                const StaticWaveGlyph(),
                const SizedBox(height: 16),
                Text(
                  "I didn't catch that.",
                  style: sans(27, w: FontWeight.w600, color: t.ink, em: -0.01),
                ),
                const SizedBox(height: 16),
                ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 280),
                  child: Text(
                    "No rush. Tap the mic when you're ready, or pick the "
                    'word from the board.',
                    textAlign: TextAlign.center,
                    style: sans(16, color: t.muted, height: 1.6),
                  ),
                ),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 44),
          child: Column(
            children: [
              MicButton(
                key: const Key('micButton'),
                mode: MicMode.primary,
                onTap: c.startListening,
              ),
              const SizedBox(height: 16),
              Text('TRY AGAIN', style: overline(12, t.faint)),
              const SizedBox(height: 16),
              Tappable(
                onTap: () => Navigator.of(
                  context,
                ).push(nutqRoute(const WordboardScreen())),
                child: Container(
                  height: 52,
                  padding: const EdgeInsets.symmetric(horizontal: 24),
                  decoration: BoxDecoration(
                    color: t.raised,
                    borderRadius: t.br(16),
                    border: Border.all(color: t.border),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      NutqIconW(NutqIcon.grid, size: 18, color: t.ink3),
                      const SizedBox(width: 10),
                      Text(
                        'Open word board',
                        style: sans(16, w: FontWeight.w600, color: t.ink2),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  // ---- sent + undo -------------------------------------------------------

  Widget _sent(BuildContext context, DictationController c, NutqTokens t) {
    final word = displayWord(c.sentWord ?? '');
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 32),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Container(
                      width: 22,
                      height: 22,
                      decoration: BoxDecoration(
                        color: t.accentWash14,
                        shape: BoxShape.circle,
                      ),
                      alignment: Alignment.center,
                      child: NutqIconW(
                        NutqIcon.check,
                        size: 12,
                        color: t.accentText,
                        strokeWidth: 3,
                      ),
                    ),
                    const SizedBox(width: 8),
                    Text(
                      'SENT TO MESSAGES',
                      style: overline(12, t.accentText, em: 0.14),
                    ),
                  ],
                ),
                const SizedBox(height: 18),
                WordDisplay(text: word, fontSize: 56, color: t.faint),
                const SizedBox(height: 18),
                Text(
                  'Ready for the next word.',
                  style: sans(16, color: t.muted),
                ),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 44),
          child: Column(
            children: [
              MicButton(
                key: const Key('micButton'),
                mode: MicMode.primary,
                onTap: c.startListening,
              ),
              if (c.undoSecondsLeft > 0) ...[
                const SizedBox(height: 20),
                UndoToast(
                  message: '“$word” sent',
                  secondsLeft: c.undoSecondsLeft,
                  totalSeconds: kUndoSeconds,
                  onUndo: c.undoSend,
                ),
              ],
            ],
          ),
        ),
      ],
    );
  }

  Widget _micBottom({required Widget mic, required Widget caption}) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(24, 0, 24, 44),
      child: Column(children: [mic, const SizedBox(height: 16), caption]),
    );
  }
}
