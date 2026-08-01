import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../state/dictation_controller.dart';
import '../../state/settings_controller.dart';
import '../../theme/tokens.dart';
import '../../theme/typography.dart';
import '../nutq_icons.dart';
import '../widgets.dart';

/// Three screens, one goal: record a word.
class OnboardingScreen extends StatefulWidget {
  const OnboardingScreen({super.key});

  @override
  State<OnboardingScreen> createState() => _OnboardingScreenState();
}

class _OnboardingScreenState extends State<OnboardingScreen> {
  final _controller = PageController();

  void _next() => _controller.nextPage(
    duration: const Duration(milliseconds: 200),
    curve: Curves.easeOut,
  );

  void _finish({required bool startListening}) {
    final settings = context.read<SettingsController>();
    if (startListening) {
      context.read<DictationController>().startListening();
    }
    settings.completeOnboarding();
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: PageView(
          controller: _controller,
          physics: const NeverScrollableScrollPhysics(),
          children: [
            _WelcomePage(onNext: _next),
            _MicrophonePage(onNext: _next),
            _FirstWordPage(
              onSpeak: () => _finish(startListening: true),
              onSkip: () => _finish(startListening: false),
            ),
          ],
        ),
      ),
    );
  }
}

class _WelcomePage extends StatelessWidget {
  const _WelcomePage({required this.onNext});

  final VoidCallback onNext;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 36),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  width: 22,
                  height: 22,
                  decoration: BoxDecoration(
                    color: t.accent,
                    borderRadius: BorderRadius.circular(7),
                  ),
                ),
                const SizedBox(height: 24),
                Text(
                  'Nutq',
                  style: sans(
                    52,
                    w: FontWeight.w700,
                    color: t.ink,
                    em: -0.02,
                    height: 1.05,
                  ),
                ),
                const SizedBox(height: 24),
                Text(
                  'Your voice, in writing.',
                  style: sans(21, color: t.ink2, height: 1.45),
                ),
                const SizedBox(height: 24),
                Text(
                  'Built for one voice: yours. A 185-word vocabulary, tuned '
                  'to how you speak. Say a word; Nutq writes it, says it, or '
                  'sends it.',
                  style: sans(16, color: t.muted, height: 1.6),
                ),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 44),
          child: Column(
            children: [
              PrimaryButton(label: 'Get started', onTap: onNext),
              const SizedBox(height: 14),
              Text(
                'Everything runs on this phone.',
                style: mono(12, color: t.faint),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _MicrophonePage extends StatelessWidget {
  const _MicrophonePage({required this.onNext});

  final VoidCallback onNext;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 36),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  width: 76,
                  height: 76,
                  decoration: BoxDecoration(
                    color: t.accentWash12,
                    borderRadius: t.br(24),
                  ),
                  alignment: Alignment.center,
                  child: NutqIconW(NutqIcon.mic, size: 32, color: t.accentText),
                ),
                const SizedBox(height: 24),
                Text(
                  'Nutq needs the microphone',
                  style: sans(
                    30,
                    w: FontWeight.w700,
                    color: t.ink,
                    em: -0.015,
                    height: 1.2,
                  ),
                ),
                const SizedBox(height: 24),
                Text(
                  'Audio is transcribed on-device and deleted after each word '
                  'unless you choose to keep it. Nothing is uploaded, ever.',
                  style: sans(16.5, color: t.muted, height: 1.6),
                ),
              ],
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 44),
          child: Column(
            children: [
              // Real permission request lands with the ASR integration; the
              // mock pipeline never opens the mic.
              PrimaryButton(label: 'Allow microphone', onTap: onNext),
              const SizedBox(height: 14),
              Tappable(
                onTap: onNext,
                child: Container(
                  height: 52,
                  alignment: Alignment.center,
                  child: Text('Not now', style: sans(16, color: t.faint)),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _FirstWordPage extends StatelessWidget {
  const _FirstWordPage({required this.onSpeak, required this.onSkip});

  final VoidCallback onSpeak;
  final VoidCallback onSkip;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Column(
      children: [
        Expanded(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 36),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Text(
                  'Say any word',
                  textAlign: TextAlign.center,
                  style: sans(
                    30,
                    w: FontWeight.w700,
                    color: t.ink,
                    em: -0.015,
                    height: 1.25,
                  ),
                ),
                const SizedBox(height: 20),
                ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 280),
                  child: Text(
                    'Take your time. The mic waits for you and never cuts '
                    'off mid-word.',
                    textAlign: TextAlign.center,
                    style: sans(16.5, color: t.muted, height: 1.6),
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
              MicButton(mode: MicMode.primary, onTap: onSpeak),
              const SizedBox(height: 18),
              Text('TAP TO SPEAK', style: overline(12, t.faint)),
              const SizedBox(height: 18),
              Tappable(
                onTap: onSkip,
                child: Container(
                  height: 44,
                  alignment: Alignment.center,
                  child: Text('Skip for now', style: sans(15, color: t.faint)),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}
