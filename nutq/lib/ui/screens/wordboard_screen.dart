import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../data/vocabulary.dart';
import '../../services/tts.dart';
import '../../state/settings_controller.dart';
import '../../theme/tokens.dart';
import '../../theme/typography.dart';
import '../nutq_icons.dart';
import '../widgets.dart';

/// The low-energy path: all 185 words, zero voice required.
class WordboardScreen extends StatelessWidget {
  const WordboardScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final total = kAllWords.length;
    return Scaffold(
      body: SafeArea(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const BackHeader(title: 'Word board'),
            Padding(
              padding: const EdgeInsets.fromLTRB(24, 8, 24, 4),
              child: Text(
                '$total words · tap any word and the phone speaks it.',
                style: sans(14.5, color: t.faint),
              ),
            ),
            Expanded(
              child: GridView.builder(
                padding: const EdgeInsets.fromLTRB(24, 14, 24, 28),
                gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
                  crossAxisCount: 2,
                  mainAxisExtent: 118,
                  crossAxisSpacing: 12,
                  mainAxisSpacing: 12,
                ),
                itemCount: kCategories.length,
                itemBuilder: (context, i) {
                  final c = kCategories[i];
                  return Tappable(
                    onTap: () => Navigator.of(
                      context,
                    ).push(nutqRoute(CategoryScreen(category: c))),
                    child: Container(
                      padding: const EdgeInsets.fromLTRB(18, 16, 18, 16),
                      decoration: BoxDecoration(
                        color: t.card,
                        borderRadius: t.br(20),
                        border: Border.all(color: t.border),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          CategorySquare(c.color),
                          Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              FittedBox(
                                fit: BoxFit.scaleDown,
                                child: Text(
                                  c.name,
                                  maxLines: 1,
                                  style: sans(
                                    17,
                                    w: FontWeight.w600,
                                    color: t.ink,
                                  ),
                                ),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                '${c.count} words',
                                style: mono(12, color: t.faint2),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// One category: wrapped word chips; tap once to speak aloud.
class CategoryScreen extends StatefulWidget {
  const CategoryScreen({super.key, required this.category});

  final WordCategory category;

  @override
  State<CategoryScreen> createState() => _CategoryScreenState();
}

class _CategoryScreenState extends State<CategoryScreen> {
  String? _speaking;

  Future<void> _speak(String word) async {
    final settings = context.read<SettingsController>();
    final tts = context.read<TtsService>();
    setState(() => _speaking = word);
    await Future.wait([
      tts.speak(
        displayWord(word),
        rate: settings.ttsRate,
        voiceName: settings.voiceName,
        voiceLocale: settings.voiceLocale,
      ),
      Future<void>.delayed(const Duration(milliseconds: 600)),
    ]);
    if (mounted && _speaking == word) setState(() => _speaking = null);
  }

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final c = widget.category;
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            BackHeader(
              title: c.name,
              beforeTitle: CategorySquare(c.color),
              afterTitle: Text('${c.count}', style: mono(13, color: t.faint2)),
            ),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(24, 20, 24, 12),
                child: Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [for (final word in c.words) _chip(t, word)],
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(24, 0, 24, 36),
              child: Text(
                'Tap once to speak aloud. Nothing here needs a long-press.',
                textAlign: TextAlign.center,
                style: sans(13.5, color: t.faint2),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _chip(NutqTokens t, String word) {
    final active = _speaking == word;
    return Tappable(
      onTap: () => _speak(word),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 150),
        constraints: const BoxConstraints(minHeight: 56),
        padding: const EdgeInsets.symmetric(horizontal: 22),
        decoration: BoxDecoration(
          color: active ? t.accentWash10 : t.card,
          borderRadius: t.br(16),
          border: Border.all(
            color: active ? t.accentText : t.border,
            width: 1.5,
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              displayWord(word),
              style: sans(
                19,
                w: FontWeight.w600,
                color: active ? t.accentText : t.ink,
              ),
            ),
            if (active) ...[
              const SizedBox(width: 10),
              NutqIconW(NutqIcon.speaker, size: 16, color: t.accentText),
            ],
          ],
        ),
      ),
    );
  }
}
