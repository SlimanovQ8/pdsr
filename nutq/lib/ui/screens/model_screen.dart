import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:share_plus/share_plus.dart';

import '../../theme/tokens.dart';
import '../../theme/typography.dart';
import '../nutq_icons.dart';
import '../widgets.dart';

/// Model card — honest about what's under the hood, exportable for the
/// clinical committee.
class ModelScreen extends StatelessWidget {
  const ModelScreen({super.key});

  static const _specs = [
    ('BASE PARAMS', '769 M', false),
    ('TRAINABLE', '12.4 M', false),
    ('VOCABULARY', '185 words · 9 cat.', false),
    ('TRAINING CLIPS', '2,220', false),
    ('WER · HELD-OUT', '8.4 %', true),
    ('MEDIAN LATENCY', '1.7 s', false),
  ];

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            const BackHeader(title: 'Model'),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(24, 20, 24, 24),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    _specCard(t),
                    const SizedBox(height: 16),
                    Text(
                      'Accuracy is measured on your held-out recordings, not '
                      'a benchmark. When you correct a word, the pair is '
                      'logged for the next fine-tune.',
                      style: sans(14.5, color: t.muted, height: 1.6),
                    ),
                    const SizedBox(height: 16),
                    RaisedButtonN(
                      label: 'Export model card (PDF)',
                      height: 60,
                      fontSize: 16.5,
                      onTap: () => _exportCard(context),
                    ),
                    const SizedBox(height: 16),
                    Tappable(
                      onTap: () => _toast(
                        context,
                        'Recording arrives with the ASR integration.',
                      ),
                      child: CustomPaint(
                        painter: DashedBorderPainter(
                          color: t.ghost,
                          radius: t.r(18),
                        ),
                        child: Container(
                          height: 60,
                          alignment: Alignment.center,
                          child: Text(
                            'Record new training clips',
                            style: sans(16, w: FontWeight.w500, color: t.faint),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _specCard(NutqTokens t) {
    return Container(
      padding: const EdgeInsets.fromLTRB(22, 24, 22, 24),
      decoration: BoxDecoration(color: t.darkCard, borderRadius: t.br(20)),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text('PERSONALIZED ASR', style: overline(12, t.mint, em: 0.10)),
          const SizedBox(height: 4),
          Text(
            'whisper-medium · AdaLoRA',
            style: mono(17, w: FontWeight.w600, color: t.darkCardText),
          ),
          const SizedBox(height: 18),
          _specGrid(t),
          const SizedBox(height: 18),
          Container(
            padding: const EdgeInsets.only(top: 14),
            decoration: const BoxDecoration(
              border: Border(top: BorderSide(color: Color(0x1AFFFFFF))),
            ),
            width: double.infinity,
            child: Text(
              'Adapter: AdaLoRA r=8 → 4\n'
              'Last fine-tune: 2 May 2026\n'
              'Runs fully on-device',
              style: mono(12, color: t.faint, height: 1.7),
            ),
          ),
        ],
      ),
    );
  }

  Widget _specGrid(NutqTokens t) {
    return Column(
      children: [
        for (var row = 0; row < 3; row++) ...[
          if (row > 0) const SizedBox(height: 14),
          Row(
            children: [
              for (var col = 0; col < 2; col++)
                Expanded(
                  child: Padding(
                    padding: EdgeInsets.only(left: col == 1 ? 20 : 0),
                    child: _specCell(t, _specs[row * 2 + col]),
                  ),
                ),
            ],
          ),
        ],
      ],
    );
  }

  Widget _specCell(NutqTokens t, (String, String, bool) spec) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(spec.$1, style: mono(11, color: t.faint)),
        const SizedBox(height: 2),
        Text(
          spec.$2,
          style: mono(15, color: spec.$3 ? t.mint : t.darkCardText),
        ),
      ],
    );
  }

  Future<void> _exportCard(BuildContext context) async {
    final text = StringBuffer('Nutq — personalized ASR model card\n\n');
    for (final s in _specs) {
      text.writeln('${s.$1}: ${s.$2}');
    }
    text.writeln('\nAdapter: AdaLoRA r=8 -> 4');
    text.writeln('Last fine-tune: 2 May 2026');
    text.writeln('Runs fully on-device');
    try {
      await Share.share(text.toString(), subject: 'Nutq model card');
    } catch (_) {
      await Clipboard.setData(ClipboardData(text: text.toString()));
      if (context.mounted) _toast(context, 'Model card copied to clipboard.');
    }
  }

  void _toast(BuildContext context, String message) {
    final t = NutqTokens.of(context);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        behavior: SnackBarBehavior.floating,
        backgroundColor: t.darkCard,
        shape: RoundedRectangleBorder(borderRadius: t.br(16)),
        content: Text(message, style: sans(15, color: t.darkCardText)),
        duration: const Duration(milliseconds: 1800),
      ),
    );
  }
}
