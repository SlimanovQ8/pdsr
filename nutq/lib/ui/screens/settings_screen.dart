import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';
import 'package:share_plus/share_plus.dart';

import '../../services/tts.dart';
import '../../state/history_controller.dart';
import '../../state/settings_controller.dart';
import '../../theme/tokens.dart';
import '../../theme/typography.dart';
import '../nutq_icons.dart';
import '../widgets.dart';
import 'model_screen.dart';
import 'report_screen.dart';

class SettingsScreen extends StatelessWidget {
  const SettingsScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final settings = context.watch<SettingsController>();
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            const BackHeader(title: 'Settings'),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(24, 18, 24, 24),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    _section(t, 'Text', _textCard(context, t, settings)),
                    const SizedBox(height: 22),
                    _section(t, 'Speech', _speechCard(context, t, settings)),
                    const SizedBox(height: 22),
                    _section(
                      t,
                      'Appearance',
                      _appearanceCard(context, t, settings),
                    ),
                    const SizedBox(height: 22),
                    _section(t, 'Model', _modelCard(context, t)),
                    const SizedBox(height: 22),
                    _section(t, 'Report', _reportCard(context, t)),
                    const SizedBox(height: 22),
                    _section(t, 'Data', _dataCard(context, t)),
                    const SizedBox(height: 22),
                    Center(
                      child: Padding(
                        padding: const EdgeInsets.only(top: 4),
                        child: Text(
                          'Nutq 1.0 · everything stays on this phone',
                          style: mono(12, color: t.faint3),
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

  Widget _section(NutqTokens t, String label, Widget card) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [SectionLabel(label), const SizedBox(height: 10), card],
    );
  }

  // ---- TEXT --------------------------------------------------------------

  Widget _textCard(
    BuildContext context,
    NutqTokens t,
    SettingsController settings,
  ) {
    final sizeIndex = kWordSizes.indexOf(settings.wordSize).clamp(0, 2);
    return CardBox(
      padding: const EdgeInsets.fromLTRB(20, 18, 20, 18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Word size',
                style: sans(16, w: FontWeight.w600, color: t.ink),
              ),
              // Live preview of the transcript at the chosen size (scaled).
              Text(
                'Water',
                style: sans(
                  settings.wordSize * 0.4,
                  w: FontWeight.w600,
                  color: t.ink,
                  em: -0.02,
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          NutqSlider(
            value: sizeIndex / 2,
            onChanged: (v) {
              final i = (v * 2).round().clamp(0, 2);
              settings.wordSize = kWordSizes[i];
            },
          ),
        ],
      ),
    );
  }

  // ---- SPEECH ------------------------------------------------------------

  Widget _speechCard(
    BuildContext context,
    NutqTokens t,
    SettingsController settings,
  ) {
    return CardBox(
      child: Column(
        children: [
          Tappable(
            onTap: () => _showVoiceSheet(context),
            child: Container(
              constraints: const BoxConstraints(minHeight: 60),
              padding: const EdgeInsets.symmetric(horizontal: 20),
              decoration: BoxDecoration(
                border: Border(bottom: BorderSide(color: t.hairline)),
              ),
              child: Row(
                children: [
                  Text(
                    'Voice',
                    style: sans(16, w: FontWeight.w600, color: t.ink),
                  ),
                  const Spacer(),
                  Flexible(
                    child: Text(
                      settings.voiceLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: sans(15, color: t.faint),
                    ),
                  ),
                  const SizedBox(width: 8),
                  NutqIconW(NutqIcon.chevronRight, size: 16, color: t.faint3),
                ],
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 16, 20, 16),
            child: Column(
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      'Speaking rate',
                      style: sans(16, w: FontWeight.w600, color: t.ink),
                    ),
                    Text(
                      '${settings.ttsRate.toStringAsFixed(1)}×',
                      style: mono(14, color: t.faint),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                NutqSlider(
                  height: 40,
                  value: (settings.ttsRate - 0.5) / 0.9,
                  onChanged: (v) {
                    final rate = (0.5 + v * 0.9);
                    settings.ttsRate = (rate * 10).round() / 10;
                  },
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  void _showVoiceSheet(BuildContext context) {
    final t = NutqTokens.of(context);
    final settings = context.read<SettingsController>();
    final tts = context.read<TtsService>();
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: t.card,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(t.r(24))),
      ),
      builder: (sheetContext) {
        return SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(24, 20, 24, 20),
            child: FutureBuilder<List<TtsVoice>>(
              future: tts.voices(),
              builder: (context, snapshot) {
                final voices = snapshot.data ?? const <TtsVoice>[];
                return Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const SectionLabel('Voice'),
                    const SizedBox(height: 8),
                    Flexible(
                      child: ListView(
                        shrinkWrap: true,
                        children: [
                          _voiceRow(
                            sheetContext,
                            t,
                            'System default',
                            selected: settings.voiceName == null,
                            onTap: () {
                              settings.setVoice(null, null);
                              Navigator.of(sheetContext).pop();
                            },
                          ),
                          for (final v in voices)
                            _voiceRow(
                              sheetContext,
                              t,
                              v.name,
                              selected: settings.voiceName == v.name,
                              onTap: () {
                                settings.setVoice(v.name, v.locale);
                                Navigator.of(sheetContext).pop();
                              },
                            ),
                        ],
                      ),
                    ),
                  ],
                );
              },
            ),
          ),
        );
      },
    );
  }

  Widget _voiceRow(
    BuildContext context,
    NutqTokens t,
    String label, {
    required bool selected,
    required VoidCallback onTap,
  }) {
    return Tappable(
      onTap: onTap,
      child: Container(
        constraints: const BoxConstraints(minHeight: 56),
        child: Row(
          children: [
            Expanded(
              child: Text(
                label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: sans(
                  16,
                  w: selected ? FontWeight.w600 : FontWeight.w400,
                  color: t.ink,
                ),
              ),
            ),
            if (selected)
              NutqIconW(NutqIcon.check, size: 18, color: t.accentText),
          ],
        ),
      ),
    );
  }

  // ---- APPEARANCE (the design's Tweaks panel, as real settings) ----------

  Widget _appearanceCard(
    BuildContext context,
    NutqTokens t,
    SettingsController settings,
  ) {
    return CardBox(
      child: Column(
        children: [
          Container(
            constraints: const BoxConstraints(minHeight: 68),
            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
            decoration: BoxDecoration(
              border: Border(bottom: BorderSide(color: t.hairline)),
            ),
            child: Row(
              children: [
                Text(
                  'Palette',
                  style: sans(16, w: FontWeight.w600, color: t.ink),
                ),
                const Spacer(),
                for (final id in NutqPaletteId.values) ...[
                  _swatch(t, settings, id),
                  if (id != NutqPaletteId.values.last)
                    const SizedBox(width: 10),
                ],
              ],
            ),
          ),
          Container(
            constraints: const BoxConstraints(minHeight: 64),
            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
            child: Row(
              children: [
                Text(
                  'Corners',
                  style: sans(16, w: FontWeight.w600, color: t.ink),
                ),
                const Spacer(),
                _cornerButton(t, settings, CornerStyle.soft, 'Soft', 12),
                const SizedBox(width: 8),
                _cornerButton(t, settings, CornerStyle.sharp, 'Sharp', 4),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _swatch(NutqTokens t, SettingsController settings, NutqPaletteId id) {
    final p = paletteFor(id);
    final selected = settings.palette == id;
    return Tappable(
      key: Key('swatch-${id.name}'),
      onTap: () => settings.palette = id,
      child: Container(
        width: 40,
        height: 40,
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          border: Border.all(
            color: selected ? t.accentText : t.border,
            width: selected ? 2 : 1,
          ),
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [p.paper, p.paper, p.accent, p.accent],
            stops: const [0, 0.5, 0.5, 1],
          ),
        ),
      ),
    );
  }

  Widget _cornerButton(
    NutqTokens t,
    SettingsController settings,
    CornerStyle style,
    String label,
    double radius,
  ) {
    final selected = settings.corners == style;
    return Tappable(
      key: Key('corners-${style.name}'),
      onTap: () => settings.corners = style,
      child: Container(
        width: 76,
        height: 40,
        decoration: BoxDecoration(
          color: t.raised,
          borderRadius: BorderRadius.circular(radius),
          border: Border.all(
            color: selected ? t.accentText : Colors.transparent,
            width: 1.5,
          ),
        ),
        alignment: Alignment.center,
        child: Text(
          label,
          style: sans(
            14,
            w: FontWeight.w600,
            color: selected ? t.ink : t.muted,
          ),
        ),
      ),
    );
  }

  // ---- MODEL -------------------------------------------------------------

  Widget _modelCard(BuildContext context, NutqTokens t) {
    return Tappable(
      onTap: () => Navigator.of(context).push(nutqRoute(const ModelScreen())),
      child: Container(
        padding: const EdgeInsets.fromLTRB(20, 18, 20, 18),
        decoration: BoxDecoration(color: t.darkCard, borderRadius: t.br(20)),
        child: Row(
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'whisper-medium + AdaLoRA',
                    style: mono(14, w: FontWeight.w600, color: t.darkCardText),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    'Tuned to your voice · updated 2 May 2026',
                    style: sans(13.5, color: t.darkCardCaption),
                  ),
                ],
              ),
            ),
            NutqIconW(NutqIcon.chevronRight, size: 16, color: t.faint),
          ],
        ),
      ),
    );
  }

  // ---- REPORT ------------------------------------------------------------

  Widget _reportCard(BuildContext context, NutqTokens t) {
    return CardBox(
      child: Tappable(
        onTap: () =>
            Navigator.of(context).push(nutqRoute(const ReportScreen())),
        child: Container(
          constraints: const BoxConstraints(minHeight: 56),
          padding: const EdgeInsets.symmetric(horizontal: 20),
          child: Row(
            children: [
              Text(
                'This week',
                style: sans(16, w: FontWeight.w600, color: t.ink),
              ),
              const Spacer(),
              NutqIconW(NutqIcon.chevronRight, size: 16, color: t.faint3),
            ],
          ),
        ),
      ),
    );
  }

  // ---- DATA --------------------------------------------------------------

  Widget _dataCard(BuildContext context, NutqTokens t) {
    return CardBox(
      child: Column(
        children: [
          Tappable(
            onTap: () => _exportHistory(context),
            child: Container(
              constraints: const BoxConstraints(minHeight: 56),
              padding: const EdgeInsets.symmetric(horizontal: 20),
              decoration: BoxDecoration(
                border: Border(bottom: BorderSide(color: t.hairline)),
              ),
              child: Row(
                children: [
                  Text(
                    'Export history',
                    style: sans(16, w: FontWeight.w600, color: t.ink),
                  ),
                  const Spacer(),
                  Text('CSV', style: mono(13, color: t.faint)),
                ],
              ),
            ),
          ),
          Tappable(
            onTap: () => _notAvailable(context, 'No saved clips yet.'),
            child: Container(
              constraints: const BoxConstraints(minHeight: 56),
              padding: const EdgeInsets.symmetric(horizontal: 20),
              child: Row(
                children: [
                  Text(
                    'Export audio clips',
                    style: sans(16, w: FontWeight.w600, color: t.ink),
                  ),
                  const Spacer(),
                  Text('WAV', style: mono(13, color: t.faint)),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Future<void> _exportHistory(BuildContext context) async {
    final csv = context.read<HistoryController>().exportCsv();
    try {
      await Share.share(csv, subject: 'Nutq history');
    } catch (_) {
      await Clipboard.setData(ClipboardData(text: csv));
      if (context.mounted) {
        _notAvailable(context, 'History CSV copied to clipboard.');
      }
    }
  }

  void _notAvailable(BuildContext context, String message) {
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
