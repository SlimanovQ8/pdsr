import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../data/models.dart';
import '../../data/vocabulary.dart';
import '../../services/tts.dart';
import '../../state/dictation_controller.dart';
import '../../state/history_controller.dart';
import '../../state/settings_controller.dart';
import '../../theme/tokens.dart';
import '../../theme/typography.dart';
import '../nutq_icons.dart';
import '../widgets.dart';

const _kMonths = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
];

String formatTime(DateTime t) {
  final h = t.hour % 12 == 0 ? 12 : t.hour % 12;
  final m = t.minute.toString().padLeft(2, '0');
  return '$h:$m ${t.hour < 12 ? 'am' : 'pm'}';
}

/// Every word you dictate is kept here, so you can say it again with one tap.
class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  String _query = '';

  void _speak(BuildContext context, String word) {
    final settings = context.read<SettingsController>();
    context.read<TtsService>().speak(
      displayWord(word),
      rate: settings.ttsRate,
      voiceName: settings.voiceName,
      voiceLocale: settings.voiceLocale,
    );
  }

  String _dayLabel(DateTime day) {
    final today = HistoryController.dayOf(DateTime.now());
    if (day == today) return 'TODAY';
    if (day == today.subtract(const Duration(days: 1))) return 'YESTERDAY';
    return '${day.day} ${_kMonths[day.month - 1]}'.toUpperCase();
  }

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final history = context.watch<HistoryController>();
    final entries = history.search(_query);

    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            const BackHeader(title: 'History'),
            Padding(
              padding: const EdgeInsets.fromLTRB(24, 16, 24, 4),
              child: Container(
                height: 52,
                padding: const EdgeInsets.symmetric(horizontal: 18),
                decoration: BoxDecoration(
                  color: t.raised,
                  borderRadius: t.br(16),
                  border: Border.all(color: t.border),
                ),
                child: Row(
                  children: [
                    NutqIconW(NutqIcon.search, size: 19, color: t.faint),
                    const SizedBox(width: 12),
                    Expanded(
                      child: TextField(
                        onChanged: (v) => setState(() => _query = v),
                        style: sans(16, color: t.ink),
                        cursorColor: t.accentText,
                        decoration: InputDecoration(
                          isCollapsed: true,
                          border: InputBorder.none,
                          hintText: 'Search words',
                          hintStyle: sans(16, color: t.faint),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            Expanded(
              child: history.entries.isEmpty
                  ? _empty(t)
                  : ListView(
                      padding: const EdgeInsets.fromLTRB(24, 8, 24, 24),
                      children: _buildRows(context, t, entries),
                    ),
            ),
          ],
        ),
      ),
    );
  }

  List<Widget> _buildRows(
    BuildContext context,
    NutqTokens t,
    List<HistoryEntry> entries,
  ) {
    final rows = <Widget>[];
    DateTime? currentDay;
    for (var i = 0; i < entries.length; i++) {
      final e = entries[i];
      final day = HistoryController.dayOf(e.timestamp);
      if (day != currentDay) {
        currentDay = day;
        rows.add(
          Padding(
            padding: EdgeInsets.fromLTRB(2, rows.isEmpty ? 12 : 18, 2, 6),
            child: Text(_dayLabel(day), style: overline(11, t.faint)),
          ),
        );
      }
      final isLastOfDay =
          i + 1 >= entries.length ||
          HistoryController.dayOf(entries[i + 1].timestamp) != day;
      rows.add(_row(context, t, e, isLastOfDay));
    }
    return rows;
  }

  Widget _row(BuildContext context, NutqTokens t, HistoryEntry e, bool last) {
    final category = categoryById(e.categoryId);
    return Tappable(
      onTap: () {
        // Reopen the word in the result state for copy/send.
        context.read<DictationController>().presentWord(e.word);
        Navigator.of(context).pop();
      },
      child: Container(
        constraints: const BoxConstraints(minHeight: 62),
        decoration: BoxDecoration(
          border: last ? null : Border(bottom: BorderSide(color: t.hairline)),
        ),
        child: Row(
          children: [
            CategorySquare(category?.color ?? t.faint2, size: 10),
            const SizedBox(width: 14),
            Expanded(
              child: Text(
                displayWord(e.word),
                style: sans(19, w: FontWeight.w600, color: t.ink),
              ),
            ),
            Text(formatTime(e.timestamp), style: mono(12, color: t.faint2)),
            const SizedBox(width: 14),
            Tappable(
              onTap: () => _speak(context, e.word),
              child: Container(
                width: 44,
                height: 44,
                decoration: BoxDecoration(
                  color: t.accentWash10,
                  borderRadius: t.br(14),
                ),
                alignment: Alignment.center,
                child: NutqIconW(
                  NutqIcon.speaker,
                  size: 18,
                  color: t.accentText,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _empty(NutqTokens t) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 44),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          NutqIconW(NutqIcon.clock, size: 44, color: t.ghost, strokeWidth: 1.8),
          const SizedBox(height: 16),
          Text(
            'Nothing here yet.',
            style: sans(22, w: FontWeight.w600, color: t.ink3),
          ),
          const SizedBox(height: 16),
          Text(
            'Every word you dictate is kept here, so you can say it again '
            'with one tap.',
            textAlign: TextAlign.center,
            style: sans(15.5, color: t.faint, height: 1.6),
          ),
        ],
      ),
    );
  }
}
