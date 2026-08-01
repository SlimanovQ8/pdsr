import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';
import 'package:share_plus/share_plus.dart';

import '../../data/models.dart';
import '../../data/vocabulary.dart';
import '../../state/history_controller.dart';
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

const _kDayLetters = ['M', 'T', 'W', 'T', 'F', 'S', 'S'];

/// Weekly error analysis: what the model gets wrong, and why it matters —
/// corrections are the training data for the next fine-tune.
class ReportScreen extends StatefulWidget {
  const ReportScreen({super.key});

  @override
  State<ReportScreen> createState() => _ReportScreenState();
}

class _ReportScreenState extends State<ReportScreen> {
  int _weekOffset = 0; // 0 = current week

  DateTime get _weekStart => HistoryController.weekStartOf(
    DateTime.now(),
  ).subtract(Duration(days: 7 * _weekOffset));

  String _rangeLabel(DateTime start) {
    final end = start.add(const Duration(days: 6));
    final sm = _kMonths[start.month - 1];
    final em = _kMonths[end.month - 1];
    return start.month == end.month
        ? '${start.day} to ${end.day} $sm'
        : '${start.day} $sm to ${end.day} $em';
  }

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final history = context.watch<HistoryController>();
    final stats = history.statsForWeek(_weekStart);
    final prev = history.statsForWeek(
      _weekStart.subtract(const Duration(days: 7)),
    );
    final hasPrev = history.hasEntriesBefore(_weekStart);

    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            const BackHeader(title: 'This week'),
            Padding(
              padding: const EdgeInsets.fromLTRB(24, 6, 24, 0),
              child: Row(
                children: [
                  Text(
                    _rangeLabel(_weekStart),
                    style: mono(13, color: t.faint2),
                  ),
                  const Spacer(),
                  HeaderIconButton(
                    key: const Key('prevWeek'),
                    icon: NutqIcon.chevronLeft,
                    size: 36,
                    iconSize: 16,
                    onTap: hasPrev
                        ? () => setState(() => _weekOffset++)
                        : () {},
                  ),
                  const SizedBox(width: 6),
                  Opacity(
                    opacity: _weekOffset == 0 ? 0.4 : 1,
                    child: HeaderIconButton(
                      icon: NutqIcon.chevronRight,
                      size: 36,
                      iconSize: 16,
                      onTap: _weekOffset == 0
                          ? () {}
                          : () => setState(() => _weekOffset--),
                    ),
                  ),
                ],
              ),
            ),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(24, 16, 24, 24),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    _statCards(t, stats),
                    const SizedBox(height: 14),
                    _accuracyCard(t, stats, prev),
                    const SizedBox(height: 14),
                    _pairsCard(t, stats),
                    const SizedBox(height: 14),
                    RaisedButtonN(
                      label: 'Export report (CSV)',
                      height: 56,
                      fontSize: 16,
                      icon: NutqIcon.download,
                      onTap: () => _exportCsv(context, stats),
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

  Widget _statCards(NutqTokens t, WeekStats stats) {
    Widget card(String label, String value, {bool accent = false}) {
      return Expanded(
        child: Container(
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            color: t.card,
            borderRadius: t.br(18),
            border: Border.all(color: t.border),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(label, style: overline(10, t.faint, em: 0.10)),
              const SizedBox(height: 4),
              FittedBox(
                fit: BoxFit.scaleDown,
                child: Text(
                  value,
                  style: sans(
                    24,
                    w: FontWeight.w600,
                    color: accent ? t.accentText : t.ink,
                    em: -0.02,
                  ),
                ),
              ),
            ],
          ),
        ),
      );
    }

    final pct = stats.firstTryPct;
    return Row(
      children: [
        card('WORDS', '${stats.words}'),
        const SizedBox(width: 10),
        card('FIRST-TRY', pct == null ? '—' : '${pct.round()}%', accent: true),
        const SizedBox(width: 10),
        card('CORRECTED', '${stats.corrected}'),
      ],
    );
  }

  Widget _accuracyCard(NutqTokens t, WeekStats stats, WeekStats prev) {
    final pct = stats.firstTryPct;
    final prevPct = prev.firstTryPct;
    String? delta;
    var deltaUp = true;
    if (pct != null && prevPct != null) {
      final d = pct.round() - prevPct.round();
      deltaUp = d >= 0;
      delta = d >= 0 ? 'up $d% vs last week' : 'down ${-d}% vs last week';
    }

    // Scale bars to the week's min..max so small differences stay readable.
    final pcts = [for (var i = 0; i < 7; i++) stats.dayPct(i)];
    final present = pcts.whereType<double>().toList();
    double barHeight(double p) {
      if (present.isEmpty) return 0;
      final lo = present.reduce((a, b) => a < b ? a : b);
      final hi = present.reduce((a, b) => a > b ? a : b);
      if (hi - lo < 0.5) return 56;
      return 24 + (p - lo) / (hi - lo) * 38; // 24..62px
    }

    final lastDataIdx = pcts.lastIndexWhere((p) => p != null);

    return CardBox(
      padding: const EdgeInsets.fromLTRB(18, 16, 18, 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'First-try accuracy',
                style: sans(15, w: FontWeight.w600, color: t.ink),
              ),
              if (delta != null)
                Text(
                  delta,
                  style: mono(12, color: deltaUp ? t.accentText : t.muted),
                ),
            ],
          ),
          const SizedBox(height: 12),
          Row(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              for (var i = 0; i < 7; i++) ...[
                if (i > 0) const SizedBox(width: 8),
                Expanded(
                  child: Column(
                    children: [
                      Container(
                        height: pcts[i] == null ? 3 : barHeight(pcts[i]!),
                        decoration: BoxDecoration(
                          color: pcts[i] == null
                              ? t.hairline
                              : i == lastDataIdx
                              ? t.accentText
                              : i == lastDataIdx - 1
                              ? Color.lerp(t.hairline, t.accentText, 0.55)!
                              : t.hairline,
                          borderRadius: BorderRadius.circular(5),
                        ),
                      ),
                      const SizedBox(height: 5),
                      Text(_kDayLetters[i], style: mono(10, color: t.faint2)),
                    ],
                  ),
                ),
              ],
            ],
          ),
        ],
      ),
    );
  }

  Widget _pairsCard(NutqTokens t, WeekStats stats) {
    final pairs = stats.pairs.take(5).toList();
    return CardBox(
      padding: const EdgeInsets.fromLTRB(18, 16, 18, 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Most-corrected pairs',
            style: sans(15, w: FontWeight.w600, color: t.ink),
          ),
          const SizedBox(height: 12),
          if (pairs.isEmpty)
            Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Text(
                'No corrections this week.',
                style: sans(13.5, color: t.muted),
              ),
            )
          else
            for (final p in pairs)
              Container(
                constraints: const BoxConstraints(minHeight: 40),
                child: Row(
                  children: [
                    Text(
                      displayWord(p.from),
                      style: sans(16, w: FontWeight.w600, color: t.muted)
                          .copyWith(
                            decoration: TextDecoration.lineThrough,
                            decorationColor: t.faint2,
                          ),
                    ),
                    const SizedBox(width: 10),
                    NutqIconW(NutqIcon.arrowRight, size: 16, color: t.faint),
                    const SizedBox(width: 10),
                    Text(
                      displayWord(p.to),
                      style: sans(16, w: FontWeight.w600, color: t.ink),
                    ),
                    const Spacer(),
                    Text('${p.count}×', style: mono(12, color: t.faint2)),
                  ],
                ),
              ),
          const SizedBox(height: 12),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.only(top: 12),
            decoration: BoxDecoration(
              border: Border(top: BorderSide(color: t.hairline)),
            ),
            child: Text(
              'These pairs are queued for the next fine-tune. Corrections '
              'you make are the training data.',
              style: sans(13.5, color: t.muted, height: 1.55),
            ),
          ),
        ],
      ),
    );
  }

  Future<void> _exportCsv(BuildContext context, WeekStats stats) async {
    final b = StringBuffer('day,words,first_try,corrected\n');
    for (var i = 0; i < 7; i++) {
      final day = stats.weekStart.add(Duration(days: i));
      b.writeln(
        '${day.year}-${day.month.toString().padLeft(2, '0')}-'
        '${day.day.toString().padLeft(2, '0')},'
        '${stats.perDayWords[i]},'
        '${stats.perDayWords[i] - stats.perDayCorrected[i]},'
        '${stats.perDayCorrected[i]}',
      );
    }
    b.writeln();
    b.writeln('corrected_from,corrected_to,count');
    for (final p in stats.pairs) {
      b.writeln('${p.from},${p.to},${p.count}');
    }
    try {
      await Share.share(b.toString(), subject: 'Nutq weekly report');
    } catch (_) {
      await Clipboard.setData(ClipboardData(text: b.toString()));
      if (context.mounted) {
        final t = NutqTokens.of(context);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            behavior: SnackBarBehavior.floating,
            backgroundColor: t.darkCard,
            shape: RoundedRectangleBorder(borderRadius: t.br(16)),
            content: Text(
              'Report CSV copied to clipboard.',
              style: sans(15, color: t.darkCardText),
            ),
            duration: const Duration(milliseconds: 1800),
          ),
        );
      }
    }
  }
}
