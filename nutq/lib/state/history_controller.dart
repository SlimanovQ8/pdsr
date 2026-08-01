import 'dart:convert';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../data/models.dart';
import '../data/vocabulary.dart';

/// Dictation history: persistence, search, and weekly aggregates.
class HistoryController extends ChangeNotifier {
  HistoryController(this._prefs, {bool seedDemoData = false}) {
    _load();
    if (seedDemoData &&
        _entries.isEmpty &&
        !(_prefs.getBool(_seededKey) ?? false)) {
      _seedDemo();
    }
  }

  static const _storeKey = 'nutq.history';
  static const _seededKey = 'nutq.history.seeded';

  final SharedPreferences _prefs;
  final List<HistoryEntry> _entries = []; // newest first

  List<HistoryEntry> get entries => List.unmodifiable(_entries);

  void _load() {
    final raw = _prefs.getString(_storeKey);
    if (raw == null) return;
    try {
      final list = (jsonDecode(raw) as List)
          .map((e) => HistoryEntry.fromJson((e as Map).cast<String, Object?>()))
          .toList();
      _entries
        ..clear()
        ..addAll(list);
      _sort();
    } catch (_) {
      // Corrupt store: start clean rather than crash the app.
      _entries.clear();
    }
  }

  void _sort() => _entries.sort((a, b) => b.timestamp.compareTo(a.timestamp));

  Future<void> _persist() => _prefs.setString(
    _storeKey,
    jsonEncode([for (final e in _entries) e.toJson()]),
  );

  /// Log an accepted word. [correctedFrom] is the word the model heard first.
  void log(String word, {String? correctedFrom, DateTime? at}) {
    final w = word.toLowerCase();
    _entries.insert(
      0,
      HistoryEntry(
        word: w,
        categoryId: categoryOfWord(w)?.id ?? kCategories.first.id,
        timestamp: at ?? DateTime.now(),
        correctedFrom: correctedFrom?.toLowerCase(),
      ),
    );
    _sort();
    _persist();
    notifyListeners();
  }

  /// The "tap to fix" flow: the newest entry was logged as a strong match and
  /// the user then corrected it.
  void replaceNewest(String word, {required String correctedFrom}) {
    if (_entries.isEmpty) {
      log(word, correctedFrom: correctedFrom);
      return;
    }
    final w = word.toLowerCase();
    _entries[0] = HistoryEntry(
      word: w,
      categoryId: categoryOfWord(w)?.id ?? _entries[0].categoryId,
      timestamp: _entries[0].timestamp,
      correctedFrom: correctedFrom.toLowerCase(),
    );
    _persist();
    notifyListeners();
  }

  List<HistoryEntry> search(String query) {
    final q = query.trim().toLowerCase();
    if (q.isEmpty) return entries;
    return [
      for (final e in _entries)
        if (e.word.contains(q)) e,
    ];
  }

  // ---- weekly aggregates -------------------------------------------------

  static DateTime dayOf(DateTime t) => DateTime(t.year, t.month, t.day);

  static DateTime weekStartOf(DateTime t) =>
      dayOf(t).subtract(Duration(days: t.weekday - 1));

  WeekStats statsForWeek(DateTime weekStart) {
    final start = dayOf(weekStart);
    final end = start.add(const Duration(days: 7));
    final perDayWords = List<int>.filled(7, 0);
    final perDayCorrected = List<int>.filled(7, 0);
    final pairCounts = <String, int>{};
    var words = 0, corrected = 0;
    for (final e in _entries) {
      if (e.timestamp.isBefore(start) || !e.timestamp.isBefore(end)) continue;
      final day = e.timestamp.weekday - 1;
      words++;
      perDayWords[day]++;
      if (e.wasCorrected) {
        corrected++;
        perDayCorrected[day]++;
        final key = '${e.correctedFrom}>${e.word}';
        pairCounts[key] = (pairCounts[key] ?? 0) + 1;
      }
    }
    final pairs = [
      for (final kv in pairCounts.entries)
        CorrectionPair(
          kv.key.split('>').first,
          kv.key.split('>').last,
          kv.value,
        ),
    ]..sort((a, b) => b.count.compareTo(a.count));
    return WeekStats(
      weekStart: start,
      words: words,
      corrected: corrected,
      perDayWords: perDayWords,
      perDayCorrected: perDayCorrected,
      pairs: pairs,
    );
  }

  bool hasEntriesBefore(DateTime t) =>
      _entries.isNotEmpty && _entries.last.timestamp.isBefore(t);

  String exportCsv() {
    final b = StringBuffer('timestamp,word,category,corrected_from\n');
    for (final e in _entries.reversed) {
      b.writeln(
        '${e.timestamp.toIso8601String()},${e.word},${e.categoryId},${e.correctedFrom ?? ''}',
      );
    }
    return b.toString();
  }

  // ---- demo seed ---------------------------------------------------------

  /// Seeds ~2.5 weeks of plausible usage so History and the weekly report are
  /// populated on first launch (the ASR itself is mocked in this build).
  /// Remove the `seedDemoData: true` flag in main.dart when wiring the real
  /// pipeline.
  void _seedDemo() {
    final rnd = Random(7);
    final now = DateTime.now();
    final today = dayOf(now);
    final thisMonday = weekStartOf(now);
    final lastMonday = thisMonday.subtract(const Duration(days: 7));
    final priorMonday = thisMonday.subtract(const Duration(days: 14));

    void addAt(
      DateTime day,
      int hour,
      int minute,
      String word, {
      String? from,
    }) {
      final w = word.toLowerCase();
      _entries.add(
        HistoryEntry(
          word: w,
          categoryId: categoryOfWord(w)?.id ?? kCategories.first.id,
          timestamp: DateTime(
            day.year,
            day.month,
            day.day,
            hour,
            minute,
            rnd.nextInt(60),
          ),
          correctedFrom: from,
        ),
      );
    }

    List<String> pairPool(int total, List<(String, String, int)> fixed) {
      // Encoded as 'from>to'; fixed pairs first, misc near-miss pairs after.
      final pool = <String>[
        for (final (from, to, n) in fixed)
          for (var i = 0; i < n; i++) '$from>$to',
      ];
      while (pool.length < total) {
        final to = kAllWords[rnd.nextInt(kAllWords.length)];
        final from = nearestWords(to, 1).first;
        pool.add('$from>$to');
      }
      pool.shuffle(rnd);
      return pool;
    }

    void seedWeek(
      DateTime monday,
      List<int> perDayWords,
      List<int> perDayCorrected,
      List<String> pairs,
    ) {
      var p = 0;
      for (var d = 0; d < 7; d++) {
        final day = monday.add(Duration(days: d));
        if (!day.isBefore(today)) break;
        final corrected = perDayCorrected[d];
        for (var i = 0; i < perDayWords[d]; i++) {
          final hour = 9 + rnd.nextInt(12);
          final minute = rnd.nextInt(60);
          if (i < corrected) {
            final pair = pairs[p++ % pairs.length].split('>');
            addAt(day, hour, minute, pair[1], from: pair[0]);
          } else {
            addAt(day, hour, minute, kAllWords[rnd.nextInt(kAllWords.length)]);
          }
        }
      }
    }

    // Last week: 312 words (310 here + 2 fixed rows below), 28 corrected
    // -> 91% first-try, up 3% vs prior.
    seedWeek(
      lastMonday,
      [44, 46, 40, 50, 42, 45, 43],
      [4, 3, 6, 2, 4, 5, 4],
      pairPool(28, [
        ('chair', 'there', 7),
        ('nine', 'time', 5),
        ('cold', 'call', 4),
      ]),
    );
    // Prior week: 210 words, 25 corrected -> ~88% first-try.
    seedWeek(
      priorMonday,
      [30, 30, 28, 32, 30, 30, 30],
      [4, 3, 4, 3, 4, 3, 4],
      pairPool(25, [('chair', 'there', 3)]),
    );

    // Yesterday's rows from the mock (also count toward their week).
    final yesterday = today.subtract(const Duration(days: 1));
    addAt(yesterday, 18, 3, 'hello');
    addAt(yesterday, 17, 47, 'tired');
    // Today's rows from the mock.
    addAt(today, 13, 50, 'when');
    addAt(today, 13, 51, 'tomorrow');
    addAt(today, 13, 52, 'thanks');
    addAt(today, 14, 14, 'water');

    _sort();
    _prefs.setBool(_seededKey, true);
    _persist();
    notifyListeners();
  }
}
