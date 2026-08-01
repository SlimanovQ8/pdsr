/// One dictated (or corrected) word.
class HistoryEntry {
  const HistoryEntry({
    required this.word,
    required this.categoryId,
    required this.timestamp,
    this.correctedFrom,
  });

  /// Canonical lowercase vocabulary word (the final, accepted word).
  final String word;
  final String categoryId;
  final DateTime timestamp;

  /// What the model heard first, when the user corrected it.
  final String? correctedFrom;

  bool get wasCorrected => correctedFrom != null;

  HistoryEntry copyWith({String? word, String? correctedFrom}) => HistoryEntry(
    word: word ?? this.word,
    categoryId: categoryId,
    timestamp: timestamp,
    correctedFrom: correctedFrom ?? this.correctedFrom,
  );

  Map<String, Object?> toJson() => {
    'w': word,
    'c': categoryId,
    't': timestamp.millisecondsSinceEpoch,
    if (correctedFrom != null) 'f': correctedFrom,
  };

  factory HistoryEntry.fromJson(Map<String, Object?> json) => HistoryEntry(
    word: json['w'] as String,
    categoryId: json['c'] as String,
    timestamp: DateTime.fromMillisecondsSinceEpoch(json['t'] as int),
    correctedFrom: json['f'] as String?,
  );
}

/// A (heard -> meant) correction pair with its weekly count.
class CorrectionPair {
  const CorrectionPair(this.from, this.to, this.count);

  final String from;
  final String to;
  final int count;
}

/// Aggregates for one calendar week (Monday-start).
class WeekStats {
  const WeekStats({
    required this.weekStart,
    required this.words,
    required this.corrected,
    required this.perDayWords,
    required this.perDayCorrected,
    required this.pairs,
  });

  final DateTime weekStart;
  final int words;
  final int corrected;
  final List<int> perDayWords; // 7, Monday..Sunday
  final List<int> perDayCorrected;
  final List<CorrectionPair> pairs; // sorted by count desc

  int get firstTry => words - corrected;

  /// First-try accuracy 0..100, or null when the week has no words.
  double? get firstTryPct => words == 0 ? null : firstTry / words * 100;

  double? dayPct(int i) => perDayWords[i] == 0
      ? null
      : (perDayWords[i] - perDayCorrected[i]) / perDayWords[i] * 100;
}
