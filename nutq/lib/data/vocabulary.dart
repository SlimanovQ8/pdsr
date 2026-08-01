import 'dart:ui';

/// The closed 185-word vocabulary in 9 semantic categories.
///
/// Word lists are the *actual* training vocabulary of the pdsr dataset
/// (extracted from `audios/<session>/<category>/<word>_NN.wav`), so the word
/// board matches what the fine-tuned model can recognize.
class WordCategory {
  const WordCategory({
    required this.id,
    required this.name,
    required this.color,
    required this.words,
  });

  final String id;
  final String name;
  final Color color;
  final List<String> words;

  int get count => words.length;
}

const List<WordCategory> kCategories = [
  WordCategory(
    id: 'basic_needs',
    name: 'Basic needs',
    color: Color(0xFF5B8FB9),
    words: [
      'again',
      'bathroom',
      'bed',
      'chair',
      'cold',
      'doctor',
      'done',
      'food',
      'help',
      'home',
      'hot',
      'hungry',
      'medicine',
      'more',
      'no',
      'nurse',
      'okay',
      'outside',
      'pain',
      'phone',
      'please',
      'sleep',
      'sorry',
      'stop',
      'thanks',
      'thirsty',
      'tired',
      'wait',
      'water',
      'yes',
    ],
  ),
  WordCategory(
    id: 'actions_or_verbs',
    name: 'Actions',
    color: Color(0xFF6FA083),
    words: [
      'bring',
      'call',
      'close',
      'come',
      'drink',
      'eat',
      'find',
      'finish',
      'give',
      'go',
      'listen',
      'move',
      'open',
      'play',
      'pull',
      'push',
      'put',
      'read',
      'run',
      'send',
      'show',
      'sit',
      'stand',
      'start',
      'take',
      'tell',
      'turn',
      'walk',
      'watch',
      'write',
    ],
  ),
  WordCategory(
    id: 'descriptors',
    name: 'Descriptors',
    color: Color(0xFFC29A3B),
    words: [
      'bad',
      'big',
      'clean',
      'dark',
      'dirty',
      'easy',
      'empty',
      'fast',
      'full',
      'good',
      'hard',
      'high',
      'light',
      'loud',
      'low',
      'new',
      'old',
      'quiet',
      'slow',
      'small',
    ],
  ),
  WordCategory(
    id: 'directions_and_locations',
    name: 'Directions & places',
    color: Color(0xFFB9705B),
    words: [
      'back',
      'corner',
      'door',
      'down',
      'far',
      'floor',
      'front',
      'here',
      'inside',
      'kitchen',
      'left',
      'near',
      'right',
      'room',
      'side',
      'table',
      'there',
      'up',
      'wall',
      'window',
    ],
  ),
  WordCategory(
    id: 'greetings_and_social',
    name: 'Greetings & social',
    color: Color(0xFFB9855B),
    words: [
      'brother',
      'family',
      'father',
      'fine',
      'friend',
      'goodbye',
      'great',
      'happy',
      'hello',
      'love',
      'mine',
      'morning',
      'mother',
      'name',
      'night',
      'sad',
      'sister',
      'sure',
      'welcome',
      'yours',
    ],
  ),
  WordCategory(
    id: 'numbers',
    name: 'Numbers',
    color: Color(0xFF7D9A4E),
    words: [
      'eight',
      'fifty',
      'first',
      'five',
      'four',
      'hundred',
      'last',
      'nine',
      'one',
      'seven',
      'six',
      'ten',
      'three',
      'twenty',
      'two',
    ],
  ),
  WordCategory(
    id: 'questions_and_connectors',
    name: 'Questions & connectors',
    color: Color(0xFF6FA083),
    words: [
      'about',
      'and',
      'because',
      'but',
      'from',
      'how',
      'that',
      'this',
      'what',
      'when',
      'where',
      'which',
      'who',
      'why',
      'with',
    ],
  ),
  WordCategory(
    id: 'technology_and_devices',
    name: 'Technology',
    color: Color(0xFF5B8FB9),
    words: [
      'battery',
      'button',
      'camera',
      'charge',
      'computer',
      'delete',
      'email',
      'file',
      'internet',
      'keyboard',
      'message',
      'mouse',
      'music',
      'power',
      'print',
      'save',
      'screen',
      'search',
      'video',
      'volume',
    ],
  ),
  WordCategory(
    id: 'time',
    name: 'Time',
    color: Color(0xFF8B6FAE),
    words: [
      'always',
      'early',
      'hour',
      'late',
      'later',
      'minute',
      'month',
      'never',
      'now',
      'soon',
      'time',
      'today',
      'tomorrow',
      'week',
      'yesterday',
    ],
  ),
];

final List<String> kAllWords = [for (final c in kCategories) ...c.words];

final Map<String, WordCategory> _categoryByWord = {
  for (final c in kCategories)
    for (final w in c.words) w: c,
};

final Map<String, WordCategory> _categoryById = {
  for (final c in kCategories) c.id: c,
};

WordCategory? categoryOfWord(String word) =>
    _categoryByWord[word.toLowerCase()];

WordCategory? categoryById(String id) => _categoryById[id];

/// Display form: "water" -> "Water".
String displayWord(String word) =>
    word.isEmpty ? word : word[0].toUpperCase() + word.substring(1);

int _levenshtein(String a, String b) {
  if (a == b) return 0;
  final m = a.length, n = b.length;
  var prev = List<int>.generate(n + 1, (j) => j);
  var curr = List<int>.filled(n + 1, 0);
  for (var i = 1; i <= m; i++) {
    curr[0] = i;
    for (var j = 1; j <= n; j++) {
      final cost = a[i - 1] == b[j - 1] ? 0 : 1;
      curr[j] = [
        curr[j - 1] + 1,
        prev[j] + 1,
        prev[j - 1] + cost,
      ].reduce((x, y) => x < y ? x : y);
    }
    final tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

/// The [n] vocabulary words closest to [word] — used by the mock ASR for
/// "did you mean" alternatives and by the fix flow.
List<String> nearestWords(String word, int n) {
  final w = word.toLowerCase();
  final scored =
      <(String, int)>[
        for (final other in kAllWords)
          if (other != w)
            (
              other,
              _levenshtein(w, other) * 2 -
                  (other.isNotEmpty && w.isNotEmpty && other[0] == w[0]
                      ? 1
                      : 0),
            ),
      ]..sort((a, b) {
        final d = a.$2.compareTo(b.$2);
        return d != 0 ? d : a.$1.compareTo(b.$1);
      });
  return [for (final s in scored.take(n)) s.$1];
}
