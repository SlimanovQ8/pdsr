import 'dart:math';

import '../data/vocabulary.dart';

enum AsrOutcomeKind { strong, unsure, didntCatch }

class AsrResult {
  const AsrResult.strong(this.word)
    : kind = AsrOutcomeKind.strong,
      alternatives = const [];
  const AsrResult.unsure(this.word, this.alternatives)
    : kind = AsrOutcomeKind.unsure;
  const AsrResult.didntCatch()
    : kind = AsrOutcomeKind.didntCatch,
      word = null,
      alternatives = const [];

  final AsrOutcomeKind kind;
  final String? word;
  final List<String> alternatives; // model's next-best guesses (unsure only)
}

/// The dictation backend. The real implementation is the user's on-device
/// whisper-medium + AdaLoRA pipeline (see the pdsr repo); UI work runs against
/// [MockWhisperAsr]. Swap the instance passed to `DictationController` in
/// main.dart to integrate the real model.
abstract class AsrEngine {
  /// Called after the user taps stop; [audioLength] is how long the mic was
  /// open. Never called with a timeout — the mic waits forever.
  Future<AsrResult> transcribe({required Duration audioLength});
}

/// Fake engine with whisper-medium-like latency (~1.7 s median) and a
/// plausible outcome mix, so every UI state is reachable in the demo.
class MockWhisperAsr implements AsrEngine {
  MockWhisperAsr({Random? random}) : _rnd = random ?? Random();

  final Random _rnd;

  @override
  Future<AsrResult> transcribe({required Duration audioLength}) async {
    await Future<void>.delayed(
      Duration(milliseconds: 1400 + _rnd.nextInt(600)),
    );
    if (audioLength.inMilliseconds < 350) {
      // Too short to contain a word.
      return const AsrResult.didntCatch();
    }
    final word = kAllWords[_rnd.nextInt(kAllWords.length)];
    final roll = _rnd.nextDouble();
    if (roll < 0.72) return AsrResult.strong(word);
    if (roll < 0.90) return AsrResult.unsure(word, nearestWords(word, 3));
    return const AsrResult.didntCatch();
  }
}
