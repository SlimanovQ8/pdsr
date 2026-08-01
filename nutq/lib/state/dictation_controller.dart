import 'dart:async';

import 'package:flutter/foundation.dart';

import '../data/vocabulary.dart';
import '../services/asr.dart';
import 'history_controller.dart';

/// The dictation screen state machine:
/// idle -> listening -> transcribing -> resultStrong | resultUnsure |
/// didntCatch, plus a transient sent state with an undo countdown.
enum DictationState {
  idle,
  listening,
  transcribing,
  resultStrong,
  resultUnsure,
  didntCatch,
  sent,
}

const int kUndoSeconds = 6;

class DictationController extends ChangeNotifier {
  DictationController({
    required AsrEngine asr,
    required HistoryController history,
  }) : _asr = asr,
       _history = history;

  final AsrEngine _asr;
  final HistoryController _history;

  DictationState _state = DictationState.idle;
  String? _word;
  List<String> _alternatives = const [];
  bool _currentLogged = false;

  DateTime? _listenStart;
  Timer? _elapsedTicker;

  int _undoSecondsLeft = 0;
  Timer? _undoTicker;
  String? _sentWord;

  DictationState get state => _state;
  String? get word => _word;
  List<String> get alternatives => _alternatives;
  int get undoSecondsLeft => _undoSecondsLeft;
  String? get sentWord => _sentWord;

  Duration get elapsed => _listenStart == null
      ? Duration.zero
      : DateTime.now().difference(_listenStart!);

  /// Single tap starts the mic. While listening there is NO timeout — only a
  /// tap stops it.
  void startListening() {
    _cancelUndo();
    _elapsedTicker?.cancel();
    _listenStart = DateTime.now();
    _word = null;
    _alternatives = const [];
    _state = DictationState.listening;
    _elapsedTicker = Timer.periodic(
      const Duration(seconds: 1),
      (_) => notifyListeners(),
    );
    notifyListeners();
  }

  Future<void> stopListening() async {
    if (_state != DictationState.listening) return;
    _elapsedTicker?.cancel();
    _elapsedTicker = null;
    final audioLength = elapsed;
    _listenStart = null;
    _state = DictationState.transcribing;
    notifyListeners();

    final result = await _asr.transcribe(audioLength: audioLength);
    if (_state != DictationState.transcribing) return; // user moved on

    switch (result.kind) {
      case AsrOutcomeKind.strong:
        _word = result.word;
        _alternatives = const [];
        _history.log(_word!);
        _currentLogged = true;
        _state = DictationState.resultStrong;
      case AsrOutcomeKind.unsure:
        _word = result.word;
        _alternatives = result.alternatives;
        _currentLogged = false;
        _state = DictationState.resultUnsure;
      case AsrOutcomeKind.didntCatch:
        _word = null;
        _alternatives = const [];
        _state = DictationState.didntCatch;
    }
    notifyListeners();
  }

  /// "Keep "X"" on the unsure result.
  void acceptUnsure() {
    if (_word == null) return;
    if (!_currentLogged) {
      _history.log(_word!);
      _currentLogged = true;
    }
    _state = DictationState.resultStrong;
    notifyListeners();
  }

  /// One-tap fix: an alternative chip replaces the word. The (wrong -> right)
  /// pair is logged as training data for the next fine-tune.
  void chooseAlternative(String alternative) {
    final from = _word;
    if (from == null) return;
    if (_currentLogged) {
      _history.replaceNewest(alternative, correctedFrom: from);
    } else {
      _history.log(alternative, correctedFrom: from);
      _currentLogged = true;
    }
    _word = alternative;
    _alternatives = const [];
    _state = DictationState.resultStrong;
    notifyListeners();
  }

  /// "Not right? Tap to fix" on a strong result: reuse the unsure layout with
  /// the model's nearest alternatives.
  void startFix() {
    if (_word == null) return;
    _alternatives = nearestWords(_word!, 3);
    _state = DictationState.resultUnsure;
    notifyListeners();
  }

  /// "None of these, say it again."
  void sayItAgain() => startListening();

  /// Reopen a history word in the result state (for speak/copy/send).
  void presentWord(String word) {
    _cancelUndo();
    _elapsedTicker?.cancel();
    _word = word.toLowerCase();
    _alternatives = const [];
    _currentLogged = true; // already in history
    _state = DictationState.resultStrong;
    notifyListeners();
  }

  /// Called by the screen after the platform share/Messages handoff.
  void markSent() {
    if (_word == null) return;
    _sentWord = _word;
    _state = DictationState.sent;
    _undoSecondsLeft = kUndoSeconds;
    _undoTicker?.cancel();
    _undoTicker = Timer.periodic(const Duration(seconds: 1), (t) {
      _undoSecondsLeft--;
      if (_undoSecondsLeft <= 0) {
        _undoSecondsLeft = 0;
        t.cancel();
      }
      notifyListeners();
    });
    notifyListeners();
  }

  /// Restores the pre-send state while the countdown is running.
  void undoSend() {
    if (_state != DictationState.sent) return;
    _cancelUndo();
    _word = _sentWord;
    _sentWord = null;
    _state = DictationState.resultStrong;
    notifyListeners();
  }

  void openDidntCatchBoard() {
    // Navigation handled by the screen; state stays didntCatch.
  }

  void _cancelUndo() {
    _undoTicker?.cancel();
    _undoTicker = null;
    _undoSecondsLeft = 0;
  }

  @override
  void dispose() {
    _elapsedTicker?.cancel();
    _undoTicker?.cancel();
    super.dispose();
  }
}
