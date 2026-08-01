import 'package:flutter_tts/flutter_tts.dart';

class TtsVoice {
  const TtsVoice(this.name, this.locale);

  final String name;
  final String locale;
}

/// Thin wrapper over flutter_tts. Every call is guarded: on platforms or test
/// environments without a TTS engine the app must keep working silently.
class TtsService {
  TtsService() {
    _init();
  }

  final FlutterTts _tts = FlutterTts();

  Future<void> _init() async {
    try {
      await _tts.awaitSpeakCompletion(true);
      await _tts.setLanguage('en-US');
    } catch (_) {}
  }

  /// Speaks [text] at the user's rate (1.0 = normal). Applies voice/rate on
  /// every call so settings changes take effect immediately. Completes when
  /// speech finishes (or immediately if TTS is unavailable).
  Future<void> speak(
    String text, {
    required double rate,
    String? voiceName,
    String? voiceLocale,
  }) async {
    try {
      await _tts.stop();
      // flutter_tts treats ~0.5 as normal speed on mobile platforms.
      await _tts.setSpeechRate((0.5 * rate).clamp(0.1, 1.0));
      if (voiceName != null && voiceLocale != null) {
        await _tts.setVoice({'name': voiceName, 'locale': voiceLocale});
      }
      await _tts.speak(text);
    } catch (_) {}
  }

  Future<void> stop() async {
    try {
      await _tts.stop();
    } catch (_) {}
  }

  /// English voices available on this device, sorted by name.
  Future<List<TtsVoice>> voices() async {
    try {
      final raw = await _tts.getVoices;
      final list = <TtsVoice>[];
      for (final v in (raw as List)) {
        final m = (v as Map).cast<Object?, Object?>();
        final name = m['name']?.toString();
        final locale = m['locale']?.toString() ?? '';
        if (name == null) continue;
        if (!locale.toLowerCase().startsWith('en')) continue;
        list.add(TtsVoice(name, locale));
      }
      list.sort((a, b) => a.name.compareTo(b.name));
      return list;
    } catch (_) {
      return const [];
    }
  }
}
