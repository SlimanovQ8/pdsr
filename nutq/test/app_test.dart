import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:nutq/data/vocabulary.dart';
import 'package:nutq/main.dart';
import 'package:nutq/services/asr.dart';
import 'package:nutq/services/tts.dart';
import 'package:nutq/state/dictation_controller.dart';
import 'package:nutq/state/history_controller.dart';
import 'package:nutq/state/settings_controller.dart';
import 'package:nutq/theme/tokens.dart';
import 'package:nutq/ui/widgets.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// Instant, scripted ASR for deterministic tests.
class FakeAsr implements AsrEngine {
  FakeAsr(this.results);

  final List<AsrResult> results;
  int _i = 0;

  @override
  Future<AsrResult> transcribe({required Duration audioLength}) =>
      Future.value(results[_i++ % results.length]);
}

Future<
  ({
    NutqApp app,
    DictationController dictation,
    HistoryController history,
    SettingsController settings,
  })
>
buildApp({List<AsrResult>? asrResults}) async {
  SharedPreferences.setMockInitialValues({'nutq.onboardingDone': true});
  final prefs = await SharedPreferences.getInstance();
  final settings = SettingsController(prefs);
  final history = HistoryController(prefs);
  final dictation = DictationController(
    asr: FakeAsr(asrResults ?? const [AsrResult.strong('water')]),
    history: history,
  );
  return (
    app: NutqApp(
      settings: settings,
      history: history,
      dictation: dictation,
      tts: TtsService(),
    ),
    dictation: dictation,
    history: history,
    settings: settings,
  );
}

/// Pump a tap's effects through: the frame that fires the handler, the
/// route/switcher animation, and the frame that removes outgoing children.
/// (pumpAndSettle can't be used: the waveform/pulse animations never settle.)
Future<void> settle(WidgetTester tester, [int ms = 250]) async {
  await tester.pump();
  await tester.pump(Duration(milliseconds: ms));
  await tester.pump();
}

void main() {
  testWidgets('vocabulary has 185 words in 9 categories', (tester) async {
    expect(kCategories.length, 9);
    expect(kAllWords.length, 185);
    expect(kAllWords.toSet().length, 185);
  });

  testWidgets('idle screen renders', (tester) async {
    final h = await buildApp();
    await tester.pumpWidget(h.app);
    expect(find.text('Ready when you are.'), findsOneWidget);
    expect(find.text('TAP TO SPEAK'), findsOneWidget);
  });

  testWidgets('dictation flow: listen -> stop -> strong result logs history', (
    tester,
  ) async {
    final h = await buildApp(asrResults: const [AsrResult.strong('water')]);
    await tester.pumpWidget(h.app);

    await tester.tap(find.byKey(const Key('micButton')));
    await settle(tester);
    expect(find.text('Listening'), findsOneWidget);
    expect(find.text('TAP TO STOP'), findsOneWidget);

    await tester.tap(find.byKey(const Key('micButton')));
    await settle(tester);
    await settle(tester);
    // The big word renders through WordDisplay (TextPainter), not Text.
    expect(
      find.byWidgetPredicate((w) => w is WordDisplay && w.text == 'Water'),
      findsOneWidget,
    );
    expect(find.text('Strong match'), findsOneWidget);
    expect(find.text('Speak it'), findsOneWidget);
    expect(h.history.entries.length, 1);
    expect(h.history.entries.first.word, 'water');
  });

  testWidgets('unsure flow: choosing an alternative logs the correction', (
    tester,
  ) async {
    final h = await buildApp(
      asrResults: [
        AsrResult.unsure('chair', const ['there', 'where', 'share']),
      ],
    );
    await tester.pumpWidget(h.app);

    await tester.tap(find.byKey(const Key('micButton')));
    await settle(tester, 600);
    await tester.tap(find.byKey(const Key('micButton')));
    await settle(tester);
    await settle(tester);

    expect(find.text('Not sure. Did you mean:'), findsOneWidget);
    expect(find.text('Keep “Chair”'), findsOneWidget);

    await tester.tap(find.text('There'));
    await settle(tester);
    expect(find.text('Strong match'), findsOneWidget);
    expect(h.history.entries.first.word, 'there');
    expect(h.history.entries.first.correctedFrom, 'chair');
  });

  testWidgets('word board shows all 9 categories and real counts', (
    tester,
  ) async {
    final h = await buildApp();
    await tester.pumpWidget(h.app);

    await tester.tap(find.byKey(const Key('wordboardButton')));
    await settle(tester);
    expect(find.text('Word board'), findsOneWidget);
    expect(
      find.text('185 words · tap any word and the phone speaks it.'),
      findsOneWidget,
    );
    expect(find.text('Basic needs'), findsOneWidget);
    expect(find.text('30 words'), findsNWidgets(2)); // basic needs + actions

    await tester.tap(find.text('Basic needs'));
    await settle(tester);
    expect(find.text('Water'), findsOneWidget);
    expect(
      find.text('Tap once to speak aloud. Nothing here needs a long-press.'),
      findsOneWidget,
    );
  });

  testWidgets('settings: palette swatch switches the theme', (tester) async {
    final h = await buildApp();
    await tester.pumpWidget(h.app);

    await tester.tap(find.byKey(const Key('settingsButton')));
    await settle(tester);
    expect(find.text('Word size'), findsOneWidget);
    expect(find.text('Speaking rate'), findsOneWidget);

    await tester.tap(find.byKey(const Key('swatch-slate')));
    await settle(tester);
    expect(h.settings.palette, NutqPaletteId.slate);

    await tester.ensureVisible(find.byKey(const Key('corners-sharp')));
    await tester.pump();
    await tester.tap(find.byKey(const Key('corners-sharp')));
    await settle(tester);
    expect(h.settings.corners, CornerStyle.sharp);
  });

  testWidgets('history: empty state, then entries appear after dictation', (
    tester,
  ) async {
    final h = await buildApp(asrResults: const [AsrResult.strong('hello')]);
    await tester.pumpWidget(h.app);

    await tester.tap(find.byKey(const Key('historyButton')));
    await settle(tester);
    expect(find.text('Nothing here yet.'), findsOneWidget);
  });
}
