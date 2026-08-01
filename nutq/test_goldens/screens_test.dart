// Golden renders of every screen state at the design frame size (390x844),
// using the real bundled IBM Plex fonts. Not part of the default test run:
//
//   flutter test test_goldens --update-goldens   # regenerate
//   flutter test test_goldens                    # compare
//
// The PNGs in test_goldens/goldens/ are the Flutter-rendered counterparts of
// design_handoff_nutq/screenshots/ and are used to eyeball pixel fidelity.
//
// ignore_for_file: invalid_use_of_visible_for_testing_member
import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:nutq/data/vocabulary.dart';
import 'package:nutq/main.dart';
import 'package:nutq/services/asr.dart';
import 'package:nutq/services/tts.dart';
import 'package:nutq/state/dictation_controller.dart';
import 'package:nutq/state/history_controller.dart';
import 'package:nutq/state/settings_controller.dart';
import 'package:nutq/ui/screens/history_screen.dart';
import 'package:nutq/ui/screens/model_screen.dart';
import 'package:nutq/ui/screens/report_screen.dart';
import 'package:nutq/ui/screens/settings_screen.dart';
import 'package:nutq/ui/screens/wordboard_screen.dart';
import 'package:shared_preferences/shared_preferences.dart';

class ScriptedAsr implements AsrEngine {
  ScriptedAsr(this.result);

  final AsrResult? result; // null = never completes (stays transcribing)

  @override
  Future<AsrResult> transcribe({required Duration audioLength}) =>
      result == null ? Completer<AsrResult>().future : Future.value(result);
}

Future<void> loadFonts() async {
  Future<void> load(String family, List<String> assets) async {
    final loader = FontLoader(family);
    for (final a in assets) {
      loader.addFont(rootBundle.load(a));
    }
    await loader.load();
  }

  await load('IBM Plex Sans', [
    'assets/fonts/IBMPlexSans-Regular.ttf',
    'assets/fonts/IBMPlexSans-Medium.ttf',
    'assets/fonts/IBMPlexSans-SemiBold.ttf',
    'assets/fonts/IBMPlexSans-Bold.ttf',
  ]);
  await load('IBM Plex Mono', [
    'assets/fonts/IBMPlexMono-Regular.ttf',
    'assets/fonts/IBMPlexMono-Medium.ttf',
    'assets/fonts/IBMPlexMono-SemiBold.ttf',
  ]);
}

void main() {
  setUpAll(loadFonts);

  Future<
    ({
      NutqApp app,
      DictationController dictation,
      HistoryController history,
      SettingsController settings,
    })
  >
  buildApp(
    WidgetTester tester, {
    AsrResult? asr = const AsrResult.strong('water'),
    bool onboarded = true,
    bool seed = true,
  }) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    SharedPreferences.setMockInitialValues({
      if (onboarded) 'nutq.onboardingDone': true,
    });
    final prefs = await SharedPreferences.getInstance();
    final settings = SettingsController(prefs);
    final history = HistoryController(prefs, seedDemoData: seed);
    final dictation = DictationController(
      asr: ScriptedAsr(asr),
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

  Future<void> snap(WidgetTester tester, String name) async {
    await expectLater(
      find.byType(MaterialApp),
      matchesGoldenFile('goldens/$name.png'),
    );
  }

  // State changes fade through an AnimatedSwitcher (180ms): one pump starts
  // the fade, one finishes it, one drops the outgoing child.
  Future<void> settle(WidgetTester tester) async {
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 250));
    await tester.pump();
  }

  testWidgets('02 onboarding welcome', (tester) async {
    final h = await buildApp(tester, onboarded: false, seed: false);
    await tester.pumpWidget(h.app);
    await tester.pump();
    await snap(tester, '02-onboarding-welcome');
  });

  testWidgets('05 dictation idle', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(h.app);
    await tester.pump();
    await snap(tester, '05-dictation-idle');
  });

  testWidgets('06 dictation listening', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(h.app);
    h.dictation.startListening();
    await settle(tester);
    await tester.pump(const Duration(milliseconds: 400));
    await snap(tester, '06-dictation-listening');
    h.dictation.dispose(); // cancel the elapsed ticker
  });

  testWidgets('07 dictation transcribing', (tester) async {
    final h = await buildApp(tester, asr: null);
    await tester.pumpWidget(h.app);
    h.dictation.startListening();
    await settle(tester);
    unawaited(h.dictation.stopListening());
    await settle(tester);
    await tester.pump(const Duration(milliseconds: 450));
    await snap(tester, '07-dictation-transcribing');
  });

  testWidgets('08 dictation result strong', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(h.app);
    h.dictation.presentWord('water');
    await settle(tester);
    await snap(tester, '08-dictation-result-strong');
  });

  testWidgets('09 dictation result unsure', (tester) async {
    final h = await buildApp(
      tester,
      asr: const AsrResult.unsure('chair', ['there', 'where', 'share']),
    );
    await tester.pumpWidget(h.app);
    h.dictation.startListening();
    await settle(tester);
    unawaited(h.dictation.stopListening());
    await settle(tester);
    await settle(tester);
    await snap(tester, '09-dictation-result-unsure');
  });

  testWidgets('10 dictation didnt catch', (tester) async {
    final h = await buildApp(tester, asr: const AsrResult.didntCatch());
    await tester.pumpWidget(h.app);
    h.dictation.startListening();
    await settle(tester);
    unawaited(h.dictation.stopListening());
    await settle(tester);
    await settle(tester);
    await snap(tester, '10-dictation-didnt-catch');
  });

  testWidgets('11 dictation sent undo', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(h.app);
    h.dictation.presentWord('water');
    await settle(tester);
    h.dictation.markSent();
    await settle(tester);
    await tester.pump(const Duration(milliseconds: 900)); // countdown at 5
    await snap(tester, '11-dictation-sent-undo');
    h.dictation.dispose(); // cancel the undo ticker
  });

  testWidgets('12 history list', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(h.app);
    await tester.pumpWidget(_page(h, const HistoryScreen()));
    await tester.pump();
    await snap(tester, '12-history-list');
  });

  testWidgets('13 history empty', (tester) async {
    final h = await buildApp(tester, seed: false);
    await tester.pumpWidget(_page(h, const HistoryScreen()));
    await tester.pump();
    await snap(tester, '13-history-empty');
  });

  testWidgets('14 wordboard categories', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(_page(h, const WordboardScreen()));
    await tester.pump();
    await snap(tester, '14-wordboard-categories');
  });

  testWidgets('15 wordboard basic needs', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(
      _page(h, CategoryScreen(category: kCategories.first)),
    );
    await tester.pump();
    await snap(tester, '15-wordboard-basic-needs');
  });

  testWidgets('16 settings', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(_page(h, const SettingsScreen()));
    await tester.pump();
    await snap(tester, '16-settings');
  });

  testWidgets('17 model card', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(_page(h, const ModelScreen()));
    await tester.pump();
    await snap(tester, '17-model-card');
  });

  testWidgets('18 weekly report', (tester) async {
    final h = await buildApp(tester);
    await tester.pumpWidget(_page(h, const ReportScreen()));
    await tester.pump();
    // The mock shows the last *complete* week; navigate back one week.
    await tester.tap(find.byKey(const Key('prevWeek')));
    await settle(tester);
    await snap(tester, '18-weekly-report');
  });

  testWidgets('19 dark listening', (tester) async {
    final h = await buildApp(tester);
    tester.platformDispatcher.platformBrightnessTestValue = Brightness.dark;
    addTearDown(tester.platformDispatcher.clearPlatformBrightnessTestValue);
    await tester.pumpWidget(h.app);
    h.dictation.startListening();
    await settle(tester);
    await tester.pump(const Duration(milliseconds: 400));
    await snap(tester, '19-dark-listening');
    h.dictation.dispose(); // cancel the elapsed ticker
  });

  testWidgets('20 dark result', (tester) async {
    final h = await buildApp(tester);
    tester.platformDispatcher.platformBrightnessTestValue = Brightness.dark;
    addTearDown(tester.platformDispatcher.clearPlatformBrightnessTestValue);
    await tester.pumpWidget(h.app);
    h.dictation.presentWord('tomorrow');
    await settle(tester);
    await snap(tester, '20-dark-result');
  });
}

Widget _page(
  ({
    NutqApp app,
    DictationController dictation,
    HistoryController history,
    SettingsController settings,
  })
  h,
  Widget screen,
) {
  return NutqApp(
    settings: h.settings,
    history: h.history,
    dictation: h.dictation,
    tts: TtsService(),
    home: screen,
  );
}
