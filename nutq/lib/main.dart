import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'services/asr.dart';
import 'services/tts.dart';
import 'state/dictation_controller.dart';
import 'state/history_controller.dart';
import 'state/settings_controller.dart';
import 'theme/tokens.dart';
import 'ui/screens/dictation_screen.dart';
import 'ui/screens/onboarding_screen.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final prefs = await SharedPreferences.getInstance();
  final settings = SettingsController(prefs);
  // seedDemoData populates History and the weekly report on first launch so
  // every screen is reviewable; remove when wiring the real ASR pipeline.
  final history = HistoryController(prefs, seedDemoData: true);
  final dictation = DictationController(
    asr: MockWhisperAsr(), // swap for the real whisper-medium+AdaLoRA engine
    history: history,
  );
  runApp(
    NutqApp(
      settings: settings,
      history: history,
      dictation: dictation,
      tts: TtsService(),
    ),
  );
}

class NutqApp extends StatelessWidget {
  const NutqApp({
    super.key,
    required this.settings,
    required this.history,
    required this.dictation,
    required this.tts,
    this.home,
  });

  final SettingsController settings;
  final HistoryController history;
  final DictationController dictation;
  final TtsService tts;

  /// Overrides the start screen (used by the golden preview harness).
  final Widget? home;

  @override
  Widget build(BuildContext context) {
    return MultiProvider(
      providers: [
        ChangeNotifierProvider.value(value: settings),
        ChangeNotifierProvider.value(value: history),
        ChangeNotifierProvider.value(value: dictation),
        Provider.value(value: tts),
      ],
      child: Consumer<SettingsController>(
        builder: (context, settings, _) {
          return MaterialApp(
            title: 'Nutq',
            debugShowCheckedModeBanner: false,
            theme: buildNutqTheme(
              paletteId: settings.palette,
              corners: settings.corners,
              brightness: Brightness.light,
            ),
            darkTheme: buildNutqTheme(
              paletteId: settings.palette,
              corners: settings.corners,
              brightness: Brightness.dark,
            ),
            themeMode: ThemeMode.system,
            // The layout is a fixed hi-fi design; type size is controlled by
            // the app's own Word size setting instead of system scaling.
            builder: (context, child) => MediaQuery(
              data: MediaQuery.of(
                context,
              ).copyWith(textScaler: TextScaler.noScaling),
              child: child!,
            ),
            home:
                home ??
                (settings.onboardingDone
                    ? const DictationScreen()
                    : const OnboardingScreen()),
          );
        },
      ),
    );
  }
}
