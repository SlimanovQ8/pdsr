import 'package:flutter/foundation.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../theme/tokens.dart';

/// User settings. Word size is settable 64 / 84 / 104 px.
const List<double> kWordSizes = [64, 84, 104];

class SettingsController extends ChangeNotifier {
  SettingsController(this._prefs) {
    _load();
  }

  final SharedPreferences _prefs;

  double _wordSize = 84;
  NutqPaletteId _palette = NutqPaletteId.paper;
  CornerStyle _corners = CornerStyle.soft;
  double _ttsRate = 0.9;
  String? _voiceName;
  String? _voiceLocale;
  bool _onboardingDone = false;

  double get wordSize => _wordSize;
  NutqPaletteId get palette => _palette;
  CornerStyle get corners => _corners;
  double get ttsRate => _ttsRate;
  String? get voiceName => _voiceName;
  String? get voiceLocale => _voiceLocale;
  bool get onboardingDone => _onboardingDone;

  String get voiceLabel => _voiceName ?? 'System default';

  void _load() {
    _wordSize = _prefs.getDouble('nutq.wordSize') ?? 84;
    _palette =
        NutqPaletteId.values.asNameMap()[_prefs.getString('nutq.palette')] ??
        NutqPaletteId.paper;
    _corners =
        CornerStyle.values.asNameMap()[_prefs.getString('nutq.corners')] ??
        CornerStyle.soft;
    _ttsRate = _prefs.getDouble('nutq.ttsRate') ?? 0.9;
    _voiceName = _prefs.getString('nutq.voiceName');
    _voiceLocale = _prefs.getString('nutq.voiceLocale');
    _onboardingDone = _prefs.getBool('nutq.onboardingDone') ?? false;
  }

  set wordSize(double v) {
    if (_wordSize == v) return;
    _wordSize = v;
    _prefs.setDouble('nutq.wordSize', v);
    notifyListeners();
  }

  set palette(NutqPaletteId v) {
    if (_palette == v) return;
    _palette = v;
    _prefs.setString('nutq.palette', v.name);
    notifyListeners();
  }

  set corners(CornerStyle v) {
    if (_corners == v) return;
    _corners = v;
    _prefs.setString('nutq.corners', v.name);
    notifyListeners();
  }

  set ttsRate(double v) {
    if (_ttsRate == v) return;
    _ttsRate = v;
    _prefs.setDouble('nutq.ttsRate', v);
    notifyListeners();
  }

  void setVoice(String? name, String? locale) {
    _voiceName = name;
    _voiceLocale = locale;
    if (name == null) {
      _prefs.remove('nutq.voiceName');
      _prefs.remove('nutq.voiceLocale');
    } else {
      _prefs.setString('nutq.voiceName', name);
      if (locale != null) _prefs.setString('nutq.voiceLocale', locale);
    }
    notifyListeners();
  }

  void completeOnboarding() {
    if (_onboardingDone) return;
    _onboardingDone = true;
    _prefs.setBool('nutq.onboardingDone', true);
    notifyListeners();
  }
}
