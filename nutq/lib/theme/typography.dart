import 'package:flutter/widgets.dart';

const kSansFamily = 'IBM Plex Sans';
const kMonoFamily = 'IBM Plex Mono';

/// IBM Plex Sans — UI voice.
/// [em] is CSS-style letter-spacing in em units (e.g. -0.02).
TextStyle sans(
  double size, {
  FontWeight w = FontWeight.w400,
  Color? color,
  double? em,
  double? height,
}) {
  return TextStyle(
    fontFamily: kSansFamily,
    fontSize: size,
    fontWeight: w,
    color: color,
    letterSpacing: em != null ? size * em : null,
    height: height,
    leadingDistribution: TextLeadingDistribution.even,
  );
}

/// IBM Plex Mono — reserved for machine facts: timestamps, model specs,
/// overlines, counters.
TextStyle mono(
  double size, {
  FontWeight w = FontWeight.w400,
  Color? color,
  double? em,
  double? height,
}) {
  return TextStyle(
    fontFamily: kMonoFamily,
    fontSize: size,
    fontWeight: w,
    color: color,
    letterSpacing: em != null ? size * em : null,
    height: height,
    leadingDistribution: TextLeadingDistribution.even,
  );
}

/// Mono uppercase overline (caller passes uppercased text).
TextStyle overline(double size, Color color, {double em = 0.12}) =>
    mono(size, color: color, em: em);
