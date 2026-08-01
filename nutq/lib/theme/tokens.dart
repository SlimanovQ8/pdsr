import 'package:flutter/material.dart';

/// The three user-selectable palettes ("Mood" in the design tweaks panel).
enum NutqPaletteId { paper, slate, clay }

/// Corner-radius style: soft = 1.0x radii, sharp = 0.22x radii.
enum CornerStyle { soft, sharp }

const double kSharpRoundFactor = 0.22;

/// A light-mode color ramp, straight from the design handoff.
class NutqPalette {
  const NutqPalette({
    required this.accent,
    required this.live,
    required this.liveBg,
    required this.liveInk,
    required this.liveInk2,
    required this.paper,
    required this.card,
    required this.raised,
    required this.border,
    required this.hairline,
    required this.ink,
    required this.ink2,
    required this.ink3,
    required this.muted,
    required this.faint,
    required this.faint2,
    required this.faint3,
    required this.micDisabled,
    required this.shimmerBase,
    required this.shimmerHi,
    required this.amberEmptyDot,
    required this.waveGhost,
    required this.ghost,
  });

  final Color accent;
  final Color live; // mic-is-live color, reserved exclusively for recording
  final Color liveBg;
  final Color liveInk;
  final Color liveInk2;
  final Color paper; // screen background
  final Color card;
  final Color raised; // secondary button background
  final Color border;
  final Color hairline;
  final Color ink;
  final Color ink2;
  final Color ink3;
  final Color muted;
  final Color faint;
  final Color faint2;
  final Color faint3;
  final Color micDisabled;
  final Color shimmerBase;
  final Color shimmerHi;
  final Color amberEmptyDot; // unfilled confidence dot in the unsure state
  final Color waveGhost; // static waveform glyph on "didn't catch"
  final Color ghost; // faint empty-state glyphs / dashed borders
}

const paperPalette = NutqPalette(
  accent: Color(0xFF1E6F5C),
  live: Color(0xFFC75B39),
  liveBg: Color(0xFFF6E4DC),
  liveInk: Color(0xFF9A4425),
  liveInk2: Color(0xFFB0623F),
  paper: Color(0xFFF7F5F0),
  card: Color(0xFFFFFFFF),
  raised: Color(0xFFEFEBE1),
  border: Color(0xFFE0DBCF),
  hairline: Color(0xFFECE8DD),
  ink: Color(0xFF1C1B18),
  ink2: Color(0xFF3C3930),
  ink3: Color(0xFF55524A),
  muted: Color(0xFF6B675E),
  faint: Color(0xFF8A8478),
  faint2: Color(0xFFA29B8B),
  faint3: Color(0xFFB7B1A2),
  micDisabled: Color(0xFFDAD5C8),
  shimmerBase: Color(0xFFECE8DE),
  shimmerHi: Color(0xFFF4F1E9),
  amberEmptyDot: Color(0xFFE4DBC4),
  waveGhost: Color(0xFFD6D0C2),
  ghost: Color(0xFFC9C3B4),
);

const slatePalette = NutqPalette(
  accent: Color(0xFF3E5C9A),
  live: Color(0xFFC0584D),
  liveBg: Color(0xFFF3E1DE),
  liveInk: Color(0xFF93392F),
  liveInk2: Color(0xFFA94B40),
  paper: Color(0xFFF1F3F6),
  card: Color(0xFFFFFFFF),
  raised: Color(0xFFE6EAEF),
  border: Color(0xFFD3D9E1),
  hairline: Color(0xFFE4E8ED),
  ink: Color(0xFF14171C),
  ink2: Color(0xFF333943),
  ink3: Color(0xFF4C545F),
  muted: Color(0xFF5E6772),
  faint: Color(0xFF7F8894),
  faint2: Color(0xFF98A0AB),
  faint3: Color(0xFFAEB5BF),
  micDisabled: Color(0xFFCBD2DB),
  shimmerBase: Color(0xFFE4E8ED),
  shimmerHi: Color(0xFFF0F3F6),
  amberEmptyDot: Color(0xFFDFDCCB),
  waveGhost: Color(0xFFCDD3DC),
  ghost: Color(0xFFC1C8D2),
);

const clayPalette = NutqPalette(
  accent: Color(0xFF8C4A2F),
  live: Color(0xFF3E7B8C),
  liveBg: Color(0xFFDEEBEF),
  liveInk: Color(0xFF2C5A67),
  liveInk2: Color(0xFF376E7D),
  paper: Color(0xFFF7F1E8),
  card: Color(0xFFFFFDF8),
  raised: Color(0xFFF0E6D6),
  border: Color(0xFFE3D4BC),
  hairline: Color(0xFFEDE4D2),
  ink: Color(0xFF241E14),
  ink2: Color(0xFF453A28),
  ink3: Color(0xFF5C503B),
  muted: Color(0xFF71644D),
  faint: Color(0xFF8F826A),
  faint2: Color(0xFFA79A81),
  faint3: Color(0xFFBBB09A),
  micDisabled: Color(0xFFDFD3BC),
  shimmerBase: Color(0xFFEDE4D2),
  shimmerHi: Color(0xFFF5EEE0),
  amberEmptyDot: Color(0xFFE6DCC2),
  waveGhost: Color(0xFFD8CCB4),
  ghost: Color(0xFFCDC1A9),
);

NutqPalette paletteFor(NutqPaletteId id) => switch (id) {
  NutqPaletteId.paper => paperPalette,
  NutqPaletteId.slate => slatePalette,
  NutqPaletteId.clay => clayPalette,
};

Color _mix(Color base, Color into, double t) => Color.lerp(base, into, t)!;

Color _lightenLive(Color live) {
  // #C75B39 -> ~#E08560, generalized so slate/clay live colors work too.
  final hsl = HSLColor.fromColor(live);
  return hsl
      .withLightness((hsl.lightness + 0.13).clamp(0.0, 1.0))
      .withSaturation((hsl.saturation + 0.11).clamp(0.0, 1.0))
      .toColor();
}

/// All resolved colors for the current brightness, exposed as a
/// [ThemeExtension] so every widget reads design tokens, not Material colors.
class NutqTokens extends ThemeExtension<NutqTokens> {
  const NutqTokens({
    required this.brightness,
    required this.round,
    required this.bg,
    required this.card,
    required this.raised,
    required this.border,
    required this.hairline,
    required this.ink,
    required this.ink2,
    required this.ink3,
    required this.muted,
    required this.faint,
    required this.faint2,
    required this.faint3,
    required this.accent,
    required this.accentText,
    required this.primaryBtnBg,
    required this.primaryBtnFg,
    required this.accentWash10,
    required this.accentWash12,
    required this.accentWash14,
    required this.live,
    required this.liveBg,
    required this.liveInk,
    required this.liveInk2,
    required this.transcribePillBg,
    required this.micDisabled,
    required this.micShadow,
    required this.shimmerBase,
    required this.shimmerHi,
    required this.amber,
    required this.amberEmptyDot,
    required this.waveGhost,
    required this.ghost,
    required this.darkCard,
    required this.darkCardText,
    required this.darkCardCaption,
    required this.mint,
    required this.mintDim,
  });

  final Brightness brightness;

  /// Corner factor: 1.0 (soft) or 0.22 (sharp). All radii multiply by this.
  final double round;

  final Color bg;
  final Color card;
  final Color raised;
  final Color border;
  final Color hairline;
  final Color ink;
  final Color ink2;
  final Color ink3;
  final Color muted;
  final Color faint;
  final Color faint2;
  final Color faint3;

  /// Raw brand accent (used for filled shapes in light mode).
  final Color accent;

  /// Accent for text/icons — lightened toward white in dark mode.
  final Color accentText;
  final Color primaryBtnBg;
  final Color primaryBtnFg;
  final Color accentWash10;
  final Color accentWash12;
  final Color accentWash14;

  final Color live;
  final Color liveBg;
  final Color liveInk;
  final Color liveInk2;
  final Color transcribePillBg;

  final Color micDisabled;
  final Color micShadow;
  final Color shimmerBase;
  final Color shimmerHi;

  final Color amber;
  final Color amberEmptyDot;
  final Color waveGhost;
  final Color ghost;

  /// The dark spec card (#26241F) keeps its color in both modes.
  final Color darkCard;
  final Color darkCardText;
  final Color darkCardCaption;
  final Color mint;
  final Color mintDim;

  bool get isDark => brightness == Brightness.dark;

  /// Radius scaled by the corner style.
  double r(double base) => base * round;

  BorderRadius br(double base) => BorderRadius.circular(base * round);

  static NutqTokens of(BuildContext context) =>
      Theme.of(context).extension<NutqTokens>()!;

  factory NutqTokens.light(NutqPalette p, double round) {
    const white = Color(0xFFFFFFFF);
    return NutqTokens(
      brightness: Brightness.light,
      round: round,
      bg: p.paper,
      card: p.card,
      raised: p.raised,
      border: p.border,
      hairline: p.hairline,
      ink: p.ink,
      ink2: p.ink2,
      ink3: p.ink3,
      muted: p.muted,
      faint: p.faint,
      faint2: p.faint2,
      faint3: p.faint3,
      accent: p.accent,
      accentText: p.accent,
      primaryBtnBg: p.accent,
      primaryBtnFg: p.paper,
      accentWash10: _mix(white, p.accent, 0.10),
      accentWash12: _mix(white, p.accent, 0.12),
      accentWash14: _mix(white, p.accent, 0.14),
      live: p.live,
      liveBg: p.liveBg,
      liveInk: p.liveInk,
      liveInk2: p.liveInk2,
      transcribePillBg: _mix(white, p.accent, 0.10),
      micDisabled: p.micDisabled,
      micShadow: p.accent.withValues(alpha: 0.60),
      shimmerBase: p.shimmerBase,
      shimmerHi: p.shimmerHi,
      amber: const Color(0xFFC29A3B),
      amberEmptyDot: p.amberEmptyDot,
      waveGhost: p.waveGhost,
      ghost: p.ghost,
      darkCard: const Color(0xFF26241F),
      darkCardText: const Color(0xFFF2EFE8),
      darkCardCaption: const Color(0xFFA9A392),
      mint: const Color(0xFF7BAF9E),
      mintDim: const Color(0xFFA9CDC0),
    );
  }

  /// Warm charcoal, never pure black — this app gets used in bed at 1am.
  factory NutqTokens.dark(NutqPalette p, double round) {
    const white = Color(0xFFFFFFFF);
    const bg = Color(0xFF16140F);
    final accentText = _mix(p.accent, white, 0.45); // accent 55% toward white
    final liveBright = _lightenLive(p.live);
    return NutqTokens(
      brightness: Brightness.dark,
      round: round,
      bg: bg,
      card: const Color(0xFF221F18),
      raised: const Color(0xFF221F18),
      border: const Color(0xFF333026),
      hairline: const Color(0xFF2B2820),
      ink: const Color(0xFFF2EFE8),
      ink2: const Color(0xFFD8D3C6),
      ink3: const Color(0xFFC6C0B0),
      muted: const Color(0xFF97917F),
      faint: const Color(0xFF7C766A),
      faint2: const Color(0xFF6B6557),
      faint3: const Color(0xFF55503F),
      accent: p.accent,
      accentText: accentText,
      primaryBtnBg: _mix(p.accent, white, 0.20),
      primaryBtnFg: bg,
      accentWash10: accentText.withValues(alpha: 0.12),
      accentWash12: accentText.withValues(alpha: 0.14),
      accentWash14: accentText.withValues(alpha: 0.16),
      live: p.live,
      liveBg: _mix(p.live, white, 0.20).withValues(alpha: 0.14),
      liveInk: liveBright,
      liveInk2: HSLColor.fromColor(p.live)
          .withLightness(
            (HSLColor.fromColor(p.live).lightness + 0.05).clamp(0.0, 1.0),
          )
          .toColor(),
      transcribePillBg: accentText.withValues(alpha: 0.14),
      micDisabled: const Color(0xFF2A261E),
      micShadow: _mix(p.accent, white, 0.20).withValues(alpha: 0.40),
      shimmerBase: const Color(0xFF221F18),
      shimmerHi: const Color(0xFF2D291F),
      amber: const Color(0xFFC29A3B),
      amberEmptyDot: const Color(0xFF3B3524),
      waveGhost: const Color(0xFF3A362B),
      ghost: const Color(0xFF4A4536),
      darkCard: const Color(0xFF26241F),
      darkCardText: const Color(0xFFF2EFE8),
      darkCardCaption: const Color(0xFFA9A392),
      mint: const Color(0xFF7BAF9E),
      mintDim: const Color(0xFFA9CDC0),
    );
  }

  /// Live waveform / listening color (brightened in dark mode).
  Color get waveformColor => isDark ? liveInk : live;

  @override
  NutqTokens copyWith() => this;

  @override
  NutqTokens lerp(ThemeExtension<NutqTokens>? other, double t) {
    // Palette/corner switches are settings actions: snap, no decorative motion.
    if (other is! NutqTokens) return this;
    return t < 0.5 ? this : other;
  }
}

ThemeData buildNutqTheme({
  required NutqPaletteId paletteId,
  required CornerStyle corners,
  required Brightness brightness,
}) {
  final palette = paletteFor(paletteId);
  final round = corners == CornerStyle.soft ? 1.0 : kSharpRoundFactor;
  final tokens = brightness == Brightness.light
      ? NutqTokens.light(palette, round)
      : NutqTokens.dark(palette, round);
  return ThemeData(
    useMaterial3: true,
    brightness: brightness,
    fontFamily: 'IBM Plex Sans',
    scaffoldBackgroundColor: tokens.bg,
    colorScheme: ColorScheme.fromSeed(
      seedColor: palette.accent,
      brightness: brightness,
    ),
    splashFactory: NoSplash.splashFactory,
    highlightColor: Colors.transparent,
    textSelectionTheme: TextSelectionThemeData(
      cursorColor: tokens.accentText,
      selectionColor: tokens.accentText.withValues(alpha: 0.25),
      selectionHandleColor: tokens.accentText,
    ),
    extensions: [tokens],
  );
}
