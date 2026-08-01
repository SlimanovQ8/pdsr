import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../theme/tokens.dart';
import '../theme/typography.dart';
import 'nutq_icons.dart';

/// 150-200 ms fades only; no decorative motion.
Route<T> nutqRoute<T>(Widget page) => PageRouteBuilder<T>(
  transitionDuration: const Duration(milliseconds: 180),
  reverseTransitionDuration: const Duration(milliseconds: 160),
  pageBuilder: (_, __, ___) => page,
  transitionsBuilder: (_, animation, __, child) =>
      FadeTransition(opacity: animation, child: child),
);

/// Tap target with a subtle pressed fade. No ripples, no long-press anywhere.
class Tappable extends StatefulWidget {
  const Tappable({super.key, required this.onTap, required this.child});

  final VoidCallback? onTap;
  final Widget child;

  @override
  State<Tappable> createState() => _TappableState();
}

class _TappableState extends State<Tappable> {
  bool _pressed = false;

  @override
  Widget build(BuildContext context) {
    return MouseRegion(
      cursor: widget.onTap == null
          ? MouseCursor.defer
          : SystemMouseCursors.click,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTapDown: widget.onTap == null
            ? null
            : (_) => setState(() => _pressed = true),
        onTapCancel: () => setState(() => _pressed = false),
        onTapUp: (_) => setState(() => _pressed = false),
        onTap: widget.onTap,
        child: AnimatedOpacity(
          duration: const Duration(milliseconds: 120),
          opacity: _pressed ? 0.72 : 1,
          child: widget.child,
        ),
      ),
    );
  }
}

/// Mono uppercase overline label (settings sections, HEARD, etc.).
class SectionLabel extends StatelessWidget {
  const SectionLabel(
    this.text, {
    super.key,
    this.size = 11,
    this.color,
    this.em = 0.12,
  });

  final String text;
  final double size;
  final Color? color;
  final double em;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Text(
      text.toUpperCase(),
      style: overline(size, color ?? t.faint, em: em),
    );
  }
}

/// 44px raised icon button used in headers.
class HeaderIconButton extends StatelessWidget {
  const HeaderIconButton({
    super.key,
    required this.icon,
    required this.onTap,
    this.size = 44,
    this.iconSize = 20,
  });

  final NutqIcon icon;
  final VoidCallback onTap;
  final double size;
  final double iconSize;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Tappable(
      onTap: onTap,
      child: Container(
        width: size,
        height: size,
        decoration: BoxDecoration(
          color: t.raised,
          borderRadius: t.br(size >= 44 ? 14 : 12),
        ),
        alignment: Alignment.center,
        child: NutqIconW(
          icon,
          size: iconSize,
          color: t.ink3,
          knockout: t.raised,
        ),
      ),
    );
  }
}

/// Back button + title header for sub-screens.
class BackHeader extends StatelessWidget {
  const BackHeader({
    super.key,
    required this.title,
    this.beforeTitle,
    this.afterTitle,
  });

  final String title;
  final Widget? beforeTitle;
  final Widget? afterTitle;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(24, 10, 24, 0),
      child: Row(
        children: [
          HeaderIconButton(
            icon: NutqIcon.chevronLeft,
            onTap: () => Navigator.of(context).maybePop(),
          ),
          const SizedBox(width: 14),
          if (beforeTitle != null) ...[beforeTitle!, const SizedBox(width: 10)],
          Flexible(
            child: Text(
              title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: sans(24, w: FontWeight.w700, color: t.ink, em: -0.01),
            ),
          ),
          if (afterTitle != null) ...[const SizedBox(width: 10), afterTitle!],
        ],
      ),
    );
  }
}

/// Full-width primary (accent) button.
class PrimaryButton extends StatelessWidget {
  const PrimaryButton({
    super.key,
    required this.label,
    required this.onTap,
    this.height = 64,
    this.icon,
    this.fontSize = 18,
  });

  final String label;
  final VoidCallback onTap;
  final double height;
  final Widget? icon;
  final double fontSize;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Tappable(
      onTap: onTap,
      child: Container(
        height: height,
        decoration: BoxDecoration(
          color: t.primaryBtnBg,
          borderRadius: t.br(20),
        ),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            if (icon != null) ...[icon!, const SizedBox(width: 12)],
            Text(
              label,
              style: sans(fontSize, w: FontWeight.w600, color: t.primaryBtnFg),
            ),
          ],
        ),
      ),
    );
  }
}

/// Raised secondary button (raised bg + 1px border).
class RaisedButtonN extends StatelessWidget {
  const RaisedButtonN({
    super.key,
    required this.label,
    required this.onTap,
    this.height = 64,
    this.icon,
    this.fontSize = 17,
    this.radius = 18,
  });

  final String label;
  final VoidCallback onTap;
  final double height;
  final NutqIcon? icon;
  final double fontSize;
  final double radius;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Tappable(
      onTap: onTap,
      child: Container(
        height: height,
        decoration: BoxDecoration(
          color: t.raised,
          borderRadius: t.br(radius),
          border: Border.all(color: t.border),
        ),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            if (icon != null) ...[
              NutqIconW(icon!, size: fontSize > 16 ? 20 : 18, color: t.ink3),
              const SizedBox(width: 10),
            ],
            Text(
              label,
              style: sans(fontSize, w: FontWeight.w600, color: t.ink2),
            ),
          ],
        ),
      ),
    );
  }
}

/// Status pill: Listening (live) / Transcribing (accent).
class StatusPill extends StatelessWidget {
  const StatusPill({
    super.key,
    required this.dotColor,
    required this.text,
    required this.textColor,
    required this.background,
    this.trailing,
  });

  final Color dotColor;
  final String text;
  final Color textColor;
  final Color background;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 9),
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(999),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 9,
            height: 9,
            decoration: BoxDecoration(color: dotColor, shape: BoxShape.circle),
          ),
          const SizedBox(width: 9),
          Text(
            text,
            style: sans(14.5, w: FontWeight.w600, color: textColor),
          ),
          if (trailing != null) ...[const SizedBox(width: 9), trailing!],
        ],
      ),
    );
  }
}

enum MicMode { primary, live, disabled }

/// The 108px mic button. Single tap toggles; the soft pulse ring runs while
/// live. No press-and-hold anywhere.
class MicButton extends StatefulWidget {
  const MicButton({
    super.key,
    required this.mode,
    required this.onTap,
    this.size = 108,
  });

  final MicMode mode;
  final VoidCallback? onTap;
  final double size;

  @override
  State<MicButton> createState() => _MicButtonState();
}

class _MicButtonState extends State<MicButton>
    with SingleTickerProviderStateMixin {
  late final AnimationController _pulse;

  @override
  void initState() {
    super.initState();
    _pulse = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1600),
    );
    if (widget.mode == MicMode.live) _pulse.repeat();
  }

  @override
  void didUpdateWidget(MicButton old) {
    super.didUpdateWidget(old);
    if (widget.mode == MicMode.live && !_pulse.isAnimating) {
      _pulse.repeat();
    } else if (widget.mode != MicMode.live && _pulse.isAnimating) {
      _pulse.stop();
      _pulse.value = 0;
    }
  }

  @override
  void dispose() {
    _pulse.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final size = widget.size;
    final Color bg;
    switch (widget.mode) {
      case MicMode.primary:
        bg = t.primaryBtnBg;
      case MicMode.live:
        bg = t.live;
      case MicMode.disabled:
        bg = t.micDisabled;
    }
    final button = Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: bg,
        shape: BoxShape.circle,
        boxShadow: widget.mode == MicMode.primary
            ? [
                BoxShadow(
                  color: t.micShadow,
                  offset: const Offset(0, 12),
                  blurRadius: 28,
                  spreadRadius: -10,
                ),
              ]
            : null,
      ),
      alignment: Alignment.center,
      child: switch (widget.mode) {
        MicMode.primary => NutqIconW(
          NutqIcon.mic,
          size: size * 42 / 108,
          color: t.primaryBtnFg,
        ),
        MicMode.live => Container(
          width: 32,
          height: 32,
          decoration: BoxDecoration(
            color: t.bg,
            borderRadius: BorderRadius.circular(9),
          ),
        ),
        MicMode.disabled => Opacity(
          opacity: 0.9,
          child: NutqIconW(NutqIcon.mic, size: size * 42 / 108, color: t.faint),
        ),
      },
    );

    final core = widget.mode == MicMode.disabled
        ? Opacity(opacity: 0.7, child: button)
        : Tappable(onTap: widget.onTap, child: button);

    if (widget.mode != MicMode.live) return core;
    return AnimatedBuilder(
      animation: _pulse,
      builder: (_, child) => CustomPaint(
        painter: _PulsePainter(color: t.live, t: _pulse.value),
        child: child,
      ),
      child: core,
    );
  }
}

class _PulsePainter extends CustomPainter {
  _PulsePainter({required this.color, required this.t});

  final Color color;
  final double t;

  @override
  void paint(Canvas canvas, Size size) {
    // CSS: box-shadow spread 0 -> 22px at 60% keyframe, alpha 0.35 -> 0.
    final k = (t / 0.6).clamp(0.0, 1.0);
    final eased = Curves.easeOut.transform(k);
    if (eased >= 1) return;
    final paint = Paint()..color = color.withValues(alpha: 0.35 * (1 - eased));
    canvas.drawCircle(
      size.center(Offset.zero),
      size.width / 2 + 22 * eased,
      paint,
    );
  }

  @override
  bool shouldRepaint(_PulsePainter old) => old.t != t || old.color != color;
}

/// 64px circular outline mic ("next word" on the result screen).
class OutlineMicButton extends StatelessWidget {
  const OutlineMicButton({super.key, required this.onTap});

  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Tappable(
      onTap: onTap,
      child: Container(
        width: 64,
        height: 64,
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          border: Border.all(color: t.accentText, width: 2),
        ),
        alignment: Alignment.center,
        child: NutqIconW(NutqIcon.mic, size: 26, color: t.accentText),
      ),
    );
  }
}

/// The 9-bar live waveform. Bars scaleY 0.25 -> 1.0, 0.9s ease-in-out,
/// staggered 0.15s.
class Waveform extends StatefulWidget {
  const Waveform({super.key, required this.color, this.height = 96});

  final Color color;
  final double height;

  @override
  State<Waveform> createState() => _WaveformState();
}

class _WaveformState extends State<Waveform>
    with SingleTickerProviderStateMixin {
  static const List<double> _heights = [34, 58, 80, 52, 88, 46, 64, 38, 56];

  late final AnimationController _c;

  @override
  void initState() {
    super.initState();
    _c = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 900),
    )..repeat();
  }

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: widget.height,
      width: 9 * 7 + 8 * 7, // 9 bars, 7px wide, 7px gaps
      child: AnimatedBuilder(
        animation: _c,
        builder: (_, __) => CustomPaint(
          painter: _WaveformPainter(
            color: widget.color,
            t: _c.value,
            heights: _heights,
          ),
        ),
      ),
    );
  }
}

class _WaveformPainter extends CustomPainter {
  _WaveformPainter({
    required this.color,
    required this.t,
    required this.heights,
  });

  final Color color;
  final double t;
  final List<double> heights;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()..color = color;
    final midY = size.height / 2;
    for (var i = 0; i < heights.length; i++) {
      // CSS negative animation-delay: -(0.10 + 0.15 * i)s of a 0.9s loop.
      final phase = (t + (0.10 + 0.15 * i) / 0.9) % 1.0;
      final half = phase < 0.5 ? phase * 2 : 2 - phase * 2;
      final scale = 0.25 + 0.75 * Curves.easeInOut.transform(half);
      final h = heights[i] * scale;
      final x = i * 14.0;
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(x, midY - h / 2, 7, h),
          const Radius.circular(4),
        ),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_WaveformPainter old) => old.t != t || old.color != color;
}

/// Small static gray waveform glyph on the "didn't catch" state.
class StaticWaveGlyph extends StatelessWidget {
  const StaticWaveGlyph({super.key});

  static const List<double> _heights = [18, 30, 22, 34, 20];

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return SizedBox(
      height: 56,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          for (var i = 0; i < _heights.length; i++) ...[
            if (i > 0) const SizedBox(width: 6),
            Container(
              width: 7,
              height: _heights[i],
              decoration: BoxDecoration(
                color: t.waveGhost,
                borderRadius: BorderRadius.circular(4),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

/// Shimmering placeholder while transcribing (230x72, 1.2s linear sweep).
class ShimmerBlock extends StatefulWidget {
  const ShimmerBlock({super.key, this.width = 230, this.height = 72});

  final double width;
  final double height;

  @override
  State<ShimmerBlock> createState() => _ShimmerBlockState();
}

class _ShimmerBlockState extends State<ShimmerBlock>
    with SingleTickerProviderStateMixin {
  late final AnimationController _c;

  @override
  void initState() {
    super.initState();
    _c = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1200),
    )..repeat();
  }

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return ClipRRect(
      borderRadius: t.br(18),
      child: SizedBox(
        width: widget.width,
        height: widget.height,
        child: AnimatedBuilder(
          animation: _c,
          builder: (_, __) {
            final dx = (widget.width + 200) * (2 * _c.value - 1) * 1.2;
            return Stack(
              children: [
                Positioned.fill(child: ColoredBox(color: t.shimmerBase)),
                Positioned(
                  left: dx,
                  top: 0,
                  bottom: 0,
                  width: 200,
                  child: DecoratedBox(
                    decoration: BoxDecoration(
                      gradient: LinearGradient(
                        colors: [t.shimmerBase, t.shimmerHi, t.shimmerBase],
                      ),
                    ),
                  ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}

/// Three confidence dots, filled by model certainty. Amber, never red —
/// uncertainty is information, not failure.
class ConfidenceDots extends StatelessWidget {
  const ConfidenceDots({super.key, required this.strong});

  final bool strong;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final colors = strong
        ? [t.accentText, t.accentText, t.accentText]
        : [t.amber, t.amberEmptyDot, t.amberEmptyDot];
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        for (var i = 0; i < 3; i++) ...[
          if (i > 0) const SizedBox(width: 4),
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(color: colors[i], shape: BoxShape.circle),
          ),
        ],
      ],
    );
  }
}

/// The transcribed word, rendered with exact baseline control so the unsure
/// state's dotted amber underline sits 10px under the baseline like the mock.
/// Scales down (never wraps) if the word would overflow.
class WordDisplay extends StatelessWidget {
  const WordDisplay({
    super.key,
    required this.text,
    required this.fontSize,
    required this.color,
    this.underline = false,
  });

  final String text;
  final double fontSize;
  final Color color;
  final bool underline;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    final style = sans(
      fontSize,
      w: FontWeight.w600,
      color: color,
      em: -0.02,
      height: 1.0,
    );
    return LayoutBuilder(
      builder: (context, constraints) {
        final tp = TextPainter(
          text: TextSpan(text: text, style: style),
          textDirection: TextDirection.ltr,
        )..layout();
        final maxW = constraints.maxWidth.isFinite
            ? constraints.maxWidth
            : double.infinity;
        final scale = tp.width > maxW ? maxW / tp.width : 1.0;
        final extra = underline ? 14.0 : 0.0;
        return Semantics(
          label: text,
          readOnly: true,
          child: CustomPaint(
            size: Size(tp.width * scale, (tp.height + extra) * scale),
            painter: _WordPainter(tp, scale, underline ? t.amber : null),
          ),
        );
      },
    );
  }
}

class _WordPainter extends CustomPainter {
  _WordPainter(this.tp, this.scale, this.underlineColor);

  final TextPainter tp;
  final double scale;
  final Color? underlineColor;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.scale(scale);
    tp.paint(canvas, Offset.zero);
    if (underlineColor != null) {
      final baseline = tp.computeDistanceToActualBaseline(
        TextBaseline.alphabetic,
      );
      // CSS: dotted, thickness 3px, underline-offset 10px.
      final y = baseline + 10 + 1.5;
      final paint = Paint()..color = underlineColor!;
      for (var x = 1.5; x <= tp.width - 1.5; x += 6) {
        canvas.drawCircle(Offset(x, y), 1.5, paint);
      }
    }
  }

  @override
  bool shouldRepaint(_WordPainter old) =>
      old.tp.text != tp.text ||
      old.scale != scale ||
      old.underlineColor != underlineColor;
}

/// Link-style text with a real underline gap ("Not right? Tap to fix").
class LinkText extends StatelessWidget {
  const LinkText(this.text, {super.key, required this.onTap});

  final String text;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Tappable(
      onTap: onTap,
      child: Container(
        height: 44,
        alignment: Alignment.center,
        child: IntrinsicWidth(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                text,
                style: sans(15.5, w: FontWeight.w500, color: t.accentText),
              ),
              Container(
                height: 1,
                margin: const EdgeInsets.only(top: 3),
                color: t.accentText,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The undo toast: dark bar with a visible per-second countdown ring.
class UndoToast extends StatelessWidget {
  const UndoToast({
    super.key,
    required this.message,
    required this.secondsLeft,
    required this.totalSeconds,
    required this.onUndo,
  });

  final String message;
  final int secondsLeft;
  final int totalSeconds;
  final VoidCallback onUndo;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Container(
      height: 64,
      padding: const EdgeInsets.only(left: 22, right: 12),
      decoration: BoxDecoration(
        color: t.darkCard,
        borderRadius: t.br(20),
        boxShadow: const [
          BoxShadow(
            color: Color(0x801C1B18),
            offset: Offset(0, 12),
            blurRadius: 24,
            spreadRadius: -12,
          ),
        ],
      ),
      child: Row(
        children: [
          Expanded(
            child: Text(
              message,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: sans(16, color: t.darkCardText),
            ),
          ),
          Tappable(
            onTap: onUndo,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
              decoration: BoxDecoration(
                color: const Color(0x1AFFFFFF),
                borderRadius: t.br(14),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    'Undo',
                    style: sans(16, w: FontWeight.w600, color: t.darkCardText),
                  ),
                  const SizedBox(width: 10),
                  SizedBox(
                    width: 26,
                    height: 26,
                    child: CustomPaint(
                      painter: _CountdownRingPainter(
                        fraction: totalSeconds == 0
                            ? 0
                            : secondsLeft / totalSeconds,
                        ringColor: t.mint,
                      ),
                      child: Center(
                        child: Text(
                          '$secondsLeft',
                          style: mono(12, color: t.mintDim),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _CountdownRingPainter extends CustomPainter {
  _CountdownRingPainter({required this.fraction, required this.ringColor});

  final double fraction;
  final Color ringColor;

  @override
  void paint(Canvas canvas, Size size) {
    final center = size.center(Offset.zero);
    final radius = size.width / 2 - 1;
    final track = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2
      ..color = ringColor.withValues(alpha: 0.25);
    canvas.drawCircle(center, radius, track);
    final arc = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2
      ..strokeCap = StrokeCap.round
      ..color = ringColor;
    canvas.drawArc(
      Rect.fromCircle(center: center, radius: radius),
      -math.pi / 2,
      2 * math.pi * fraction,
      false,
      arc,
    );
  }

  @override
  bool shouldRepaint(_CountdownRingPainter old) =>
      old.fraction != fraction || old.ringColor != ringColor;
}

/// Custom slider: 8px track, accent fill, 32px knob, >=52px touch height.
class NutqSlider extends StatelessWidget {
  const NutqSlider({
    super.key,
    required this.value,
    required this.onChanged,
    this.height = 52,
  });

  /// 0..1
  final double value;
  final ValueChanged<double> onChanged;
  final double height;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth;
        void update(Offset local) =>
            onChanged((local.dx / width).clamp(0.0, 1.0));
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapDown: (d) => update(d.localPosition),
          onHorizontalDragUpdate: (d) => update(d.localPosition),
          child: SizedBox(
            height: height,
            child: Stack(
              alignment: Alignment.centerLeft,
              children: [
                Container(
                  height: 8,
                  decoration: BoxDecoration(
                    color: t.hairline,
                    borderRadius: BorderRadius.circular(4),
                  ),
                ),
                FractionallySizedBox(
                  widthFactor: value.clamp(0.0, 1.0),
                  child: Container(
                    height: 8,
                    decoration: BoxDecoration(
                      color: t.accentText,
                      borderRadius: BorderRadius.circular(4),
                    ),
                  ),
                ),
                Positioned(
                  left: (width - 32) * value.clamp(0.0, 1.0),
                  child: Container(
                    width: 32,
                    height: 32,
                    decoration: BoxDecoration(
                      color: t.card,
                      shape: BoxShape.circle,
                      border: Border.all(color: t.accentText, width: 2.5),
                      boxShadow: const [
                        BoxShadow(
                          color: Color(0x261C1B18),
                          offset: Offset(0, 2),
                          blurRadius: 8,
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

/// White card container used across settings/report.
class CardBox extends StatelessWidget {
  const CardBox({
    super.key,
    required this.child,
    this.padding = EdgeInsets.zero,
    this.radius = 20,
  });

  final Widget child;
  final EdgeInsetsGeometry padding;
  final double radius;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: t.card,
        borderRadius: t.br(radius),
        border: Border.all(color: t.border),
      ),
      child: child,
    );
  }
}

/// Small category color square (10-12px, radius 3-4).
class CategorySquare extends StatelessWidget {
  const CategorySquare(this.color, {super.key, this.size = 12});

  final Color color;
  final double size;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: color,
        borderRadius: BorderRadius.circular(size <= 10 ? 3 : 4),
      ),
    );
  }
}

/// Transient dark confirmation pill ("Water" copied).
class MiniToast extends StatelessWidget {
  const MiniToast(this.text, {super.key});

  final String text;

  @override
  Widget build(BuildContext context) {
    final t = NutqTokens.of(context);
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 22, vertical: 13),
      decoration: BoxDecoration(
        color: t.darkCard,
        borderRadius: t.br(16),
        boxShadow: const [
          BoxShadow(
            color: Color(0x661C1B18),
            offset: Offset(0, 10),
            blurRadius: 22,
            spreadRadius: -10,
          ),
        ],
      ),
      child: Text(text, style: sans(15, color: t.darkCardText)),
    );
  }
}
