import 'dart:math' as math;

import 'package:flutter/widgets.dart';

/// The app's 2px-stroke line icons, drawn to the exact geometry of the design
/// mock's inline SVGs (24x24 viewBox; strokes scale with size, like SVG).
enum NutqIcon {
  mic,
  speaker, // filled horn + stroked wave
  copy,
  send, // up arrow
  grid,
  clock,
  sliders,
  chevronLeft,
  chevronRight,
  check,
  search,
  download,
  arrowRight,
}

class NutqIconW extends StatelessWidget {
  const NutqIconW(
    this.icon, {
    super.key,
    required this.size,
    required this.color,
    this.strokeWidth = 2,
    this.knockout,
  });

  final NutqIcon icon;
  final double size;
  final Color color;

  /// Stroke width in 24-unit viewBox coordinates (scales with [size]).
  final double strokeWidth;

  /// Background color used to fill the slider knobs (mock fills them with the
  /// button background so the line appears interrupted).
  final Color? knockout;

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      size: Size.square(size),
      painter: _NutqIconPainter(icon, color, strokeWidth, knockout),
    );
  }
}

class _NutqIconPainter extends CustomPainter {
  _NutqIconPainter(this.icon, this.color, this.strokeWidth, this.knockout);

  final NutqIcon icon;
  final Color color;
  final double strokeWidth;
  final Color? knockout;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.scale(size.width / 24, size.height / 24);
    final stroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeWidth
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..color = color;
    final fill = Paint()
      ..style = PaintingStyle.fill
      ..color = color;

    void line(double x1, double y1, double x2, double y2) =>
        canvas.drawLine(Offset(x1, y1), Offset(x2, y2), stroke);
    void poly(List<Offset> pts) {
      final p = Path()..moveTo(pts.first.dx, pts.first.dy);
      for (final pt in pts.skip(1)) {
        p.lineTo(pt.dx, pt.dy);
      }
      canvas.drawPath(p, stroke);
    }

    void rrect(double x, double y, double w, double h, double r) =>
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromLTWH(x, y, w, h),
            Radius.circular(r),
          ),
          stroke,
        );

    switch (icon) {
      case NutqIcon.mic:
        rrect(9, 3, 6, 11, 3);
        final arc = Path()
          ..moveTo(5, 11)
          ..arcToPoint(
            const Offset(19, 11),
            radius: const Radius.circular(7),
            clockwise: false,
          );
        canvas.drawPath(arc, stroke);
        line(12, 18, 12, 21);
      case NutqIcon.speaker:
        final horn = Path()
          ..moveTo(4, 9.5)
          ..lineTo(4, 14.5)
          ..lineTo(7.6, 14.5)
          ..lineTo(13, 19)
          ..lineTo(13, 5)
          ..lineTo(7.6, 9.5)
          ..close();
        canvas.drawPath(horn, fill);
        canvas.drawPath(
          horn,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.6
            ..strokeJoin = StrokeJoin.round
            ..color = color,
        );
        final wave = Path()
          ..moveTo(16.2, 8.6)
          ..arcToPoint(
            const Offset(16.2, 15.4),
            radius: const Radius.circular(5),
          );
        canvas.drawPath(
          wave,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.6
            ..strokeCap = StrokeCap.round
            ..color = color,
        );
      case NutqIcon.copy:
        rrect(9, 9, 10, 12, 2.5);
        rrect(5, 3, 10, 12, 2.5);
      case NutqIcon.send:
        line(12, 19, 12, 6);
        poly(const [Offset(6, 12), Offset(12, 6), Offset(18, 12)]);
      case NutqIcon.grid:
        rrect(4, 4, 7, 7, 2);
        rrect(13, 4, 7, 7, 2);
        rrect(4, 13, 7, 7, 2);
        rrect(13, 13, 7, 7, 2);
      case NutqIcon.clock:
        canvas.drawCircle(const Offset(12, 12), 8, stroke);
        poly(const [Offset(12, 8), Offset(12, 12), Offset(15, 14)]);
      case NutqIcon.sliders:
        line(4, 8, 20, 8);
        line(4, 16, 20, 16);
        if (knockout != null) {
          final k = Paint()..color = knockout!;
          canvas.drawCircle(const Offset(9, 8), 2.6, k);
          canvas.drawCircle(const Offset(15, 16), 2.6, k);
        }
        canvas.drawCircle(const Offset(9, 8), 2.6, stroke);
        canvas.drawCircle(const Offset(15, 16), 2.6, stroke);
      case NutqIcon.chevronLeft:
        poly(const [Offset(14, 6), Offset(8, 12), Offset(14, 18)]);
      case NutqIcon.chevronRight:
        poly(const [Offset(10, 6), Offset(16, 12), Offset(10, 18)]);
      case NutqIcon.check:
        poly(const [Offset(5, 13), Offset(10, 18), Offset(19, 7)]);
      case NutqIcon.search:
        canvas.drawCircle(const Offset(11, 11), 6, stroke);
        line(15.6, 15.6, 20, 20);
      case NutqIcon.download:
        line(12, 3, 12, 15);
        poly(const [Offset(7, 10), Offset(12, 15), Offset(17, 10)]);
        line(5, 21, 19, 21);
      case NutqIcon.arrowRight:
        line(4, 12, 20, 12);
        poly(const [Offset(14, 6), Offset(20, 12), Offset(14, 18)]);
    }
  }

  @override
  bool shouldRepaint(_NutqIconPainter old) =>
      old.icon != icon ||
      old.color != color ||
      old.strokeWidth != strokeWidth ||
      old.knockout != knockout;
}

/// Rounded-rect dashed border (the "Record new training clips" button).
class DashedBorderPainter extends CustomPainter {
  DashedBorderPainter({
    required this.color,
    required this.radius,
    this.strokeWidth = 1.5,
    this.dash = 6,
    this.gap = 6,
  });

  final Color color;
  final double radius;
  final double strokeWidth;
  final double dash;
  final double gap;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeWidth
      ..color = color;
    final path = Path()
      ..addRRect(
        RRect.fromRectAndRadius(Offset.zero & size, Radius.circular(radius)),
      );
    for (final metric in path.computeMetrics()) {
      var distance = 0.0;
      while (distance < metric.length) {
        final next = math.min(distance + dash, metric.length);
        canvas.drawPath(metric.extractPath(distance, next), paint);
        distance = next + gap;
      }
    }
  }

  @override
  bool shouldRepaint(DashedBorderPainter old) =>
      old.color != color || old.radius != radius;
}
