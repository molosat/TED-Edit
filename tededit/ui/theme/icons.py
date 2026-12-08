"""Line icons for the Modern shell, drawn in code (§5): one stroke weight on a
24-unit grid, painted in the caller's token colour so both variants match.

Each entry is a function of a QPainterPath on the 24-unit grid; ``paint_icon``
scales it into the target rectangle and strokes it. Filled marks (dots) are
small closed sub-paths, stroked like the rest. Each stroked icon is kept as an
image per colour, size and sub-pixel position (_rendered_icons)."""

import math

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen

GRID = 24.
# Stroked icons kept (name, colour, size, sub-pixel position): the shells show a few
# dozen, so this bound is only reached after many theme or display-scale changes.
ICON_CACHE_LIMIT = 512
# A cached icon is placed to 1/64 device pixel, the raster engine's own coordinate step.
SUBPIXEL_STEPS = 64
_rendered_icons: dict[tuple[str, str, float, float, float, float, float], QImage] = {}


def _lines(path: QPainterPath, *points: tuple[float, float]) -> None:
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)


def _height(p: QPainterPath) -> None:        # two peaks
    _lines(p, (2, 19), (8.5, 8), (12.5, 14), (15.5, 10), (22, 19))
    _lines(p, (2, 19), (22, 19))


def _texture(p: QPainterPath) -> None:       # a paint brush over a stroke
    _lines(p, (18.5, 3.5), (20.5, 5.5), (11.5, 14.5), (9.5, 12.5), (18.5, 3.5))
    p.moveTo(9.5, 12.5)
    p.cubicTo(6, 13, 6.5, 17, 4, 19.5)
    p.cubicTo(8, 20, 11, 18.5, 11.5, 14.5)


def _passability(p: QPainterPath) -> None:   # a grid with one cell blocked
    p.addRoundedRect(QRectF(3, 3, 18, 18), 2, 2)
    _lines(p, (9, 3), (9, 21))
    _lines(p, (15, 3), (15, 21))
    _lines(p, (3, 9), (21, 9))
    _lines(p, (3, 15), (21, 15))
    _lines(p, (15.5, 15.5), (20.5, 20.5))
    _lines(p, (20.5, 15.5), (15.5, 20.5))


def _water(p: QPainterPath) -> None:         # three waves
    for y in (8, 13, 18):
        p.moveTo(3, y)
        p.cubicTo(5, y - 2.5, 7, y - 2.5, 9, y)
        p.cubicTo(11, y + 2.5, 13, y + 2.5, 15, y)
        p.cubicTo(17, y - 2.5, 19, y - 2.5, 21, y)


def _objects(p: QPainterPath) -> None:       # an isometric box
    _lines(p, (12, 2.5), (20.5, 7), (20.5, 17), (12, 21.5), (3.5, 17), (3.5, 7), (12, 2.5))
    _lines(p, (3.5, 7), (12, 11.5), (20.5, 7))
    _lines(p, (12, 11.5), (12, 21.5))


def _decals(p: QPainterPath) -> None:        # a sticker with a peeled corner
    _lines(p, (4, 4), (20, 4), (20, 14), (14, 20), (4, 20), (4, 4))
    _lines(p, (20, 14), (14, 14), (14, 20))


def _tracks(p: QPainterPath) -> None:        # two tread lines with cross ties
    p.moveTo(7, 2.5)
    p.cubicTo(4, 9, 10, 15, 6.5, 21.5)
    p.moveTo(17.5, 2.5)
    p.cubicTo(14.5, 9, 20.5, 15, 17, 21.5)
    for y in (6, 10, 14, 18):
        _lines(p, (7.5, y), (16.5, y))


def _zones(p: QPainterPath) -> None:         # a region outline with a centre
    _lines(p, (5, 4), (15, 3), (21, 9), (19, 19), (9, 21), (3, 14), (5, 4))
    p.addEllipse(QPointF(12, 12), 2, 2)


def _cinematics(p: QPainterPath) -> None:    # a film camera
    p.addRoundedRect(QRectF(2.5, 9, 13, 10), 1.5, 1.5)
    _lines(p, (15.5, 12), (21.5, 9), (21.5, 19), (15.5, 16))
    p.addEllipse(QPointF(6, 5.5), 2.5, 2.5)
    p.addEllipse(QPointF(12, 5.5), 2.5, 2.5)


def _animation(path: QPainterPath) -> None:    # a play triangle beside a bar
    _lines(path, (8, 4), (20, 12), (8, 20), (8, 4))
    _lines(path, (3, 4), (3, 20))


def _environment(p: QPainterPath) -> None:   # a sun
    p.addEllipse(QPointF(12, 12), 4, 4)
    for x0, y0, x1, y1 in ((12, 2.5, 12, 5), (12, 19, 12, 21.5), (2.5, 12, 5, 12), (19, 12, 21.5, 12),
                           (5.3, 5.3, 7, 7), (17, 17, 18.7, 18.7), (5.3, 18.7, 7, 17), (17, 7, 18.7, 5.3)):
        _lines(p, (x0, y0), (x1, y1))


def _measure(p: QPainterPath) -> None:       # a ruler
    _lines(p, (2.5, 15), (15, 2.5), (21.5, 9), (9, 21.5), (2.5, 15))
    for step in range(4):
        x, y = 6 + step*3, 11.5 - step*3
        length = 2.5 if step % 2 else 4
        _lines(p, (x, y), (x + length*.7, y + length*.7))


def _settings(p: QPainterPath) -> None:      # a gear
    p.addEllipse(QPointF(12, 12), 3, 3)
    points = []
    for index in range(16):
        angle = math.pi*2*index/16
        radius = 9.5 if index % 2 == 0 else 7
        # Square-ish teeth: two points per tooth edge.
        points.append((12 + radius*math.cos(angle - .14), 12 + radius*math.sin(angle - .14)))
        points.append((12 + radius*math.cos(angle + .14), 12 + radius*math.sin(angle + .14)))
    _lines(p, *points, points[0])


def _selection(p: QPainterPath) -> None:     # a pointer
    _lines(p, (5, 3), (5, 19), (9.5, 15), (12.5, 21.5), (15, 20.5), (12, 14), (18, 14), (5, 3))


def _outliner(p: QPainterPath) -> None:      # a tree list
    _lines(p, (4, 5), (8, 5))
    _lines(p, (6, 5), (6, 18), (10, 18))
    _lines(p, (6, 11.5), (10, 11.5))
    _lines(p, (11, 5), (20, 5))
    _lines(p, (13, 11.5), (20, 11.5))
    _lines(p, (13, 18), (20, 18))


def _layers(p: QPainterPath) -> None:        # stacked sheets
    _lines(p, (12, 3), (21, 8), (12, 13), (3, 8), (12, 3))
    _lines(p, (3, 12.5), (12, 17.5), (21, 12.5))
    _lines(p, (3, 17), (12, 22), (21, 17))


def _history(p: QPainterPath) -> None:       # a clock with a back arrow
    p.moveTo(4.5, 12)
    p.arcTo(QRectF(4.5, 4.5, 15, 15), 180, -330)
    _lines(p, (2.5, 9.5), (4.5, 12), (7, 10))
    _lines(p, (12, 8), (12, 12), (15, 14))


def _details(p: QPainterPath) -> None:       # sliders
    for y, knob in ((6, 15), (12, 8), (18, 13)):
        _lines(p, (3, y), (21, y))
        p.addEllipse(QPointF(knob, y), 2, 2)


def _gameplay(p: QPainterPath) -> None:      # a flag
    _lines(p, (5, 21.5), (5, 3))
    _lines(p, (5, 4), (19, 4), (15.5, 8.5), (19, 13), (5, 13))


def _check(p: QPainterPath) -> None:         # a tick in a circle
    p.addEllipse(QPointF(12, 12), 9, 9)
    _lines(p, (7.5, 12.5), (10.5, 15.5), (16.5, 9))


def _game_log(p: QPainterPath) -> None:      # a page of lines
    _lines(p, (5, 2.5), (15, 2.5), (19, 6.5), (19, 21.5), (5, 21.5), (5, 2.5))
    _lines(p, (15, 2.5), (15, 6.5), (19, 6.5))
    for y in (11, 14.5, 18):
        _lines(p, (8, y), (16, y))


def _console(p: QPainterPath) -> None:       # a prompt
    p.addRoundedRect(QRectF(2.5, 4, 19, 16), 2, 2)
    _lines(p, (6, 9), (9.5, 12), (6, 15))
    _lines(p, (11.5, 15.5), (17, 15.5))


def _chevron_up(p: QPainterPath) -> None:
    _lines(p, (7, 14.5), (12, 9.5), (17, 14.5))


def _chevron_down(p: QPainterPath) -> None:
    _lines(p, (7, 9.5), (12, 14.5), (17, 9.5))


ICONS = {"Height": _height, "Texture": _texture, "Passability": _passability, "Water": _water,
         "Objects": _objects, "Decals": _decals, "Tracks": _tracks, "AI Zones": _zones,
         "Cinematics": _cinematics, "Animation": _animation, "Environment": _environment, "Measure": _measure, "Settings": _settings,
         # The right panel's tabs.
         "Select": _selection, "Selection": _selection, "Outliner": _outliner, "Layers": _layers, "History": _history,
         "Tool Details": _details, "Gameplay": _gameplay, "Check": _check, "Game Log": _game_log,
         "Console": _console,
         # Small glyphs (steppers, drop arrows).
         "up": _chevron_up, "down": _chevron_down}


def icon_path(name: str) -> QPainterPath | None:
    """The icon's path on the 24-unit grid, or None for an unknown name."""
    build = ICONS.get(name)
    if build is None:
        return None
    path = QPainterPath()
    build(path)
    return path


def paint_icon(painter: QPainter, name: str, rect: QRect | QRectF, colour: str, width: float = 1.6) -> bool:
    """Stroke ``name`` into ``rect`` (a QRect/QRectF, kept square and centred)
    in ``colour``, ``width`` device-independent pixels wide; returns False for
    an unknown name. Each icon is stroked once per colour, size and sub-pixel
    position and then copied, so a repaint (every interface swap repaints the
    rail and the tabs) does not stroke antialiased paths again."""
    if name not in ICONS:
        return False
    rect = QRectF(rect)
    side = min(rect.width(), rect.height())
    left, top = rect.center().x() - side/2, rect.center().y() - side/2
    device = painter.deviceTransform()
    scale = device.m11()
    # Only a translation and one positive uniform scale map a cached image onto
    # the device pixel for pixel (a 180-degree turn is a scale of -1 to Qt).
    is_pixel_aligned = device.isAffine() and not device.isRotating() and scale > 0 and scale == device.m22()
    if not is_pixel_aligned:
        _stroke_icon(painter, name, QRectF(left, top, side, side), colour, width)
        return True
    # Plain arithmetic rather than QTransform.map and inverted(): the tab bar
    # and the rail call this for every icon of every repaint.
    offset_x, offset_y = device.dx(), device.dy()
    corner_x, corner_y = left * scale + offset_x, top * scale + offset_y
    pixel_x, pixel_y = math.floor(corner_x), math.floor(corner_y)
    fraction_x = round((corner_x - pixel_x) * SUBPIXEL_STEPS) / SUBPIXEL_STEPS
    fraction_y = round((corner_y - pixel_y) * SUBPIXEL_STEPS) / SUBPIXEL_STEPS
    image = _rendered_icon(name, colour, width, side, scale, fraction_x, fraction_y)
    margin_px = _icon_margin_px(width, scale)
    origin = QPointF((pixel_x - margin_px - offset_x) / scale, (pixel_y - margin_px - offset_y) / scale)
    painter.drawImage(origin, image)
    return True


def _icon_margin_px(width: float, scale: float) -> int:
    """Room around a cached icon's grid square for its round caps and joins."""
    return math.ceil(width * scale) + 1


def _rendered_icon(name: str, colour: str, width: float, side: float, scale: float,
                   fraction_x: float, fraction_y: float) -> QImage:
    """``name`` stroked into a transparent image at ``scale`` device pixels per
    unit, its grid square ``fraction`` pixels past the image's margin; cached."""
    key = (name, colour, width, side, scale, fraction_x, fraction_y)
    image = _rendered_icons.get(key)
    if image is not None:
        return image
    if len(_rendered_icons) >= ICON_CACHE_LIMIT:
        _rendered_icons.clear()   # a theme or scale change made the old entries unreachable
    margin_px = _icon_margin_px(width, scale)
    extent_px = math.ceil(side * scale + 1) + 2 * margin_px
    image = QImage(extent_px, extent_px, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    square = QRectF(margin_px + fraction_x, margin_px + fraction_y, side * scale, side * scale)
    _stroke_icon(painter, name, square, colour, width * scale)
    painter.end()
    image.setDevicePixelRatio(scale)
    _rendered_icons[key] = image
    return image


def _stroke_icon(painter: QPainter, name: str, square: QRectF, colour: str, width: float) -> None:
    """Stroke ``name`` into ``square``, ``width`` painter units wide."""
    side = square.width()
    painter.save()
    painter.setRenderHint(painter.RenderHint.Antialiasing)
    painter.translate(square.left(), square.top())
    painter.scale(side/GRID, side/GRID)
    pen = QPen(QColor(colour), width*GRID/max(side, 1.))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(icon_path(name))
    painter.restore()
