"""Paint Modern guides and markers in Qt's 2D logical pixel coordinates.
The OpenGL and Direct3D viewports draw their own overlays.
"""

import math
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)

from ..overlay_style import (
    HALF_RATIO,
    POLYLINE_MIN_POINTS,
    RGB_MASK,
    OverlayStyle,
    ProjectedPoints,
    apply_opacity,
    clip_polyline_runs,
    dash_runs,
)

STROKE_SIDES = 2
# Midpoint coverage samples for the two halves of the one-logical-pixel fade.
FEATHER_STROKE_COVERAGE = ((1.0, 0.25), (HALF_RATIO, 0.75), (0.0, 1.0))


def paint_ground_path(
    painter: QPainter,
    points_px: list[QPointF] | QPolygonF,
    stroke_argb: int,
    fill_argb: int,
    style: OverlayStyle,
    *,
    is_dashed: bool,
) -> None:
    if fill_argb:
        path = QPainterPath()
        path.addPolygon(points_px if isinstance(points_px, QPolygonF) else QPolygonF(points_px))
        painter.fillPath(path, QColor.fromRgba(fill_argb))
    if is_dashed:
        pixels: np.ndarray = np.array([(point.x(), point.y()) for point in points_px])
        for run in dash_runs(pixels, style.brush_dash_px, style.brush_dash_gap_px):
            paint_band(
                painter,
                [QPointF(x, y) for x, y in run],
                stroke_argb,
                style.line_px,
                style,
            )
        return
    paint_band(painter, points_px, stroke_argb, style.line_px, style)


def visible_axis_dashes(
    points_px: list[QPointF], width_px: int, height_px: int, style: OverlayStyle,
) -> tuple[QPolygonF, ...]:
    pixels: np.ndarray = np.array([(point.x(), point.y()) for point in points_px])
    margin_px: float = style.line_px * HALF_RATIO + style.outline_px + style.feather_px
    projected: ProjectedPoints = ProjectedPoints(pixels, np.ones(len(pixels), dtype=bool))
    visible: tuple[np.ndarray, ...] = clip_polyline_runs(projected, width_px, height_px, margin_px)
    if not visible:
        return ()
    (axis,) = visible
    # Start the dash pattern at the world axis endpoint, even when it is offscreen.
    phase_px: float = math.dist(pixels[0], axis[0])
    runs: list[np.ndarray] = dash_runs(axis, style.brush_dash_px, style.brush_dash_gap_px, phase_px=phase_px)
    return tuple(QPolygonF([QPointF(x, y) for x, y in run]) for run in runs)


def paint_brush_dot(painter: QPainter, centre_px: QPointF, style: OverlayStyle) -> None:
    radius_px: float = style.brush_dot_px * HALF_RATIO
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor.fromRgba(style.neutral_argb))
    painter.drawEllipse(centre_px, radius_px, radius_px)


def paint_band(
    painter: QPainter,
    points_px: Sequence[QPointF] | QPolygonF | QPainterPath,
    argb: int,
    width_px: float,
    style: OverlayStyle,
) -> None:
    if isinstance(points_px, QPainterPath):
        if points_px.isEmpty():
            return
        path: QPolygonF | QPainterPath = points_px
    else:
        if len(points_px) < POLYLINE_MIN_POINTS:
            return
        path = points_px if isinstance(points_px, QPolygonF) else QPolygonF(points_px)
    _paint_feathered_stroke(
        painter,
        path,
        style.outline_argb,
        width_px + STROKE_SIDES * style.outline_px,
        style.feather_px,
    )
    _paint_feathered_stroke(painter, path, argb, width_px, style.feather_px)


def _paint_feathered_stroke(
    painter: QPainter, path: QPolygonF | QPainterPath, argb: int, width_px: float, feather_px: float
) -> None:
    colour = QColor.fromRgba(argb)
    opacity: float = colour.alphaF()
    pen = QPen(colour)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    previous_alpha = 0.0
    for feather_ratio, coverage_ratio in FEATHER_STROKE_COVERAGE:
        alpha: float = opacity * coverage_ratio
        colour.setAlphaF((alpha - previous_alpha) / (1 - previous_alpha))
        pen.setColor(colour)
        pen.setWidthF(width_px + STROKE_SIDES * (feather_px * feather_ratio))
        painter.setPen(pen)
        if isinstance(path, QPainterPath):
            painter.strokePath(path, pen)
        else:
            painter.drawPolyline(path)
        previous_alpha = alpha


def paint_handle(
    painter: QPainter, centre_px: QPointF, active: bool, style: OverlayStyle
) -> None:
    radius_px: float = style.active_radius_px if active else style.handle_radius_px
    fill_argb: int = style.active_argb if active else style.neutral_argb
    _paint_disc(painter, centre_px, radius_px, fill_argb, style.outline_argb, style)
    if not active:
        return
    ring_inner_px: float = radius_px + style.active_ring_gap_px
    _paint_annulus(
        painter,
        centre_px,
        ring_inner_px,
        ring_inner_px + style.active_ring_px,
        style.active_argb,
        style.feather_px,
        feather_inside=True,
    )


def paint_guide_mark(
    painter: QPainter, centre_px: QPointF, style: OverlayStyle, heading_degrees: float | None = None,
    *, fill_argb: int | None = None,
) -> None:
    colour: int = style.neutral_argb if fill_argb is None else fill_argb
    _paint_disc(painter, centre_px, style.ghost_radius_px, colour, style.outline_argb, style)
    if heading_degrees is not None:
        _paint_heading_tick(painter, centre_px, heading_degrees, style.neutral_argb, style)


def paint_ghost(
    painter: QPainter, centre_px: QPointF, heading_degrees: float, style: OverlayStyle
) -> None:
    fill_argb: int = apply_opacity(style.neutral_argb, style.ghost_opacity_ratio)
    rim_argb: int = apply_opacity(style.outline_argb, style.ghost_opacity_ratio)
    _paint_disc(painter, centre_px, style.ghost_radius_px, fill_argb, rim_argb, style)
    _paint_heading_tick(painter, centre_px, heading_degrees, fill_argb, style)


def _paint_heading_tick(
    painter: QPainter, centre_px: QPointF, heading_degrees: float, argb: int, style: OverlayStyle,
) -> None:
    # Map y points down, while heading zero points north in world space.
    angle: float = math.radians(heading_degrees)
    direction = QPointF(-math.sin(angle), -math.cos(angle))
    tick = QPen(QColor.fromRgba(argb))
    tick.setWidthF(style.line_px)
    tick.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(tick)
    painter.drawLine(
        centre_px + direction * style.ghost_radius_px,
        centre_px + direction * (style.ghost_radius_px + style.ghost_tick_px),
    )


def _paint_disc(
    painter: QPainter,
    centre_px: QPointF,
    radius_px: float,
    fill_argb: int,
    rim_argb: int,
    style: OverlayStyle,
) -> None:
    fill_radius_px: float = radius_px - style.handle_rim_px
    _paint_annulus(
        painter, centre_px, fill_radius_px, radius_px, rim_argb, style.feather_px
    )
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor.fromRgba(fill_argb))
    painter.drawEllipse(centre_px, fill_radius_px, fill_radius_px)


def _paint_annulus(
    painter: QPainter,
    centre_px: QPointF,
    inner_px: float,
    outer_px: float,
    argb: int,
    feather_px: float,
    *,
    feather_inside: bool = False,
) -> None:
    edge_px: float = outer_px + feather_px
    cutout_px: float = inner_px - feather_px if feather_inside else inner_px
    colour = QColor.fromRgba(argb)
    transparent = QColor.fromRgba(argb & RGB_MASK)
    gradient = QRadialGradient(centre_px, edge_px)
    if feather_inside:
        gradient.setColorAt(cutout_px / edge_px, transparent)
    gradient.setColorAt(inner_px / edge_px, colour)
    gradient.setColorAt(outer_px / edge_px, colour)
    gradient.setColorAt(1, transparent)
    annulus = QPainterPath()
    annulus.addEllipse(centre_px, edge_px, edge_px)
    annulus.addEllipse(centre_px, cutout_px, cutout_px)
    painter.fillPath(annulus, gradient)
