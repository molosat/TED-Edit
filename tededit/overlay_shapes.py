"""Build world-space spline shapes and screen triangles for viewport overlays.
Drawing those shapes and triangles is the renderers' responsibility.
"""

from dataclasses import dataclass, replace
from enum import Enum, auto

import numpy as np

from .controllers.object_tools import PlacedSplineOverlay, SplineOverlay
from .overlay_style import (
    DISC_SEGMENTS,
    GHOST_DISC_SHAPE,
    GHOST_TICK_SHAPE,
    HALF_RATIO,
    MITER_LIMIT_RATIO,
    MODERN_STYLE,
    ORTHOGONAL_AXES,
    UNIT_QUAD_CORNERS,
    VERTEX_COLUMNS,
    OverlayStyle,
    ProjectedPoints,
    analytic_ghost_rows,
    apply_opacity,
    band_triangles,
    clip_polyline_runs,
    disc_triangles,
    pixels_to_clip,
    project_points,
    ring_triangles,
    tick_triangles,
)
from .terrain_surface import Surface

PointWorld = tuple[float, float, float]


class ShapeRole(Enum):
    GUIDE = auto()
    PLACED_GUIDE = auto()
    HANDLE = auto()
    ACTIVE_HANDLE = auto()
    GHOST = auto()


@dataclass(frozen=True)
class Polyline:
    points_world: tuple[PointWorld, ...]
    role: ShapeRole


@dataclass(frozen=True)
class Marker:
    point_world: PointWorld
    role: ShapeRole
    heading_degrees: float | None


def spline_shapes(
    state: object, geometry: object | None, surface: Surface
) -> tuple[Polyline | Marker, ...]:
    heights: np.ndarray | None = getattr(geometry, "heights", None)
    pending: SplineOverlay | None = getattr(state, "spline", None)
    placed: tuple[PlacedSplineOverlay, ...] = getattr(state, "placed_splines", ())
    shapes: list[Polyline | Marker] = []
    for guide in placed:
        if heights is None:
            curve: tuple[PointWorld, ...] = tuple(
                (x, y, guide.lift) for x, y in guide.curve
            )
        else:
            curve = tuple(
                map(tuple, surface.polyline(heights, guide.curve, guide.lift))
            )
        shapes.append(Polyline(curve, ShapeRole.PLACED_GUIDE))
    if pending is not None:
        shapes.extend(_pending_shapes(pending, heights, surface))
    return tuple(shapes)


def _pending_shapes(
    pending: SplineOverlay, heights: np.ndarray | None, surface: Surface
) -> list[Polyline | Marker]:
    curve: tuple[PointWorld, ...] = pending.curve
    points: tuple[PointWorld, ...] = spline_handle_points(pending, heights, surface)
    if heights is not None and len(curve) > 1:
        curve_xy: np.ndarray = np.asarray(curve)[:, :2]
        curve = tuple(map(tuple, surface.polyline(heights, curve_xy, pending.lift)))
    shapes: list[Polyline | Marker] = []
    if len(curve) > 1:
        shapes.append(Polyline(curve, ShapeRole.GUIDE))
    shapes.extend(
        Marker(point, ShapeRole.GHOST, heading)
        for _type_crc, point, heading in pending.ghosts
    )
    shapes.extend(
        Marker(
            point,
            ShapeRole.ACTIVE_HANDLE
            if index == pending.active_index
            else ShapeRole.HANDLE,
            None,
        )
        for index, point in enumerate(points)
    )
    return shapes


def spline_handle_points(
    pending: SplineOverlay, heights: np.ndarray | None, surface: Surface
) -> tuple[PointWorld, ...]:
    if heights is None or not pending.points:
        return pending.points
    points_xy: np.ndarray = np.asarray(pending.points)[:, :2]
    ground: np.ndarray = surface.heights_at(heights, points_xy[:, 0], points_xy[:, 1])
    return tuple(
        (x, y, height + pending.lift) for (x, y), height in zip(points_xy, ground)
    )


def spline_screen_triangles(
    shapes: tuple[Polyline | Marker, ...],
    view: np.ndarray,
    projection: np.ndarray,
    width_px: int,
    height_px: int,
    device_ratio: float,
    *,
    ghost_markers: bool = False,
    analytic_ghosts: bool = False,
) -> np.ndarray:
    style: OverlayStyle = replace(
        MODERN_STYLE,
        outline_px=MODERN_STYLE.outline_px * device_ratio,
        feather_px=MODERN_STYLE.feather_px * device_ratio,
    )
    curve_width_px: float = style.spline_line_px * device_ratio
    margin_px: float = (
        curve_width_px * HALF_RATIO + style.outline_px + style.feather_px
    ) * MITER_LIMIT_RATIO
    parts: list[np.ndarray] = []
    for shape in shapes:
        if isinstance(shape, Polyline):
            if not shape.points_world:
                continue
            projected: ProjectedPoints = project_points(
                np.asarray(shape.points_world), view, projection, width_px, height_px
            )
            opacity: float = (
                style.placed_guide_opacity_ratio
                if shape.role is ShapeRole.PLACED_GUIDE
                else 1.0
            )
            argb: int = apply_opacity(style.neutral_argb, opacity)
            band_style: OverlayStyle = replace(
                style, outline_argb=apply_opacity(style.outline_argb, opacity)
            )
            parts.extend(
                band_triangles(run, argb, curve_width_px, band_style)
                for run in clip_polyline_runs(projected, width_px, height_px, margin_px)
            )
    # Both 3D renderers pass ghost_markers. OpenGL also passes analytic_ghosts
    # so its shader draws the ghosts instead of using triangle fans.
    if ghost_markers:
        ghosts: list[Marker] = [
            shape
            for shape in shapes
            if isinstance(shape, Marker) and shape.role is ShapeRole.GHOST
        ]
        if ghosts:
            parts.extend(
                _project_ghosts(
                    ghosts,
                    view,
                    projection,
                    width_px,
                    height_px,
                    device_ratio,
                    style,
                    analytic_ghosts,
                )
            )
    for role in (ShapeRole.HANDLE, ShapeRole.ACTIVE_HANDLE):
        points: list[PointWorld] = [
            shape.point_world
            for shape in shapes
            if isinstance(shape, Marker) and shape.role is role
        ]
        if points:
            parts.extend(
                _project_handles(
                    points,
                    role,
                    view,
                    projection,
                    width_px,
                    height_px,
                    device_ratio,
                    style,
                )
            )
    if not parts:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    return pixels_to_clip(np.concatenate(parts), width_px, height_px)


def _project_handles(
    points: list[PointWorld],
    role: ShapeRole,
    view: np.ndarray,
    projection: np.ndarray,
    width_px: int,
    height_px: int,
    device_ratio: float,
    style: OverlayStyle,
) -> list[np.ndarray]:
    projected: ProjectedPoints = project_points(
        np.asarray(points), view, projection, width_px, height_px
    )
    is_active: bool = role is ShapeRole.ACTIVE_HANDLE
    radius_px: float = (
        style.active_radius_px if is_active else style.handle_radius_px
    ) * device_ratio
    ring_inner_px: float = radius_px + style.active_ring_gap_px * device_ratio
    ring_width_px: float = style.active_ring_px * device_ratio
    margin_px: float = (
        ring_inner_px + ring_width_px if is_active else radius_px
    ) + style.feather_px
    limits: np.ndarray = np.array([width_px, height_px]) + margin_px
    inside: np.ndarray = (
        (projected.pixels >= -margin_px) & (projected.pixels <= limits)
    ).all(axis=1)
    centres: np.ndarray = projected.pixels[inside & projected.in_front]
    if not len(centres):
        return []
    fill_argb: int = style.active_argb if is_active else style.neutral_argb
    parts: list[np.ndarray] = [
        disc_triangles(
            centres,
            radius_px,
            fill_argb,
            style.outline_argb,
            style.handle_rim_px * device_ratio,
            DISC_SEGMENTS,
            feather_px=style.feather_px,
        )
    ]
    if is_active:
        parts.append(
            ring_triangles(
                centres, ring_inner_px, ring_width_px, fill_argb, style.feather_px
            )
        )
    return parts


def _project_ghosts(
    ghosts: list[Marker],
    view: np.ndarray,
    projection: np.ndarray,
    width_px: int,
    height_px: int,
    device_ratio: float,
    style: OverlayStyle,
    analytic_ghosts: bool,
) -> list[np.ndarray]:
    points: np.ndarray = np.asarray([ghost.point_world for ghost in ghosts])
    headings: np.ndarray = np.radians(
        np.asarray([ghost.heading_degrees for ghost in ghosts], dtype=float)
    )
    radius_px: float = style.ghost_radius_px * device_ratio
    length_px: float = style.ghost_tick_px * device_ratio
    margin_px: float = radius_px + length_px + style.feather_px
    projected: ProjectedPoints = project_points(points, view, projection, width_px, height_px)
    limits: np.ndarray = np.array([width_px, height_px]) + margin_px
    visible: np.ndarray = (
        (projected.pixels >= -margin_px) & (projected.pixels <= limits)
    ).all(axis=1)
    visible &= projected.in_front
    centres: np.ndarray = projected.pixels[visible]
    if not len(centres):
        return []
    fill_argb: int = apply_opacity(style.neutral_argb, style.ghost_opacity_ratio)
    # Project a unit step along each world heading to preserve camera orientation at every zoom.
    directions_world: np.ndarray = np.column_stack(
        (-np.sin(headings[visible]), np.cos(headings[visible]), np.zeros(len(centres)))
    )
    tips: ProjectedPoints = project_points(
        points[visible] + directions_world, view, projection, width_px, height_px
    )
    offsets: np.ndarray = tips.pixels - centres
    lengths: np.ndarray = np.hypot(offsets[:, 0], offsets[:, 1])
    has_heading: np.ndarray = tips.in_front & (lengths > 0) & np.isfinite(lengths)
    directions: np.ndarray = offsets[has_heading] / lengths[has_heading, None]
    tick_starts: np.ndarray = centres[has_heading] + directions * radius_px
    tick_width_px: float = style.line_px * device_ratio
    if analytic_ghosts:
        return _build_analytic_ghosts(
            centres,
            tick_starts,
            directions,
            radius_px,
            length_px,
            tick_width_px,
            fill_argb,
            style.feather_px,
        )
    rim_argb: int = apply_opacity(style.outline_argb, style.ghost_opacity_ratio)
    discs: np.ndarray = disc_triangles(
        centres,
        radius_px,
        fill_argb,
        rim_argb,
        style.handle_rim_px * device_ratio,
        DISC_SEGMENTS,
        feather_px=style.feather_px,
    )
    ticks: np.ndarray = tick_triangles(
        tick_starts,
        directions,
        length_px,
        tick_width_px,
        fill_argb,
        style.feather_px,
    )
    return [discs, ticks]


def _build_analytic_ghosts(
    centres: np.ndarray,
    tick_starts: np.ndarray,
    directions: np.ndarray,
    radius_px: float,
    length_px: float,
    tick_width_px: float,
    argb: int,
    feather_px: float,
) -> list[np.ndarray]:
    disc_corners: np.ndarray = centres[:, None] + UNIT_QUAD_CORNERS * (
        radius_px + feather_px
    )
    half_length_px: float = length_px * HALF_RATIO
    tick_centres: np.ndarray = tick_starts + directions * half_length_px
    tick_sides: np.ndarray = (
        directions[:, ::-1]
        * ORTHOGONAL_AXES
        * (tick_width_px * HALF_RATIO + feather_px)
    )
    tick_corners: np.ndarray = (
        tick_centres[:, None]
        + UNIT_QUAD_CORNERS[:, :1] * directions[:, None] * half_length_px
        + UNIT_QUAD_CORNERS[:, 1:] * tick_sides[:, None]
    )
    return [
        analytic_ghost_rows(disc_corners, argb, GHOST_DISC_SHAPE),
        analytic_ghost_rows(tick_corners, argb, GHOST_TICK_SHAPE),
    ]
