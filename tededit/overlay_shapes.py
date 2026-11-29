"""Build world-space guide shapes and screen triangles for viewport overlays.
Drawing those shapes and triangles is the renderers' responsibility.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

from .brush_outline import OUTLINE_LIFT, clip_outline_to_extent, outline_unit
from .brushes import Brush
from .controllers.object_tools import PlacedSplineOverlay, SplineOverlay
from .original_brushes import MASK_ROWS
from .overlay_style import (
    DISC_SEGMENTS,
    GHOST_DISC_SHAPE,
    GHOST_TICK_SHAPE,
    HALF_RATIO,
    MITER_LIMIT_RATIO,
    MODERN_STYLE,
    ORTHOGONAL_AXES,
    WORLD_AXES,
    UNIT_QUAD_CORNERS,
    VERTEX_COLUMNS,
    OverlayStyle,
    ProjectedPoints,
    analytic_ghost_rows,
    apply_opacity,
    band_triangles,
    clip_polygon_at_plane,
    clip_polygon_to_depth,
    clip_polyline_runs,
    convert_rows_to_clip,
    dashed_band_triangles,
    disc_triangles,
    pixels_to_clip,
    polygon_fill_triangles,
    project_points,
    ring_triangles,
    tick_triangles,
)
from .symmetry import MirrorOverlay
from .terrain import CELL_SIZE
from .terrain_surface import D3D, Surface

if TYPE_CHECKING:
    from .d3d.objects import ObjectAssets
    from .model import ObjectInfo

PointWorld = tuple[float, float, float]
WorldBounds = tuple[tuple[float, float], tuple[float, float]]
SelectionBox = tuple[PointWorld, PointWorld, float]
HALF_WEIGHT_RADIUS_RATIOS: dict[str, float] = {
    "linear": HALF_RATIO,
    "smooth": HALF_RATIO,
    "spherical": float(np.sqrt(1 - HALF_RATIO**2)),
}
ROUND_SUPPORT = Brush()
SELECTION_OUTLINE_STEP = 4


class ShapeRole(Enum):
    GUIDE = auto()
    PLACED_GUIDE = auto()
    HANDLE = auto()
    ACTIVE_HANDLE = auto()
    GHOST = auto()
    BRUSH_OUTER = auto()
    BRUSH_HALF = auto()
    BRUSH_CENTRE = auto()
    SELECTION = auto()
    BOUNDARY = auto()


@dataclass(frozen=True)
class Polyline:
    points_world: tuple[PointWorld, ...] | np.ndarray
    role: ShapeRole
    outline_world: tuple[np.ndarray, ...] | None = None


@dataclass(frozen=True)
class Marker:
    point_world: PointWorld
    role: ShapeRole
    heading_degrees: float | None


@dataclass(frozen=True)
class BrushRings:
    outer_offsets: np.ndarray
    half_weight_offsets: np.ndarray | None
    closed_offsets: np.ndarray | None = None
    offset_bounds: WorldBounds | None = None


def ordered_bounds(bounds: WorldBounds) -> WorldBounds:
    (first_x, first_y), (last_x, last_y) = bounds
    return (min(first_x, last_x), min(first_y, last_y)), (
        max(first_x, last_x),
        max(first_y, last_y),
    )


def boundary_shapes(
    bounds: WorldBounds | None,
    heights: np.ndarray | None = None,
    surface: Surface = D3D,
    water_world: float | None = None,
) -> tuple[Polyline, ...]:
    if bounds is None:
        return ()
    (left, bottom), (right, top) = ordered_bounds(bounds)
    corners: tuple[tuple[float, float], ...] = (
        (left, bottom),
        (right, bottom),
        (right, top),
        (left, top),
        (left, bottom),
    )
    if heights is None:
        points: tuple[PointWorld, ...] = tuple((x, y, 0.0) for x, y in corners)
    else:
        from .d3d.overlays import BOUNDARY_LIFT

        draped: np.ndarray = surface.polyline(heights, corners, BOUNDARY_LIFT)
        if water_world is not None:
            np.maximum(draped[:, -1], water_world + BOUNDARY_LIFT, out=draped[:, -1])
        return (Polyline(draped, ShapeRole.BOUNDARY),)
    return (Polyline(points, ShapeRole.BOUNDARY),)


def brush_shapes(
    centre: PointWorld,
    radius: float,
    falloff: str,
    *,
    brush: Brush = ROUND_SUPPORT,
    heights: np.ndarray | None = None,
    surface: Surface = D3D,
) -> tuple[Polyline | Marker, ...]:
    rings: BrushRings = build_brush_rings(brush, radius, falloff)
    return _place_brush_rings(centre, rings, heights, surface)


def build_brush_rings(brush: Brush, radius: float, falloff: str) -> BrushRings:
    support: np.ndarray = outline_unit(brush)
    outer_offsets: np.ndarray = radius * support
    has_custom_weights: bool = (
        brush.tip is not None or brush.original_style in MASK_ROWS
    )
    half_radius_ratio: float | None = HALF_WEIGHT_RADIUS_RATIOS.get(falloff)
    if has_custom_weights or half_radius_ratio is None:
        return BrushRings(outer_offsets, None)
    half_weight_offsets: np.ndarray = (radius * half_radius_ratio) * support
    paths: np.ndarray = np.stack((outer_offsets, half_weight_offsets))
    closed_offsets: np.ndarray = np.concatenate((paths, paths[:, :1]), axis=1)
    bounds: WorldBounds = (
        (float(outer_offsets[:, 0].min()), float(outer_offsets[:, 1].min())),
        (float(outer_offsets[:, 0].max()), float(outer_offsets[:, 1].max())),
    )
    return BrushRings(outer_offsets, half_weight_offsets, closed_offsets, bounds)


def _place_brush_rings(
    centre: PointWorld,
    rings: BrushRings,
    heights: np.ndarray | None,
    surface: Surface,
    *,
    drape_centre: bool = False,
) -> tuple[Polyline | Marker, ...]:
    if heights is not None and rings.closed_offsets is not None:
        assert rings.offset_bounds is not None, "Cached brush paths require bounds"
        (left, bottom), (right, top) = rings.offset_bounds
        world_x, world_y, _height = centre
        max_x, max_y = _terrain_extent(heights)
        is_inside_x: bool = world_x + left >= 0 and world_x + right <= max_x
        is_inside_y: bool = world_y + bottom >= 0 and world_y + top <= max_y
        if is_inside_x and is_inside_y:
            closed_paths: np.ndarray = rings.closed_offsets + centre[:2]
            draped_paths, centre_z = surface.drape_rings(
                heights, closed_paths, centre[:2], OUTLINE_LIFT
            )
            outer_world, inner_world = draped_paths
            if drape_centre:
                centre = (*centre[:2], centre_z)
            return (
                Polyline(outer_world, ShapeRole.BRUSH_OUTER),
                Polyline(inner_world, ShapeRole.BRUSH_HALF),
                Marker(centre, ShapeRole.BRUSH_CENTRE, None),
            )
    if drape_centre and heights is not None:
        x, y, _height = centre
        centre = (x, y, float(surface.heights_at(heights, x, y)) + OUTLINE_LIFT)
    outer: Polyline = _ground_ring(
        centre, rings.outer_offsets, ShapeRole.BRUSH_OUTER, heights, surface,
        clip_to_terrain=True,
    )
    dot: Marker = Marker(centre, ShapeRole.BRUSH_CENTRE, None)
    if rings.half_weight_offsets is None:
        return outer, dot
    inner: Polyline = _ground_ring(
        centre,
        rings.half_weight_offsets,
        ShapeRole.BRUSH_HALF,
        heights,
        surface,
        clip_to_terrain=True,
    )
    return outer, inner, dot


def selection_shapes(
    selected: Iterable[SelectionBox],
    heights: np.ndarray | None = None,
    surface: Surface = D3D,
) -> tuple[Polyline, ...]:
    from .d3d.overlays import selection_size

    support: np.ndarray = outline_unit(ROUND_SUPPORT)[::SELECTION_OUTLINE_STEP]
    return tuple(
        _ground_ring(
            (centre[0], centre[1], 0.0),
            (float(selection_size(extents, select_box)) * HALF_RATIO) * support,
            ShapeRole.SELECTION,
            heights,
            surface,
        )
        for centre, extents, select_box in selected
    )


def selection_box_for_object(
    selected: ObjectInfo, position: PointWorld, assets: ObjectAssets | None
) -> SelectionBox:
    from .d3d.objects import model_key, model_shape, object_box, object_matrix

    fallback: SelectionBox = position, (0.0, 0.0, 0.0), 0.0
    if assets is None:
        return fallback
    object_type = assets.types.get(selected.type_crc)
    if object_type is None:
        return fallback
    model = assets.models.get(model_key(object_type))
    if model is None:
        return position, fallback[1], object_type.select_box
    shape = model_shape(model, object_type.shield_mesh)
    if shape.box is None:
        return position, fallback[1], object_type.select_box
    placement: np.ndarray = object_matrix(
        position, selected.rotation, object_type.scale
    )
    centre, extents = object_box(shape.box, placement)
    return tuple(centre), tuple(extents), object_type.select_box


def brush_overlay_shapes(
    centre: PointWorld | None,
    brush: Brush | None,
    mirror: MirrorOverlay | None,
    heights: np.ndarray | None,
    surface: Surface,
    *,
    rings: BrushRings | None = None,
) -> tuple[Polyline | Marker, ...]:
    if centre is None or brush is None:
        return ()
    if rings is None:
        rings = build_brush_rings(brush, brush.radius, brush.falloff)
    centres: list[PointWorld] = [centre]
    if mirror is not None:
        for x, y, _index in mirror.images(*centre[:2]):
            centres.append((x, y, centre[-1]))
    shapes: list[Polyline | Marker] = []
    for point in centres:
        shapes.extend(_place_brush_rings(point, rings, heights, surface, drape_centre=True))
    return tuple(shapes)


def _ground_ring(
    centre: PointWorld,
    offsets: np.ndarray,
    role: ShapeRole,
    heights: np.ndarray | None,
    surface: Surface,
    *,
    clip_to_terrain: bool = False,
) -> Polyline:
    coordinates: np.ndarray = np.asarray(centre[:2]) + offsets
    outline_world: tuple[np.ndarray, ...] | None = None
    if clip_to_terrain and heights is not None:
        coordinates, outline_world = _clip_brush_ring(
            coordinates, heights, surface
        )
    if not len(coordinates):
        return Polyline((), role, outline_world)
    closed_path: np.ndarray = np.vstack((coordinates, coordinates[0]))
    if heights is not None:
        points: np.ndarray = surface.polyline(heights, closed_path, OUTLINE_LIFT)
        return Polyline(points, role, outline_world)
    flat_path: tuple[PointWorld, ...] = tuple((x, y, centre[-1]) for x, y in closed_path)
    return Polyline(flat_path, role, outline_world)


def _clip_brush_ring(
    coordinates: np.ndarray,
    heights: np.ndarray,
    surface: Surface,
) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
    terrain_extent: tuple[float, float] = _terrain_extent(heights)
    if ((coordinates >= 0) & (coordinates <= terrain_extent)).all():
        return coordinates, None
    # Close the fill at the edge and keep only the brush perimeter in the outline.
    closed_path: np.ndarray = np.vstack((coordinates, coordinates[0]))
    outlines: tuple[np.ndarray, ...] = tuple(
        surface.polyline(heights, path, OUTLINE_LIFT)
        for path in clip_outline_to_extent(closed_path, terrain_extent)
    )
    for axis, extent in enumerate(terrain_extent):
        coordinates = clip_polygon_at_plane(coordinates, coordinates[:, axis])
        coordinates = clip_polygon_at_plane(coordinates, extent - coordinates[:, axis])
    return np.clip(coordinates, 0, terrain_extent), outlines


def _terrain_extent(heights: np.ndarray) -> tuple[float, float]:
    rows, columns = heights.shape
    return (columns - 1) * CELL_SIZE, (rows - 1) * CELL_SIZE


def static_guides_match_heights(
    shapes: tuple[Polyline, ...], heights: np.ndarray, surface: Surface
) -> bool:
    """Check terrain-draped selection and boundary paths without a water floor."""
    from .d3d.overlays import BOUNDARY_LIFT

    # These paths are already split at every terrain triangle, so their
    # existing vertices suffice to detect a change anywhere along the path.
    for shape in shapes:
        points: np.ndarray = np.asarray(shape.points_world)
        lift: float = BOUNDARY_LIFT if shape.role is ShapeRole.BOUNDARY else OUTLINE_LIFT
        heights_world: np.ndarray = surface.heights_at(heights, points[:, 0], points[:, 1])
        if not np.array_equal(points[:, -1], heights_world + lift):
            return False
    return True


def ground_shape_colours(role: ShapeRole, style: OverlayStyle) -> tuple[int, int]:
    if role is ShapeRole.SELECTION:
        return style.active_argb, apply_opacity(
            style.active_argb, style.selection_fill_ratio
        )
    if role is ShapeRole.BRUSH_OUTER:
        return style.neutral_argb, apply_opacity(
            style.neutral_argb, style.brush_fill_ratio
        )
    return style.neutral_argb, 0


def ground_screen_triangles(
    shapes: Iterable[Polyline | Marker],
    view: np.ndarray,
    projection: np.ndarray,
    width_px: int,
    height_px: int,
    device_ratio: float,
) -> np.ndarray:
    style: OverlayStyle = MODERN_STYLE
    if device_ratio != 1:
        style = replace(
            style,
            outline_px=style.outline_px * device_ratio,
            feather_px=style.feather_px * device_ratio,
        )
    line_px: float = style.line_px * device_ratio
    margin_px: float = (
        line_px * HALF_RATIO + style.outline_px + style.feather_px
    ) * MITER_LIMIT_RATIO
    parts: list[np.ndarray] = []
    shapes = tuple(shapes)
    projected_paths: tuple[ProjectedPoints, ...]
    is_unclipped: bool
    projected_paths, is_unclipped = _project_ground_paths(
        shapes, view, projection, width_px, height_px, margin_px
    )
    for shape, projected in zip(shapes, projected_paths):
        if isinstance(shape, Marker):
            parts.append(
                disc_triangles(
                    projected.pixels if is_unclipped else projected.pixels[projected.is_within_clip_depth],
                    style.brush_dot_px * device_ratio * HALF_RATIO,
                    style.neutral_argb,
                    style.neutral_argb,
                    0.0,
                    DISC_SEGMENTS,
                    feather_px=style.feather_px,
                )
            )
            continue
        if not len(shape.points_world):
            continue
        stroke_argb, fill_argb = ground_shape_colours(shape.role, style)
        if fill_argb:
            polygon_px: np.ndarray = (
                projected.pixels[:-1] if is_unclipped else
                clip_polygon_to_depth(projected, width_px, height_px)
            )
            parts.append(polygon_fill_triangles(polygon_px, fill_argb))
        if is_unclipped and shape.outline_world is None:
            runs: tuple[np.ndarray, ...] = (projected.pixels,)
        else:
            outlines = tuple(
                project_points(np.asarray(outline), view, projection, width_px, height_px)
                for outline in shape.outline_world
            ) if shape.outline_world is not None else (projected,)
            runs = tuple(
                run
                for outline in outlines
                for run in clip_polyline_runs(outline, width_px, height_px, margin_px)
            )
        for run in runs:
            if shape.role is ShapeRole.BRUSH_HALF:
                parts.append(
                    dashed_band_triangles(
                        run,
                        stroke_argb,
                        line_px,
                        style,
                        style.brush_dash_px * device_ratio,
                        style.brush_dash_gap_px * device_ratio,
                    )
                )
            else:
                parts.append(band_triangles(run, stroke_argb, line_px, style))
    if not parts:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    rows: np.ndarray = np.concatenate(parts)
    convert_rows_to_clip(rows, width_px, height_px)
    return rows


def _project_ground_paths(
    shapes: tuple[Polyline | Marker, ...],
    view: np.ndarray,
    projection: np.ndarray,
    width_px: int,
    height_px: int,
    margin_px: float,
) -> tuple[tuple[ProjectedPoints, ...], bool]:
    if not shapes:
        return (), True
    paths: list[np.ndarray] = [
        np.asarray([shape.point_world]) if isinstance(shape, Marker)
        else np.asarray(shape.points_world).reshape(-1, WORLD_AXES)
        for shape in shapes
    ]
    projected: ProjectedPoints = project_points(
        np.concatenate(paths), view, projection, width_px, height_px
    )
    clip: np.ndarray | None = projected.clip_positions
    assert clip is not None, "Ground guide paths require homogeneous positions"
    pixels: np.ndarray = projected.pixels
    limits_px: tuple[float, float] = (width_px + margin_px, height_px + margin_px)
    is_inside_viewport: bool = bool(
        (pixels >= -margin_px).all() and (pixels <= limits_px).all()
    )
    is_unclipped: bool = is_inside_viewport and bool(projected.is_within_clip_depth.all())
    first = 0
    views: list[ProjectedPoints] = []
    for path in paths:
        last: int = first + len(path)
        views.append(ProjectedPoints(
            projected.pixels[first:last],
            projected.in_front[first:last],
            clip[first:last],
        ))
        first = last
    return tuple(views), is_unclipped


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
    shapes.extend(_ground_ghost_markers(pending, heights, surface))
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


def _ground_ghost_markers(
    pending: SplineOverlay, heights: np.ndarray | None, surface: Surface
) -> list[Marker]:
    if heights is None or not pending.ghosts:
        return [
            Marker(point, ShapeRole.GHOST, heading)
            for _type_crc, point, heading in pending.ghosts
        ]
    positions: np.ndarray = np.asarray(
        [point for _type_crc, point, _heading in pending.ghosts]
    )
    ground: np.ndarray = (
        surface.heights_at(heights, positions[:, 0], positions[:, 1]) + OUTLINE_LIFT
    )
    return [
        Marker((point[0], point[1], float(height)), ShapeRole.GHOST, heading)
        for (_type_crc, point, heading), height in zip(pending.ghosts, ground)
    ]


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
    ghost_headings: bool = True,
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
            if not len(shape.points_world):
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
                ghost_headings,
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
    visible: np.ndarray = inside & projected.is_within_clip_depth
    centres: np.ndarray = projected.pixels[visible]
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
                centres,
                ring_inner_px,
                ring_width_px,
                fill_argb,
                style.feather_px,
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
    ghost_headings: bool,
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
    visible &= projected.is_within_clip_depth
    centres: np.ndarray = projected.pixels[visible]
    if not len(centres):
        return []
    fill_argb: int = apply_opacity(style.neutral_argb, style.ghost_opacity_ratio)
    if not ghost_headings:
        return [
            disc_triangles(
                centres,
                radius_px,
                fill_argb,
                apply_opacity(style.outline_argb, style.ghost_opacity_ratio),
                style.handle_rim_px * device_ratio,
                DISC_SEGMENTS,
                feather_px=style.feather_px,
            )
        ]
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
