"""Build world-space guide shapes and screen triangles for viewport overlays.
Drawing those shapes and triangles is the renderers' responsibility.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto
from itertools import groupby
from typing import TYPE_CHECKING

import numpy as np

from . import bounds_edit, drop_zones, space_guides
from .brush_outline import OUTLINE_LIFT, brush_outline, clip_outline_to_extent, outline_unit
from .brushes import Brush
from .d3d.overlays import ARRIVAL, CAMERA_PATH, TARGET_PATH, ZONES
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
    PIXEL_AXES,
    POLYLINE_MIN_POINTS,
    SMALL_MARK_DISC_SEGMENTS,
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
from .terrain import CELL_SIZE, HeightfieldGeometry
from .terrain_surface import D3D, Surface

if TYPE_CHECKING:
    from .d3d.prims import TerrainSampler
    from .balance import BalanceOverlay
    from .controllers.bounds import BoundsOverlay
    from .controllers.cinematic_tools import CinematicOverlays
    from .controllers.object_tools import FieldOverlay
    from .d3d.objects import ObjectAssets
    from .drop_zones import ZoneOverlay
    from .features import TrackInfo
    from .model import ObjectInfo
    from .paths import PathOverlay
    from .shaping import ShapeOverlay
    from .terrain import HeightfieldGeometry
    from .ui.viewport_input import FeatureOverlays, ObjectOverlays

PointXY = tuple[float, float]
PointWorld = tuple[float, float, float]
TrackPoint = PointXY | PointWorld
ZoneCell = tuple[int, int]
WorldBounds = tuple[tuple[float, float], tuple[float, float]]
SelectionBox = tuple[PointWorld, PointWorld, float]
RangeRing = tuple[PointWorld, float]
MAP_CINEMATIC_PATH_COLOURS = (0xFF43C6FF, 0xFFFF71BB)
TERRAIN_CINEMATIC_PATH_COLOURS = (CAMERA_PATH, TARGET_PATH)
DEGREES_PER_TURN = 360
HALF_WEIGHT_RADIUS_RATIOS: dict[str, float] = {
    "linear": HALF_RATIO,
    "smooth": HALF_RATIO,
    "spherical": float(np.sqrt(1 - HALF_RATIO**2)),
}
ROUND_SUPPORT = Brush()
SELECTION_OUTLINE_STEP = 4
RULER_LIFT_WORLD = 10.0
PLACEMENT_LIFT_WORLD = 2.0
TOOL_GUIDE_LIFT_WORLD = 1.0
CELL_OUTLINE_CORNERS: tuple[PointXY, ...] = ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))
# Per cell side: (neighbour offset, edge start corner, edge end corner); a side with no
# zone neighbour is an outline edge.
ZONE_CELL_EDGES: tuple[tuple[ZoneCell, ZoneCell, ZoneCell], ...] = (
    ((0, -1), (0, 0), (1, 0)),
    ((1, 0), (1, 0), (1, 1)),
    ((0, 1), (1, 1), (0, 1)),
    ((-1, 0), (0, 1), (0, 0)),
)


class ShapeRole(Enum):
    GUIDE = auto()
    CAPTURE_RING = auto()
    PLACED_GUIDE = auto()
    HANDLE = auto()
    ACTIVE_HANDLE = auto()
    GHOST = auto()
    BRUSH_OUTER = auto()
    BRUSH_HALF = auto()
    BRUSH_CENTRE = auto()
    SELECTION = auto()
    BOUNDARY = auto()
    SELECTION_OUTLINE = auto()
    MIRROR_REFERENCE = auto()
    GUIDE_MARK = auto()
    MASKED_MARK = auto()
    ZONE_PAINT = auto()
    ERROR = auto()


SMALL_GROUND_MARK_ROLES = (ShapeRole.MASKED_MARK, ShapeRole.ERROR)


@dataclass(frozen=True)
class Polyline:
    points_world: tuple[PointWorld, ...] | np.ndarray
    role: ShapeRole
    outline_world: tuple[np.ndarray, ...] | None = None
    stroke_argb: int | None = None


@dataclass(frozen=True)
class Marker:
    point_world: PointWorld
    role: ShapeRole
    heading_degrees: float | None


@dataclass(frozen=True)
class _GroundMarkBatch:
    points_world: tuple[PointWorld, ...]
    role: ShapeRole


@dataclass(frozen=True)
class BrushRings:
    outer_offsets: np.ndarray
    half_weight_offsets: np.ndarray | None
    closed_offsets: np.ndarray | None = None
    offset_bounds: WorldBounds | None = None


def ruler_shapes(points: tuple[PointWorld, PointWorld] | None) -> tuple[Polyline, ...]:
    if points is None or points[0] == points[1]:
        return ()
    raised: tuple[PointWorld, ...] = tuple((x, y, z + RULER_LIFT_WORLD) for x, y, z in points)
    return (Polyline(raised, ShapeRole.GUIDE),)


def placement_shapes(points: tuple[PointWorld, ...]) -> tuple[Marker, ...]:
    return tuple(Marker((x, y, z + PLACEMENT_LIFT_WORLD), ShapeRole.GUIDE_MARK, None) for x, y, z in points)


def placement_ghost_shapes(state: ObjectOverlays) -> tuple[Marker, ...]:
    primary = (state.ghost,) if state.ghost is not None else ()
    return tuple(Marker(point, ShapeRole.GHOST, heading) for _type, point, heading in (*primary, *state.mirror_ghosts))


def scatter_shapes(
    ring: tuple[PointWorld, float] | None,
    field: FieldOverlay | None,
    geometry: HeightfieldGeometry | None,
    surface: Surface,
) -> tuple[Polyline | Marker, ...]:
    heights: np.ndarray | None = geometry.heights if geometry is not None else None
    shapes: list[Polyline | Marker] = []
    if ring is not None:
        centre, radius_world = ring
        if geometry is None:
            shapes.append(_ground_ring(centre, outline_unit(ROUND_SUPPORT) * radius_world,
                                       ShapeRole.GUIDE, None, surface))
        else:
            paths: tuple[np.ndarray, ...] = brush_outline(geometry, centre[:2], Brush(radius=radius_world), surface)
            shapes.extend(Polyline(path, ShapeRole.GUIDE) for path in paths)
    if field is not None:
        shapes.extend(_draped_guide(outline, heights, surface) for outline in field.outlines)
        points: tuple[PointWorld, ...] = ground_guide_points((*field.handles, *field.midpoints), heights, surface)
        active: int | None = field.active_index
        shapes.extend(Marker(point, ShapeRole.HANDLE, None) for index, point in enumerate(points) if index != active)
        if active is not None and 0 <= active < len(points):
            # A ring's centre and inner edge can coincide, so the active disc draws above both.
            shapes.append(Marker(points[active], ShapeRole.ACTIVE_HANDLE, None))
    return tuple(shapes)


def ground_guide_points(
    points_xy: tuple[PointXY, ...], heights: np.ndarray | None, surface: Surface
) -> tuple[PointWorld, ...]:
    if heights is None or not points_xy:
        return tuple((x, y, TOOL_GUIDE_LIFT_WORLD) for x, y in points_xy)
    points: np.ndarray = np.asarray(points_xy)
    ground: np.ndarray = surface.heights_at(heights, points[:, 0], points[:, 1])
    return tuple((x, y, float(height) + TOOL_GUIDE_LIFT_WORLD) for (x, y), height in zip(points_xy, ground))


def decal_shapes(
    footprint: tuple[PointXY, ...], selection: tuple[tuple[PointXY, ...], ...],
    heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline, ...]:
    outlines: list[Polyline] = []
    if footprint:
        outlines.append(_draped_guide((*footprint, footprint[0]), heights, surface))
    for corners in selection:
        if corners:
            outlines.append(_draped_guide((*corners, corners[0]), heights, surface, ShapeRole.SELECTION_OUTLINE))
    return tuple(outlines)


def footprint_selection_shapes(
    centres: tuple[PointXY, ...], heights: np.ndarray | None, surface: Surface
) -> tuple[Polyline, ...]:
    half_cell_world: float = CELL_SIZE * HALF_RATIO
    return tuple(
        _draped_guide(
            tuple((x + dx * half_cell_world, y + dy * half_cell_world) for dx, dy in CELL_OUTLINE_CORNERS),
            heights, surface, ShapeRole.SELECTION_OUTLINE,
        )
        for x, y in centres
    )


def mirror_shapes(mirror: MirrorOverlay | None, heights: np.ndarray | None, surface: Surface) -> tuple[Polyline, ...]:
    if mirror is None:
        return ()
    return (
        *(_draped_guide(axis, heights, surface) for axis in mirror.axes),
        *(_draped_guide(axis, heights, surface, ShapeRole.MIRROR_REFERENCE) for axis in mirror.bounds_axes),
    )


def measure_shapes(
    points: tuple[PointXY, ...], heights: np.ndarray | None, surface: Surface
) -> tuple[Polyline | Marker, ...]:
    if not points:
        return ()
    marks: tuple[Marker, ...] = tuple(
        Marker(point, ShapeRole.GUIDE_MARK, None) for point in ground_guide_points(points, heights, surface)
    )
    if len(points) < POLYLINE_MIN_POINTS:
        return marks
    return (_draped_guide(points, heights, surface), *marks)


def _draped_guide(
    points: Sequence[PointXY] | np.ndarray, heights: np.ndarray | None, surface: Surface,
    role: ShapeRole = ShapeRole.GUIDE,
) -> Polyline:
    if heights is None:
        xy: np.ndarray = np.asarray(points).reshape(-1, PIXEL_AXES)
        return Polyline(np.column_stack((xy, np.full(len(xy), TOOL_GUIDE_LIFT_WORLD))), role)
    return Polyline(surface.polyline(heights, points, TOOL_GUIDE_LIFT_WORLD), role)


def zone_cell_shapes(
    cells: frozenset[ZoneCell], role: ShapeRole, heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline, ...]:
    edges: dict[ZoneCell, set[ZoneCell]] = {}
    for cell_x, cell_y in cells:
        for (neighbour_x, neighbour_y), (start_x, start_y), (end_x, end_y) in ZONE_CELL_EDGES:
            if (cell_x + neighbour_x, cell_y + neighbour_y) not in cells:
                edges.setdefault((cell_x + start_x, cell_y + start_y), set()).add((cell_x + end_x, cell_y + end_y))
    outlines: list[Polyline] = []
    while edges:
        loop: list[ZoneCell] = _take_zone_cell_loop(edges)
        points: tuple[PointXY, ...] = tuple((x * CELL_SIZE, y * CELL_SIZE) for x, y in loop)
        outlines.append(_draped_guide(points, heights, surface, role))
    return tuple(outlines)


def _take_zone_cell_loop(edges: dict[ZoneCell, set[ZoneCell]]) -> list[ZoneCell]:
    start: ZoneCell = next(iter(edges))
    loop: list[ZoneCell] = [start]
    while True:
        corner: ZoneCell = loop[-1]
        ends: set[ZoneCell] = edges[corner]
        next_corner: ZoneCell = next(iter(ends))
        if len(ends) > 1 and len(loop) >= POLYLINE_MIN_POINTS:
            previous_x, previous_y = loop[-2]
            corner_x, corner_y = corner
            left_turn: ZoneCell = (corner_x + previous_y - corner_y, corner_y + corner_x - previous_x)
            # Keep diagonal contacts from joining two loops at a shared corner.
            if left_turn in ends:
                next_corner = left_turn
        ends.remove(next_corner)
        if not ends:
            del edges[corner]
        loop.append(next_corner)
        if next_corner == start:
            return loop


def track_guide_points(
    points: tuple[TrackPoint, ...], heights: np.ndarray | None, surface: Surface,
    track: TrackInfo | None = None, sampler: TerrainSampler | None = None,
) -> tuple[PointWorld, ...]:
    if track is not None and sampler is not None:
        from .d3d.prims import _track_height

        properties: dict[str, object] = dict(track.properties)
        return tuple((x, y, float(_track_height(sampler, properties, x, y)[0])) for x, y, *_ in points)
    ground: tuple[PointWorld, ...] = ground_guide_points(tuple(point[:2] for point in points), heights, surface)
    return tuple(
        (x, y, max(altitude, recorded[-1])) if len(recorded) == WORLD_AXES else (x, y, altitude)
        for (x, y, altitude), recorded in zip(ground, points)
    )


def _handle_shapes(points: tuple[PointWorld, ...], active_index: int | None) -> tuple[Marker, ...]:
    handles: tuple[Marker, ...] = tuple(
        Marker(point, ShapeRole.HANDLE, None) for index, point in enumerate(points) if index != active_index
    )
    if active_index is None or not 0 <= active_index < len(points):
        return handles
    return (*handles, Marker(points[active_index], ShapeRole.ACTIVE_HANDLE, None))


def track_shapes(
    points: tuple[TrackPoint, ...], dragged_point: TrackPoint | None,
    heights: np.ndarray | None, surface: Surface, selected_index: int | None = None,
    track: TrackInfo | None = None, sampler: TerrainSampler | None = None,
) -> tuple[Polyline | Marker, ...]:
    ground: tuple[PointWorld, ...] = track_guide_points(points, heights, surface, track, sampler)
    line: tuple[Polyline, ...] = (Polyline(ground, ShapeRole.GUIDE),) if len(ground) >= POLYLINE_MIN_POINTS else ()
    if track is not None and len(track.widths) == len(points) and np.isfinite(ground).all():
        from .d3d.prims import TRACK_WIDTH_LINE_VERTICES, track_samples, track_spline

        samples, _length = track_samples(track)
        if samples and sampler is not None:
            positions: np.ndarray = track_spline(sampler, track, stable_widths=True)["position"]
            width_rows: np.ndarray = positions[:len(samples) * TRACK_WIDTH_LINE_VERTICES]
            # The spline packs each mark as near edge, centre, centre, far edge.
            width_marks: np.ndarray = width_rows.reshape(-1, TRACK_WIDTH_LINE_VERTICES, WORLD_AXES)
            centreline: Polyline = Polyline(width_marks[:, 1], ShapeRole.GUIDE)
            line = (centreline, *(Polyline(mark[[0, 1, -1]], ShapeRole.GUIDE) for mark in width_marks))
        elif samples:
            curve: tuple[PointXY, ...] = tuple((float(x), float(y)) for (x, y, _height), *_ in samples)
            line = (_draped_guide(curve, heights, surface),)
    detached_handle: tuple[Marker, ...] = ()
    if dragged_point is not None:
        active: PointWorld = track_guide_points((dragged_point,), heights, surface, track, sampler)[0]
        if selected_index is not None and 0 <= selected_index < len(ground):
            ground = (*ground[:selected_index], active, *ground[selected_index + 1:])
        else:
            detached_handle = (Marker(active, ShapeRole.ACTIVE_HANDLE, None),)
    return (*line, *_handle_shapes(ground, selected_index), *detached_handle)


def protect_mask_shapes(
    protect: tuple[tuple[PointXY, ...], ...], mask: tuple[tuple[PointXY, ...], ...],
    masked: tuple[PointXY, ...], heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline | Marker, ...]:
    return (
        *(_draped_guide(outline, heights, surface) for outline in (*protect, *mask)),
        *(Marker(point, ShapeRole.MASKED_MARK, None) for point in ground_guide_points(masked, heights, surface)),
    )


def shaping_tool_shapes(
    shape: ShapeOverlay | None, active_index: int | None, heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline | Marker, ...]:
    if shape is None:
        return ()
    return (
        *(_draped_guide(outline, heights, surface) for outline in (shape.outline, *shape.contours, *shape.images)),
        *(Marker(point, ShapeRole.ERROR, None) for point in ground_guide_points(shape.steep, heights, surface)),
        *_handle_shapes(ground_guide_points(shape.handles, heights, surface), active_index),
    )


def path_tool_shapes(
    path: PathOverlay | None, draft_point: PointXY | None, active_index: int | None,
    heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline | Marker, ...]:
    if path is None:
        if draft_point is None:
            return ()
        return _handle_shapes(ground_guide_points((draft_point,), heights, surface), active_index)
    return (
        *(_draped_guide(points, heights, surface) for points in (*path.edges, path.curve)),
        *_handle_shapes(ground_guide_points(path.points, heights, surface), active_index),
    )


def balance_path_shapes(
    balance: BalanceOverlay | None, heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline, ...]:
    if balance is None:
        return ()
    return tuple(_draped_guide(path, heights, surface) for path in (*balance.starts, *balance.pads))


def arrival_shapes(
    arrival: space_guides.ArrivalOverlay | None, heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline, ...]:
    if arrival is None:
        return ()
    guides: tuple[Polyline, ...] = tuple(
        replace(_draped_guide((guide.start, guide.end), heights, surface), stroke_argb=ARRIVAL[arrival.state_of(guide)])
        for guide in arrival.guides
    )
    hazards: tuple[Polyline, ...] = tuple(
        replace(_draped_guide(space_guides.circle(hazard), heights, surface), stroke_argb=ARRIVAL[hazard.kind])
        for hazard in arrival.crossed
    )
    return (*guides, *hazards)


def drop_zone_shapes(
    zones: ZoneOverlay | None, heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline, ...]:
    if zones is None:
        return ()
    return tuple(
        replace(_draped_guide(space_guides.circle(zone), heights, surface,
                              ShapeRole.CAPTURE_RING if zone.kind == drop_zones.CAPTURE else ShapeRole.GUIDE),
                stroke_argb=ZONES[zone.kind])
        for zone in zones.zones
    )


def bounds_handle_points(bounds: WorldBounds) -> tuple[PointXY, ...]:
    (left, bottom), (right, top) = bounds
    middle_x: float = (left + right) * HALF_RATIO
    middle_y: float = (bottom + top) * HALF_RATIO
    return (left, middle_y), (right, middle_y), (middle_x, bottom), (middle_x, top)


def playable_bounds_shapes(
    bounds: BoundsOverlay | None, heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline | Marker, ...]:
    if bounds is None:
        return ()
    shown: WorldBounds = bounds.draft if bounds.draft is not None else bounds.rect
    active_edge: str | None = bounds.drag_edge or bounds.hover_edge
    active_index: int | None = bounds_edit.EDGES.index(active_edge) if active_edge is not None else None
    path: tuple[Polyline, ...] = ()
    if bounds.draft is not None:
        path = boundary_shapes(shown, heights, surface)
    elif active_edge is not None:
        (left, bottom), (right, top) = shown
        edges: dict[str, tuple[PointXY, PointXY]] = {
            "left": ((left, bottom), (left, top)), "right": ((right, bottom), (right, top)),
            "bottom": ((left, bottom), (right, bottom)), "top": ((left, top), (right, top)),
        }
        path = (_draped_guide(edges[active_edge], heights, surface),)
    handles: tuple[PointWorld, ...] = ground_guide_points(bounds_handle_points(shown), heights, surface)
    outside: tuple[PointWorld, ...] = ground_guide_points(bounds.outside, heights, surface)
    return (*path, *(Marker(point, ShapeRole.ERROR, None) for point in outside), *_handle_shapes(handles, active_index))


def range_ring_shapes(
    rings: tuple[RangeRing, ...], heights: np.ndarray | None, water_world: float = 0.0,
) -> tuple[Polyline, ...]:
    from .d3d.overlays import RANGE_LIFT, RANGE_STEP, editor_height

    if not rings:
        return ()
    angles: np.ndarray = np.deg2rad(np.arange(0, DEGREES_PER_TURN, RANGE_STEP))
    unit_ring: np.ndarray = np.column_stack((np.cos(angles), np.sin(angles)))
    shapes: list[Polyline] = []
    for centre, radius_world in rings:
        if radius_world <= 0 or not np.isfinite((*centre, radius_world)).all():
            continue
        points: np.ndarray = np.asarray(centre[:2]) + radius_world * unit_ring
        if heights is None:
            altitude: np.ndarray = np.full(len(points), centre[-1])
        else:
            ground: np.ndarray = editor_height(heights, points[:, 0], points[:, 1])
            altitude = np.maximum(ground, water_world) + RANGE_LIFT
        ring: np.ndarray = np.column_stack((points, altitude))
        shapes.append(Polyline(np.vstack((ring, ring[0])), ShapeRole.GUIDE))
    return tuple(shapes)


def cinematic_path_shapes(
    state: CinematicOverlays, colours: tuple[int, int],
) -> tuple[Polyline, ...]:
    return tuple(
        Polyline(path, ShapeRole.GUIDE, stroke_argb=colour)
        for tracks, colour in zip((state.camera_path, state.target_path), colours)
        for path in tracks if len(path) >= POLYLINE_MIN_POINTS
    )


def cinematic_key_shapes(
    state: CinematicOverlays, heights: np.ndarray | None, surface: Surface, *, show_ground_drops: bool,
) -> tuple[Polyline | Marker, ...]:
    positions: tuple[PointWorld, ...] = tuple(point for _slot, _row, point in state.keys)
    active: tuple[int, int] | None = state.active_key()
    active_index: int | None = next(
        (index for index, (slot, row, _point) in enumerate(state.keys) if (slot, row) == active), None,
    )
    drops: tuple[Polyline, ...] = _cinematic_ground_drops(positions, heights, surface) if show_ground_drops else ()
    return (*drops, *_handle_shapes(positions, active_index))


def cinematic_marker_shapes(
    state: CinematicOverlays, heights: np.ndarray | None, surface: Surface,
    key_positions: frozenset[PointWorld], *, show_ground_drops: bool,
) -> tuple[tuple[Polyline, ...], tuple[Marker, ...]]:
    positions: tuple[PointWorld, ...] = tuple(point for point in (state.camera, state.target) if point is not None)
    sight: tuple[Polyline, ...] = (Polyline(positions, ShapeRole.GUIDE),) if len(positions) == POLYLINE_MIN_POINTS else ()
    drops: tuple[Polyline, ...] = _cinematic_ground_drops(positions, heights, surface) if show_ground_drops else ()
    active: PointWorld | None = state.drag if state.drag is not None else state.hover_marker
    markers: tuple[Marker, ...] = tuple(
        Marker(point, ShapeRole.HANDLE, None) for point in (*positions, state.event)
        if point is not None and point != active and point not in key_positions
    )
    if active is not None:
        markers = (*markers, Marker(active, ShapeRole.ACTIVE_HANDLE, None))
    return (*drops, *sight), markers


def _cinematic_ground_drops(
    points: tuple[PointWorld, ...], heights: np.ndarray | None, surface: Surface,
) -> tuple[Polyline, ...]:
    ground: tuple[PointWorld, ...] = ground_guide_points(tuple(point[:2] for point in points), heights, surface)
    return tuple(
        Polyline((point, contact), ShapeRole.GUIDE) for point, contact in zip(points, ground) if point != contact
    )


class CinematicGuideCache:
    def __init__(self, surface: Surface, *, is_map: bool = False) -> None:
        self._surface: Surface = surface
        self._is_map: bool = is_map
        self._geometry: HeightfieldGeometry | None = None
        self._path_key: tuple[object, ...] | None = None
        self._keys_key: tuple[object, ...] | None = None
        self._marker_key: tuple[object, ...] | None = None
        self._paths: tuple[Polyline, ...] = ()
        self._keys: tuple[Polyline | Marker, ...] = ()
        self._key_positions: frozenset[PointWorld] = frozenset()
        self._moving_lines: tuple[Polyline, ...] = ()
        self._markers: tuple[Marker, ...] = ()

    def shapes(
        self, state: CinematicOverlays, geometry: HeightfieldGeometry | None,
    ) -> tuple[tuple[Polyline, ...], tuple[Polyline, ...], tuple[Polyline | Marker, ...], tuple[Marker, ...]]:
        from .d3d.overlays import cinematic_marker_part

        geometry_changed: bool = geometry is not self._geometry
        heights: np.ndarray | None = geometry.heights if geometry is not None else None
        path_key: tuple[object, ...] = state.camera_path, state.target_path
        keys_key: tuple[object, ...] = state.keys, state.active_key()
        marker_key: tuple[object, ...] = (*cinematic_marker_part(state), state.hover_marker, state.keys)
        if path_key != self._path_key:
            colours: tuple[int, int] = MAP_CINEMATIC_PATH_COLOURS if self._is_map else TERRAIN_CINEMATIC_PATH_COLOURS
            self._paths = cinematic_path_shapes(state, colours)
            self._path_key = path_key
        if geometry_changed or keys_key != self._keys_key:
            self._keys = cinematic_key_shapes(state, heights, self._surface, show_ground_drops=not self._is_map)
            self._keys_key = keys_key
            self._key_positions = frozenset(point for _slot, _row, point in state.keys)
        if geometry_changed or marker_key != self._marker_key:
            self._moving_lines, self._markers = cinematic_marker_shapes(
                state, heights, self._surface, self._key_positions, show_ground_drops=not self._is_map,
            )
            self._marker_key = marker_key
        self._geometry = geometry
        return self._paths, self._moving_lines, self._keys, self._markers


def gameplay_guide_key(state: FeatureOverlays | None) -> tuple[object, ...]:
    return (state.arrival, state.drop_zones, state.bounds) if state is not None else (None, None, None)


EMPTY_GAMEPLAY_GUIDES: tuple[tuple[Polyline | Marker, ...], ...] = ((), (), (), ())


class GameplayGuideCache:
    def __init__(self, surface: Surface) -> None:
        self._surface: Surface = surface
        self._geometry: HeightfieldGeometry | None = None
        self._feature_key: tuple[object, ...] = gameplay_guide_key(None)
        self._range_key: tuple[tuple[RangeRing, ...], float] = (), 0.0
        self._parts: tuple[tuple[Polyline | Marker, ...], ...] = EMPTY_GAMEPLAY_GUIDES

    def parts(
        self, state: FeatureOverlays | None, geometry: HeightfieldGeometry | None,
        rings: tuple[RangeRing, ...] = (), water_world: float = 0.0,
    ) -> tuple[tuple[Polyline | Marker, ...], ...]:
        geometry_changed: bool = geometry is not self._geometry
        feature_key: tuple[object, ...] = gameplay_guide_key(state)
        range_key: tuple[tuple[RangeRing, ...], float] = rings, water_world
        if not geometry_changed and feature_key == self._feature_key and range_key == self._range_key:
            return self._parts

        heights: np.ndarray | None = geometry.heights if geometry is not None else None
        arrival, zones, bounds, ranges = self._parts
        arrival_key, zones_key, bounds_key = feature_key
        old_arrival, old_zones, old_bounds = self._feature_key
        if geometry_changed or arrival_key != old_arrival:
            arrival = arrival_shapes(state.arrival, heights, self._surface) if state is not None else ()
        if geometry_changed or zones_key != old_zones:
            zones = drop_zone_shapes(state.drop_zones, heights, self._surface) if state is not None else ()
        if geometry_changed or bounds_key != old_bounds:
            bounds = playable_bounds_shapes(state.bounds, heights, self._surface) if state is not None else ()
        if geometry_changed or range_key != self._range_key:
            ranges = range_ring_shapes(rings, heights, water_world)
        self._geometry = geometry
        self._feature_key = feature_key
        self._range_key = range_key
        self._parts = (arrival, zones, bounds, ranges)
        return self._parts


def object_tool_shapes(
    state: ObjectOverlays, geometry: HeightfieldGeometry | None, surface: Surface
) -> tuple[Polyline | Marker, ...]:
    return (*ruler_shapes(state.ruler), *placement_shapes(state.line_preview),
            *scatter_shapes(state.scatter_ring, state.field, geometry, surface))


def feature_tool_shapes(
    state: FeatureOverlays | None, heights: np.ndarray | None, surface: Surface, *,
    track_sampler: TerrainSampler | None = None,
) -> tuple[Polyline | Marker, ...]:
    if state is None:
        return ()
    zone_role: ShapeRole = ShapeRole.ERROR if state.zone_preview_mode == "erase" else ShapeRole.ZONE_PAINT
    track_points: tuple[TrackPoint, ...] = state.selected_track.points if state.selected_track is not None else ()
    stroke_line: tuple[Polyline, ...] = (
        (_draped_guide(state.stroke_line, heights, surface),) if state.stroke_line is not None else ()
    )
    return (*decal_shapes(state.decal_footprint, state.decal_selection, heights, surface),
            *footprint_selection_shapes(state.footprint_selection, heights, surface),
            *mirror_shapes(state.mirror, heights, surface), *measure_shapes(state.measure, heights, surface),
            *stroke_line,
            *zone_cell_shapes(state.zone_footprint, ShapeRole.GUIDE, heights, surface),
            *zone_cell_shapes(state.zone_preview, zone_role, heights, surface),
            *track_shapes(state.pending_track, None, heights, surface),
            *track_shapes(track_points, state.track_drag, heights, surface, state.track_active_index,
                          state.selected_track, track_sampler),
            *protect_mask_shapes(state.protect, state.mask_polygon, state.masked, heights, surface),
            *shaping_tool_shapes(state.shape, state.shape_active_index, heights, surface),
            *path_tool_shapes(state.path, state.path_draft_point, state.path_active_index, heights, surface),
            *balance_path_shapes(state.balance, heights, surface))


def feature_tool_guide_key(state: FeatureOverlays | None) -> tuple[object, ...]:
    if state is None:
        return ()
    return (state.decal_footprint, state.decal_selection, state.footprint_selection, state.mirror, state.measure,
            state.stroke_line,
            state.zone_footprint, state.zone_preview, state.zone_preview_mode, state.pending_track, state.track_drag,
            state.selected_track, state.track_active_index,
            state.protect, state.mask_polygon, state.masked, state.shape, state.shape_active_index,
            state.path, state.path_draft_point, state.path_active_index, state.balance)


def without_object_tool_lines(state: ObjectOverlays) -> ObjectOverlays:
    has_modern_lines: bool = any((state.ruler, state.line_preview, state.scatter_ring, state.field,
                                  state.spline, state.placed_splines, state.ghost, state.mirror_ghosts))
    if not has_modern_lines:
        return state
    return replace(state, ruler=None, line_preview=(), scatter_ring=None, field=None,
                   spline=None, placed_splines=(), ghost=None, mirror_ghosts=())


def has_object_tool_guides(state: ObjectOverlays) -> bool:
    return any((state.spline, state.placed_splines, state.ruler, state.line_preview,
                state.scatter_ring, state.field, state.marquee, state.lasso, state.ghost, state.mirror_ghosts))


def without_feature_tool_lines(state: FeatureOverlays) -> FeatureOverlays:
    if not (any(feature_tool_guide_key(state)) or any(gameplay_guide_key(state))):
        return state
    return replace(state, decal_footprint=(), decal_selection=(), footprint_selection=(), mirror=None, measure=(),
                   stroke_line=None,
                   zone_footprint=frozenset(), zone_preview=frozenset(), zone_preview_mode="", pending_track=(),
                   track_drag=None, selected_track=None, track_active_index=None,
                   protect=(), mask_polygon=(), masked=(), shape=None, shape_active_index=None,
                   path=None, path_draft_point=None, path_active_index=None, balance=None,
                   arrival=None, drop_zones=None, bounds=None)


def selection_paths_px(state: ObjectOverlays) -> tuple[tuple[PointXY, ...], ...]:
    paths: list[tuple[PointXY, ...]] = []
    if state.marquee is not None:
        left, top, right, bottom = state.marquee
        paths.append(((left, top), (right, top), (right, bottom), (left, bottom), (left, top)))
    if len(state.lasso) >= POLYLINE_MIN_POINTS:
        paths.append((*state.lasso, state.lasso[0]))
    return tuple(paths)


def selection_gesture_screen_triangles(
    state: ObjectOverlays, width_px: int, height_px: int, device_ratio: float
) -> np.ndarray:
    paths: tuple[tuple[PointXY, ...], ...] = selection_paths_px(state)
    if not paths:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    style: OverlayStyle = replace(MODERN_STYLE, outline_px=MODERN_STYLE.outline_px * device_ratio,
                                  feather_px=MODERN_STYLE.feather_px * device_ratio)
    line_px: float = style.line_px * device_ratio
    margin_px: float = (line_px * HALF_RATIO + style.outline_px + style.feather_px) * MITER_LIMIT_RATIO
    bands: list[np.ndarray] = []
    for path in paths:
        points_px: np.ndarray = np.asarray(path) * device_ratio
        projected = ProjectedPoints(points_px, np.isfinite(points_px).all(axis=1))
        bands.extend(band_triangles(run, style.active_argb, line_px, style)
                     for run in clip_polyline_runs(projected, width_px, height_px, margin_px))
    if not bands:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    return pixels_to_clip(np.concatenate(bands), width_px, height_px)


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
    if role is ShapeRole.ZONE_PAINT:
        return style.zone_paint_argb, 0
    if role is ShapeRole.ERROR:
        return style.error_argb, 0
    if role is ShapeRole.SELECTION_OUTLINE:
        return style.active_argb, 0
    if role is ShapeRole.SELECTION:
        return style.active_argb, apply_opacity(
            style.active_argb, style.selection_fill_ratio
        )
    if role is ShapeRole.BRUSH_OUTER:
        return style.neutral_argb, apply_opacity(
            style.neutral_argb, style.brush_fill_ratio
        )
    return style.neutral_argb, 0


def is_dashed_guide(role: ShapeRole) -> bool:
    return role in (ShapeRole.BRUSH_HALF, ShapeRole.MIRROR_REFERENCE, ShapeRole.CAPTURE_RING)


def ground_screen_triangles(
    shapes: Iterable[Polyline | Marker],
    view: np.ndarray,
    projection: np.ndarray,
    width_px: int,
    height_px: int,
    device_ratio: float,
) -> np.ndarray:
    packed: tuple[Polyline | Marker | _GroundMarkBatch, ...] = _pack_ground_marks(shapes)
    if not packed:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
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
    projected_paths: tuple[ProjectedPoints, ...]
    is_unclipped: bool
    projected_paths, is_unclipped = _project_ground_paths(
        packed, view, projection, width_px, height_px, margin_px
    )
    for shape, projected in zip(packed, projected_paths):
        if isinstance(shape, (Marker, _GroundMarkBatch)):
            parts.extend(
                _ground_marker_triangles(shape.role, projected, width_px, height_px, device_ratio, style)
            )
            continue
        if not len(shape.points_world):
            continue
        stroke_argb, fill_argb = ground_shape_colours(shape.role, style)
        if shape.stroke_argb is not None:
            stroke_argb = shape.stroke_argb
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
            if is_dashed_guide(shape.role):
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


def _pack_ground_marks(shapes: Iterable[Polyline | Marker]) -> tuple[Polyline | Marker | _GroundMarkBatch, ...]:
    packed: list[Polyline | Marker | _GroundMarkBatch] = []
    for role, group in groupby(
        shapes,
        key=lambda shape: shape.role if isinstance(shape, Marker) and shape.role in SMALL_GROUND_MARK_ROLES else None,
    ):
        if role is None:
            packed.extend(group)
            continue
        points: tuple[PointWorld, ...] = tuple(shape.point_world for shape in group if isinstance(shape, Marker))
        packed.append(_GroundMarkBatch(points, role))
    return tuple(packed)


def _ground_marker_triangles(
    role: ShapeRole, projected: ProjectedPoints, width_px: int, height_px: int,
    device_ratio: float, style: OverlayStyle,
) -> list[np.ndarray]:
    if role in (ShapeRole.HANDLE, ShapeRole.ACTIVE_HANDLE):
        return _handle_triangles(projected, role, width_px, height_px, device_ratio, style)
    is_brush: bool = role is ShapeRole.BRUSH_CENTRE
    radius_px: float = style.brush_dot_px * HALF_RATIO if is_brush else style.ghost_radius_px
    rim_argb: int = style.neutral_argb if is_brush else style.outline_argb
    rim_px: float = 0.0 if is_brush else style.handle_rim_px * device_ratio
    centres: np.ndarray = _visible_marker_centres(projected, width_px, height_px,
                                                  radius_px * device_ratio + style.feather_px)
    fill_argb, _fill = ground_shape_colours(role, style)
    segments: int = SMALL_MARK_DISC_SEGMENTS if role in SMALL_GROUND_MARK_ROLES else DISC_SEGMENTS
    return [disc_triangles(centres, radius_px * device_ratio, fill_argb, rim_argb, rim_px,
                           segments, feather_px=style.feather_px)]


def _project_ground_paths(
    shapes: tuple[Polyline | Marker | _GroundMarkBatch, ...],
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
    if not shapes:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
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
                _handle_triangles(
                    project_points(np.asarray(points), view, projection, width_px, height_px),
                    role,
                    width_px,
                    height_px,
                    device_ratio,
                    style,
                )
            )
    if not parts:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    return pixels_to_clip(np.concatenate(parts), width_px, height_px)


def _handle_triangles(
    projected: ProjectedPoints,
    role: ShapeRole,
    width_px: int,
    height_px: int,
    device_ratio: float,
    style: OverlayStyle,
) -> list[np.ndarray]:
    is_active: bool = role is ShapeRole.ACTIVE_HANDLE
    radius_px: float = (
        style.active_radius_px if is_active else style.handle_radius_px
    ) * device_ratio
    ring_inner_px: float = radius_px + style.active_ring_gap_px * device_ratio
    ring_width_px: float = style.active_ring_px * device_ratio
    margin_px: float = (
        ring_inner_px + ring_width_px if is_active else radius_px
    ) + style.feather_px
    centres: np.ndarray = _visible_marker_centres(projected, width_px, height_px, margin_px)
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


def _visible_marker_centres(
    projected: ProjectedPoints, width_px: int, height_px: int, margin_px: float
) -> np.ndarray:
    limits: np.ndarray = np.array([width_px, height_px]) + margin_px
    inside: np.ndarray = ((projected.pixels >= -margin_px) & (projected.pixels <= limits)).all(axis=1)
    return projected.pixels[inside & projected.is_within_clip_depth]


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
