"""Own Modern overlay tokens and screen geometry for the viewport renderers.
Qt and Direct3D drawing live in the renderer modules.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

PIXEL_AXES = 2
WORLD_AXES = 3
POLYLINE_MIN_POINTS = 2
HALF_RATIO = 0.5
UNFOCUSED_MARKER_OPACITY_RATIO = 0.25
FULL_CIRCLE_RADIANS: float = 2 * np.pi
QUARTER_TURN_RADIANS: float = np.pi * HALF_RATIO
# Rows store x, y, zero, ARGB bits, u, v. OpenGL offsets the ghost's local u
# to distinguish its analytic discs and ticks from ordinary triangles.
VERTEX_COLUMNS = 6
COLOUR_COLUMN = 3
UV_COLUMN = 4
GHOST_DISC_SHAPE = 1
GHOST_TICK_SHAPE = -1
GHOST_UV_STRIDE = 4
UNIT_QUAD_CORNERS = np.array(((-1, -1), (1, -1), (-1, 1), (1, 1)))
QUAD_CORNERS = 4
TRIANGLE_VERTICES = 3
ALPHA_SHIFT = 24
ALPHA_MAX = 255
RGB_MASK = 0x00FFFFFF
MITER_LIMIT_RATIO = 2.0
MIN_MITER_DIVISOR: float = 2 / MITER_LIMIT_RATIO**2
ORTHOGONAL_AXES = np.array([1, -1])
QUAD_TRIANGLE_INDICES = (0, 1, 2, 2, 1, 3)
STROKE_CORNER_COUNT = QUAD_CORNERS * 2
STROKE_TRIANGLE_INDICES: np.ndarray = np.array(
    ((0, 1, 2, 3), (0, 2, 4, 6), (1, 3, 5, 7))
)[:, QUAD_TRIANGLE_INDICES]
FEATHER_OPAQUE_VERTICES: np.ndarray = np.array((True, True, False, False, True, False))
ROUND_CAP_SEGMENTS = 12
SHORT_DASH_CAP_SEGMENTS = 4
ROUND_CAP_ANGLES: np.ndarray = np.linspace(
    -QUARTER_TURN_RADIANS, QUARTER_TURN_RADIANS, ROUND_CAP_SEGMENTS + 1
)
SHORT_DASH_CAP_ANGLES: np.ndarray = np.linspace(
    -QUARTER_TURN_RADIANS, QUARTER_TURN_RADIANS, SHORT_DASH_CAP_SEGMENTS + 1
)
ROUND_CAP_COSINES: np.ndarray = np.cos(ROUND_CAP_ANGLES)[:, None]
ROUND_CAP_SINES: np.ndarray = np.sin(ROUND_CAP_ANGLES)[:, None]
SHORT_DASH_CAP_COSINES: np.ndarray = np.cos(SHORT_DASH_CAP_ANGLES)[:, None]
SHORT_DASH_CAP_SINES: np.ndarray = np.sin(SHORT_DASH_CAP_ANGLES)[:, None]
DISC_SEGMENTS = ROUND_CAP_SEGMENTS * 2
SMALL_MARK_DISC_SEGMENTS = 8
DISC_ANGLES: np.ndarray = np.linspace(0, FULL_CIRCLE_RADIANS, DISC_SEGMENTS + 1)
DISC_DIRECTIONS: np.ndarray = np.column_stack((np.cos(DISC_ANGLES), np.sin(DISC_ANGLES)))
for _geometry_template in (
    STROKE_TRIANGLE_INDICES,
    FEATHER_OPAQUE_VERTICES,
    ROUND_CAP_ANGLES,
    SHORT_DASH_CAP_ANGLES,
    ROUND_CAP_COSINES,
    ROUND_CAP_SINES,
    SHORT_DASH_CAP_COSINES,
    SHORT_DASH_CAP_SINES,
    DISC_ANGLES,
    DISC_DIRECTIONS,
):
    _geometry_template.flags.writeable = False
MAX_PROJECTABLE_COORDINATE_PX = 1e12
CLIP_DEPTH_COLUMN = 2
CLIP_W_COLUMN = 3

OverlayStyleName = Literal["modern", "legacy"]


@dataclass(frozen=True)
class OverlayStyle:
    line_px: float = 2.5
    spline_line_px: float = 3.0
    outline_px: float = 1.5
    outline_argb: int = 0xB3101418
    feather_px: float = 1.0
    handle_radius_px: float = 6.5
    handle_rim_px: float = 2.5
    active_radius_px: float = 9.0
    active_ring_gap_px: float = 6.0
    active_ring_px: float = 2.5
    ghost_radius_px: float = 4.0
    ghost_tick_px: float = 6.0
    ghost_opacity_ratio: float = 0.65
    placed_guide_opacity_ratio: float = 0.4
    brush_fill_ratio: float = 0.10
    brush_dot_px: float = 2.5
    brush_dash_px: float = 6.0
    brush_dash_gap_px: float = 8.0
    # Overlapping rings stack their fills; 8% keeps a large selection's row readable (18% hid it in the spline re-film).
    selection_fill_ratio: float = 0.08
    outside_dim_ratio: float = 0.38
    neutral_argb: int = 0xFFFFFFFF
    active_argb: int = 0xFFFFB020
    error_argb: int = 0xFFFF4040
    zone_paint_argb: int = 0xFF40FF40


MODERN_STYLE = OverlayStyle()


@dataclass(frozen=True)
class _StrokeLayers:
    widths_px: np.ndarray
    feather_widths_px: np.ndarray
    colours: np.ndarray
    feather_colours: np.ndarray


def _build_stroke_layers(
    half_width_px: float, argb: int, style: OverlayStyle
) -> _StrokeLayers:
    widths_px: np.ndarray = np.array((half_width_px + style.outline_px, half_width_px))
    colours: np.ndarray = np.array((style.outline_argb, argb), dtype=np.uint32)
    feather_colours: np.ndarray = np.where(
        FEATHER_OPAQUE_VERTICES, colours[:, None], (colours & RGB_MASK)[:, None]
    )
    return _StrokeLayers(widths_px, widths_px + style.feather_px, colours, feather_colours)


_GROUND_HALF_WIDTH_PX: float = MODERN_STYLE.line_px * HALF_RATIO
_GROUND_STROKE_LAYERS: _StrokeLayers = _build_stroke_layers(
    _GROUND_HALF_WIDTH_PX, MODERN_STYLE.neutral_argb, MODERN_STYLE
)
_GROUND_STROKE_LAYERS.widths_px.flags.writeable = False
_GROUND_STROKE_LAYERS.feather_widths_px.flags.writeable = False
_GROUND_STROKE_LAYERS.colours.flags.writeable = False
_GROUND_STROKE_LAYERS.feather_colours.flags.writeable = False


@dataclass(frozen=True)
class ProjectedPoints:
    pixels: np.ndarray
    in_front: np.ndarray
    clip_positions: np.ndarray | None = None

    @property
    def is_past_near_plane(self) -> np.ndarray:
        clip: np.ndarray | None = self.clip_positions
        if clip is None:
            return self.in_front
        return self.in_front & (clip[:, CLIP_DEPTH_COLUMN] >= 0)

    @property
    def is_within_clip_depth(self) -> np.ndarray:
        clip: np.ndarray | None = self.clip_positions
        if clip is None:
            return self.in_front
        return self.is_past_near_plane & (
            clip[:, CLIP_DEPTH_COLUMN] <= clip[:, CLIP_W_COLUMN]
        )


def validate_overlay_style(name: str) -> OverlayStyleName:
    if name == "modern" or name == "legacy":
        return name
    raise ValueError(f"Unknown overlay style: {name!r}")


def apply_opacity(argb: int, opacity_ratio: float) -> int:
    alpha: int = round(((argb >> ALPHA_SHIFT) & ALPHA_MAX) * opacity_ratio)
    return (argb & RGB_MASK) | (alpha << ALPHA_SHIFT)


def _ndc_to_pixels(xy: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    pixels: np.ndarray = np.empty_like(xy)
    pixels[..., 0] = (xy[..., 0] + 1) * (width_px * HALF_RATIO)
    pixels[..., 1] = (xy[..., 1] - 1) * (-height_px * HALF_RATIO)
    return pixels


def project_points(
    points_world: np.ndarray,
    view: np.ndarray,
    projection: np.ndarray,
    width_px: int,
    height_px: int,
) -> ProjectedPoints:
    # Use the renderer's row-vector matrix convention and keep precision near the camera plane.
    transform: np.ndarray = np.asarray(view, dtype=np.float64) @ projection
    clip: np.ndarray = points_world @ transform[:3] + transform[3]
    clip_w: np.ndarray = clip[:, CLIP_W_COLUMN]
    in_front: np.ndarray = (clip_w > 0) & np.isfinite(clip).all(axis=1)
    ndc: np.ndarray = np.zeros(clip[:, :PIXEL_AXES].shape)
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(
            clip[:, :PIXEL_AXES],
            clip_w[:, None],
            out=ndc,
            where=in_front[:, None],
        )
        pixels: np.ndarray = _ndc_to_pixels(ndc, width_px, height_px)
    in_front &= np.isfinite(pixels[:, 0]) & np.isfinite(pixels[:, 1])
    pixels[~in_front] = 0
    return ProjectedPoints(pixels, in_front, clip)


def clip_polyline_runs(
    projected: ProjectedPoints, width_px: int, height_px: int, margin_px: float
) -> tuple[np.ndarray, ...]:
    pixels: np.ndarray = projected.pixels
    if len(pixels) < POLYLINE_MIN_POINTS:
        return ()
    limits: np.ndarray = np.array([width_px, height_px]) + margin_px
    inside: np.ndarray = np.all((pixels >= -margin_px) & (pixels <= limits), axis=1)
    clip: np.ndarray | None = projected.clip_positions
    is_within_depth: np.ndarray = projected.is_within_clip_depth
    if inside.all() and is_within_depth.all():
        return (pixels,)
    # Very large quotients near w=0 lose subpixel precision even in float64.
    usable: np.ndarray = is_within_depth & np.all(
        abs(pixels) < MAX_PROJECTABLE_COORDINATE_PX, axis=1
    )
    bounded: np.ndarray = np.where(usable[:, None], pixels, 0)
    starts: np.ndarray = bounded[:-1].copy()
    ends: np.ndarray = bounded[1:].copy()
    can_project: np.ndarray = usable[:-1] & usable[1:]
    if clip is not None:
        is_finite: np.ndarray = np.isfinite(clip).all(axis=1)
        needs_clipping: np.ndarray = ~can_project & is_finite[:-1] & is_finite[1:]
        if needs_clipping.any():
            clipped_starts: np.ndarray
            clipped_ends: np.ndarray
            is_projectable: np.ndarray
            clipped_starts, clipped_ends, is_projectable = _clip_segments_to_frustum(
                clip[:-1][needs_clipping], clip[1:][needs_clipping], width_px, height_px, margin_px
            )
            starts[needs_clipping] = clipped_starts
            ends[needs_clipping] = clipped_ends
            can_project[needs_clipping] = is_projectable
    offsets: np.ndarray = ends - starts
    enter: np.ndarray
    leave: np.ndarray
    visible: np.ndarray
    enter, leave, visible = _clip_segments_to_viewport(
        starts, offsets, margin_px, limits, can_project
    )
    indices: np.ndarray = np.flatnonzero(visible)
    # Only consecutive segments meeting at an original inside point share a join.
    gaps: np.ndarray = (
        np.flatnonzero((np.diff(indices) != 1) | ~(inside & usable)[indices[1:]]) + 1
    )
    runs: list[np.ndarray] = []
    for run in np.split(indices, gaps):
        if not len(run):
            continue
        first, last = run[0], run[-1]
        clipped_start: np.ndarray = starts[first] + offsets[first] * enter[first]
        clipped_end: np.ndarray = starts[last] + offsets[last] * leave[last]
        runs.append(
            np.vstack((clipped_start, pixels[first + 1 : last + 1], clipped_end))
        )
    return tuple(runs)


def _clip_segments_to_viewport(
    starts: np.ndarray,
    offsets: np.ndarray,
    margin_px: float,
    limits: np.ndarray,
    can_project: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Parametric slab clipping intersects the x and y ranges of valid segment parameters.
    low: np.ndarray = np.full_like(offsets, -np.inf)
    high: np.ndarray = np.full_like(offsets, np.inf)
    moving: np.ndarray = offsets != 0
    np.divide(-margin_px - starts, offsets, out=low, where=moving)
    np.divide(limits - starts, offsets, out=high, where=moving)
    enter: np.ndarray = np.maximum(0, np.minimum(low, high).max(axis=1))
    leave: np.ndarray = np.minimum(1, np.maximum(low, high).min(axis=1))
    parallel_outside: np.ndarray = (
        ~moving & ((starts < -margin_px) | (starts > limits))
    ).any(axis=1)
    visible: np.ndarray = can_project & (enter < leave) & ~parallel_outside
    return enter, leave, visible


def _clip_segments_to_frustum(
    starts: np.ndarray,
    ends: np.ndarray,
    width_px: int,
    height_px: int,
    margin_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Both renderers use 0 <= z <= w. Pad the side planes for the band outline.
    side_x: float = 1 + margin_px / (width_px * HALF_RATIO)
    side_y: float = 1 + margin_px / (height_px * HALF_RATIO)
    endpoints: np.ndarray = np.stack((starts, ends), axis=1)
    visible: np.ndarray = np.ones(len(starts), dtype=bool)
    for axis, sign, w_factor in (
        (CLIP_DEPTH_COLUMN, 1, 0.0), (CLIP_DEPTH_COLUMN, -1, 1.0),
        (0, 1, side_x), (0, -1, side_x), (1, 1, side_y), (1, -1, side_y),
    ):
        scale: float = 1 + w_factor
        distances: np.ndarray = (
            (sign / scale) * endpoints[:, :, axis] + (w_factor / scale) * endpoints[:, :, CLIP_W_COLUMN]
        )
        outside: np.ndarray = distances < 0
        visible &= ~outside.all(axis=1)
        crosses: np.ndarray = visible & (outside[:, 0] != outside[:, 1])
        if not crosses.any():
            continue
        # Keep weights for both ends to avoid losing the smaller one to rounding.
        weights: np.ndarray = np.abs(distances[crosses, ::-1])
        weights /= weights.max(axis=1, keepdims=True)
        weights /= weights.sum(axis=1, keepdims=True)
        intersection: np.ndarray = (endpoints[crosses] * weights[:, :, None]).sum(axis=1)
        intersection[:, axis] = -sign * w_factor * intersection[:, CLIP_W_COLUMN]
        endpoints[crosses, outside[crosses, 1].astype(np.intp)] = intersection

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        clip_w: np.ndarray = endpoints[:, :, CLIP_W_COLUMN]
        ndc: np.ndarray = endpoints[:, :, :PIXEL_AXES] / clip_w[:, :, None]
        pixels: np.ndarray = _ndc_to_pixels(ndc, width_px, height_px)
    visible &= (clip_w > 0).all(axis=1)
    visible &= (abs(pixels) < MAX_PROJECTABLE_COORDINATE_PX).all(axis=(1, 2))
    pixels[~visible] = 0
    return pixels[:, 0], pixels[:, 1], visible


def _vertex_rows(pixels: np.ndarray, colours: np.ndarray | int) -> np.ndarray:
    rows: np.ndarray = np.zeros((pixels.size // PIXEL_AXES, VERTEX_COLUMNS), dtype=np.float32)
    rows[:, :PIXEL_AXES] = pixels.reshape(-1, PIXEL_AXES)
    # ARGB is packed into the vertex layout as raw bits, including IEEE NaN encodings.
    rows[:, COLOUR_COLUMN].view(np.uint32)[:] = np.asarray(
        colours, dtype=np.uint32
    ).ravel()
    return rows


def clip_polygon_at_plane(points: np.ndarray, distances: np.ndarray) -> np.ndarray:
    # The input omits the repeated closing vertex. Keep points at nonnegative
    # signed distances and add each crossing in perimeter order.
    if (distances >= 0).all():
        return points
    clipped: list[np.ndarray] = []
    previous: np.ndarray = points[-1]
    previous_distance: float = distances[-1]
    for point, distance in zip(points, distances):
        crosses_plane: bool = (
            min(previous_distance, distance) < 0 < max(previous_distance, distance)
        )
        if crosses_plane:
            fraction: float = previous_distance / (previous_distance - distance)
            clipped.append(previous + (point - previous) * fraction)
        if distance >= 0:
            clipped.append(point)
        previous, previous_distance = point, distance
    return np.asarray(clipped).reshape(-1, points.shape[1])


def clip_polygon_to_depth(
    projected: ProjectedPoints, width_px: int, height_px: int
) -> np.ndarray:
    # The closing edge is implicit while clipping. The fill closes along the
    # depth planes where the outline's visible segments end.
    clip: np.ndarray | None = projected.clip_positions
    assert clip is not None, "Polygon clipping requires homogeneous positions"
    vertices: np.ndarray = clip[:-1]
    if projected.is_within_clip_depth.all():
        return projected.pixels[:-1]
    if not np.isfinite(vertices).all():
        return np.empty((0, PIXEL_AXES))
    clipped: np.ndarray = clip_polygon_at_plane(vertices, vertices[:, CLIP_DEPTH_COLUMN])
    far_distance: np.ndarray = clipped[:, CLIP_W_COLUMN] - clipped[:, CLIP_DEPTH_COLUMN]
    clipped = clip_polygon_at_plane(clipped, far_distance)
    clip_w: np.ndarray = clipped[:, CLIP_W_COLUMN]
    if (clip_w <= 0).any():
        return np.empty((0, PIXEL_AXES))
    ndc: np.ndarray = clipped[:, :PIXEL_AXES] / clip_w[:, None]
    return _ndc_to_pixels(ndc, width_px, height_px)


def polygon_fill_triangles(pixels: np.ndarray, argb: int) -> np.ndarray:
    if len(pixels) < TRIANGLE_VERTICES:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    rows: np.ndarray = np.zeros(
        (len(pixels), TRIANGLE_VERTICES, VERTEX_COLUMNS), dtype=np.float32
    )
    positions: np.ndarray = rows[:, :, :PIXEL_AXES]
    positions[:, 0] = pixels.mean(axis=0)
    positions[:, 1] = pixels
    positions[:-1, -1] = pixels[1:]
    positions[-1, -1] = pixels[0]
    rows[:, :, COLOUR_COLUMN].view(np.uint32)[:] = argb
    return rows.reshape(-1, VERTEX_COLUMNS)


def dash_runs(pixels: np.ndarray, dash_px: float, gap_px: float, *, phase_px: float = 0.0) -> list[np.ndarray]:
    lengths: np.ndarray = np.hypot(*(np.diff(pixels[:, :PIXEL_AXES], axis=0).T))
    distances: np.ndarray = np.r_[0, np.cumsum(lengths)]
    runs: list[np.ndarray] = []
    period_px: float = dash_px + gap_px
    for unclipped_start_px in np.arange(-(phase_px % period_px), distances[-1], period_px):
        end_px: float = min(unclipped_start_px + dash_px, distances[-1])
        if end_px <= 0:
            continue
        start_px: float = max(0.0, unclipped_start_px)
        first, last = np.searchsorted(distances, (start_px, end_px))
        edges: np.ndarray = np.column_stack(
            [np.interp((start_px, end_px), distances, axis) for axis in pixels.T]
        )
        runs.append(np.vstack((edges[0], pixels[first:last], edges[-1])))
    return runs


def dashed_band_triangles(
    points: np.ndarray,
    argb: int,
    line_px: float,
    style: OverlayStyle,
    dash_px: float,
    gap_px: float,
) -> np.ndarray:
    # Short chords between arclength samples let the renderer batch every dash.
    chords: np.ndarray = points[1:, :PIXEL_AXES] - points[:-1, :PIXEL_AXES]
    distances: np.ndarray = np.empty(len(points))
    distances[0] = 0
    np.cumsum(np.hypot(*chords.T), out=distances[1:])
    starts_px: np.ndarray = np.arange(0, distances[-1], dash_px + gap_px)
    ends_px: np.ndarray = np.minimum(starts_px + dash_px, distances[-1])
    along_path: np.ndarray = np.empty((len(starts_px), POLYLINE_MIN_POINTS))
    along_path[:, 0], along_path[:, 1] = starts_px, ends_px
    endpoints: np.ndarray = np.empty((*along_path.shape, PIXEL_AXES))
    endpoints[:, :, 0] = np.interp(along_path, distances, points[:, 0])
    endpoints[:, :, 1] = np.interp(along_path, distances, points[:, 1])
    offsets: np.ndarray = endpoints[:, -1, :PIXEL_AXES] - endpoints[:, 0, :PIXEL_AXES]
    lengths_px: np.ndarray = np.hypot(*offsets.T)
    nonempty: np.ndarray = lengths_px > 0
    directions: np.ndarray = offsets[nonempty] / lengths_px[nonempty, None]
    centres: np.ndarray = endpoints[nonempty, :, :PIXEL_AXES]
    normals: np.ndarray = directions[:, ::-1] * ORTHOGONAL_AXES
    sides: np.ndarray = np.stack((normals, -normals), axis=1)
    end_cap_directions: np.ndarray = (
        directions[:, None] * SHORT_DASH_CAP_COSINES
        + normals[:, None] * SHORT_DASH_CAP_SINES
    )
    cap_directions: np.ndarray = np.stack(
        (-end_cap_directions, end_cap_directions), axis=1
    ).reshape(
        -1, SHORT_DASH_CAP_SEGMENTS + 1, PIXEL_AXES
    )
    path: _BandPath = _BandPath(
        centres[:, 0], centres[:, 1], sides, sides,
        centres.reshape(-1, PIXEL_AXES), cap_directions,
        centres[:0, 0], cap_directions[:0],
    )
    return _stroke_rows(path, line_px * HALF_RATIO, argb, style)


def _quad_rows(corners: np.ndarray, argb: int, outer_argb: int) -> np.ndarray:
    colours: np.ndarray = np.array(
        [argb, argb, outer_argb, outer_argb], dtype=np.uint32
    )
    return _vertex_rows(
        corners[:, QUAD_TRIANGLE_INDICES],
        np.broadcast_to(
            colours[list(QUAD_TRIANGLE_INDICES)],
            (len(corners), len(QUAD_TRIANGLE_INDICES)),
        ),
    )


def _arc_rows(
    centres_px: np.ndarray,
    directions: np.ndarray,
    inner_px: float,
    outer_px: float,
    argb: int,
    outer_argb: int,
) -> np.ndarray:
    outer: np.ndarray = centres_px[:, None] + directions * outer_px
    if inner_px == 0:
        # A fan has one triangle per step. The other triangle of each quad
        # would have two vertices at the centre and cover no pixels.
        rows: np.ndarray = np.zeros(
            (len(outer), outer.shape[1] - 1, TRIANGLE_VERTICES, VERTEX_COLUMNS),
            dtype=np.float32,
        )
        rows[:, :, 0, :PIXEL_AXES] = outer[:, :-1]
        rows[:, :, 1, :PIXEL_AXES] = centres_px[:, None]
        rows[:, :, 2, :PIXEL_AXES] = outer[:, 1:]
        rows[:, :, :, COLOUR_COLUMN].view(np.uint32)[:] = (outer_argb, argb, outer_argb)
        return rows.reshape(-1, VERTEX_COLUMNS)
    inner: np.ndarray = centres_px[:, None] + directions * inner_px
    rows = np.zeros(
        (len(outer), outer.shape[1] - 1, len(QUAD_TRIANGLE_INDICES), VERTEX_COLUMNS),
        dtype=np.float32,
    )
    positions: np.ndarray = rows[:, :, :, :PIXEL_AXES]
    positions[:, :, 0] = inner[:, :-1]
    positions[:, :, 1] = inner[:, 1:]
    positions[:, :, 2] = outer[:, :-1]
    positions[:, :, 3] = outer[:, :-1]
    positions[:, :, 4] = inner[:, 1:]
    positions[:, :, 5] = outer[:, 1:]
    rows[:, :, :, COLOUR_COLUMN].view(np.uint32)[:] = (
        argb, argb, outer_argb, outer_argb, argb, outer_argb
    )
    return rows.reshape(-1, VERTEX_COLUMNS)


@dataclass(frozen=True)
class _BandPath:
    segment_starts_px: np.ndarray
    segment_ends_px: np.ndarray
    start_offsets: np.ndarray
    end_offsets: np.ndarray
    cap_centres_px: np.ndarray
    cap_directions: np.ndarray
    bevel_centres_px: np.ndarray
    bevel_directions: np.ndarray


def _build_band_path(pixels: np.ndarray, directions: np.ndarray) -> _BandPath:
    normals: np.ndarray = directions[:, ::-1] * ORTHOGONAL_AXES
    normal_products: np.ndarray = normals[:-1] * normals[1:]
    normal_dot: np.ndarray = normal_products[:, 0] + normal_products[:, 1]
    miter_divisor: np.ndarray = 1 + normal_dot
    # Use a bevel when the miter would extend past MITER_LIMIT_RATIO times the stroke half-width.
    is_miter: np.ndarray = miter_divisor >= MIN_MITER_DIVISOR
    bevel_indices: np.ndarray = np.flatnonzero(~is_miter)
    starts: np.ndarray
    ends: np.ndarray
    bevel_directions: np.ndarray
    if len(bevel_indices):
        # An outside bevel has a different offset on either side of its join.
        starts, ends, bevel_directions = _build_bevels(
            normals, directions, is_miter, miter_divisor, bevel_indices,
        )
    else:
        joined_normals: np.ndarray = np.empty((len(pixels), PIXEL_AXES))
        joined_normals[0], joined_normals[-1] = normals[0], normals[-1]
        joined_normals[1:-1] = (normals[:-1] + normals[1:]) / miter_divisor[:, None]
        offsets: np.ndarray = np.stack((joined_normals, -joined_normals), axis=1)
        starts, ends = offsets[:-1], offsets[1:]
        bevel_directions = offsets[:0]
    tangents: np.ndarray = np.stack((-directions[0], directions[-1]))
    cap_normals: np.ndarray = tangents[:, ::-1] * ORTHOGONAL_AXES
    cap_directions: np.ndarray = (
        tangents[:, None] * ROUND_CAP_COSINES + cap_normals[:, None] * ROUND_CAP_SINES
    )
    return _BandPath(
        pixels[:-1], pixels[1:], starts, ends, pixels[[0, -1]], cap_directions,
        pixels[bevel_indices + 1], bevel_directions,
    )


def _build_bevels(
    normals: np.ndarray,
    directions: np.ndarray,
    is_miter: np.ndarray,
    miter_divisor: np.ndarray,
    bevel_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts: np.ndarray = np.stack((normals, -normals), axis=1)
    ends: np.ndarray = starts.copy()
    miters: np.ndarray = (
        normals[:-1][is_miter] + normals[1:][is_miter]
    ) / miter_divisor[is_miter, None]
    ends[:-1][is_miter] = np.stack((miters, -miters), axis=1)
    starts[1:][is_miter] = ends[:-1][is_miter]
    turn_products: np.ndarray = directions[bevel_indices] * normals[bevel_indices + 1]
    turns: np.ndarray = turn_products[:, 0] + turn_products[:, 1]
    inner_sides: np.ndarray = (turns >= 0).astype(int)
    outer_sides: np.ndarray = 1 - inner_sides
    bevel_directions: np.ndarray = np.stack(
        (ends[bevel_indices, outer_sides], starts[bevel_indices + 1, outer_sides]),
        axis=1,
    )
    return starts, ends, bevel_directions


def _stroke_rows(
    path: _BandPath, half_width_px: float, argb: int, style: OverlayStyle
) -> np.ndarray:
    # The outline and the core have the same topology. Write them together
    # while keeping the entire outline under the core in draw order.
    is_default_width: bool = (
        style is MODERN_STYLE and half_width_px == _GROUND_HALF_WIDTH_PX
    )
    layers: _StrokeLayers = _GROUND_STROKE_LAYERS
    if not is_default_width or argb != MODERN_STYLE.neutral_argb:
        layers = _build_stroke_layers(half_width_px, argb, style)
    body_count: int = len(path.segment_starts_px) * STROKE_TRIANGLE_INDICES.size
    cap_steps: int = len(path.cap_centres_px) * (path.cap_directions.shape[1] - 1)
    bevel_steps: int = len(path.bevel_centres_px)
    arc_vertices: int = TRIANGLE_VERTICES + len(QUAD_TRIANGLE_INDICES)
    cap_end: int = body_count + cap_steps * arc_vertices
    row_count: int = cap_end + bevel_steps * arc_vertices
    rows: np.ndarray = np.zeros(
        (len(layers.widths_px), row_count, VERTEX_COLUMNS), dtype=np.float32
    )
    _write_stroke_body(rows[:, :body_count], path, layers)
    _write_stroke_arcs(
        rows[:, body_count:cap_end], path.cap_centres_px, path.cap_directions,
        layers,
    )
    if bevel_steps:
        _write_stroke_arcs(
            rows[:, cap_end:], path.bevel_centres_px, path.bevel_directions,
            layers,
        )
    return rows.reshape(-1, VERTEX_COLUMNS)


def _write_stroke_body(
    rows: np.ndarray,
    path: _BandPath,
    layers: _StrokeLayers,
) -> None:
    normal_scale: np.ndarray = layers.widths_px[:, None, None, None]
    feather_scale: np.ndarray = layers.feather_widths_px[:, None, None, None]
    starts: np.ndarray = path.segment_starts_px[:, None]
    ends: np.ndarray = path.segment_ends_px[:, None]
    corners: np.ndarray = np.empty(
        (len(layers.widths_px), len(starts), STROKE_CORNER_COUNT, PIXEL_AXES),
        dtype=np.float32,
    )
    np.add(starts, path.start_offsets * normal_scale, out=corners[:, :, :2])
    np.add(ends, path.end_offsets * normal_scale, out=corners[:, :, 2:4])
    np.add(starts, path.start_offsets * feather_scale, out=corners[:, :, 4:6])
    np.add(ends, path.end_offsets * feather_scale, out=corners[:, :, 6:])
    # The body is laid out by layer, then strip, then segments of six vertices.
    body: np.ndarray = rows.reshape(
        len(layers.widths_px), len(STROKE_TRIANGLE_INDICES), len(starts),
        len(QUAD_TRIANGLE_INDICES), VERTEX_COLUMNS,
    )
    body[..., :PIXEL_AXES] = np.take(
        corners, STROKE_TRIANGLE_INDICES, axis=2
    ).transpose(0, 2, 1, 3, 4)
    packed: np.ndarray = body[..., COLOUR_COLUMN].view(np.uint32)
    packed[:, 0] = layers.colours[:, None, None]
    packed[:, 1:] = layers.feather_colours[:, None, None]


def _write_stroke_arcs(
    rows: np.ndarray,
    centres_px: np.ndarray,
    directions: np.ndarray,
    layers: _StrokeLayers,
) -> None:
    steps: int = directions.shape[1] - 1
    fan_end: int = len(centres_px) * steps * TRIANGLE_VERTICES
    fan: np.ndarray = rows[:, :fan_end].reshape(
        len(layers.widths_px), len(centres_px), steps, TRIANGLE_VERTICES, VERTEX_COLUMNS
    )
    feather: np.ndarray = rows[:, fan_end:].reshape(
        len(layers.widths_px), len(centres_px), steps, len(QUAD_TRIANGLE_INDICES), VERTEX_COLUMNS
    )
    core: np.ndarray = centres_px[:, None] + directions * layers.widths_px[:, None, None, None]
    outer: np.ndarray = (
        centres_px[:, None] + directions * layers.feather_widths_px[:, None, None, None]
    )
    fan[..., 0, :PIXEL_AXES] = core[:, :, :-1]
    fan[..., 1, :PIXEL_AXES] = centres_px[:, None]
    fan[..., 2, :PIXEL_AXES] = core[:, :, 1:]
    fan[..., COLOUR_COLUMN].view(np.uint32)[:] = layers.colours[:, None, None, None]
    feather[..., 0, :PIXEL_AXES] = core[:, :, :-1]
    feather[..., 1, :PIXEL_AXES] = core[:, :, 1:]
    feather[..., 2, :PIXEL_AXES] = outer[:, :, :-1]
    feather[..., 3, :PIXEL_AXES] = outer[:, :, :-1]
    feather[..., 4, :PIXEL_AXES] = core[:, :, 1:]
    feather[..., 5, :PIXEL_AXES] = outer[:, :, 1:]
    feather[..., COLOUR_COLUMN].view(np.uint32)[:] = layers.feather_colours[:, None, None]


def band_triangles(
    pixels: np.ndarray, argb: int, width_px: float, style: OverlayStyle
) -> np.ndarray:
    if len(pixels) < POLYLINE_MIN_POINTS:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    offsets: np.ndarray = pixels[1:] - pixels[:-1]
    lengths: np.ndarray = np.hypot(offsets[:, 0], offsets[:, 1])
    has_length: np.ndarray = lengths > 0
    if not has_length.all():
        if not has_length.any():
            return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
        pixels = pixels[np.concatenate(([True], has_length))]
        offsets = offsets[has_length]
        lengths = lengths[has_length]
    path: _BandPath = _build_band_path(pixels, offsets / lengths[:, None])
    return _stroke_rows(path, width_px * HALF_RATIO, argb, style)


def _circle_directions(count: int, segments: int) -> np.ndarray:
    directions: np.ndarray = DISC_DIRECTIONS
    if segments != DISC_SEGMENTS:
        angles: np.ndarray = np.linspace(0, FULL_CIRCLE_RADIANS, segments + 1)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
    return np.broadcast_to(directions, (count, segments + 1, PIXEL_AXES))


def disc_triangles(
    centres_px: np.ndarray,
    radius_px: float,
    fill_argb: int,
    rim_argb: int,
    rim_px: float,
    segments: int,
    *,
    feather_px: float = MODERN_STYLE.feather_px,
) -> np.ndarray:
    directions: np.ndarray = _circle_directions(len(centres_px), segments)
    fill_radius_px: float = max(0, radius_px - rim_px)
    fill: np.ndarray = _arc_rows(
        centres_px, directions, 0, fill_radius_px, fill_argb, fill_argb
    )
    feather: np.ndarray = _arc_rows(
        centres_px, directions, radius_px, radius_px + feather_px, rim_argb, rim_argb & RGB_MASK
    )
    if fill_radius_px == radius_px:
        return np.concatenate((fill, feather))
    rim: np.ndarray = _arc_rows(
        centres_px, directions, fill_radius_px, radius_px, rim_argb, rim_argb
    )
    return np.concatenate((fill, rim, feather))


def ring_triangles(
    centres_px: np.ndarray,
    inner_px: float,
    width_px: float,
    argb: int,
    feather_px: float,
) -> np.ndarray:
    directions: np.ndarray = _circle_directions(len(centres_px), DISC_SEGMENTS)
    outer_px: float = inner_px + width_px
    transparent_argb: int = argb & RGB_MASK
    return np.concatenate(
        (
            _arc_rows(
                centres_px,
                directions,
                inner_px - feather_px,
                inner_px,
                transparent_argb,
                argb,
            ),
            _arc_rows(centres_px, directions, inner_px, outer_px, argb, argb),
            _arc_rows(
                centres_px,
                directions,
                outer_px,
                outer_px + feather_px,
                argb,
                transparent_argb,
            ),
        )
    )


def tick_triangles(
    starts_px: np.ndarray,
    directions: np.ndarray,
    length_px: float,
    width_px: float,
    argb: int,
    feather_px: float,
) -> np.ndarray:
    normal: np.ndarray = directions[:, ::-1] * ORTHOGONAL_AXES
    ends_px: np.ndarray = starts_px + directions * length_px
    side: np.ndarray = normal * (width_px * HALF_RATIO)
    inner: np.ndarray = np.stack(
        (starts_px + side, ends_px + side, ends_px - side, starts_px - side), axis=1
    )
    along: np.ndarray = directions * feather_px
    across: np.ndarray = normal * feather_px
    outer: np.ndarray = inner + np.stack(
        (across - along, across + along, along - across, -along - across), axis=1
    )
    edges: np.ndarray = np.stack(
        (inner, np.roll(inner, -1, axis=1), outer, np.roll(outer, -1, axis=1)), axis=2
    )
    return np.concatenate(
        (
            _quad_rows(inner[:, (0, 1, 3, 2)], argb, argb),
            _quad_rows(
                edges.reshape(-1, QUAD_CORNERS, PIXEL_AXES), argb, argb & RGB_MASK
            ),
        )
    )


def analytic_ghost_rows(
    corners: np.ndarray, argb: int, shape: int
) -> np.ndarray:
    rows: np.ndarray = _quad_rows(corners, argb, argb)
    rows[:, UV_COLUMN:] = np.tile(
        UNIT_QUAD_CORNERS[list(QUAD_TRIANGLE_INDICES)], (len(corners), 1)
    )
    rows[:, UV_COLUMN] += shape * GHOST_UV_STRIDE
    return rows


def pixels_to_clip(rows: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    clip: np.ndarray = rows.copy()
    convert_rows_to_clip(clip, width_px, height_px)
    return clip


def convert_rows_to_clip(rows: np.ndarray, width_px: int, height_px: int) -> None:
    # Convert each column without allocating an interleaved float64 matrix.
    x_clip: np.ndarray = np.divide(rows[:, 0], width_px * HALF_RATIO, dtype=np.float64)
    y_clip: np.ndarray = np.divide(rows[:, 1], height_px * HALF_RATIO, dtype=np.float64)
    np.subtract(x_clip, 1, out=rows[:, 0])
    np.subtract(1, y_clip, out=rows[:, 1])
