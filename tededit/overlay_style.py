"""Own Modern overlay tokens and screen geometry for the viewport renderers.
Qt and Direct3D drawing live in the renderer modules.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

PIXEL_AXES = 2
POLYLINE_MIN_POINTS = 2
HALF_RATIO = 0.5
FULL_CIRCLE_RADIANS: float = 2 * np.pi
QUARTER_TURN_RADIANS: float = np.pi * HALF_RATIO
# Rows store x, y, shape code in the z slot, ARGB bits, u, v. The OpenGL ghost
# shader (_SCREEN_OVERLAY_FRAGMENT in ui/terrain3d.py) reads GHOST_DISC_SHAPE and GHOST_TICK_SHAPE.
VERTEX_COLUMNS = 6
COLOUR_COLUMN = 3
UV_COLUMN = 4
GHOST_SHAPE_COLUMN = 2
GHOST_DISC_SHAPE = 1
GHOST_TICK_SHAPE = -1
UNIT_QUAD_CORNERS = np.array(((-1, -1), (1, -1), (-1, 1), (1, 1)))
QUAD_CORNERS = 4
ALPHA_SHIFT = 24
ALPHA_MAX = 255
RGB_MASK = 0x00FFFFFF
MITER_LIMIT_RATIO = 2.0
MIN_MITER_DIVISOR: float = 2 / MITER_LIMIT_RATIO**2
ORTHOGONAL_AXES = np.array([1, -1])
QUAD_TRIANGLE_INDICES = (0, 1, 2, 2, 1, 3)
ROUND_CAP_SEGMENTS = 12
DISC_SEGMENTS = ROUND_CAP_SEGMENTS * 2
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
    ghost_opacity_ratio: float = 0.35
    placed_guide_opacity_ratio: float = 0.4
    brush_fill_ratio: float = 0.10
    selection_fill_ratio: float = 0.18
    outside_dim_ratio: float = 0.38
    neutral_argb: int = 0xFFFFFFFF
    active_argb: int = 0xFFFFB020
    error_argb: int = 0xFFFF4040


MODERN_STYLE = OverlayStyle()


@dataclass(frozen=True)
class ProjectedPoints:
    pixels: np.ndarray
    depth: np.ndarray
    in_front: np.ndarray
    clip_positions: np.ndarray | None = None


def validate_overlay_style(name: str) -> OverlayStyleName:
    if name == "modern" or name == "legacy":
        return name
    raise ValueError(f"Unknown overlay style: {name!r}")


def apply_opacity(argb: int, opacity_ratio: float) -> int:
    alpha: int = round(((argb >> ALPHA_SHIFT) & ALPHA_MAX) * opacity_ratio)
    return (argb & RGB_MASK) | (alpha << ALPHA_SHIFT)


def _convert_viewport_xy(
    xy: np.ndarray, width_px: int, height_px: int, *, to_clip: bool
) -> np.ndarray:
    clip_scale_px: tuple[float, float] = (width_px * HALF_RATIO, -height_px * HALF_RATIO)
    clip_origin: tuple[int, int] = (-1, 1)
    if to_clip:
        return xy / clip_scale_px + clip_origin
    return (xy - clip_origin) * clip_scale_px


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
    in_front: np.ndarray = (clip[:, CLIP_W_COLUMN] > 0) & np.isfinite(clip).all(axis=1)
    depth_and_position: np.ndarray = np.zeros_like(clip[:, :3])
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(
            clip[:, :CLIP_W_COLUMN],
            clip[:, CLIP_W_COLUMN, None],
            out=depth_and_position,
            where=in_front[:, None],
        )
        pixels: np.ndarray = _convert_viewport_xy(
            depth_and_position[:, :PIXEL_AXES], width_px, height_px, to_clip=False
        )
    in_front &= np.isfinite(pixels).all(axis=1) & np.isfinite(depth_and_position[:, 2])
    pixels[~in_front] = 0
    depth_and_position[~in_front] = 0
    return ProjectedPoints(
        pixels, depth_and_position[:, CLIP_DEPTH_COLUMN], in_front, clip
    )


def clip_polyline_runs(
    projected: ProjectedPoints, width_px: int, height_px: int, margin_px: float
) -> tuple[np.ndarray, ...]:
    pixels: np.ndarray = projected.pixels
    if len(pixels) < POLYLINE_MIN_POINTS:
        return ()
    limits: np.ndarray = np.array([width_px, height_px]) + margin_px
    inside: np.ndarray = np.all((pixels >= -margin_px) & (pixels <= limits), axis=1)
    clip: np.ndarray | None = projected.clip_positions
    past_near_plane: np.ndarray = projected.in_front
    if clip is not None:
        past_near_plane = past_near_plane & (clip[:, CLIP_DEPTH_COLUMN] >= 0)
    if inside.all() and past_near_plane.all():
        return (pixels,)
    # Very large quotients near w=0 lose subpixel precision even in float64.
    usable: np.ndarray = past_near_plane & np.all(
        abs(pixels) < MAX_PROJECTABLE_COORDINATE_PX, axis=1
    )
    bounded: np.ndarray = np.where(usable[:, None], pixels, 0)
    starts: np.ndarray = bounded[:-1].copy()
    ends: np.ndarray = bounded[1:].copy()
    can_project: np.ndarray = usable[:-1] & usable[1:]
    if clip is not None:
        _clip_segment_endpoints_at_near(
            clip, usable, starts, ends, can_project, width_px, height_px
        )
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


def _clip_segment_endpoints_at_near(
    clip: np.ndarray,
    usable: np.ndarray,
    starts_px: np.ndarray,
    ends_px: np.ndarray,
    can_project: np.ndarray,
    width_px: int,
    height_px: int,
) -> None:
    # Both renderers use the D3D projection, whose homogeneous near plane is z=0.
    depth: np.ndarray = clip[:, CLIP_DEPTH_COLUMN]
    outside_near: np.ndarray = (depth < 0) & np.isfinite(clip).all(axis=1)
    enters_near: np.ndarray = outside_near[:-1] & usable[1:]
    leaves_near: np.ndarray = usable[:-1] & outside_near[1:]
    crosses_near: np.ndarray = enters_near | leaves_near
    if not crosses_near.any():
        return
    starts: np.ndarray = clip[:-1][crosses_near]
    ends: np.ndarray = clip[1:][crosses_near]
    start_depth: np.ndarray = depth[:-1][crosses_near]
    end_depth: np.ndarray = depth[1:][crosses_near]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        fraction: np.ndarray = start_depth / (start_depth - end_depth)
        intersections: np.ndarray = starts + (ends - starts) * fraction[:, None]
        clip_w: np.ndarray = intersections[:, CLIP_W_COLUMN]
        ndc: np.ndarray = intersections[:, :PIXEL_AXES] / clip_w[:, None]
        pixels: np.ndarray = _convert_viewport_xy(ndc, width_px, height_px, to_clip=False)
    is_projectable: np.ndarray = (clip_w > 0) & (
        abs(pixels) < MAX_PROJECTABLE_COORDINATE_PX
    ).all(axis=1)
    intersections_px: np.ndarray = np.where(is_projectable[:, None], pixels, 0)
    starts_px[enters_near] = intersections_px[enters_near[crosses_near]]
    ends_px[leaves_near] = intersections_px[leaves_near[crosses_near]]
    can_project[crosses_near] = is_projectable


def _vertex_rows(pixels: np.ndarray, colours: np.ndarray | int) -> np.ndarray:
    rows: np.ndarray = np.zeros((pixels.size // PIXEL_AXES, VERTEX_COLUMNS), dtype=np.float32)
    rows[:, :PIXEL_AXES] = pixels.reshape(-1, PIXEL_AXES)
    # ARGB is packed into the vertex layout as raw bits, including IEEE NaN encodings.
    rows[:, COLOUR_COLUMN].view(np.uint32)[:] = np.asarray(
        colours, dtype=np.uint32
    ).ravel()
    return rows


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
    inner: np.ndarray = centres_px[:, None] + directions * inner_px
    outer: np.ndarray = centres_px[:, None] + directions * outer_px
    corners: np.ndarray = np.stack(
        (inner[:, :-1], inner[:, 1:], outer[:, :-1], outer[:, 1:]), axis=2
    )
    return _quad_rows(corners.reshape(-1, QUAD_CORNERS, PIXEL_AXES), argb, outer_argb)


@dataclass(frozen=True)
class _BandPath:
    pixels: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    cap_directions: np.ndarray
    bevel_indices: np.ndarray
    bevel_directions: np.ndarray


def _build_band_path(pixels: np.ndarray, directions: np.ndarray) -> _BandPath:
    normals: np.ndarray = directions[:, ::-1] * ORTHOGONAL_AXES
    starts: np.ndarray = np.stack((normals, -normals), axis=1)
    ends: np.ndarray = starts.copy()
    normal_dot: np.ndarray = np.sum(normals[:-1] * normals[1:], axis=1)
    miter_divisor: np.ndarray = 1 + normal_dot
    # Use a bevel when the miter would extend past MITER_LIMIT_RATIO times the stroke half-width.
    is_miter: np.ndarray = miter_divisor >= MIN_MITER_DIVISOR
    miters: np.ndarray = (
        normals[:-1][is_miter] + normals[1:][is_miter]
    ) / miter_divisor[is_miter, None]
    ends[:-1][is_miter] = np.stack((miters, -miters), axis=1)
    starts[1:][is_miter] = ends[:-1][is_miter]
    bevel_indices: np.ndarray = np.flatnonzero(~is_miter)
    turn: np.ndarray = np.sum(directions[:-1] * normals[1:], axis=1)[bevel_indices]
    inner_sides: np.ndarray = (turn >= 0).astype(int)
    outer_sides: np.ndarray = 1 - inner_sides
    bevel_directions: np.ndarray = np.stack(
        (ends[bevel_indices, outer_sides], starts[bevel_indices + 1, outer_sides]),
        axis=1,
    )
    tangents: np.ndarray = np.stack((-directions[0], directions[-1]))
    angles: np.ndarray = np.linspace(
        -QUARTER_TURN_RADIANS, QUARTER_TURN_RADIANS, ROUND_CAP_SEGMENTS + 1
    )
    cap_normals: np.ndarray = tangents[:, ::-1] * ORTHOGONAL_AXES
    cap_directions: np.ndarray = (
        tangents[:, None] * np.cos(angles)[None, :, None]
        + cap_normals[:, None] * np.sin(angles)[None, :, None]
    )
    return _BandPath(
        pixels, starts, ends, cap_directions, bevel_indices + 1, bevel_directions
    )


def _band_layer(
    path: _BandPath, half_width_px: float, argb: int, feather_px: float
) -> np.ndarray:
    starts: np.ndarray = path.pixels[:-1, None] + path.starts * half_width_px
    ends: np.ndarray = path.pixels[1:, None] + path.ends * half_width_px
    outer_width_px: float = half_width_px + feather_px
    outer_starts: np.ndarray = path.pixels[:-1, None] + path.starts * outer_width_px
    outer_ends: np.ndarray = path.pixels[1:, None] + path.ends * outer_width_px
    transparent_argb: int = argb & RGB_MASK
    caps_and_bevels: np.ndarray = np.concatenate(
        (
            _arc_rows(
                path.pixels[[0, -1]], path.cap_directions, 0, half_width_px, argb, argb
            ),
            _arc_rows(
                path.pixels[[0, -1]],
                path.cap_directions,
                half_width_px,
                outer_width_px,
                argb,
                transparent_argb,
            ),
            _arc_rows(
                path.pixels[path.bevel_indices],
                path.bevel_directions,
                0,
                half_width_px,
                argb,
                argb,
            ),
            _arc_rows(
                path.pixels[path.bevel_indices],
                path.bevel_directions,
                half_width_px,
                outer_width_px,
                argb,
                transparent_argb,
            ),
        )
    )
    return np.concatenate(
        (
            _quad_rows(np.concatenate((starts, ends), axis=1), argb, argb),
            _quad_rows(
                np.stack(
                    (starts[:, 0], ends[:, 0], outer_starts[:, 0], outer_ends[:, 0]),
                    axis=1,
                ),
                argb,
                transparent_argb,
            ),
            _quad_rows(
                np.stack(
                    (starts[:, 1], ends[:, 1], outer_starts[:, 1], outer_ends[:, 1]),
                    axis=1,
                ),
                argb,
                transparent_argb,
            ),
            caps_and_bevels,
        )
    )


def band_triangles(
    pixels: np.ndarray, argb: int, width_px: float, style: OverlayStyle
) -> np.ndarray:
    if len(pixels) < POLYLINE_MIN_POINTS:
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    offsets: np.ndarray = np.diff(pixels, axis=0)
    lengths: np.ndarray = np.hypot(offsets[:, 0], offsets[:, 1])
    has_length: np.ndarray = lengths > 0
    if not has_length.any():
        return np.empty((0, VERTEX_COLUMNS), dtype=np.float32)
    distinct_pixels: np.ndarray = pixels[np.concatenate(([True], has_length))]
    path: _BandPath = _build_band_path(
        distinct_pixels, offsets[has_length] / lengths[has_length, None]
    )
    half_width_px: float = width_px * HALF_RATIO
    return np.concatenate(
        (
            _band_layer(
                path,
                half_width_px + style.outline_px,
                style.outline_argb,
                style.feather_px,
            ),
            _band_layer(path, half_width_px, argb, style.feather_px),
        )
    )


def _circle_directions(count: int, segments: int) -> np.ndarray:
    angles: np.ndarray = np.linspace(0, FULL_CIRCLE_RADIANS, segments + 1)
    return np.broadcast_to(
        np.column_stack((np.cos(angles), np.sin(angles))),
        (count, segments + 1, PIXEL_AXES),
    )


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
    return np.concatenate(
        (
            _arc_rows(centres_px, directions, 0, fill_radius_px, fill_argb, fill_argb),
            _arc_rows(
                centres_px, directions, fill_radius_px, radius_px, rim_argb, rim_argb
            ),
            _arc_rows(
                centres_px,
                directions,
                radius_px,
                radius_px + feather_px,
                rim_argb,
                rim_argb & RGB_MASK,
            ),
        )
    )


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


def analytic_ghost_rows(corners: np.ndarray, argb: int, shape: int) -> np.ndarray:
    rows: np.ndarray = _quad_rows(corners, argb, argb)
    rows[:, GHOST_SHAPE_COLUMN] = shape
    rows[:, UV_COLUMN:] = np.tile(
        UNIT_QUAD_CORNERS[list(QUAD_TRIANGLE_INDICES)], (len(corners), 1)
    )
    return rows


def pixels_to_clip(rows: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    clip: np.ndarray = rows.copy()
    clip[:, :PIXEL_AXES] = _convert_viewport_xy(
        clip[:, :PIXEL_AXES], width_px, height_px, to_clip=True
    )
    return clip
