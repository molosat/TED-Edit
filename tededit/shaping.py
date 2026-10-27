"""Ramp and plateau geometry (W1), Qt-free.

Vertex (iy, ix) lies at world (ix * 20, iy * 20). A shape yields a ``Window``:
the clipped bounding box of every vertex it may change, a weight per vertex
and a world-unit target per vertex. ``blend`` turns it into int16 heights as
the height brushes do: ``old + w * (target - old)``, rounded and clamped, with
the clamp count reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from . import slope_rule

CELL = 20.0
PROFILES = ("linear", "s-curve")
MODES = ("both", "raise", "lower")
SURFACE_VERTICES = 4096    # the 3D predicted surface's sample budget (W1)


@dataclass(frozen=True)
class RampSpec:
    start: tuple[float, float]
    end: tuple[float, float]
    width: float
    side_falloff: float
    profile: str
    h0: float
    h1: float


@dataclass(frozen=True)
class PlateauSpec:
    polygon: tuple[tuple[float, float], ...]
    target: float
    border: float
    mode: str


@dataclass(frozen=True)
class ShapeOverlay:
    """A pending Ramp or Plateau as the views draw it (world units): the
    closed outline, the ramp end handles, the vertices marked Steep by the
    editor's slope rule and the mirrored outlines (live mirror)."""
    outline: tuple = ()
    handles: tuple = ()
    steep: tuple = ()
    images: tuple = ()
    surface: "PredictedSurface | None" = None   # the 3D views' predicted terrain


@dataclass(frozen=True, eq=False)
class PredictedSurface:
    """The heights a pending shape would write, sampled for the 3D preview:
    world x (nx,) and y (ny,) of the sampled vertices, their predicted world
    heights z (ny, nx) and the shape's weight there. Equality is identity,
    so a view rebuilds its mesh only for a new surface."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    weight: np.ndarray


@dataclass(frozen=True, eq=False)
class Window:
    rows: slice
    cols: slice
    weight: np.ndarray   # float32, the window's shape
    target: np.ndarray   # float64 world units, the window's shape


def _smoothstep_falloff(distance, falloff):
    """1 at distance <= 0, the brush ``smooth`` falloff down to 0 at ``falloff``."""
    if falloff <= 0:
        return (distance <= 0).astype(np.float64)
    t = np.clip(1.0 - np.maximum(distance, 0.0) / falloff, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _box(x0, x1, y0, y1, shape):
    """Vertex slices covering world [x0, x1] x [y0, y1], clipped; None if empty."""
    height, width = shape
    c0 = max(0, math.ceil(x0 / CELL))
    c1 = min(width, math.floor(x1 / CELL) + 1)
    r0 = max(0, math.ceil(y0 / CELL))
    r1 = min(height, math.floor(y1 / CELL) + 1)
    if c0 >= c1 or r0 >= r1:
        return None
    return slice(r0, r1), slice(c0, c1)


def _grid(rows, cols):
    x = np.arange(cols.start, cols.stop, dtype=np.float64)[None, :] * CELL
    y = np.arange(rows.start, rows.stop, dtype=np.float64)[:, None] * CELL
    return x, y


def _finite(*values):
    return all(math.isfinite(v) for v in values)


def ramp_window(spec: RampSpec, shape) -> Window | None:
    (sx, sy), (ex, ey) = spec.start, spec.end
    if not _finite(sx, sy, ex, ey, spec.width, spec.side_falloff, spec.h0, spec.h1):
        return None
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    if length < 1e-6 or spec.width <= 0 or spec.side_falloff < 0:
        return None
    reach = spec.width / 2 + spec.side_falloff
    corners = [(px + nx * s, py + ny * s) for px, py in ((sx, sy), (ex, ey))
               for nx, ny in ((-dy / length, dx / length),) for s in (-reach, reach)]
    xs, ys = zip(*corners)
    box = _box(min(xs), max(xs), min(ys), max(ys), shape)
    if box is None:
        return None
    rows, cols = box
    x, y = _grid(rows, cols)
    ux, uy = dx / length, dy / length
    along = (x - sx) * ux + (y - sy) * uy
    t = along / length
    lateral = np.abs((x - sx) * -uy + (y - sy) * ux)
    weight = _smoothstep_falloff(lateral - spec.width / 2, spec.side_falloff)
    weight = np.where((t >= 0) & (t <= 1), weight, 0.0)
    if not (weight > 0).any():
        return None
    tc = np.clip(t, 0.0, 1.0)
    p = tc if spec.profile == "linear" else tc * tc * (3 - 2 * tc)
    target = spec.h0 + (spec.h1 - spec.h0) * p
    return Window(rows, cols, weight.astype(np.float32), np.asarray(target, dtype=np.float64))


def _distinct(polygon):
    points = []
    for point in polygon:
        point = (float(point[0]), float(point[1]))
        if not points or point != points[-1]:
            points.append(point)
    while len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def inside_polygon(points, x, y):
    """Even-odd crossings, so a self-intersecting lasso works."""
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (x < xint)
    return inside


_inside = inside_polygon


def _segment_distance(points, x, y):
    best = np.full(np.broadcast(x, y).shape, np.inf)
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        sx, sy = x2 - x1, y2 - y1
        span = sx * sx + sy * sy
        t = 0.0 if span == 0 else np.clip(((x - x1) * sx + (y - y1) * sy) / span, 0.0, 1.0)
        best = np.minimum(best, np.hypot(x - (x1 + t * sx), y - (y1 + t * sy)))
    return best


def plateau_window(spec: PlateauSpec, shape) -> Window | None:
    points = _distinct(spec.polygon)
    if len(set(points)) < 3 or not _finite(spec.target, spec.border) or spec.border < 0:
        return None
    if not all(_finite(*p) for p in points):
        return None
    xs, ys = zip(*points)
    box = _box(min(xs) - spec.border, max(xs) + spec.border,
               min(ys) - spec.border, max(ys) + spec.border, shape)
    if box is None:
        return None
    rows, cols = box
    x, y = _grid(rows, cols)
    inside = inside_polygon(points, x, y)
    weight = np.where(inside, 1.0, _smoothstep_falloff(_segment_distance(points, x, y),
                                                       spec.border))
    if not (weight > 0).any():
        return None
    return Window(rows, cols, weight.astype(np.float32),
                  np.full(weight.shape, float(spec.target), dtype=np.float64))


def polygon_window(polygon, shape) -> Window | None:
    """The vertices inside ``polygon`` (even-odd) at weight 1, the rest 0:
    the polygon fills' window (X2). None under three distinct corners or off
    the map. Vertices on an edge follow the even-odd test alone, as the
    protect regions do (plateau_window at border 0 would also take them)."""
    points = _distinct(polygon)
    if len(set(points)) < 3 or not all(_finite(*p) for p in points):
        return None
    xs, ys = zip(*points)
    box = _box(min(xs), max(xs), min(ys), max(ys), shape)
    if box is None:
        return None
    rows, cols = box
    x, y = _grid(rows, cols)
    weight = inside_polygon(points, x, y)
    if not weight.any():
        return None
    return Window(rows, cols, weight.astype(np.float32), np.zeros(weight.shape, dtype=np.float64))


def blend(old, window: Window, height_scale, mode="both"):
    """(new int16 heights, clamp count) for ``old = heights[window.rows, window.cols]``."""
    if mode not in MODES:
        raise ValueError("mode must be both, raise or lower")
    old = np.asarray(old)
    base = old.astype(np.float64)
    w = window.weight.astype(np.float64)
    rounded = np.rint(base + w * (window.target / height_scale - base))
    if mode == "raise":
        rounded = np.maximum(rounded, base)
    elif mode == "lower":
        rounded = np.minimum(rounded, base)
    selected = w > 0
    clamps = int(np.count_nonzero(selected & ((rounded < -32768) | (rounded > 32767))))
    new = np.where(selected, np.clip(rounded, -32768, 32767), old).astype(np.int16)
    return new, clamps


def mirror_windows(window: Window, mode, shape) -> tuple[Window, ...]:
    """The window and its live-mirror images (W4), each remapped vertex for
    vertex about the grid centre; the identity first."""
    from . import symmetry
    height, width = shape
    return tuple(Window(r, c, np.ascontiguousarray(w), np.ascontiguousarray(t)) for r, c, (w, t) in
                 symmetry.mirrored_windows(mode, window.rows, window.cols, (window.weight, window.target),
                                           width, height))


def combine(windows) -> Window:
    """One window over the union of several: the weight is the maximum per
    vertex (never a sum, so overlapping images are not doubled) and the
    target is that image's, the mean where images tie, so the result
    mirrors exactly."""
    from . import symmetry
    if len(windows) == 1:
        return windows[0]
    rows, cols = symmetry.union([(w.rows, w.cols) for w in windows])
    size = (rows.stop - rows.start, cols.stop - cols.start)
    weight = np.zeros(size, np.float32)
    for w in windows:
        at = (slice(w.rows.start - rows.start, w.rows.stop - rows.start),
              slice(w.cols.start - cols.start, w.cols.stop - cols.start))
        weight[at] = np.maximum(weight[at], w.weight)
    total, count = np.zeros(size), np.zeros(size)
    for w in windows:
        at = (slice(w.rows.start - rows.start, w.rows.stop - rows.start),
              slice(w.cols.start - cols.start, w.cols.stop - cols.start))
        top = (w.weight == weight[at]) & (w.weight > 0)
        total[at] += np.where(top, w.target, 0.0)
        count[at] += top
    target = np.divide(total, count, out=np.zeros(size), where=count > 0)
    return Window(rows, cols, weight, target)


def expand(window: Window, shape, n=1) -> Window:
    """The window grown by ``n`` vertices (clipped), the ring at weight 0.
    Every vertex whose editor normal reads a changed height lies inside."""
    height, width = shape
    rows = slice(max(0, window.rows.start - n), min(height, window.rows.stop + n))
    cols = slice(max(0, window.cols.start - n), min(width, window.cols.stop + n))
    inner = (slice(window.rows.start - rows.start, window.rows.stop - rows.start),
             slice(window.cols.start - cols.start, window.cols.stop - cols.start))
    size = (rows.stop - rows.start, cols.stop - cols.start)
    weight = np.zeros(size, dtype=np.float32)
    target = np.zeros(size, dtype=np.float64)
    weight[inner], target[inner] = window.weight, window.target
    return Window(rows, cols, weight, target)


def _samples(count, step):
    """Every ``step``-th index from 0, always ending on the last."""
    index = np.arange(0, count, step)
    return index if index[-1] == count - 1 else np.append(index, count - 1)


def predicted_surface(window: Window, new, height_scale, max_vertices=SURFACE_VERTICES) -> PredictedSurface:
    """``blend``'s new int16 heights for ``window`` as world heights, every
    vertex for a small window and an even stride (the window's last row
    and column kept) for one past ``max_vertices``."""
    ny, nx = window.weight.shape
    step = max(1, math.ceil(math.sqrt(ny * nx / max_vertices)))
    iy, ix = _samples(ny, step), _samples(nx, step)
    z = np.asarray(new, dtype=np.float64)[np.ix_(iy, ix)] * float(height_scale)
    return PredictedSurface((window.cols.start + ix) * CELL, (window.rows.start + iy) * CELL, z,
                            window.weight[np.ix_(iy, ix)])


def round_heights(old, step, height_scale):
    """Heights rounded to a grid of ``step`` world units (Round heights,
    X1): ``rint(round(h * s / step) * step / s)``, clamped to int16."""
    old = np.asarray(old)
    s = float(height_scale)
    world = np.round(old.astype(np.float64) * s / step) * step
    return np.clip(np.rint(world / s), -32768, 32767).astype(np.int16)


def tier_snap(h, step):
    if not step or step <= 0:
        return float(h)
    return float(math.floor(h / step + 0.5) * step)


def band_interior(window: Window):
    """Vertices whose 3x3 editor-normal stencil lies wholly in full weight: the
    ramp's driving surface. Its edge vertices read the side falloff (walls)
    and the terrain past its ends, which lengthening cannot change."""
    full = np.pad(window.weight == 1.0, 1)
    interior = np.ones(window.weight.shape, dtype=bool)
    h, w = window.weight.shape
    for dy in range(3):
        for dx in range(3):
            interior &= full[dy:dy + h, dx:dx + w]
    return interior


def steep_in_band(spec: RampSpec, heights, height_scale):
    """(window, new heights, steep mask in the window) for the ramp applied to
    ``heights``; None when the ramp is degenerate."""
    window = ramp_window(spec, heights.shape)
    if window is None:
        return None
    return steep_in_window(window, heights, height_scale)


def steep_in_window(window: Window, heights, height_scale, mode="both"):
    """(window, new heights, steep mask in the window) for ``window``
    blended into ``heights``: the vertices the slope rule would mark once it
    is applied (a live mirror's combined window included)."""
    new, _ = blend(heights[window.rows, window.cols], window, height_scale, mode)
    full = heights.copy()
    full[window.rows, window.cols] = new
    return window, new, slope_rule.steep_mask(full, window.rows, window.cols)


def _walkable(spec, heights, height_scale):
    result = steep_in_band(spec, heights, height_scale)
    if result is None:
        return False
    window, _, steep = result
    height, width = heights.shape
    iy = np.arange(window.rows.start, window.rows.stop)[:, None]
    ix = np.arange(window.cols.start, window.cols.stop)[None, :]
    # The 2-vertex border is Steep by rule whatever the slope.
    border = (ix < 2) | (ix >= width - 2) | (iy < 2) | (iy >= height - 2)
    tested = band_interior(window) & ~border
    if not tested.any():
        # A band too narrow to have an interior: judge its full-weight
        # vertices themselves (their walls count).
        tested = (window.weight == 1.0) & ~border
    if not tested.any():
        return False      # nothing to judge: walkability cannot be established
    return not (steep & tested).any()


def lengthen(spec: RampSpec, heights, height_scale, max_factor=4.0):
    """Move the lower end outward along the axis, keeping both end heights and
    the higher end, to the shortest length (a multiple of 20 units, at most
    ``max_factor`` times the drawn length) whose full-weight band has no
    vertex Steep by the editor's rule. Returns (spec, found); the drawn spec
    when it is already walkable or when no length works."""
    heights = np.asarray(heights)
    (sx, sy), (ex, ey) = spec.start, spec.end
    drawn = math.hypot(ex - sx, ey - sy)
    if drawn < 1e-6:
        return spec, False
    if _walkable(spec, heights, height_scale):
        return spec, True
    move_start = spec.h0 < spec.h1
    fx, fy = (ex, ey) if move_start else (sx, sy)       # the fixed (higher) end
    ox, oy = (sx, sy) if move_start else (ex, ey)
    ux, uy = (ox - fx) / drawn, (oy - fy) / drawn
    length = (math.floor(drawn / CELL) + 1) * CELL
    while length <= max_factor * drawn + 1e-9:
        moved = (fx + ux * length, fy + uy * length)
        candidate = replace(spec, start=moved) if move_start else replace(spec, end=moved)
        if _walkable(candidate, heights, height_scale):
            return candidate, True
        length += CELL
    return spec, False


def ramp_outline(spec: RampSpec):
    """The closed world footprint (Width/2 + Side falloff either side of the
    axis, from start to end)."""
    (sx, sy), (ex, ey) = spec.start, spec.end
    length = math.hypot(ex - sx, ey - sy)
    if length < 1e-6:
        return ()
    reach = spec.width / 2 + spec.side_falloff
    nx, ny = -(ey - sy) / length * reach, (ex - sx) / length * reach
    corners = ((sx + nx, sy + ny), (ex + nx, ey + ny), (ex - nx, ey - ny), (sx - nx, sy - ny))
    return corners + (corners[0],)


def plateau_outline(spec: PlateauSpec):
    points = _distinct(spec.polygon)
    return tuple(points) + ((points[0],) if points else ())
