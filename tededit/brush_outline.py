"""Shape-aware brush support boundary, clipped and draped on the terrain
triangles the view draws (terrain_surface)."""
import math
import numpy as np
from . import terrain_surface
from .terrain import CELL_SIZE, HeightfieldGeometry


_CORNERS = np.array(((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)), dtype=float)
_SQUARE = np.concatenate([a+(b-a)*np.arange(64)[:, None]/64
                          for a, b in zip(_CORNERS, _CORNERS[1:])])
_ANGLES = np.arange(128)*2*math.pi/128
_CIRCLE = np.c_[np.cos(_ANGLES), np.sin(_ANGLES)]


def outline_unit(brush):
    """The brush's support boundary at radius 1: the circle, the square, or
    for a brush image (X7) the square turned by ``tip_angle``."""
    if getattr(brush, "tip", None) is not None:
        angle = math.radians(brush.tip_angle)
        rotation = np.array(((math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle))))
        return _SQUARE @ rotation
    return _SQUARE if brush.shape == "square" else _CIRCLE


OUTLINE_LIFT = .1


def brush_outline(heights, centre_world, brush, surface=terrain_surface.D3D):
    """The outline's paths as float32 (n, 3) points: clipped to the map and
    split at every row, column and diagonal of ``surface`` (the view's
    terrain triangles) it crosses, OUTLINE_LIFT above them."""
    if heights is None or brush is None:
        return ()
    geometry = heights if isinstance(heights, HeightfieldGeometry) else HeightfieldGeometry(heights)
    heights = geometry.heights
    centre = np.asarray(centre_world, dtype=float)
    if (not geometry.valid
            or centre.shape != (2,) or not np.isfinite(centre).all()
            or not math.isfinite(brush.radius) or brush.radius <= 0):
        return ()
    radius = brush.radius
    points = outline_unit(brush)
    points = centre + radius*points
    points = np.vstack((points, points[0]))
    extent: tuple[float, float] = (
        (heights.shape[1] - 1) * CELL_SIZE,
        (heights.shape[0] - 1) * CELL_SIZE,
    )
    return tuple(
        surface.polyline(heights, path, OUTLINE_LIFT).astype(np.float32)
        for path in clip_outline_to_extent(points, extent)
    )


def clip_outline_to_extent(
    points: np.ndarray, extent_world: tuple[float, float]
) -> tuple[np.ndarray, ...]:
    # Liang-Barsky for every segment and all four boundaries at once.
    xmax, ymax = extent_world
    a, delta = points[:-1], np.diff(points, axis=0)
    p = np.column_stack((-delta[:, 0], delta[:, 0], -delta[:, 1], delta[:, 1]))
    q = np.column_stack((a[:, 0], xmax-a[:, 0], a[:, 1], ymax-a[:, 1]))
    parallel = abs(p) < 1e-12
    ratios = np.divide(q, p, out=np.zeros_like(q), where=~parallel)
    lo = np.maximum(0., np.max(np.where((p < 0) & ~parallel, ratios, -np.inf), axis=1))
    hi = np.minimum(1., np.min(np.where((p > 0) & ~parallel, ratios, np.inf), axis=1))
    valid = (lo < hi) & ~np.any(parallel & (q < 0), axis=1)
    if not valid.any():
        return ()
    starts = np.clip((a+lo[:, None]*delta)[valid], (0, 0), (xmax, ymax))
    ends = np.clip((a+hi[:, None]*delta)[valid], (0, 0), (xmax, ymax))
    # Compare consecutive surviving segments, as the scalar algorithm does,
    # including across rejected segments and the closing seam.
    breaks = np.r_[True, np.any(abs(ends[:-1]-starts[1:]) > 1e-7, axis=1)]
    first = np.flatnonzero(breaks)
    last = np.r_[first[1:], len(ends)]
    paths = [np.vstack((starts[i], ends[i:j])) for i, j in zip(first, last)]
    if len(paths) > 1 and np.all(abs(paths[-1][-1]-paths[0][0]) <= 1e-7):
        paths[0] = np.vstack((paths[-1], paths[0][1:]))
        paths.pop()
    return tuple(paths)
