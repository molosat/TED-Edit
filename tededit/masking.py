"""Brush mask filters (X1), Qt-free.

The height, texture and passability brushes, Ramp, Plateau and the texture
fill share the density scatter's filter set (``scatter.Filters``): height
range, slope range, texture slot, passability code, AI zone, a polygon
(world corners, even-odd inside as the protect regions), and an Invert
switch. A vertex the mask refuses gets weight 0, as a protected one does.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import scatter, shaping, slope_rule
from .scatter import Filters

MASK_OFF = Filters(codes=None, skip_occupied=False)


def active(filters) -> bool:
    """Whether any criterion is set (Invert alone is no mask)."""
    if filters is None:
        return False
    return bool((filters.max_slope and filters.max_slope > 0)
                or (filters.slope_min and filters.slope_min > 0)
                or filters.height_min is not None or filters.height_max is not None
                or filters.codes is not None or filters.slots is not None or filters.zones is not None
                or bool(getattr(filters, "polygon", None)))


def polygon_valid(points) -> bool:
    """Three or more distinct finite corners."""
    import math
    try:
        distinct = shaping._distinct(points)
    except (TypeError, ValueError, IndexError):
        return False
    return len(set(distinct)) >= 3 and all(math.isfinite(x) and math.isfinite(y) for x, y in distinct)


_polygon_cache = {}
POLYGON_CACHE_SIZE = 3          # one polygon per family


def polygon_plane(polygon, shape) -> np.ndarray:
    """bool per vertex: inside ``polygon`` by the even-odd rule (the protect
    regions' test), rasterised once over its bounding box and kept for the
    last few (polygon, shape) pairs, so a stamp only slices it."""
    key = (tuple(polygon), tuple(shape))
    plane = _polygon_cache.get(key)
    if plane is not None:
        return plane
    plane = np.zeros(shape, dtype=bool)
    points = shaping._distinct(polygon)
    if len(set(points)) >= 3:
        xs, ys = zip(*points)
        box = shaping._box(min(xs), max(xs), min(ys), max(ys), tuple(shape))
        if box is not None:
            rows, cols = box
            x, y = shaping._grid(rows, cols)
            plane[rows, cols] = shaping.inside_polygon(points, x, y)
    plane.setflags(write=False)
    if len(_polygon_cache) >= POLYGON_CACHE_SIZE:
        _polygon_cache.pop(next(iter(_polygon_cache)))
    _polygon_cache[key] = plane
    return plane


_zone_cache = None


def zone_plane(zones, shape) -> np.ndarray:
    """int16 per vertex: -1 outside every zone, else the index in ``zones``
    of the zone owning that cell (a shared cell belongs to the lower index,
    as the zone tool reads it). Kept for the last ``zones`` tuple seen."""
    global _zone_cache
    cached = _zone_cache
    if cached is not None and cached[0] is zones and cached[1] == tuple(shape):
        return cached[2]
    height, width = shape
    plane = np.full(shape, -1, dtype=np.int16)
    for index in range(len(zones or ()) - 1, -1, -1):
        cells = zones[index].cells or ()
        if not cells:
            continue
        xy = np.array([(int(c[0]), int(c[1])) for c in cells], dtype=np.int64).reshape(-1, 2)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        xy = xy[inside]
        plane[xy[:, 1], xy[:, 0]] = index
    _zone_cache = (zones, tuple(shape), plane)
    return plane


def window_mask(document, rows, cols, filters) -> np.ndarray:
    """True where the vertex may change: the filters judged on the window
    (height in world units, slope in degrees, codes, slots, zones, inside
    the polygon), then inverted when ``invert``; all True when no criterion
    is set."""
    heights = document.heights
    shape = (len(range(*rows.indices(heights.shape[0]))), len(range(*cols.indices(heights.shape[1]))))
    if not active(filters):
        return np.ones(shape, dtype=bool)
    height = slope = codes = slots = zones = None
    if filters.height_min is not None or filters.height_max is not None:
        height = heights[rows, cols].astype(np.float64) * float(document.height_scale)
    if (filters.max_slope and filters.max_slope > 0) or (filters.slope_min and filters.slope_min > 0):
        slope = slope_rule.slope_window(heights, rows, cols)
    if filters.codes is not None and document.passability is not None:
        codes = document.passability[rows, cols]
    if filters.slots is not None and document.layers is not None:
        slots = document.layers[rows, cols]
    if filters.zones is not None:
        zones = zone_plane(document.zones, heights.shape)[rows, cols]
    mask = np.broadcast_to(scatter.judge(filters, height=height, slope=slope, codes=codes,
                                         slots=slots, zones=zones), shape)
    polygon = getattr(filters, "polygon", None)
    if polygon:
        mask = mask & polygon_plane(polygon, heights.shape)[rows, cols]
    return ~mask if filters.invert else mask.copy()


def apply_to_window(document, window, filters):
    """``window`` with its weight times the mask and times the unprotected
    vertices (for previews and counts; the write itself is guarded by
    ``MapDocument._apply_plane``)."""
    weight = window.weight
    if active(filters):
        weight = weight * window_mask(document, window.rows, window.cols, filters)
    protected = document.protected
    if protected is not None:
        weight = weight * ~protected[window.rows, window.cols]
    if weight is window.weight:
        return window
    return replace(window, weight=weight.astype(np.float32))
