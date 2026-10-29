"""Playable-bounds edge handles (Phase 8 X6, P8-D6), Qt-free: which edge the
cursor is over, the dragged rectangle (snapped, clamped to the map and to a
minimum span) and the corner-field writes it makes.

A rectangle is ((min x, min y), (max x, max y)) as the corner fields store
it: "left" and "bottom" are the min field's x and y, "right" and "top" the
max field's. Every derived value (the field write, the ringed objects, the
drawing) comes from the rectangle ``drag_rect`` returns."""

import math

import numpy as np

EDGES = ("left", "right", "bottom", "top")
MIN_SPAN = 20.0
LAND_SNAP = 20.0
SPACE_SNAP = 1.0
FIELDS = {"land": ("map.playable_min", "map.playable_max"),
          "space": ("map.space_playable_min", "map.space_playable_max")}
OUTSIDE_LIMIT = 4096
CELL = 20.0
MAX_EDGE_SAMPLES = 1024     # per edge, whatever the stored coordinates


def readable(value):
    """(x, y, z) floats of a corner stored as three finite numbers, else None
    (a scalar variant, a dict, two values, a string: handles disabled)."""
    if value is None or isinstance(value, (str, bytes, dict)):
        return None
    try:
        parts = tuple(value)
    except TypeError:
        return None
    if len(parts) != 3:
        return None
    try:
        out = tuple(float(v) for v in parts)
    except (TypeError, ValueError):
        return None
    if isinstance(parts[0], bool) or not all(math.isfinite(v) for v in out):
        return None
    return out


def rect_of(old_min, old_max):
    """The rectangle of two readable corners."""
    return (float(old_min[0]), float(old_min[1])), (float(old_max[0]), float(old_max[1]))


def limits(kind, width, height, extent):
    """(x lo, x hi, y lo, y hi) an edge may reach: the land grid or the
    space extent ((x0, y0), (x1, y1)). A space map without a readable
    extent has no limits to give: never unbounded (ValueError)."""
    if kind == "space":
        if extent is None:
            raise ValueError("a space map's handles need its outer extent")
        (x0, y0), (x1, y1) = extent
        return (float(min(x0, x1)), float(max(x0, x1)), float(min(y0, y1)), float(max(y0, y1)))
    return (0.0, (int(width) - 1) * CELL, 0.0, (int(height) - 1) * CELL)


def drag_rect(rect, edge, x, y, *, limits, snap):
    """``rect`` with ``edge`` moved to the cursor (x, y): the coordinate
    snapped to ``snap``, clamped to ``limits``, then kept MIN_SPAN from the
    opposite edge."""
    (x0, y0), (x1, y1) = ((float(a), float(b)) for a, b in rect)
    lo_x, hi_x, lo_y, hi_y = limits
    horizontal = edge in ("left", "right")
    value = float(x if horizontal else y)
    value = round(value / snap) * snap
    lo, hi = (lo_x, hi_x) if horizontal else (lo_y, hi_y)
    value = min(max(value, lo), hi)
    if edge == "left":
        x0 = min(value, x1 - MIN_SPAN)
    elif edge == "right":
        x1 = max(value, x0 + MIN_SPAN)
    elif edge == "bottom":
        y0 = min(value, y1 - MIN_SPAN)
    elif edge == "top":
        y1 = max(value, y0 + MIN_SPAN)
    else:
        raise ValueError(f"unknown edge {edge!r}")
    moved = {"left": x0, "right": x1, "bottom": y0, "top": y1}[edge]
    if not lo <= moved <= hi:
        # The opposite edge lies outside the map, so the minimum span would
        # push this one out too: the rectangle stays as stored.
        return tuple((float(a), float(b)) for a, b in rect)
    return (float(x0), float(y0)), (float(x1), float(y1))


def edge_value(rect, edge):
    """The coordinate ``edge`` lies at."""
    (x0, y0), (x1, y1) = rect
    return {"left": x0, "right": x1, "bottom": y0, "top": y1}[edge]


def within(rect, frame):
    """Whether ``rect`` lies inside ``frame`` ((x lo, y lo), (x hi, y hi)), edges inclusive."""
    (x0, y0), (x1, y1) = rect
    (fx0, fy0), (fx1, fy1) = frame
    return fx0 <= min(x0, x1) and max(x0, x1) <= fx1 and fy0 <= min(y0, y1) and max(y0, y1) <= fy1


def edge_points(rect, edge, step, frame):
    """World (x, y) samples along ``edge`` every ``step`` units, both ends
    included, of the part of the edge inside ``frame`` ((x lo, y lo), (x
    hi, y hi)): none when the edge lies outside it, and at most
    MAX_EDGE_SAMPLES however long the stored edge is."""
    (x0, y0), (x1, y1) = rect
    (fx0, fy0), (fx1, fy1) = frame
    horizontal = edge in ("bottom", "top")
    fixed = (y0 if edge == "bottom" else y1) if horizontal else (x0 if edge == "left" else x1)
    lo_fixed, hi_fixed = (fy0, fy1) if horizontal else (fx0, fx1)
    a, b = (x0, x1) if horizontal else (y0, y1)
    lo, hi = (fx0, fx1) if horizontal else (fy0, fy1)
    a, b = max(min(a, b), lo), min(max(a, b), hi)
    if not (lo_fixed <= fixed <= hi_fixed) or a > b:
        return np.zeros((0, 2))
    count = min(MAX_EDGE_SAMPLES - 1, max(1, int(math.ceil((b - a) / step))))
    run = np.linspace(a, b, count + 1)
    still = np.full(len(run), float(fixed))
    return np.stack((run, still) if horizontal else (still, run), axis=1)


def edge_distance(points_px, cursor_px):
    """The smallest pixel distance from the cursor to the projected polyline
    ``points_px``; a non-finite point breaks the line. inf when no segment
    (or single finite point) remains."""
    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    cx, cy = float(cursor_px[0]), float(cursor_px[1])
    finite = np.isfinite(points).all(axis=1)
    if len(points) == 0:
        return math.inf
    # One array pass (the hover runs this on every move): each segment with
    # both ends finite, and every finite point (a lone end of a broken line).
    a, b = points[:-1], points[1:]
    whole = finite[:-1] & finite[1:]
    best = math.inf
    if whole.any():
        a, b = a[whole], b[whole]
        d = b - a
        length = (d * d).sum(axis=1)
        dot = (cx - a[:, 0]) * d[:, 0] + (cy - a[:, 1]) * d[:, 1]
        t = np.clip(np.divide(dot, length, out=np.zeros_like(dot), where=length != 0), 0.0, 1.0)
        best = float(np.hypot(a[:, 0] + t * d[:, 0] - cx, a[:, 1] + t * d[:, 1] - cy).min())
    if finite.any():
        lone = points[finite]
        best = min(best, float(np.hypot(lone[:, 0] - cx, lone[:, 1] - cy).min()))
    return best


def outside(positions, rect):
    """bool per position (x, y, ...): outside ``rect``, edges inclusive (as
    Check map's C1)."""
    positions = np.asarray(positions, dtype=np.float64)
    if not len(positions):
        return np.zeros(0, bool)
    (x0, y0), (x1, y1) = rect
    x, y = positions[:, 0], positions[:, 1]
    return ~((min(x0, x1) <= x) & (x <= max(x0, x1)) & (min(y0, y1) <= y) & (y <= max(y0, y1)))


def field_writes(kind, old_min, old_max, rect):
    """((field name, (x, y, old z)), ...): one per corner field whose x or y
    differs from ``rect``, its z kept."""
    names = FIELDS["space" if kind == "space" else "land"]
    out = []
    for name, old, new in zip(names, (old_min, old_max), rect):
        nx, ny = float(new[0]), float(new[1])
        if float(old[0]) != nx or float(old[1]) != ny:
            out.append((name, (nx, ny, float(old[2]))))
    return tuple(out)
