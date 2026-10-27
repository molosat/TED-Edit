"""Arrange geometry for selected objects (Phase 8 X3): align, distribute,
circle, grid, heading snap and face a point. Qt-free and kernel-free.

``points`` is a dict of object id to (x, y) in selection order; every
function returns a new dict with the same keys in the same order.
"""
import math

from .placement_tools import facing_angle

_AXES = {"x": 0, "y": 1}


def _with(xy, axis, value):
    return (value, xy[1]) if axis == 0 else (xy[0], value)


def align(points, axis, to):
    """Every point's ``axis`` coordinate set to the min, the centre
    ((min + max) / 2) or the max of that axis; the other axis unchanged."""
    a = _AXES[axis]
    if not points:
        return {}
    values = [xy[a] for xy in points.values()]
    lo, hi = min(values), max(values)
    target = {"min": lo, "centre": (lo + hi) / 2, "max": hi}[to]
    return {oid: _with(xy, a, target) for oid, xy in points.items()}


def distribute(points, axis):
    """The points ordered by (coordinate, id): the first and the last keep
    their places and the rest are spaced evenly between them. Under three
    points the input is returned unchanged."""
    a = _AXES[axis]
    if len(points) < 3:
        return dict(points)
    order = sorted(points, key=lambda oid: (points[oid][a], oid))
    first, last = points[order[0]][a], points[order[-1]][a]
    step = (last - first) / (len(order) - 1)
    spaced = {oid: first + k * step for k, oid in enumerate(order)}
    spaced[order[-1]] = last
    return {oid: _with(xy, a, spaced[oid]) for oid, xy in points.items()}


def circle(points, radius, start):
    """The points on a circle of ``radius`` around their mean. They keep
    their angular order around the mean (angles measured counter-clockwise
    from +x in [0, 360), ties by id); the k-th goes to ``start`` + 360 k / n
    degrees. Returned in selection order."""
    if not points:
        return {}
    n = len(points)
    cx = sum(xy[0] for xy in points.values()) / n
    cy = sum(xy[1] for xy in points.values()) / n

    def angle(oid):
        x, y = points[oid]
        return (math.atan2(y - cy, x - cx) % (2 * math.pi), oid)

    order = sorted(points, key=angle)
    placed = {}
    for k, oid in enumerate(order):
        theta = math.radians(start + 360. * k / n)
        placed[oid] = (cx + radius * math.cos(theta), cy + radius * math.sin(theta))
    return {oid: placed[oid] for oid in points}


def grid(points, columns, spacing):
    """In selection order, point i goes to (x0 + (i % columns) * spacing,
    y0 + (i // columns) * spacing), from the minimum x and minimum y."""
    if not points:
        return {}
    columns = max(1, int(columns))
    x0 = min(xy[0] for xy in points.values())
    y0 = min(xy[1] for xy in points.values())
    return {oid: (x0 + (i % columns) * spacing, y0 + (i // columns) * spacing)
            for i, oid in enumerate(points)}


def snap_heading(heading, step) -> float:
    """The heading rounded to a multiple of ``step`` (Python's round: half to
    even), in [0, 360)."""
    return float((round(heading / step) * step) % 360) + 0.


def face(position, point) -> float:
    """The heading that faces ``point`` from ``position``: the Place tool's
    own convention (placement_tools.facing_angle)."""
    return facing_angle(position, point)


def circle_heading(position, centre, facing):
    """A circle member's heading: "Face centre", "Face outward", or None
    for "Keep heading"."""
    if facing == "Face centre":
        return face(position, centre)
    if facing == "Face outward":
        return face(centre, position)
    return None
