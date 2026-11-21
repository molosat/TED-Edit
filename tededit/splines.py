"""Spline sampling for prop placement (W3), Qt-free.

The curve is an open centripetal Catmull-Rom (alpha 0.5) through every
control point, with reflected phantom points at the ends. Positions are
spaced by arc length along a dense polyline of the curve. Headings follow
the §0 convention (0 faces +y, counter-clockwise; 90 faces -x), as
``placement_tools.facing_angle`` measures them, in double precision.

``d3d.prims.arc_lengths`` is not used: it is a binary32 port of the
editor's track splines over that layout's 3D coefficients. The chords of
64 samples per segment measure a placement spline's arc to well under
0.1 %."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence

import math

import numpy as np
from numpy.random import Generator

from . import symmetry
from .gameplay import team_of
from .placement_tools import cell_free, footprint_cells, world_cell
from .templates import TemplateChoice

HEADING_MODES = ("tangent", "random", "fixed")
SAMPLES = 64
FULL_TURN_DEGREES = 360.0


def tangent_heading(dx, dy) -> float:
    """The heading facing along (dx, dy): 0 for +y, 90 for -x."""
    return _wrap(math.degrees(math.atan2(-float(dx), float(dy))))


def _wrap(heading):
    heading %= 360.0
    return 0.0 if heading >= 360.0 - 1e-9 else heading


def _distinct(points):
    """The points as float64 (n, 2), consecutive duplicates removed."""
    array = np.asarray([tuple(map(float, p[:2])) for p in points], dtype=np.float64).reshape(-1, 2)
    if len(array) < 2:
        return array
    keep = np.ones(len(array), dtype=bool)
    keep[1:] = np.hypot(*np.diff(array, axis=0).T) > 1e-9
    return array[keep]


def catmull_rom(points, samples_per_segment=32) -> np.ndarray:
    """(n, 2) samples of the open centripetal Catmull-Rom through ``points``:
    ``samples_per_segment`` per span plus the last point. Fewer than two
    distinct points give those points."""
    p = _distinct(points)
    if len(p) < 2:
        return p.copy()
    if samples_per_segment < 1:
        raise ValueError("A spline needs at least one sample per segment")
    # Reflected phantom ends.
    p = np.vstack((2 * p[0] - p[1], p, 2 * p[-1] - p[-2]))
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
    pieces = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        # Centripetal knots: the square root of each chord, never zero (the
        # points are distinct, and a reflected end repeats its neighbour's chord).
        d01, d12, d23 = (max(math.sqrt(math.hypot(*(b - a))), 1e-9)
                         for a, b in ((p0, p1), (p1, p2), (p2, p3)))
        t0, t1 = 0.0, d01
        t2, t3 = t1 + d12, t1 + d12 + d23
        u = (t1 + t * (t2 - t1))[:, None]
        a1 = (t1 - u) / (t1 - t0) * p0 + (u - t0) / (t1 - t0) * p1
        a2 = (t2 - u) / (t2 - t1) * p1 + (u - t1) / (t2 - t1) * p2
        a3 = (t3 - u) / (t3 - t2) * p2 + (u - t2) / (t3 - t2) * p3
        b1 = (t2 - u) / (t2 - t0) * a1 + (u - t0) / (t2 - t0) * a2
        b2 = (t3 - u) / (t3 - t1) * a2 + (u - t1) / (t3 - t1) * a3
        pieces.append((t2 - u) / (t2 - t1) * b1 + (u - t1) / (t2 - t1) * b2)
    pieces.append(p[-2][None, :])
    return np.vstack(pieces)


def _arc(curve):
    steps = np.hypot(*np.diff(curve, axis=0).T) if len(curve) > 1 else np.zeros(0)
    return np.concatenate(([0.0], np.cumsum(steps)))


def spline_length(points) -> float:
    curve = catmull_rom(points, SAMPLES)
    return float(_arc(curve)[-1]) if len(curve) else 0.0


def spline_positions(points: Sequence[tuple[float, float]], interval: float, *,
                     jitter_along: float = 0., jitter_across: float = 0., heading_mode: str = "tangent",
                     heading_offset: float = 0., fixed_heading: float = 0.,
                     rng: Generator | None = None, lateral_offset: float = 0.) -> list[tuple[float, float, float]]:
    """(x, y, heading) every ``interval`` units of arc from the first point,
    the last one included when the arc is a whole multiple. Under two
    distinct points (a zero-length spline) there are none.

    Each position draws three uniforms from ``rng`` in order (along, across,
    heading) whatever the settings, so changing one setting keeps the
    others' draws. Jitter is uniform in [-j, j]; along-jitter stays on the
    curve."""
    interval = float(interval)
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("The spline interval must be positive and finite")
    if heading_mode not in HEADING_MODES:
        raise ValueError(f"Unknown heading mode {heading_mode!r}")
    jitter_along, jitter_across = abs(float(jitter_along)), abs(float(jitter_across))
    if rng is None and (jitter_along or jitter_across or heading_mode == "random"):
        raise ValueError("Jitter and random headings need a seeded stream")
    curve = catmull_rom(points, SAMPLES)
    if len(curve) < 2:
        return []
    arc = _arc(curve)
    total = float(arc[-1])
    count = int(math.floor(total / interval + 1e-9)) + 1
    s = np.arange(count, dtype=np.float64) * interval
    draws = rng.random((count, 3)) if rng is not None else np.full((count, 3), 0.5)
    s = np.clip(s + (2 * draws[:, 0] - 1) * jitter_along, 0.0, total)
    # The span each arc position falls in, and the point along it.
    index = np.clip(np.searchsorted(arc, s, side="right") - 1, 0, len(curve) - 2)
    span = arc[index + 1] - arc[index]
    f = np.divide(s - arc[index], span, out=np.zeros_like(s), where=span > 0)
    start, end = curve[index], curve[index + 1]
    xy = start + (end - start) * f[:, None]
    tangent = end - start
    length = np.hypot(tangent[:, 0], tangent[:, 1])
    unit = np.divide(tangent, length[:, None], out=np.zeros_like(tangent), where=length[:, None] > 0)
    normal = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    xy = xy + normal * ((2 * draws[:, 1] - 1) * jitter_across + lateral_offset)[:, None]
    result = []
    for n in range(count):
        if heading_mode == "tangent":
            heading = _wrap(tangent_heading(*unit[n]) + float(heading_offset))
        elif heading_mode == "random":
            heading = float(draws[n, 2]) * 360.0
        else:
            heading = _wrap(float(fixed_heading))
        result.append((float(xy[n, 0]), float(xy[n, 1]), heading))
    return result


class SplinePlan:
    """What Enter places: positions, headings and types, plus the counts the
    status reports."""

    def __init__(self, positions: Sequence[tuple[float, float]] = (),
                 headings: Sequence[float] = (), choices: Sequence[TemplateChoice] = (),
                 dropped: int = 0, skipped: int = 0, step: float | None = None,
                 fallback: bool = False, missing: int = 0, mirrored: int = 0,
                 team: int = 0, refusal: str = "", z: float | None = None) -> None:
        self.refusal = refusal     # why Skip occupied cannot judge the cells (an unknown footprint)
        self.z = z                 # Fixed height: every object's world z; None follows the terrain
        self.positions, self.headings, self.choices = tuple(positions), tuple(headings), tuple(choices)
        self.dropped, self.skipped, self.missing = dropped, skipped, missing
        self.step, self.fallback = step, fallback
        self.mirrored, self.team = mirrored, team    # live mirror (W4): images placed, Team_NN skipped



def plan_positions(
    raw: Sequence[tuple[float, float, float]], choices: Sequence[TemplateChoice | None], *,
    extent: tuple[float, float, float, float], skip: bool = False,
    passability: np.ndarray | None = None, blocked: Collection[tuple[int, int]] = (),
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    footprint: Callable[[TemplateChoice], tuple[float, float] | None] | None = None,
    mode: str = "Off", width: int = 0, height: int = 0,
    points: Sequence[tuple[float, float]] = (), palette: bool = False,
    interval: float | None = None, fallback: bool = False, missing: int = 0,
) -> SplinePlan:
    """Filter sampled placements against retained map inputs; never reads a GUI or writes a map."""
    x0, y0, x1, y1 = extent
    occupied: set[tuple[int, int]] = set(blocked) if skip else set()
    positions: list[tuple[float, float]] = []
    headings: list[float] = []
    kept: list[TemplateChoice] = []
    dropped = skipped = 0
    mirrored = team = 0
    mirror_skipped: int
    if mode != "Off":
        # A Team_NN type places once under live mirror (W4), chosen before
        # Skip occupied so the free-cell test judges that one position:
        # the current type at the first control point (the press), a
        # palette's Team_NN type at its first sample. Its other samples
        # are dropped and counted.
        once: list[tuple[tuple[float, float, float], TemplateChoice | None]] = []
        placed: set[str] = set()
        for (x, y, heading), choice in zip(raw, choices):
            if choice is None or team_of(choice.name) is None:
                once.append(((x, y, heading), choice))
                continue
            team += 1
            if choice.name.upper() in placed:
                continue
            placed.add(choice.name.upper())
            if not palette:
                x, y = (float(v) for v in points[0])
            once.append(((x, y, heading), choice))
        raw, choices = [r for r, _c in once], [k for _r, k in once]
    for (x, y, heading), choice in zip(raw, choices):
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            dropped += 1          # off the map: dropped, never moved onto the edge
            continue
        if choice is None:
            continue
        if skip:
            if not cell_free(*world_cell(x, y), passability, occupied, bounds):
                skipped += 1
                continue
            dims: tuple[float, float] | None = footprint(choice) if footprint is not None else None
            if dims:
                # Earlier points block later ones (Cell Snap's occupancy).
                occupied.update(footprint_cells(x, y, float(np.float32(heading)), *dims))
        positions.append((x, y))
        headings.append(heading)
        kept.append(choice)
    if mode != "Off" and width and height:
        mirrored, mirror_skipped = _append_mirrored_positions(
            positions, headings, kept, mode=mode, width=width, height=height,
            skip=skip, passability=passability, occupied=occupied, bounds=bounds, footprint=footprint)
        skipped += mirror_skipped
    return SplinePlan(positions, headings, kept, dropped, skipped, interval, fallback, missing,
                      mirrored, team)


def _append_mirrored_positions(
    positions: list[tuple[float, float]], headings: list[float], choices: list[TemplateChoice], *,
    mode: str, width: int, height: int, skip: bool,
    passability: np.ndarray | None, occupied: set[tuple[int, int]],
    bounds: tuple[tuple[float, float], tuple[float, float]] | None,
    footprint: Callable[[TemplateChoice], tuple[float, float] | None] | None,
) -> tuple[int, int]:
    # Originals precede images; axis coincidences and images of symmetric curves
    # are skipped, with each accepted image blocking subsequent images.
    seen: set[tuple[float, float]] = {symmetry.position_key(x, y) for x, y in positions}
    mirrored = skipped = 0
    for (x, y), heading, choice in list(zip(positions, headings, choices)):
        if team_of(choice.name) is not None:
            continue
        for mx, my, image_index in symmetry.images(mode, x, y, width, height):
            key: tuple[float, float] = symmetry.position_key(mx, my)
            if key in seen:
                continue
            seen.add(key)
            angle: float = symmetry.mirror_heading(mode, image_index, heading)
            if skip and not cell_free(*world_cell(mx, my), passability, occupied, bounds):
                skipped += 1
                continue
            dims: tuple[float, float] | None = footprint(choice) if skip and footprint is not None else None
            if dims:
                occupied.update(footprint_cells(mx, my, float(np.float32(angle)), *dims))
            positions.append((mx, my))
            headings.append(angle)
            choices.append(choice)
            mirrored += 1
    return mirrored, skipped
