"""The cursor readout and the Measure tool's arithmetic (W2), Qt-free.

World units throughout: vertex (iy, ix) lies at (ix * 20, iy * 20); heights
are int16 samples times ``height_scale``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import slope_rule
from .terrain import sample_height, sample_heights

CELL = 20.0


@dataclass(frozen=True)
class Readout:
    ix: int                  # the nearest vertex
    iy: int
    x: float                 # the cursor, world units
    y: float
    height: float            # bilinear surface height, world units
    raw: int                 # the nearest vertex's int16 sample
    slope_deg: float         # from the nearest vertex's unquantised editor normal
    steep: bool              # its quantised normal is under the Reset limit
    slot: int | None
    passability: int | None
    water_depth: float | None   # below the water table only


def readout(heights, height_scale, slots, slot_names, passability, water_level, x, y):
    """The readout at world (x, y), or None when the nearest vertex is off the grid."""
    if heights is None:
        return None
    rows, cols = heights.shape
    ix, iy = math.floor(x / CELL + 0.5), math.floor(y / CELL + 0.5)
    if not (0 <= ix < cols and 0 <= iy < rows):
        return None
    height = float(sample_height(heights, x, y)) * height_scale
    slope, steep = slope_rule.vertex_slope(heights, ix, iy)
    slot = None if slots is None else int(slots[iy, ix])
    code = None if passability is None else int(passability[iy, ix])
    depth = None
    if water_level is not None and math.isfinite(water_level) and height < water_level:
        depth = float(water_level) - height
    return Readout(ix, iy, float(x), float(y), height, int(heights[iy, ix]), slope, steep, slot, code, depth)


def format_readout(r: Readout) -> str:
    """The fields the readout appends to today's text, in order: the bilinear
    surface height, the slope, "Steep by rule" and the water depth."""
    text = f" | surface {r.height:.2f} | slope {r.slope_deg:.1f}°"
    if r.steep:
        text += " | Steep by rule"
    if r.water_depth is not None:
        text += f" | water {r.water_depth:.2f}"
    return text


@dataclass(frozen=True)
class SegmentStats:
    horizontal: float        # plan length, world units
    draped: float            # length over the terrain, sampled every ``sample`` units
    rise: float              # end height minus start height
    grade: float             # rise / horizontal, percent (0 for a zero-length run)
    max_slope_deg: float     # the steepest step of the draped profile


@dataclass(frozen=True)
class Measurement:
    segments: tuple
    total: SegmentStats


ZERO = SegmentStats(0.0, 0.0, 0.0, 0.0, 0.0)


def _segment(a, b, heights, sample):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    horizontal = float(np.hypot(*(b - a)))
    steps = max(1, math.ceil(horizontal / sample))
    t = np.linspace(0.0, 1.0, steps + 1)
    xy = a + (b - a) * t[:, None]
    z = (np.zeros(len(xy)) if heights is None
         else np.asarray(sample_heights(heights, xy[:, 0], xy[:, 1]), dtype=np.float64))
    run = horizontal / steps
    dz = np.diff(z)
    draped = float(np.sum(np.hypot(run, dz)))
    rise = float(z[-1] - z[0])
    steepest = float(np.degrees(np.arctan2(np.abs(dz), run)).max()) if horizontal > 0 else 0.0
    grade = 100.0 * rise / horizontal if horizontal > 0 else 0.0
    return SegmentStats(horizontal, draped, rise, grade, steepest)


def measure(points, heights_world, sample=10.0) -> Measurement:
    """Per-segment and total figures for a polyline of world (x, y) points over
    world-unit heights (bilinear, edges clamped; None measures flat)."""
    points = tuple(tuple(map(float, p[:2])) for p in points)
    segments = tuple(_segment(a, b, heights_world, sample) for a, b in zip(points, points[1:]))
    if not segments:
        return Measurement((), ZERO)
    horizontal = sum(s.horizontal for s in segments)
    rise = sum(s.rise for s in segments)
    total = SegmentStats(horizontal, sum(s.draped for s in segments), rise,
                         100.0 * rise / horizontal if horizontal > 0 else 0.0,
                         max(s.max_slope_deg for s in segments))
    if len(segments) == 1:
        total = segments[0]
    return Measurement(segments, total)


def _stats_text(s: SegmentStats):
    return (f"{s.horizontal:.1f} units ({s.horizontal / CELL:.1f} cells), draped {s.draped:.1f}, "
            f"rise {s.rise:+.1f}, grade {s.grade:.1f}%, steepest {s.max_slope_deg:.1f}°")


def measure_text(m: Measurement) -> str:
    """The status text: the total, then the complete last segment when there
    are several (every segment is in the Measure segment table)."""
    if not m.segments:
        return ""
    text = f"Measure: {_stats_text(m.total)}"
    if len(m.segments) > 1:
        text += f" | last segment {_stats_text(m.segments[-1])}"
    return text


TABLE_COLUMNS = ("Segment", "Length", "Cells", "Draped", "Rise", "Grade", "Steepest")


def _table_row(label, s: SegmentStats):
    return (label, f"{s.horizontal:.1f}", f"{s.horizontal / CELL:.1f}", f"{s.draped:.1f}", f"{s.rise:+.1f}",
            f"{s.grade:.1f}%", f"{s.max_slope_deg:.1f}°")


def segment_table(m: Measurement):
    """The read-only segment table's rows (TABLE_COLUMNS): every segment
    numbered from 1, then the total; () with nothing measured."""
    if not m.segments:
        return ()
    return tuple(_table_row(str(i), s) for i, s in enumerate(m.segments, 1)) + (_table_row("Total", m.total),)
