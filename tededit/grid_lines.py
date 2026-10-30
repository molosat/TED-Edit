"""Land grids by cell, patch or custom units (Phase 8 X8, M8 Decision 5),
Qt-free: the step of each mode, the 2D level of detail and the 3D line
segments on the terrain triangles the 3D view draws (terrain_surface).

Lines lie at whole multiples of the step from world (0, 0) across the map,
plus the map's far edges."""

from __future__ import annotations

import numpy as np

from . import terrain_surface
from .terrain import CELL_SIZE

STEPS = {"Cell": 20.0, "Patch": 320.0}      # a cell, and a 16-cell patch
GRID_MIN_PIXELS = 6                         # 2D: lines at least this far apart
GRID_SEGMENTS_MAX = 262144                  # 3D: the step doubles above this many line cells
GRID_LIFT = 0.5                             # 3D: world units over the ground


def step_for(mode, units) -> float | None:
    """The grid step in world units for a View > Grid mode; None for Off."""
    if mode == "Custom":
        return float(units)
    return STEPS.get(mode)


def screen_step(step, pixels_per_world, min_pixels=GRID_MIN_PIXELS):
    """``step`` doubled until its lines are at least ``min_pixels`` apart."""
    step = float(step)
    if not (step > 0 and pixels_per_world > 0):
        return step
    while step * pixels_per_world < min_pixels:
        step *= 2
    return step


def positions(step, extent) -> np.ndarray:
    """Line positions: multiples of ``step`` in [0, extent], plus ``extent``."""
    values = np.arange(int(np.floor(extent / step + 1e-9)) + 1, dtype=np.float64) * step
    if not len(values) or extent - values[-1] > 1e-6:
        values = np.append(values, float(extent))
    return values


def segments(world_heights, step, *, surface=terrain_surface.D3D,
             max_segments=GRID_SEGMENTS_MAX, lift=GRID_LIFT):
    """(float32 (n, 2, 3) segments, the step used): each line split at every
    vertex row or column it crosses and at the cell diagonals of ``surface``
    (the 3D view's renderer), its points on that renderer's triangles plus
    ``lift``. Over
    ``max_segments`` line cells the step doubles; a line cell is one segment
    on a vertex column and two off it (the diagonal splits it)."""
    step = float(step)
    if not step > 0:
        raise ValueError("The grid step must be positive")
    heights = np.asarray(world_heights, dtype=np.float64)
    rows, cols = heights.shape
    if rows < 2 or cols < 2:
        return np.zeros((0, 2, 3), np.float32), step
    width, height = (cols - 1) * CELL_SIZE, (rows - 1) * CELL_SIZE
    while True:
        xs, ys = positions(step, width), positions(step, height)
        count = len(xs) * (rows - 1) + len(ys) * (cols - 1)
        if count <= max_segments or (len(xs) <= 2 and len(ys) <= 2):
            break
        step *= 2
    parts = []
    for lines, count, axis in ((xs, rows, "x"), (ys, cols, "y")):
        for values, runs in surface.axis_runs(lines / CELL_SIZE, count):
            run = runs * CELL_SIZE                               # (lines, samples)
            across = np.broadcast_to((values * CELL_SIZE)[:, None], run.shape)
            gx, gy = (across, run) if axis == "x" else (run, across)
            points = np.stack((gx, gy, surface.heights_at(heights, gx, gy) + lift), axis=-1)
            parts.append(np.stack((points[:, :-1], points[:, 1:]), axis=2).reshape(-1, 2, 3))
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32), step
