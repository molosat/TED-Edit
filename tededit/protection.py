"""Protect regions (X1): the protected-vertex mask and the whole-map
transforms' count of protected vertices they change. Qt-free.

Every plane write goes through ``MapDocument._apply_plane``, which keeps
protected vertices at their old values; the kernel's whole-map transforms
do not pass there and confirm with ``changed_count`` instead.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from . import shaping
from .sidecar import ProtectRegion

if TYPE_CHECKING:
    from .document import MapDocument

CELL = shaping.CELL
PLANES = ("heights", "layers", "passability")


def protected_mask(regions, shape) -> np.ndarray | None:
    """True at the vertices inside any region (even-odd); None without regions."""
    if not regions:
        return None
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for region in regions:
        points = shaping._distinct(region.polygon)
        if len(set(points)) < 3:
            continue
        xs, ys = zip(*points)
        box = shaping._box(min(xs), max(xs), min(ys), max(ys), (height, width))
        if box is None:
            continue
        rows, cols = box
        x, y = shaping._grid(rows, cols)
        mask[rows, cols] |= shaping.inside_polygon(points, x, y)
    return mask


def source_index(kind, operation, old_shape, new_shape):
    """(src_iy, src_ix, valid) over the new grid: the old vertex each new
    vertex's values come from. ``operation`` is (dx, dy) for shift and the
    angle in degrees for rotate. The kernel's shift wraps the grids; resize
    anchors the overlap at (0, 0); rotate resamples about the grid centre
    (ted_rotate._resample), here rounded to the nearest vertex."""
    new_h, new_w = new_shape
    old_h, old_w = old_shape
    iy, ix = np.mgrid[0:new_h, 0:new_w]
    if kind == "shift":
        dx, dy = operation
        return (iy - dy) % old_h, (ix - dx) % old_w, np.ones(new_shape, dtype=bool)
    if kind == "rotate":
        n = old_w
        cx = n * CELL / 2
        theta = math.radians(360.0 - float(operation))
        c, s = math.cos(theta), math.sin(theta)
        dx, dy = ix * CELL - cx, iy * CELL - cx
        x, y = dx * c - dy * s + cx, dx * s + dy * c + cx
        valid = (x >= 0) & (x < 2 * cx) & (y >= 0) & (y < 2 * cx)
        col = np.clip(np.floor(x / CELL + 0.5).astype(np.int64), 0, n - 1)
        row = np.clip(np.floor(y / CELL + 0.5).astype(np.int64), 0, n - 1)
        return row, col, valid
    valid = (iy < old_h) & (ix < old_w)
    return iy, ix, valid


def removed_count(old_mask, source) -> int:
    """Protected vertices of the old grid that no vertex of the new grid
    takes its values from (cropped by Resize, turned off the grid by Rotate)."""
    if old_mask is None:
        return 0
    src_iy, src_ix, valid = source
    kept = np.zeros(old_mask.shape, dtype=bool)
    kept[src_iy[valid], src_ix[valid]] = True
    return int(np.count_nonzero(old_mask & ~kept))


def changed_count(new_mask, old_planes, new_planes, source) -> int:
    """Protected vertices of the new grid whose source lies off the old grid
    or whose heights, layers or passability differ from the old source."""
    if new_mask is None:
        return 0
    src_iy, src_ix, valid = source
    changed = ~valid
    sy, sx = np.where(valid, src_iy, 0), np.where(valid, src_ix, 0)
    for name in PLANES:
        old, new = old_planes.get(name), new_planes.get(name)
        if old is None or new is None:
            continue
        changed = changed | (valid & (new != old[sy, sx]))
    return int(np.count_nonzero(new_mask & changed))


class ProtectionConfirm:
    """The whole-map transforms' confirm: ``confirm(count) -> bool``. It
    remembers a decline, so the caller reports that nothing changed instead
    of the transform's usual result."""

    def __init__(self, prompts, label, moves=False):
        self.prompts, self.label, self.moves = prompts, label, moves
        self.declined = False

    def __call__(self, count):
        moved = "; the regions move with the map" if self.moves else ""
        accepted = self.prompts.confirm(
            self.label, f"{self.label} changes {count} protected vertices: protect regions do not "
                        f"apply to whole-map transforms{moved}. Continue?")
        self.declined = not accepted
        return accepted

    @property
    def message(self):
        return f"{self.label} cancelled; nothing changed (protected vertices kept)"


def protection_confirm(prompts, label, moves=False):
    return ProtectionConfirm(prompts, label, moves)


def add_region(document: MapDocument, polygon: tuple[tuple[float, float], ...]) -> bool:
    names: set[str] = {region.name for region in document.sidecar.protect}
    number: int = len(document.sidecar.protect) + 1
    while f"Region {number}" in names:
        number += 1
    region: ProtectRegion = ProtectRegion(f"Region {number}", tuple((float(x), float(y)) for x, y in polygon))
    return document.set_sidecar(replace(document.sidecar, protect=(*document.sidecar.protect, region)),
                                label="Protect region")
