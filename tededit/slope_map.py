"""The slope heat map layer's compute (Phase 8 X2, P8-D6), Qt-free.

Each vertex is coloured by its slope in degrees (the editor's unquantised
normal), the Reset rule's quantised Steep boundary is drawn as a white
contour, and the vertices a whole-map Reset Passability would change are
marked magenta (a preview only: nothing is written). The 2D map draws
``rgba``; both 3D views draw ``vertices`` and ``indices``, quads laid out as
the AI zone tint's (corners 0,0 1,0 1,1 0,1)."""

import math
from dataclasses import dataclass

import numpy as np

from . import slope_rule

CONTOUR_RGB = (255, 255, 255)
CHANGE_RGB = (255, 0, 255)
MESH_QUADS = 32768
MESH_ALPHA = 0.5
MESH_LIFT = 0.5
OPACITY_2D = 0.6
_STOPS = ((0.0, (40, 160, 60)), (None, (240, 220, 40)), (45.0, (200, 40, 30)))
_QUAD_INDICES = np.array((0, 1, 2, 0, 2, 3), np.uint32)
_CELL = 20.0


def threshold_degrees():
    """The Reset rule's nominal threshold: acos(NZ_LIMIT), 16.26 for 0.96."""
    return math.degrees(math.acos(slope_rule.nz_limit()))


def ramp(degrees):
    """(n, 3) uint8: green at 0, yellow at the threshold, red at 45 degrees
    and over, linear between."""
    stops = [(threshold_degrees() if at is None else at, rgb) for at, rgb in _STOPS]
    xs = [at for at, _ in stops]
    degrees = np.asarray(degrees, dtype=np.float64).reshape(-1)
    return np.stack([np.rint(np.interp(degrees, xs, [rgb[k] for _, rgb in stops])) for k in range(3)],
                    axis=-1).astype(np.uint8)


@dataclass(frozen=True, eq=False)
class SlopeMap:
    """One computed overlay; equality is identity (the views rebuild their
    meshes only for a new one)."""
    degrees: np.ndarray        # float32 [iy, ix]
    steep: np.ndarray          # bool: Steep by the Reset rule's slope test
    contour: np.ndarray        # bool: a Steep vertex beside a non-Steep one
    changes: np.ndarray        # bool: a whole-map Reset would change its code
    rgba: np.ndarray           # (h, w, 4) uint8
    vertices: np.ndarray       # (n, 6) float32 rows (x, y, z, ARGB, u, v)
    indices: np.ndarray        # uint32

    @property
    def steep_count(self):
        return int(np.count_nonzero(self.steep))

    @property
    def change_count(self):
        return int(np.count_nonzero(self.changes))

    @property
    def summary(self):
        return (f"Slope heat map: {self.steep_count:,} vertices Steep by the Reset rule "
                f"(over {threshold_degrees():.1f}°); a whole-map Reset Passability would change "
                f"{self.change_count:,} vertices (magenta)")


def _contour(steep):
    padded = np.pad(steep, 1, mode="edge")
    inner = padded[1:-1, 1:-1]
    alone = ~(padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
    return inner & alone


def _blocks(plane, starts, ends, axis, reduce):
    """Reduce ``plane`` over the inclusive vertex blocks starts[i]..ends[i]."""
    out = reduce.reduceat(plane, starts, axis=axis)
    edge = np.take(plane, ends, axis=axis)
    return reduce(out, edge)


def _argb(rgb, alpha):
    rgb = np.asarray(rgb, dtype=np.uint32).reshape(-1, 3)
    return ((np.uint32(int(round(alpha * 255))) << np.uint32(24)) | (rgb[:, 0] << np.uint32(16))
            | (rgb[:, 1] << np.uint32(8)) | rgb[:, 2]).astype(np.uint32)


def slope_mesh(world, degrees, contour, changes, quads=MESH_QUADS):
    """One quad per s x s block of cells (s chosen so the quads fit
    ``quads``), at the world height plus MESH_LIFT, in one colour at
    MESH_ALPHA: magenta if any block vertex would change, else white on the
    contour, else the ramp at the block's largest slope."""
    height, width = degrees.shape
    empty = np.zeros((0, 6), np.float32), np.zeros(0, np.uint32)
    if height < 2 or width < 2:
        return empty
    stride = max(1, math.ceil(math.sqrt((height - 1) * (width - 1) / quads)))
    r0 = np.arange(0, height - 1, stride)
    c0 = np.arange(0, width - 1, stride)
    r1 = np.minimum(r0 + stride, height - 1)
    c1 = np.minimum(c0 + stride, width - 1)

    def reduce(plane, op):
        rows = _blocks(plane, r0, r1, 0, op)
        return _blocks(rows, c0, c1, 1, op)
    top = reduce(degrees.astype(np.float32), np.maximum)
    edge = reduce(contour.astype(np.uint8), np.maximum).astype(bool)
    change = reduce(changes.astype(np.uint8), np.maximum).astype(bool)
    colour = ramp(top).reshape(top.shape + (3,))
    colour[edge] = CONTOUR_RGB
    colour[change] = CHANGE_RGB
    argb = _argb(colour.reshape(-1, 3), MESH_ALPHA)
    rr0, cc0 = np.meshgrid(r0, c0, indexing="ij")
    rr1, cc1 = np.meshgrid(r1, c1, indexing="ij")
    corner_rows = np.stack((rr0, rr0, rr1, rr1), axis=-1).reshape(-1)
    corner_cols = np.stack((cc0, cc1, cc1, cc0), axis=-1).reshape(-1)
    count = rr0.size
    vertices = np.zeros((count * 4, 6), np.float32)
    vertices[:, 0] = corner_cols * _CELL
    vertices[:, 1] = corner_rows * _CELL
    vertices[:, 2] = world[corner_rows, corner_cols] + np.float32(MESH_LIFT)
    vertices[:, 3] = np.repeat(argb, 4).view(np.float32)
    indices = (np.arange(count, dtype=np.uint32)[:, None] * 4 + _QUAD_INDICES).reshape(-1)
    return vertices, indices


def compute(heights, height_scale, passability):
    """The overlay for ``heights`` (int16) and ``passability`` (uint16, or
    None: no change marks)."""
    heights = np.asarray(heights)
    degrees = slope_rule.slope_plane(heights)
    steep = np.asarray(slope_rule.steep_plane(heights), dtype=bool)
    contour = _contour(steep)
    shape = heights.shape
    if passability is None:
        changes = np.zeros(shape, bool)
    else:
        border = slope_rule._border(shape, slice(0, shape[0]), slice(0, shape[1]))
        changes = np.where(steep | border, slope_rule.STEEP, slope_rule.CLEAR) != np.asarray(passability)
    rgba = np.empty(shape + (4,), np.uint8)
    rgba[..., :3] = ramp(degrees).reshape(shape + (3,))
    rgba[..., 3] = 255
    rgba[contour, :3] = CONTOUR_RGB
    rgba[changes, :3] = CHANGE_RGB
    world = heights.astype(np.float32) * np.float32(height_scale)
    vertices, indices = slope_mesh(world, degrees, contour, changes)
    return SlopeMap(degrees, steep, contour, changes, rgba, vertices, indices)
