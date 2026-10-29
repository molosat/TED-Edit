"""The Openness (chokes) layer's compute (Phase 8 X6, P8-D6), Qt-free.

Each crossable vertex is coloured by its world distance to the nearest
obstacle for the chosen locomotor class: the codes the class cannot cross
(by the measured passability matrix), the resolved object footprints and
the area outside the playable bounds. The distance is a two-pass 3-4
chamfer, so narrow passages show red. The 2D map draws ``rgba``; both 3D
views draw ``vertices`` and ``indices``, quads laid out as the slope heat
map's."""

import math
from dataclasses import dataclass

import numpy as np

from . import balance, footprints
from .slope_map import _QUAD_INDICES, _argb, _blocks

NARROW = 60.0
MAX_DISTANCE = 2000.0
RAMP = ((0.0, (200, 40, 30)), (60.0, (240, 140, 40)), (160.0, (240, 220, 40)), (400.0, (40, 160, 60)))
OPACITY_2D = 0.6
MESH_ALPHA = 0.5
MESH_LIFT = 0.55
MESH_QUADS = 32768
NOTE = ("Distance from each crossable vertex to the nearest obstacle for the chosen class: its blocked "
        "passability codes (by the measured passability matrix), the resolved object footprints and the "
        "area outside the playable bounds. Red marks narrow passages")
_CELL = 20.0
_FAR = 1 << 40     # chamfer steps where nothing is blocked


def chamfer(blocked):
    """float32 [iy, ix]: the world distance from each vertex to the nearest
    ``blocked`` one by the 3-4 chamfer (MAX_DISTANCE when none is, or
    further). Two passes, one loop over rows, each row vectorised."""
    blocked = np.asarray(blocked, dtype=bool)
    height, width = blocked.shape
    d = np.where(blocked, 0, _FAR).astype(np.int64)
    if not height or not width:
        return d.astype(np.float32)
    ramp = np.arange(width, dtype=np.int64) * 3

    def from_row(row, other):
        row = np.minimum(row, other + 3)
        if width > 1:
            row[1:] = np.minimum(row[1:], other[:-1] + 4)
            row[:-1] = np.minimum(row[:-1], other[1:] + 4)
        return row
    for iy in range(height):
        row = d[iy]
        if iy:
            row = from_row(row, d[iy - 1])
        d[iy] = np.minimum.accumulate(row - ramp) + ramp
    for iy in range(height - 1, -1, -1):
        row = d[iy]
        if iy < height - 1:
            row = from_row(row, d[iy + 1])
        d[iy] = np.minimum.accumulate((row + ramp)[::-1])[::-1] - ramp
    steps = np.minimum(d, _FAR).astype(np.float32)
    return np.minimum(steps / np.float32(3) * np.float32(_CELL), np.float32(MAX_DISTANCE))


def blocked_plane(passability, cls, footprint, bounds):
    """bool [iy, ix]: not crossable for ``cls``, under a footprint, or outside
    ``bounds`` ((x0, y0), (x1, y1); None: nothing is outside)."""
    passability = np.asarray(passability)
    blocked = ~balance.crossable(passability, cls)
    if footprint is not None:
        blocked |= np.asarray(footprint, dtype=bool)
    if bounds is not None:
        (x0, y0), (x1, y1) = bounds
        height, width = passability.shape
        xs = np.arange(width, dtype=np.float64) * _CELL
        ys = np.arange(height, dtype=np.float64) * _CELL
        out_x = (xs < min(x0, x1)) | (xs > max(x0, x1))
        out_y = (ys < min(y0, y1)) | (ys > max(y0, y1))
        blocked |= out_y[:, None] | out_x[None, :]
    return blocked


def ramp(distance):
    """(n, 3) uint8: the RAMP colour at each distance, linear, clamped."""
    distance = np.asarray(distance, dtype=np.float64).reshape(-1)
    xs = [at for at, _ in RAMP]
    return np.stack([np.rint(np.interp(distance, xs, [rgb[k] for _, rgb in RAMP])) for k in range(3)],
                    axis=-1).astype(np.uint8)


def ramp_rgba(distance, blocked):
    """(h, w, 4) uint8: the ramp colour, opaque; transparent where blocked."""
    distance = np.asarray(distance)
    shape = distance.shape
    rgba = np.zeros(shape + (4,), np.uint8)
    rgba[..., :3] = ramp(distance).reshape(shape + (3,))
    rgba[..., 3] = 255
    rgba[np.asarray(blocked, dtype=bool)] = 0
    return rgba


@dataclass(frozen=True, eq=False)
class OpennessMap:
    """One computed overlay; equality is identity (the views rebuild their
    meshes only for a new one)."""
    cls: str
    distance: np.ndarray       # float32 [iy, ix] world units
    blocked: np.ndarray        # bool [iy, ix]
    rgba: np.ndarray           # (h, w, 4) uint8, transparent where blocked
    vertices: np.ndarray       # (n, 6) float32 rows (x, y, z, ARGB, u, v)
    indices: np.ndarray        # uint32
    passable_count: int
    narrow_count: int
    unresolved: int            # types whose footprint is not known yet

    @property
    def summary(self):
        pending = (f"; {self.unresolved} types still resolving or unreadable, or unknown without game data "
                   f"(not counted as obstacles)" if self.unresolved else "")
        return (f"Openness ({balance.class_label(self.cls)}): {self.passable_count:,} crossable vertices; "
                f"{self.narrow_count:,} within {NARROW:g} units of an obstacle (red){pending}")


def openness_mesh(world, distance, blocked, quads=MESH_QUADS):
    """One quad per s x s block of cells (s chosen so the quads fit
    ``quads``) holding a crossable vertex, at the world height plus
    MESH_LIFT, in the ramp colour of the block's smallest crossable
    distance at MESH_ALPHA."""
    height, width = distance.shape
    empty = np.zeros((0, 6), np.float32), np.zeros(0, np.uint32)
    if height < 2 or width < 2:
        return empty
    blocked = np.asarray(blocked, dtype=bool)
    stride = max(1, math.ceil(math.sqrt((height - 1) * (width - 1) / quads)))
    r0 = np.arange(0, height - 1, stride)
    c0 = np.arange(0, width - 1, stride)
    r1 = np.minimum(r0 + stride, height - 1)
    c1 = np.minimum(c0 + stride, width - 1)

    def reduce(plane, op):
        return _blocks(_blocks(plane, r0, r1, 0, op), c0, c1, 1, op)
    open_distance = np.where(blocked, np.float32(np.inf), distance.astype(np.float32))
    nearest = reduce(open_distance, np.minimum)
    keep = np.isfinite(nearest)
    if not keep.any():
        return empty
    argb = _argb(ramp(nearest[keep]), MESH_ALPHA)
    rr0, cc0 = np.meshgrid(r0, c0, indexing="ij")
    rr1, cc1 = np.meshgrid(r1, c1, indexing="ij")
    rr0, cc0, rr1, cc1 = rr0[keep], cc0[keep], rr1[keep], cc1[keep]
    corner_rows = np.stack((rr0, rr0, rr1, rr1), axis=-1).reshape(-1)
    corner_cols = np.stack((cc0, cc1, cc1, cc0), axis=-1).reshape(-1)
    count = len(rr0)
    vertices = np.zeros((count * 4, 6), np.float32)
    vertices[:, 0] = corner_cols * _CELL
    vertices[:, 1] = corner_rows * _CELL
    ground = 0.0 if world is None else world[corner_rows, corner_cols]
    vertices[:, 2] = ground + np.float32(MESH_LIFT)
    vertices[:, 3] = np.repeat(argb, 4).view(np.float32)
    indices = (np.arange(count, dtype=np.uint32)[:, None] * 4 + _QUAD_INDICES).reshape(-1)
    return vertices, indices


def compute(passability, cls, rows, dims, bounds, world):
    """The overlay for ``cls`` over ``passability``. ``rows`` and ``dims``
    are as ``footprints.compute`` takes them (a type missing from ``dims``
    is still resolving, or unknown without game data, and an UNRESOLVED one
    failed to resolve: counted in the summary,
    and its cells are not obstacles until it resolves);
    ``bounds`` is the playable rectangle or None; ``world`` the world height
    plane or None (z 0)."""
    passability = np.asarray(passability)
    footprint, unresolved = footprints.footprint_mask(rows, dims, passability.shape)
    blocked = blocked_plane(passability, cls, footprint, bounds)
    distance = chamfer(blocked)
    rgba = ramp_rgba(distance, blocked)
    vertices, indices = openness_mesh(world, distance, blocked)
    crossable = ~blocked
    return OpennessMap(cls, distance, blocked, rgba, vertices, indices, int(np.count_nonzero(crossable)),
                       int(np.count_nonzero(crossable & (distance <= NARROW))), unresolved)
