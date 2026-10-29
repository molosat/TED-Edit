"""The Footprints layer's compute (Phase 8 X3, P8-D6), Qt-free.

Each object's full obstacle rectangle (the placement footprint the 2D
blocking uses, ``placement_tools.footprint_cells`` without collision
triangles) is painted in its owner's colour. The 2D map draws ``rgba``;
both 3D views draw ``vertices`` and ``indices``, quads laid out as the slope
heat map's. ``cells`` keeps each object's cells for the selection highlight,
which the GUI thread rebuilds without a recompute."""

import math
from dataclasses import dataclass

import numpy as np

from .placement_tools import UNRESOLVED, is_unresolved
from .slope_map import _QUAD_INDICES, _argb

OWNER_RGB = ((230, 60, 60), (60, 120, 230), (60, 190, 80), (240, 200, 40), (170, 80, 210), (40, 200, 210),
             (240, 130, 30), (240, 110, 180), (140, 200, 40), (120, 90, 50), (90, 90, 160), (255, 255, 255))
NO_OWNER_RGB = (160, 160, 160)
SELECTED_RGB = (255, 255, 0)
OPACITY_2D = 0.5
MESH_ALPHA = 0.45
MESH_LIFT = 0.6
MESH_QUADS = 32768
SELECTION_CELLS = 4096
NOTE = ("Footprints are the full obstacle rectangles (Obstacle_Width and the other sizes, or the model's "
        "collision box); they are not yet trimmed to the collision mesh")
NONE, NO_OWNER = -1, -2
_COLOURS = np.array(OWNER_RGB + (NO_OWNER_RGB,), np.uint8)      # index 12: no owner
_CELL = 20.0
_EMPTY_CELLS = np.zeros((0, 2), np.int32)


@dataclass(frozen=True, eq=False)
class FootprintMap:
    """One computed overlay; equality is identity (the views rebuild their
    meshes only for a new one)."""
    owners: np.ndarray         # int16 [iy, ix]: NONE, NO_OWNER or owner % 12
    cells: dict                # objectid -> (n, 2) int32 cell x, y
    rgba: np.ndarray           # (h, w, 4) uint8, transparent where NONE
    vertices: np.ndarray       # (n, 6) float32 rows (x, y, z, ARGB, u, v)
    indices: np.ndarray        # uint32
    objects: int               # objects with at least one footprint cell
    types: int                 # their types
    unresolved: int            # types whose dims are not known (resolving or failed)

    @property
    def summary(self):
        pending = f"; {self.unresolved} types still resolving or unreadable" if self.unresolved else ""
        return f"Footprints: {self.objects:,} objects of {self.types} types{pending}. {NOTE}"

    def cells_of(self, ids):
        """The union of ``ids``' cells (each once), at most SELECTION_CELLS."""
        parts = [self.cells[i] for i in ids if i in self.cells]
        if not parts:
            return _EMPTY_CELLS
        cells = np.concatenate(parts) if len(parts) > 1 else parts[0]
        if len(parts) > 1:
            cells = _distinct(cells, self.owners.shape[1])
        return cells[:SELECTION_CELLS]


def _distinct(cells, width):
    """``cells`` without repeats (sorted by row, then column)."""
    if len(cells) < 2:
        return cells
    linear = cells[:, 1].astype(np.int64) * width + cells[:, 0]
    order = np.argsort(linear, kind="stable")
    linear = linear[order]
    keep = np.ones(len(linear), bool)
    keep[1:] = linear[1:] != linear[:-1]
    return cells[order[keep]]


def _samples(dims, cache):
    """The rectangle's local sample offsets, every ten world units, as
    ``placement_tools.footprint_cells`` lays them out."""
    found = cache.get(dims)
    if found is None:
        w, h, xo, yo = dims
        u = np.arange(max(0, math.ceil(w / 10.)), dtype=np.float64)
        v = np.arange(max(0, math.ceil(h / 10.)), dtype=np.float64)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        found = cache[dims] = (uu.reshape(-1) * 10. + xo, vv.reshape(-1) * 10. + yo)
    return found


def object_cells(x, y, heading, dims, shape, cache):
    """One object's cells inside the grid, each once; the same cells as
    ``placement_tools.footprint_cells(x, y, heading, *dims)`` (no triangles)."""
    if not all(math.isfinite(v) for v in (x, y, heading, *dims)):
        return _EMPTY_CELLS
    lx, ly = _samples(dims, cache)
    if not len(lx):
        return _EMPTY_CELLS
    angle = math.radians(heading)
    c, s = math.cos(angle), math.sin(angle)
    # The same float order as footprint_cells: (x + c*lx) - s*ly, truncated.
    px = x + c * lx - s * ly
    py = y + s * lx + c * ly
    ix = ((px + 10.) / 20.).astype(np.int64)
    iy = ((py + 10.) / 20.).astype(np.int64)
    height, width = shape
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    cells = np.stack((ix[inside], iy[inside]), axis=1).astype(np.int32)
    return _distinct(cells, width)


def footprint_mesh(world, owners, quads=MESH_QUADS):
    """One quad per s x s block of cells (s chosen so the quads fit
    ``quads``) that holds a footprint cell, at the world height plus
    MESH_LIFT, in the colour of the block's first footprint cell (row-major)
    at MESH_ALPHA."""
    height, width = owners.shape
    empty = np.zeros((0, 6), np.float32), np.zeros(0, np.uint32)
    if height < 2 or width < 2:
        return empty
    marked = np.flatnonzero(owners.reshape(-1) != NONE)
    if not len(marked):
        return empty
    stride = max(1, math.ceil(math.sqrt((height - 1) * (width - 1) / quads)))
    rows_n = len(range(0, height - 1, stride))
    cols_n = len(range(0, width - 1, stride))
    r, c = np.divmod(marked, width)
    block = np.minimum(r // stride, rows_n - 1) * cols_n + np.minimum(c // stride, cols_n - 1)
    order = np.argsort(block, kind="stable")
    sorted_blocks = block[order]
    first = np.ones(len(sorted_blocks), bool)
    first[1:] = sorted_blocks[1:] != sorted_blocks[:-1]
    blocks = sorted_blocks[first]
    owner = owners.reshape(-1)[marked[order[first]]]
    colour = _COLOURS[np.where(owner == NO_OWNER, len(OWNER_RGB), owner)]
    argb = _argb(colour, MESH_ALPHA)
    br, bc = np.divmod(blocks, cols_n)
    r0, c0 = br * stride, bc * stride
    r1, c1 = np.minimum(r0 + stride, height - 1), np.minimum(c0 + stride, width - 1)
    corner_rows = np.stack((r0, r0, r1, r1), axis=-1).reshape(-1)
    corner_cols = np.stack((c0, c1, c1, c0), axis=-1).reshape(-1)
    count = len(blocks)
    vertices = np.zeros((count * 4, 6), np.float32)
    vertices[:, 0] = corner_cols * _CELL
    vertices[:, 1] = corner_rows * _CELL
    ground = 0.0 if world is None else world[corner_rows, corner_cols]
    vertices[:, 2] = ground + np.float32(MESH_LIFT)
    vertices[:, 3] = np.repeat(argb, 4).view(np.float32)
    indices = (np.arange(count, dtype=np.uint32)[:, None] * 4 + _QUAD_INDICES).reshape(-1)
    return vertices, indices


def compute(rows, dims, shape, world):
    """The overlay of ``rows`` ((objectid, type_crc, x, y, heading, owner) in
    roster order) on a grid of ``shape`` (the height plane's). ``dims`` maps
    a type CRC to its (w, h, xo, yo), None (a type without a footprint) or
    placement_tools.UNRESOLVED (failed to resolve); a type missing from
    ``dims`` is still resolving. Both are unresolved: counted, drawn as
    nothing. A later row's cells overwrite an earlier one's colour.
    ``world`` is the world height plane (or None: z 0)."""
    shape = tuple(int(n) for n in shape)
    owners = np.full(shape, NONE, np.int16)
    cells, cache = {}, {}
    types, unresolved = set(), set()
    for objectid, type_crc, x, y, heading, owner in rows:
        size = dims.get(type_crc, UNRESOLVED)
        if is_unresolved(size):
            unresolved.add(type_crc)
            continue
        if not size:
            continue
        found = object_cells(float(x), float(y), float(heading), tuple(float(v) for v in size), shape, cache)
        if not len(found):
            continue
        cells[objectid] = found
        types.add(type_crc)
        owners[found[:, 1], found[:, 0]] = NO_OWNER if owner is None else int(owner) % len(OWNER_RGB)
    rgba = np.zeros(shape + (4,), np.uint8)
    shown = owners != NONE
    index = np.where(owners == NO_OWNER, len(OWNER_RGB), owners)
    rgba[..., :3] = _COLOURS[np.where(shown, index, 0)]
    rgba[..., 3] = np.where(shown, 255, 0).astype(np.uint8)
    rgba[~shown, :3] = 0
    vertices, indices = footprint_mesh(world, owners)
    return FootprintMap(owners, cells, rgba, vertices, indices, len(cells), len(types), len(unresolved))


def footprint_mask(rows, dims, shape):
    """(bool plane of ``shape``, unresolved types): every footprint cell of
    ``rows`` (as ``compute`` takes them), the same cells as ``compute`` and
    ``placement_tools.footprint_cells`` give; a type missing from ``dims``
    (still resolving) or UNRESOLVED there (failed) is counted, not drawn."""
    shape = tuple(int(n) for n in shape)
    mask = np.zeros(shape, bool)
    cache, unresolved = {}, set()
    for _objectid, type_crc, x, y, heading, _owner in rows:
        size = dims.get(type_crc, UNRESOLVED)
        if is_unresolved(size):
            unresolved.add(type_crc)
            continue
        if not size:
            continue
        found = object_cells(float(x), float(y), float(heading), tuple(float(v) for v in size), shape, cache)
        if len(found):
            mask[found[:, 1], found[:, 0]] = True
    return mask, len(unresolved)
