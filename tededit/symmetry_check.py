"""The symmetry checker (Phase 8 X6, P8-D6): Check map rule C11 and the
Symmetry differences layer, Qt-free.

Under the live mirror mode, a vertex differs when its height differs from
its mirror image's by more than a tolerance (raw height steps) or its slot
differs at all; an object differs when no object of the same kind lies
within a tolerance of its mirror image. Team_NN types match any team (Mirror
map half renumbers teams), and an object on the axis matches itself. The 2D
map draws ``rgba``; both 3D views draw ``vertices`` and ``indices``, quads
laid out as the slope heat map's."""

import math
from dataclasses import dataclass

import numpy as np

from . import gameplay, symmetry
from .slope_map import _QUAD_INDICES, _argb

OBJECT_TOLERANCE = 20.0      # world units (P8-Q3)
HEIGHT_TOLERANCE = 2         # raw height steps (P8-Q3)
PATCH = 16                   # vertices per terrain finding's side
MAX_TERRAIN_FINDINGS = 50
HEIGHT_RGB = (255, 140, 0)
SLOT_RGB = (0, 200, 255)
BOTH_RGB = (255, 0, 255)
OBJECT_RGB = (255, 40, 40)
OPACITY_2D = 0.7
MESH_ALPHA = 0.6
MESH_LIFT = 0.65
MESH_QUADS = 32768
MIRROR_REASON = "Choose a live mirror mode (Mirror, in the Tools settings) to compare against"
NOTE = ("Vertices whose height or slot differs from their mirror image, and objects with no mirrored "
        "counterpart of their type, under the live mirror mode")
_CELL = symmetry.CELL


def match_key(name, type_crc):
    """What a mirrored counterpart must share: the type name (upper case),
    any team for a Team_NN type, the CRC for a type with no name."""
    if not name:
        return type_crc
    if gameplay.team_of(name) is not None:
        return gameplay.team_type(name, 0).upper()
    return name.upper()


def _whole(rule, height, width):
    return symmetry.vertex_map(rule, slice(0, height), slice(0, width), width, height)[2]


def terrain_differences(heights, layers, mode, height_tolerance):
    """(height_diff, slot_diff) bool planes: a vertex whose height differs
    from an image's by more than ``height_tolerance`` raw steps, or whose
    slot differs from it at all, under any rule of ``mode``."""
    heights = np.asarray(heights).astype(np.int32)
    height, width = heights.shape
    height_diff = np.zeros(heights.shape, bool)
    slot_diff = np.zeros(heights.shape, bool)
    slots = None if layers is None else np.asarray(layers)
    for rule in symmetry.rules(mode):
        transform = _whole(rule, height, width)
        height_diff |= np.abs(heights - transform(heights)) > height_tolerance
        if slots is not None:
            slot_diff |= slots != transform(slots)
    return height_diff, slot_diff


_ANY, _UNNAMED = object(), object()       # every object; the objects whose type has no name


def unnamed(key):
    """A match key of a type with no name (its CRC): it cannot say whether
    a differently-keyed counterpart (another team's Team_NN) is its image."""
    return isinstance(key, int) and not isinstance(key, bool)


def compare_objects(rows, mode, width, height, tolerance):
    """(unmatched, uncertain). ``unmatched``: ((objectid, image index), ...)
    in row order, each object (rows of (objectid, key, x, y)) whose on-grid
    image under some rule (the first that certainly fails) has no object of
    the same key within ``tolerance``. ``uncertain``: the objectids with no
    certain failure under any rule but some image where it is not certain
    (unknown means don't claim): an unnamed type with some object near its
    image, or a named one with an unnamed-type object near it. A spatial hash per key, the 3 x 3 neighbouring cells;
    no all-pairs loop."""
    tolerance = max(0.0, float(tolerance))
    cell = max(tolerance, 1.0)
    limit = tolerance * tolerance
    buckets = {}
    for _objectid, key, x, y in rows:
        if math.isfinite(x) and math.isfinite(y):
            where = (math.floor(x / cell), math.floor(y / cell))
            for bucket in (key, _ANY, *((_UNNAMED,) if unnamed(key) else ())):
                buckets.setdefault(bucket, {}).setdefault(where, []).append((float(x), float(y)))

    def near(key, x, y):
        cells = buckets.get(key)
        if not cells:
            return False
        cx, cy = math.floor(x / cell), math.floor(y / cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for px, py in cells.get((cx + dx, cy + dy), ()):
                    if (px - x) ** 2 + (py - y) ** 2 <= limit:
                        return True
        return False
    out, uncertain = [], []
    for objectid, key, x, y in rows:
        if not (math.isfinite(x) and math.isfinite(y)):
            uncertain.append(objectid)        # no position to mirror: not compared, and said so
            continue
        # Every image is judged: a definite failure under any rule wins
        # over an uncertain one (4-way: an unnamed type uncertain under X
        # may still have nothing at all at its Y or 180 image).
        definite, doubt = None, False
        for mx, my, k in symmetry.images(mode, x, y, width, height):
            if near(key, mx, my):
                continue
            if near(_ANY if unnamed(key) else _UNNAMED, mx, my):
                doubt = True
                continue
            definite = k
            break
        if definite is not None:
            out.append((objectid, definite))
        elif doubt:
            uncertain.append(objectid)
    return tuple(out), tuple(uncertain)


def unmatched_objects(rows, mode, width, height, tolerance):
    """The certain half of compare_objects."""
    return compare_objects(rows, mode, width, height, tolerance)[0]


@dataclass(frozen=True, eq=False)
class SymmetryReport:
    """One computed check; equality is identity (the views rebuild their
    meshes only for a new one)."""
    mode: str
    height_diff: np.ndarray    # bool [iy, ix]
    slot_diff: np.ndarray      # bool [iy, ix]
    unmatched: tuple           # ((objectid, image index), ...)
    rgba: np.ndarray           # (h, w, 4) uint8, transparent where nothing differs
    vertices: np.ndarray       # (n, 6) float32 rows (x, y, z, ARGB, u, v)
    indices: np.ndarray        # uint32
    height_count: int
    slot_count: int
    object_count: int
    uncertain: tuple = ()      # objectids not compared: a type with no name (unknown means don't claim)

    @property
    def summary(self):
        unknown = (f"; {len(self.uncertain)} objects of types with no name not compared (no game data)"
                   if self.uncertain else "")
        return (f"Symmetry differences ({self.mode} mirror): {self.height_count:,} vertices differ in height, "
                f"{self.slot_count:,} in slot; {self.object_count} objects have no counterpart{unknown}")


def symmetry_mesh(world, rgba, quads=MESH_QUADS):
    """One quad per s x s block of cells (s chosen so the quads fit
    ``quads``) holding a coloured vertex, at the world height plus
    MESH_LIFT, in the colour of its first coloured vertex (row-major) at
    MESH_ALPHA."""
    height, width = rgba.shape[:2]
    empty = np.zeros((0, 6), np.float32), np.zeros(0, np.uint32)
    if height < 2 or width < 2:
        return empty
    marked = np.flatnonzero(rgba[..., 3].reshape(-1) > 0)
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
    colour = rgba.reshape(-1, 4)[marked[order[first]], :3]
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


def compute(heights, layers, rows, mode, world, *, object_tolerance=OBJECT_TOLERANCE,
            height_tolerance=HEIGHT_TOLERANCE):
    """The check of ``heights`` (raw), ``layers`` (slots, or None) and
    ``rows`` ((objectid, key, x, y), every object, hidden ones included)
    under ``mode``; ``world`` is the world height plane (or None: z 0)."""
    heights = np.asarray(heights)
    height, width = heights.shape
    height_diff, slot_diff = terrain_differences(heights, layers, mode, height_tolerance)
    rows = list(rows)
    unmatched, uncertain = compare_objects(rows, mode, width, height, object_tolerance)
    rgba = np.zeros((height, width, 4), np.uint8)
    both = height_diff & slot_diff
    rgba[height_diff & ~both] = (*HEIGHT_RGB, 255)
    rgba[slot_diff & ~both] = (*SLOT_RGB, 255)
    rgba[both] = (*BOTH_RGB, 255)
    where = {objectid: (x, y) for objectid, _key, x, y in rows}
    for objectid, _k in unmatched:
        x, y = where[objectid]
        ix, iy = int(round(x / _CELL)), int(round(y / _CELL))
        rgba[max(0, iy - 1):max(0, iy + 2), max(0, ix - 1):max(0, ix + 2)] = (*OBJECT_RGB, 255)
    vertices, indices = symmetry_mesh(world, rgba)
    return SymmetryReport(mode, height_diff, slot_diff, unmatched, rgba, vertices, indices,
                          int(np.count_nonzero(height_diff)), int(np.count_nonzero(slot_diff)), len(unmatched),
                          uncertain)


def terrain_patches(report, source):
    """((count, (x, y) world centre), ...): each PATCH x PATCH block holding
    differing vertices on the ``source`` side (closed), by count
    descending, then row and column."""
    differs = report.height_diff | report.slot_diff
    height, width = differs.shape
    iy, ix = np.nonzero(differs)
    if not len(iy):
        return ()
    keep = symmetry.in_source(report.mode, source, ix * _CELL, iy * _CELL, width, height, closed=True)
    iy, ix = iy[keep], ix[keep]
    if not len(iy):
        return ()
    cols_n = (width + PATCH - 1) // PATCH
    block = (iy // PATCH) * cols_n + ix // PATCH
    counts = np.bincount(block, minlength=((height + PATCH - 1) // PATCH) * cols_n)
    found = np.flatnonzero(counts)
    out = []
    for b in found:
        br, bc = divmod(int(b), cols_n)
        r0, c0 = br * PATCH, bc * PATCH
        r1, c1 = min(r0 + PATCH, height) - 1, min(c0 + PATCH, width) - 1
        out.append((int(counts[b]), ((c0 + c1) / 2 * _CELL, (r0 + r1) / 2 * _CELL), br, bc))
    out.sort(key=lambda p: (-p[0], p[2], p[3]))
    return tuple((n, centre) for n, centre, _br, _bc in out)
