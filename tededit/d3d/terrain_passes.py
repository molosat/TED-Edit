"""Editor terrain geometry and passes, from pass40 sections 2 and 4 (no GPU)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

CHUNK_CELLS = 31
CHUNK_VERTICES = 32


@lru_cache(maxsize=1)
def editor_normal_table() -> np.ndarray:
    def halton(index: int, base: int) -> float:
        value, weight = np.float32(0), np.float32(1)
        while index:
            weight = np.float32(weight / np.float32(base))
            value = np.float32(value + np.float32(index % base) * weight)
            index //= base
        return value

    h2 = np.array([halton(k, 2) for k in range(255)], dtype=np.float32)
    h3 = np.array([halton(k, 3) for k in range(255)], dtype=np.float32)
    angle = np.float32(2 * np.pi) * h2
    radius = np.sqrt(np.float32(1) - h3)
    table = np.empty((256, 3), dtype=np.float32)
    table[:255] = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), np.sqrt(h3)))
    table[255] = (0, 0, 1)
    table.flags.writeable = False
    return table


def quantize_normals(normals: list[list[int]] | np.ndarray, table: np.ndarray | None = None) -> np.ndarray:
    """Largest dot product; numpy argmax preserves the first index on ties."""
    table = editor_normal_table() if table is None else np.asarray(table, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    flat = normals.reshape(-1, 3)
    result = np.empty_like(flat)
    # Bound the temporary dot table for large maps; keep float32 arithmetic.
    for start in range(0, len(flat), 4096):
        batch = flat[start:start + 4096]
        dots = (batch[:, 0, None] * table[None, :, 0]
                + batch[:, 1, None] * table[None, :, 1]
                + batch[:, 2, None] * table[None, :, 2])
        result[start:start + len(batch)] = table[dots.argmax(axis=1)]
    return result.reshape(normals.shape)


def stencil_normals(z: np.ndarray, cell: float = 20.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    if z.ndim != 2 or not z.size or not np.isfinite(z).all() or not np.isfinite(cell) or cell <= 0:
        raise ValueError("Expected finite nonempty heights and positive cell size")
    p = np.pad(z, 1, mode="edge")
    # The centre differences are deliberately asymmetric (DECOMPILED pass40).
    gx = 2 * (p[1:-1, 2:] - p[:-2, 2:]) + p[:-2, 2:] - p[:-2, :-2] + p[2:, 2:] - p[2:, :-2]
    gy = 2 * (p[2:, 1:-1] - p[2:, :-2]) + p[2:, :-2] - p[:-2, :-2] + p[2:, 2:] - p[:-2, 2:]
    s = np.float32(cell)
    n = np.stack((2*s*gy - 4*s*gx, 2*s*gx - 4*s*gy, np.full_like(z, 12*s*s)), axis=-1)
    n /= np.sqrt(np.sum(n*n, axis=-1, keepdims=True))
    return n


_NORMALS_CACHE = []   # [(key, heights, normals)], most recent last
_NORMALS_CACHE_SIZE = 2
NORMALS_STATS = {"full": 0, "partial": 0}   # computations, for the call-count tests


def changed_box(changed: np.ndarray) -> tuple[int, int, int, int] | None:
    """(r0, r1, c0, c1), inclusive, around the True cells, or None."""
    rows, cols = np.flatnonzero(changed.any(axis=1)), np.flatnonzero(changed.any(axis=0))
    return None if not rows.size else (int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1]))


def _updated_normals(z: np.ndarray, base_z: np.ndarray, base_normals: np.ndarray, cell: float) -> np.ndarray:
    """``base_normals`` with the vertices whose 3x3 stencil reads a changed
    height recomputed. The stencil and the quantization are per vertex, so
    the result is the whole map's computation, bit for bit."""
    box = changed_box(z != base_z)
    if box is None:
        return base_normals
    rows, cols = z.shape
    # The vertices whose stencil reads a changed height, and the heights those
    # stencils read; at the map's edge the window's edge padding is the map's.
    r0, r1, c0, c1 = max(box[0] - 1, 0), min(box[1] + 1, rows - 1), max(box[2] - 1, 0), min(box[3] + 1, cols - 1)
    w0, w1, v0, v1 = max(r0 - 1, 0), min(r1 + 1, rows - 1), max(c0 - 1, 0), min(c1 + 1, cols - 1)
    window = stencil_normals(z[w0:w1 + 1, v0:v1 + 1], cell)[r0 - w0:r1 - w0 + 1, c0 - v0:c1 - v0 + 1]
    normals = base_normals.copy()
    normals[r0:r1 + 1, c0:c1 + 1] = quantize_normals(window)
    return normals


def editor_normals(z: np.ndarray, cell: float = 20.0) -> np.ndarray:
    """The editor's quantized vertex normals. The terrain, the prims and the
    overlays ask for the same heights in one sync, and the quantization costs
    seconds on a large map, so the last results are kept (read-only). An
    edited heightfield recomputes only the edit's neighbourhood from the
    latest result of the same size."""
    z = np.ascontiguousarray(z, dtype=np.float32)
    key = (z.shape, float(cell), hash(z.tobytes()))
    for i, (cached, _, normals) in enumerate(_NORMALS_CACHE):
        if cached == key:
            _NORMALS_CACHE.append(_NORMALS_CACHE.pop(i))
            return normals
    base = next((entry for entry in reversed(_NORMALS_CACHE) if entry[0][:2] == key[:2]), None)
    if base is not None and np.isfinite(z).all():
        normals = _updated_normals(z, base[1], base[2], cell)
        NORMALS_STATS["partial"] += 1
    else:
        normals = quantize_normals(stencil_normals(z, cell))
        NORMALS_STATS["full"] += 1
    normals.flags.writeable = False
    # A copy: the caller may later change its array in place.
    _NORMALS_CACHE.append((key, z.copy(), normals))
    del _NORMALS_CACHE[:-_NORMALS_CACHE_SIZE]
    return normals


def chunk_grid(grid: np.ndarray, cx: int, cy: int) -> np.ndarray:
    """THEORY: partial final chunks repeat the last row/column by clamping.
    Every shipped land map is a whole number of 31-cell chunks (pass49), so
    no trace can show the editor's rule; a map whose size is not 31k + 1
    would settle it."""
    rows = np.minimum(CHUNK_CELLS * cy + np.arange(CHUNK_VERTICES), grid.shape[0] - 1)
    cols = np.minimum(CHUNK_CELLS * cx + np.arange(CHUNK_VERTICES), grid.shape[1] - 1)
    return grid[rows[:, None], cols]


def chunk_geometry(z: np.ndarray, normals: np.ndarray, cx: int, cy: int,
                   cell: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    rows = np.minimum(CHUNK_CELLS * cy + np.arange(CHUNK_VERTICES), z.shape[0] - 1)
    cols = np.minimum(CHUNK_CELLS * cx + np.arange(CHUNK_VERTICES), z.shape[1] - 1)
    x, y = np.meshgrid(cols * cell, rows * cell)
    positions = np.stack((x, y, chunk_grid(z, cx, cy)), axis=-1).reshape(-1, 3)
    return np.asarray(positions, dtype=np.float32), chunk_grid(normals, cx, cy).reshape(-1, 3)


@dataclass(frozen=True)
class TerrainPass:
    cx: int
    cy: int
    slot: int
    alpha: np.ndarray
    indices: np.ndarray
    blendTexScale: np.ndarray
    blendTexOffset: np.ndarray

    @property
    def primitive_count(self) -> int:
        return self.indices.size // 3


def baked_chunk_indices(slots: np.ndarray, cx: int, cy: int,
                        hidden_slots: list[int] | set[int] | tuple = ()) -> np.ndarray:
    """The chunk's TerrainRenderBaked triangle list: every cell, row-major,
    (a, a+1, b+1), (a, b+1, b), except cells whose four corners are all on
    hole layers (OBSERVED trace_hole, pass49: 1626 of 1922 triangles where
    the hole cuts chunk (3, 3))."""
    grid = chunk_grid(np.asarray(slots), cx, cy)
    hole = np.isin(grid, list(set(hidden_slots)))
    keep = ~(hole[:-1, :-1] & hole[:-1, 1:] & hole[1:, :-1] & hole[1:, 1:])
    r, c = np.nonzero(keep)
    a = r * 32 + c
    return np.stack((a, a + 1, a + 33, a, a + 33, a + 32), axis=-1).ravel().astype(np.uint32)


def terrain_passes(slots: np.ndarray, hidden_slots=(), hard_slots=()):
    """Yield row-major chunks, ascending slots, and row-major cells per pass.

    DECOMPILED FUN_1400b5c00 (pass49): the layer loader stores mini 0x23
    layer_hole at record +0x82 (hidden slots) and mini 0x12 layer_hard_edge
    at +0x81 (hard slots). OBSERVED trace_hole: no passes for a hole slot.
    """
    slots = np.asarray(slots)
    if slots.ndim != 2 or min(slots.shape) < 2 or not np.issubdtype(slots.dtype, np.integer):
        raise ValueError("Expected a slot grid with at least two rows and columns")
    hidden, hard = set(hidden_slots), set(hard_slots)
    ny, nx = chunk_counts(slots.shape)
    for cy in range(ny):
        for cx in range(nx):
            yield from chunk_passes(slots, cx, cy, hidden, hard)


def present_slots(slots: np.ndarray) -> np.ndarray:
    """The slots on the grid, ascending (np.unique's answer, by counting)."""
    slots = np.asarray(slots)
    if slots.dtype == np.uint8:
        return np.flatnonzero(np.bincount(slots.ravel(), minlength=256)).astype(np.uint8)
    return np.unique(slots)


def chunk_counts(shape: tuple[int, int]) -> tuple[int, int]:
    """(rows, columns) of 31-cell chunks over a vertex grid of ``shape``."""
    return (shape[0] - 2) // 31 + 1, (shape[1] - 2) // 31 + 1


def chunk_passes(slots: np.ndarray, cx: int, cy: int, hidden_slots: list | set | tuple = (),
                 hard_slots: list | set | tuple = ()):
    """One chunk's passes in terrain_passes' order (ascending slots); they
    read only the chunk's own 32x32 slot grid."""
    hidden, hard = set(hidden_slots), set(hard_slots)
    grid = chunk_grid(slots, cx, cy)
    corners = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]), axis=-1)
    minimum = corners.min(axis=-1)
    for slot in map(int, np.unique(grid)):
        if slot in hidden:
            continue
        touches = np.any(corners == slot, axis=-1)
        alpha = grid == slot
        fill = touches & ((minimum == slot) | (slot in hard))
        alpha[:-1, :-1] |= fill
        alpha[:-1, 1:] |= fill
        alpha[1:, :-1] |= fill
        alpha[1:, 1:] |= fill
        r, c = np.nonzero(touches)
        a = r * 32 + c
        b = a + 32
        indices = np.stack((a, a+1, b+1, a, b+1, b), axis=-1).ravel().astype(np.uint32)
        yield TerrainPass(cx, cy, slot, alpha.astype(np.uint8)*255, indices,
                          np.array((1/640, 1/640, 0, 0), dtype=np.float32),
                          np.array((-(20*31*cx-10)/640, -(20*31*cy-10)/640, 0, 0), dtype=np.float32))


_PASS_TABLE_CACHE = []   # [(key, {(cx, cy): [TerrainPass]})], most recent last
_PASS_TABLE_CACHE_SIZE = 2
PASS_TABLE_STATS = {"built": 0}   # computations, for the call-count tests


def chunk_pass_table(slots: np.ndarray, hidden_slots: list | tuple = (), hard_slots: list | tuple = (),
                     grid_shape: tuple[int, int] | None = None) -> dict[tuple[int, int], list[TerrainPass]]:
    """Every chunk's passes (chunk_passes, row-major keys) for the chunk grid
    of ``grid_shape`` (the heights'; the slots' when omitted), kept for the
    last two grids and hole/hard sets. The ~600 chunks of a land map cost
    the GUI thread 0.15 s in its first frame; a background task builds the
    open map's table while the map is still being shown
    (scene.prepare_terrain), and the frame reads it. Shared passes are
    read-only to their scenes."""
    slots = np.asarray(slots)
    grid_shape = tuple(slots.shape if grid_shape is None else grid_shape)
    key = (slots.shape, slots.dtype.str, hash(slots.tobytes()), frozenset(hidden_slots), frozenset(hard_slots),
           grid_shape)
    for i, (cached, table) in enumerate(_PASS_TABLE_CACHE):
        if cached == key:
            _PASS_TABLE_CACHE.append(_PASS_TABLE_CACHE.pop(i))
            return table
    ny, nx = chunk_counts(grid_shape)
    table = {(cx, cy): list(chunk_passes(slots, cx, cy, hidden_slots, hard_slots))
             for cy in range(ny) for cx in range(nx)}
    PASS_TABLE_STATS["built"] += 1
    _PASS_TABLE_CACHE.append((key, table))
    del _PASS_TABLE_CACHE[:-_PASS_TABLE_CACHE_SIZE]
    return table


def chunks_touching(changed: np.ndarray) -> list:
    """Row-major (cx, cy) of the chunks whose 32x32 vertex grid (chunk_grid)
    holds a True vertex of the ``changed`` grid. Edge rows and columns
    belong to both neighbouring chunks."""
    changed = np.asarray(changed, dtype=bool)
    box = changed_box(changed)
    if box is None:
        return []
    rows, cols = changed.shape
    ny, nx = chunk_counts(changed.shape)
    out = []
    for cy in range(max((box[0] - 1) // 31, 0), min(box[1] // 31, ny - 1) + 1):
        r0, r1 = 31 * cy, min(31 * cy + 31, rows - 1)
        for cx in range(max((box[2] - 1) // 31, 0), min(box[3] // 31, nx - 1) + 1):
            c0, c1 = 31 * cx, min(31 * cx + 31, cols - 1)
            if changed[r0:r1 + 1, c0:c1 + 1].any():
                out.append((cx, cy))
    return out
