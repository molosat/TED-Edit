"""Editor terrain geometry and passes, from pass40 sections 2 and 4 (no GPU)."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

CHUNK_CELLS = 31
CHUNK_VERTICES = 32


@lru_cache(maxsize=1)
def editor_normal_table():
    def halton(index, base):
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


def quantize_normals(normals, table=None):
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


def stencil_normals(z, cell=20.0):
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


_NORMALS_CACHE = []   # [(key, normals)], most recent last
_NORMALS_CACHE_SIZE = 2


def editor_normals(z, cell=20.0):
    """The editor's quantized vertex normals. The terrain, the prims and the
    overlays ask for the same heights in one sync, and the quantization costs
    seconds on a large map, so the last results are kept (read-only)."""
    z = np.ascontiguousarray(z, dtype=np.float32)
    key = (z.shape, float(cell), hash(z.tobytes()))
    for i, (cached, normals) in enumerate(_NORMALS_CACHE):
        if cached == key:
            _NORMALS_CACHE.append(_NORMALS_CACHE.pop(i))
            return normals
    normals = quantize_normals(stencil_normals(z, cell))
    normals.flags.writeable = False
    _NORMALS_CACHE.append((key, normals))
    del _NORMALS_CACHE[:-_NORMALS_CACHE_SIZE]
    return normals


def chunk_grid(grid, cx, cy):
    """THEORY: partial final chunks repeat the last row/column by clamping.
    Every shipped land map is a whole number of 31-cell chunks (pass49), so
    no trace can show the editor's rule; a map whose size is not 31k + 1
    would settle it."""
    rows = np.minimum(31 * cy + np.arange(32), grid.shape[0] - 1)
    cols = np.minimum(31 * cx + np.arange(32), grid.shape[1] - 1)
    return grid[rows[:, None], cols]


def chunk_geometry(z, normals, cx, cy, cell=20.0):
    rows = np.minimum(31 * cy + np.arange(32), z.shape[0] - 1)
    cols = np.minimum(31 * cx + np.arange(32), z.shape[1] - 1)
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
    def primitive_count(self):
        return self.indices.size // 3


def baked_chunk_indices(slots, cx, cy, hidden_slots=()):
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


def terrain_passes(slots, hidden_slots=(), hard_slots=()):
    """Yield row-major chunks, ascending slots, and row-major cells per pass.

    DECOMPILED FUN_1400b5c00 (pass49): the layer loader stores mini 0x23
    layer_hole at record +0x82 (hidden slots) and mini 0x12 layer_hard_edge
    at +0x81 (hard slots). OBSERVED trace_hole: no passes for a hole slot.
    """
    slots = np.asarray(slots)
    if slots.ndim != 2 or min(slots.shape) < 2 or not np.issubdtype(slots.dtype, np.integer):
        raise ValueError("Expected a slot grid with at least two rows and columns")
    hidden, hard = set(hidden_slots), set(hard_slots)
    for cy in range((slots.shape[0] - 2) // 31 + 1):
        for cx in range((slots.shape[1] - 2) // 31 + 1):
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
