"""The analysis tints on the terrain each 3D view draws (Phase 8), Qt-free:
the slope heat map, Openness, the footprints, Symmetry differences,
checkpoint differences and the auto-paint preview.

A tint is one colour per s x s block of cells (``BlockTint``), s the
smallest stride that keeps the blocks within QUADS. It is drawn on the
terrain's own triangles raised by LIFT, never as one quad between a block's
corners: on a map over QUADS cells (myrkr: 3 x 3 blocks) such a quad passes
under the peaks inside its block, in both renderers.

- OpenGL draws it with the terrain's own vertex and index buffers
  (``terrain.build_mesh``), each fragment coloured by the block it lies in;
- Direct3D 9 draws the terrain as chunks through the game's effects, so it
  drapes a mesh of every height sample (``drape``), split along the chunks'
  diagonal (terrain_surface.D3D), and point-samples the block colours from
  a texture (``canvas``) by the (u, v) the drape carries.

A new tint is a small texture: neither view uploads geometry for it. The
drape follows the heights the view draws in bands of BAND cell rows, and a
height edit rebuilds only the bands it touched."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

QUADS = 32768
LIFT = 0.5                # world units above the terrain, every tint
CELL = 20.0
BAND = 32                 # cell rows per drape mesh
_WHITE = np.array([0xFFFFFFFF], np.uint32).view(np.float32)[0]


def stride(shape, quads=QUADS):
    """Cells per block side on a vertex grid of ``shape``."""
    height, width = shape
    return max(1, math.ceil(math.sqrt(max(height - 1, 0) * max(width - 1, 0) / quads)))


def block_bounds(shape, step):
    """(r0, c0, r1, c1): each block's first and last vertex row and column
    (blocks share their edge vertices; the last one may be narrower)."""
    height, width = shape
    r0 = np.arange(0, height - 1, step)
    c0 = np.arange(0, width - 1, step)
    return r0, c0, np.minimum(r0 + step, height - 1), np.minimum(c0 + step, width - 1)


def block_of(shape, step, rows, cols):
    """The (block row, block column) holding each vertex: a vertex on the
    last row or column belongs to the last block."""
    r0, c0, _, _ = block_bounds(shape, step)
    return np.minimum(rows // step, len(r0) - 1), np.minimum(cols // step, len(c0) - 1)


def _power_of_two(n):
    return 1 << max(0, int(n) - 1).bit_length()


@dataclass(frozen=True, eq=False)
class BlockTint:
    """One straight RGBA colour per block, alpha 0 where nothing is drawn;
    ``shape`` is the vertex grid it was computed for."""
    rgba: np.ndarray       # (block rows, block columns, 4) uint8
    stride: int
    shape: tuple

    @property
    def empty(self):
        return not self.rgba.size or not self.rgba[..., 3].any()

    def span(self):
        """(first, stop) cell rows holding every drawn block, or None. The
        views draw only those rows of their row-major triangles."""
        drawn = np.flatnonzero(self.rgba[..., 3].any(axis=1)) if self.rgba.size else ()
        if not len(drawn):
            return None
        return int(drawn[0]) * self.stride, min((int(drawn[-1]) + 1) * self.stride, self.shape[0] - 1)

    def fits(self, shape):
        """Whether it was computed for a vertex grid of ``shape``."""
        return tuple(shape) == tuple(self.shape)


def block_tint(shape, colours, alpha, drawn=None, step=None):
    """A BlockTint of ``colours`` ((block rows, block columns, 3)) at
    ``alpha``, drawn where ``drawn`` (bool, every block when None)."""
    step = stride(shape) if step is None else step
    colours = np.asarray(colours, np.uint8)
    rgba = np.zeros(colours.shape[:2] + (4,), np.uint8)
    rgba[..., :3] = colours
    rgba[..., 3] = int(round(alpha * 255))
    if drawn is not None:
        rgba[~np.asarray(drawn, bool)] = 0
    return BlockTint(rgba, step, tuple(int(n) for n in shape))


def empty_tint(shape):
    rows, cols = shape
    blocks = (0, 0) if rows < 2 or cols < 2 else tuple(len(b) for b in block_bounds(shape, stride(shape))[:2])
    return BlockTint(np.zeros(blocks + (4,), np.uint8), stride(shape) if blocks[0] else 1,
                     (int(rows), int(cols)))


def first_marked(shape, marked, colour_of, alpha):
    """A BlockTint holding, in each block, the colour of its first marked
    vertex in row-major order (``marked``: flat vertex indices, ascending;
    ``colour_of``: their (n, 3) colours)."""
    height, width = shape
    if height < 2 or width < 2 or not len(marked):
        return empty_tint(shape)
    step = stride(shape)
    r0, c0, _, _ = block_bounds(shape, step)
    br, bc = block_of(shape, step, *np.divmod(np.asarray(marked), width))
    block = br * len(c0) + bc
    order = np.argsort(block, kind="stable")
    first = np.ones(len(order), bool)
    first[1:] = block[order][1:] != block[order][:-1]
    colours = np.zeros((len(r0) * len(c0), 3), np.uint8)
    drawn = np.zeros(len(colours), bool)
    chosen = order[first]
    colours[block[chosen]] = np.asarray(colour_of, np.uint8).reshape(-1, 3)[chosen]
    drawn[block[chosen]] = True
    return block_tint(shape, colours.reshape(len(r0), len(c0), 3), alpha, drawn.reshape(len(r0), len(c0)), step)


def canvas(tint):
    """The block colours on a power-of-two RGBA canvas, block (0, 0) at its
    top-left texel; the rest is clear."""
    rows, cols = tint.rgba.shape[:2]
    out = np.zeros((_power_of_two(rows), _power_of_two(cols), 4), np.uint8)
    out[:rows, :cols] = tint.rgba
    return out


def quads(shape):
    """(cells, 4) uint32 vertex indices of every cell, row-major, corners
    (0,0) (1,0) (1,1) (0,1): split them with terrain_surface's ``triangles``."""
    height, width = shape
    a = (np.arange(height - 1)[:, None] * width + np.arange(width - 1)).reshape(-1)
    return np.stack((a, a + 1, a + width + 1, a + width), axis=1).astype(np.uint32)


# The parts of a drape that follow only the grid's shape, built once per
# shape (the GUI thread rebuilds a drape for each height edit): the last
# two shapes' read-only arrays, most recent last.
_SHAPE_CACHE = []


def _for_shape(key, build):
    for i, (cached, value) in enumerate(_SHAPE_CACHE):
        if cached == key:
            _SHAPE_CACHE.append(_SHAPE_CACHE.pop(i))
            return value
    value = build()
    value.flags.writeable = False
    _SHAPE_CACHE.append((key, value))
    del _SHAPE_CACHE[:-4]
    return value


def triangles(shape, surface):
    """Every cell of a ``shape`` grid as ``surface`` (terrain_surface)
    splits it: flat uint32, two triangles per cell, row-major."""
    return _for_shape((tuple(shape), surface.name), lambda: surface.triangles(quads(shape)))


def _template(shape):
    height, width = shape
    step = stride(shape)
    r0, c0, _, _ = block_bounds(shape, step)
    pad_rows, pad_cols = _power_of_two(len(r0)), _power_of_two(len(c0))
    rows, cols = np.divmod(np.arange(height * width), width)
    vertices = np.empty((height * width, 6), np.float32)
    vertices[:, 0] = cols * CELL
    vertices[:, 1] = rows * CELL
    vertices[:, 2] = 0
    vertices[:, 3] = _WHITE
    vertices[:, 4] = cols / (step * pad_cols)
    vertices[:, 5] = rows / (step * pad_rows)
    return vertices


def bands(shape):
    """(first, last) vertex rows of each drape band: BAND cell rows each,
    neighbours sharing their edge row; the last may be shorter."""
    last_row = shape[0] - 1
    return [(first, min(first + BAND, last_row)) for first in range(0, last_row, BAND)]


def drape(heights, band=None, lift=LIFT):
    """(n, 6) float32 rows (x, y, z, ARGB white as a float, u, v): every
    height sample of ``heights`` (world units, as the view draws them) in
    vertex rows ``band`` (first, last; every row when None) at its height
    plus ``lift``. (u, v) maps the vertex onto ``canvas``: a point sampled
    anywhere in a cell reads its block's texel. A band's cells, row-major,
    are ``triangles((last - first + 1, width), surface)``."""
    heights = np.asarray(heights, np.float32)
    first, last = (0, heights.shape[0] - 1) if band is None else band
    width = heights.shape[1]
    template = _for_shape((heights.shape, "drape"), lambda: _template(heights.shape))
    vertices = template[first * width:(last + 1) * width].copy()
    np.add(heights[first:last + 1].reshape(-1), np.float32(lift), out=vertices[:, 2])
    return vertices
