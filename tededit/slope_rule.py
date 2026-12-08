"""The editor's slope rule: Reset Passability's Clear (1) / Steep (2) per vertex.

A numpy port of the kernel's ``ted_passreset._normal`` and
``ted_rotate._encode_normal``, step for step in binary32, including the
reciprocal multiply ``f32(1/length)``. The render path's ``stencil_normals``
divides instead, which can flip near-tie table picks, so it keeps its own.
Heights are int16 ``[iy, ix]``; a vertex is Steep when its quantised normal's
z is below ``NZ_LIMIT`` or it lies within 2 vertices of the border.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import kernel

CLEAR, STEEP = 1, 2
_BATCH = 4096
_NEAR_TIE = 1e-5
# Outside this distance of NZ_LIMIT the unquantised nz decides Steep alone:
# a quantised table pick crosses the limit at most 0.0354 from it (measured;
# test_slope_reset.test_steep_band_covers_the_table keeps a 2x margin).
STEEP_BAND = 0.08


@lru_cache(maxsize=1)
def _constants():
    rotate = kernel.import_kernel_module("ted_rotate")
    table = np.array(rotate.normal_table(), dtype=np.float32)
    return np.float32(rotate.HS), float(rotate.NZ_LIMIT), table


def warm():
    """Build the kernel normal table now (about 24 ms natively on first use),
    so the first readout or slope test inside a gesture does not pay it."""
    _constants()


def _window(heights, rows, cols):
    """Heights for the window plus a one-vertex halo, clamped per axis at the
    map edge (the kernel's independent axis clamps)."""
    height, width = heights.shape
    r = np.clip(np.arange(rows.start - 1, rows.stop + 1), 0, height - 1)
    c = np.clip(np.arange(cols.start - 1, cols.stop + 1), 0, width - 1)
    return heights[np.ix_(r, c)]


def _normals(heights, rows, cols):
    """(nx, ny, nz) float32 arrays for the window, unquantised."""
    hs = _constants()[0]
    p = _window(heights, rows, cols).astype(np.float32) * hs
    # hh(dx, dy) reads row y+dy, column x+dx.
    def hh(dx, dy):
        return p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]

    d1 = hh(1, 0) - hh(1, -1)
    a = ((d1 + d1) + (hh(1, -1) - hh(-1, -1))) + (hh(1, 1) - hh(-1, 1))
    d2 = hh(0, 1) - hh(-1, 1)
    b = ((d2 + d2) + (hh(-1, 1) - hh(-1, -1))) + (hh(1, 1) - hh(1, -1))
    f40, f80 = np.float32(40), np.float32(80)
    nx = b * f40 - f80 * a
    ny = f40 * a - b * f80
    nz = np.full_like(nx, np.float32(4800))
    length = np.sqrt((nx * nx + ny * ny) + nz * nz)
    # length >= 4800, so the kernel's zero-length branch never applies.
    k = np.float32(1) / length
    return nx * k, ny * k, nz * k


def _quantised_z(nx, ny, nz):
    """The z of each normal's table entry, chosen as ``_encode_normal`` does:
    near ties of the double dot are settled by the exact binary32 dot, first
    index first."""
    table = _constants()[2]
    t64 = table.astype(np.float64)
    flat = [v.reshape(-1) for v in (nx, ny, nz)]
    out = np.empty(flat[0].size, dtype=np.float32)
    for start in range(0, out.size, _BATCH):
        x, y, z = (v[start:start + _BATCH] for v in flat)
        dots = ((x.astype(np.float64)[:, None] * t64[None, :, 0]
                 + y.astype(np.float64)[:, None] * t64[None, :, 1])
                + z.astype(np.float64)[:, None] * t64[None, :, 2])
        near = dots.max(axis=1, keepdims=True) - dots <= _NEAR_TIE
        exact = ((x[:, None] * table[None, :, 0] + y[:, None] * table[None, :, 1])
                 + z[:, None] * table[None, :, 2])
        exact = np.where(near, exact, np.float32(-np.inf))
        out[start:start + len(x)] = table[exact.argmax(axis=1), 2]
    return out.reshape(nx.shape)


def _border(shape, rows, cols):
    height, width = shape
    iy = np.arange(rows.start, rows.stop)[:, None]
    ix = np.arange(cols.start, cols.stop)[None, :]
    return (ix < 2) | (ix >= width - 2) | (iy < 2) | (iy >= height - 2)


def _clip(heights, rows, cols):
    height, width = heights.shape
    r0, r1, _ = rows.indices(height)
    c0, c1, _ = cols.indices(width)
    return slice(r0, max(r0, r1)), slice(c0, max(c0, c1))


def steep_mask(heights, rows, cols, *, border=True):
    """True where the kernel's Reset Passability would write Steep, for the
    window ``heights[rows, cols]``; reads a one-vertex halo around it. With
    border=False only the slope decides (the 2-vertex border band is left out)."""
    heights = np.asarray(heights)
    rows, cols = _clip(heights, rows, cols)
    if rows.start == rows.stop or cols.start == cols.stop:
        return np.zeros((rows.stop - rows.start, cols.stop - cols.start), dtype=bool)
    limit = _constants()[1]
    steep = _quantised_z(*_normals(heights, rows, cols)) < limit
    return steep | _border(heights.shape, rows, cols) if border else steep


def steep_samples(heights: np.ndarray, rows: slice, cols: slice, sample_mask: np.ndarray) -> np.ndarray:
    """Apply the slope rule at masked vertices of a clipped window, without the border band."""
    normal_x: np.ndarray
    normal_y: np.ndarray
    normal_z: np.ndarray
    normal_x, normal_y, normal_z = _normals(heights, rows, cols)
    return _quantised_z(normal_x[sample_mask], normal_y[sample_mask], normal_z[sample_mask]) < nz_limit()


def nz_limit():
    """The kernel's Reset threshold on the quantised normal's z (0.96)."""
    return _constants()[1]


def steep_plane(heights):
    """``steep_mask`` over the whole grid without the border band, deciding
    directly where the unquantised nz is more than STEEP_BAND from the limit
    and quantising only the vertices near it."""
    heights = np.asarray(heights)
    height, width = heights.shape
    if not height or not width:
        return np.zeros((height, width), dtype=bool)
    limit = _constants()[1]
    nx, ny, nz = _normals(heights, slice(0, height), slice(0, width))
    steep = nz < limit
    near = np.abs(nz - np.float32(limit)) <= STEEP_BAND
    if near.any():
        steep[near] = _quantised_z(nx[near], ny[near], nz[near]) < limit
    return steep


def reset_slope_codes(passability, heights):
    """``reset_region`` over the whole grid: Clear and Steep replaced by the
    rule (the border band included), every other code kept (new uint16)."""
    heights = np.asarray(heights)
    plane = np.array(passability, dtype=np.uint16)
    rule = np.where(steep_plane(heights) | _border(heights.shape, slice(0, heights.shape[0]),
                                                    slice(0, heights.shape[1])), STEEP, CLEAR)
    replace = (plane == CLEAR) | (plane == STEEP)
    plane[replace] = rule[replace]
    return plane


def vertex_slope(heights, ix, iy):
    """(degrees from the unquantised normal, Steep by the slope rule) for
    vertex (ix, iy); the border band is not part of the second value."""
    nx, ny, nz = _normals(np.asarray(heights), slice(iy, iy + 1), slice(ix, ix + 1))
    z = float(nz[0, 0])
    steep = bool(_quantised_z(nx, ny, nz)[0, 0] < _constants()[1])
    return math.degrees(math.acos(min(max(z, -1.0), 1.0))), steep


def slope_degrees(heights, x, y):
    """acos(nz) of the unquantised editor normal at the vertex nearest world
    (x, y), in degrees."""
    heights = np.asarray(heights)
    height, width = heights.shape
    ix = min(max(int(round(x / 20.0)), 0), width - 1)
    iy = min(max(int(round(y / 20.0)), 0), height - 1)
    nz = float(_normals(heights, slice(iy, iy + 1), slice(ix, ix + 1))[2][0, 0])
    return math.degrees(math.acos(min(max(nz, -1.0), 1.0)))


def slope_plane(heights):
    """``slope_degrees`` at every vertex, as a float32 [iy, ix] array (the
    density scatter's slope filter reads it at the nearest vertex)."""
    heights = np.asarray(heights)
    height, width = heights.shape
    nz = _normals(heights, slice(0, height), slice(0, width))[2].astype(np.float64)
    return np.degrees(np.arccos(np.clip(nz, -1.0, 1.0))).astype(np.float32)


def slope_plane_world(heights_world: np.ndarray) -> np.ndarray:
    """``slope_plane`` of unquantised heights in world units (the kernel's height scale converts them back)."""
    height_scale, _, _ = _constants()
    return slope_plane(np.asarray(heights_world, dtype=np.float64) / float(height_scale))


def steep_plane_world(heights_world: np.ndarray) -> np.ndarray:
    """``steep_plane`` of unquantised heights in world units, as Reset Passability would code them once written."""
    height_scale, _, _ = _constants()
    return steep_plane(np.asarray(heights_world, dtype=np.float64) / float(height_scale))


def slope_window(heights, rows, cols):
    """``slope_plane(heights)[rows, cols]`` computed over the window only
    (its one-vertex halo read), as float32 degrees."""
    heights = np.asarray(heights)
    rows, cols = _clip(heights, rows, cols)
    if rows.start == rows.stop or cols.start == cols.stop:
        return np.zeros((rows.stop - rows.start, cols.stop - cols.start), dtype=np.float32)
    nz = _normals(heights, rows, cols)[2].astype(np.float64)
    return np.degrees(np.arccos(np.clip(nz, -1.0, 1.0))).astype(np.float32)


def reset_region(passability, heights, rows, cols):
    """The window of ``passability`` with codes Clear and Steep replaced by the
    rule and every other code kept (a new uint16 array)."""
    rows, cols = _clip(np.asarray(heights), rows, cols)
    window = np.array(passability[rows, cols], dtype=np.uint16)
    rule = np.where(steep_mask(heights, rows, cols), STEEP, CLEAR).astype(np.uint16)
    replace = (window == CLEAR) | (window == STEEP)
    window[replace] = rule[replace]
    return window
