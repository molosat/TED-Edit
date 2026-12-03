"""Retail Tools > Rotate Map (OBSERVED/DECOMPILED, TED-Edit pass 24).

Terrain, stale-normal passability and object transforms follow the editor's
f32 operation order. light='bake' matches Rotate Map followed by Compute Terrain
Shadows (Ctrl+E, WM_COMMAND 32793); light='flat' keeps its pre-bake 255 fill.
The plain editor rotate bakes against stale collision data before rebuilding it
(FUN_1400B4EB0 before FUN_1400B4CD0) and is not reproduced offline.
All validation and replacement encoding precede mutation (including _source).
"""
from __future__ import annotations

import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from . import _native
from .ted_format import ChunkBody, CopyOnWrite, MiniBody, RawBody, TedFile
from .ted_objects import ObjectListUnreadable, _object_records, _transform_minis
from .ted_shift import _mini, _one, _path, _raw
from .ted_terrain import restaged


def f32(v):
    """Round a double result to IEEE binary32."""
    return struct.unpack('<f', struct.pack('<f', v))[0]


def _bits(v):
    return struct.unpack('<I', struct.pack('<f', v))[0]


def _constant(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


# S, HS, the 10000.0 sun reach, the 1e-4 determinant cut and _isclose's tolerances are
# copied in kernel/native/ted_native/src/shadow.rs; change both or the bakes disagree.
S = 20.0
INV = _constant(0x3D4CCCCD)
HS = _constant(0x3D480000)
DEG = _constant(0x3C8EFA35)
HALF = 0.5
TWO_PI = _constant(0x40C90FDB)
NZ_LIMIT = _constant(0x3F75C28F)
FLT_MAX = _constant(0x7F7FFFFF)
PIO4 = 0.7853981633974483
TWO_OVER_PI = 0.6366197723675814
P1 = 1.5707963267341256
P2 = 6.077100506506192e-11
C = (0.041666666666666664, -0.0013888888888888887,
     2.4801587301587298e-05, -2.755731922398589e-07)
SX = (-0.16666666666666666, 0.008333333333333333,
      -0.0001984126984126984, 2.7557319223985893e-06)


def _fma(a, b, c):
    # Python 3.12 has no math.fma. Fraction keeps the product and sum exact
    # until the single, correctly rounded conversion to double.
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def _sinpoly(r):
    x2 = r * r
    p = _fma(x2, SX[3], SX[2])
    p = _fma(p, x2, SX[1])
    p = _fma(p, x2, SX[0])
    return _fma(p, r * x2, r)


def _cospoly(r, fused):
    x2 = r * r
    t = _fma(x2, -0.5, 1.0) if fused else 1.0 - x2 * 0.5
    p = _fma(x2, C[3], C[2])
    p = _fma(p, x2, C[1])
    p = _fma(p, x2, C[0])
    return _fma(p, x2 * x2, t)


def _reduce(a):
    k = int(_fma(a, TWO_OVER_PI, 0.5))
    kd = float(k)
    hi = _fma(-kd, P1, a)
    return k & 3, hi - kd * P2


def _trig_input(x):
    try:
        x = f32(x)
    except (OverflowError, struct.error, TypeError) as exc:
        raise ValueError('CRT trig input must be finite with abs(x) < 2**24') from exc
    if not math.isfinite(x) or abs(x) >= 2**24:
        raise ValueError('CRT trig input must be finite with abs(x) < 2**24')
    return x, abs(x)


def cosf(x):
    """MSVC FMA-path cosf port for binary32 inputs with |x| < 2**24."""
    x, a = _trig_input(x)
    if a <= PIO4:
        if a < 0.0078125:
            return 1.0 if a < 0.0001220703125 else f32(_fma(-(x * 0.5), x, 1.0))
        return f32(_cospoly(x, False))
    q, r = _reduce(a)
    v = _sinpoly(r) if q & 1 else _cospoly(r, False)
    return f32(-v if ((q + 1) >> 1) & 1 else v)


def sinf(x):
    """MSVC FMA-path sinf port for binary32 inputs with |x| < 2**24."""
    x, a = _trig_input(x)
    if a <= PIO4:
        if a < 0.0078125:
            return x if a < 0.0001220703125 else f32(_fma(-(x * x * x), 0.16666666666666666, x))
        return f32(_sinpoly(x))
    q, r = _reduce(a)
    v = _cospoly(r, True) if q & 1 else _sinpoly(r)
    if q in (2, 3):
        v = -v
    if x < 0:
        v = -v
    return f32(v)


def _rotation_trig(th):
    bits = _bits(th)
    c = cosf(th) if ((bits >> 23) & 0xFF) > 0x3A else 1.0
    s = sinf(th) if (bits & 0x7F800000) > 0x1D000000 else th
    return c, s


def _halton(base, i):
    r, den = 0.0, f32(base)
    while i:
        d, i = i % base, i // base
        r = f32(r + f32(f32(d) / den))
        den = f32(den * base)
    return r


@lru_cache(maxsize=1)
def normal_table():
    """The editor's immutable 256-entry binary32 normal codebook."""
    entries = []
    for i in range(255):
        u, v = _halton(2, i), _halton(3, i)
        a = f32(TWO_PI * u)
        sq = f32(math.sqrt(f32(1 - v)))
        gate = (_bits(a) & 0x7F800000) > 0x1D000000
        cs, sn = (cosf(a), sinf(a)) if gate else (1.0, a)
        entries.append((f32(sq * cs), f32(sq * sn), f32(math.sqrt(v))))
    return tuple(entries) + ((0.0, 0.0, 1.0),)


def _height_grid(payload, n):
    return [[struct.unpack_from('<h', payload, 4 * (y * n + x))[0]
             for x in range(n)] for y in range(n)]


def _bilinear(grid, x, y):
    n = len(grid)
    x0, y0 = math.floor(f32(INV * x)), math.floor(f32(INV * y))

    def h(ix, iy):
        return f32(f32(grid[min(max(iy, 0), n - 1)][min(max(ix, 0), n - 1)]) * HS)

    fy = f32(f32(y - f32(f32(y0) * S)) * INV)
    l = f32(f32(f32(h(x0, y0 + 1) - h(x0, y0)) * fy) + h(x0, y0))
    r = f32(f32(f32(h(x0 + 1, y0 + 1) - h(x0 + 1, y0)) * fy) + h(x0 + 1, y0))
    return f32(f32(f32(f32(r - l) * f32(x - f32(f32(x0) * S))) * INV) + l)


def _rotate_xy(x, y, cx, c, s):
    dx, dy = f32(x - cx), f32(y - cx)
    return (f32(f32(f32(dx * c) - f32(dy * s)) + cx),
            f32(f32(f32(dx * s) + f32(dy * c)) + cx))


def _resample(payload, grid, n, cx, angle):
    c, s = _rotation_trig(f32(f32(360.0 - angle) * DEG))
    bound = f32(cx + cx)
    result = bytearray(4 * n * n)
    for j in range(n):
        for i in range(n):
            x, y = _rotate_xy(f32(f32(i) * S), f32(f32(j) * S), cx, c, s)
            offset = 4 * (j * n + i)
            if 0 <= x < bound and 0 <= y < bound:
                col = min(max(math.floor(f32(f32(INV * x) + HALF)), 0), n - 1)
                row = min(max(math.floor(f32(f32(INV * y) + HALF)), 0), n - 1)
                height = math.trunc(f32(_bilinear(grid, x, y) / HS))
                struct.pack_into('<hBB', result, offset, height, payload[4 * (row * n + col) + 2], 255)
            else:
                struct.pack_into('<I', result, offset, 0xFF000000)
    return result


def _normal(grid, x, y):
    n = len(grid)

    def hh(dx, dy):
        return f32(f32(grid[min(max(y + dy, 0), n - 1)][min(max(x + dx, 0), n - 1)]) * HS)

    d1 = f32(hh(1, 0) - hh(1, -1))
    a = f32(f32(f32(d1 + d1) + f32(hh(1, -1) - hh(-1, -1))) + f32(hh(1, 1) - hh(-1, 1)))
    d2 = f32(hh(0, 1) - hh(-1, 1))
    b = f32(f32(f32(d2 + d2) + f32(hh(-1, 1) - hh(-1, -1))) + f32(hh(1, 1) - hh(1, -1)))
    nx, ny, nz = f32(f32(b * 40) - f32(80 * a)), f32(f32(40 * a) - f32(b * 80)), 4800.0
    length = f32(math.sqrt(f32(f32(f32(nx * nx) + f32(ny * ny)) + f32(nz * nz))))
    if length > 0:
        k = f32(1 / length)
        return f32(nx * k), f32(ny * k), f32(nz * k)
    return nx, ny, nz


def _encode_normal(normal, table):
    nx, ny, nz = normal
    dots = [nx * ex + ny * ey + nz * ez for ex, ey, ez in table]
    maximum = max(dots)
    best, idx = -FLT_MAX, 0
    # A normalized vector's f32 dot-rounding error is far below 1e-5.
    # Keep near ties, then compare exact f32 dots in original table order.
    for i, dot in enumerate(dots):
        if maximum - dot <= 1e-5:
            ex, ey, ez = table[i]
            d = f32(f32(f32(nx * ex) + f32(ny * ey)) + f32(nz * ez))
            if d > best:
                best, idx = d, i
    return idx


def _passability(grid):
    n, table = len(grid), normal_table()
    result = bytearray(4 * n * n)
    for y in range(n):
        for x in range(n):
            idx = _encode_normal(_normal(grid, x, y), table)
            code = 2 if (table[idx][2] < NZ_LIMIT or x < 2 or x >= n - 2
                         or y < 2 or y >= n - 2) else 1
            struct.pack_into('<I', result, 4 * (x * n + y), code)
    return bytes(result)


def _ray_cells(px, py, ex, ey, n):
    """Supercover 2D DDA, yielding cells and segment entry/exit parameters.

    Border-aligned rays visit both sides; corner crossings also visit the two
    side cells at the crossing instant. Parameters refer to P0 + t*e.
    """
    limit = (n - 1) * S
    if n < 2 or not (0 <= px <= limit and 0 <= py <= limit):
        return
    ix, iy = math.floor(px / S), math.floor(py / S)
    bx, by = px == ix * S, py == iy * S
    sx, sy = (1 if ex > 0 else -1 if ex < 0 else 0), (1 if ey > 0 else -1 if ey < 0 else 0)
    # On a boundary, choose the cell in the direction of travel.
    if bx and sx < 0:
        ix -= 1
    if by and sy < 0:
        iy -= 1

    def neighbours(x, y, start, end):
        xs = (x, x - 1) if bx and sx == 0 else (x,)
        ys = (y, y - 1) if by and sy == 0 else (y,)
        for cy in ys:
            for cx in xs:
                if 0 <= cx < n - 1 and 0 <= cy < n - 1:
                    yield cx, cy, start, end

    # Cells touched only by the start point (including an outward border ray).
    if bx or by:
        for cy in ((math.floor(py / S) - 1, math.floor(py / S)) if by else (iy,)):
            for cx in ((math.floor(px / S) - 1, math.floor(px / S)) if bx else (ix,)):
                if 0 <= cx < n - 1 and 0 <= cy < n - 1:
                    yield cx, cy, 0.0, 0.0
    entry = 0.0
    while ((0 <= ix < n - 1 or (sx == 0 and bx and ix == n - 1))
           and (0 <= iy < n - 1 or (sy == 0 and by and iy == n - 1))):
        tx = (((ix + (sx > 0)) * S - px) / ex) if sx else math.inf
        ty = (((iy + (sy > 0)) * S - py) / ey) if sy else math.inf
        end = min(tx, ty, 1.0)
        yield from neighbours(ix, iy, entry, end)
        if end >= 1.0:
            return
        # Conservative near ties cover roundoff at geometric corners too.
        corner = math.isclose(tx, ty, rel_tol=1e-12, abs_tol=1e-15)
        if corner:
            # Cover the entire tiny interval of a near tie, so height pruning
            # is conservative for descending rays as well as ascending rays.
            corner_end = min(max(tx, ty), 1.0)
            yield from neighbours(ix + sx, iy, end, corner_end)
            yield from neighbours(ix, iy + sy, end, corner_end)
        if tx <= ty or corner:
            ix += sx
        if ty <= tx or corner:
            iy += sy
        entry = end


def _triangle_hit(origin, direction, a, b, c):
    """Two-sided segment Moller-Trumbore (FUN_140177420), all doubles."""
    ex, ey, ez = direction
    e1x, e1y, e1z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    e2x, e2y, e2z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    px, py, pz = ey * e2z - ez * e2y, ez * e2x - ex * e2z, ex * e2y - ey * e2x
    det = e1x * px + e1y * py + e1z * pz
    if abs(det) < 1e-4:
        return False
    inv = 1.0 / det
    sx, sy, sz = origin[0] - a[0], origin[1] - a[1], origin[2] - a[2]
    u = (sx * px + sy * py + sz * pz) * inv
    if not 0 <= u <= 1:
        return False
    qx, qy, qz = sy * e1z - sz * e1y, sz * e1x - sx * e1z, sx * e1y - sy * e1x
    w = (ex * qx + ey * qy + ez * qz) * inv
    if w < 0 or u + w > 1:
        return False
    t = (e2x * qx + e2y * qy + e2z * qz) * inv
    return 0 < t < 1


def _light(payload, grid, mode, water, z, tilt):
    """Bake byte 3 of every sample in ``payload`` (a bytearray) in place.

    ``grid`` is the signed height plane as rows (``_height_grid``). Uses
    numpy when it imports (the CLI tools promise standard-library-only use,
    so it stays optional); both paths give the same bytes
    (test_ted_shadows_numpy pins them against each other).
    """
    np = _numpy()
    if np is None:
        _light_python(payload, grid, mode, water, z, tilt)
    else:
        _light_numpy(np, payload, np.asarray(grid, dtype=np.int64), mode, water, z, tilt)


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _sun_direction(azimuth: float, tilt: float) -> tuple[float, float, float]:
    """The unit vector toward the sun, shared by every bake so they march identical rays."""
    return (math.cos(tilt) * math.sin(azimuth), -math.cos(tilt) * math.cos(azimuth), math.sin(tilt))


def _light_python(payload, grid, mode, water, z, tilt):
    """The reference bake: one segment per vertex marched through
    _ray_cells, triangles tested with _triangle_hit, then the raster blur."""
    n = len(grid)
    d = _sun_direction(z, tilt)
    mesh = [[(x * S, y * S, h * HS) for x, h in enumerate(row)]
            for y, row in enumerate(grid)]
    maxima = [[max(mesh[y][x][2], mesh[y][x + 1][2],
                    mesh[y + 1][x][2], mesh[y + 1][x + 1][2])
               for x in range(n - 1)] for y in range(n - 1)]
    maximum = max(v[2] for row in mesh for v in row)
    raw = [[255] * n for _ in range(n)]
    for y in range(n):
        for x in range(n):
            v = mesh[y][x]
            p0 = tuple(a + b for a, b in zip(v, d))
            p1 = tuple(a + 10000.0 * b for a, b in zip(v, d))
            e = tuple(b - a for a, b in zip(p0, p1))
            if mode and e[2] != 0 and 0 < (water - p0[2]) / e[2] < 1:
                raw[y][x] = 0
                continue
            for cx, cy, entry, end in _ray_cells(p0[0], p0[1], e[0], e[1], n):
                entry_z = p0[2] + entry * e[2]
                if d[2] > 0 and entry_z > maximum:
                    break
                if maxima[cy][cx] < min(entry_z, p0[2] + end * e[2]):
                    continue
                a, b = mesh[cy][cx], mesh[cy][cx + 1]
                c, last = mesh[cy + 1][cx + 1], mesh[cy + 1][cx]
                if (_triangle_hit(p0, e, a, b, c)
                        or _triangle_hit(p0, e, a, c, last)):
                    raw[y][x] = 0
                    break
    for r in range(1, n - 1):
        for c in range(1, n - 1):
            raw[r][c] = sum(raw[y][x] for y in range(r - 1, r + 2)
                            for x in range(c - 1, c + 2)) // 9
    for y in range(n):
        for x in range(n):
            payload[4 * (y * n + x) + 3] = raw[y][x]


# --- the vectorised bake (2026-10-23) ---------------------------------------
#
# The same computation as _light_python, ray by ray and operation by
# operation, run for all rays at once. Every float is an IEEE double formed
# by the same operations in the same order (numpy evaluates each binary op
# on its own; nothing is fused or reassociated), the sun vector comes from
# the same math.sin/cos calls, and the traversal replays _ray_cells' state
# machine per ray, including its boundary starts, corner near-ties and
# exits. A vertex is shadowed iff a cell the reference tests before it
# stops is not pruned and one of its two triangles is hit; the reference
# stops at the first hit, or at the first yielded cell whose entry height
# clears the whole map when the sun is above the horizon, and so does this.

def _segment_hits(np, ox, oy, oz, ex, ey, ez, ax, ay, az, bx, by, bz, cx, cy, cz):
    """_triangle_hit, elementwise."""
    e1x, e1y, e1z = bx - ax, by - ay, bz - az
    e2x, e2y, e2z = cx - ax, cy - ay, cz - az
    px, py, pz = ey * e2z - ez * e2y, ez * e2x - ex * e2z, ex * e2y - ey * e2x
    det = e1x * px + e1y * py + e1z * pz
    ok = ~(np.abs(det) < 1e-4)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inv = 1.0 / det
        sx, sy, sz = ox - ax, oy - ay, oz - az
        u = (sx * px + sy * py + sz * pz) * inv
        ok &= (0 <= u) & (u <= 1)
        qx, qy, qz = sy * e1z - sz * e1y, sz * e1x - sx * e1z, sx * e1y - sy * e1x
        w = (ex * qx + ey * qy + ez * qz) * inv
        ok &= ~((w < 0) | (u + w > 1))
        t = (e2x * qx + e2y * qy + e2z * qz) * inv
        ok &= (0 < t) & (t < 1)
    return ok


class _Tracer:
    """The mesh, its per-cell maxima and every ray's segment."""

    def __init__(self, np, heights, p0, e, d2):
        n = heights.shape[0]
        self.np, self.n = np, n
        self.coords = np.arange(n, dtype=np.float64) * S
        self.vz = vz = heights.astype(np.float64) * HS
        self.maxima = np.maximum(np.maximum(vz[:-1, :-1], vz[:-1, 1:]),
                                 np.maximum(vz[1:, :-1], vz[1:, 1:]))
        self.maximum = vz.max()
        self.p0, self.e = p0, e
        self.up = d2 > 0

    def group(self, rays, xs, ys, entry, end, shadowed):
        """One neighbours() call per ray: candidate cells are every
        (xs[i], ys[j]) pair, sharing ``entry`` and ``end``. Returns a mask of
        the rays that stop here (they cleared the map, or hit); hits are
        recorded in ``shadowed``."""
        np, n = self.np, self.n
        cells = []
        yielded = np.zeros(len(rays), dtype=bool)
        for cy in ys:
            for cx in xs:
                valid = (0 <= cx) & (cx < n - 1) & (0 <= cy) & (cy < n - 1)
                cells.append((cx, cy, valid))
                yielded |= valid
        z0, ez = self.p0[2][rays], self.e[2][rays]
        entry_z = z0 + entry * ez
        stop = yielded & self.up & (entry_z > self.maximum)
        low = np.minimum(entry_z, z0 + end * ez)
        hit = np.zeros(len(rays), dtype=bool)
        for cx, cy, valid in cells:
            pick = np.flatnonzero(valid & ~stop & ~hit)
            if not len(pick):
                continue
            gx, gy = cx[pick], cy[pick]
            tested = ~(self.maxima[gy, gx] < low[pick])
            pick, gx, gy = pick[tested], gx[tested], gy[tested]
            if len(pick):
                hit[pick] = self._cell_hits(rays[pick], gx, gy)
        shadowed[rays[hit]] = True
        return stop | hit

    def _cell_hits(self, rays, gx, gy):
        np, xy, vz = self.np, self.coords, self.vz
        o = tuple(v[rays] for v in self.p0)
        e = tuple(v[rays] for v in self.e)
        x0, x1, y0, y1 = xy[gx], xy[gx + 1], xy[gy], xy[gy + 1]
        a = (x0, y0, vz[gy, gx])
        b = (x1, y0, vz[gy, gx + 1])
        c = (x1, y1, vz[gy + 1, gx + 1])
        last = (x0, y1, vz[gy + 1, gx])
        hits = _segment_hits(np, *o, *e, *a, *b, *c)
        pick = np.flatnonzero(~hits)
        if len(pick):
            hits[pick] = _segment_hits(
                np, *(v[pick] for v in o), *(v[pick] for v in e),
                *(v[pick] for v in a), *(v[pick] for v in c), *(v[pick] for v in last))
        return hits


def _isclose(np, a, b):
    """math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15), elementwise
    (CPython's formula: equal, or both finite and within either bound)."""
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(b - a)
        close = ((diff <= np.abs(1e-12 * b)) | (diff <= np.abs(1e-12 * a))
                 | (diff <= 1e-15))
    return (a == b) | (np.isfinite(a) & np.isfinite(b) & close)


def _light_numpy(np, payload, heights, mode, water, z, tilt):
    """_light_python for an (n, n) integer height array, vectorised."""
    n = heights.shape[0]
    d = _sun_direction(z, tilt)
    coords = np.arange(n, dtype=np.float64) * S
    vx = np.tile(coords, n)
    vy = np.repeat(coords, n)
    vz = (heights.astype(np.float64) * HS).ravel()
    p0 = (vx + d[0], vy + d[1], vz + d[2])
    e = ((vx + 10000.0 * d[0]) - p0[0], (vy + 10000.0 * d[1]) - p0[1],
         (vz + 10000.0 * d[2]) - p0[2])
    shadowed = np.zeros(n * n, dtype=bool)
    if mode:
        with np.errstate(divide="ignore", invalid="ignore"):
            q = (water - p0[2]) / e[2]
        shadowed |= (e[2] != 0) & (0 < q) & (q < 1)
    if n >= 2:
        limit = (n - 1) * S
        rays = np.flatnonzero(~shadowed & (0 <= p0[0]) & (p0[0] <= limit)
                              & (0 <= p0[1]) & (p0[1] <= limit))
        if len(rays):
            _march(np, _Tracer(np, heights, p0, e, d[2]), rays, shadowed)
    rows = np.where(shadowed, 0, 255).reshape(n, n).tolist()
    # The reference blurs in place in raster order: each sample sees the
    # blurred row above it and the blurred sample to its left.
    for r in range(1, n - 1):
        above, here, below = (np.asarray(rows[k]) for k in (r - 1, r, r + 1))
        partial = (above[:-2] + above[1:-1] + above[2:] + here[1:-1] + here[2:]
                   + below[:-2] + below[1:-1] + below[2:]).tolist()
        row = rows[r]
        left = row[0]
        for c in range(1, n - 1):
            left = row[c] = (partial[c - 1] + left) // 9
    out = np.frombuffer(payload, dtype=np.uint8)
    out[3::4] = np.asarray(rows, dtype=np.uint8).ravel()


def _march(np, tracer, rays, shadowed):
    """_ray_cells, and the tests _light_python runs per cell, for ``rays``."""
    n, (p0x, p0y, _), (ex, ey, _) = tracer.n, tracer.p0, tracer.e
    px, py = p0x[rays], p0y[rays]
    fx, fy = np.floor(px / S), np.floor(py / S)
    ix, iy = fx.astype(np.int64), fy.astype(np.int64)
    bx, by = px == fx * S, py == fy * S
    rx, ry = ex[rays], ey[rays]
    sx = (rx > 0).astype(np.int64) - (rx < 0).astype(np.int64)
    sy = (ry > 0).astype(np.int64) - (ry < 0).astype(np.int64)
    ix -= bx & (sx < 0)
    iy -= by & (sy < 0)
    none = -1  # a coordinate no cell has
    # Cells touched only by the start point (entry and end 0).
    start = np.flatnonzero(bx | by)
    if len(start):
        sbx, sby = bx[start], by[start]
        cols = [np.where(sbx, fx[start] - 1, ix[start]).astype(np.int64),
                np.where(sbx, fx[start], none).astype(np.int64)]
        rows = [np.where(sby, fy[start] - 1, iy[start]).astype(np.int64),
                np.where(sby, fy[start], none).astype(np.int64)]
        zero = np.zeros(len(start))
        stopped = tracer.group(rays[start], cols, rows, zero, zero, shadowed)
        keep = np.ones(len(rays), dtype=bool)
        keep[start[stopped]] = False
        rays, ix, iy, bx, by, sx, sy = (v[keep] for v in (rays, ix, iy, bx, by, sx, sy))
    entry = np.zeros(len(rays))
    while len(rays):
        live = ((((0 <= ix) & (ix < n - 1)) | ((sx == 0) & bx & (ix == n - 1)))
                & (((0 <= iy) & (iy < n - 1)) | ((sy == 0) & by & (iy == n - 1))))
        if not live.all():
            rays, ix, iy, bx, by, sx, sy, entry = (
                v[live] for v in (rays, ix, iy, bx, by, sx, sy, entry))
            if not len(rays):
                break
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(sx != 0, ((ix + (sx > 0)) * S - p0x[rays]) / ex[rays], np.inf)
            ty = np.where(sy != 0, ((iy + (sy > 0)) * S - p0y[rays]) / ey[rays], np.inf)
        end = np.minimum(np.minimum(tx, ty), 1.0)
        # neighbours(): both columns on a vertical border ray, both rows on
        # a horizontal one.
        wide_x, wide_y = bx & (sx == 0), by & (sy == 0)
        left, below = np.where(wide_x, ix - 1, none), np.where(wide_y, iy - 1, none)
        stopped = tracer.group(rays, [ix, left], [iy, below], entry, end, shadowed)
        stopped |= end >= 1.0
        corner = ~stopped & _isclose(np, tx, ty)
        pick = np.flatnonzero(corner)
        if len(pick):
            cut = np.minimum(np.maximum(tx[pick], ty[pick]), 1.0)
            nx, ny = ix[pick] + sx[pick], iy[pick] + sy[pick]
            first = tracer.group(rays[pick], [nx, np.where(wide_x[pick], nx - 1, none)],
                                 [iy[pick], below[pick]], end[pick], cut, shadowed)
            later = np.flatnonzero(~first)
            if len(later):
                sub = pick[later]
                first[later] = tracer.group(
                    rays[sub], [ix[sub], left[sub]],
                    [ny[later], np.where(wide_y[sub], ny[later] - 1, none)],
                    end[sub], cut[later], shadowed)
            stopped[pick] |= first
        keep = ~stopped
        ix = (ix + np.where((tx <= ty) | corner, sx, 0))[keep]
        iy = (iy + np.where((ty <= tx) | corner, sy, 0))[keep]
        rays, bx, by, sx, sy = (v[keep] for v in (rays, bx, by, sx, sy))
        entry = end[keep]


def _lighting_inputs(ted):
    props = _one(ted, _path(1, 0x101, 0))
    if not isinstance(props.body, MiniBody):
        raise ValueError('terrain water properties must be mini-framed')
    mode = _mini(props.body.minis, 0x16, 4, 'water render mode must be a u32 mini 0x16')
    water = _mini(props.body.minis, 0x15, 4, 'water height must be a f32 mini 0x15')
    payload = _raw(ted, _path(1, 0x100, 8)).body.payload
    minis, offset = [], 0
    while offset < len(payload):
        if offset + 2 > len(payload):
            raise ValueError('active environment minis are truncated')
        ident, size = payload[offset:offset + 2]
        end = offset + 2 + size
        if end > len(payload):
            raise ValueError('active environment minis are truncated')
        minis.append((ident, payload[offset + 2:end]))
        offset = end
    if not minis or minis[0][0] != 0x25 or len(minis[0][1]) != 4:
        raise ValueError('active environment first mini must be u32 0x25')
    index = struct.unpack('<I', minis[0][1])[0]
    envs = ted.find_all(_path(1, 0x100, 4, 6))
    if index >= len(envs) or not isinstance(envs[index].body, MiniBody):
        raise ValueError('active environment index must select an existing mini-framed record')
    tilt = _mini(envs[index].body.minis, 0x0B, 4, 'sun tilt must be a f32 mini 0x0B')
    z = _mini(envs[index].body.minis, 0x08, 4, 'sun Z angle must be a f32 mini 0x08')
    water, tilt = struct.unpack('<f', water.payload)[0], struct.unpack('<f', tilt.payload)[0]
    z = struct.unpack('<f', z.payload)[0]
    if not math.isfinite(water):
        raise ValueError('water height must be finite')
    _trig_input(tilt)
    _trig_input(z)
    return struct.unpack('<I', mode.payload)[0], water, z, tilt


def _shadow_flag(ted):
    """Terrain-props u8 mini 0x11 mirrors terrain+0x124 (DECOMPILED/OBSERVED pass 24).

    The bake FUN_1400B4EB0 sets it; the terrain update FUN_1400B4CD0 clears it,
    so a plain Rotate Map saves 0 and Compute Terrain Shadows saves 1.
    """
    props = _one(ted, _path(1, 0x101, 0))
    if not isinstance(props.body, MiniBody):
        return None
    matches = [m for m in props.body.minis if m.mini_id == 0x11]
    if not matches:
        return None
    if len(matches) != 1 or len(matches[0].payload) != 1:
        raise ValueError('shadow-valid flag must be a single u8 mini 0x11')
    return matches[0]


def compute_terrain_shadows(ted: TedFile, *, in_place: bool = True,
                            restage_from: bytes | None = None) -> TedFile:
    """Bake current-grid byte 3 as Tools > Compute Terrain Shadows (Ctrl+E).

    Refusals preserve the tree and source cache; all other bytes are untouched.
    By default the bake edits ``ted`` and returns it. ``in_place=False``
    leaves ``ted`` untouched and returns a copy-on-write tree that shares
    every node off the heightfield and terrain-properties paths with it and
    keeps no cached source, so a caller can bake a parse it still reads
    (the tree its save gates share). With ``in_place=False``,
    ``restage_from`` (the bytes ``ted`` is the sealed parse of) makes that
    copy carry its bytes when it can (``ted_terrain.restaged``); the
    in-place bake ignores it.
    """
    terrain = _raw(ted, _path(1, 0x101, 5))
    payload = terrain.body.payload
    n = math.isqrt(len(payload) // 4)
    if n == 0 or len(payload) != 4 * n * n:
        raise ValueError('terrain grid length must be 4*N*N for positive integer N')
    lighting: tuple[int, float, float, float] = _lighting_inputs(ted)
    _shadow_flag(ted)  # refuse a malformed flag before any work
    result = bytearray(payload)
    # An accelerator built before the bake was added still parses; numpy bakes then.
    bake_shadow_plane: Callable[[bytes, int, int, float, tuple[float, float, float]], bytes] | None
    bake_shadow_plane = getattr(_native.native, 'bake_shadow_plane', None)
    if bake_shadow_plane is not None:
        mode, water, azimuth, tilt = lighting
        result[3::4] = bake_shadow_plane(bytes(payload), n, mode, water,
                                         _sun_direction(azimuth, tilt))
    elif (np := _numpy()) is None:
        _light_python(result, _height_grid(payload, n), *lighting)
    else:
        heights = np.frombuffer(payload, dtype='<i2')[0::2].reshape(n, n).astype(np.int64)
        _light_numpy(np, result, heights, *lighting)
    if not in_place:
        private = CopyOnWrite(ted)
        private.own_all(_path(1, 0x101, 5))
        private.own_all(_path(1, 0x101, 0))
        ted = private.tree
        terrain = _raw(ted, _path(1, 0x101, 5))
    flag = _shadow_flag(ted)
    terrain.body = RawBody(bytes(result))
    if flag is not None:
        flag.payload = b'\x01'
    ted._source = None
    if not in_place and restage_from is not None:
        return restaged(private, restage_from)
    return ted


def _rotate_teams(root, objects, deleted, width):
    if not isinstance(root.body, ChunkBody):
        raise ValueError('team table must be a ChunkBody of 0x0B entries')
    children, replacements = [], []
    for entry in root.body.children:
        if entry.type_id != 0x0B or not isinstance(entry.body, MiniBody):
            raise ValueError('team entry must be a mini-framed 0x0B')
        minis = entry.body.minis
        if ([m.mini_id for m in minis] != [0x0C, 0x0D, 0x0E, 0x0F]
                or any(len(m.payload) != 4 for m in minis)):
            raise ValueError('team entry must contain exactly u32/u32/f32/f32 minis 0x0C..0x0F')
        key = struct.unpack('<I', minis[0].payload)[0]
        if key in deleted:
            continue
        matches = objects.get(key, [])
        if len(matches) != 1:
            raise ValueError('team entry key must match exactly one kept object')
        children.append(entry)
        for m, value in zip(minis[2:], matches[0]):
            replacements.append((m, struct.pack('<f', f32(f32(value) / width))))
    return children, replacements


def _rotate_pairs(root, cx, c, s):
    if not isinstance(root.body, RawBody):
        raise ValueError('root 3 must have a raw payload')
    payload = root.body.payload
    if len(payload) < 4 or len(payload) != 4 + 8 * struct.unpack('<I', payload[:4])[0]:
        raise ValueError('root 3 length must be 4 + 8*count')
    return payload[:4] + b''.join(struct.pack('<2f', *_rotate_xy(x, y, cx, c, s))
                                  for x, y in struct.iter_unpack('<2f', payload[4:]))


@dataclass(frozen=True)
class RotateReport:
    deleted_object_ids: tuple[int, ...]
    light_rule: str


def rotate_map(ted: TedFile, angle: float, *,
               vertical_offsets: Mapping[int, float] | None = None,
               light: str = 'bake') -> RotateReport:
    """Rotate a land map in place; refusals preserve the tree and source cache.

    light='bake' matches Rotate Map plus Compute Terrain Shadows; 'flat' keeps
    the pre-bake 255 fill and needs no lighting inputs. Teams follow kept object
    positions; root 3 pairs turn without deletion. Hints, tracks, decals and
    heap-pointer minis stay untouched.
    """
    if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not 0 < angle < 360:
        raise ValueError('angle must be a real int or float with 0 < angle < 360')
    angle = f32(angle)
    if light not in ('bake', 'flat'):
        raise ValueError("light must be 'bake' or 'flat'")
    if vertical_offsets is not None and not isinstance(vertical_offsets, Mapping):
        raise ValueError('vertical_offsets must be a mapping')
    root_ids = [r.type_id for r in ted.roots]
    if (len(set(root_ids)) != len(root_ids) or not {0, 1} <= set(root_ids)
            or not set(root_ids) <= {0, 1, 2, 3}):
        raise ValueError('root chunks must be 0 and 1, with optional 2 and 3')
    terrain = _raw(ted, _path(1, 0x101, 5))
    passability = _raw(ted, _path(1, 0x10A))
    length = len(terrain.body.payload)
    n = math.isqrt(length // 4)
    if n == 0 or length != 4 * n * n:
        raise ValueError('terrain grid length must be 4*N*N for positive integer N')
    if len(passability.body.payload) != length:
        raise ValueError('passability grid length must match terrain grid')
    dimensions = [ted.find_all((("c", 0), ("m", ident))) for ident in (0x10, 0x11)]
    if any(dimensions):
        for ident in (0x10, 0x11):
            node = _one(ted, (("c", 0), ("m", ident)))
            if len(node.payload) != 4 or struct.unpack('<f', node.payload)[0] != f32(n * S):
                raise ValueError('world_width/world_height must both equal f32(N*20)')
    for path in (_path(1, 0x102, 0), _path(1, 0x102, 8)):
        for node in ted.find_all(path):
            if not isinstance(node.body, RawBody) or node.body.payload:
                raise ValueError(f'non-empty unsupported chunk {path!r}')
    lighting = _lighting_inputs(ted) if light == 'bake' else None
    flag = _shadow_flag(ted)
    for path in (_path(1, 0x102), _path(1, 0x102, 1)):
        nodes = ted.find_all(path)
        if len(nodes) > 1 or any(not isinstance(node.body, ChunkBody) for node in nodes):
            raise ValueError(f'unreadable object records at {path!r}')
    try:
        records = _object_records(ted)
    except ObjectListUnreadable as exc:
        raise ValueError(f'unreadable object records: {exc}') from exc
    # Validate even records that will be deleted before doing the grid work.
    transforms = []
    for index, record in enumerate(records):
        minis = _transform_minis(record) or []
        position = _mini(minis, 4, 12, f'object record {index} lacks a 12-byte position mini 0x04')
        rotation = _mini(minis, 5, 12, f'object record {index} lacks a 12-byte rotation mini 0x05')
        oid = _mini(minis, 0, 4, f'object record {index} lacks a u32 id mini 0x00')
        crc = _mini(minis, 1, 4, f'object record {index} lacks a u32 type CRC mini 0x01')
        mirror = _mini(minis, 0x12, 12, 'rotation mirror mini 0x12 must be 12 bytes') if any(
            m.mini_id == 0x12 for m in minis) else None
        x, y, _ = struct.unpack('<3f', position.payload)
        yaw = struct.unpack('<3f', rotation.payload)[2]
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError(f'object record {index} x/y/yaw must be finite')
        transforms.append((record, position, rotation, mirror,
                           struct.unpack('<I', oid.payload)[0], struct.unpack('<I', crc.payload)[0]))
    cx = f32(f32(f32(n) * S) * HALF)
    grid = _height_grid(terrain.body.payload, n)
    replacements, deleted, deleted_nodes = [], [], set()
    objects, team_children, pairs_payload = {}, None, None
    try:
        rotated = _resample(terrain.body.payload, grid, n, cx, angle)
        codes = _passability(grid)  # Deliberately use PRE-rotation normals.
        new_grid = _height_grid(rotated, n)
        if lighting is not None:
            _light(rotated, new_grid, *lighting)
        c, s = _rotation_trig(f32(angle * DEG))
        lo, hi = f32(f32(cx - cx) + 100), f32(f32(cx + cx) - 100)
        for record, position, rotation, mirror, oid, crc in transforms:
            x, y, _ = struct.unpack('<3f', position.payload)
            nx, ny = _rotate_xy(x, y, cx, c, s)
            if nx < lo or nx > hi or ny < lo or ny > hi:
                deleted.append(oid)
                deleted_nodes.add(id(record))
                continue
            off = 0.0 if vertical_offsets is None else vertical_offsets.get(crc, 0.0)
            if isinstance(off, bool) or not isinstance(off, (int, float)) or not math.isfinite(off):
                raise ValueError(f'vertical offset for type {crc:#x} must be a finite real number')
            z = f32(f32(off) + _bilinear(new_grid, nx, ny))
            replacements.append((position, struct.pack('<3f', nx, ny, z)))
            objects.setdefault(oid, []).append((nx, ny))
            yaw = struct.unpack('<3f', rotation.payload)[2]
            if yaw > 0:
                v = f32(yaw + angle)
                while v >= 360:
                    wrapped = f32(v + (-360))
                    if wrapped == v:
                        raise ValueError('object yaw is too large for f32 wrapping')
                    v = wrapped
                while v < 0:
                    v = f32(v + 360)
                payload = rotation.payload[:8] + struct.pack('<f', v)
                replacements.append((rotation, payload))
                if mirror is not None:
                    replacements.append((mirror, payload))
        if 2 in root_ids:
            teams = _one(ted, _path(2))
            team_children, team_replacements = _rotate_teams(
                teams, objects, set(deleted), f32(f32(n) * S))
            replacements.extend(team_replacements)
        if 3 in root_ids:
            pairs = _one(ted, _path(3))
            pairs_payload = _rotate_pairs(pairs, cx, c, s)
        rotated = bytes(rotated)
    except (OverflowError, struct.error) as exc:
        raise ValueError('rotated value exceeds its stored numeric range') from exc
    container = _one(ted, _path(1, 0x102, 1)) if deleted else None
    children = ([child for child in container.body.children if id(child) not in deleted_nodes]
                if container is not None else None)
    report = RotateReport(tuple(deleted), 'terrain-shadow-bake' if light == 'bake' else 'flat')
    # Commit only after every validation and replacement encoding succeeds.
    terrain.body = RawBody(rotated)
    passability.body = RawBody(codes)
    for mini, payload in replacements:
        mini.payload = payload
    if container is not None:
        container.body.children = children
    if team_children is not None:
        teams.body.children = team_children
    if pairs_payload is not None:
        pairs.body = RawBody(pairs_payload)
    if flag is not None:
        flag.payload = b'\x01' if light == 'bake' else b'\x00'
    ted._source = None
    return report
