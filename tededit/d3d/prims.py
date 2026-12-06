"""Editor decal and track prims for the D3D9 view, from pass41 (no Qt, no DLL).

Every routine follows the editor's float32 arithmetic in expression order, so
vertex positions, the exact-position vertex sharing and the index order match
the traced vertex and index buffers. The functions it ports are named in each
docstring; pass41 records the evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
import struct
from typing import TYPE_CHECKING

import numpy as np

from .terrain_passes import editor_normals

if TYPE_CHECKING:
    from ..features import TrackInfo
    from ..features import DecalInfo, TrackInfo
    from .terrain_lighting import TerrainLighting

F = np.float32
_0, _HALF, _1, _2, _4 = F(0), F(.5), F(1), F(2), F(4)
CELL = F(20)
INV_CELL = F(1) / F(20)

FVF_PRIM = 0x152   # XYZ | NORMAL | DIFFUSE | TEX1, stride 36
FVF_LINE = 0x142   # XYZ | DIFFUSE | TEX1, stride 24
PRIM_VERTEX = np.dtype([("position", "<f4", 3), ("normal", "<f4", 3),
                        ("colour", "<u4"), ("uv", "<f4", 2)])
LINE_VERTEX = np.dtype([("position", "<f4", 3), ("colour", "<u4"), ("uv", "<f4", 2)])
assert PRIM_VERTEX.itemsize == 36 and LINE_VERTEX.itemsize == 24

# pass37 section 5: FUN_1400eee10 maps the render mode to these effects.
MODE_EFFECTS = ("PrimOpaque", "PrimAdditive", "PrimAlpha", "PrimModulate",
                "PrimDepthSpriteAdditive", "PrimDepthSpriteAlpha", "PrimDepthSpriteModulate",
                "PrimDiffuseAlpha", "StencilDarken", "StencilDarkenFinalBlur", "PrimHeat",
                "PrimParticleBumpAlpha", "PrimDecalBumpAlpha", None)
TRACK_MODE = 7
MARKER_MODE = 0
DECAL_ATLAS = "D_MASTER_DECAL"
# the design notes: these modes wait for later phases. Mode 13 is
# empty: the editor draws it with whatever state the previous mode left.
# Modes 8 and 9 draw through their effects (pass46 section 6): a mode 8 decal
# tests the stencil before any shadow volume has written it, so it leaves no
# pixels; a mode 9 decal multiplies the frame by its vertex colour lifted
# towards white by the atlas alpha, and clears the frame alpha.
# Mode 10 (PrimHeat) draws in the prim batch like the others (OBSERVED
# object_render_trace, pass47 section 6); TED-Edit binds a copy of the frame so far
# to its SceneTexture, which the engine never binds (deviation D3, pass47).
HEAT_MODE = 10
SKIPPED_MODES = {13: "mode 13 has no effect"}
DRAWN_MODES = tuple(m for m in range(14) if m not in SKIPPED_MODES)

# D3DRENDERSTATETYPE, D3DTEXTURESTAGESTATETYPE and D3DSAMPLERSTATETYPE values.
RS = dict(ZENABLE=7, FILLMODE=8, ZWRITEENABLE=14, SRCBLEND=19, DESTBLEND=20, CULLMODE=22,
          ZFUNC=23, ALPHAREF=24, ALPHAFUNC=25, ALPHABLENDENABLE=27, FOGENABLE=28,
          FOGCOLOR=34, FOGSTART=36, FOGEND=37, RANGEFOGENABLE=48, LIGHTING=137,
          FOGVERTEXMODE=140, COLORVERTEX=141, LOCALVIEWER=142, NORMALIZENORMALS=143,
          DIFFUSEMATERIALSOURCE=145, SPECULARMATERIALSOURCE=146, COLORWRITEENABLE=168)
TSS_TEXCOORDINDEX, TSS_TEXTURETRANSFORMFLAGS = 11, 24
SAMP_ADDRESSU, SAMP_ADDRESSV = 1, 2
STATE_RENDER, STATE_STAGE, STATE_SAMPLER = 0, 1, 2


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _from_bits(bits: int) -> float:
    return F(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


def _trunc_byte(value: float) -> int:
    """(uint)(longlong)value & 0xff, the editor's float-to-colour-byte rule."""
    return int(math.trunc(float(value))) & 0xFF


def _floor(value: float) -> int:
    return int(math.floor(float(value)))


def _normalize(x: float, y: float, z: float) -> tuple[float, float, float]:
    """FUN_1400bb390: sqrt, one reciprocal, three products."""
    length = F(math.sqrt(float(x*x + y*y + z*z)))
    if length > 0:
        inverse = _1 / length
        return x*inverse, y*inverse, z*inverse
    return x, y, z


class TerrainSampler:
    """Heights and quantized normals as the editor reads them.

    Height-only guides can skip building the normal grid.
    """

    def __init__(
        self, heights: np.ndarray, normals: np.ndarray | None = None, water: float | None = None,
        *, sample_normals: bool = True,
    ) -> None:
        self.heights = np.ascontiguousarray(heights, dtype=np.float32)
        if self.heights.ndim != 2 or min(self.heights.shape) < 2:
            raise ValueError("Expected a land heightfield with at least two rows and columns")
        self.normals: np.ndarray | None = None
        if sample_normals:
            self.normals = (editor_normals(self.heights) if normals is None
                            else np.ascontiguousarray(normals, dtype=np.float32))
        self.rows, self.columns = self.heights.shape
        # Water level, or None when the map has no water (FUN_1400b7730 reads
        # terrain +0x200; +0x204 says whether water is on).
        self.water = None if water is None else F(water)

    def clamp(self, column: int, row: int) -> tuple[int, int]:
        return min(max(column, 0), self.columns - 1), min(max(row, 0), self.rows - 1)

    def grid(self, column: int, row: int) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """FUN_1400b6b50 and FUN_1400b6bf0: unclamped xy, clamped height and normal."""
        c, r = self.clamp(column, row)
        return ((F(column) * CELL, F(row) * CELL, self.heights[r, c]), tuple(self.normals[r, c]))

    def height_normal(self, x: float, y: float) -> tuple[float, tuple[float, float, float]]:
        """FUN_1400b6430: bilinear height and renormalized bilinear normal."""
        x, y = F(x), F(y)
        ix, iy = _floor(INV_CELL * x), _floor(INV_CELL * y)
        fx = (x - F(ix) * CELL) * INV_CELL
        fy = (y - F(iy) * CELL) * INV_CELL

        def h(c: int, r: int) -> float:
            c, r = self.clamp(c, r)
            return self.heights[r, c]

        def n(c: int, r: int) -> np.ndarray:
            c, r = self.clamp(c, r)
            return self.normals[r, c]

        h00, h01, h10, h11 = h(ix, iy), h(ix, iy + 1), h(ix + 1, iy), h(ix + 1, iy + 1)
        left = (h01 - h00) * fy + h00
        z = (((h11 - h10) * fy + h10) - left) * fx + left
        if self.normals is None:
            return z, (_0, _0, _1)
        n00, n01, n10, n11 = n(ix, iy), n(ix, iy + 1), n(ix + 1, iy), n(ix + 1, iy + 1)
        a = [(n01[k] - n00[k]) * fy + n00[k] for k in range(3)]
        normal = [(((n11[k] - n10[k]) * fy + n10[k]) - a[k]) * fx + a[k] for k in range(3)]
        return z, _normalize(*normal)


@dataclass(frozen=True)
class DecalFrame:
    """FUN_1400cf8d0: the decal's 3x4 matrix, corners, centre and half extents."""

    matrix: tuple
    corners: tuple
    centre: tuple
    half: tuple


def decal_frame(decal: DecalInfo) -> DecalFrame:
    x, y = F(decal.position[0]), F(decal.position[1])
    angle = F(decal.angle)
    sx, sy = F(decal.scale[0]), F(decal.scale[1])
    if (_bits(angle) & 0x7F800000) > 0x1D000000:
        s, c = F(math.sin(float(angle))), F(math.cos(float(angle)))
    else:
        s, c = angle, _1
    # Identity rotated by the angle, then scaled by (sx, -sy); the record z is
    # replaced by 0 before the translation is applied.
    m00, m01 = _1*c + _0*s, _0*c - _1*s
    m10, m11 = _0*c + _1*s, _1*c - _0*s
    m20, m21 = _0*c + _0*s, _0*c - _0*s
    neg = -sy
    m00, m01, m10, m11, m20, m21 = m00*sx, neg*m01, sx*m10, neg*m11, sx*m20, neg*m21
    t0 = x - (m01 + m00) * _HALF
    t1 = y - (m11 + m10) * _HALF
    t2 = _0 - (m21 + m20) * _HALF
    c0 = (t0, t1, t2)
    c1 = (t0 + m01, t1 + m11, t2 + m21)
    c2 = (m01 + m00 + t0, m11 + m10 + t1, m21 + m20 + t2)
    c3 = (t0 + m00, t1 + m10, t2 + m20)
    quarter = F(.25)
    cx = (c0[0] + c1[0] + c2[0] + c3[0]) * quarter
    cy = (c1[1] + c0[1] + c2[1] + c3[1]) * quarter

    def extent(a: float, b: float, c: float, d: float) -> float:
        # The editor takes the larger-magnitude bound, whichever side it is on.
        low23, high23 = min(c, d), max(c, d)
        high01, low01 = max(a, b), min(a, b)
        low, high = min(low23, low01), max(high01, high23)
        return abs(high if abs(low) <= abs(high) else low)

    hx = abs(abs(cx) - extent(c0[0], c1[0], c2[0], c3[0]))
    hy = abs(abs(cy) - extent(c0[1], c1[1], c2[1], c3[1]))
    matrix = ((m00, m01, _0, t0), (m10, m11, _0, t1), (m20, m21, _1, t2))
    return DecalFrame(matrix, (c0, c1, c2, c3), (cx, cy), (hx, hy))


def decal_cells(sampler: TerrainSampler, frame: DecalFrame) -> tuple[int, int, int, int]:
    """FUN_1400b7400: inclusive vertex range, clamped to [0, width/height]."""
    (cx, cy), (hx, hy) = frame.centre, frame.half
    def bound(value: int, limit: int) -> int:
        return min(max(value, 0), limit)
    return (bound(_floor((cx - hx) * INV_CELL), sampler.columns),
            bound(_floor((cx + hx) * INV_CELL) + 1, sampler.columns),
            bound(_floor((cy - hy) * INV_CELL), sampler.rows),
            bound(_floor((cy + hy) * INV_CELL) + 1, sampler.rows))


def _plane(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float],
           ) -> tuple[float, float, float, float]:
    """FUN_1400d56d0, negated by the caller as the editor does."""
    nx = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
    ny = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2])
    nz = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if ny*ny + nx*nx + nz*nz <= 0:
        nx, ny, nz, d = _0, _0, _1, a[2]
    else:
        nx, ny, nz = _normalize(nx, ny, nz)
        d = ny * a[1] + nx * a[0] + nz * a[2]
    return (-nx, -ny, -nz, -d)


def decal_planes(frame: DecalFrame) -> tuple[tuple[float, float, float, float], ...]:
    """The four inward edge planes, each through an edge and a point 100 above it."""
    c0, c1, c2, c3 = frame.corners
    hundred = F(100)

    def mid(p: tuple[float, float, float], q: tuple[float, float, float]) -> tuple[float, float, float]:
        return ((p[0] + q[0]) * _HALF, (p[1] + q[1]) * _HALF, (p[2] + q[2]) * _HALF + hundred)

    return (_plane(c1, c0, mid(c0, c1)), _plane(c2, c1, mid(c2, c1)),
            _plane(c3, c2, mid(c3, c2)), _plane(c0, c3, mid(c3, c0)))


_EPSILON = F(1e-4)


def _clip(polygon: list[tuple[tuple, tuple]], plane: tuple[float, float, float, float]) -> list:
    """FUN_1400d4d00: Sutherland-Hodgman with lerped, renormalized normals."""
    nx, ny, nz, d = plane
    out = []
    count = len(polygon)
    for i in range(count):
        (x0, y0, z0), n0 = polygon[i]
        (x1, y1, z1), n1 = polygon[(i + 1) % count]
        next_inside = (nx*x1 + ny*y1 + z1*nz) - d < 0
        if (nx*x0 + ny*y0 + z0*nz) - d < 0:
            if next_inside:
                out.append(polygon[(i + 1) % count])
                continue
        elif not next_inside:
            continue
        denominator = (y1 - y0)*ny + (x1 - x0)*nx + (z1 - z0)*nz
        if abs(denominator) < _EPSILON:
            t = _0
        else:
            t = ((ny*d - y0)*ny + (nx*d - x0)*nx + (d*nz - z0)*nz) / denominator
        u = _1 - t
        point = (u*x0 + x1*t, u*y0 + y1*t, u*z0 + z1*t)
        normal = _normalize(*((n1[k] - n0[k])*t + n0[k] for k in range(3)))
        out.append((point, normal))
        if not (nx*x0 + ny*y0 + z0*nz) - d < 0:
            out.append(polygon[(i + 1) % count])
    return out


def _uv_planes(frame: DecalFrame, picker: tuple[int, int]) -> list[tuple[float, float, float, float]]:
    """FUN_1400d1940: atlas cell (4 x 4) composed with the inverse decal matrix."""
    matrix = np.array(frame.matrix + ((0, 0, 0, 1),), dtype=np.float64)
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        inverse = np.eye(4)
    inverse = inverse.astype(np.float32)
    quarter = F(.25)
    planes = []
    for row, offset in ((0, F(picker[0]) * quarter - _1), (1, F(picker[1]) * quarter - _1)):
        plane = [quarter * inverse[row, k] for k in range(4)]
        plane[3] = plane[3] + offset
        planes.append(tuple(F(v) for v in plane))
    return planes


@dataclass(frozen=True)
class DecalMesh:
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray
    max_height: float

    @property
    def vertex_count(self) -> int:
        return len(self.positions)


def decal_mesh(sampler: TerrainSampler, decal: DecalInfo) -> DecalMesh:
    """FUN_1400d2540: clip the terrain triangles to the decal rectangle.

    Cells run row by row; each cell is split into (a, a+1, b+1) and (a, b+1, b).
    Every clipped polygon is fanned from its first vertex. Vertices are shared
    only when their positions are bit-identical, searching from the start.
    The output z is the terrain height plus 1; the record z is ignored.
    """
    frame = decal_frame(decal)
    x0, x1, y0, y1 = decal_cells(sampler, frame)
    planes = decal_planes(frame)
    u_plane, v_plane = _uv_planes(frame, decal.picker)
    positions, normals, uvs, indices, lookup = [], [], [], [], {}
    max_height = None
    for row in range(y0, y1 + 1):
        for column in range(x0, x1 + 1):
            height = sampler.grid(column, row)[0][2]
            max_height = height if max_height is None or height > max_height else max_height

    def emit(position: tuple[float, float, float], normal: tuple[float, float, float]) -> None:
        x, y, z = position
        z = z + _1
        key = (float(x), float(y), float(z))
        index = lookup.get(key)
        if index is None:
            index = len(positions)
            lookup[key] = index
            positions.append((x, y, z))
            normals.append(normal)
            uvs.append((y*u_plane[1] + x*u_plane[0] + z*u_plane[2] + u_plane[3],
                        y*v_plane[1] + x*v_plane[0] + z*v_plane[2] + v_plane[3]))
        indices.append(index)

    for row in range(y0, y1):
        for column in range(x0, x1):
            a, a1 = sampler.grid(column, row), sampler.grid(column + 1, row)
            b, b1 = sampler.grid(column, row + 1), sampler.grid(column + 1, row + 1)
            for triangle in ((a, a1, b1), (a, b1, b)):
                polygon = list(triangle)
                for plane in planes:
                    polygon = _clip(polygon, plane)
                    if not polygon:
                        break
                for k in range(1, len(polygon) - 1):
                    emit(*polygon[0])
                    emit(*polygon[k])
                    emit(*polygon[k + 1])
    return DecalMesh(np.array(positions, dtype=np.float32).reshape(-1, 3),
                     np.array(normals, dtype=np.float32).reshape(-1, 3),
                     np.array(uvs, dtype=np.float32).reshape(-1, 2),
                     np.array(indices, dtype=np.uint16), max_height)


def decal_tangent_colour(sampler: TerrainSampler, decal: DecalInfo) -> int:
    """End of FUN_1400d2540 (decal +0x218): the U axis on the terrain plane as RGB.

    The vector is normalized with the editor's two-step fast inverse square root.
    """
    frame = decal_frame(decal)
    m00, m01 = frame.matrix[0][0], frame.matrix[0][1]
    _, (nx, ny, nz) = sampler.height_normal(decal.position[0], decal.position[1])
    w = (m01*ny + m00*nx) * (F(-1) / nz)
    length = m01*m01 + m00*m00 + w*w
    if length > 0:
        y = _from_bits(0x5F375A86 - (_bits(length) >> 1))
        y = (F(1.5) - length*_HALF*y*y) * y
        y = (F(1.5) - y*length*_HALF*y) * y
        m00, m01, w = y*m00, y*m01, y*w
    scale = F(127.5)
    return (_trunc_byte((m00 + _1) * scale) << 16 | _trunc_byte((m01 + _1) * scale) << 8
            | _trunc_byte((w + _1) * scale))


def decal_colour(mode: int, intensity: float, colour: tuple[float, float, float] = (1., 1., 1.),
                 tangent: int = 0) -> int:
    """FUN_1400d1d40 for a map decal (no fade): D3DCOLOR ARGB."""
    i = F(intensity)
    r, g, b = (F(v) for v in colour)
    byte = F(255)
    if mode in (1, 4):
        fade = _1 - i
        r, g, b = (_1 - ((_1 - v) + fade) for v in (r, g, b))
    elif mode in (3, 6):
        fade = _1 - i
        r, g, b = ((_1 - v) + fade for v in (r, g, b))
    elif mode == 12:
        return (_trunc_byte(i * byte) << 24) | (tangent & 0xFFFFFF)
    return (_trunc_byte(i * byte) << 24 | _trunc_byte(r * byte) << 16
            | _trunc_byte(g * byte) << 8 | _trunc_byte(b * byte))


@dataclass(frozen=True)
class PrimBatch:
    mode: int
    vertices: np.ndarray
    indices: np.ndarray
    sources: tuple

    @property
    def primitive_count(self) -> int:
        return len(self.indices) // 3


def decal_vertices(sampler: TerrainSampler, decal: DecalInfo, mesh=None) -> tuple[np.ndarray, np.ndarray, float]:
    """Vertex records, 16-bit indices and the covered maximum height of one decal."""
    mesh = decal_mesh(sampler, decal) if mesh is None else mesh
    mode = int(decal.render_mode)
    tangent = decal_tangent_colour(sampler, decal) if mode == 12 else 0
    vertices = np.zeros(mesh.vertex_count, dtype=PRIM_VERTEX)
    vertices["position"], vertices["normal"], vertices["uv"] = mesh.positions, mesh.normals, mesh.uvs
    vertices["colour"] = decal_colour(mode, decal.intensity, tangent=tangent)
    return vertices, mesh.indices, mesh.max_height


def valid_decal(decal: DecalInfo) -> bool:
    try:
        values = (*decal.position[:2], decal.angle, *decal.scale, decal.intensity, *decal.picker)
        return (0 <= int(decal.render_mode) <= 13 and len(decal.scale) == 2
                and all(math.isfinite(float(v)) for v in values))
    except (TypeError, ValueError, AttributeError):
        return False


MAX_BATCH_VERTICES = 0x10000


def decal_batches(sampler: TerrainSampler, decals: list[DecalInfo] | tuple, cache: dict | None = None,
                  failures: list | None = None) -> list:
    """FUN_1400ff7a0 and FUN_1400ff900: one batch per mode, ascending; map order inside.

    Indices are 16-bit and relative to the batch's first vertex. A decal whose
    covered terrain lies wholly under the water level is hidden (FUN_1400cff40);
    the frustum test is left to the GPU. A mode with more than 65536 vertices
    continues in further batches of the same mode (TED-Edit; the editor's shared
    buffer limit is not known). A decal whose geometry fails, or which alone
    exceeds 65536 vertices, is skipped and reported through failures.
    """
    failures = [] if failures is None else failures
    per_mode = {}
    for number, decal in enumerate(decals or ()):
        if not valid_decal(decal):
            continue
        try:
            built = cache.get(decal) if cache is not None else None
        except TypeError:
            built = None
        if built is None:
            try:
                built = decal_vertices(sampler, decal)
            except Exception as exc:
                failures.append(f"Decal {number} skipped: {exc}")
                continue
            if cache is not None:
                try:
                    cache[decal] = built
                except TypeError:
                    pass
        vertices, indices, max_height = built
        if not len(indices) or (sampler.water is not None and max_height < sampler.water):
            continue
        if len(vertices) > MAX_BATCH_VERTICES:
            failures.append(f"Decal {number} skipped: {len(vertices)} vertices exceed one 16-bit batch")
            continue
        per_mode.setdefault(int(decal.render_mode), []).append((number, vertices, indices))
    batches = []
    for mode in sorted(per_mode):
        group = []
        for part in per_mode[mode] + [None]:
            if group and (part is None or sum(len(p[1]) for p in group) + len(part[1]) > MAX_BATCH_VERTICES):
                offset, index_parts = 0, []
                for _, vertices, indices in group:
                    index_parts.append(indices.astype(np.uint32) + offset)
                    offset += len(vertices)
                batches.append(PrimBatch(mode, np.concatenate([p[1] for p in group]),
                                         np.concatenate(index_parts).astype(np.uint16),
                                         tuple(p[0] for p in group)))
                group = []
            if part is not None:
                group.append(part)
    return batches


# --- Tracks ---------------------------------------------------------------

def _track_properties(track: TrackInfo) -> dict[str, float] | dict[str, int | str]:
    return dict(track.properties)


def track_columns(track: TrackInfo) -> list[float]:
    """The ribbon has one column per edge opacity (the 0x105 minis, three in practice)."""
    props = _track_properties(track)
    return [props.get(name, 1.) for name in ("edge1_opacity", "edge_middle", "edge2_opacity")]


_ARC_EPSILON = F(1e-6)
_ARC_MAX_DEPTH = 64


def _spline_positions(coefficients: np.ndarray, segments: np.ndarray, t: np.ndarray) -> np.ndarray:
    """((d·t + c)·t + b)·t + a per axis in float32: (n, 3)."""
    a, b, c, d = (coefficients[segments, :, i] for i in range(4))
    t = t[:, None]
    return ((d * t + c) * t + b) * t + a


def _distances(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """sqrt(((0 + dx²) + dy²) + dz²) with every operation rounded to float32."""
    delta = p - q
    square = delta * delta
    return np.sqrt((square[:, 0] + square[:, 1]) + square[:, 2])


def arc_lengths(coefficients: np.ndarray, segments: list[int] | np.ndarray,
                ends: list[float] | np.ndarray) -> np.ndarray:
    """FUN_140164840 for many (segment, 0, t) at once, as the kernel's _seglen.

    The adaptive bisection runs breadth first in float32 numpy arithmetic (IEEE
    rounding per operation equals the kernel's binary32 scalars), and the
    halves are summed back up the same tree, so every result is bit-identical
    to the kernel's recursion. The convergence tests use double precision.
    """
    segments = np.asarray(segments, dtype=np.int64)
    t0 = np.zeros(len(segments), dtype=np.float32)
    t1 = np.asarray(ends, dtype=np.float32)
    levels = []
    for depth in range(_ARC_MAX_DEPTH + 1):
        if not len(segments):
            break
        a = _spline_positions(coefficients, segments, t0)
        b = _spline_positions(coefficients, segments, t1)
        length = _distances(a, b)
        middle = (t0 + t1) * _HALF
        m = _spline_positions(coefficients, segments, middle)
        halves = _distances(b, m) + _distances(a, m)
        if not (np.isfinite(length).all() and np.isfinite(halves).all()):
            # Non-finite points never converge; fail fast like the kernel's recursion.
            raise ValueError("track spline has non-finite points")
        with np.errstate(divide="ignore", invalid="ignore"):
            whole, parts = length.astype(np.float64), halves.astype(np.float64)
            converged = (np.abs(whole / parts - 1) <= 1e-6) | (np.abs(whole - parts) <= 1e-6)
        small = length < _ARC_EPSILON
        value = np.where(small, length, halves)
        split = ~small & ~converged if depth < _ARC_MAX_DEPTH else np.zeros_like(small)
        levels.append((value, split))
        keep = np.flatnonzero(split)
        # Children interleave left (t0, middle), right (middle, t1) per parent.
        segments = np.repeat(segments[keep], 2)
        t0 = np.stack((t0[keep], middle[keep]), axis=1).ravel()
        t1 = np.stack((middle[keep], t1[keep]), axis=1).ravel()
    for depth in range(len(levels) - 2, -1, -1):
        value, split = levels[depth]
        children = levels[depth + 1][0]
        value[split] = children[0::2] + children[1::2]
    return levels[0][0] if levels else np.zeros(0, dtype=np.float32)


@functools.lru_cache(maxsize=1024)
def _cached_samples(track: TrackInfo) -> tuple[list[tuple], float]:
    return _track_samples(track)


def track_samples(track: TrackInfo) -> tuple[list[tuple], float]:
    """FUN_140163450: spline samples (position, tangent, arc length, width) and total length.

    Splines come from the kernel's binary32 port of the editor
    (ted_river_passability); arc lengths from arc_lengths, its vectorized
    equivalent. Results depend only on the track, so they are memoized per
    (frozen) track; unhashable tracks are computed every time.
    """
    try:
        return _cached_samples(track)
    except TypeError:
        return _track_samples(track)


def _track_samples(track: TrackInfo) -> tuple[list[tuple], float]:
    from .. import kernel
    rp = kernel.import_kernel_module("ted_river_passability")
    points = [tuple(p) for p in track.points]
    props = _track_properties(track)
    spacing = int(props.get("segment_width", 50))
    if len(points) < 3 or spacing <= 0:
        return [], F(0)
    splines = [rp._spline_coeffs([p[axis] for p in points]) for axis in range(3)]
    coefficients = np.array([[[float(v) for v in axis[k]] for axis in splines]
                             for k in range(len(points) - 1)], dtype=np.float32)
    count_segments = len(points) - 1
    lengths = arc_lengths(coefficients, np.arange(count_segments), np.ones(count_segments, np.float32))
    samples = [([F(v) for v in rp._position(splines, 0, rp._F(0))],
                [F(rp._dv(axis[0], rp._F(0))) for axis in splines], F(0))]
    counts, queries = [], []
    for k, length in enumerate(lengths):
        count = max(1, min(100, math.ceil(float(F(length) / F(spacing)))))
        counts.append(count)
        queries.extend((k, F(j) / F(count)) for j in range(1, count + 1))
    arcs = arc_lengths(coefficients, [q[0] for q in queries], [q[1] for q in queries])
    accumulated, offsets = F(0), []
    for length in lengths:
        offsets.append(accumulated)
        accumulated = accumulated + F(length)
    for (k, t), arc in zip(queries, arcs):
        t = rp._F(t)
        samples.append(([F(v) for v in rp._position(splines, k, t)],
                        [F(rp._dv(axis[k], t)) for axis in splines], F(arc) + offsets[k]))
    widths = []
    for k, count in enumerate(counts):
        w0, w1 = F(track.widths[k]), F(track.widths[k + 1])
        for j in range(count):
            widths.append(F(j) * (_1 / F(count)) * (w1 - w0) + w0)
    widths.append(F(track.widths[-1]))
    return [s + (w,) for s, w in zip(samples, widths)], accumulated


def _track_height(sampler: TerrainSampler, props: dict, x: float, y: float) -> tuple[float, tuple[float, float, float]]:
    """Track height rule shared by the ribbon, markers and spline (track_type)."""
    kind = int(props.get("track_type", 2))
    if kind == 0:
        water = sampler.water if sampler.water is not None else _0
        return water + _1, (_0, _0, _1)
    if kind in (1, 2):
        z, normal = sampler.height_normal(x, y)
        if kind == 2:
            z = z + F(props.get("z_adjust", 0.))
        return z, normal
    return _0, (_0, _0, _1)


def _perpendicular(tangent: list[float]) -> tuple[float, float]:
    """Unit (1, -dx/dy) direction; a zero dy keeps the editor's IEEE results."""
    with np.errstate(all="ignore"):
        slope = -(tangent[0] / tangent[1])
        radius = F(math.sqrt(float(slope * slope + _1))) if math.isfinite(slope) else (
            F(math.inf) if not math.isnan(slope) else F(math.nan))
        inverse = _1
        if radius > 0:
            inverse = _1 / radius
            slope = inverse * slope
    return inverse, slope


def track_ribbon(sampler: TerrainSampler, track: TrackInfo) -> tuple[np.ndarray, np.ndarray]:
    """FUN_1400D8E20: the textured ribbon (rows of three columns)."""
    props = _track_properties(track)
    samples, total = track_samples(track)
    columns = track_columns(track)
    ncol = len(columns)
    if len(samples) < 2 or ncol < 2:
        return np.zeros(0, dtype=PRIM_VERTEX), np.zeros(0, dtype=np.uint16)
    stretch = F(props.get("u_stretch", 0.))
    scale = total / stretch if stretch != 0 else _1
    inverse_total = _1 / total
    fraction = _1 / F(ncol - 1)
    opacity = F(props.get("opacity", 1.))
    start, end = F(props.get("start_opacity", 1.)), F(props.get("end_opacity", 1.))
    kind = int(props.get("track_type", 2))
    vertices = np.zeros(len(samples) * ncol, dtype=PRIM_VERTEX)
    for row, (centre, tangent, arc, width) in enumerate(samples):
        x, y = centre[0], centre[1]
        inverse, slope = _perpendicular(tangent)
        half = (F(-.5) if tangent[1] < 0 else _HALF) * width
        X, Y = inverse * half + x, slope * half + y
        z, normal = _track_height(sampler, props, *((x, y) if kind == 2 else (X, Y)))
        u = arc * scale * inverse_total
        v = _0
        for column in range(ncol):
            alpha = int(F(columns[column]) * opacity * F(255))
            if row == 0:
                alpha = int(F(alpha & 0xFF) * start)
            if row == len(samples) - 1:
                alpha = int(F(alpha & 0xFF) * end)
            alpha &= 0xFF
            vertices[row * ncol + column] = ((X, Y, z), normal, (alpha << 24) | 0xFFFFFF, (u, v))
            X = X - inverse * (half + half) * fraction
            Y = Y - slope * (half + half) * fraction
            v = v + fraction
    indices = []
    for row in range(len(samples) - 1):
        for column in range(ncol - 1):
            v0 = row * ncol + column
            if column % 2 == 0:
                indices.extend((v0, v0 + 1, v0 + ncol + 1, v0 + ncol + 1, v0 + ncol, v0))
            else:
                indices.extend((v0, v0 + 1, v0 + ncol, v0 + ncol, v0 + ncol + 1, v0 + 1))
    return vertices, np.array(indices, dtype=np.uint16)


MARKER_COLOUR, SELECTED_MARKER_COLOUR = 0xFFFF00FF, 0xFFFFFF00
SPLINE_WIDTH_COLOURS = (0xFFFF0000, 0xFF0000FF)
SPLINE_COLOUR = 0xFF00FF00
TRACK_WIDTH_LINE_VERTICES = 4


def track_markers(sampler: TerrainSampler, track: TrackInfo, selected: int = -1) -> np.ndarray:
    """FUN_1400da3a0: a cross of three 8-unit lines at every control point."""
    props = _track_properties(track)
    four = F(4)
    out = []
    for i, point in enumerate(track.points):
        x, y = F(point[0]), F(point[1])
        z, _ = _track_height(sampler, props, x, y)
        colour = SELECTED_MARKER_COLOUR if i == selected else MARKER_COLOUR
        out.extend((((x, y - four, z), colour, (0, 0)), ((x, y + four, z), colour, (0, 0)),
                    ((x - four, y, z), colour, (0, 0)), ((x + four, y, z), colour, (0, 0)),
                    ((x, y, z - four), colour, (0, 0)), ((x, y, z + four), colour, (0, 0))))
    return np.array(out, dtype=LINE_VERTEX)


def track_spline(sampler: TerrainSampler, track: "TrackInfo", *, stable_widths: bool = False) -> np.ndarray:
    """FUN_1400d9ae0: width lines at each sample, then the sampled centre line."""
    props = _track_properties(track)
    samples, _ = track_samples(track)
    out = []
    for centre, tangent, _arc, width in samples:
        x, y = centre[0], centre[1]
        if stable_widths and tangent[1] == 0:
            # The slope formula divides by zero on a horizontal tangent.
            inverse, slope = _0, -np.sign(tangent[0])
        else:
            inverse, slope = _perpendicular(tangent)
        w = width * _HALF
        dx, dy = w * inverse, w * slope
        if tangent[1] < 0:
            dx, dy = -dx, -dy
        z_edge = _track_height(sampler, props, x + dx, y + dy)[0]
        z_mid = _track_height(sampler, props, x, y)[0]
        z_far = _track_height(sampler, props, x - dx, y - dy)[0]
        out.extend((((x + dx, y + dy, z_edge), SPLINE_WIDTH_COLOURS[0], (0, 0)),
                    ((x, y, z_mid), SPLINE_WIDTH_COLOURS[0], (0, 0)),
                    ((x, y, z_mid), SPLINE_WIDTH_COLOURS[1], (0, 0)),
                    ((x - dx, y - dy, z_far), SPLINE_WIDTH_COLOURS[1], (0, 0))))
    for (c0, *_), (c1, *_) in zip(samples, samples[1:]):
        out.extend((((c0[0], c0[1], _track_height(sampler, props, c0[0], c0[1])[0]), SPLINE_COLOUR, (0, 0)),
                    ((c1[0], c1[1], _track_height(sampler, props, c1[0], c1[1])[0]), SPLINE_COLOUR, (0, 0))))
    return np.array(out, dtype=LINE_VERTEX)


def track_texture_transform(track: TrackInfo, seconds: float = 0.) -> np.ndarray:
    """FUN_1400d6e30: D3DTS_TEXTURE0 for COUNT2, translation in row 2."""
    props = _track_properties(track)
    t = F(seconds)

    def frac(rate: float) -> float:
        rate = F(rate)
        if rate == 0:
            return _0
        value = rate * t
        return value - F(math.floor(float(value)))

    matrix = np.eye(4, dtype=np.float32)
    matrix[2, 0], matrix[2, 1] = frac(props.get("u_scroll", 0.)), frac(props.get("v_scroll", 0.))
    return matrix


def track_address_modes(track: TrackInfo) -> tuple[int, int]:
    """FUN_1400bc770: ADDRESSU/V = clamp*2 + 1 (WRAP 1, CLAMP 3)."""
    props = _track_properties(track)
    return 3 if props.get("clamp_u") else 1, 3 if props.get("clamp_v") else 1


@dataclass(frozen=True)
class TrackPrims:
    markers: np.ndarray
    ribbon: np.ndarray
    ribbon_indices: np.ndarray
    spline: np.ndarray


def track_prims(sampler: TerrainSampler, track: TrackInfo) -> TrackPrims:
    """FUN_1400d6e30 display flags: bit0 markers, bit2 ribbon, bit1 spline, in that order."""
    flags = int(_track_properties(track).get("display_flags", 4))
    ribbon, indices = (track_ribbon(sampler, track) if flags & 4
                       else (np.zeros(0, PRIM_VERTEX), np.zeros(0, np.uint16)))
    if len(track.points) < 3:
        ribbon, indices = np.zeros(0, PRIM_VERTEX), np.zeros(0, np.uint16)
    return TrackPrims(track_markers(sampler, track) if flags & 1 and len(track.points) else np.zeros(0, LINE_VERTEX),
                      ribbon, indices,
                      track_spline(sampler, track) if flags & 2 and len(track.points) >= 3 else np.zeros(0, LINE_VERTEX))


# --- Fixed-function state ---------------------------------------------------

def d3d_light(diffuse: tuple[float, float, float, float], specular: tuple[float, float, float, float],
              ambient: tuple[float, float, float, float], direction: tuple[float, float, float]) -> bytes:
    """D3DLIGHT9 directional light with the editor's constant fields (OBSERVED)."""
    values = [3, *diffuse, *specular, *ambient, 0., 0., 0., *direction,
              1e6, 1., 0., 1e-6, 0., 3.1415, 3.1415]
    return struct.pack("<I12f3f3f7f", values[0], *values[1:])


# OBSERVED 0x3E199999, one ulp below float32(0.15).
_SPECULAR = float(_from_bits(0x3E199999))


def d3d_material(diffuse: tuple[float, float, float, float] = (1., 1., 1., 0.),
                 ambient: tuple[float, float, float, float] = (1., 1., 1., 0.),
                 specular: tuple[float, float, float, float] = (_SPECULAR, _SPECULAR, _SPECULAR, 0.),
                 emissive: tuple[float, float, float, float] = (0., 0., 0., 0.), power: float = 32.) -> bytes:
    """D3DMATERIAL9 that PrimDiffuseAlpha sets from its Diffuse/Specular parameters (pass41 D4)."""
    return struct.pack("<17f", *diffuse, *ambient, *specular, *emissive, power)


# OBSERVED at the start of every traced frame: black with alpha 1, power 1. The
# editor's later fixed-function prims light this, or PrimDiffuseAlpha's left-over
# material (pass41 D4); TED-Edit does not (D5).
FRAME_MATERIAL = d3d_material((0., 0., 0., 1.), (0., 0., 0., 1.), (0., 0., 0., 1.), (0., 0., 0., 1.), 1.)

# Fixed-function decal modes whose technique sets Lighting = false (PrimOpaque,
# PrimAdditive, PrimAlpha, StencilDarken). The editor's
# FUN_1400ecfd0 turns lighting back on after BeginPass, so their colour comes
# from whatever material is left in the frame. a design decision (pass41 D5):
# TED-Edit honours the technique, so texture x vertex colour (intensity and
# alpha, D3) decides the result whatever drew earlier.
UNLIT_DECAL_MODES = (0, 1, 2, 8)


def prim_lights(lighting: TerrainLighting) -> list[bytes]:
    """Three directional D3DLIGHT9 records from the environment (pass41 D4)."""
    return [d3d_light(light["diffuse"], light["specular"], light["ambient"], light["direction"])
            for light in lighting.fixed_lights]


def _float_state(value: float) -> int:
    return _bits(F(value))


def prim_render_states(lighting: TerrainLighting, lines: bool = False, unlit: bool = False, water: bool = False,
                       ) -> tuple[list[tuple], list[tuple]]:
    """Engine states around every prim draw: (before Begin, after BeginPass).

    Before: the frame defaults and FUN_1400ef050's cull/zfunc. After:
    FUN_1400ecfd0 turns fog off and lighting on (triangles), FUN_1400ecb40
    lighting off (lines). unlit keeps lighting off for UNLIT_DECAL_MODES, the
    technique's own state (a deliberate deviation, pass41 D5). water: the
    water phase's tracks write RGBA (COLORWRITEENABLE 15, OBSERVED
    trace_water, pass49) where the terrain phase writes RGB.
    """
    r, g, b = (int(np.clip(c, 0, 1) * 255) for c in lighting.fog_colour)
    before = [(STATE_RENDER, 0, RS[name], value) for name, value in (
        ("CULLMODE", 1), ("ZFUNC", 4), ("ALPHAREF", 8), ("ALPHAFUNC", 5),
        ("COLORVERTEX", 0), ("LOCALVIEWER", 0), ("NORMALIZENORMALS", 1),
        ("DIFFUSEMATERIALSOURCE", 0), ("SPECULARMATERIALSOURCE", 0), ("COLORWRITEENABLE", 15 if water else 7),
        ("FOGVERTEXMODE", 3), ("RANGEFOGENABLE", 1), ("FOGCOLOR", 0xFF000000 | r << 16 | g << 8 | b),
        ("FOGSTART", _float_state(lighting.fog_start)), ("FOGEND", _float_state(lighting.fog_end)))]
    after = [(STATE_RENDER, 0, RS["FOGENABLE"], 0), (STATE_RENDER, 0, RS["LIGHTING"], 0 if lines or unlit else 1)]
    return before, after


def sampler_states(address_u: int = 1, address_v: int = 1, stage: int = 0) -> list[tuple[int, int, int, int]]:
    return [(STATE_SAMPLER, stage, SAMP_ADDRESSU, address_u), (STATE_SAMPLER, stage, SAMP_ADDRESSV, address_v)]


def track_stage_states() -> list[tuple[int, int, int, int]]:
    """FUN_1400f2400 with mode 1: TEXTURETRANSFORMFLAGS COUNT2 on texcoord set 0."""
    return [(STATE_STAGE, 0, TSS_TEXTURETRANSFORMFLAGS, 2), (STATE_STAGE, 0, TSS_TEXCOORDINDEX, 0)]
