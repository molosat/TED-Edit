"""Pure computation for Petroglyph's Apply River Passability (2026-10-12).

DECOMPILED: FUN_1400641C0 gates the current River (track_type 2) on View
Passability; FUN_140163DE0 builds natural cubic splines; FUN_140164840
measures adaptive arc length; FUN_1400D8E20 builds the width ribbon;
FUN_1400D7F90 performs the inclusive Moller-Trumbore intersection test.
OBSERVED: the local reference model matched five editor captures cell for
cell; staging its plane through the existing writer matched three saves
byte for byte. This module computes cells only, with no editor or file state.

Arithmetic follows that reference's float32 operations in expression order,
including IEEE NaNs for zero-dy tangents. Arc-length epsilon comparisons and
the division before ceil deliberately use double precision.
"""
from __future__ import annotations

import math
import struct

from .ted_tracks import Track


class _F(float):
    """A rounded binary32 scalar, including non-trapping IEEE division."""

    def __new__(cls, value):
        try:
            value = struct.unpack("<f", struct.pack("<f", value))[0]
        except OverflowError:
            value = math.copysign(math.inf, value)
        return float.__new__(cls, value)

    def __add__(self, other):
        return _F(float(self) + float(other))

    __radd__ = __add__

    def __sub__(self, other):
        return _F(float(self) - float(other))

    def __mul__(self, other):
        return _F(float(self) * float(other))

    def __truediv__(self, other):
        if other == 0:
            if self == 0 or math.isnan(self):
                return _F(math.nan)
            sign = math.copysign(1, self) * math.copysign(1, other)
            return _F(math.copysign(math.inf, sign))
        return _F(float(self) / float(other))

    def __neg__(self):
        return _F(-float(self))

    def __pow__(self, exponent):
        return _F(float(self) ** exponent)


def _spline_coeffs(p):
    n = len(p)
    p = [_F(v) for v in p]
    g, e, derivatives = ([_F(0)] * n for _ in range(3))
    g[0] = _F(0.5)
    for i in range(1, n - 1):
        g[i] = _F(1) / (_F(4) - g[i - 1])
    g[n - 1] = _F(1) / (_F(2) - g[n - 2])
    e[0] = (p[1] - p[0]) * _F(3) * g[0]
    for i in range(1, n - 1):
        e[i] = ((p[i + 1] - p[i - 1]) * _F(3) - e[i - 1]) * g[i]
    e[n - 1] = ((p[n - 1] - p[n - 2]) * _F(3) - e[n - 2]) * g[n - 1]
    derivatives[n - 1] = e[n - 1]
    for i in range(n - 2, -1, -1):
        derivatives[i] = e[i] - g[i] * derivatives[i + 1]
    segments = []
    for k in range(n - 1):
        a, b = p[k], derivatives[k]
        c = ((p[k + 1] - p[k]) * _F(3) - derivatives[k] * _F(2)) - derivatives[k + 1]
        d = (p[k] - p[k + 1]) * _F(2) + derivatives[k] + derivatives[k + 1]
        segments.append((a, b, c, d))
    return segments


def _ev(s, t):
    a, b, c, d = s
    return ((d * t + c) * t + b) * t + a


def _dv(s, t):
    _, b, c, d = s
    return (d * _F(3) * t + c * _F(2)) * t + b


def _position(splines, k, t):
    return [_ev(axis[k], t) for axis in splines]


def _seglen(splines, k, t0, t1):
    a, b = _position(splines, k, t0), _position(splines, k, t1)
    length = _F(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))))
    if length < _F(1e-6):
        return length
    middle = (t0 + t1) * _F(0.5)
    pm = _position(splines, k, middle)
    first = _F(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, pm))))
    second = _F(math.sqrt(sum((x - y) ** 2 for x, y in zip(b, pm))))
    if (abs(float(length) / float(second + first) - 1) <= 1e-6
            or abs(float(length) - float(second + first)) <= 1e-6):
        return second + first
    return (_seglen(splines, k, t0, middle)
            + _seglen(splines, k, middle, t1))


def _ribbon(points, widths, spacing, ncol=3):
    splines = [_spline_coeffs([p[axis] for p in points]) for axis in range(3)]
    samples = [(_position(splines, 0, _F(0)),
                [_dv(axis[0], _F(0)) for axis in splines])]
    counts = []
    for k in range(len(points) - 1):
        length = _seglen(splines, k, _F(0), _F(1))
        count = max(1, min(100, math.ceil(float(length) / float(_F(spacing)))))
        counts.append(count)
        for j in range(1, count + 1):
            t = _F(j) / _F(count)
            samples.append((_position(splines, k, t),
                            [_dv(axis[k], t) for axis in splines]))
    sample_widths = []
    for k, count in enumerate(counts):
        for j in range(count):
            sample_widths.append(_F(j) * (_F(1) / _F(count))
                                 * (_F(widths[k + 1]) - _F(widths[k])) + _F(widths[k]))
    sample_widths.append(_F(widths[-1]))
    vertices = []
    for (center, tangent), width in zip(samples, sample_widths):
        x, y = center[:2]
        dx, dy = tangent[:2]
        slope = -(dx / dy)
        radius = (_F(math.sqrt(slope * slope + _F(1)))
                  if math.isfinite(slope) else _F(math.inf))
        inverse = _F(1)
        if radius > 0:
            inverse = _F(1) / radius
            slope = inverse * slope
        half = (_F(-0.5) if dy < 0 else _F(0.5)) * width
        X, Y = inverse * half + x, slope * half + y
        fraction = _F(1) / _F(ncol - 1)
        for _ in range(ncol):
            vertices.append((X, Y))
            X = X - inverse * (half + half) * fraction
            Y = Y - slope * (half + half) * fraction
    triangles = []
    for row in range(len(samples) - 1):
        for column in range(ncol - 1):
            v = row * ncol + column
            if column % 2 == 0:
                triangles.extend(((v, v + 1, v + ncol + 1), (v + ncol + 1, v + ncol, v)))
            else:
                triangles.extend(((v, v + 1, v + ncol), (v + ncol, v + ncol + 1, v + 1)))
    return vertices, triangles


def _hit(px, py, v0, v1, v2):
    e1x, e1y = v1[0] - v0[0], v1[1] - v0[1]
    e2x, e2y = v2[0] - v0[0], v2[1] - v0[1]
    sx, sy = _F(px) - v0[0], _F(py) - v0[1]
    determinant = _F(200000) * (e2x * e1y - e2y * e1x)
    if not math.isfinite(determinant) or abs(determinant) < _F(1e-4):
        return False
    u = (sy * e2x - sx * e2y) * _F(200000) / determinant
    v = (sx * e1y - sy * e1x) * _F(200000) / determinant
    return 0 <= u <= 1 and v >= 0 and u + v <= 1


def river_cells(points, widths, segment_width, grid_width, grid_height, ncol=3):
    """Return sorted (row, column) cells at world (20*column, 20*row).

    Fewer than three points marks nothing. Widths must match the points,
    segment_width must be positive, and the ribbon requires at least two
    columns. No passability plane is read or modified.
    """
    if len(points) < 3:
        return ()
    if len(widths) != len(points):
        raise ValueError("widths must match points")
    if not math.isfinite(segment_width) or _F(segment_width) <= 0:
        raise ValueError("segment_width must be positive and finite")
    if not isinstance(ncol, int) or ncol < 2:
        raise ValueError("ncol must be an integer of at least two")
    vertices, triangles = _ribbon(points, widths, segment_width, ncol)
    out = set()
    for triangle in triangles:
        vs = [vertices[i] for i in triangle]
        if not all(math.isfinite(c) for vertex in vs for c in vertex):
            continue
        xs, ys = zip(*vs)
        for i in range(max(0, math.floor(min(xs) / 20)),
                       min(grid_width - 1, math.floor(max(xs) / 20) + 1) + 1):
            for j in range(max(0, math.floor(min(ys) / 20)),
                           min(grid_height - 1, math.floor(max(ys) / 20) + 1) + 1):
                if (j, i) not in out and _hit(20 * i, 20 * j, *vs):
                    out.add((j, i))
    return tuple(sorted(out))


def river_cells_for_track(track: Track, grid_width, grid_height):
    """Compute the current River track's cells using its 0x105 mini count."""
    properties = track.properties
    if properties.track_type != 2:
        raise ValueError("Apply River Passability requires a River track (track_type 2)")
    ncol = sum(len(chunk.minis) for chunk in track.chunks
               if chunk.chunk_id == 0x105 and chunk.minis is not None)
    return river_cells(track.points, track.widths, properties.segment_width,
                       grid_width, grid_height, ncol)
