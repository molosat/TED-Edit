"""Land Tools > Reset Passability (32792) and Convert Water (32892).

OBSERVED 2026-10-12: FUN_14006ff70 / FUN_14006fde0 and editor captures.
Only c:1/c:10A changes. Local byte-for-byte oracle:
a local evidence script; capture bytes are never vendored.
"""
from __future__ import annotations

import math
import struct

from .ted_format import TedParseError, parse
from .ted_passability import (
    PASSABILITY_PATH, PRESERVED_CODES, read_passability_grid,
    write_passability_grid,
)
from .ted_populate import PopulateRefusal, header_kind
from .ted_rotate import HS, NZ_LIMIT, _encode_normal, f32, normal_table
from .ted_terrain import TerrainRefusal, read_height_grid

__all__ = ["reset_passability", "convert_water", "PassResetRefusal"]


class PassResetRefusal(Exception):
    """Categorized refusal without mutation of input or external state."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def _land(raw):
    try:
        ted = parse(raw)
        if ted.to_bytes(use_cache=False) != raw:
            raise PassResetRefusal(
                "structure-ambiguous", "map does not round-trip byte-for-byte")
        if header_kind(ted) != "land":
            raise PassResetRefusal("unsupported-kind", "passability tools require a land map")
        grid = read_height_grid(ted)
        return ted, grid, read_passability_grid(ted, grid)
    except TedParseError as exc:
        raise PassResetRefusal("parse-error", str(exc)) from exc
    except (PopulateRefusal, TerrainRefusal) as exc:
        raise PassResetRefusal(exc.error_class, str(exc)) from exc


def _normal(grid, x, y):
    """ted_rotate._normal's exact arithmetic with independent axis clamps.

    Keep the square rotate kernel untouched; only the sample accessor differs.
    Heights are signed low words in row-major order, not passability order.
    """
    def hh(dx, dy):
        ix = min(max(x + dx, 0), grid.width - 1)
        iy = min(max(y + dy, 0), grid.height - 1)
        return f32(f32(grid.s16_values[iy * grid.width + ix]) * HS)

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


def _write(raw, ted, grid, before, codes):
    try:
        # The paint writer accepts only its known vocabulary. Unknown source
        # words may be retained by Convert Water, but never newly authored.
        safe = [code if code in PRESERVED_CODES else 1 for code in codes]
        if any(code not in PRESERVED_CODES and code != old
               for code, old in zip(codes, before.codes)):
            raise PassResetRefusal("invalid-passability-code", "cannot author unknown codes")
        out = write_passability_grid(ted, before, safe)
        payload = struct.pack(f"<{len(codes)}I", *codes)
        out.find_all(PASSABILITY_PATH)[0].body.payload = payload
        staged = out.to_bytes(use_cache=False)
        start = ted.find_all(PASSABILITY_PATH)[0].src_span.offset + 8
        expected = raw[:start] + payload + raw[start + len(payload):]
        if staged != expected:
            raise PassResetRefusal("identity-failed", "write changed bytes outside passability")
        _, after_grid, after = _land(staged)
        if after_grid != grid or after.codes != tuple(codes):
            raise PassResetRefusal("readback-failed", "passability failed exact readback")
        return staged
    except TerrainRefusal as exc:
        raise PassResetRefusal(exc.error_class, str(exc)) from exc


def reset_passability(raw: bytes) -> bytes:
    """Replace every code with Clear or Steep from encoded terrain normals."""
    ted, grid, before = _land(raw)
    table = normal_table()
    codes = []
    for x in range(grid.width):
        for y in range(grid.height):
            border = x < 2 or x >= grid.width - 2 or y < 2 or y >= grid.height - 2
            steep = table[_encode_normal(_normal(grid, x, y), table)][2] < NZ_LIMIT
            codes.append(2 if border or steep else 1)
    return _write(raw, ted, grid, before, codes)


def _float_mini(ted, path, mini_id, count, category, label):
    nodes = ted.find_all(path + (("m", mini_id),))
    if len(nodes) != 1 or len(nodes[0].payload) != count * 4:
        raise PassResetRefusal(category, f"expected one {label} mini with {count} floats")
    values = struct.unpack(f"<{count}f", nodes[0].payload)
    if not all(math.isfinite(v) for v in values):
        raise PassResetRefusal(category, f"{label} must be finite")
    return values


def convert_water(raw: bytes) -> bytes:
    """Convert exact Steep codes whose four half-cell samples are submerged."""
    # Reuse the existing editor sampler (including every binary32 rounding).
    from .ted_heightmap import _terrain_height

    ted, grid, before = _land(raw)
    level, = _float_mini(ted, (("c", 1), ("c", 0x101), ("c", 0)),
                         0x15, 1, "water-table-unreadable", "water table")
    bounds = (("c", 1), ("c", 0x103))
    lo = _float_mini(ted, bounds, 5, 3, "bounds-unreadable", "playable minimum")
    hi = _float_mini(ted, bounds, 6, 3, "bounds-unreadable", "playable maximum")
    if lo[0] > hi[0] or lo[1] > hi[1]:
        raise PassResetRefusal("bounds-unreadable", "playable bounds are reversed")
    codes = list(before.codes)
    for x in range(1, grid.width - 1):
        for y in range(1, grid.height - 1):
            index = x * grid.height + y
            X, Y = f32(x * 20), f32(y * 20)
            if codes[index] != 2 or not (lo[0] <= X < hi[0] and lo[1] <= Y < hi[1]):
                continue
            if all(_terrain_height(grid, f32(X + dx), f32(Y + dy)) <= level
                   for dx, dy in ((-10, -10), (10, -10), (10, 10), (-10, 10))):
                codes[index] = 0x20
    return _write(raw, ted, grid, before, codes)
