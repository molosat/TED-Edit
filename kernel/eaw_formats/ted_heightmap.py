"""Byte-faithful land Height Map panel (dialog 132), OBSERVED 2026-10-12.

Load 1132 / FUN_1400a41a0, Recompute 1135 / FUN_1400a40f0 and Save As
1133 / FUN_1400a42c0 were decompiled with workers FUN_14006f050,
FUN_140073ed0, FUN_140079170, FUN_1400b6220, FUN_14006b3a0 and
FUN_1400775d0. The supplied reference matched editor captures byte-exactly
on a 218x218 land map with 1051 objects of 53 types. Local reproduction:
a local evidence script (captures are never vendored).

Every arithmetic intermediate is NumPy binary32, in editor expression
order. Height writes truncate toward zero, preserving layer/light bytes;
objects retain their binary32 height above the clamped terrain sampler.
Image rows run top to bottom, opposite the terrain's row-major Y axis.
Export returns red-channel rows only; PNG encoding belongs to the caller.
Different image sizes resize to ceil((size-1)/31) patches per axis, keeping
playable bounds unchanged, then set the whole passability grid to Steep.
Only image-covered vertices receive heights; object offsets use the original
pre-resize grid (DECOMPILED and OBSERVED 2026-10-13).
"""
from __future__ import annotations

import math
import struct
from numbers import Integral

import numpy as np

from . import ted_canvas, ted_objects, ted_passability, ted_populate, ted_terrain
from .ted_format import TedParseError, mini_span, parse

__all__ = ["HeightmapRefusal", "height_range", "import_heights",
           "recompute_heights", "export_heights"]

_F = np.float32
_CELLS = (("c", 0x01), ("c", 0x101), ("c", 0x05))


class HeightmapRefusal(Exception):
    """Named-category refusal; no input bytes or external state are mutated."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def _land(raw):
    try:
        ted = parse(raw)
        if ted.to_bytes(use_cache=False) != raw:
            raise HeightmapRefusal(
                "structure-ambiguous", "map does not round-trip byte-for-byte")
        if ted_populate.header_kind(ted) != "land":
            raise HeightmapRefusal("unsupported-kind", "Height Map requires a land map")
        return ted, ted_terrain.read_height_grid(ted)
    except TedParseError as exc:
        raise HeightmapRefusal("parse-error", str(exc)) from exc
    except (ted_populate.PopulateRefusal, ted_terrain.TerrainRefusal) as exc:
        raise HeightmapRefusal(exc.error_class, str(exc)) from exc


def _range(grid):
    scale = _F(ted_terrain.HEIGHT_SCALE)
    return (_F(_F(min(grid.s16_values)) * scale),
            _F(_F(max(grid.s16_values)) * scale))


def height_range(raw: bytes) -> tuple:
    """Return the Min/Max spins' binary32 world heights for a land map."""
    _, grid = _land(raw)
    return _range(grid)


def _finite(value, what):
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            rounded = _F(value)
        if np.ndim(rounded) != 0 or not np.isfinite(rounded):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise HeightmapRefusal(
            "invalid-arguments", f"{what} must be a finite binary32 scalar") from exc
    return rounded


def _sample_to_s16(value):
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = _F(value / _F(ted_terrain.HEIGHT_SCALE))
    if not np.isfinite(scaled):
        raise HeightmapRefusal("height-out-of-range", "height is outside int16 range")
    sample = math.trunc(float(scaled))
    if not -32768 <= sample <= 32767:
        raise HeightmapRefusal(
            "height-out-of-range", f"height sample {sample} is outside int16 range")
    return sample


def _terrain_height(grid, x, y):
    """FUN_1400b6220: floor indices, clamped corners, scaled tx first."""
    x, y, inv = _F(x), _F(y), _F(0.05)
    ix, iy = math.floor(float(_F(inv * x))), math.floor(float(_F(inv * y)))

    def corner(a, b):
        a = max(0, min(grid.width - 1, a))
        b = max(0, min(grid.height - 1, b))
        return _F(_F(grid.s16_values[b * grid.width + a])
                  * _F(ted_terrain.HEIGHT_SCALE))

    tx = _F(_F(x - _F(_F(ix) * _F(20))) * inv)
    ty = _F(_F(y - _F(_F(iy) * _F(20))) * inv)
    c00, c01 = corner(ix, iy), corner(ix, iy + 1)
    c10, c11 = corner(ix + 1, iy), corner(ix + 1, iy + 1)
    left = _F(_F(_F(c01 - c00) * ty) + c00)
    right = _F(_F(_F(c11 - c10) * ty) + c10)
    return _F(_F(_F(right - left) * tx) + left)


def _write(raw, ted, before, samples, *, original_grid=None):
    if original_grid is None:
        original_grid = before
    try:
        staged = ted_terrain.write_height_grid(ted, before, samples).to_bytes(use_cache=False)
        # Prove preservation independently of the serializer: only low s16
        # cells may change in this stage (including no team-table rebuild).
        expected = bytearray(raw)
        start = ted.find_all(_CELLS)[0].src_span.offset + 8
        for index, sample in enumerate(samples):
            struct.pack_into("<h", expected, start + 4 * index, sample)
        if staged != bytes(expected):
            raise HeightmapRefusal("identity-failed", "height write changed unrelated bytes")
        _, after = _land(staged)
        lists = ted.find_all(ted_objects.OBJECT_LIST_PATH)
        if len(lists) > 1:
            raise HeightmapRefusal("structure-ambiguous", "multiple object lists")
        # The editor changes only the z float of each object's position mini
        # (0x04 in the 0x4B0 transform; OBSERVED 2026-10-12, every other
        # object-list byte identical). Patch those 4 bytes in place, then
        # prove the result by an independent roster readback.
        patched = bytearray(staged)
        expected = {}
        for record in ted_objects._object_records(ted):
            transform = ted_objects._transform_chunk(record)
            minis = None if transform is None else transform.body.minis
            pos = [m for m in minis or () if m.mini_id == 0x04]
            ids = [m for m in minis or () if m.mini_id == 0x00]
            if len(pos) != 1 or len(pos[0].payload) != 12 or len(ids) != 1 or len(ids[0].payload) != 4:
                raise HeightmapRefusal("object-unreadable", "object lacks one position and one ID mini")
            x, y, z0 = struct.unpack("<3f", pos[0].payload)
            if not all(math.isfinite(v) for v in (x, y, z0)):
                raise HeightmapRefusal("object-unreadable", "object position is not finite")
            z1 = _F(_terrain_height(after, x, y)
                    + _F(_F(z0) - _terrain_height(original_grid, x, y)))
            if not np.isfinite(z1):
                raise HeightmapRefusal("object-height-out-of-range", "object height is not finite")
            struct.pack_into("<f", patched, mini_span(transform, pos[0]).offset + 2 + 8, z1)
            expected[record.src_span.offset] = (x, y, float(z1))
        staged = bytes(patched)
        moved = parse(staged)
        if moved.to_bytes(use_cache=False) != staged:
            raise HeightmapRefusal("readback-failed", "object patch does not round-trip")
        got = {r.src_span.offset: struct.unpack("<3f", next(
                   m.payload for m in ted_objects._transform_minis(r) if m.mini_id == 0x04))
               for r in ted_objects._object_records(moved)}
        if got.keys() != expected.keys() or any(
                struct.pack("<3f", *got[k]) != struct.pack("<3f", *expected[k]) for k in got):
            raise HeightmapRefusal("readback-failed", "object positions failed exact readback")
        _, readback = _land(staged)
        packed = tuple((cell & 0xFFFF0000) | (sample & 0xFFFF)
                       for cell, sample in zip(before.cells_u32, samples))
        if readback.s16_values != tuple(samples) or readback.cells_u32 != packed:
            raise HeightmapRefusal("readback-failed", "height samples failed exact readback")
        return staged
    except ted_terrain.TerrainRefusal as exc:
        raise HeightmapRefusal(exc.error_class, str(exc)) from exc
    except ted_objects.ObjectError as exc:
        raise HeightmapRefusal("object-unreadable", str(exc)) from exc


def import_heights(raw: bytes, red_rows, hmin, hmax) -> bytes:
    """Load top-first red rows; a different size resizes like the editor.

    Round each axis up to 31*p+1 vertices, preserve playable bounds and
    uncovered cells, and reset all passability to Steep on any mismatch.
    Object height offsets are measured on the original pre-resize grid.
    """
    ted, grid = _land(raw)
    try:
        rows = [list(row) for row in red_rows]
    except TypeError as exc:
        raise HeightmapRefusal("invalid-image", "red_rows must contain integer rows") from exc
    if len(rows) < 2 or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
        raise HeightmapRefusal(
            "invalid-image", "image must be rectangular with at least 2 rows and columns")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= 255
           for row in rows for v in row):
        raise HeightmapRefusal("invalid-image", "red-channel values must be integers 0..255")
    hmin, hmax = _finite(hmin, "hmin"), _finite(hmax, "hmax")
    width, height = len(rows[0]), len(rows)
    patches = ((width - 2) // 31 + 1, (height - 2) // 31 + 1)
    if any(p > ted_canvas.PATCH_CAP for p in patches):
        raise HeightmapRefusal("image-too-large", "image exceeds the canvas patch cap")
    original_grid = grid
    if (width, height) != (grid.width, grid.height):
        try:
            dims = tuple(31 * p + 1 for p in patches)
            if dims != (grid.width, grid.height):
                raw = ted_canvas.resize_land(raw, patches, update_bounds=False)
                ted, grid = _land(raw)
            # Same-patch mismatches still reset EVERY passability cell.
            ted_passability.read_passability_grid(ted, grid)
            node = ted.find_all(ted_passability.PASSABILITY_PATH)[0]
            patched = bytearray(raw)
            start = node.src_span.offset + 8
            patched[start:start + len(node.body.payload)] = struct.pack("<I", 2) * (grid.width * grid.height)
            raw = bytes(patched)
            ted, grid = _land(raw)
        except (ted_canvas.CanvasRefusal, ted_terrain.TerrainRefusal) as exc:
            raise HeightmapRefusal(exc.error_class, str(exc)) from exc
    with np.errstate(over="ignore", invalid="ignore"):
        rng = _F(hmax - hmin)
        k = _F(0.003921568859368563)
        samples = list(grid.s16_values)
        for iy, row in enumerate(reversed(rows)):
            for x, red in enumerate(row):
                samples[iy * grid.width + x] = _sample_to_s16(
                    _F(_F(_F(_F(int(red)) * k) * rng) + hmin))
    return _write(raw, ted, grid, samples, original_grid=original_grid)


def recompute_heights(raw: bytes, new_min, new_max) -> bytes:
    """Linearly remap existing relief, collapsing reversed/flat ranges."""
    ted, grid = _land(raw)
    new_min, new_max = _finite(new_min, "new_min"), _finite(new_max, "new_max")
    old_min, old_max = _range(grid)
    rng = _F(old_max - old_min)
    with np.errstate(over="ignore", invalid="ignore"):
        span = _F(max(new_min, new_max) - new_min)
        samples = []
        for s in grid.s16_values:
            h = _F(_F(s) * _F(ted_terrain.HEIGHT_SCALE))
            t = _F(0) if rng == 0 else _F(_F(h - old_min) / rng)
            samples.append(_sample_to_s16(_F(_F(t * span) + new_min)))
    return _write(raw, ted, grid, samples)


def export_heights(raw: bytes) -> list[list[int]]:
    """Save As pixels: normalized grayscale rows, top first; flat is zero."""
    _, grid = _land(raw)
    mn, mx = _range(grid)
    rng = _F(mx - mn)
    pixels = []
    for s in grid.s16_values:
        h = _F(_F(s) * _F(ted_terrain.HEIGHT_SCALE))
        pixels.append(0 if rng == 0 else int(_F(_F(_F(h - mn) / rng) * _F(255))) & 0xFF)
    return [pixels[j * grid.width:(j + 1) * grid.width]
            for j in range(grid.height - 1, -1, -1)]
