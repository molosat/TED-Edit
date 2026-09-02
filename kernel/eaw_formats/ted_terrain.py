"""Heightfield reads for .ted maps.

The c:101/c:5 vertex CODEC is decoded and merged (the design notes
2026-08-28/29 entries, PRs 83-86): each u32 vertex packs [low s16 | byte 2
texture layer | byte 3 light]; world height = s16 * 25/512; index law
iy*m0+ix with m0/m1 from the c:101/c:0 minis 0x00/0x01; 20 world units per
cell. The stored-object-position -> grid-frame transform is E1-VERIFIED
(2026-09-02): stored positions are already in the grid frame with origin 0,
gx = x / 20 and gy = y / 20 (docs/the recorded test results, E1 section).
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from .ted_format import MiniBody, RawBody

# E1 evidence flag (pattern: ted_edit.OBJECT_WRITES_VERIFIED). Flipped
# 2026-09-02 by the corpus census: 252,436 objects on 186 relief maps, the
# origin frame puts 100% in-bounds with median |dz| 0.00 against the
# bilinear heightfield sample (94.2% within 1.0 world unit; the competing
# centered/+half-extent theory: 26% in-bounds, 5% agreement).
E1_OBJECT_FRAME_VERIFIED = True

HEIGHT_SCALE = 25.0 / 512.0
CELL_WORLD_UNITS = 20.0

_DIMS_PATH = (("c", 0x01), ("c", 0x101), ("c", 0x00))
_CELLS_PATH = (("c", 0x01), ("c", 0x101), ("c", 0x05))


class TerrainRefusal(Exception):
    """Named-class terrain refusal (exit 1 at the CLI)."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


@dataclass(frozen=True)
class HeightGrid:
    width: int      # m0: vertices per row
    height: int     # m1: rows
    heights: tuple  # world-unit floats, row-major iy * width + ix


def _sole(nodes, what):
    if len(nodes) != 1:
        raise TerrainRefusal(
            "structure-ambiguous",
            f"expected exactly one {what}, found {len(nodes)}")
    return nodes[0]


def _sole_u32_mini(minis, mini_id, what):
    matches = [m for m in minis if m.mini_id == mini_id]
    if len(matches) != 1 or len(matches[0].payload) != 4:
        raise TerrainRefusal(
            "structure-ambiguous", f"expected exactly one 4-byte {what} mini")
    return struct.unpack("<I", matches[0].payload)[0]


def read_height_grid(ted) -> HeightGrid:
    dims = _sole(ted.find_all(_DIMS_PATH),
                 "terrain properties chunk (c:101/c:0)")
    if not isinstance(dims.body, MiniBody):
        raise TerrainRefusal(
            "structure-ambiguous",
            "terrain properties chunk did not decode as minis")
    width = _sole_u32_mini(dims.body.minis, 0x00, "grid width (m:0x00)")
    height = _sole_u32_mini(dims.body.minis, 0x01, "grid height (m:0x01)")
    if width < 2 or height < 2:
        raise TerrainRefusal(
            "structure-ambiguous", f"degenerate height grid {width}x{height}")
    cells = _sole(ted.find_all(_CELLS_PATH), "heightfield chunk (c:101/c:5)")
    if not isinstance(cells.body, RawBody):
        raise TerrainRefusal(
            "structure-ambiguous",
            "heightfield chunk did not decode as a raw payload")
    payload = cells.body.payload
    if len(payload) != width * height * 4:
        raise TerrainRefusal(
            "structure-ambiguous",
            f"heightfield payload is {len(payload)} bytes; expected "
            f"{width * height * 4} for {width}x{height}")
    values = struct.unpack(f"<{width * height}I", payload)
    heights = tuple(
        (((v & 0xFFFF) - 0x10000) if (v & 0x8000) else (v & 0xFFFF))
        * HEIGHT_SCALE
        for v in values)
    return HeightGrid(width=width, height=height, heights=heights)


def sample_height(grid: HeightGrid, gx: float, gy: float) -> float:
    """Bilinear sample at grid coordinates: cell index is
    min(floor(g), extent-2); positions exactly on the maximum row/column
    interpolate within the last cell with fraction 1.0."""
    if not (0.0 <= gx <= grid.width - 1 and 0.0 <= gy <= grid.height - 1):
        raise TerrainRefusal(
            "position-outside-terrain",
            f"grid position ({gx}, {gy}) is outside "
            f"[0, {grid.width - 1}] x [0, {grid.height - 1}]")
    cx = min(math.floor(gx), grid.width - 2)
    cy = min(math.floor(gy), grid.height - 2)
    fx = gx - cx
    fy = gy - cy

    def at(ix, iy):
        return grid.heights[iy * grid.width + ix]

    top = at(cx, cy) * (1.0 - fx) + at(cx + 1, cy) * fx
    bottom = at(cx, cy + 1) * (1.0 - fx) + at(cx + 1, cy + 1) * fx
    return top * (1.0 - fy) + bottom * fy


def world_to_grid(grid: HeightGrid, x: float, y: float):
    """Stored-object world position -> grid coordinates (E1-verified).

    The origin frame: gx = x / 20, gy = y / 20. The earlier THEORY of a
    centered frame (gx = (x + extent/2) / 20, read off the object panel's
    display offset) was refuted by the E1 census; the panel DISPLAYS
    centered coordinates (stored + half-extent) while the file stores the
    origin-0 frame. The flag still gates the transform so a build that
    resets it refuses rather than guesses.
    """
    if not E1_OBJECT_FRAME_VERIFIED:
        raise TerrainRefusal(
            "heightfield-unverified",
            "stored-object to grid-frame mapping is unverified (E1)")
    return x / CELL_WORLD_UNITS, y / CELL_WORLD_UNITS


def terrain_z(ted, x: float, y: float) -> float:
    """z = "terrain": read grid, transform,
    bilinear-sample. The bilinear model is the editor's own placement
    height (E1: exact to 0.01 on 91.5% of interior corpus objects, versus
    23% for either triangle split)."""
    grid = read_height_grid(ted)
    gx, gy = world_to_grid(grid, x, y)
    return sample_height(grid, gx, gy)
