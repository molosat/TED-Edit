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
from typing import Sequence

from .ted_format import (
    CopyOnWrite, MiniBody, RawBody, TedFile, TreeMismatch, restage)

# E1 evidence flag (pattern: ted_edit.OBJECT_WRITES_VERIFIED). Flipped
# 2026-09-02 by the corpus census: 252,436 objects on 186 relief maps, the
# origin frame puts 100% in-bounds with median |dz| 0.00 against the
# bilinear heightfield sample (94.2% within 1.0 world unit; the competing
# centered/+half-extent theory: 26% in-bounds, 5% agreement).
E1_OBJECT_FRAME_VERIFIED = True
# Heightfield sculpt write gate (phase 2B slice 1 design section 7). Flipped
# True after the attended waves: T1 editor survival (2026-09-04) and T2 FoC
# load (2026-09-04/05) on all three manifest rows (report sections
# "Heightfield sculpt T1/T2" in docs/the recorded test results). Resets with
# the other editor-build flags on a new editor or game binary.
TERRAIN_HEIGHT_WRITE_VERIFIED = True
assert (not TERRAIN_HEIGHT_WRITE_VERIFIED
        or E1_OBJECT_FRAME_VERIFIED)

# Texture-layer paint write gate (phase 2B slice 2 design section 7). Flipped
# True after the attended waves: T1 editor survival (2026-09-05) and T2 FoC
# load (2026-09-05) on all three manifest rows (report sections
# "Texture-layer paint T1/T2" in docs/the recorded test results). Resets with
# the other editor-build flags on a new editor or game binary.
TERRAIN_LAYER_WRITE_VERIFIED = True
assert (not TERRAIN_LAYER_WRITE_VERIFIED
        or E1_OBJECT_FRAME_VERIFIED)

# Passability write gate (phase 2B slice 4 design section 7). Flipped True
# after the attended waves: T1 editor survival + T2 FoC load (2026-09-06,
# report sections "Passability T1/T2") and the movement-oracle wave
# (2026-09-07, report section "Passability movement oracle — attended
# wave"), all three manifest rows PASS and owner-confirmed. Meaning, scoped
# by the movement-oracle design section 8 to the tested locomotor: authored
# 0x100 (Impassable) in c:1/c:10A is honoured by ground-infantry pathing in
# FoC land skirmish (a Stormtrooper Squad is held by a written band and
# detours written discs while the pristine control crosses). Measured scope
# after the vehicle/Water Stage B wave (2026-09-12, design rB; report section
# "Passability movement oracle — vehicle / Water wave"): authored Impassable
# (0x100) is honoured by ground-infantry (2026-09-07) and by AT-ST walker
# pathing (Stage B row h1-impassable-walker, 2026-09-12); authored Water
# (0x20) by the squad (h3-water-squad) and the walker (h4-water-walker);
# authored InfantryOnly (0x80) by the walker (h2-infantryonly-walker; the
# natural Hoth 0x80 pass is skirted, Stage A probe P-H2, 2026-09-09);
# natural Steep (0x2) stops the walker (Stage A probe P-H5, 2026-09-09).
# Measured after the natural-Water dry run (Dagobah, 2026-09-13, design rA):
# natural Water (0x20) is honoured by the squad (probe P-W1) and the AT-ST
# walker (P-W2) -- both route around the shipped lake -- and clearing the 0x20
# code to Clear (heightfield and 0.0 water table byte-identical) opens the lake
# to both, which then cross the bed (P-W3i / P-W3v); the passability code is the
# sole authority over ground movement across natural Water on this map.
# Hover measured next (Dagobah, 2026-09-14, one probe P-Hv): a hover Scout
# Trooper CROSSES natural Water straight (does NOT honour 0x20 -- it floats
# over the lake), in contrast to the ground infantry / vehicle that route
# around. The hover design's Stage A (converted Fresia, 2026-09-16, two
# concordant legs per statement, rA) completed the class: the bikes route
# around authored Impassable (0x100, P-V1), authored InfantryOnly (0x80,
# P-V2) and natural Steep (0x2, P-V4), and cross authored Water (P-V3) as
# they cross the natural lake (P-V5) -- `hover` is a movement-oracle
# locomotor since that day (blocked {Steep, InfantryOnly, Impassable},
# passable {Clear, Water}); its two authored blocked codes were recorded
# as obstacle rows on 2026-09-17 (verification criteria). Air measured too (Dagobah, 2026-09-14, probe P-Air): a Rebel
# Snowspeeder company (Flying) FLIES straight over natural Water -- does NOT
# honour 0x20, like hover; it was unlocked at Tech 1 by a mod that removed only
# its skirmish build-gate (Tactical_Build_Prerequisites), pathfinding unchanged.
# The air design's Stage A (converted Fresia, 2026-09-17, r2, two concordant
# legs per statement, same override) closed the class: the Snowspeeder crosses
# authored Impassable (A1), authored InfantryOnly (A2), authored Water (A3),
# natural Steep (A4) and natural Water (A5) in straight lines -- NO code stops
# a Flying unit, so `air` is NOT a movement-oracle locomotor (empty blocked
# set; the model refuses the name). Untested: any subject x
# locomotor pair not listed. Resets with the other editor-build flags on a
# new editor or game binary.
TERRAIN_PASSABILITY_WRITE_VERIFIED = True
assert (not TERRAIN_PASSABILITY_WRITE_VERIFIED
        or E1_OBJECT_FRAME_VERIFIED)

# Canvas mint gate (phase 2B slice 6 design section 7): the kernel CLI `canvas` verb
# refuses real runs with `canvas-mint-unverified` while this is False.
# VERIFIED 2026-09-18 (docs/the recorded test results "Canvas C1-0", "Canvas
# C0" 13/13, "Canvas C1" 8/8 editor survival, "Canvas C2" 2/2 FoC land
# skirmish loads, "Canvas C2 residuals": far-corner walk on both sizes -- the
# interior Steep rim it found is why the mint defaults to `--rim clear` --
# populate on a canvas with a RECOVERED land index, and the editor-seeded
# space canvas in a FoC space skirmish). Real bytes local evidence. Not covered:
# a space seeding verb (none exists), `--mode new` fills at dims the C1-0
# products did not pin. Resets with the other editor-build flags on a new
# editor or game binary. `--dry-run` stages and gates regardless of the flag.
CANVAS_MINT_VERIFIED = True
assert (not CANVAS_MINT_VERIFIED
        or (TERRAIN_HEIGHT_WRITE_VERIFIED
            and TERRAIN_PASSABILITY_WRITE_VERIFIED))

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
    s16_values: tuple  # original signed plane, row-major iy * width + ix
    cells_u32: tuple  # original packed u32 samples, row-major iy * width + ix
    layer_indices: tuple = ()  # byte 2 of each sample (texture-layer slot), row-major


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


def _grid_parts(ted: TedFile) -> tuple[int, int, bytes]:
    """Width, height and heightfield payload, with every read_height_grid
    refusal (the samples themselves always decode once these pass)."""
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
    return width, height, payload


def height_grid_dims(ted: TedFile) -> tuple[int, int]:
    """(width, height) of the heightfield, refusing exactly as
    read_height_grid does, without decoding the samples."""
    width, height, _ = _grid_parts(ted)
    return width, height


def read_height_grid(ted: TedFile) -> HeightGrid:
    width, height, payload = _grid_parts(ted)
    count = width * height
    cells_u32 = struct.unpack(f"<{count}I", payload)
    # Each sample is little-endian [low s16 | byte 2 | byte 3]: its low s16
    # is every other little-endian signed half-word and its layer slot every
    # fourth byte from byte 2, decoded without a per-sample Python step
    # (test_ted_terrain pins it against the per-sample masks).
    s16_values = struct.unpack(f"<{2 * count}h", payload)[0::2]
    heights = tuple(map(HEIGHT_SCALE.__mul__, s16_values))
    layer_indices = tuple(payload[2::4])
    return HeightGrid(
        width=width, height=height, heights=heights,
        s16_values=s16_values, cells_u32=cells_u32,
        layer_indices=layer_indices)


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


def world_to_grid(
        grid: HeightGrid, x: float, y: float) -> tuple[float, float]:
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


def world_z_to_s16(z: float) -> tuple[int, bool]:
    if isinstance(z, float) and math.isnan(z):
        raise ValueError("world height must not be NaN")
    try:
        scaled = z / HEIGHT_SCALE
    except OverflowError:
        return (-32768 if z < 0 else 32767), True
    if not math.isfinite(scaled):
        return (-32768 if scaled < 0 else 32767), True
    q = round(scaled)
    clamped = q < -32768 or q > 32767
    return max(-32768, min(32767, q)), clamped


def grid_to_world(
        grid: HeightGrid, ix: int, iy: int) -> tuple[float, float]:
    if not E1_OBJECT_FRAME_VERIFIED:
        raise TerrainRefusal(
            "heightfield-unverified",
            "stored-object to grid-frame mapping is unverified (E1)")
    if (isinstance(ix, bool) or not isinstance(ix, int)
            or isinstance(iy, bool) or not isinstance(iy, int)
            or not (0 <= ix < grid.width and 0 <= iy < grid.height)):
        raise TerrainRefusal("invalid-grid-index", "sample index is outside the grid")
    return ix * CELL_WORLD_UNITS, iy * CELL_WORLD_UNITS


def write_height_grid(
        ted: TedFile, grid: HeightGrid,
        new_s16: Sequence[int], *, restage_from: bytes | None = None) -> TedFile:
    """Stage a low-s16 height plane; bytes 2-3 of every sample preserved.

    Returns a new tree that shares every node off the heightfield path
    with ``ted``; ``ted`` itself is never modified. A caller that edits
    the result anywhere else must copy those nodes first (CopyOnWrite).
    ``restage_from``, the bytes ``ted`` is the sealed parse of, makes the
    result carry its bytes when it can (``restaged``).
    """
    expected_length = grid.width * grid.height
    if len(new_s16) != expected_length:
        raise TerrainRefusal(
            "invalid-s16",
            f"height plane has {len(new_s16)} entries; expected {expected_length}")
    for value in new_s16:
        if type(value) is not int or not -32768 <= value <= 32767:
            raise TerrainRefusal(
                "invalid-s16",
                "height plane entries must be signed 16-bit integers")

    snapshot = _snapshot_payload(ted, grid)
    # The splice only for a list or tuple plane: a one-shot iterator was used
    # up by the check above, and a custom sequence's len() may not match its
    # iteration, which the reference's zip tolerates.
    if snapshot is None or type(new_s16) not in (list, tuple):
        payload = struct.pack(
            f"<{expected_length}I",
            *[(cell & 0xFFFF0000) | (value & 0xFFFF)
              for cell, value in zip(grid.cells_u32, new_s16)])
    else:
        # The same (cell & 0xFFFF0000) | (value & 0xFFFF) per sample: bytes
        # 0-1 from the plane, bytes 2-3 from the snapshot's packed samples.
        payload = bytearray(snapshot)
        plane = struct.pack(f"<{expected_length}h", *new_s16)
        payload[0::4] = plane[0::2]
        payload[1::4] = plane[1::2]
        payload = bytes(payload)
    return _with_cells_payload(ted, payload, restage_from=restage_from)


def _snapshot_payload(ted: TedFile, grid: HeightGrid) -> bytes | None:
    """The writers' height-snapshot-mismatch refusal, unless the target
    matches the snapshot ``grid``: read_height_grid(ted) has its width,
    height and cells_u32 (a tuple of the payload's u32 samples).

    A snapshot whose cells_u32 is a tuple of plain ints (``type(x) is
    int``: no bool or numpy scalar, whose bitwise operations the writer's
    formula may refuse or compute otherwise) that pack as u32 is
    compared as the payload against those packed bytes (the same test:
    equal u32 tuples pack to equal bytes, and the payload unpacks to exactly
    one tuple), and the payload, which then is the snapshot's samples
    packed, is returned. Any other snapshot is compared by decoding the
    target, as before, and None is returned: the writer then computes
    each sample from the snapshot's cells_u32 as it did."""
    width, height, payload = _grid_parts(ted)
    cells = grid.cells_u32
    if width != grid.width or height != grid.height:
        matches = False
    elif (type(grid.width) is not int or type(grid.height) is not int
          or type(cells) is not tuple or not all(type(cell) is int for cell in cells)):
        # The reference's comparison, with its own operator: != may be
        # overridden by a snapshot type, and == is not its negation.
        matches = not (read_height_grid(ted).cells_u32 != cells)
    else:
        try:
            packed = struct.pack(f"<{len(cells)}I", *cells)
        except (struct.error, TypeError):
            matches = not (read_height_grid(ted).cells_u32 != cells)
        else:
            if packed != payload:
                raise TerrainRefusal(
                    "height-snapshot-mismatch",
                    "target heightfield does not match the supplied snapshot")
            return payload
    if not matches:
        raise TerrainRefusal(
            "height-snapshot-mismatch",
            "target heightfield does not match the supplied snapshot")
    return None


def _with_cells_payload(ted: TedFile, payload: bytes, *,
                        restage_from: bytes | None = None) -> TedFile:
    """A copy of ``ted`` whose sole heightfield chunk holds ``payload``.

    Only the chunks on the c:1/c:101/c:5 path are copied (CopyOnWrite);
    every other node is shared with ``ted``, which is never modified. The
    copy has no cached source, so ``to_bytes`` always re-encodes it.

    ``restage_from`` is the bytes ``ted`` is the sealed parse of: the copy
    is then restaged against them (``restaged``).
    """
    private = CopyOnWrite(ted)
    private.own_all(_CELLS_PATH)
    out = private.tree
    cells = _sole(out.find_all(_CELLS_PATH), "heightfield chunk (c:101/c:5)")
    assert isinstance(cells.body, RawBody) and private.owns(cells)
    cells.body = RawBody(payload)
    if restage_from is not None:
        return restaged(private, restage_from)
    return out


def restaged(private: CopyOnWrite, before: bytes) -> TedFile:
    """The edited view ``private`` of the sealed parse of ``before``, as
    a tree that carries its bytes when ``ted_format.restage`` proves it:
    sealed, with ``to_bytes(use_cache=True)`` the after bytes spliced from
    ``before`` (the bytes a full encode of the view gives) and
    ``deferred_verification`` set, since the whole-file parse and identity
    of those bytes are still the caller's to run. Otherwise (restage cannot
    prove the view, or the parse does not hold ``before``) the view's own
    tree, unchanged, which ``to_bytes`` encodes in full."""
    try:
        result = restage(private, before)
    except TreeMismatch:
        result = None
    return private.tree if result is None else result[1]


LAYER_INDEX_MAX = 63  # loader bound: b2 >= 64 kills the FoC map loader


def write_layer_indices(
        ted: TedFile, grid: HeightGrid,
        new_b2: Sequence[int], *, restage_from: bytes | None = None) -> TedFile:
    """Stage a byte-2 (texture-layer index) plane; bytes 0-1 and 3 preserved.

    Shares nodes with ``ted`` and never modifies it, as write_height_grid
    (``restage_from`` as there).
    """
    expected_length = grid.width * grid.height
    if len(new_b2) != expected_length:
        raise TerrainRefusal(
            "invalid-layer-index",
            f"layer plane has {len(new_b2)} entries; expected {expected_length}")
    for value in new_b2:
        if type(value) is not int or not 0 <= value <= LAYER_INDEX_MAX:
            raise TerrainRefusal(
                "invalid-layer-index",
                f"layer plane entries must be integers in [0, {LAYER_INDEX_MAX}]")

    snapshot = _snapshot_payload(ted, grid)
    # The splice only for a list or tuple plane: a one-shot iterator was used
    # up by the check above, and a custom sequence's len() may not match its
    # iteration, which the reference's zip tolerates.
    if snapshot is None or type(new_b2) not in (list, tuple):
        payload = struct.pack(
            f"<{expected_length}I",
            *[(cell & 0xFF00FFFF) | (value << 16)
              for cell, value in zip(grid.cells_u32, new_b2)])
    else:
        # The same (cell & 0xFF00FFFF) | (value << 16) per sample, value in
        # [0, LAYER_INDEX_MAX]: byte 2 from the plane, the rest from the
        # snapshot's packed samples.
        payload = bytearray(snapshot)
        # bytes(list(...)), not bytes(new_b2): an array or memoryview of a
        # wider item type would give its raw buffer, not one byte per entry.
        payload[2::4] = bytes(list(new_b2))
        payload = bytes(payload)
    return _with_cells_payload(ted, payload, restage_from=restage_from)


def terrain_z(ted, x: float, y: float) -> float:
    """z = "terrain": read grid, transform,
    bilinear-sample. The bilinear model is the editor's own placement
    height (E1: exact to 0.01 on 91.5% of interior corpus objects, versus
    23% for either triangle split)."""
    grid = read_height_grid(ted)
    gx, gy = world_to_grid(grid, x, y)
    return sample_height(grid, gx, gy)
