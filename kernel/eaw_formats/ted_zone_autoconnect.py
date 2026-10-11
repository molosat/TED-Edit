"""Pure computation for Terrain Editor Auto Connect Zones (148 / 1015).

Port of a local evidence script; algorithm and provenance are
in the design notes. Reads the saved base passability plane, never
object footprint bits. No parsed objects are mutated. Empty windows and chosen
code zero are refused because the editor's behaviour there is unverified.

Connection ordering follows the prototype's inferred bucket growth policy.
The bucket history of an existing map is unavailable in a TED; start with the
smallest supported bucket count accommodating its saved connection list.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Callable, Sequence

from .ted_format import MiniBody, TedFile
from .ted_hint_zones import Zone
from .ted_passability import read_passability_grid
from .ted_terrain import TerrainRefusal, read_height_grid

Window = tuple[int, int, int, int]


def pass_lookup(ted: TedFile) -> tuple[Callable[[int, int], int | None], int, int]:
    """Return base-code lookup and dimensions; storage is x * height + y."""
    try:
        grid = read_passability_grid(ted, read_height_grid(ted))
    except TerrainRefusal as exc:
        raise ValueError(f"cannot read Auto Connect passability plane: {exc}") from exc

    def code_at(x: int, y: int) -> int | None:
        if 0 <= x < grid.width and 0 <= y < grid.height:
            return grid.codes[x * grid.height + y]
        return None

    return code_at, grid.width, grid.height


def playable_box(ted: TedFile) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Read land playable min/max from c:1/c:0x103 minis 5 and 6."""
    nodes = ted.find_all((("c", 1), ("c", 0x103)))
    if len(nodes) != 1 or not isinstance(nodes[0].body, MiniBody):
        raise ValueError("Auto Connect requires one playable box")
    corners = []
    for ident in (5, 6):
        minis = [m for m in nodes[0].body.minis if m.mini_id == ident]
        if len(minis) != 1 or len(minis[0].payload) != 12:
            raise ValueError("Auto Connect requires playable box minis 5 and 6")
        corner = struct.unpack("<3f", minis[0].payload)
        if not all(math.isfinite(v) for v in corner):
            raise ValueError("Auto Connect requires a finite playable box")
        corners.append(corner)
    return corners[0], corners[1]


def f32(value: float) -> float:
    """Round a world coordinate before the editor's strict comparisons."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def cell_window(lo: Sequence[float], hi: Sequence[float], width: int,
                height: int, cell: float = 20.0) -> Window:
    """Find strict interior bounds, retaining the editor's y-end < hi.x bug.

    End searches exclude the start index, just as FUN_140042420 does. Even a
    single interior row/column therefore fails its search and is refused.
    """
    def start(n, bound):
        return next((i for i in range(n) if f32(i * cell) > bound), None)

    def end(n, first, bound):
        if first is None:
            return None
        return next((i + 1 for i in range(n - 1, first, -1)
                     if f32(i * cell) < bound), None)

    x0, y0 = start(width, lo[0]), start(height, lo[1])
    x1, y1 = end(width, x0, hi[0]), end(height, y0, hi[0])
    if None in (x0, y0, x1, y1):
        raise ValueError("Auto Connect cell window is empty or unset")
    return x0, y0, x1, y1


def auto_connect(zones: Sequence[Zone], code_at: Callable[[int, int], int | None],
                 window: Window) -> dict[int, list[tuple[int, int]]]:
    """Return ordered (target index, chosen code) updates for each zone.

    Later zones own overlapping cells. Count each touching pair of cells in
    eight directions using the target cell's code. Single-code targets precede
    multi-code targets; majorities win, ties retain the first row-major code.
    """
    wx0, wy0, wx1, wy1 = window
    if wx0 >= wx1 or wy0 >= wy1:
        raise ValueError("Auto Connect cell window is empty")
    owner = {}
    boxes = []
    for index, zone in enumerate(zones):
        cells = [(x, y) for x, y, _ in zone.cells
                 if wx0 <= x < wx1 and wy0 <= y < wy1]
        for xy in cells:
            owner[xy] = index
        boxes.append((min(x for x, _ in cells), min(y for _, y in cells),
                      max(x for x, _ in cells), max(y for _, y in cells))
                     if cells else None)

    result = {}
    for index, box in enumerate(boxes):
        counts = {}  # target -> {code: touching-pair count}, insertion ordered
        if box is not None:
            for y in range(max(box[1] - 2, wy0), min(box[3] + 2, wy1)):
                for x in range(max(box[0] - 2, wx0), min(box[2] + 2, wx1)):
                    target = owner.get((x, y))
                    if target is None or target == index:
                        continue
                    touching = sum(owner.get((x + dx, y + dy)) == index
                                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                                   if dx or dy)
                    if touching:
                        code = code_at(x, y)
                        if code is None:
                            raise ValueError("Auto Connect cell is outside passability plane")
                        codes = counts.setdefault(target, {})
                        codes[code] = codes.get(code, 0) + touching
        single = [(t, next(iter(codes))) for t, codes in counts.items() if len(codes) == 1]
        multiple = [(t, max(codes, key=codes.get))
                    for t, codes in counts.items() if len(codes) > 1]
        result[index] = single + multiple
        if any(code == 0 for _, code in result[index]):
            raise ValueError("Auto Connect chose code 0; editor behaviour is unverified")
    return result


def _hash(key: int) -> int:
    """Editor pointer-key hash: one Park-Miller step after low-u32 mixing."""
    value = ((key & 0xFFFFFFFF) ^ 0xDEADBEEF) & 0x7FFFFFFF
    value = (value % 127773) * 16807 - (value // 127773) * 2836
    return value + 0x7FFFFFFF if value < 0 else value


def _regroup(items: Sequence[int], buckets: int) -> list[int]:
    """First-seen bucket order, with ascending keys inside each bucket."""
    groups = {}
    for item in items:
        groups.setdefault(_hash(item) & (buckets - 1), []).append(item)
    return [item for group in groups.values() for item in sorted(group)]


def umap_insert(ordered: Sequence[int], keys: Sequence[int]) -> list[int]:
    """Insert new keys into the saved map order, rehashing before growth."""
    ordered = list(ordered)
    buckets = 8
    while len(ordered) > buckets:
        buckets *= 8 if buckets < 512 else 2
    for key in keys:
        if key in ordered:
            continue
        if len(ordered) + 1 > buckets:
            buckets *= 8 if buckets < 512 else 2
            ordered = _regroup(ordered, buckets)
        ordered = _regroup(ordered + [key], buckets)
    return ordered


def predict(ted: TedFile, zones: Sequence[Zone]) -> tuple[list[list[tuple[int, int]]], Window]:
    """Compute ordered after-state (target id, code) lists without mutation."""
    code_at, width, height = pass_lookup(ted)
    lo, hi = playable_box(ted)
    window = cell_window(lo, hi, width, height)
    updates = auto_connect(zones, code_at, window)
    result = []
    for index, zone in enumerate(zones):
        codes = {c.target_id: c.code for c in zone.connections}
        order = [c.target_id for c in zone.connections]
        added = []
        for target, code in updates[index]:
            ident = zones[target].zone_id
            if ident not in codes:
                codes[ident] = 0
                added.append(ident)
            codes[ident] |= code
        result.append([(ident, codes[ident]) for ident in umap_insert(order, added)])
    return result, window
