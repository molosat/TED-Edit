"""Pure AI hint zoning for the x64 Terrain Editor (148 / 1115).

The generator reads the saved base passability plane, playable box, height
plane and, when Preserve is enabled, loaded zone cells. Objects do not feed
the calculation. Binary32 rounding follows the editor's expression order.

IMPORTANT: the supplied closure's LandZonePathFinder virtual targets were
resolved against the wrong vtable. The actual table starts at 0x140C1C338:
count +0x188 is FUN_1401E46F0, indexed access +0x190 is FUN_1401E4660,
and clear +0x1D0 is FUN_1401E3460. The three successful captures exercised
Preserve=True, retaining all loaded zones; they cannot certify regeneration
with Preserve=False. Zone IDs on newly allocated editor zones are heap
addresses, unavailable to a pure function. New kernel IDs are deterministic.

Extensions beyond editor parity: strict=False clamps a zero region count
to one and skips nonexistent neighbour regions, reporting named guards.
strict=True raises ZoneGenerateRefusal instead. The user-defined flag at
zone+0x154 is session-only, absent from the wire format; loaded zones have it
set. New zones clear it, but a save/reload sets it again.
If more than 100 retained zones prevent the size loop from converging, a
guarded one-region partition terminates with ``region-count-saturation``;
the two pointer/division guards alone cannot make that loop terminate.
"""
from __future__ import annotations

import math
import struct
from bisect import insort
from dataclasses import dataclass, field

from . import ted_hint_zones as hints
from .ted_format import RawBody, TedFile
from .ted_terrain import read_height_grid
from .ted_zone_autoconnect import (auto_connect, cell_window, f32,
                                  pass_lookup, playable_box, umap_insert, _hash)


class ZoneGenerateRefusal(ValueError):
    """A deterministic generator refusal, with a machine-readable check."""

    def __init__(self, check: str, message: str):
        super().__init__(message)
        self.check = self.error_class = check


@dataclass
class GeneratedZones(hints.HintZones):
    """Wire collection plus the unsaved +0x154 state, in zone-list order."""

    user_defined_flags: tuple[bool, ...] = ()


def _guard(check, message, strict, guards):
    if strict:
        raise ZoneGenerateRefusal(check, message)
    if check not in guards:
        guards.append(check)


def region_counts(width: int, height: int, size: int = 6, *,
                  strict: bool = False, guards: list[str] | None = None):
    """FUN_140042240: horizontal count rounds down odd, vertical down even."""
    if size <= 0 or width <= 0 or height <= 0:
        raise ZoneGenerateRefusal("invalid-grid", "positive region dimensions required")
    if guards is None:
        guards = []
    x, y = width // size, height // size
    x -= not (x & 1)
    y -= y & 1
    if x == 0 or y == 0:
        _guard("divide-by-zero", f"region count {x} x {y} at size {size}", strict, guards)
        x, y = max(x, 1), max(y, 1)
    # Below one horizontal region the editor produces -1, rather than zero.
    # Such a region cannot be indexed either; use the same neighbour guard.
    if x < 0:
        _guard("invalid-neighbour", "negative horizontal region count", strict, guards)
        x = 1
    return x, y


def _height(grid, x, y):
    """FUN_1400B6220: y interpolation first, then x, at binary32 precision."""
    inverse = f32(1.0 / 20.0)
    ix, iy = math.floor(f32(x * inverse)), math.floor(f32(y * inverse))
    fx = f32(f32(x - f32(ix * 20.0)) * inverse)
    fy = f32(f32(y - f32(iy * 20.0)) * inverse)

    def at(a, b):
        a = max(0, min(grid.width - 1, a))
        b = max(0, min(grid.height - 1, b))
        return f32(grid.s16_values[b * grid.width + a] * (25.0 / 512.0))

    a, b = at(ix, iy), at(ix + 1, iy)
    a = f32(f32(f32(at(ix, iy + 1) - a) * fy) + a)
    b = f32(f32(f32(at(ix + 1, iy + 1) - b) * fy) + b)
    return f32(f32(f32(b - a) * fx) + a)


@dataclass
class _Cell:
    x: int
    y: int
    code: int
    edge: int
    owner: int = -1
    previous: int = -1
    neighbours: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class _Construct:
    code: int
    cells: list[_Cell] = field(default_factory=list)
    deleted: bool = False  # +B8
    zone: int = -1        # +C0
    left: list[int] = field(default_factory=list)    # +08 / count +10
    right: list[int] = field(default_factory=list)   # +20 / count +28
    top: list[int] = field(default_factory=list)     # +38 / count +40
    bottom: list[int] = field(default_factory=list)  # +50 / count +58
    boundary: list[int] = field(default_factory=list)  # +68 / count +70
    connections: list[tuple[int, int]] = field(default_factory=list)
    min_x: int = 0
    max_x: int = 0
    min_y: int = 0
    max_y: int = 0
    fraction: float = 0.0  # +B4
    sole: bool = False     # +B1

    @property
    def width(self):
        return self.max_x - self.min_x + 1

    @property
    def height(self):
        return self.max_y - self.min_y + 1

    @property
    def border(self):
        return bool(self.left or self.right or self.top or self.bottom)

    def corner(self, mask):
        # FUN_140043830 uses an else-if chain, significant on a one-cell
        # wide/high region where a cell can carry several corner masks.
        return any(next((m for m in (5, 6, 9, 10) if c.edge & m == m), 0)
                   == mask for c in self.cells)


@dataclass
class _Region:
    x0: int
    y0: int
    width: int
    height: int
    constructs: list[_Construct] = field(default_factory=list)


def _stats(region):
    """FUN_140043830: border vectors and ordered component adjacency."""
    for q in region.constructs:
        if q.deleted:
            continue
        q.left, q.right, q.top, q.bottom, q.boundary = [], [], [], [], []
        q.connections = []
        q.fraction = f32(len(q.cells) / (region.width * region.height))
        q.sole = len(region.constructs) == 1
        if not q.cells:
            continue
        q.min_x, q.max_x = min(c.x for c in q.cells), max(c.x for c in q.cells)
        q.min_y, q.max_y = min(c.y for c in q.cells), max(c.y for c in q.cells)
        for i, cell in enumerate(q.cells):
            for bit, side in ((2, q.left), (1, q.right), (4, q.top), (8, q.bottom)):
                if cell.edge & bit:
                    side.append(i)
            if cell.neighbours:
                q.boundary.append(i)
        records = {}
        for i in q.boundary:
            for code, target in q.cells[i].neighbours:
                if target not in records:
                    records[target] = [code, -1, 1, 0]
                elif records[target][0] == code:
                    records[target][2] += 1
                else:
                    if records[target][1] == -1:
                        records[target][1] = code
                    records[target][3] += 1
        q.connections = [(r[1] if r[3] > r[2] else r[0], t)
                         for t, r in records.items()]


def _build_region(x0, y0, width, height, code_at, protected):
    """FUN_140044DC0 / FUN_14003D4A0: row-major, four-way flood fill."""
    region = _Region(x0, y0, width, height)
    # Protected cells already carry a zone owner, so none seed a construct.
    if protected and all((x, y) in protected for y in range(y0, y0 + height)
                         for x in range(x0, x0 + width)):
        return region
    cells = [_Cell(x, y, code_at(x, y),
                   (1 if x == x0 + width - 1 else 0)
                   | (2 if x == x0 else 0)
                   | (4 if y == y0 + height - 1 else 0)
                   | (8 if y == y0 else 0),
                   owner=protected.get((x, y), -1))
             for y in range(y0, y0 + height) for x in range(x0, x0 + width)]
    locked = protected
    for y in range(height):
        for x in range(width):
            seed = cells[y * width + x]
            if seed.owner != -1:
                continue
            index = len(region.constructs)
            region.constructs.append(_Construct(seed.code))
            # Reverse push gives the recursive decompile's right,left,up,down.
            stack = [(x, y, -1)]
            while stack:
                a, b, direction = stack.pop()
                if not (0 <= a < width and 0 <= b < height):
                    continue
                cell = cells[b * width + a]
                if (cell.x, cell.y) in locked or cell.owner == index:
                    continue
                if cell.code != seed.code:
                    cell.neighbours.append((seed.code, index))
                    continue
                cell.owner = index
                if direction != 3:
                    stack.append((a, b - 1, 2))
                if direction != 2:
                    stack.append((a, b + 1, 3))
                if direction != 1:
                    stack.append((a - 1, b, 0))
                if direction != 0:
                    stack.append((a + 1, b, 1))
    for cell in cells:
        if (cell.x, cell.y) not in locked:
            region.constructs[cell.owner].cells.append(cell)
    _stats(region)
    # FUN_14003D700 merges small enclosed constructs into the highest-code
    # neighbour; FUN_14003D9D0 merges small Steep constructs bordering Water.
    for water in (False, True):
        changed = False
        for q in region.constructs:
            if q.deleted or len(q.cells) >= 10 or (q.code != 2 if water else q.border):
                continue
            target, best = -1, -1
            for i in q.boundary:
                for code, neighbour in q.cells[i].neighbours:
                    if water:
                        if code == 32:
                            target = neighbour
                            break
                    elif best < code:
                        best, target = code, neighbour
            if target < 0:
                continue
            dest = region.constructs[target]
            for cell in q.cells:
                cell.previous, cell.owner = q.code, target
                cell.neighbours = [p for p in cell.neighbours if p[1] != target]
                dest.cells.append(cell)
            q.deleted, q.cells = True, []
            changed = True
        if changed:
            _stats(region)
    return region


def _regions(window, nx, ny, code_at, protected):
    """FUN_1400430F0: distribute remainders onto the first rows/columns."""
    x0, y0, x1, y1 = window
    sx, rx = divmod(x1 - x0, nx)
    sy, ry = divmod(y1 - y0, ny)
    regions = []
    y = y0
    for row in range(ny):
        h = sy + (row < ry)
        x = x0
        for col in range(nx):
            w = sx + (col < rx)
            regions.append(_build_region(x, y, w, h, code_at, protected))
            x += w
        y += h
    return regions


@dataclass
class _MissingRegion:
    index: int
    count: int


def _groups(regions, nx, ny, strict, guards):
    """FUN_140044870's alternating 2x2 groups, in editor scan order."""
    result = []

    def at(index):
        if 0 <= index < len(regions):
            return regions[index]
        # Pointer construction itself does not fault in the editor. Refuse
        # only if a subsequent region pass actually dereferences it.
        return _MissingRegion(index, len(regions))

    for row in range(ny // 2):
        for col in range(nx // 2 + 1):
            x = (2 * col if row % 2 == 0 else 0 if col == 0 else 2 * col - 1)
            a, b = row * 2 * nx + x, (row * 2 + 1) * nx + x
            right = not (row % 2 == 0 and col == nx // 2 or row % 2 == 1 and col == 0)
            last_even = row % 2 == 0 and col == nx // 2
            left = bool(col) or last_even
            result.append([at(a), at(b), at(b + 1) if right else None,
                           at(a + 1) if right else None,
                           at(b - 1) if left else None, at(a - 1) if left else None,
                           at(a - nx) if row else None,
                           at(a + 1 - nx) if row and right else None])
    return result


def _palette(index):
    values = (0xffff0000, 0xff00ff00, 0xff0000ff, 0xffffff00, 0xffff00ff,
              0xff00ffff, 0xff770000, 0xff007700, 0xff000077, 0xff777700,
              0xff770077, 0xff007777, 0xffff7777, 0xff77ff77, 0xff7777ff,
              0xffffff77, 0xffff77ff, 0xff77ffff, 0xffcc0044, 0xffcc4400,
              0xff00cc44, 0xff44cc00, 0xff4400cc, 0xff0044cc)
    v = values[index % 24]
    return tuple(f32(((v >> shift) & 255) / 255.0) for shift in (16, 8, 0, 24))


def _connect(collection, code_at, window):
    zones = collection.zones
    updates = auto_connect(zones, code_at, window)
    for index, zone in enumerate(zones):
        codes = {zones[target].zone_id: code for target, code in updates[index]}
        for ident in umap_insert([], list(codes)):
            zone.set_connection_bit(ident, codes[ident], zone.zone_id_width)


def _cell_order(keys):
    """FUN_1401EC720's map order without regrouping the full list per cell."""
    buckets, groups, seen = 8, {}, set()
    for key in keys:
        if key in seen:
            continue
        if len(seen) + 1 > buckets:
            buckets *= 8 if buckets < 512 else 2
            previous = groups
            groups = {}
            for group in previous.values():
                for old in group:
                    insort(groups.setdefault(_hash(old) & (buckets - 1), []), old)
        insort(groups.setdefault(_hash(key) & (buckets - 1), []), key)
        seen.add(key)
    return [key for group in groups.values() for key in group]


def generate_zones(ted: TedFile, preserve: bool = False, *,
                   strict: bool = False) -> tuple[GeneratedZones, list[str]]:
    """Return ``(HintZones, guards)`` without mutating the input TED tree."""
    if type(preserve) is not bool or type(strict) is not bool:
        raise ValueError("preserve and strict must be bool")
    nodes = ted.find_all((("c", 1), ("c", 0x10b)))
    if len(nodes) != 1 or not isinstance(nodes[0].body, RawBody):
        raise ZoneGenerateRefusal("invalid-grid", "expected one raw hint-zone payload")
    original = hints.parse(nodes[0].body.payload)
    code_at, width, height = pass_lookup(ted)
    window = cell_window(*playable_box(ted), width, height)
    grid = read_height_grid(ted)
    collection = original if preserve else hints.HintZones()
    guards = []
    x0, y0, x1, y1 = window
    protected = {}
    for i, zone in enumerate(collection.zones):
        zone.clear_connections()
        cells: list[tuple[int, int]] = [
            (x, y) for x, y, _ in zone.cells if x0 <= x < x1 and y0 <= y < y1]
        for cell in cells:
            protected[cell] = i
        if not cells:
            # No interior samples can define a replacement centre. Keep its
            # saved bytes and roster slot; later connection indices use it.
            continue
        sums = [0.0, 0.0]
        for cell in cells:
            for axis in (0, 1):
                sums[axis] = f32(sums[axis] + cell[axis])
        x, y = (f32(f32(s / len(cells)) * 20.0) for s in sums)
        zone.set_centre((x, y, _height(grid, x, y)))
    retained = len(collection.zones)
    size = 6
    while True:
        nx, ny = region_counts(x1 - x0, y1 - y0, size, strict=strict, guards=guards)
        regions = _regions(window, nx, ny, code_at, protected)
        count = _merge_regions(_groups(regions, nx, ny, strict, guards), retained,
                               strict, guards)
        if count <= 100:
            break
        if nx == 1 and ny == 1:
            _guard("region-count-saturation", "retained zones exceed 100 after the partition "
                   "has collapsed to one region", strict, guards)
            break
        size += 1
    roster = [[] for _ in range(count)]
    for region in regions:
        for q in region.constructs:
            if q.deleted:
                continue
            if q.zone < 0:
                q.zone = len(roster)
                roster.append([])
            roster[q.zone].extend(q.cells)
    used = {z.zone_id for z in original.zones}
    ident = max(used, default=0) + 1
    id_width = max((z.zone_id_width for z in original.zones), default=8)
    names = {z.name.casefold() for z in collection.zones if z.name is not None}
    name_number = 1
    for index, cells in enumerate(roster):
        if index < retained:
            continue
        if not cells:
            raise ZoneGenerateRefusal("invalid-grid", "generated zone has no cells")
        sums = [0.0, 0.0]
        for cell in cells:
            sums[0] = f32(sums[0] + cell.x)
            sums[1] = f32(sums[1] + cell.y)
        reciprocal = f32(1.0 / len(cells))
        x, y = (f32(f32(s * reciprocal) * 20.0) for s in sums)
        # Fresh editor identifiers are allocator pointers. They cannot be
        # recovered from TED map inputs; assign stable kernel identities.
        if ident >= 1 << (id_width * 8):
            raise ZoneGenerateRefusal("id-overflow", "generated zone id does not fit the map")
        # FUN_14003D2A0 starts at one and skips existing names, regardless
        # of the retained roster count. Comparison is case-insensitive.
        while f"New Zone {name_number}".casefold() in names:
            name_number += 1
        name = f"New Zone {name_number}"
        names.add(name.casefold())
        zone = collection.append_zone((x, y, _height(grid, x, y)),
                                      name, _palette(index), ident, id_width)
        ident += 1
        by_key = {(c.y << 16) | c.x: c for c in cells}
        keys = _cell_order([(c.y << 16) | c.x for c in cells])
        zone.paint_cells([(by_key[k].x, by_key[k].y) for k in keys])
    _connect(collection, code_at, window)
    flags = (True,) * retained + (False,) * (len(collection.zones) - retained)
    return GeneratedZones(collection.chunks, flags), guards


def _merge_regions(groups, next_id, strict, guards):
    """FUN_140045C30: three ordered, in-place passes over region groups.

    Tables name the decompile's side offsets rather than assuming compass
    directions: 0x10 left, 0x28 right, 0x40 top, 0x58 bottom.
    """
    def members(region):
        if region is None:
            return ()
        if isinstance(region, _MissingRegion):
            _guard("invalid-neighbour", f"region {region.index} outside "
                   f"{region.count} regions", strict, guards)
            return ()
        return region.constructs

    def n(q, side):
        return len(getattr(q, side))

    def same(q, candidate, assigned):
        return (not candidate.deleted and candidate.code == q.code
                and (candidate.zone != -1 if assigned else candidate.zone == -1))

    def borrow(q, region, side):
        # All borrow loops stop on their FIRST eligible construct.
        for candidate in members(region):
            if same(q, candidate, True) and n(candidate, side) > 0:
                q.zone = candidate.zone
                return True
        return False

    # Seed, two inward neighbours, diagonal. Each neighbour tuple is
    # (region slot, seed side, primary, opposite, cross, extent, corner).
    # 040BA0 (A), 03EB00 (B), 03DC90 (C), 03FB40 (D).
    corner_passes = (
        (0, ("top", "right"),
         (1, "top", "bottom", "top", "left", "height", 9),
         (3, "right", "left", "right", "bottom", "width", 6),
         2, ("left", "top"), ("bottom", "right")),
        (1, ("bottom", "right"),
         (0, "bottom", "top", "bottom", "left", "height", 5),
         (2, "right", "left", "right", "top", "width", 10),
         3, ("left", "bottom"), ("top", "right")),
        (2, ("bottom", "left"),
         (3, "bottom", "top", "bottom", "right", "height", 6),
         (1, "left", "right", "left", "top", "width", 9),
         0, ("right", "bottom"), ("top", "left")),
        (3, ("top", "left"),
         (2, "top", "bottom", "top", "right", "height", 10),
         (0, "left", "right", "left", "bottom", "width", 5),
         1, ("right", "top"), ("bottom", "left")),
    )

    def seed_pass(group, spec):
        nonlocal next_id
        slot, inward, first, second, diagonal, dfirst, dsecond = spec
        before = next_id
        for q in members(group[slot]):
            if q.deleted or (slot != 0 and q.zone != -1):
                continue
            eligible = (q.sole or ((q.fraction > f32(.85)
                        or q.fraction == f32(.85) and len(q.cells) > 24)
                        and any(n(q, side) > 3 for side in inward)))
            if not eligible:
                continue
            q.zone = next_id
            found = []
            for neighbour, seed_side, primary, opposite, cross, extent, mask in (first, second):
                joined = False
                if n(q, seed_side) > 0:
                    for candidate in members(group[neighbour]):
                        if not same(q, candidate, False):
                            continue
                        p, o, c = (n(candidate, s) for s in (primary, opposite, cross))
                        if p == 0:
                            continue
                        density = f32(len(candidate.cells) / (candidate.width * candidate.height))
                        if (candidate.corner(mask) or
                            ((o <= p or (getattr(candidate, extent) - c > 2 and density >= .5))
                             and (p < 1 or f32(c / p) < 2.0))):
                            candidate.zone = next_id
                            joined = True
                found.append(joined)
            for joined, (primary, cross) in zip(found, (dfirst, dsecond)):
                if joined:
                    for candidate in members(group[diagonal]):
                        if not same(q, candidate, False):
                            continue
                        p, c = n(candidate, primary), n(candidate, cross)
                        if p > 0 and (c < 1 or f32(c / p) < 2.0):
                            candidate.zone = next_id
            if not any(found) and not q.sole:
                q.zone = -1
            else:
                next_id += 1
        return next_id > before

    def fallback(group):
        # 045DC0 accumulates binary32 fractions in B,A,C,D order; equal
        # totals retain the first encountered passability code.
        nonlocal next_id
        totals = {}
        for slot in (1, 0, 2, 3):
            for q in members(group[slot]):
                if not q.deleted:
                    totals[q.code] = f32(totals.get(q.code, 0.0) + q.fraction)
        if not totals:
            return
        code = max(totals, key=totals.get)
        for slot in (1, 0, 2, 3):
            for q in members(group[slot]):
                if not q.deleted and q.code == code:
                    q.zone = next_id
        next_id += 1

    def outer_a(group):
        # FUN_140041A00 (A borrows from F/G, or propagates to them).
        for q in members(group[0]):
            if q.deleted:
                continue
            left, bottom = n(q, "left"), n(q, "bottom")
            if q.zone == -1:
                if left and bottom <= left and borrow(q, group[5], "right"):
                    continue
                if bottom and left < bottom:
                    if group[3] is None and bottom < n(q, "right"):
                        continue
                    if borrow(q, group[6], "top"):
                        continue
                if left and borrow(q, group[5], "right"):
                    continue
                if bottom:
                    borrow(q, group[6], "top")
            else:
                if left:
                    for c in members(group[5]):
                        if same(q, c, False) and n(c, "right") > 0:
                            c.zone = q.zone
                if bottom:
                    for c in members(group[6]):
                        if (same(q, c, False) and n(c, "top") > 0
                                and n(c, "bottom") <= n(c, "top")):
                            c.zone = q.zone

    def outer_b(group, tight):
        # FUN_14003F940 (B and E).
        for q in members(group[1]):
            if q.deleted:
                continue
            left = n(q, "left")
            if q.zone == -1:
                if not left:
                    continue
                if n(q, "bottom") and borrow(q, group[4], "right"):
                    continue
                if n(q, "top") < left + 2:
                    borrow(q, group[4], "right")
            elif left:
                for c in members(group[4]):
                    if same(q, c, False) and (n(c, "top") <= n(c, "right")
                                              if tight else n(c, "right") > 0):
                        c.zone = q.zone

    def outer_d(group, tight):
        # FUN_1400409C0 (D and H).
        for q in members(group[3]):
            if q.deleted:
                continue
            bottom = n(q, "bottom")
            if q.zone == -1:
                if not bottom:
                    continue
                if n(q, "right") < n(q, "left") and borrow(q, group[7], "top"):
                    continue
                if n(q, "right") + 2 < bottom:
                    borrow(q, group[7], "top")
            elif bottom:
                for c in members(group[7]):
                    if same(q, c, False) and (n(c, "top") > n(c, "right")
                                              if tight else n(c, "top") > 0):
                        c.zone = q.zone

    # 047000,046B70,046920,046DB0. The two external scans use the
    # LAST matching candidate, unlike borrow loops in the previous pass.
    joins = (
        (0, (1, "top", "bottom", "top"), (3, "right", "left", "right")),
        (1, (0, "bottom", "top", "bottom"), (2, "right", "left", "right")),
        (2, (3, "bottom", "top", "bottom"), (1, "left", "right", "left")),
        (3, (2, "top", "bottom", "top"), (0, "left", "right", "left")),
    )

    def last_join(group, spec):
        slot, first, second = spec
        region = group[slot]
        for q in members(region):
            if q.deleted or q.zone != -1:
                continue
            for neighbour, trigger, positive, zero in (first, second):
                if n(q, trigger):
                    for c in members(group[neighbour]):
                        if same(q, c, True) and n(c, positive) > 0 and n(c, zero) == 0:
                            q.zone = c.zone
                if q.zone != -1:
                    break
            if q.zone == -1:
                for index in q.boundary:
                    for _, target in q.cells[index].neighbours:
                        candidate = region.constructs[target]
                        if not candidate.deleted and candidate.zone != -1:
                            q.zone = candidate.zone
                            break
                    if q.zone != -1:
                        break

    for group in groups:
        changed = [seed_pass(group, spec) for spec in corner_passes]
        if not any(changed) and group[2] is not None and group[3] is not None:
            fallback(group)
        outer_a(group)
        outer_b(group, True)
        outer_d(group, True)
    for group in groups:
        outer_a(group)
        outer_b(group, False)
        outer_d(group, False)
    for group in groups:
        for spec in joins:
            last_join(group, spec)
    return next_id
