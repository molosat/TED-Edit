"""Density scatter (W5, Phase 7 verification criteria): sampling, filters, erase and reapply.

Qt-free. A stamp fills a brush disc up to a density (objects per 10,000
square units), counting the palette objects already there, so repeated
passes do not pile up; a minimum spacing holds between every new point and
every palette object, old or new. Candidates are drawn uniformly in the
disc (an angle, then ``r * sqrt(u)``, as the kernel's ``scatter_points``
draws a circle) with a budget of 64 attempts per point.

The target count is ``density * pi r^2 / 10,000`` rounded by one seeded
draw (``floor(t + u)``, so small brushes still reach the density on
average), then scaled to the eligible part of the disc: a probe of that
many candidates is judged by the filters, and the eligible ones are the
target. A disc half off the map, or half on water, so gets the density on
its eligible half instead of the whole count crowded there.

Every random draw comes from the generator passed in
(``seeded.rng_for(seed, gesture)``), in a fixed order: the rounding draw,
the probe, the candidates and one (type, heading) pair of uniforms per
point. One seed and gesture give the same points in every run (P7-K3).

Ring and Polygon fills (M9 Decision 6) sample a shape instead of a disc:
``area_points`` draws over the shape's bounding box in the same order (the
rounding draw, the probe, the candidates), and refuses a box or a fill too
large to sample (``AreaTooLarge``) before any candidate is drawn.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import math
import zlib
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from .placement_tools import footprint_cells, world_cell
from .shaping import inside_polygon
from .palette import Palette, WEIGHT_MAX

ATTEMPTS_PER_POINT = 64          # the kernel's SCATTER_ATTEMPTS_PER_POINT
AREA_UNIT = 10_000.0             # density is objects per this many square units
CLEAR = 1
DEFAULT_CODES = frozenset({CLEAR})
# The passability codes the filter offers (the kernel's authorable codes).
CODE_NAMES = ((0x1, "Clear"), (0x2, "Steep"), (0x20, "Water"), (0x80, "InfantryOnly"), (0x100, "Impassable"))
# Ring and Polygon fills (M9 Decision 6): the most probe points a shape's
# box may take, and the most objects one fill may place.
MAX_FIELD_PROBE = 100_000
MAX_FIELD_OBJECTS = 1000
MIN_FIELD_CORNERS = 3
PERCENT_SCALE = 100.0
RING_RADIUS = "A ring needs an outer radius above 0"
RECTANGLE_SPAN = "Drag between opposite corners to give the rectangle a width and height"
POLYGON_CORNERS = "A polygon needs 3 corners"
POLYGON_AREA = "The polygon encloses no area"
EMPTY_SPREAD = "The Z spread is empty (its minimum is above its maximum)"

# Agent fields are opt-in: editor stamp/fill sampling and draw order stay unchanged.
AUTO_CLUSTER_AREA_HECTARES = 4.0
CLUSTER_OBJECTS_PER_CENTRE = 24.0
CLUSTER_COVERAGE_RATIO = 0.5
DEFAULT_CLUSTER_FALLOFF = 2.0
UNDERGROWTH_RADIUS_RATIO = 0.55
UNDERGROWTH_DENSITY_RATIO = 2.0
RADIAL_AREA_DIMENSIONS = 2.0
HALF_RATIO = 0.5
BELT_ACROSS_SIGMA_RATIO = 0.23
BELT_CLUMP_FLOOR_RATIO = 0.2
BELT_CLUMP_WAVELENGTH_WIDTHS = 3.0
# Squaring the 0-1 clump wave sharpens dense clumps and widens the thin stretches between them.
BELT_CLUMP_SHARPNESS_EXPONENT = 2.0
BELT_ARC_SEGMENTS = 128


def field_palette(
    palette: Palette | None, available: Callable[[str], bool], current: str | None = None,
) -> tuple[Palette, tuple[str, ...]]:
    if not palette:
        palette = Palette(((current, WEIGHT_MAX),)) if current is not None else Palette(())
    missing: tuple[str, ...] = tuple(name for name in palette.names if not available(name))
    return Palette(tuple(entry for entry in palette.entries if entry[0] not in missing)), missing


def z_offset(rng: Generator, low_world: float, high_world: float) -> float:
    if low_world > high_world:
        raise ValueError(EMPTY_SPREAD)
    # A separate stream keeps XY, type and heading stable when only depth changes.
    return low_world + float(rng.random()) * (high_world - low_world)


def ring_field(centre: tuple[float, float], inner: float, outer: float) -> Ring:
    if outer <= 0:
        raise ValueError(RING_RADIUS)
    if inner < 0 or inner >= outer:
        raise ValueError("A ring's inner radius must be below its outer radius and at least zero")
    return Ring(*centre, inner, outer)


def polygon_field(points: tuple[tuple[float, float], ...]) -> PolygonShape:
    if len(set(points)) < MIN_FIELD_CORNERS:
        raise ValueError(POLYGON_CORNERS)
    if not encloses_area(points):
        raise ValueError(POLYGON_AREA)
    return PolygonShape(points)


def rectangle_corners(
    first: tuple[float, float], opposite: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    return (first, (opposite[0], first[1]), opposite, (first[0], opposite[1]))


def rectangle_field(first: tuple[float, float], opposite: tuple[float, float]) -> PolygonShape:
    if first[0] == opposite[0] or first[1] == opposite[1]:
        raise ValueError(RECTANGLE_SPAN)
    return PolygonShape(rectangle_corners(first, opposite))


def name_crc(name: str) -> int:
    """A type name's CRC (the engine's CRC-32 of the uppercased name), without
    the kernel."""
    return zlib.crc32(name.upper().encode("ascii")) & 0xffffffff


@dataclass(frozen=True)
class Filters:
    """What a scattered point (or, as a brush mask, a vertex: X1) must
    satisfy. ``max_slope`` and ``slope_min`` 0 are off; a height bound of
    None is off; ``codes`` are the allowed passability codes (an empty set
    allows none, None any); ``slots`` and ``zones`` the allowed texture
    slots and AI zone indexes (None any); ``skip_occupied`` refuses cells
    an object's footprint occupies. ``invert`` is the brush masks' switch
    (``masking``) and ``polygon`` the brush masks' polygon filter (world
    (x, y) corners, None off); the scatter never sets either. Terrain
    filters do not apply on space maps."""
    max_slope: float = 0.0
    height_min: float | None = None
    height_max: float | None = None
    codes: frozenset | None = DEFAULT_CODES
    skip_occupied: bool = True
    slope_min: float = 0.0
    slots: frozenset | None = None
    zones: frozenset | None = None
    invert: bool = False
    polygon: tuple | None = None


def _allowed(values, allowed):
    return np.isin(values, np.fromiter(allowed, dtype=np.int64, count=len(allowed)))


def judge(filters, *, height=None, slope=None, codes=None, slots=None, zones=None) -> np.ndarray:
    """The per-criterion tests, shared by the scatter and the brush masks:
    True where every criterion whose input is given holds. A None input
    skips its criterion; ``invert`` is not applied here. Values a set names
    that the map does not hold simply match nothing."""
    inputs = [v for v in (height, slope, codes, slots, zones) if v is not None]
    if not inputs:
        return np.bool_(True)
    ok = np.ones(np.broadcast(*inputs).shape, dtype=bool)
    if slope is not None:
        if filters.max_slope and filters.max_slope > 0:
            ok &= slope <= filters.max_slope
        if filters.slope_min and filters.slope_min > 0:
            ok &= slope >= filters.slope_min
    if height is not None:
        if filters.height_min is not None:
            ok &= height >= filters.height_min
        if filters.height_max is not None:
            ok &= height <= filters.height_max
    if codes is not None and filters.codes is not None:
        ok &= _allowed(codes, filters.codes)
    if slots is not None and filters.slots is not None:
        ok &= _allowed(slots, filters.slots)
    if zones is not None and filters.zones is not None:
        ok &= _allowed(zones, filters.zones)
    return ok


class Ground:
    """The map reads the filters judge against, taken once (at idle, never
    per stamp): the extent, and on land the world heights, the slope plane,
    the passability codes and an occupancy grid of footprint cells."""

    def __init__(self, extent, world=None, slope=None, passability=None, occupied=None):
        self.extent = tuple(float(v) for v in extent)
        self.world, self.slope, self.passability, self.occupied = world, slope, passability, occupied

    @property
    def land(self):
        return self.world is not None

    @classmethod
    def from_arrays(cls, heights, height_scale, passability, *, occupied=None):
        from .slope_rule import slope_plane
        heights = np.asarray(heights)
        h, w = heights.shape
        if occupied is None:
            occupied = np.zeros((h, w), dtype=bool)
        return cls((0.0, 0.0, (w - 1) * 20.0, (h - 1) * 20.0),
                   heights.astype(np.float32) * np.float32(height_scale), slope_plane(heights),
                   None if passability is None else np.array(passability, copy=True), occupied)

    @classmethod
    def of(cls, document, blocked=()):
        """The ground of a map document; ``blocked`` are the occupied cells
        (MapDocument.obstacle_cells, or the same from retained footprints)."""
        if document.kind == "land" and document.heights is not None:
            ground = cls.from_arrays(document.heights, document.height_scale, document.passability)
            ground.occupy(blocked)
            return ground
        return cls(space_extent(document))

    def copy(self):
        """A ground sharing the read-only planes, with its own occupancy."""
        occupied = None if self.occupied is None else self.occupied.copy()
        return Ground(self.extent, self.world, self.slope, self.passability, occupied)

    def occupy(self, cells):
        if self.occupied is None:
            return
        h, w = self.occupied.shape
        for ix, iy in cells:
            if 0 <= ix < w and 0 <= iy < h:
                self.occupied[iy, ix] = True

    def free(self, x, y):
        """Whether the cell under world (x, y) is unoccupied (space: always)."""
        if self.occupied is None:
            return True
        ix, iy = world_cell(x, y)
        h, w = self.occupied.shape
        return not (0 <= ix < w and 0 <= iy < h) or not self.occupied[iy, ix]


def space_extent(document):
    """A space map's placement rectangle: its playable bounds, else its extent."""
    try:
        bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
        if bounds is not None:
            (x0, y0), (x1, y1) = bounds
            return (x0, y0, x1, y1)
    except Exception:
        pass  # an unsupported bounds record uses the space extent
    extent = getattr(document, "space_extent", None)
    if extent is not None:
        width, height = extent
        return (-width / 2, -height / 2, width / 2, height / 2)
    return (-math.inf, -math.inf, math.inf, math.inf)


def accept_mask(points, ground, filters) -> np.ndarray:
    """Per point: inside the map, and on land within the slope, height and
    passability filters and (Skip occupied) on an unoccupied cell.
    ``ground`` is a Ground, or a map document read on the spot."""
    if not isinstance(ground, Ground):
        ground = Ground.of(ground)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x, y = points[:, 0], points[:, 1]
    x0, y0, x1, y1 = ground.extent
    ok = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    if not ground.land or not ok.any():
        return ok
    h, w = ground.world.shape
    # The vertex (cell) under each point, as world_cell rounds (x >= 0 here).
    ix = np.clip(((np.where(ok, x, 0.0) + 10.0) / 20.0).astype(np.intp), 0, w - 1)
    iy = np.clip(((np.where(ok, y, 0.0) + 10.0) / 20.0).astype(np.intp), 0, h - 1)
    slope = ground.slope[iy, ix] if (filters.max_slope or filters.slope_min) else None
    height = None
    if filters.height_min is not None or filters.height_max is not None:
        from .terrain import sample_heights
        height = sample_heights(ground.world, np.where(ok, x, 0.0), np.where(ok, y, 0.0))
    codes = ground.passability[iy, ix] if ground.passability is not None else None
    ok &= judge(filters, height=height, slope=slope, codes=codes)
    if filters.skip_occupied and ground.occupied is not None:
        ok &= ~ground.occupied[iy, ix]
    return ok


class SpacingIndex:
    """Points for the minimum-spacing test and the disc count: a grid hash
    of cell size max(spacing, 20). Two points are too close when their
    distance is below the spacing (the kernel's test)."""

    def __init__(self, points=(), spacing=0.0):
        self.spacing = float(spacing)
        self._size = max(self.spacing, 20.0)
        self._cells = {}
        self._xy = []
        self._array = None
        for x, y in np.asarray(points, dtype=np.float64).reshape(-1, 2):
            self.add(x, y)

    def __len__(self):
        return len(self._xy)

    def _cell(self, x, y):
        return math.floor(x / self._size), math.floor(y / self._size)

    def add(self, x, y):
        x, y = float(x), float(y)
        self._xy.append((x, y))
        self._cells.setdefault(self._cell(x, y), []).append((x, y))
        self._array = None

    def near(self, x, y) -> bool:
        if self.spacing <= 0:
            return False
        cx, cy = self._cell(x, y)
        limit = self.spacing
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for px, py in self._cells.get((gx, gy), ()):
                    if math.hypot(x - px, y - py) < limit:
                        return True
        return False

    def points(self):
        return list(self._xy)

    def count_in(self, shape) -> int:
        """The points ``shape`` contains (a Ring or a PolygonShape)."""
        if not self._xy:
            return 0
        if self._array is None:
            self._array = np.asarray(self._xy, dtype=np.float64)
        return int(np.count_nonzero(shape.contains(self._array)))

    def count_in_disc(self, centre, radius) -> int:
        if not self._xy:
            return 0
        if self._array is None:
            self._array = np.asarray(self._xy, dtype=np.float64)
        d = self._array - np.asarray(centre[:2], dtype=np.float64)
        return int(np.count_nonzero(np.hypot(d[:, 0], d[:, 1]) <= radius))


class Sample:
    """One stamp's result: the accepted points (k, 2), one (type, heading)
    pair of uniforms per point, the stamp's eligible target and the palette
    objects already in the disc."""

    def __init__(self, points, picks, target, existing):
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        self.picks = np.asarray(picks, dtype=np.float64).reshape(-1, 2)
        self.target, self.existing = int(target), int(existing)


def target_count(rng, radius, density) -> int:
    """``density * pi r^2 / 10,000`` rounded by one draw: floor(t + u)."""
    expected = max(0.0, float(density)) * math.pi * float(radius) ** 2 / AREA_UNIT
    return int(math.floor(expected + float(rng.random())))


def _disc(uv, cx, cy, radius):
    angle = uv[:, 0] * (2.0 * math.pi)
    r = radius * np.sqrt(uv[:, 1])
    return np.column_stack((cx + r * np.cos(angle), cy + r * np.sin(angle)))


def density_points(rng, centre, radius, density, spacing, existing, accept, *, claim=None, discs=()) -> Sample:
    """Points for one stamp in the disc at ``centre``.

    ``existing``: the palette objects' (n, 2) positions, or a SpacingIndex
    that persists across a stroke's stamps (the accepted points, and what
    ``claim`` places, are added to it). ``accept(points) -> bool array``
    judges the filters. Each candidate carries its own (type, heading) pair
    of uniforms, so a refused candidate never holds back the next one.

    Without ``claim`` a candidate the filters accept is kept unless it is
    within the spacing of a point in the index. ``claim(x, y, pick)`` instead
    judges every candidate the filters accept, the spacing included, and
    returns the positions it places (the point, its images; each then spaces
    later candidates), or None to refuse it.

    ``discs``: more disc centres (a mirrored stamp's images) whose palette
    objects count as present: the target is topped up to the larger count."""
    index = existing if isinstance(existing, SpacingIndex) else SpacingIndex(existing, spacing)
    cx, cy, radius = float(centre[0]), float(centre[1]), float(radius)
    total = target_count(rng, radius, density)
    empty = np.empty((0, 2))
    if total <= 0 or radius <= 0:
        return Sample(empty, empty, 0, 0)
    probe = _disc(rng.random((total, 2)), cx, cy, radius)
    eligible = int(np.count_nonzero(accept(probe)))
    present = max(index.count_in_disc(c, radius) for c in ((cx, cy), *discs))
    needed = eligible - present
    if needed <= 0:
        return Sample(empty, empty, eligible, present)
    # Per attempt: the disc position (angle, radius) and its (type, heading) draw.
    draws = rng.random((needed * ATTEMPTS_PER_POINT, 4))
    points, kept = [], []
    start, chunk = 0, max(16, 2 * needed)
    while start < len(draws) and len(points) < needed:
        block = draws[start:start + chunk]
        candidates = _disc(block[:, :2], cx, cy, radius)
        for i in np.flatnonzero(np.asarray(accept(candidates), dtype=bool)):
            x, y = float(candidates[i, 0]), float(candidates[i, 1])
            pick = block[i, 2:]
            if claim is None:
                if index.near(x, y):
                    continue
                placed = [(x, y)]
            else:
                placed = claim(x, y, pick)
                if not placed:
                    continue
            for px, py in placed:
                index.add(px, py)
            points.append((x, y))
            kept.append(pick)
            if len(points) == needed:
                break
        start += chunk
        chunk *= 2
    return Sample(points, kept, eligible, present)


class AreaTooLarge(Exception):
    """A Ring or Polygon fill too large to sample: refused before any
    candidate is drawn (the message says why)."""


def _closed(points):
    return tuple(points) + tuple(points[:1])


@dataclass(frozen=True)
class Ring:
    """The ring between radii ``inner`` and ``outer`` around (cx, cy), both
    edges included (an ``inner`` of 0 is a disc)."""
    cx: float
    cy: float
    inner: float
    outer: float

    @property
    def bbox(self):
        return (self.cx - self.outer, self.cy - self.outer, self.cx + self.outer, self.cy + self.outer)

    def contains(self, points) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        d = np.hypot(points[:, 0] - self.cx, points[:, 1] - self.cy)
        return (d >= self.inner) & (d <= self.outer)

    def outline(self, segments=128):
        """Closed polylines: the outer edge, then the inner one (none for a disc)."""
        theta = np.linspace(0.0, 2.0 * math.pi, segments + 1)
        loops = []
        for radius in (self.outer, self.inner):
            if radius > 0:
                loop = [(float(self.cx + radius * math.cos(t)), float(self.cy + radius * math.sin(t)))
                        for t in theta[:-1]]
                loops.append(_closed(loop))
        return tuple(loops)


@dataclass(frozen=True)
class PolygonShape:
    """A polygon of world (x, y) corners; inside is the even-odd rule
    (``shaping.inside_polygon``), so a self-crossing outline keeps its lobes."""
    points: tuple

    @property
    def bbox(self):
        xy = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        return (float(xy[:, 0].min()), float(xy[:, 1].min()), float(xy[:, 0].max()), float(xy[:, 1].max()))

    def contains(self, points) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return np.asarray(inside_polygon(tuple(self.points), points[:, 0], points[:, 1]), dtype=bool)

    def outline(self, segments=128):
        return (_closed(tuple(tuple(float(v) for v in p) for p in self.points)),)


def encloses_area(points, tolerance=1.0) -> bool:
    """Whether polygon corners enclose any area: not all of them within
    ``tolerance`` world units (or a thousandth of their span) of the line
    from the first corner to the farthest one."""
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(xy) < 3:
        return False
    d = xy - xy[0]
    span = np.hypot(d[:, 0], d[:, 1])
    far = int(np.argmax(span))
    if span[far] <= 0:
        return False
    ux, uy = d[far] / span[far]
    off = np.abs(d[:, 0] * uy - d[:, 1] * ux)
    return bool(off.max() > max(tolerance, 1e-3 * span[far]))


def area_points(rng: Generator, shape: Ring | PolygonShape | ClippedPolygon, density: float,
                spacing: float, existing: SpacingIndex | Iterable[tuple[float, float]],
                accept: Callable[[np.ndarray], np.ndarray], *,
                claim: Callable[[float, float, np.ndarray], list[tuple[float, float]] | None] | None = None,
                per_point: int = 1, max_objects: int | None = None) -> Sample:
    """Points filling ``shape`` (a Ring or a PolygonShape) to ``density``,
    as ``density_points`` fills a disc, over the shape's bounding box.

    The draws, in order: the rounding draw for ``total = floor(density *
    box area / AREA_UNIT + u)``; a probe of ``total`` uniform box points,
    of which those the shape contains and ``accept`` holds for are the
    eligible target; then the candidates (four uniforms each: the box
    position and the (type, heading) pick), kept when the shape contains
    them and ``accept`` and ``claim`` (or the spacing) allow. The palette
    objects the shape contains (``existing``) count as present.

    Raises AreaTooLarge before any candidate is drawn when the probe would
    exceed MAX_FIELD_PROBE, or the fill would place more than
    max_objects (default MAX_FIELD_OBJECTS): ``per_point`` objects for each point needed (1, or
    under live mirror 1 plus the mode's image count)."""
    index = existing if isinstance(existing, SpacingIndex) else SpacingIndex(existing, spacing)
    x0, y0, x1, y1 = (float(v) for v in shape.bbox)
    width, height = max(0.0, x1 - x0), max(0.0, y1 - y0)
    expected = max(0.0, float(density)) * width * height / AREA_UNIT
    total = int(math.floor(expected + float(rng.random())))
    empty = np.empty((0, 2))
    if total <= 0 or width <= 0 or height <= 0:
        return Sample(empty, empty, 0, 0)
    if total > MAX_FIELD_PROBE:
        raise AreaTooLarge(f"The shape's box holds {total:,} candidates at this density; lower the density "
                           "or draw a smaller shape")

    def box(uv):
        return np.column_stack((x0 + uv[:, 0] * width, y0 + uv[:, 1] * height))

    def judge(points):
        return shape.contains(points) & np.asarray(accept(points), dtype=bool)
    probe = box(rng.random((total, 2)))
    eligible = int(np.count_nonzero(judge(probe)))
    present = index.count_in(shape)
    needed = eligible - present
    if needed <= 0:
        return Sample(empty, empty, eligible, present)
    objects = needed * max(1, int(per_point))
    object_limit: int = MAX_FIELD_OBJECTS if max_objects is None else max_objects
    if objects > object_limit:
        raise AreaTooLarge(f"This fill would place {objects:,} objects ({object_limit:,} at most); lower "
                           "the density or the shape")
    draws = rng.random((needed * ATTEMPTS_PER_POINT, 4))
    points, kept = [], []
    start, chunk = 0, max(16, 2 * needed)
    while start < len(draws) and len(points) < needed:
        block = draws[start:start + chunk]
        candidates = box(block[:, :2])
        for i in np.flatnonzero(judge(candidates)):
            x, y = float(candidates[i, 0]), float(candidates[i, 1])
            pick = block[i, 2:]
            if claim is None:
                if index.near(x, y):
                    continue
                placed = [(x, y)]
            else:
                placed = claim(x, y, pick)
                if not placed:
                    continue
            for px, py in placed:
                index.add(px, py)
            points.append((x, y))
            kept.append(pick)
            if len(points) == needed:
                break
        start += chunk
        chunk *= 2
    return Sample(points, kept, eligible, present)


def _members(objects, palette_names):
    crcs = {name_crc(name) for name in palette_names}
    return [obj for obj in objects if obj.type_crc in crcs]


def erase_ids(objects, palette_names, centre, radius) -> list[int]:
    """The ids of palette-member objects within ``radius`` of ``centre`` (x, y),
    in roster order; nothing else."""
    cx, cy = float(centre[0]), float(centre[1])
    return [obj.objectid for obj in _members(objects, palette_names)
            if math.hypot(obj.position[0] - cx, obj.position[1] - cy) <= radius]


def reapply_ids(objects, palette_names, ground, filters, spacing, *, among=None, footprint=None) -> list[int]:
    """The ids of palette-member objects that now break the filters or the
    spacing, oldest first: members are judged in objectid order, so of two
    too close the older (lower objectid) stays. Only ids in ``among`` (the
    selection; None for every member) are removed; the others stay and still
    space and occupy for the rest. ``ground`` holds the cells other objects
    occupy (it is not changed); a kept member's footprint
    (``footprint(type_crc) -> dims``) occupies cells for later ones."""
    if not isinstance(ground, Ground):
        ground = Ground.of(ground)
    ground = ground.copy()
    among = None if among is None else set(among)
    index = SpacingIndex((), spacing)
    removed = []
    for obj in sorted(_members(objects, palette_names), key=lambda o: o.objectid):
        x, y = float(obj.position[0]), float(obj.position[1])
        ok = bool(accept_mask([(x, y)], ground, filters)[0]) and not index.near(x, y)
        if not ok and (among is None or obj.objectid in among):
            removed.append(obj.objectid)
            continue
        index.add(x, y)
        dims = footprint(obj.type_crc) if footprint is not None else None
        if dims:
            ground.occupy(footprint_cells(x, y, float(obj.rotation[2]), *dims))
    return removed


def fill_area(
    rng: Generator, shape: Ring | PolygonShape | ClippedPolygon, density: float, spacing: float,
    existing: SpacingIndex, ground: Ground, filters: Filters, *,
    claim: Callable[[float, float, np.ndarray], list[tuple[float, float]] | None] | None = None,
    per_point: int = 1,
    max_objects: int | None = None,
) -> Sample:
    """Fill retained map inputs with the same filtering and sampling in the editor and agent."""
    def accept(points: np.ndarray) -> np.ndarray:
        return accept_mask(points, ground, filters)

    return area_points(rng, shape, density, spacing, existing, accept,
                       claim=claim, per_point=per_point, max_objects=max_objects)





@dataclass(frozen=True)
class ClippedPolygon:
    polygon: PolygonShape
    bounds: tuple[float, float, float, float]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        left, bottom, right, top = self.polygon.bbox
        xmin, ymin, xmax, ymax = self.bounds
        return max(left, xmin), max(bottom, ymin), min(right, xmax), min(top, ymax)

    def contains(self, points: np.ndarray) -> np.ndarray:
        xy: np.ndarray = np.asarray(points).reshape(-1, 2)
        left, bottom, right, top = self.bounds
        return (self.polygon.contains(xy) & (xy[:, 0] >= left) & (xy[:, 0] <= right)
                & (xy[:, 1] >= bottom) & (xy[:, 1] <= top))


    @property
    def area_world_squared(self) -> float:
        vertices: list[tuple[float, float]] = list(self.polygon.points)
        # Clip against a rectangle so concave polygon budgets exclude the scenery rim.
        for axis, boundary, keep_above in ((0, self.bounds[0], True), (1, self.bounds[1], True),
                                           (0, self.bounds[2], False), (1, self.bounds[3], False)):
            clipped: list[tuple[float, float]] = []
            for previous, current in zip(vertices[-1:] + vertices[:-1], vertices):
                previous_inside: bool = previous[axis] >= boundary if keep_above else previous[axis] <= boundary
                current_inside: bool = current[axis] >= boundary if keep_above else current[axis] <= boundary
                if previous_inside != current_inside:
                    fraction: float = (boundary - previous[axis]) / (current[axis] - previous[axis])
                    clipped.append(tuple(previous[index] + fraction * (current[index] - previous[index]) for index in range(2)))
                if current_inside:
                    clipped.append(current)
            vertices = clipped
        return abs(sum(previous[0] * current[1] - current[0] * previous[1]
                       for previous, current in zip(vertices[-1:] + vertices[:-1], vertices))) * HALF_RATIO


def calculate_cluster_defaults(area_world_squared: float, density_per_hectare: float) -> tuple[int, float]:
    count: int = max(1, math.ceil(area_world_squared * density_per_hectare / AREA_UNIT / CLUSTER_OBJECTS_PER_CENTRE))
    radius_world: float = math.sqrt(area_world_squared * CLUSTER_COVERAGE_RATIO / (math.pi * count))
    return count, radius_world


def sample_cluster_centres(rng: Generator, shape: PolygonShape | ClippedPolygon, count: int,
                           accept: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """count centres inside shape, and where accept passes them when given (stands kept to forest ground)."""
    left, bottom, right, top = shape.bbox
    candidates: np.ndarray = rng.uniform((left, bottom), (max(left, right), max(bottom, top)),
                                         (max(1, count) * ATTEMPTS_PER_POINT, 2))
    is_kept: np.ndarray = shape.contains(candidates)
    if accept is not None:
        is_kept &= accept(candidates)
    centres: np.ndarray = candidates[is_kept][:count]
    if len(centres) != count:
        raise ValueError("The clipped polygon is too narrow or empty for cluster centres")
    return centres


def sample_and_claim_clustered_points(
    rng: Generator, shape: PolygonShape | ClippedPolygon, density: float,
    existing: SpacingIndex, accept: Callable[[np.ndarray], np.ndarray],
    centres: np.ndarray, radius_world: float, falloff: float,
    *, inner_radius_ratio: float = 0.0, present_count: int | None = None,
    max_per_centre: int | None = None,
    max_objects: int | None = None,
) -> Sample:
    """Keep the eligible area budget and claim accepted points in the spacing index.

    Beta(2, falloff + 1) gives radial area density proportional to
    (1 - radius / cluster_radius)**falloff, rather than a uniform disc.
    """
    left, bottom, right, top = shape.bbox
    expected: float = max(0., right - left) * max(0., top - bottom) * density / AREA_UNIT
    if expected > MAX_FIELD_PROBE:
        raise AreaTooLarge("The clustered field exceeds the probe budget; lower density or area")
    total: int = int(math.floor(expected + float(rng.random())))
    probe: np.ndarray = rng.uniform((left, bottom), (max(left, right), max(bottom, top)), (total, 2))
    eligible: int = int(np.count_nonzero(shape.contains(probe) & accept(probe)))
    present: int = existing.count_in(shape) if present_count is None else present_count
    needed: int = max(0, eligible - present)
    object_limit: int = MAX_FIELD_OBJECTS if max_objects is None else max_objects
    if needed > object_limit:
        raise AreaTooLarge("The clustered fill exceeds the object budget; lower density or area")
    attempts: int = needed * ATTEMPTS_PER_POINT
    centre_ids: np.ndarray = rng.integers(len(centres), size=attempts)
    angles: np.ndarray = rng.uniform(0., math.tau, attempts)
    radial: np.ndarray = rng.beta(RADIAL_AREA_DIMENSIONS, falloff + 1., attempts)
    radial = radius_world * (inner_radius_ratio + (1. - inner_radius_ratio) * radial)
    candidates: np.ndarray = centres[centre_ids] + np.column_stack((np.cos(angles), np.sin(angles))) * radial[:, None]
    picks: np.ndarray = rng.random((attempts, 2))
    points: list[tuple[float, float]] = []
    kept: list[np.ndarray] = []
    centre_counts: np.ndarray = np.zeros(len(centres), dtype=int)
    for index in np.flatnonzero(shape.contains(candidates) & accept(candidates)):
        centre_index: int = int(centre_ids[index])
        if max_per_centre is not None and centre_counts[centre_index] >= max_per_centre:
            continue
        x, y = (float(value) for value in candidates[index])
        if existing.near(x, y):
            continue
        existing.add(x, y)
        points.append((x, y))
        kept.append(picks[index])
        centre_counts[centre_index] += 1
        if len(points) == needed:
            break
    return Sample(points, kept, eligible, present)


def sample_and_claim_belt_points(
    rng: Generator, curve: np.ndarray, width_world: float, density_per_hectare: float,
    gaps: tuple[tuple[float, float], ...], existing: SpacingIndex,
    accept: Callable[[np.ndarray], np.ndarray],
) -> Sample:
    """Sample a tapered, clumped polyline strip and claim points in the spacing index.

    Gaps are inclusive intervals in normalized arc length; budget follows the
    remaining strip area so removing a gap never crowds its neighbours.
    """
    segments: np.ndarray = np.diff(curve, axis=0)
    lengths: np.ndarray = np.linalg.norm(segments, axis=1)
    if not len(lengths) or np.any(lengths <= 0):
        raise ValueError("A belt needs at least two distinct consecutive curve points")
    arc: np.ndarray = np.concatenate(([0.], np.cumsum(lengths)))
    total_world: float = float(arc[-1])
    target: int = int(math.floor(total_world * width_world * density_per_hectare / AREA_UNIT + float(rng.random())))
    if target > MAX_FIELD_OBJECTS:
        raise AreaTooLarge("The belt exceeds the object budget; lower density or length")
    attempts: int = target * ATTEMPTS_PER_POINT
    along: np.ndarray = rng.random(attempts)
    allowed: np.ndarray = np.ones(attempts, dtype=bool)
    for start, end in gaps:
        allowed &= (along < start) | (along > end)
    indices: np.ndarray = np.minimum(np.searchsorted(arc, along * total_world, side="right") - 1, len(lengths) - 1)
    tangents: np.ndarray = segments[indices] / lengths[indices, None]
    normals: np.ndarray = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    across: np.ndarray = rng.normal(0., width_world * BELT_ACROSS_SIGMA_RATIO, attempts)
    candidates: np.ndarray = curve[indices] + tangents * (along * total_world - arc[indices])[:, None] + normals * across[:, None]
    # Budget from the uniformly sampled strip, before density tapering, so clipping
    # and overlapping gaps remove objects instead of crowding the remaining belt.
    budget_across: np.ndarray = rng.uniform(-width_world * HALF_RATIO, width_world * HALF_RATIO, attempts)
    budget_points: np.ndarray = curve[indices] + tangents * (along * total_world - arc[indices])[:, None] + normals * budget_across[:, None]
    needed: int = int(round(target * float(np.mean(allowed & accept(budget_points))))) if attempts else 0
    phase: float = float(rng.uniform(0., math.tau))
    modulation: np.ndarray = BELT_CLUMP_FLOOR_RATIO + (1. - BELT_CLUMP_FLOOR_RATIO) * (
        HALF_RATIO + HALF_RATIO * np.sin(along * total_world / (width_world * BELT_CLUMP_WAVELENGTH_WIDTHS) * math.tau + phase)) ** BELT_CLUMP_SHARPNESS_EXPONENT
    allowed &= np.abs(across) <= width_world * HALF_RATIO
    allowed &= rng.random(attempts) <= modulation
    allowed &= accept(candidates)
    picks: np.ndarray = rng.random((attempts, 2))
    points: list[tuple[float, float]] = []
    kept: list[np.ndarray] = []
    if needed == 0:
        return Sample(points, kept, 0, 0)
    for index in np.flatnonzero(allowed):
        x, y = (float(value) for value in candidates[index])
        if existing.near(x, y):
            continue
        existing.add(x, y)
        points.append((x, y))
        kept.append(picks[index])
        if len(points) == needed:
            break
    return Sample(points, kept, needed, 0)
