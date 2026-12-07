"""Team build pads (TEAM_NN_BUILDPADS_POSITION) learned from the planet's skirmish map and planned round a base.

Owns the learned pad count and distances and the choice of pad positions; it neither reads reference maps inside an
undo step nor places objects (build_base_site in tools_sites reads the profile in its prepare hook and places them).
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tededit import gameplay, shaping, slope_rule
from tededit.agent.authoring import district, sites
from tededit.document import MapDocument
from tededit.agent.authoring.sites import Point
from tededit.templates import TemplateProvider

from . import reference

# Shipped Endor and Tatooine keep every pad on flat ground (at most 5.5 degrees) coded Clear.
MAX_BUILD_PAD_SLOPE_DEGREES = 8.0
# Pads keep this far from any team structure footprint and from the playable edge.
BUILD_PAD_STRUCTURE_CLEARANCE_WORLD = 40.0
BUILD_PAD_EDGE_INSET_WORLD = 40.0
# Trying one terrain cell per step samples the same grid that supplies passability and slope.
PAD_SEARCH_STEP_WORLD = shaping.CELL
# A pad (39.73 world units square) keeps this far from every object's pivot, so it never stands on dressing that has
# no occupancy footprint of its own.
BUILD_PAD_OBJECT_CLEARANCE_WORLD = 40.0
# Shipped pads stand 230-280 apart from their nearest neighbour (median per team); planned pads keep at least this
# share of the reference's median apart, so a pad that does not fit at one bearing tries the next.
BUILD_PAD_SPACING_SHARE_RATIO = 0.5
# Bearings are tried outward from the one facing the playable centre (shipped pads fan toward the other bases) in
# steps of this many degrees each side.
BUILD_PAD_BEARING_STEP_DEGREES = 10.0
HALF_TURN_DEGREES = 180.0
# A team's pad spacing is measured only when it holds at least this many pads.
MIN_PADS_TO_MEASURE_SPACING = 2


@dataclass(frozen=True)
class BuildPadProfile:
    """How many build pads a reference team holds and how far from its base marker."""

    source: str
    # One distance per pad of a team, nearest first: evenly spaced quantiles of every team's pad distances.
    distances_world: tuple[float, ...]
    min_spacing_world: float


@dataclass(frozen=True)
class PadPlan:
    positions: tuple[sites.Point, ...]
    unplaced_count: int


def find_build_pad_name(team: int) -> str:
    return f"TEAM_{team:02d}_{sites.BUILD_PAD_NAME_SUFFIX}"


def _read_team_markers(document: MapDocument, provider: TemplateProvider) -> dict[int, sites.Point]:
    return {row.team: (float(row.position[0]), float(row.position[1]))
            for row in gameplay.marker_report(document, provider).rows
            if row.kind is gameplay.Kind.START and row.team is not None}


def read_team_pad_positions(document: MapDocument, provider: TemplateProvider, team: int) -> list[sites.Point]:
    name: str = find_build_pad_name(team)
    return [(float(placed.position[0]), float(placed.position[1])) for placed in document.objects
            if provider.type_name(placed).upper() == name]


def measure_build_pad_profile(source: str, document: MapDocument, provider: TemplateProvider) -> BuildPadProfile | None:
    """The reference's pads per team (median count over its teams) and their distances from the team's base marker;
    None when no team holds two or more pads to space."""
    team_counts: list[int] = []
    distances_world: list[float] = []
    nearest_spacings_world: list[float] = []
    for team, marker in _read_team_markers(document, provider).items():
        pads: np.ndarray = np.asarray(read_team_pad_positions(document, provider, team)).reshape(-1, 2)
        if len(pads) < MIN_PADS_TO_MEASURE_SPACING:
            continue
        team_counts.append(len(pads))
        distances_world.extend(float(distance) for distance in np.linalg.norm(pads - marker, axis=1))
        between_world: np.ndarray = np.linalg.norm(pads[:, None] - pads[None], axis=2)
        np.fill_diagonal(between_world, np.inf)
        nearest_spacings_world.append(float(np.median(between_world.min(axis=1))))
    if not team_counts:
        return None
    count: int = round(statistics.median(team_counts))
    # Each pad takes the midpoint quantile of its share of the pooled distances.
    quantiles: np.ndarray = (np.arange(count) + district.HALF_RATIO) / count
    return BuildPadProfile(source, tuple(float(distance) for distance in np.quantile(distances_world, quantiles)),
                           statistics.median(nearest_spacings_world) * BUILD_PAD_SPACING_SHARE_RATIO)


def list_unmet_distances_world(distances_world: tuple[float, ...], marker: sites.Point,
                      existing: list[sites.Point]) -> list[float]:
    """The learned distances left once each pad the team already holds takes the one nearest its own distance."""
    remaining: list[float] = list(distances_world)
    for pad in existing:
        if not remaining:
            break
        held_world: float = math.dist(marker, pad)
        remaining.remove(min(remaining, key=lambda distance_world: abs(distance_world - held_world)))
    return remaining


def _list_bearings_degrees(inward_degrees: float) -> list[float]:
    """inward_degrees first, then alternately each side of it in BUILD_PAD_BEARING_STEP_DEGREES steps."""
    steps: int = round(HALF_TURN_DEGREES / BUILD_PAD_BEARING_STEP_DEGREES)
    bearings: list[float] = [inward_degrees]
    for step in range(1, steps + 1):
        bearings.extend(((inward_degrees + step * BUILD_PAD_BEARING_STEP_DEGREES) % sites.FULL_TURN_DEGREES,
                         (inward_degrees - step * BUILD_PAD_BEARING_STEP_DEGREES) % sites.FULL_TURN_DEGREES))
    return bearings


class PadGround:
    """Where a pad or marker can stand: coded Clear, above water, at most MAX_BUILD_PAD_SLOPE_DEGREES, inside the
    inset playable bounds and BUILD_PAD_STRUCTURE_CLEARANCE_WORLD from structures; a skirmish pad also stands nearer
    its own team's marker than any other."""

    def __init__(self, document: MapDocument, markers: dict[int, Point],
                 structures: tuple[district.Polygon, ...], structure_points: Sequence[Point]) -> None:
        self.markers: dict[int, Point] = markers
        self.structures: tuple[district.Polygon, ...] = structures
        self._structure_points: tuple[Point, ...] = tuple(structure_points)
        self._read_terrain(document)

    @classmethod
    def for_team_bases(cls, document: MapDocument, provider: TemplateProvider) -> PadGround:
        """Skirmish ground: every team's base marker and its placed structures' real footprints."""
        markers: dict[int, Point] = _read_team_markers(document, provider)
        structures: tuple[district.Polygon, ...] = tuple(
            footprint for team, marker in markers.items()
            for footprint in sites.find_placed_base_footprints(document, provider, marker, team, include_pads=False))
        return cls(document, markers, structures, ())

    @classmethod
    def for_points(cls, document: MapDocument, structure_points: Sequence[Point]) -> PadGround:
        """Terrain-only ground with the caller's structure positions as keep-outs and no team territory."""
        return cls(document, {}, (), structure_points)

    def _read_terrain(self, document: MapDocument) -> None:
        bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
        xmin, xmax, ymin, ymax = document.placement_bounds()
        if bounds is not None:
            (xmin, ymin), (xmax, ymax) = bounds
        self.bounds: tuple[float, float, float, float] = (xmin + BUILD_PAD_EDGE_INSET_WORLD, ymin + BUILD_PAD_EDGE_INSET_WORLD,
                                                          xmax - BUILD_PAD_EDGE_INSET_WORLD, ymax - BUILD_PAD_EDGE_INSET_WORLD)
        self.slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
        self.heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
        self.passability: np.ndarray | None = None if document.passability is None else np.asarray(document.passability)
        self.water_level_world: float | None = reference.read_water_level_world(document)

    def is_inside_bounds(self, point: sites.Point) -> bool:
        xmin, ymin, xmax, ymax = self.bounds
        return xmin <= point[0] <= xmax and ymin <= point[1] <= ymax

    def _can_stand_on_terrain(self, point: Point) -> bool:
        if not self.is_inside_bounds(point):
            return False
        row: int = round(point[1] / shaping.CELL)
        column: int = round(point[0] / shaping.CELL)
        is_clear: bool = self.passability is None or int(self.passability[row, column]) == slope_rule.CLEAR
        is_dry: bool = self.water_level_world is None or self.heights_world[row, column] >= self.water_level_world
        is_flat: bool = float(self.slopes_degrees[row, column]) <= MAX_BUILD_PAD_SLOPE_DEGREES
        return is_clear and is_dry and is_flat

    def can_stand(self, team: int, point: sites.Point) -> bool:
        if not self._can_stand_on_terrain(point):
            return False
        own_distance_world: float = math.dist(point, self.markers[team])
        if any(math.dist(point, marker) < own_distance_world for marker in self.markers.values()):
            return False
        # Skirmish measures clearance from actual footprints. A bare team marker has no footprint.
        return self._clears_structure_footprints(point)

    def _clears_structure_footprints(self, point: Point) -> bool:
        return not self.structures or (sites.structure_distance_world(point, self.structures)
                                       >= BUILD_PAD_STRUCTURE_CLEARANCE_WORLD)

    def can_stand_clear_of_structures(self, point: Point) -> bool:
        """The terrain rule plus clearance from both the structure points and the structure footprints."""
        clears_structure_points: bool = all(math.dist(point, structure) >= BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
                                            for structure in self._structure_points)
        return (self._can_stand_on_terrain(point) and clears_structure_points
                and self._clears_structure_footprints(point))


def find_standing_spot(ground: PadGround, target: Point, taken: Sequence[Point], min_spacing_world: float,
                       search_radius_world: float) -> Point | None:
    """Search outward from the target in distance order, breaking ties by angle from the positive x axis."""
    search_radius_cells: float = search_radius_world / PAD_SEARCH_STEP_WORLD
    max_offset: int = math.floor(search_radius_cells)
    offsets: list[tuple[int, int]] = [
        (column, row) for row in range(-max_offset, max_offset + 1)
        for column in range(-max_offset, max_offset + 1) if column ** 2 + row ** 2 <= search_radius_cells ** 2
    ]
    offsets.sort(key=lambda offset: (offset[0] ** 2 + offset[1] ** 2, math.atan2(offset[1], offset[0])))
    for column, row in offsets:
        candidate: Point = (target[0] + column * PAD_SEARCH_STEP_WORLD, target[1] + row * PAD_SEARCH_STEP_WORLD)
        is_spaced: bool = all(math.dist(candidate, point) >= min_spacing_world for point in taken)
        if is_spaced and ground.can_stand_clear_of_structures(candidate):
            return candidate
    return None


def plan_build_pads(profile: BuildPadProfile, ground: PadGround, team: int, existing: list[sites.Point],
                    keep_outs: tuple[sites.KeepOut, ...]) -> PadPlan:
    """One pad per learned distance the team lacks, nearest first, at the first bearing from the playable centre's
    where the pad can stand, clears every keep-out and keeps min_spacing_world from the other pads."""
    marker: sites.Point = ground.markers[team]
    xmin, ymin, xmax, ymax = ground.bounds
    inward_degrees: float = sites.bearing_degrees(marker, ((xmin + xmax) * district.HALF_RATIO,
                                                           (ymin + ymax) * district.HALF_RATIO))
    targets_world: list[float] = list_unmet_distances_world(profile.distances_world, marker, existing)
    taken: list[sites.Point] = list(existing)
    planned: list[sites.Point] = []
    for distance_world in targets_world:
        for bearing in _list_bearings_degrees(inward_degrees):
            candidate: sites.Point = sites.point_at(marker, bearing, distance_world)
            is_spaced: bool = all(math.dist(candidate, pad) >= profile.min_spacing_world for pad in taken)
            is_kept_clear: bool = all(math.dist(candidate, keep_out.centre) >= keep_out.radius_world
                                      for keep_out in keep_outs)
            if is_spaced and is_kept_clear and ground.can_stand(team, candidate):
                taken.append(candidate)
                planned.append(candidate)
                break
    return PadPlan(tuple(planned), len(targets_world) - len(planned))
