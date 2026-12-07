"""Team support structures (power generators, research facilities, base shields and turbolaser positions) learned
from the planet's skirmish map and planned round a base: every shipped land skirmish base holds at least two of them
(median three), and an earlier run held none.

Owns each reference team's support types and their distances from its marker, and the choice of their sites: on
ground that needs no grading, else (list_gradeable_sites) on ground a pad levelled to its median would flatten. It
neither reads reference maps inside an undo step, grades nor places objects: build_base_site in tools_sites reads the
profile in its prepare hook, grades and places what this plans, after its plate, dressing and pads, so those are
planned exactly as they were without supports.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from tededit import gameplay, shaping, slope_rule
from tededit.agent.authoring import district, sites
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

from . import base_layout, playability, reference

# Each support type's reach round its centre: the model half-diagonals of structure_fronts.json (radius_world). The
# base shields' entries there read the shield's bubble (1047 and 523), not its generator, so the generators take
# structure_facing's default structure radius.
SUPPORT_STRUCTURE_RADII_WORLD: dict[str, float] = {
    "POWER_GENERATOR": 116.9, "RESEARCH_FACILITY": 147.1, "TURBOLASER_STRUCTURE_POSITION": 60.9,
    "BASE SHIELD": 60.0, "BASE_SHIELD_SMALL": 60.0,
}
# A support stands where the ground under it needs no grading: within the district's unlined pad cap of relief (more
# shows as a step under a structure) and on Clear, dry vertices.
MAX_SUPPORT_SITE_RELIEF_WORLD = 30.0
# Supports keep this far from every team structure's footprint, every other support and the playable edge (room for a
# vehicle, as base_layout's STRUCTURE_SPACING_WORLD), and this far from every object's pivot and gameplay marker.
SUPPORT_SPACING_WORLD = 40.0
SUPPORT_OBJECT_CLEARANCE_WORLD = 40.0
# A support that does not fit at its reference distance tries others up to this share nearer or farther (never less
# than the minimum: shipped Hoth's base shield stands 132 from its marker, where a share alone searched only the
# plate), in SUPPORT_DISTANCE_STEP_WORLD steps, nearest first; on each, bearings outward from the one facing the
# playable centre in SUPPORT_BEARING_STEP_DEGREES steps each side.
SUPPORT_DISTANCE_SEARCH_RATIO = 0.25
MIN_SUPPORT_DISTANCE_SEARCH_WORLD = 200.0
SUPPORT_DISTANCE_STEP_WORLD = 2 * shaping.CELL
SUPPORT_BEARING_STEP_DEGREES = 10.0
HALF_TURN_DEGREES = 180.0
# A support with no flat site may take one levelled to its median like an outbuilding pad, on dry Clear or Steep
# ground off the relief backing within the pad's relief cap; an earlier Hoth test Team_01's research facility (a 294-wide disc)
# found no flat one in its yard.
MAX_GRADED_SUPPORT_SITE_RELIEF_WORLD = base_layout.MAX_OUTBUILDING_SITE_RELIEF_WORLD


@dataclass(frozen=True)
class SupportProfile:
    """Each reference team's support structures as (type suffix, distance from its marker), in team order."""

    source: str
    teams: tuple[tuple[tuple[str, float], ...], ...]

    def read_team(self, team: int) -> tuple[tuple[str, float], ...]:
        """The supports of the reference team in the same place in team order (team 0 takes the reference's first)."""
        return self.teams[team % len(self.teams)]


@dataclass(frozen=True)
class PlannedSupport:
    type_suffix: str
    position: sites.Point
    reference_distance_world: float


@dataclass(frozen=True)
class SupportPlan:
    planned: tuple[PlannedSupport, ...]
    # The reference's supports no flat, free site held, as (type suffix, reference distance).
    unplaced: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class SupportGround:
    """What a support site is judged on, read once per base after the plate, dressing and pads stand."""

    marker: sites.Point
    other_markers: tuple[sites.Point, ...]
    heights_world: np.ndarray
    passability: np.ndarray
    water_level_world: float | None
    bounds: tuple[float, float, float, float]
    structure_footprints: tuple[district.Polygon, ...]
    object_positions: tuple[sites.Point, ...]
    exits_degrees: tuple[float, ...]
    exit_width_world: float
    approach_crossable: np.ndarray
    # Relief backing cells (base_layout.read_backing_cells): a graded site never cuts into them.
    backing: np.ndarray


def measure_support_profile(source: str, document: MapDocument, provider: TemplateProvider) -> SupportProfile | None:
    """Every reference team's supports (SUPPORT_STRUCTURE_RADII_WORLD's types) and distances, nearest first; None
    without Team markers."""
    teams: list[tuple[tuple[str, float], ...]] = []
    for row in sorted((row for row in gameplay.marker_report(document, provider).rows
                       if row.kind is gameplay.Kind.START and row.team is not None), key=lambda row: row.team):
        prefix: str = f"TEAM_{row.team:02d}_"
        marker: sites.Point = (float(row.position[0]), float(row.position[1]))
        supports: list[tuple[str, float]] = []
        for placed in document.objects:
            suffix: str = provider.type_name(placed).upper().removeprefix(prefix)
            if provider.type_name(placed).upper().startswith(prefix) and suffix in SUPPORT_STRUCTURE_RADII_WORLD:
                supports.append((suffix, math.dist(marker, (float(placed.position[0]), float(placed.position[1])))))
        teams.append(tuple(sorted(supports, key=lambda support: support[1])))
    return SupportProfile(source, tuple(teams)) if teams else None


def read_team_supports(document: MapDocument, provider: TemplateProvider, team: int) -> list[tuple[str, sites.Point]]:
    prefix: str = f"TEAM_{team:02d}_"
    held: list[tuple[str, sites.Point]] = []
    for placed in document.objects:
        name: str = provider.type_name(placed).upper()
        if name.startswith(prefix) and name.removeprefix(prefix) in SUPPORT_STRUCTURE_RADII_WORLD:
            held.append((name.removeprefix(prefix), (float(placed.position[0]), float(placed.position[1]))))
    return held


def list_missing_supports(wanted: tuple[tuple[str, float], ...],
                          held: list[tuple[str, sites.Point]], marker: sites.Point) -> list[tuple[str, float]]:
    """The wanted supports left once each held one takes the wanted entry of its type nearest its own distance, so a
    rebuild places only what the team lacks."""
    remaining: list[tuple[str, float]] = list(wanted)
    for suffix, position in held:
        same_type: list[tuple[str, float]] = [entry for entry in remaining if entry[0] == suffix]
        if same_type:
            held_world: float = math.dist(marker, position)
            remaining.remove(min(same_type, key=lambda entry: abs(entry[1] - held_world)))
    return remaining


def read_support_ground(document: MapDocument, provider: TemplateProvider, team: int,
                        exits_degrees: tuple[float, ...], exit_width_world: float,
                        approach_crossable: np.ndarray) -> SupportGround:
    markers: dict[int, sites.Point] = {row.team: (float(row.position[0]), float(row.position[1]))
                                       for row in gameplay.marker_report(document, provider).rows
                                       if row.kind is gameplay.Kind.START and row.team is not None}
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    xmin, xmax, ymin, ymax = document.placement_bounds()
    if bounds is not None:
        (xmin, ymin), (xmax, ymax) = bounds
    footprints: tuple[district.Polygon, ...] = tuple(
        footprint for other_team, marker in markers.items()
        for footprint in sites.find_placed_base_footprints(document, provider, marker, other_team, include_pads=False))
    assert document.passability is not None, "build_base_site measures approaches on readable passability"
    return SupportGround(markers[team], tuple(marker for other_team, marker in markers.items() if other_team != team),
                         document.heights.astype(np.float64) * document.height_scale,
                         np.asarray(document.passability), reference.read_water_level_world(document),
                         (xmin, ymin, xmax, ymax), footprints,
                         tuple((float(placed.position[0]), float(placed.position[1])) for placed in document.objects),
                         exits_degrees, exit_width_world, approach_crossable, base_layout.read_backing_cells(document))


def _list_candidates(ground: SupportGround, distance_world: float) -> Iterator[sites.Point]:
    """Distances nearest the reference's first, each on bearings outward from the one facing the playable centre."""
    xmin, ymin, xmax, ymax = ground.bounds
    inward_degrees: float = sites.bearing_degrees(ground.marker, ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0))
    reach_world: float = max(distance_world * SUPPORT_DISTANCE_SEARCH_RATIO, MIN_SUPPORT_DISTANCE_SEARCH_WORLD)
    step_count: int = math.floor(reach_world / SUPPORT_DISTANCE_STEP_WORLD)
    offsets_world: list[float] = sorted((step * SUPPORT_DISTANCE_STEP_WORLD for step in range(-step_count, step_count + 1)),
                                        key=abs)
    bearing_steps: int = round(HALF_TURN_DEGREES / SUPPORT_BEARING_STEP_DEGREES)
    for offset_world in offsets_world:
        yield sites.point_at(ground.marker, inward_degrees, distance_world + offset_world)
        for step in range(1, bearing_steps + 1):
            for side in (1, -1):
                bearing: float = (inward_degrees + side * step * SUPPORT_BEARING_STEP_DEGREES) % sites.FULL_TURN_DEGREES
                yield sites.point_at(ground.marker, bearing, distance_world + offset_world)


def _is_clear_of_others(centre: sites.Point, radius_world: float, ground: SupportGround,
                        taken: list[PlannedSupport]) -> bool:
    """Off the other teams' side, inside the bounds, clear of structures, supports, objects and exit corridors."""
    own_world: float = math.dist(centre, ground.marker)
    if any(math.dist(centre, other) <= own_world for other in ground.other_markers):
        return False
    xmin, ymin, xmax, ymax = ground.bounds
    inset_world: float = radius_world + SUPPORT_SPACING_WORLD
    if not (xmin + inset_world <= centre[0] <= xmax - inset_world and ymin + inset_world <= centre[1] <= ymax - inset_world):
        return False
    if ground.structure_footprints and sites.structure_distance_world(
            centre, ground.structure_footprints) < radius_world + SUPPORT_SPACING_WORLD:
        return False
    if any(math.dist(centre, other.position) < radius_world + SUPPORT_STRUCTURE_RADII_WORLD[other.type_suffix]
           + SUPPORT_SPACING_WORLD for other in taken):
        return False
    if any(math.dist(centre, position) < radius_world + SUPPORT_OBJECT_CLEARANCE_WORLD
           for position in ground.object_positions):
        return False
    corridor_world: float = ground.exit_width_world / 2.0 + radius_world + SUPPORT_SPACING_WORLD
    return all(district.distance(centre, ground.marker, sites.point_at(ground.marker, bearing, own_world * 2.0))
               >= corridor_world for bearing in ground.exits_degrees)


def _measure_disc(centre: sites.Point, radius_world: float, shape: tuple[int, ...]) -> np.ndarray:
    """The vertices within radius_world of centre, read over its bounding box only (a candidate search reads many)."""
    disc: np.ndarray = np.zeros(shape, dtype=bool)
    reach_cells: int = math.ceil(radius_world / shaping.CELL)
    row_cell: int = round(centre[1] / shaping.CELL)
    column_cell: int = round(centre[0] / shaping.CELL)
    rows: slice = slice(max(row_cell - reach_cells, 0), min(row_cell + reach_cells + 1, shape[0]))
    columns: slice = slice(max(column_cell - reach_cells, 0), min(column_cell + reach_cells + 1, shape[1]))
    window_rows: np.ndarray
    window_columns: np.ndarray
    window_rows, window_columns = np.mgrid[rows, columns]
    disc[rows, columns] = np.hypot(window_columns * shaping.CELL - centre[0],
                                   window_rows * shaping.CELL - centre[1]) <= radius_world
    return disc


def _is_flat_clear_ground(disc: np.ndarray, ground: SupportGround) -> bool:
    is_clear: bool = bool((ground.passability[disc] == slope_rule.CLEAR).all())
    is_dry: bool = ground.water_level_world is None or bool((ground.heights_world[disc] >= ground.water_level_world).all())
    return is_clear and is_dry and float(np.ptp(ground.heights_world[disc])) <= MAX_SUPPORT_SITE_RELIEF_WORLD


def _is_gradeable_ground(disc: np.ndarray, ground: SupportGround) -> bool:
    """Ground a pad levelled to its median flattens: dry, Clear or Steep (grading resets those codes), off the relief
    backing and within MAX_GRADED_SUPPORT_SITE_RELIEF_WORLD."""
    codes: np.ndarray = ground.passability[disc]
    is_slope_ground: bool = bool(((codes == slope_rule.CLEAR) | (codes == slope_rule.STEEP)).all())
    is_dry: bool = ground.water_level_world is None or bool((ground.heights_world[disc] >= ground.water_level_world).all())
    is_off_backing: bool = not ground.backing[disc].any()
    is_low_relief: bool = float(np.ptp(ground.heights_world[disc])) <= MAX_GRADED_SUPPORT_SITE_RELIEF_WORLD
    return is_slope_ground and is_dry and is_off_backing and is_low_relief


def list_gradeable_sites(suffix: str, distance_world: float, ground: SupportGround,
                         taken: list[PlannedSupport]) -> Iterator[sites.Point]:
    """For a support plan_supports left unplaced, the candidates (_list_candidates) clear of everything whose ground a
    levelled pad flattens (_is_gradeable_ground), in search order; the caller grades, checks the approaches on the
    graded ground and places."""
    radius_world: float = SUPPORT_STRUCTURE_RADII_WORLD[suffix]
    for centre in _list_candidates(ground, distance_world):
        if not _is_clear_of_others(centre, radius_world, ground, taken):
            continue
        if _is_gradeable_ground(_measure_disc(centre, radius_world, ground.heights_world.shape), ground):
            yield centre


def _keeps_approaches(disc: np.ndarray, ground: SupportGround, before: playability.BaseApproach) -> bool:
    """A support never changes how many approaches the base has."""
    after: playability.BaseApproach = playability.measure_base_approach(ground.approach_crossable & ~disc, team=0,
                                                                        base_world=ground.marker)
    return after.approach_count == before.approach_count


def plan_supports(wanted: list[tuple[str, float]], ground: SupportGround) -> SupportPlan:
    """Each wanted support, largest first, at the first candidate (_list_candidates) that is clear of everything
    (_is_clear_of_others), on flat Clear dry ground and keeping the base's approach count."""
    before: playability.BaseApproach = playability.measure_base_approach(ground.approach_crossable, team=0,
                                                                         base_world=ground.marker)
    taken: list[PlannedSupport] = []
    unplaced: list[tuple[str, float]] = []
    for suffix, distance_world in sorted(wanted, key=lambda entry: -SUPPORT_STRUCTURE_RADII_WORLD[entry[0]]):
        radius_world: float = SUPPORT_STRUCTURE_RADII_WORLD[suffix]
        site: PlannedSupport | None = None
        for centre in _list_candidates(ground, distance_world):
            if not _is_clear_of_others(centre, radius_world, ground, taken):
                continue
            disc: np.ndarray = _measure_disc(centre, radius_world, ground.heights_world.shape)
            if _is_flat_clear_ground(disc, ground) and _keeps_approaches(disc, ground, before):
                site = PlannedSupport(suffix, centre, distance_world)
                break
        if site is None:
            unplaced.append((suffix, distance_world))
            continue
        taken.append(site)
    return SupportPlan(tuple(taken), tuple(unplaced))
