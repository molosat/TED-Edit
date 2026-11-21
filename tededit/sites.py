"""Base-site geometry and read-only plate measurements; no map edits or UI.
The agent adapter owns texture writes, area provenance and reachability checks."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from tededit import district, fields, gameplay, landmarks, masking, shaping, slope_rule, terrain_noise

if TYPE_CHECKING:
    from tededit.document import MapDocument
    from tededit.gamedata import GameData
    from tededit.templates import TemplateProvider

Point = tuple[float, float]
Extent = tuple[float, float, float, float]

CLEARING_OUTLINE_POINT_COUNT = 72
# Shipped base clearings are never discs or ovals (find_regular_shapes flags convex blobs): three- and
# four-lobed harmonics with seeded phases swing the radius about 25-35% either way and dent the outline
# (0 convex_blob or regular_arc findings over 300 seeds), and fine detail roughens the edge.
CLEARING_LOBE_HARMONICS: tuple[int, ...] = (3, 4)
CLEARING_LOBE_AMPLITUDE_RATIOS: tuple[float, ...] = (0.15, 0.1)
CLEARING_LOBE_AMPLITUDE_JITTER_RATIO = 0.3
CLEARING_DETAIL_VARIATION_RATIO = 0.08
CLEARING_DETAIL_WAVELENGTH_POINTS = 6.0
# The clearing reaches out along the approach road and the exits, like ground worn by traffic.
CLEARING_BULGE_RATIO = 0.3
CLEARING_BULGE_HALF_WIDTH_DEGREES = 22.0
# Lobes and bulges never shrink the clearing below this share of the radius, so pads keep their room.
MIN_CLEARING_RADIUS_RATIO = 0.75
FRINGE_RADIUS_RATIO = 1.3
# The fringe is a few soft patches of varying width, not a ring; none where dressing meets the clearing.
FRINGE_PATCH_COUNT_RANGE = (4, 7)
FRINGE_PATCH_RADIUS_RATIO_RANGE = (0.15, 0.38)
FRINGE_PATCH_OFFSET_RATIO_RANGE = (0.95, 1.2)
FRINGE_PATCH_ATTEMPTS = 24
FRINGE_DRESSING_CLEARANCE_DEGREES = 12.0
FRINGE_PATCH_VARIATION_RATIO = 0.25
FRINGE_PATCH_POINT_COUNT = 20
FRINGE_PATCH_WAVELENGTH_POINTS = 4.0
EXIT_COUNT = 3
EXIT_GAP_HALF_DEGREES = 24.0
EXIT_JITTER_DEGREES = 25.0
# Crates, walls and lights line the clearing edge; vegetation and rocks sit further out in the fringe.
HARD_RING_RATIO = (1.0, 1.12)
SOFT_RING_RATIO = (1.02, 1.38)
# Dense clumps read as a frame from the game camera; an even ring of single props reads as confetti.
PROPS_PER_CLUSTER = 9
ANCHORS_PER_CLUSTER = 2
# Shipped base palettes are mostly ground cover that vanishes at camera distance; this share of the
# remaining props are anchors too, so each clump keeps a visible silhouette.
ANCHOR_SHARE_RATIO = 0.4
# Rocks, trees, crates and wall pieces at least this wide anchor a clump; smaller ground cover fills around them.
MIN_ANCHOR_EXTENT_WORLD = 35.0
CLUSTER_HALF_ARC_DEGREES = 11.0
CLUSTER_JITTER_SPACING_RATIO = 0.25
PROP_ATTEMPTS = 40
PROP_CLEARANCE_WORLD = 4.0
# Non-obstacle dressing (ground cover) has no footprint; this spacing keeps it from stacking.
NOMINAL_SOFT_PROP_SIZE_WORLD = 18.0
HARD_PROP_NAME_PARTS: tuple[str, ...] = (
    "CRATE", "WALL", "PIPE", "ANTENNA", "FACADE", "BARRICADE", "GENERATOR", "TOWER", "LIGHT",
    "ELECTRICBOX", "FUEL", "TANK", "GIRDER", "STEAM", "BARREL",
)
# Fallback base dressing by planet family when no shipped reference map names the planet.
FAMILY_BASE_DRESSING_NAME_PARTS: dict[str, tuple[str, ...]] = {
    landmarks.FAMILY_TEMPERATE: ("PROP_GROUNDCOVER_", "PROP_TEMPROCK_CLUSTER_0", "PROP_CRATE2"),
    landmarks.FAMILY_ARID: ("PROP_TATOOINE_BUSH", "PROP_ROCK_CLUSTER_0", "PROP_CRATE2"),
    landmarks.FAMILY_FROZEN: ("PROP_TEMPROCK_CLUSTER_0", "PROP_ICERCKSLIDE", "PROP_CRATE2"),
    landmarks.FAMILY_SWAMP: ("PROP_SWAMP_GRASS", "PROP_GROUNDCOVER_I", "PROP_CRATE2"),
    landmarks.FAMILY_VOLCANIC: ("PROP_VOLCANO_ROCKCLUST_", "PROP_CRATE2"),
    landmarks.FAMILY_URBAN: ("PROP_URBAN_HALFWALL", "PROP_URBAN_RUBBLE", "PROP_DEBRIS", "PROP_CRATE2", "PROP_URBAN_ANTENNA", "PROP_GROUNDCOVER_C"),
}
ROAD_MEANDER_RATIO = 0.3
ROAD_WIDTH_VARIATION_RATIO = 0.2
FULL_TURN_DEGREES = 360.0
HALF_TURN_DEGREES = 180.0
QUARTER_TURN_DEGREES = 90.0
PLATE_MARGIN_WORLD = 80.0
PLATE_RING_WIDTH_WORLD = 100.0
PLATE_PAD_SEARCH_WORLD = 650.0
PLATE_TEXTURE_MIN_SHARE_RATIO = 0.05
PLATE_RGB_CHANNEL_COUNT = 3
PLATE_RGB_MAX = 255.0
EQUAL_AREA_CIRCLE_PERIMETER_FACTOR = 4.0
# Model XY bounds, rotated into the editor's +90-degree convention, from shipped Team_00 markers.
BASE_STRUCTURE_SIZES_WORLD: dict[str, Point] = {
    "COMMAND CENTER": (174.64, 226.03), "BARRACKS": (221.25, 183.74),
    "LIGHT_VEHICLE_FACTORY": (185.61, 129.30), "HEAVY_VEHICLE_FACTORY": (298.23, 286.48),
    "COMMUNICATIONS_ARRAY": (161.38, 110.19), "BUILDPADS_POSITION": (39.73, 39.73),
}
BASE_FALLBACK_SIZE_WORLD = 300.0
PAD_FALLBACK_SIZE_WORLD = 40.0
PLATE_CORE_RADIUS_RATIO = 0.55
# structures 400+ units out made the plate a union of padded rectangles (830 x 1060 units).
# Capping each bearing's reach and smoothing the reach series keeps the plate a lobed clearing.
PLATE_MAX_REACH_RATIO = 1.15
PLATE_OUTLINE_SMOOTH_POINTS = 5
PLATE_EDGE_WEAR_RATIO = 0.15
# Squareness is the share of the outline perimeter in straight runs: chains of outline points within
# PLATE_STRAIGHT_RUN_MAX_DEVIATION_RATIO x chord of their chord, at least PLATE_STRAIGHT_RUN_MIN_LENGTH_RADIUS_RATIO
# x the mean radius long. Bounding-box fill cannot tell a rectangle from a disc (a disc fills 0.785 of its box;
# an earlier run rectangle-union plates filled only 0.68-0.70). an earlier run plates measured 0.73 and 0.53; 116
# planned plates with up to six random structures within the cap measured at most 0.31 (W8 calibration).
PLATE_STRAIGHT_RUN_MAX_DEVIATION_RATIO = 0.04
PLATE_STRAIGHT_RUN_MIN_LENGTH_RADIUS_RATIO = 0.5
PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO = 0.45
# Shipped natural bases are worn ground, never one pavement slot; only urban-family bases sit on pavement.
# Bare "tile" is left out because natural diffuses such as W_Temperate_TileRock00 contain it.
PAVEMENT_TEXTURE_NAME_PARTS = ("concrete", "pavement", "paving", "asphalt", "street", "urban_tile", "kamino_walk")
BUILD_PAD_NAME_SUFFIX = "BUILDPADS_POSITION"
# Bespin's dominant shares (0.616–0.660) support a broad pad; the W4 footprint margin
# bounds the wear band so it cannot reach the structures in a normal-size plate.
PLATE_SOLID_CORE_SHARE_RATIO = 0.65
PLATE_EDGE_BAND_WIDTH_WORLD = PLATE_MARGIN_WORLD
PLATE_EDGE_WORN_SHARE_RATIO = 0.5
PLATE_WORN_PAD_SHARE_RATIO = 1 - (1 - PLATE_SOLID_CORE_SHARE_RATIO) * PLATE_EDGE_WORN_SHARE_RATIO
PLATE_WEAR_FINE_SCALE_WORLD = 80.0
PLATE_WEAR_COARSE_SCALE_WORLD = 180.0
WHEEL_TRACK_WIDTH_WORLD = shaping.CELL * 3
WHEEL_TRACK_START_RADIUS_RATIO = 0.9
WHEEL_TRACK_EXIT_RADIUS_RATIO = 1.25
CLOSE_DRESSING_DISTANCE_WORLD = PLATE_RING_WIDTH_WORLD
CLOSE_DRESSING_MAX_EXTENT_WORLD = PLATE_MARGIN_WORLD
CLOSE_DRESSING_ATTEMPTS_PER_PROP = 80
CLOSE_DRESSING_FALLBACK_SHARE_RATIO = 0.75
# Between the shipped small-prop median (0.069767) and p75 (0.30); a palette draw target.
CLOSE_DRESSING_HARD_SHARE_RATIO = 0.2
URBAN_CLOSE_DRESSING_NAME_PARTS = ("RUBBLE", "DEBRIS", "HALFWALL", "HALF_WALL")
URBAN_CLOSE_DRESSING_WEIGHT_MULTIPLIER = 4.0
URBAN_PORTABLE_DRESSING_NAME_PARTS = ("CRATE", "ANTENNA")
URBAN_PORTABLE_DRESSING_WEIGHT_RATIO = 0.05
PLATE_MATERIALS_KEY = "agent_base_plate_materials_v1"
# Skirmish starting squads appear at their team's spawn markers; inside a pre-built structure they stand in its doorway
# and ignore every order (an earlier desert test and forest, markers 30-60 world units inside a Barracks, Light Factory or Command
# Center). Shipped land maps keep all 183 Team spawn markers (24 maps) at least 77 world units outside their team's
# structure footprints; a squad spreads about this far around its marker.
MIN_SPAWN_STRUCTURE_CLEARANCE_WORLD = 60.0
# A bought company is dropped only within its type's Reinforcement_Enabling_Radius (250 on every shipped reinforcement
# point) of a point its player owns; at game start that is only the Team reinforcement point (OBSERVED E4: a drop landed
# 245 +- 10 from it). on the r7-repaired a6 maps the Team point stood amid its own structures (0 to 29 world units
# from a footprint, 28-39% of the ring Clear ground outside them) and every drop was refused. The 51 Team points of the
# shipped land skirmish maps (2026-11-13) stand 127 or more from their structures with 69% or more of the ring free
# (Bespin's platforms the least; the rest 87% or more).
TEAM_DROP_RADIUS_WORLD = 250.0
MIN_TEAM_DROP_FREE_SHARE_RATIO = 0.6
MIN_TEAM_DROP_STRUCTURE_CLEARANCE_WORLD = 60.0
# Structures the plate planner leaves out of BASE_STRUCTURE_SIZES_WORLD that still cover drop ground: model XY bounds of
# the shipped Team_00 markers, in the same rotated convention.
DROP_RING_EXTRA_STRUCTURE_SIZES_WORLD: dict[str, Point] = {
    "POWER_GENERATOR": (74.09, 219.22), "RESEARCH_FACILITY": (162.99, 197.75),
}


@dataclass(frozen=True)
class PlateMaterial:
    pad_texture: str
    pad_share_ratio: float
    # Defaults keep sidecars written before W8 readable.
    family: str = ""
    outline_straight_share_ratio: float | None = None


@dataclass(frozen=True)
class BasePlateFacts:
    """What a reviewer can measure about one team's base plate: its pad texture against the planet family."""

    team_key: str
    pad_texture: str
    family: str | None
    is_foreign_pavement: bool
    outline_straight_share_ratio: float | None

    @property
    def is_square(self) -> bool:
        return (self.outline_straight_share_ratio is not None
                and self.outline_straight_share_ratio >= PLATE_SQUARE_MIN_STRAIGHT_SHARE_RATIO)


@dataclass(frozen=True)
class PlateMeasurement:
    dominant_share: float
    textures_above_min_share: int
    outline_irregularity: float
    texture_boundary_irregularity: float
    contrast: float
    texture_contrast: float


def find_placed_base_footprints(document: MapDocument, provider: TemplateProvider, centre: Point, team: int,
                                include_pads: bool = True) -> tuple[district.Polygon, ...]:
    """Footprints of the team's placed structures (and build pads near ``centre``); empty when none are placed."""
    footprints: list[district.Polygon] = []
    prefix: str = f"TEAM_{team:02d}_"
    for placed in document.objects:
        name: str = provider.type_name(placed).upper()
        suffix: str = name.removeprefix(prefix)
        size: Point | None = BASE_STRUCTURE_SIZES_WORLD.get(suffix) if name.startswith(prefix) else None
        position: Point = (float(placed.position[0]), float(placed.position[1]))
        if size is None and "PAD" in name and math.dist(centre, position) <= PLATE_PAD_SEARCH_WORLD:
            size = (PAD_FALLBACK_SIZE_WORLD, PAD_FALLBACK_SIZE_WORLD)
        is_structure: bool = name.startswith(prefix) and suffix in BASE_STRUCTURE_SIZES_WORLD and suffix != BUILD_PAD_NAME_SUFFIX
        if size is None or not (is_structure or include_pads):
            continue
        width: float
        depth: float
        width, depth = size
        footprints.append(district.rectangle(position, float(placed.rotation[2]),
            (width, depth, -width * district.HALF_RATIO, -depth * district.HALF_RATIO)))
    return tuple(footprints)


@dataclass(frozen=True)
class BlockedSpawn:
    """A Team spawn marker too close to (or inside) a pre-built structure footprint of its own team."""
    team: int
    spawn_id: int
    spawn_position: Point
    structure_id: int
    structure_kind: str
    clearance_world: float


def find_blocked_spawns(document: MapDocument, provider: TemplateProvider) -> tuple[BlockedSpawn, ...]:
    """Every (spawn marker, structure) pair of one team closer than MIN_SPAWN_STRUCTURE_CLEARANCE_WORLD, measured from
    the marker to the structure's footprint edge (0 inside it)."""
    spawns: list[tuple[int, int, Point]] = []
    structures: list[tuple[int, int, str, district.Polygon]] = []
    for placed in document.objects:
        name: str = provider.type_name(placed).upper()
        team: int | None = gameplay.team_of(name)
        if team is None:
            continue
        position: Point = (float(placed.position[0]), float(placed.position[1]))
        kind: str = name[len(f"TEAM_{team:02d}_"):]
        if gameplay.TEAM_SPAWN_PATTERN.fullmatch(name):
            spawns.append((team, placed.objectid, position))
            continue
        size: Point | None = BASE_STRUCTURE_SIZES_WORLD.get(kind)
        if size is None or kind == BUILD_PAD_NAME_SUFFIX:
            continue
        width, depth = size
        structures.append((team, placed.objectid, kind, district.rectangle(position, float(placed.rotation[2]),
            (width, depth, -width * district.HALF_RATIO, -depth * district.HALF_RATIO))))
    blocked: list[BlockedSpawn] = []
    for spawn_team, spawn_id, spawn_position in spawns:
        for structure_team, structure_id, kind, footprint in structures:
            if structure_team != spawn_team:
                continue
            clearance_world: float = structure_distance_world(spawn_position, (footprint,))
            if clearance_world < MIN_SPAWN_STRUCTURE_CLEARANCE_WORLD:
                blocked.append(BlockedSpawn(spawn_team, spawn_id, spawn_position, structure_id, kind, clearance_world))
    return tuple(blocked)


@dataclass(frozen=True)
class TeamDropRing:
    """The drop ring round a Team reinforcement point against its own team's structures."""
    team: int
    point_id: int
    position: Point
    free_share_ratio: float          # ring vertices Clear and outside every structure footprint
    structure_clearance_world: float  # from the point to the nearest footprint edge, 0 inside one

    @property
    def is_crowded(self) -> bool:
        return (self.free_share_ratio < MIN_TEAM_DROP_FREE_SHARE_RATIO
                or self.structure_clearance_world < MIN_TEAM_DROP_STRUCTURE_CLEARANCE_WORLD)


def measure_team_drop_rings(document: MapDocument, provider: TemplateProvider) -> tuple[TeamDropRing, ...]:
    """Every Team reinforcement point's drop ring: how much of it is Clear ground outside its team's structures."""
    points: list[tuple[int, int, Point]] = []
    for placed in document.objects:
        name: str = provider.type_name(placed)
        team: int | None = gameplay.team_of(name)
        if team is not None and gameplay.TEAM_REINFORCEMENT_PATTERN.match(name):
            points.append((team, placed.objectid, (float(placed.position[0]), float(placed.position[1]))))
    structures: dict[int, tuple[district.Polygon, ...]] = find_team_drop_footprints(document, provider)
    return tuple(measure_drop_ring(document, team, point_id, position, structures.get(team, ()))
                 for team, point_id, position in points)


def find_team_drop_footprints(document: MapDocument, provider: TemplateProvider) -> dict[int, tuple[district.Polygon, ...]]:
    """Each team's structure footprints that cover drop ground, by team number."""
    structures: dict[int, list[district.Polygon]] = {}
    sizes: dict[str, Point] = {**BASE_STRUCTURE_SIZES_WORLD, **DROP_RING_EXTRA_STRUCTURE_SIZES_WORLD}
    for placed in document.objects:
        name: str = provider.type_name(placed)
        team: int | None = gameplay.team_of(name)
        if team is None:
            continue
        kind: str = name.upper()[len(f"TEAM_{team:02d}_"):]
        if kind not in sizes or kind == BUILD_PAD_NAME_SUFFIX:
            continue
        width, depth = sizes[kind]
        structures.setdefault(team, []).append(district.rectangle(
            (float(placed.position[0]), float(placed.position[1])), float(placed.rotation[2]),
            (width, depth, -width * district.HALF_RATIO, -depth * district.HALF_RATIO)))
    return {team: tuple(footprints) for team, footprints in structures.items()}


def measure_drop_ring(document: MapDocument, team: int, point_id: int, position: Point,
                      footprints: tuple[district.Polygon, ...]) -> TeamDropRing:
    """The drop ring a Team reinforcement point (placed, or planned with any ``point_id``) would have at
    ``position`` among ``footprints``."""
    # Only terrain vertices inside the ring's bounding box are scanned.
    row_count, column_count = document.passability.shape
    rows: slice = slice(max(0, math.floor((position[1] - TEAM_DROP_RADIUS_WORLD) / shaping.CELL)),
                        min(row_count, math.ceil((position[1] + TEAM_DROP_RADIUS_WORLD) / shaping.CELL) + 1))
    columns: slice = slice(max(0, math.floor((position[0] - TEAM_DROP_RADIUS_WORLD) / shaping.CELL)),
                           min(column_count, math.ceil((position[0] + TEAM_DROP_RADIUS_WORLD) / shaping.CELL) + 1))
    x_world: np.ndarray
    y_world: np.ndarray
    x_world, y_world = np.meshgrid(np.arange(columns.start, columns.stop) * shaping.CELL,
                                   np.arange(rows.start, rows.stop) * shaping.CELL)
    in_ring: np.ndarray = np.hypot(x_world - position[0], y_world - position[1]) <= TEAM_DROP_RADIUS_WORLD
    is_free: np.ndarray = in_ring & (document.passability[rows, columns] == slope_rule.CLEAR)
    for footprint in footprints:
        is_free &= ~shaping.inside_polygon(list(footprint), x_world, y_world)
    ring_count: int = int(np.count_nonzero(in_ring))
    free_share_ratio: float = float(np.count_nonzero(is_free)) / ring_count if ring_count else 0.0
    clearance_world: float = structure_distance_world(position, footprints) if footprints else math.inf
    return TeamDropRing(team, point_id, position, free_share_ratio, clearance_world)


def base_structure_footprints(document: MapDocument, provider: TemplateProvider,
                              centre: Point, team: int) -> tuple[district.Polygon, ...]:
    footprints: tuple[district.Polygon, ...] = find_placed_base_footprints(document, provider, centre, team)
    if footprints:
        return footprints
    half_world: float = BASE_FALLBACK_SIZE_WORLD * district.HALF_RATIO
    return (district.rectangle(centre, 0.0, (BASE_FALLBACK_SIZE_WORLD, BASE_FALLBACK_SIZE_WORLD, -half_world, -half_world)),)


def plate_footprint_mask(shape: tuple[int, int], footprints: tuple[district.Polygon, ...],
                          margin_world: float = PLATE_MARGIN_WORLD) -> np.ndarray:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(shape, dtype=np.float64) * shaping.CELL
    plane: np.ndarray = np.zeros(shape, dtype=bool)
    for polygon in footprints:
        plane |= masking.polygon_plane(polygon, shape)
        for first, last in zip(polygon, (*polygon[1:], polygon[0])):
            delta: np.ndarray = np.asarray(last) - first
            along: np.ndarray = np.clip(((columns - first[0]) * delta[0] + (rows - first[1]) * delta[1]) / float(delta @ delta), 0, 1)
            plane |= np.hypot(columns - first[0] - along * delta[0], rows - first[1] - along * delta[1]) <= margin_world
    return plane


def plan_base_plate_outline(centre: Point, footprints: tuple[district.Polygon, ...],
                             radius_world: float, seed: int) -> district.Polygon:
    wobble: np.ndarray = np.abs(_plan_closed_wobble(
        CLEARING_OUTLINE_POINT_COUNT, CLEARING_DETAIL_WAVELENGTH_POINTS, seed))
    core: district.Polygon = plan_clearing_outline(centre, radius_world * PLATE_CORE_RADIUS_RATIO, seed)
    core_reach_world: np.ndarray = np.array([math.dist(centre, point) for point in core])
    reach_world: np.ndarray = np.maximum(core_reach_world, _measure_footprint_reach_series_world(centre, footprints))
    capped_world: np.ndarray = np.minimum(reach_world, radius_world * PLATE_MAX_REACH_RATIO)
    # A running maximum before the running mean keeps every bearing at or beyond its own reach, so smoothing
    # never cuts a structure that fits under the cap.
    smoothed_world: np.ndarray = _average_circular(_maximum_circular(capped_world))
    worn_world: np.ndarray = smoothed_world * (1.0 + PLATE_EDGE_WEAR_RATIO * wobble)
    return tuple(point_at(centre, index * FULL_TURN_DEGREES / CLEARING_OUTLINE_POINT_COUNT, float(distance_world))
                 for index, distance_world in enumerate(worn_world))


def measure_structure_overreach_world(centre: Point, structures: tuple[district.Polygon, ...],
                                      radius_world: float) -> float:
    """How far the margin-padded ``structures`` reach past the capped plate outline; 0 when they all fit."""
    reach_world: np.ndarray = _measure_footprint_reach_series_world(centre, structures)
    return max(0.0, float(reach_world.max(initial=0.0)) - radius_world * PLATE_MAX_REACH_RATIO)


def measure_outline_straight_share_ratio(outline: district.Polygon) -> float:
    """The share of the closed ``outline``'s perimeter that lies in long straight runs (see the constants)."""
    points: np.ndarray = np.asarray(outline, dtype=np.float64)
    count: int = len(points)
    mean_radius_world: float = float(np.linalg.norm(points - points.mean(axis=0), axis=1).mean())
    edge_lengths_world: np.ndarray = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    in_straight_run: np.ndarray = np.zeros(count, dtype=bool)
    for start in range(count):
        end: int = _find_straight_run_end(points, start)
        if math.dist(points[start], points[end % count]) >= PLATE_STRAIGHT_RUN_MIN_LENGTH_RADIUS_RATIO * mean_radius_world:
            in_straight_run[np.arange(start, end) % count] = True
    return float(edge_lengths_world[in_straight_run].sum() / edge_lengths_world.sum())


def _find_straight_run_end(points: np.ndarray, start: int) -> int:
    """The furthest point index (unwrapped) whose chord from ``start`` keeps every point between within tolerance."""
    count: int = len(points)
    end: int = start + 1
    while end + 1 < start + count:
        chord: np.ndarray = points[(end + 1) % count] - points[start]
        offsets: np.ndarray = points[np.arange(start + 1, end + 1) % count] - points[start]
        chord_world: float = float(np.linalg.norm(chord))
        deviations_world: np.ndarray = np.abs(chord[0] * offsets[:, 1] - chord[1] * offsets[:, 0]) / chord_world
        if deviations_world.max() > PLATE_STRAIGHT_RUN_MAX_DEVIATION_RATIO * chord_world:
            break
        end += 1
    return end


def _measure_footprint_reach_series_world(centre: Point, footprints: tuple[district.Polygon, ...]) -> np.ndarray:
    reach_world: np.ndarray = np.zeros(CLEARING_OUTLINE_POINT_COUNT)
    for index in range(CLEARING_OUTLINE_POINT_COUNT):
        direction: np.ndarray = np.array(point_at((0.0, 0.0), index * FULL_TURN_DEGREES / CLEARING_OUTLINE_POINT_COUNT, 1.0))
        for polygon in footprints:
            reach_world[index] = max(reach_world[index], _measure_padded_footprint_reach_world(centre, direction, polygon))
    return reach_world


def _stack_circular_windows(series: np.ndarray) -> np.ndarray:
    half_window: int = PLATE_OUTLINE_SMOOTH_POINTS // 2
    return np.stack([np.roll(series, shift) for shift in range(-half_window, half_window + 1)])


def _maximum_circular(series: np.ndarray) -> np.ndarray:
    return _stack_circular_windows(series).max(axis=0)


def _average_circular(series: np.ndarray) -> np.ndarray:
    return _stack_circular_windows(series).mean(axis=0)


def _measure_padded_footprint_reach_world(centre: Point, direction: np.ndarray,
                                         polygon: district.Polygon) -> float:
    midpoint: np.ndarray = np.mean(polygon, axis=0)
    edges: np.ndarray = np.asarray((np.asarray(polygon[1]) - polygon[0], np.asarray(polygon[-1]) - polygon[0]))
    lengths_world: np.ndarray = np.linalg.norm(edges, axis=1)
    axes: np.ndarray = edges / lengths_world[:, None]
    half_sizes_world: np.ndarray = lengths_world * district.HALF_RATIO + PLATE_MARGIN_WORLD
    origin_local: np.ndarray = axes @ (np.asarray(centre) - midpoint)
    direction_local: np.ndarray = axes @ direction
    parallel: np.ndarray = np.abs(direction_local) <= np.finfo(float).eps
    if np.any(parallel & (np.abs(origin_local) > half_sizes_world)):
        return 0.0
    direction_local[parallel] = np.finfo(float).eps
    crossings: np.ndarray = np.stack((-half_sizes_world - origin_local, half_sizes_world - origin_local)) / direction_local
    entry_world: float = float(crossings.min(axis=0).max())
    exit_world: float = float(crossings.max(axis=0).min())
    return exit_world if exit_world >= max(0.0, entry_world) else 0.0


def plan_wheel_tracks(centre: Point, outline: district.Polygon,
                       exits: tuple[float, ...]) -> tuple[district.Polygon, ...]:
    tracks: list[district.Polygon] = []
    for bearing in exits:
        edge_world: float = measure_outline_radius_world(centre, outline, bearing)
        start: Point = point_at(centre, bearing, edge_world * WHEEL_TRACK_START_RADIUS_RATIO)
        tip: Point = point_at(centre, bearing, edge_world * WHEEL_TRACK_EXIT_RADIUS_RATIO)
        half_width_world: float = WHEEL_TRACK_WIDTH_WORLD * district.HALF_RATIO
        tracks.append((point_at(start, bearing + QUARTER_TURN_DEGREES, half_width_world),
                       tip, point_at(start, bearing - QUARTER_TURN_DEGREES, half_width_world)))
    return tuple(tracks)


def plate_core_mask(outline: district.Polygon, shape: tuple[int, int]) -> np.ndarray:
    area: np.ndarray = masking.polygon_plane(outline, shape)
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(shape, dtype=np.float64) * shaping.CELL
    distances_world: np.ndarray = np.full(shape, np.inf)
    for first, last in district.edges(outline):
        delta: np.ndarray = np.subtract(last, first)
        along: np.ndarray = np.clip(((columns - first[0]) * delta[0] + (rows - first[1]) * delta[1]) / float(delta @ delta), 0, 1)
        distances_world = np.minimum(distances_world,
            np.hypot(columns - first[0] - along * delta[0], rows - first[1] - along * delta[1]))
    if not area.any():
        return area
    # Narrow lobes keep the same minimum core share instead of becoming wholly worn.
    band_world: float = min(PLATE_EDGE_BAND_WIDTH_WORLD,
        float(np.quantile(distances_world[area], 1 - PLATE_SOLID_CORE_SHARE_RATIO, method="lower")))
    return area & (distances_world >= band_world)


def structure_distance_world(position: Point, footprints: tuple[district.Polygon, ...]) -> float:
    return min(0.0 if district.contains_point(polygon, position) else
               min(district.distance(position, *edge) for edge in district.edges(polygon))
               for polygon in footprints)


def read_plate_colours(names: tuple[str, ...], data: GameData) -> np.ndarray:
    from tededit.dds import decode_dds, decode_tga
    from tededit.gamedata import texture_path

    colours: np.ndarray = np.full((len(names), PLATE_RGB_CHANNEL_COUNT), np.nan)
    decoded: dict[str, np.ndarray] = {}
    for slot, name in enumerate(names):
        path: str | None = texture_path(data, name) if name else None
        if path is None:
            continue
        if path in decoded:
            colours[slot] = decoded[path]
            continue
        try:
            pixels: np.ndarray = (decode_dds if path.lower().endswith(".dds") else decode_tga)(data.read(path))
            colours[slot] = pixels[..., :PLATE_RGB_CHANNEL_COUNT].mean(axis=(0, 1)) / PLATE_RGB_MAX
            decoded[path] = colours[slot]
        except (OSError, ValueError, KeyError):
            # Missing mod textures are reported by the caller rather than assigned invented colours.
            continue
    return colours


def canonical_texture_layers(layers: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    # Duplicate material slots reference the same diffuse and must not inflate texture diversity.
    first_slot: dict[str, int] = {}
    remap: np.ndarray = np.arange(len(names))
    for slot, name in enumerate(names):
        remap[slot] = first_slot.setdefault(name.casefold(), slot)
    return remap[layers]


def measure_plate(layers: np.ndarray, footprint: np.ndarray, ring: np.ndarray,
                   colours: np.ndarray) -> PlateMeasurement:
    counts: np.ndarray = np.bincount(layers[footprint], minlength=len(colours))
    shares: np.ndarray = counts / max(1, counts.sum())
    ring_counts: np.ndarray = np.bincount(layers[ring], minlength=len(colours))
    ring_shares: np.ndarray = ring_counts / max(1, ring_counts.sum())
    readable: np.ndarray = np.isfinite(colours).all(axis=1)
    plate_colour: np.ndarray = shares[readable] @ colours[readable] / max(float(shares[readable].sum()), np.finfo(float).eps)
    ring_colour: np.ndarray = ring_shares[readable] @ colours[readable] / max(float(ring_shares[readable].sum()), np.finfo(float).eps)
    contrast: float = float(np.linalg.norm(plate_colour - ring_colour) / math.sqrt(PLATE_RGB_CHANNEL_COUNT))
    texture_contrast: float = float(np.abs(shares - ring_shares).sum() * district.HALF_RATIO)
    dominant: np.ndarray = footprint & (layers == int(np.argmax(counts)))
    return PlateMeasurement(float(shares.max()), int(np.count_nonzero(shares > PLATE_TEXTURE_MIN_SHARE_RATIO)),
                            measure_outline_irregularity(footprint), measure_outline_irregularity(dominant),
                            contrast, texture_contrast)


@dataclass(frozen=True)
class RingMix:
    """The slots one ring of base ground is painted with, out to ``outer_world`` from the marker."""

    outer_world: float
    # (slot, share) with the dominant slot first; the shares sum to 1.
    slot_shares: tuple[tuple[int, float], ...]


def plan_base_ground_mosaic(area: np.ndarray, centre: Point, rings: tuple[RingMix, ...], seed: int) -> np.ndarray:
    """The slot each ``area`` vertex is painted with (-1 outside it): every secondary slot of a ring in soft patches
    at its share, the dominant slot on the rest. Vertices beyond the last ring take the last ring's mix."""
    rows_world: np.ndarray
    columns_world: np.ndarray
    rows_world, columns_world = np.indices(area.shape, dtype=np.float64) * shaping.CELL
    distances_world: np.ndarray = np.hypot(columns_world - centre[0], rows_world - centre[1])
    inner_edges_world: list[float] = [ring.outer_world for ring in rings[:-1]]
    ring_index: np.ndarray = np.searchsorted(inner_edges_world, distances_world, side="right")
    slots: np.ndarray = np.full(area.shape, -1, dtype=np.int64)
    for index, ring in enumerate(rings):
        in_ring: np.ndarray = area & (ring_index == index)
        if in_ring.any():
            _assign_ring_slots(slots, in_ring, ring, seed)
    return slots


def _assign_ring_slots(slots: np.ndarray, in_ring: np.ndarray, ring: RingMix, seed: int) -> None:
    """Fills ``slots`` on ``in_ring``. Each secondary slot draws its own smooth patch field and takes exactly its share
    of the ring from the still unassigned vertices with the lowest draws, which lie in soft blobs; the dominant slot
    takes the rest. (Thresholding independent fields instead missed shares by 0.09 on a 450-unit plate.)"""
    vertex_count: int = int(np.count_nonzero(in_ring))
    unassigned: np.ndarray = in_ring.copy()
    for rank, (slot, share_ratio) in enumerate(ring.slot_shares[1:], start=1):
        draws: np.ndarray = terrain_noise.patch_draws(in_ring, seed + rank, fine_scale_world=PLATE_WEAR_FINE_SCALE_WORLD,
                                                      coarse_scale_world=PLATE_WEAR_COARSE_SCALE_WORLD)
        candidates: np.ndarray = np.flatnonzero(unassigned)
        lowest: np.ndarray = candidates[np.argsort(draws.ravel()[candidates], kind="stable")]
        chosen: np.ndarray = lowest[:round(share_ratio * vertex_count)]
        slots.ravel()[chosen] = slot
        unassigned.ravel()[chosen] = False
    slots[unassigned] = ring.slot_shares[0][0]


def measure_outline_irregularity(plane: np.ndarray) -> float:
    padded: np.ndarray = np.pad(plane, 1)
    perimeter: int = int(np.count_nonzero(padded[1:] != padded[:-1]) + np.count_nonzero(padded[:, 1:] != padded[:, :-1]))
    area: int = int(plane.sum())
    return perimeter / math.sqrt(EQUAL_AREA_CIRCLE_PERIMETER_FACTOR * math.pi * area) if area else 0.0


def is_pavement_texture(name: str) -> bool:
    return any(part in name.casefold() for part in PAVEMENT_TEXTURE_NAME_PARTS)


def read_plate_materials(document: MapDocument) -> dict[str, PlateMaterial]:
    """Plate materials build_base_site recorded, keyed "team:NN"."""
    serialized: dict[str, dict[str, object]] = json.loads(dict(document.sidecar.extra).get(PLATE_MATERIALS_KEY, "{}"))
    return {key: PlateMaterial(**value) for key, value in serialized.items()}


def measure_base_plate_facts(document: MapDocument, provider: TemplateProvider) -> tuple[BasePlateFacts, ...]:
    """Per team base with placed structures or a recorded plate: the pad texture (recorded, else the dominant
    texture over the structure footprints) and whether it is pavement on a non-urban planet family."""
    if document.kind != "land" or document.layers is None:
        return ()
    names: tuple[str, ...] = tuple(document.layer_names or ())
    materials: dict[str, PlateMaterial] = read_plate_materials(document)
    planet_family: str | None = landmarks.family_for_planet(str(fields.read_value(document, "map.planet_name") or ""))
    facts: list[BasePlateFacts] = []
    for start in gameplay.start_markers(document):
        if start.layout != "team":
            continue
        centre: Point = (start.start.x, start.start.y)
        team: int = int(start.key.split(":")[1])
        material: PlateMaterial | None = materials.get(start.key)
        footprints: tuple[district.Polygon, ...] = find_placed_base_footprints(document, provider, centre, team)
        if material is None and not footprints:
            continue
        family: str | None = (material.family if material is not None and material.family else planet_family)
        pad_texture: str = material.pad_texture if material is not None else _measure_dominant_texture(
            document.layers, names, plate_footprint_mask(document.layers.shape, footprints))
        is_foreign: bool = family is not None and family != landmarks.FAMILY_URBAN and is_pavement_texture(pad_texture)
        facts.append(BasePlateFacts(start.key, pad_texture, family, is_foreign,
                                    material.outline_straight_share_ratio if material is not None else None))
    return tuple(facts)


def _measure_dominant_texture(layers: np.ndarray, names: tuple[str, ...], area: np.ndarray) -> str:
    counts: np.ndarray = np.bincount(canonical_texture_layers(layers, names)[area], minlength=len(names))
    return names[int(np.argmax(counts))] if area.any() else ""


@dataclass(frozen=True)
class DressingType:
    name: str
    # The occupied footprint keeps props apart; the visual extent decides what reads from the camera.
    footprint: district.Footprint | None
    weight: float
    visual_extent_world: float | None = None

    @property
    def is_hard(self) -> bool:
        return any(part in self.name.upper() for part in HARD_PROP_NAME_PARTS)

    @property
    def extent_world(self) -> float:
        return max(self.footprint[:2]) if self.footprint is not None else NOMINAL_SOFT_PROP_SIZE_WORLD

    @property
    def is_anchor(self) -> bool:
        seen_extent_world: float = self.visual_extent_world if self.visual_extent_world is not None else self.extent_world
        return seen_extent_world >= MIN_ANCHOR_EXTENT_WORLD


@dataclass(frozen=True)
class KeepOut:
    centre: Point
    radius_world: float


@dataclass(frozen=True)
class PlannedProp:
    type_name: str
    position: Point
    heading: float
    footprint: district.Polygon
    cluster: int


def bearing_degrees(origin: Point, target: Point) -> float:
    return math.degrees(math.atan2(target[1] - origin[1], target[0] - origin[0])) % FULL_TURN_DEGREES


def angle_between_degrees(first: float, second: float) -> float:
    difference: float = (first - second) % FULL_TURN_DEGREES
    return min(difference, FULL_TURN_DEGREES - difference)


def point_at(origin: Point, bearing: float, distance_world: float) -> Point:
    angle: float = math.radians(bearing)
    return origin[0] + distance_world * math.cos(angle), origin[1] + distance_world * math.sin(angle)


def _plan_closed_wobble(point_count: int, wavelength_points: float, seed: int) -> np.ndarray:
    along: np.ndarray = np.arange(point_count, dtype=np.float64)
    wobble: np.ndarray = terrain_noise.fbm_1d(along, wavelength_points, seed)
    # Close the loop smoothly: blend the noise toward its start over the outline.
    return wobble - (wobble[-1] - wobble[0]) * along / point_count


def plan_clearing_outline(centre: Point, radius_world: float, seed: int,
                          bulge_bearings: tuple[float, ...] = ()) -> district.Polygon:
    """A star-shaped clearing outline around ``centre``: seeded broad lobes, fine detail, and bulges toward
    ``bulge_bearings``."""
    rng: random.Random = random.Random(f"{seed}:clearing")
    bearings: np.ndarray = np.arange(CLEARING_OUTLINE_POINT_COUNT) * FULL_TURN_DEGREES / CLEARING_OUTLINE_POINT_COUNT
    angles: np.ndarray = np.radians(bearings)
    radius_ratios: np.ndarray = 1.0 + CLEARING_DETAIL_VARIATION_RATIO * _plan_closed_wobble(
        CLEARING_OUTLINE_POINT_COUNT, CLEARING_DETAIL_WAVELENGTH_POINTS, seed)
    for harmonic, amplitude_ratio in zip(CLEARING_LOBE_HARMONICS, CLEARING_LOBE_AMPLITUDE_RATIOS):
        jittered_ratio: float = amplitude_ratio * (1.0 + rng.uniform(-1.0, 1.0) * CLEARING_LOBE_AMPLITUDE_JITTER_RATIO)
        radius_ratios += jittered_ratio * np.cos(harmonic * angles + math.radians(rng.uniform(0.0, FULL_TURN_DEGREES)))
    for bulge_bearing in bulge_bearings:
        offsets_degrees: np.ndarray = np.array([angle_between_degrees(float(bearing), bulge_bearing) for bearing in bearings])
        radius_ratios += CLEARING_BULGE_RATIO * np.exp(-(offsets_degrees / CLEARING_BULGE_HALF_WIDTH_DEGREES) ** 2)
    radii: np.ndarray = radius_world * np.maximum(radius_ratios, MIN_CLEARING_RADIUS_RATIO)
    return tuple(point_at(centre, float(bearing), float(radius)) for bearing, radius in zip(bearings, radii))


def measure_outline_radius_world(centre: Point, outline: district.Polygon, bearing: float) -> float:
    """The distance from ``centre`` to a star-shaped ``outline`` along ``bearing``."""
    bearings: np.ndarray = np.array([bearing_degrees(centre, point) for point in outline])
    radii: np.ndarray = np.array([math.dist(centre, point) for point in outline])
    order: np.ndarray = np.argsort(bearings)
    return float(np.interp(bearing % FULL_TURN_DEGREES, bearings[order], radii[order], period=FULL_TURN_DEGREES))


def plan_fringe_patches(centre: Point, outline: district.Polygon, dressing_bearings: tuple[float, ...],
                        seed: int) -> tuple[district.Polygon, ...]:
    """Soft fringe patches of varying size straddling the clearing edge, away from the dressing clumps."""
    rng: random.Random = random.Random(f"{seed}:fringe")
    wanted: int = rng.randint(*FRINGE_PATCH_COUNT_RANGE)
    patch_bearings: np.ndarray = np.arange(FRINGE_PATCH_POINT_COUNT) * FULL_TURN_DEGREES / FRINGE_PATCH_POINT_COUNT
    patches: list[district.Polygon] = []
    for attempt in range(FRINGE_PATCH_ATTEMPTS):
        if len(patches) == wanted:
            break
        bearing: float = rng.uniform(0.0, FULL_TURN_DEGREES)
        if any(angle_between_degrees(bearing, other) < FRINGE_DRESSING_CLEARANCE_DEGREES for other in dressing_bearings):
            continue
        edge_world: float = measure_outline_radius_world(centre, outline, bearing)
        patch_centre: Point = point_at(centre, bearing, edge_world * rng.uniform(*FRINGE_PATCH_OFFSET_RATIO_RANGE))
        patch_radius_world: float = edge_world * rng.uniform(*FRINGE_PATCH_RADIUS_RATIO_RANGE)
        radius_ratios: np.ndarray = 1.0 + FRINGE_PATCH_VARIATION_RATIO * _plan_closed_wobble(
            FRINGE_PATCH_POINT_COUNT, FRINGE_PATCH_WAVELENGTH_POINTS, seed + attempt + 1)
        patches.append(tuple(point_at(patch_centre, float(patch_bearing), patch_radius_world * float(ratio))
                             for patch_bearing, ratio in zip(patch_bearings, radius_ratios)))
    return tuple(patches)


def plan_exit_bearings(approach_bearing: float, seed: int) -> tuple[float, ...]:
    """The road's bearing plus exits spread around the rest of the ring."""
    rng: random.Random = random.Random(f"{seed}:exits")
    spacing_degrees: float = FULL_TURN_DEGREES / EXIT_COUNT
    return tuple(
        (approach_bearing + index * spacing_degrees + (rng.uniform(-1.0, 1.0) * EXIT_JITTER_DEGREES if index else 0.0))
        % FULL_TURN_DEGREES
        for index in range(EXIT_COUNT)
    )


def is_in_exit_gap(bearing: float, exits: tuple[float, ...], margin_degrees: float = 0.0) -> bool:
    return any(angle_between_degrees(bearing, exit_bearing) < EXIT_GAP_HALF_DEGREES + margin_degrees for exit_bearing in exits)


def _plan_cluster_bearings(cluster_count: int, exits: tuple[float, ...], rng: random.Random) -> list[float]:
    spacing_degrees: float = FULL_TURN_DEGREES / cluster_count
    offset_degrees: float = rng.uniform(0.0, spacing_degrees)
    bearings: list[float] = []
    for index in range(cluster_count):
        bearing: float = (offset_degrees + index * spacing_degrees
                          + rng.uniform(-1.0, 1.0) * spacing_degrees * CLUSTER_JITTER_SPACING_RATIO) % FULL_TURN_DEGREES
        nearest_exit: float = min(exits, key=lambda exit_bearing: angle_between_degrees(bearing, exit_bearing))
        if is_in_exit_gap(bearing, exits, CLUSTER_HALF_ARC_DEGREES):
            # Slide the cluster to the near side of the gap so its props stay out of the exit.
            side: float = 1.0 if (bearing - nearest_exit) % FULL_TURN_DEGREES < HALF_TURN_DEGREES else -1.0
            bearing = (nearest_exit + side * (EXIT_GAP_HALF_DEGREES + CLUSTER_HALF_ARC_DEGREES)) % FULL_TURN_DEGREES
        bearings.append(bearing)
    return bearings


def _is_clear(footprint: district.Polygon, position: Point, extent_world: float, keep_outs: tuple[KeepOut, ...],
              planned: list[PlannedProp], extent: Extent) -> bool:
    min_x, min_y, max_x, max_y = extent
    is_inside_map: bool = all(min_x <= x <= max_x and min_y <= y <= max_y for x, y in footprint)
    if not is_inside_map:
        return False
    half_extent_world: float = extent_world * district.HALF_RATIO
    if any(math.dist(position, keep.centre) < keep.radius_world + half_extent_world for keep in keep_outs):
        return False
    return not any(
        math.dist(position, other.position) < PROP_CLEARANCE_WORLD + half_extent_world
        or district.intersects(footprint, other.footprint)
        for other in planned
    )




def weight_close_dressing(types: tuple[DressingType, ...], family: str) -> tuple[DressingType, ...]:
    if family != landmarks.FAMILY_URBAN:
        return types
    # Tiny antennae fit where rubble fails clearance, so boosting damage props alone still
    # leaves antennae dominant in measured placement. Retain them at a much lower weight.
    weighted: list[DressingType] = []
    for entry in types:
        multiplier: float = 1.0
        if any(part in entry.name.upper() for part in URBAN_CLOSE_DRESSING_NAME_PARTS):
            multiplier = URBAN_CLOSE_DRESSING_WEIGHT_MULTIPLIER
        elif any(part in entry.name.upper() for part in URBAN_PORTABLE_DRESSING_NAME_PARTS):
            multiplier = URBAN_PORTABLE_DRESSING_WEIGHT_RATIO
        weighted.append(replace(entry, weight=entry.weight * multiplier))
    return tuple(weighted)


def plan_close_dressing(
    centre: Point, outline: district.Polygon, structures: tuple[district.Polygon, ...],
    types: tuple[DressingType, ...], count: int, exits: tuple[float, ...],
    keep_outs: tuple[KeepOut, ...], extent: Extent, seed: int,
) -> tuple[PlannedProp, ...]:
    small_props: tuple[DressingType, ...] = tuple(
        entry for entry in types if max(entry.extent_world, entry.visual_extent_world or 0.0) <= CLOSE_DRESSING_MAX_EXTENT_WORLD)
    if not small_props or count <= 0:
        return ()
    hard_props: tuple[DressingType, ...] = tuple(entry for entry in small_props if entry.is_hard)
    soft_props: tuple[DressingType, ...] = tuple(entry for entry in small_props if not entry.is_hard)
    rng: random.Random = random.Random(f"{seed}:close-dressing")
    edges: tuple[tuple[Point, Point], ...] = tuple(edge for polygon in structures for edge in district.edges(polygon))
    lengths_world: list[float] = [math.dist(*edge) for edge in edges]
    planned: list[PlannedProp] = []
    for _ in range(count * CLOSE_DRESSING_ATTEMPTS_PER_PROP):
        if len(planned) >= count:
            break
        pool: tuple[DressingType, ...] = small_props
        if hard_props and soft_props:
            pool = hard_props if rng.random() < CLOSE_DRESSING_HARD_SHARE_RATIO else soft_props
        entry: DressingType = rng.choices(pool, weights=[item.weight for item in pool])[0]
        size_world: float = max(entry.extent_world, entry.visual_extent_world or 0.0)
        first: Point
        last: Point
        first, last = rng.choices(edges, weights=lengths_world)[0]
        along_ratio: float = rng.random()
        edge_point: Point = (first[0] + (last[0] - first[0]) * along_ratio,
                             first[1] + (last[1] - first[1]) * along_ratio)
        heading: float = bearing_degrees(first, last)
        # Rectangles have counterclockwise edges, so their outward normal points right.
        offset_world: float = rng.uniform(size_world * district.HALF_RATIO + PROP_CLEARANCE_WORLD,
                                          CLOSE_DRESSING_DISTANCE_WORLD)
        position: Point = point_at(edge_point, heading - QUARTER_TURN_DEGREES, offset_world)
        if is_in_exit_gap(bearing_degrees(centre, position), exits):
            continue
        occupied_shape: district.Footprint = entry.footprint if entry.footprint and size_world <= entry.extent_world else (
            size_world, size_world, -size_world * district.HALF_RATIO, -size_world * district.HALF_RATIO)
        footprint: district.Polygon = district.rectangle(position, heading, occupied_shape)
        if not district.contains_rectangle(outline, footprint):
            continue
        if any(district.intersects(footprint, structure) for structure in structures):
            continue
        if not _is_clear(footprint, position, size_world, keep_outs, planned, extent):
            continue
        planned.append(PlannedProp(entry.name, position, heading, footprint, len(planned) // PROPS_PER_CLUSTER))
    return tuple(planned)


def plan_dressing(
    centre: Point, outline: district.Polygon, types: tuple[DressingType, ...], count: int,
    exits: tuple[float, ...], keep_outs: tuple[KeepOut, ...], extent: Extent, seed: int,
    occupied: tuple[PlannedProp, ...] = (),
) -> tuple[PlannedProp, ...]:
    """Clusters of dressing around the clearing ``outline``, never inside an exit gap or a keep-out."""
    if not types or count <= 0:
        return ()
    rng: random.Random = random.Random(f"{seed}:dressing")
    cluster_count: int = max(1, math.ceil(count / PROPS_PER_CLUSTER))
    bearings: list[float] = _plan_cluster_bearings(cluster_count, exits, rng)
    anchors: tuple[DressingType, ...] = tuple(entry for entry in types if entry.is_anchor) or types
    planned: list[PlannedProp] = list(occupied)
    for index in range(count):
        cluster: int = index % cluster_count
        # The first rounds give every clump its anchors; later rounds mix anchors and the whole palette.
        is_anchor_round: bool = index < cluster_count * ANCHORS_PER_CLUSTER or rng.random() < ANCHOR_SHARE_RATIO
        pool: tuple[DressingType, ...] = anchors if is_anchor_round else types
        entry: DressingType = rng.choices(pool, weights=[item.weight for item in pool])[0]
        ring: tuple[float, float] = HARD_RING_RATIO if entry.is_hard else SOFT_RING_RATIO
        for _ in range(PROP_ATTEMPTS):
            bearing: float = bearings[cluster] + rng.uniform(-1.0, 1.0) * CLUSTER_HALF_ARC_DEGREES
            if is_in_exit_gap(bearing, exits):
                continue
            edge_world: float = measure_outline_radius_world(centre, outline, bearing)
            position: Point = point_at(centre, bearing, edge_world * rng.uniform(*ring))
            # Hard props follow the clearing edge like a fence line; natural props fall at random.
            heading: float = bearing + QUARTER_TURN_DEGREES if entry.is_hard else rng.uniform(0.0, FULL_TURN_DEGREES)
            size_world: float = entry.extent_world
            footprint: district.Polygon = district.rectangle(
                position, heading,
                entry.footprint or (size_world, size_world, -size_world * district.HALF_RATIO, -size_world * district.HALF_RATIO),
            )
            if not _is_clear(footprint, position, size_world, keep_outs, planned, extent):
                continue
            planned.append(PlannedProp(entry.name, position, heading, footprint, cluster + len(occupied)))
            break
    return tuple(planned[len(occupied):])


def plan_road_outline(points: tuple[Point, ...], width_world: float, seed: int) -> district.Polygon:
    """A meandering road ribbon as one polygon: left edge out, right edge back."""
    curve: np.ndarray
    arc: np.ndarray
    curve, arc = terrain_noise.meander_curve(points, width_world, ROAD_MEANDER_RATIO, seed)
    tangent: np.ndarray = np.gradient(curve, axis=0)
    normals: np.ndarray = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    half_widths: np.ndarray = width_world * district.HALF_RATIO * terrain_noise.width_factors(
        arc, width_world, ROAD_WIDTH_VARIATION_RATIO, seed)
    left: np.ndarray = curve + normals * half_widths[:, None]
    right: np.ndarray = curve - normals * half_widths[:, None]
    return tuple(map(tuple, np.concatenate((left, right[::-1])).tolist()))
