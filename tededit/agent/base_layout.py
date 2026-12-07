"""Team base layout for build_base_site: learns from the planet's shipped skirmish reference how far its team
structures stand from their base marker (the core cluster round the marker, and the outbuildings beyond it), splits a
base's structures into core and outbuildings, and plans the structures the tool places (core ones under the plate
before it is drawn, the rest after it) and the outbuilding pads and their tracks, each track routed and graded under
the climb limit back to the plate. Also learns the reference bases'
ground: texture mix per ring round the marker and base relief. Plans only; build_base_site's prepare hook reads the
reference before its undo step, and tools_sites makes every edit."""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from tededit import gameplay, headless, masking, paths, shaping, slope_map, slope_rule, terrain_noise
from tededit.agent.authoring import district, layout_planner, relief_profile, relief_raster, sites
from tededit.document import MapDocument
from tededit.agent.authoring.structure_facing import CANONICAL_TEAM_PREFIX, ExistingStructure, FacingContext, resolve_structure_heading
from tededit.templates import TemplateProvider
from tededit.terrain import sample_heights

from .layer_profiles import read_document_role
from . import census, playability, reference
from .registry import AgentContext
from .tools_terrain import RAMP_SIDE_FALLOFF_RATIO, open_planet_reference, read_generated_heaps

# A gap between two structures wider than the largest shipped structure (the heavy factory, 298 units) could hold
# another structure, so the farther one is not part of the cluster round the marker.
CORE_GAP_WORLD: float = max(max(size) for size in sites.BASE_STRUCTURE_SIZES_WORLD.values())
# The 53 team bases of the 24 shipped land skirmish maps, split at CORE_GAP_WORLD (measured 2026-11-14): core radius
# median 539; deciles of the core structures' and the outbuildings' distances from their marker. Used when no
# planet reference can be read.
SHIPPED_CORE_RADIUS_WORLD = 539.0
SHIPPED_CORE_DISTANCE_DECILES_WORLD: tuple[float, ...] = (293.0, 329.0, 362.0, 411.0, 450.0, 481.0, 526.0, 577.0, 794.0)
SHIPPED_OUTBUILDING_DISTANCE_DECILES_WORLD: tuple[float, ...] = (528.0, 627.0, 950.0, 1175.0, 1326.0, 1473.0, 1753.0,
                                                                  2024.0, 2279.0)
SHIPPED_LAYOUT_SOURCE = "shipped land skirmish cohort"
# A drawn distance moves by up to this share, so no placed structure repeats a reference distance exactly.
DISTANCE_JITTER_RATIO = 0.1
STRUCTURE_DRAW_ATTEMPTS = 4
STRUCTURE_BEARING_STEP_DEGREES = 10.0
# A structure that does not fit at its drawn distance is tried at other distances this far apart along its bearing.
SITE_DISTANCE_STEP_WORLD = 2 * shaping.CELL
# Two structures keep at least this much ground between their footprints (room for a vehicle to pass).
STRUCTURE_SPACING_WORLD = 40.0
# An outbuilding pad is a worn apron round its structure: half the plate's structure margin.
OUTBUILDING_PAD_MARGIN_WORLD = sites.PLATE_MARGIN_WORLD * 0.5
OUTBUILDING_TRACK_WIDTH_WORLD = sites.WHEEL_TRACK_WIDTH_WORLD
# A pad is levelled to its median, so a site within twice the district's unlined pad cap moves no vertex by more
# than about that cap; steeper sites would raise a visible mound. The cap holds on generated heap ground too: shipped
# bases stand on massif ground, and a pad within it levels only a heap's skirt.
MAX_OUTBUILDING_SITE_RELIEF_WORLD = 2.0 * district.MAX_UNLINED_PAD_RELIEF_WORLD
# An outbuilding's footprint may reach this far past the playable bounds, never past the map edge, while its centre
# stays this far inside them: on 13 of the 24 shipped land skirmish maps a footprint crosses the bounds (median 18.5,
# max 73 units) and every centre stands at least 71 inside.
MAX_STRUCTURE_BOUNDS_OVERHANG_WORLD = 75.0
MIN_STRUCTURE_CENTRE_INSET_WORLD = 70.0
# A levelled plate or pad grades the ground round it over this share of its radius. a 0.35 falloff with no
# edge noise left each plate a flat-topped shelf with a hard rim.
CLEARING_FALLOFF_RADIUS_RATIO = 0.6
# A plate or pad whose relief is within this is left as it stands.
CLEARING_LEVEL_TOLERANCE_WORLD = 6.0
# A plate's and a pad's graded edge is roughened this much; siting predicts a pad's grading with the same value.
CLEARING_EDGE_ROUGHNESS_RATIO = terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO
# An outbuilding's track is graded along its course at this share of the climb limit (slope_map.threshold_degrees):
# the slope rule reads vertex normals across the bed, so a bed graded right at the limit reads over it where it meets
# the old ground (route_regrade.REGRADE_TARGET_GRADE_RATIO, for the same reason).
TRACK_TARGET_GRADE_RATIO = 0.8
# The graded bed blends into the ground beside it over this run, as the ramp tool's side falloff does.
TRACK_SIDE_FALLOFF_WORLD = OUTBUILDING_TRACK_WIDTH_WORLD * RAMP_SIDE_FALLOFF_RATIO
# The bed keeps the full grade this far past the track's half width: the slope rule reads each vertex's normal from
# its neighbours, so a centre line a half cell off its vertices still reads the bed alone, not the falloff's ground.
TRACK_BED_SHOULDER_WORLD = shaping.CELL
TRACK_BED_HALF_WIDTH_WORLD = OUTBUILDING_TRACK_WIDTH_WORLD * district.HALF_RATIO + TRACK_BED_SHOULDER_WORLD
TRACK_BED_REACH_WORLD = TRACK_BED_HALF_WIDTH_WORLD + TRACK_SIDE_FALLOFF_WORLD
# A track's route prefers gentle ground, which needs less grading: a step costs its length times 1 plus this ratio
# times its slope as a share of the climb limit.
TRACK_SLOPE_COST_RATIO = 4.0
# The routed course is a staircase of cells; a moving mean over this many cells (odd) straightens it into a track.
TRACK_SMOOTHING_CELLS = 5
# The approach ring's outer edge: its radius and the cells playability probes outward from it.
APPROACH_RING_OUTER_WORLD = (playability.BASE_APPROACH_RADIUS_WORLD
                             + playability.APPROACH_RING_PROBE_CELLS * shaping.CELL)
# A siting search compares at most this many passing outbuilding sites (the first on each bearing) by the earth their
# pad and track move; comparing more only slows the search.
MAX_COMPARED_OUTBUILDING_SITES = 8

# A structure's enclosure is the share of YARD_ENCLOSURE_BEARING_COUNT bearings round it whose ray, from
# YARD_ENCLOSURE_START_WORLD out to YARD_ENCLOSURE_REACH_WORLD, meets a wall (Steep ground, relief backing) or the map
# edge, as the bases report measured it: shipped Hoth's structures stand at a median 0.68 and 0.51, an earlier run at 0.31.
YARD_ENCLOSURE_BEARING_COUNT = 72
YARD_ENCLOSURE_START_WORLD = 2 * shaping.CELL
YARD_ENCLOSURE_REACH_WORLD = 450.0
# Yard sites whose closeness to the learned enclosure and wall distance differ by less than this band count as equally
# close; then the one whose bearing from the marker lies nearer a structure already sited (within the adjacency band),
# then the least earthwork, wins.
YARD_CLOSENESS_BAND_RATIO = 0.1
# In a walled yard (SitingGround.is_walled_yard) a core type stands no nearer its marker than this percentile of the
# reference's core distances: shipped Hoth's lower quartile is 434, and from the marker out sites ranked equal left
# an earlier Hoth test's structures at 243-444, out on the floor away from the wall.
WALLED_YARD_NEAREST_CORE_PERCENT = 25.0
YARD_ADJACENCY_BAND_DEGREES = 30.0

# Base ground is learned and painted in these rings round the base marker (world units); the report measured
# shipped bases in the same rings. Plate ground beyond the last edge takes the outer ring's mix.
BASE_GROUND_RING_EDGES_WORLD: tuple[float, ...] = (0.0, 150.0, 250.0, 350.0)
# A texture over this share of a ring counts toward the ring's mix and its texture count.
BASE_GROUND_MIN_TEXTURE_SHARE_RATIO = 0.03
# Base relief is the span between these height percentiles inside the outer ring: the extremes are a structure
# pad's corner or a neighbouring hill's foot, not the base ground.
BASE_RELIEF_LOW_PERCENT = 5.0
BASE_RELIEF_HIGH_PERCENT = 95.0

_LAYOUT_CACHE: dict[tuple[int, str, str, float], BaseLayoutProfile] = {}
_GROUND_CACHE: dict[tuple[int, str, str, float], BaseGroundProfile | None] = {}


@dataclass(frozen=True)
class BaseLayoutProfile:
    """How a reference's team structures stand round their base markers: distances, not positions."""

    source: str
    core_radius_world: float
    core_distances_world: tuple[float, ...]
    outbuilding_distances_world: tuple[float, ...]
    # Suffixes after TEAM_NN_, one entry per structure of one reference team, and which stood in the core.
    structure_types: tuple[str, ...]
    core_types: frozenset[str]
    # The smallest gap over the reference's teams from the base marker to its nearest structure's footprint: how close
    # the reference lets a structure stand (Endor 24 and 93, so 24; Tatooine 170 and 199). None for the shipped cohort.
    core_marker_gap_world: float | None = None
    # Per reference structure over its teams: its enclosure (measure_enclosure_ratio, Steep as the wall) and how far
    # its centre stands from the nearest Steep vertex. Empty for the shipped cohort.
    structure_enclosures_ratio: tuple[float, ...] = ()
    structure_wall_distances_world: tuple[float, ...] = ()


@dataclass(frozen=True)
class YardWall:
    """What yard siting ranks a site by: the heights once the plate is graded, the wall on them (Steep, or relief
    backing), each vertex's distance to it, the graded plate's median height, and the reference's enclosure and wall
    distance."""

    graded_heights_world: np.ndarray
    wall: np.ndarray
    wall_distances_world: np.ndarray
    plate_level_world: float
    target_enclosure_ratio: float
    target_wall_distance_world: float
    # Where yard sites start from the marker on a walled yard (WALLED_YARD_NEAREST_CORE_PERCENT); 0 otherwise.
    nearest_site_world: float


@dataclass(frozen=True)
class GroundRing:
    """One ring of a reference's base ground, pooled over its team bases."""

    inner_world: float
    outer_world: float
    # The mean of each base's own dominant share: pooling the mixes first would understate it when the bases'
    # dominant textures differ (Tatooine: smooth sand at one base, rocky sand at the other).
    dominant_share_ratio: float
    # Texture name -> mean share over the bases (0 where a base lacks it), largest first.
    texture_shares: dict[str, float]
    mean_textures_over_min_share: float


@dataclass(frozen=True)
class BaseGroundProfile:
    """How a reference's team bases are textured and how much relief they keep."""

    source: str
    rings: tuple[GroundRing, ...]
    relief_world: float


@dataclass(frozen=True)
class GradedTrack:
    """The wheel track siting routed from an outbuilding's pad to the plate over levelable ground, to be graded under
    the climb limit (_plan_graded_track_site)."""

    # World points, pad end first; empty where the pad already meets the plate.
    points: tuple[sites.Point, ...]
    predicted_steepest_degrees: float
    earthwork_cubic_world: float


@dataclass(frozen=True)
class TeamStructure:
    objectid: int | None
    type_suffix: str
    position: sites.Point
    heading_degrees: float
    footprint: district.Polygon
    # Set on an outbuilding this build sites; None on a plate structure and on structures already on the map.
    track: GradedTrack | None = None


@dataclass(frozen=True)
class OutbuildingPad:
    structure: TeamStructure
    outline: district.Polygon
    track: district.Polygon | None
    track_target: str
    # The footprint touches relief backing and holds more relief than MAX_OUTBUILDING_SITE_RELIEF_WORLD.
    is_backing_past_relief_cap: bool
    # The track's centre line, pad end first (empty without a track), and whether build_base_site grades its bed.
    track_course: tuple[sites.Point, ...] = ()
    is_track_graded: bool = False


@dataclass(frozen=True)
class SitingGround:
    """Where build_base_site may put a structure. ``levelable_ground`` is Clear or Steep, off backing and off road
    paint: the plate or a pad levels it. ``pad_ground`` is the same with backing allowed: an outbuilding pad levels the
    heap ground inside its outline (build_pad_ground)."""

    backing: np.ndarray
    levelable_ground: np.ndarray
    pad_ground: np.ndarray
    heights_world: np.ndarray
    plate_outline: district.Polygon
    plate_area: np.ndarray
    bounds: tuple[float, float, float, float]
    other_bases: tuple[sites.Point, ...]
    keep_outs: tuple[sites.KeepOut, ...]
    exits: tuple[float, ...]
    # Each exit is a road corridor this wide from exit_start_world out to the exit probe build_base_site walks.
    exit_width_world: float
    exit_reach_world: float
    # Vehicle-crossable cells, with the grading of the pads and tracks planned so far, and the share of the base's
    # approach ring open before the build.
    approach_crossable: np.ndarray
    ring_open_share_ratio: float
    # Every pad of one build uses the build seed, so the outline a site is checked with is the one painted.
    pad_seed: int
    # The heights once the plate is graded (build_base_site grades it before any pad or track); tracks are routed,
    # fitted and judged on them. None: the plate is not graded.
    graded_heights_world: np.ndarray | None = None
    # How far from the marker the exit corridors begin: the reference's core radius (never past the plate's edge),
    # whose structures stand on the paved plate that vehicles cross round them. From the marker itself, three
    # corridors closed every core site on an earlier forest test (Endor's Command Center stands 164 world units from its marker);
    # from 182 the Command Center stood 113-137 out with all three exits and approaches kept.
    exit_start_world: float = 0.0
    # Set when the reference's core radius is past the plate's capped reach:
    # its core types then stand round the plate as a yard, each on a levelled pad out to this distance from the marker
    # (_try_yard_site). None: core types stand on the plate (plan_core_structures).
    yard_reach_world: float | None = None
    # The planet reference's yards are walled, so relief levelled this base's yard floor with the plate on it
    # (relief_generator.seat_wrap): a yard pad may then overlap the plate. Off the plate, the 210-unit ring between
    # an earlier Hoth test's 350 plate and its 560 wall held no Heavy Vehicle Factory, Barracks or Command Center pad.
    is_walled_yard: bool = False


@dataclass(frozen=True)
class CorePlate:
    """The plate build_base_site draws round its marker once the core structures stand. ``footprints`` are the
    structures and build pads already on it; ``fitting_bounds`` are the playable bounds less the clearing falloff;
    ``bare_cut_cells`` and ``bare_graded_ring_open_share_ratio`` are the relief backing the plate cuts and the
    approach ring it leaves open (measure_graded_ring_open_share_ratio) before any structure is planned."""

    radius_world: float
    falloff_world: float
    footprints: tuple[district.Polygon, ...]
    fitting_bounds: tuple[float, float, float, float]
    bare_cut_cells: int
    bare_graded_ring_open_share_ratio: float
    seed: int


def count_core_members(sorted_distances_world: list[float]) -> int:
    """How many of a team's structures (nearest first) stand in the cluster round its marker."""
    count: int = 1
    while count < len(sorted_distances_world) and (
            sorted_distances_world[count] - sorted_distances_world[count - 1] <= CORE_GAP_WORLD):
        count += 1
    return count


def read_team_structures(document: MapDocument, provider: TemplateProvider, team: int) -> tuple[TeamStructure, ...]:
    """The team's placed structures of the shipped structure types (build pads excluded), wherever they stand."""
    prefix: str = f"TEAM_{team:02d}_"
    structures: list[TeamStructure] = []
    for placed in document.objects:
        name: str = provider.type_name(placed).upper()
        suffix: str = name.removeprefix(prefix)
        is_structure: bool = (name.startswith(prefix) and suffix in sites.BASE_STRUCTURE_SIZES_WORLD
                              and suffix != sites.BUILD_PAD_NAME_SUFFIX)
        if not is_structure:
            continue
        position: sites.Point = (float(placed.position[0]), float(placed.position[1]))
        heading_degrees: float = float(placed.rotation[2])
        structures.append(TeamStructure(placed.objectid, suffix, position, heading_degrees,
                                        plan_structure_footprint(suffix, position, heading_degrees)))
    return tuple(structures)


def plan_structure_footprint(suffix: str, position: sites.Point, heading_degrees: float) -> district.Polygon:
    width_world: float
    depth_world: float
    width_world, depth_world = sites.BASE_STRUCTURE_SIZES_WORLD[suffix]
    return district.rectangle(position, heading_degrees, (width_world, depth_world, -width_world * district.HALF_RATIO,
                                                          -depth_world * district.HALF_RATIO))


def measure_base_layout(source: str, document: MapDocument, provider: TemplateProvider) -> BaseLayoutProfile:
    report: gameplay.MarkerReport = gameplay.marker_report(document, provider)
    core_radii_world: list[float] = []
    core_marker_gaps_world: list[float] = []
    core_distances_world: list[float] = []
    outbuilding_distances_world: list[float] = []
    core_votes: Counter[str] = Counter()
    type_votes: Counter[str] = Counter()
    team_type_lists: list[tuple[str, ...]] = []
    enclosures_ratio: list[float] = []
    wall_distances_world: list[float] = []
    steep: np.ndarray = slope_rule.steep_plane_world(document.heights.astype(np.float64) * document.height_scale)
    steep_distances_world: np.ndarray = measure_wall_distances_world(steep)
    for row in report.rows:
        if row.kind is not gameplay.Kind.START or row.team is None:
            continue
        marker: sites.Point = (float(row.position[0]), float(row.position[1]))
        structures: tuple[TeamStructure, ...] = read_team_structures(document, provider, row.team)
        measured: list[tuple[float, str]] = sorted(
            (math.dist(marker, structure.position), structure.type_suffix) for structure in structures)
        if not measured:
            continue
        enclosures_ratio.extend(measure_enclosure_ratio(steep, structure.position) for structure in structures)
        wall_distances_world.extend(_read_vertex_value(steep_distances_world, structure.position)
                                    for structure in structures)
        core_marker_gaps_world.append(min(_measure_point_gap_world(structure.footprint, marker)
                                          for structure in structures))
        core_count: int = count_core_members([distance for distance, _ in measured])
        core_radii_world.append(measured[core_count - 1][0])
        core_distances_world.extend(distance for distance, _ in measured[:core_count])
        outbuilding_distances_world.extend(distance for distance, _ in measured[core_count:])
        core_votes.update(suffix for _, suffix in measured[:core_count])
        type_votes.update(suffix for _, suffix in measured)
        team_type_lists.append(tuple(suffix for _, suffix in measured))
    if not core_radii_world:
        return read_shipped_layout()
    # A type is a core type when it stood in the core on at least half of the reference's teams.
    core_types: frozenset[str] = frozenset(suffix for suffix, votes in type_votes.items()
                                           if core_votes[suffix] * 2 >= votes)
    return BaseLayoutProfile(source, float(np.median(core_radii_world)),
                             tuple(sorted(core_distances_world)), tuple(sorted(outbuilding_distances_world)),
                             tuple(sorted(team_type_lists[0])), core_types, min(core_marker_gaps_world),
                             tuple(enclosures_ratio), tuple(wall_distances_world))


def measure_enclosure_ratio(wall: np.ndarray, centre: sites.Point) -> float:
    """The share of YARD_ENCLOSURE_BEARING_COUNT bearings round ``centre`` whose ray meets ``wall`` or the map edge
    between YARD_ENCLOSURE_START_WORLD and YARD_ENCLOSURE_REACH_WORLD."""
    bearings_radians: np.ndarray = np.radians(
        np.arange(YARD_ENCLOSURE_BEARING_COUNT) * sites.FULL_TURN_DEGREES / YARD_ENCLOSURE_BEARING_COUNT)[:, None]
    steps_world: np.ndarray = np.arange(YARD_ENCLOSURE_START_WORLD, YARD_ENCLOSURE_REACH_WORLD, shaping.CELL)[None, :]
    rows: np.ndarray = np.rint((centre[1] + steps_world * np.sin(bearings_radians)) / shaping.CELL).astype(int)
    columns: np.ndarray = np.rint((centre[0] + steps_world * np.cos(bearings_radians)) / shaping.CELL).astype(int)
    is_on_map: np.ndarray = (rows >= 0) & (rows < wall.shape[0]) & (columns >= 0) & (columns < wall.shape[1])
    is_walled: np.ndarray = ~is_on_map
    is_walled[is_on_map] = wall[rows[is_on_map], columns[is_on_map]]
    return float(np.mean(is_walled.any(axis=1)))


def measure_wall_distances_world(wall: np.ndarray) -> np.ndarray:
    """Each vertex's distance to the nearest wall vertex; infinite on a map without one."""
    return relief_raster.measure_distance_cells(wall) * shaping.CELL


def _read_vertex_value(plane: np.ndarray, point: sites.Point) -> float:
    row: int = min(max(round(point[1] / shaping.CELL), 0), plane.shape[0] - 1)
    column: int = min(max(round(point[0] / shaping.CELL), 0), plane.shape[1] - 1)
    return float(plane[row, column])


def read_shipped_layout() -> BaseLayoutProfile:
    structure_types: tuple[str, ...] = tuple(sorted(suffix for suffix in sites.BASE_STRUCTURE_SIZES_WORLD
                                                    if suffix != sites.BUILD_PAD_NAME_SUFFIX))
    return BaseLayoutProfile(SHIPPED_LAYOUT_SOURCE, SHIPPED_CORE_RADIUS_WORLD, SHIPPED_CORE_DISTANCE_DECILES_WORLD,
                             SHIPPED_OUTBUILDING_DISTANCE_DECILES_WORLD, structure_types, frozenset(structure_types))


def read_reference_base_layout(context: AgentContext, planet: str | None) -> BaseLayoutProfile:
    """The planet reference's layout, read before build_base_site opens its undo step (reference maps cannot load
    inside one); the shipped cohort's when no reference can be read."""
    key: tuple[int, str, str, float] | None = _measure_reference_base(context, planet)
    return read_shipped_layout() if key is None else _LAYOUT_CACHE[key]


def read_reference_base_ground(context: AgentContext, planet: str | None) -> BaseGroundProfile | None:
    """The planet reference's base ground, read like its layout; None when no reference can be read."""
    key: tuple[int, str, str, float] | None = _measure_reference_base(context, planet)
    return None if key is None else _GROUND_CACHE[key]


def _measure_reference_base(context: AgentContext, planet: str | None) -> tuple[int, str, str, float] | None:
    """Opens the planet reference once and caches its layout and base ground; returns the cache key, or None when
    no reference can be read."""
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key in _LAYOUT_CACHE:
        return key
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, role, side_world=side_world)
    if found is None:
        return None
    stock: headless.Game = reference.stock_context(context.game)
    provider: TemplateProvider = headless.provider_for(found[1], stock)
    _LAYOUT_CACHE[key] = measure_base_layout(found[0], found[1], provider)
    _GROUND_CACHE[key] = measure_base_ground(found[0], found[1], provider)
    return key


def measure_base_ground(source: str, document: MapDocument, provider: TemplateProvider) -> BaseGroundProfile | None:
    """Each team base's texture shares per ring of BASE_GROUND_RING_EDGES_WORLD, pooled over the bases, and the
    median base relief; None on a map without team bases or textures."""
    if document.layers is None:
        return None
    names: tuple[str, ...] = tuple(document.layer_names or ())
    layers: np.ndarray = sites.canonical_texture_layers(np.asarray(document.layers), names)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    assert layers.shape == heights_world.shape, "texture layers and heights must share the vertex grid"
    rows_world: np.ndarray
    columns_world: np.ndarray
    rows_world, columns_world = np.indices(layers.shape, dtype=np.float64) * shaping.CELL
    ring_bounds: list[tuple[float, float]] = list(zip(BASE_GROUND_RING_EDGES_WORLD, BASE_GROUND_RING_EDGES_WORLD[1:]))
    base_ring_shares: list[list[dict[str, float]]] = [[] for _ in ring_bounds]
    reliefs_world: list[float] = []
    report: gameplay.MarkerReport = gameplay.marker_report(document, provider)
    for row in report.rows:
        if row.kind is not gameplay.Kind.START or row.team is None:
            continue
        distances_world: np.ndarray = np.hypot(columns_world - row.position[0], rows_world - row.position[1])
        for index, (inner_world, outer_world) in enumerate(ring_bounds):
            ring: np.ndarray = (distances_world >= inner_world) & (distances_world < outer_world)
            base_ring_shares[index].append(_measure_texture_shares(layers[ring], names))
        disc_heights_world: np.ndarray = heights_world[distances_world < BASE_GROUND_RING_EDGES_WORLD[-1]]
        reliefs_world.append(float(np.percentile(disc_heights_world, BASE_RELIEF_HIGH_PERCENT)
                                   - np.percentile(disc_heights_world, BASE_RELIEF_LOW_PERCENT)))
    if not reliefs_world:
        return None
    rings: tuple[GroundRing, ...] = tuple(_pool_ground_ring(inner_world, outer_world, shares)
                                          for (inner_world, outer_world), shares in zip(ring_bounds, base_ring_shares))
    return BaseGroundProfile(source, rings, float(np.median(reliefs_world)))


def _measure_texture_shares(ring_layers: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    counts: np.ndarray = np.bincount(ring_layers, minlength=len(names))
    total: int = max(1, int(counts.sum()))
    return {names[slot]: float(counts[slot]) / total for slot in np.flatnonzero(counts).tolist()}


def _pool_ground_ring(inner_world: float, outer_world: float, base_shares: list[dict[str, float]]) -> GroundRing:
    base_count: int = len(base_shares)
    pooled: Counter[str] = Counter()
    for shares in base_shares:
        pooled.update(shares)
    mean_shares: dict[str, float] = {name: total / base_count for name, total in pooled.most_common()}
    dominant_share_ratio: float = float(np.mean([max(shares.values(), default=0.0) for shares in base_shares]))
    textures_over_min_share: float = float(np.mean([
        sum(share > BASE_GROUND_MIN_TEXTURE_SHARE_RATIO for share in shares.values()) for shares in base_shares]))
    return GroundRing(inner_world, outer_world, dominant_share_ratio, mean_shares, textures_over_min_share)


def read_backing_cells(document: MapDocument) -> np.ndarray:
    """Relief's generated massif cells; on a map reopened since relief, the massifs measured as relief defines them."""
    heaps: np.ndarray | None = read_generated_heaps(document)
    if heaps is not None:
        return heaps
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return relief_profile.find_massifs(heights_world, census.build_relief_region(document))


def measure_padded_reach_world(centre: sites.Point, structures: tuple[TeamStructure, ...]) -> float:
    """How far from ``centre`` the structures reach with the plate's margin round them."""
    footprints: tuple[district.Polygon, ...] = tuple(structure.footprint for structure in structures)
    return sites.measure_structure_overreach_world(centre, footprints, 0.0)


def is_on_plate(centre: sites.Point, structure: TeamStructure, radius_world: float) -> bool:
    """A core structure: under the plate's capped reach at ``radius_world``. The learned core radius sizes the plate;
    a farther structure that still fits under it stands on it too, rather than on a pad overlapping the plate."""
    return sites.measure_structure_overreach_world(centre, (structure.footprint,), radius_world) <= 0


def _measure_half_diagonal_world(suffix: str) -> float:
    return math.hypot(*sites.BASE_STRUCTURE_SIZES_WORLD[suffix]) * district.HALF_RATIO


def plan_outbuilding_pad(structure: TeamStructure, plate_outline: district.Polygon,
                         roads: tuple[tuple[str, np.ndarray], ...], backing: np.ndarray, heights_world: np.ndarray,
                         seed: int) -> OutbuildingPad:
    """A small worn pad round an outbuilding and a wheel track from it: the graded track siting routed to the plate,
    or for a structure already on the map, a straight one to the nearer of the plate edge and a road. Backing under
    the footprint is flagged only where the footprint's own relief passes the cap siting keeps for a whole pad
    (MAX_OUTBUILDING_SITE_RELIEF_WORLD): siting puts pads on backing on purpose and levelling flattens the backing
    inside them. The footprint, not
    the pad, is measured: a rebuild's pad outline (another seed) reaches past the earlier levelled pad onto the heap
   ."""
    pad_radius_world: float = _measure_half_diagonal_world(structure.type_suffix) + OUTBUILDING_PAD_MARGIN_WORLD
    outline: district.Polygon = sites.plan_clearing_outline(structure.position, pad_radius_world, seed)
    footprint_cells: np.ndarray = masking.polygon_plane(structure.footprint, backing.shape)
    is_backing_past_relief_cap: bool = (
        bool((footprint_cells & backing).any())
        and float(np.ptp(heights_world[footprint_cells])) > MAX_OUTBUILDING_SITE_RELIEF_WORLD)
    if structure.track is not None:
        course: tuple[sites.Point, ...] = structure.track.points
        if not course:
            return OutbuildingPad(structure, outline, None, "the plate", is_backing_past_relief_cap)
        return OutbuildingPad(structure, outline, sites.plan_road_outline(course, OUTBUILDING_TRACK_WIDTH_WORLD, seed),
                              "the plate", is_backing_past_relief_cap, course, is_track_graded=True)
    targets: list[tuple[str, sites.Point]] = [("the plate", point) for point in plate_outline]
    for name, samples in roads:
        targets.extend((f"path {name}", (float(x), float(y))) for x, y in samples)
    target_name: str
    target: sites.Point
    target_name, target = min(targets, key=lambda item: math.dist(item[1], structure.position))
    bearing: float = sites.bearing_degrees(structure.position, target)
    edge_world: float = sites.measure_outline_radius_world(structure.position, outline, bearing)
    # A pad within a track's width of its target already meets it; a shorter track has no length to draw.
    if math.dist(structure.position, target) <= edge_world + OUTBUILDING_TRACK_WIDTH_WORLD:
        return OutbuildingPad(structure, outline, None, target_name, is_backing_past_relief_cap)
    start: sites.Point = sites.point_at(structure.position, bearing, edge_world)
    track: district.Polygon = sites.plan_road_outline((start, target), OUTBUILDING_TRACK_WIDTH_WORLD, seed)
    return OutbuildingPad(structure, outline, track, target_name, is_backing_past_relief_cap, (start, target))


def build_levelable_ground(document: MapDocument, backing: np.ndarray, road_paint: np.ndarray) -> np.ndarray:
    """Clear or Steep vertices off relief's backing and off stored road paint: where a new structure may stand once
    its plate or pad is levelled. Steep counts because levelling resets it: on an earlier run desert fine relief, a Clear-only
    rule left 33 of 1800 scanned pad sites round a base (a pad that would open the approach ring is refused apart,
    _changes_base_approaches)."""
    return build_pad_ground(document, road_paint) & ~backing


def build_pad_ground(document: MapDocument, road_paint: np.ndarray) -> np.ndarray:
    """Clear or Steep vertices off stored road paint, relief's backing included: where an outbuilding pad may be
    levelled. banning every generated heap cell, low skirts included, left the Heavy Vehicle Factory no
    site at either base; the pad's relief cap keeps a pad off a heap's flank (MAX_OUTBUILDING_SITE_RELIEF_WORLD)."""
    passability: np.ndarray = np.asarray(document.passability)
    return np.isin(passability, (slope_rule.CLEAR, slope_rule.STEEP)) & ~road_paint


def _order_largest_first(suffixes: Iterable[str]) -> list[str]:
    """Largest structure first, so the hardest to fit picks its site before smaller ones take the ground."""
    return sorted(suffixes, key=lambda suffix: (-_measure_half_diagonal_world(suffix), suffix))


def _is_core_type(profile: BaseLayoutProfile, suffix: str) -> bool:
    return suffix in profile.core_types or not profile.outbuilding_distances_world


def _draw_distance_world(profile: BaseLayoutProfile, suffix: str, rng: random.Random) -> float:
    distances: tuple[float, ...] = (profile.core_distances_world if _is_core_type(profile, suffix)
                                    else profile.outbuilding_distances_world)
    return rng.choice(distances) * (1.0 + rng.uniform(-DISTANCE_JITTER_RATIO, DISTANCE_JITTER_RATIO))


def _is_inside_bounds(footprint: district.Polygon, bounds: tuple[float, float, float, float]) -> bool:
    xmin, ymin, xmax, ymax = bounds
    return all(xmin <= x <= xmax and ymin <= y <= ymax for x, y in footprint)


def _measure_point_gap_world(polygon: district.Polygon, point: sites.Point) -> float:
    """The distance from ``point`` to the polygon's outline; 0 inside it."""
    if district.contains_point(polygon, point):
        return 0.0
    return min(district.distance(point, first, second) for first, second in district.edges(polygon))


def _measure_footprint_gap_world(first: district.Polygon, second: district.Polygon) -> float:
    """The shortest distance between two convex footprints; 0 when they touch or overlap."""
    if district.contains_point(first, second[0]):
        return 0.0
    return min(_measure_segment_gap_world(second, start, end) for start, end in district.edges(first))


def _is_spaced(structure: TeamStructure, ground: SitingGround, taken: list[TeamStructure]) -> bool:
    """Keep-outs clear of the footprint, and every other structure's footprint at least STRUCTURE_SPACING_WORLD
    away. Measured on footprints, not circles round them: a circle held a Command Center 233 units from its own
    marker, beyond the reach a radius-390 plate allows, where its footprint needs only 177 to 203."""
    if any(_measure_point_gap_world(structure.footprint, keep.centre) < keep.radius_world for keep in ground.keep_outs):
        return False
    return all(_measure_footprint_gap_world(structure.footprint, other.footprint) >= STRUCTURE_SPACING_WORLD
               for other in taken)


def _is_good_plate_site(structure: TeamStructure, ground: SitingGround) -> bool:
    """Wholly inside the plate outline and off backing; the plate levels and paves the rest."""
    if not all(district.contains_point(ground.plate_outline, corner) for corner in structure.footprint):
        return False
    cells: np.ndarray = masking.polygon_plane(structure.footprint, ground.backing.shape)
    return not bool((cells & ground.backing).any())


def _fits_outbuilding_bounds(structure: TeamStructure, ground: SitingGround) -> bool:
    """The centre at least MIN_STRUCTURE_CENTRE_INSET_WORLD inside the playable bounds, and the footprint within
    MAX_STRUCTURE_BOUNDS_OVERHANG_WORLD past them and on the map."""
    xmin, ymin, xmax, ymax = ground.bounds
    x, y = structure.position
    inset_world: float = MIN_STRUCTURE_CENTRE_INSET_WORLD
    is_centre_inside: bool = (xmin + inset_world <= x <= xmax - inset_world
                              and ymin + inset_world <= y <= ymax - inset_world)
    if not is_centre_inside:
        return False
    rows: int
    columns: int
    rows, columns = ground.heights_world.shape
    overhang_world: float = MAX_STRUCTURE_BOUNDS_OVERHANG_WORLD
    reach: tuple[float, float, float, float] = (max(0.0, xmin - overhang_world), max(0.0, ymin - overhang_world),
                                                min((columns - 1) * shaping.CELL, xmax + overhang_world),
                                                min((rows - 1) * shaping.CELL, ymax + overhang_world))
    return _is_inside_bounds(structure.footprint, reach)


def _is_good_outbuilding_site(structure: TeamStructure, ground: SitingGround, base_position: sites.Point,
                              can_share_plate: bool = False) -> bool:
    """Off the plate (unless can_share_plate), within the bounds' overhang (_fits_outbuilding_bounds), on pad ground
    within the pad's relief cap and nearer its own base marker than any other. Its track and the approach ring are
    judged apart (_plan_graded_track_site)."""
    is_own_side: bool = all(math.dist(structure.position, base_position) < math.dist(structure.position, other)
                            for other in ground.other_bases)
    if not is_own_side or not _fits_outbuilding_bounds(structure, ground):
        return False
    pad: np.ndarray = masking.polygon_plane(_plan_pad_outline(structure, ground), ground.pad_ground.shape)
    is_off_plate: bool = can_share_plate or not (pad & ground.plate_area).any()
    is_open: bool = bool(pad.any()) and is_off_plate and bool(ground.pad_ground[pad].all())
    return is_open and float(np.ptp(ground.heights_world[pad])) <= MAX_OUTBUILDING_SITE_RELIEF_WORLD


def _plan_pad_outline(structure: TeamStructure, ground: SitingGround) -> district.Polygon:
    return _plan_pad_outline_at(structure.type_suffix, structure.position, ground.pad_seed)


def _plan_pad_outline_at(suffix: str, position: sites.Point, pad_seed: int) -> district.Polygon:
    pad_radius_world: float = _measure_half_diagonal_world(suffix) + OUTBUILDING_PAD_MARGIN_WORLD
    return sites.plan_clearing_outline(position, pad_radius_world, pad_seed)


def _plan_pad_graded_cells(structure: TeamStructure, ground: SitingGround) -> np.ndarray:
    """The cells levelling the structure's pad may turn crossable, as build_base_site levels it: the pad and a
    falloff of CLEARING_FALLOFF_RADIUS_RATIO of the outline's reach, backing beyond the pad held; none for a pad within
    CLEARING_LEVEL_TOLERANCE_WORLD, which is not levelled. An upper bound: re-judging the slope of the smooth
    falloff missed its rough edge and let an earlier forest test #67's pads open the ring (0.60 against 0.57). The structure's
    own footprint is left out, since no vehicle crosses it: counting it refused every an earlier desert test #88 Heavy Vehicle
    Factory site by one or two ring samples."""
    outline: district.Polygon = _plan_pad_outline(structure, ground)
    pad: np.ndarray = masking.polygon_plane(outline, ground.backing.shape)
    if float(np.ptp(ground.heights_world[pad])) <= CLEARING_LEVEL_TOLERANCE_WORLD:
        return np.zeros_like(pad)
    reach_world: float = max(math.dist(structure.position, point) for point in outline)
    falloff_cells: int = round(reach_world * CLEARING_FALLOFF_RADIUS_RATIO / shaping.CELL)
    footprint: np.ndarray = masking.polygon_plane(structure.footprint, pad.shape)
    return relief_raster.grow_mask(pad, falloff_cells) & ~(ground.backing & ~pad) & ~footprint


@dataclass(frozen=True, eq=False)
class SiteCrossing:
    """The ground crossable once an outbuilding is built, its footprint blocked, read two ways. ``most_open`` takes
    every cell its pad and track grading touch as crossable: an upper bound, since an earlier forest test #67's rough pad falloff
    opened the ring where a smooth prediction did not. ``expected`` reads every cell whose slope the grading changes
    from a prediction of it (_predict_built_heights_world): crossable where it could be crossed or levelled before and
    stays off Steep. On an earlier run desert, Team_00's Heavy Vehicle Factory pad cut its falloff 21 units into an approach
    and split it in two, which only ``expected`` sees."""

    most_open: np.ndarray
    expected: np.ndarray


def _changes_base_approaches(crossing: SiteCrossing, ground: SitingGround, base_position: sites.Point) -> bool:
    """Whether the built site, read either way (SiteCrossing), gains or loses the base an approach against the sites
    already planned (a lost one: two openings merged, or one closed by a structure or a cut), or opens its ring past
    playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO. an earlier forest test #67's five pads levelled Steep on the ring and opened it
    from 0.57 to 0.65, cutting 4 approaches to 2. Widening an approach the base has is allowed: on an earlier run desert, the
    levelled pads Team_01's pocket held for its Heavy Vehicle Factory widened one (ring 0.29 to 0.46, 2 approaches
    either way)."""
    # The team only labels the measurement; the ring is read round base_position.
    before: playability.BaseApproach = playability.measure_base_approach(ground.approach_crossable, team=0,
                                                                         base_world=base_position)
    most_open: playability.BaseApproach = playability.measure_base_approach(crossing.most_open, team=0,
                                                                            base_world=base_position)
    expected: playability.BaseApproach = playability.measure_base_approach(crossing.expected, team=0,
                                                                           base_world=base_position)
    max_share_ratio: float = max(playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO, ground.ring_open_share_ratio)
    is_count_kept: bool = most_open.approach_count == before.approach_count == expected.approach_count
    return not is_count_kept or most_open.approach_ring_open_share > max_share_ratio


def _plan_site_crossing(structure: TeamStructure, ground: SitingGround) -> SiteCrossing:
    """The site read both ways (SiteCrossing), its footprint blocked (a Heavy Vehicle Factory on the
    approach ring closed an approach)."""
    graded: np.ndarray = _plan_pad_graded_cells(structure, ground)
    if structure.track is not None and structure.track.points:
        graded |= plan_track_bed_cells(structure.track.points, ground.backing)
    footprint: np.ndarray = masking.polygon_plane(structure.footprint, graded.shape)
    most_open: np.ndarray = (ground.approach_crossable | graded) & ~footprint
    built_world: np.ndarray = _predict_built_heights_world(structure, ground)
    # A vertex's slope reads its neighbours, so a moved vertex changes the slope one cell round it.
    is_reshaped: np.ndarray = relief_raster.grow_mask(built_world != _read_track_heights_world(ground), 1)
    pad: np.ndarray = masking.polygon_plane(_plan_pad_outline(structure, ground), graded.shape)
    could_cross: np.ndarray = ground.approach_crossable | ground.levelable_ground | (ground.pad_ground & pad)
    expected: np.ndarray = np.where(is_reshaped, could_cross & ~_find_steep_vertices(built_world, is_reshaped),
                                    ground.approach_crossable) & ~footprint
    return SiteCrossing(most_open, expected)


def _find_steep_vertices(heights_world: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Where in ``region`` Reset Passability writes Steep on these heights (slope_rule.steep_plane), not merely where
    the slope is past the climb limit: the rule quantises normals near the limit, so on an earlier run desert vertices of 12 to
    16 degrees in a pad's falloff read Steep and split an approach. Read over the region's bounding box and a
    one-vertex halo, since a vertex's normal reads only its neighbours: over the whole map it took 0.8 s a candidate
   ."""
    steep: np.ndarray = np.zeros(region.shape, dtype=bool)
    region_rows: np.ndarray
    region_columns: np.ndarray
    region_rows, region_columns = np.nonzero(region)
    if not region_rows.size:
        return steep
    rows: slice = slice(max(0, int(region_rows.min()) - 1), int(region_rows.max()) + 2)
    columns: slice = slice(max(0, int(region_columns.min()) - 1), int(region_columns.max()) + 2)
    # slope_rule has no world-unit steep_plane; this converts to kernel units as slope_plane_world does.
    height_scale: float = float(slope_rule._constants()[0])
    steep[rows, columns] = slope_rule.steep_plane(heights_world[rows, columns] / height_scale) & region[rows, columns]
    return steep


def _predict_built_heights_world(structure: TeamStructure, ground: SitingGround) -> np.ndarray:
    """The heights once the plate is graded, the outbuilding's pad levelled with its rough falloff as build_base_site
    grades it (the build seed, backing held) and its track graded. The routes and water that grading also holds are
    left out."""
    heights_world: np.ndarray = _read_track_heights_world(ground)
    built_world: np.ndarray = heights_world.copy()
    outline: district.Polygon = _plan_pad_outline(structure, ground)
    pad: np.ndarray = masking.polygon_plane(outline, heights_world.shape)
    pad_level_world: float = float(np.median(heights_world[pad]))
    if float(np.ptp(heights_world[pad])) > CLEARING_LEVEL_TOLERANCE_WORLD:
        reach_world: float = max(math.dist(structure.position, point) for point in outline)
        spec: shaping.PlateauSpec = shaping.PlateauSpec(outline, pad_level_world,
                                                        reach_world * CLEARING_FALLOFF_RADIUS_RATIO, "both")
        pad_window: shaping.Window | None = terrain_noise.rough_plateau_window(
            spec, heights_world.shape, CLEARING_EDGE_ROUGHNESS_RATIO, ground.pad_seed)
        assert pad_window is not None, "a pad with relief has vertices on the map"
        # Levelling holds relief backing beyond the pad and levels the heap ground inside it
        # (tools_sites._level_outbuilding_pads).
        is_held: np.ndarray = (ground.backing & ~pad)[pad_window.rows, pad_window.cols]
        weight: np.ndarray = np.where(is_held, 0.0, pad_window.weight)
        region_world: np.ndarray = built_world[pad_window.rows, pad_window.cols]
        built_world[pad_window.rows, pad_window.cols] = region_world + (pad_level_world - region_world) * weight
    if structure.track is not None and structure.track.points:
        plate_end: np.ndarray = np.asarray(structure.track.points[-1:])
        plate_level_world: float = float(sample_heights(built_world, plate_end[:, 0], plate_end[:, 1])[0])
        window: shaping.Window | None = plan_track_window(structure.track.points, built_world, pad_level_world,
                                                          plate_level_world, ground.backing)
        assert window is not None, "siting planned this track's bed on the map"
        bed_world: np.ndarray = built_world[window.rows, window.cols]
        built_world[window.rows, window.cols] = bed_world + (window.target - bed_world) * window.weight
    return built_world


def _measure_track_grade_ratio() -> float:
    """The rise per unit run a graded track bed climbs at most."""
    return math.tan(math.radians(slope_map.threshold_degrees())) * TRACK_TARGET_GRADE_RATIO


def _find_closed_ring_cells(ground: SitingGround, base_position: sites.Point) -> np.ndarray:
    """The approach ring's probe band (from a cell inside playability.BASE_APPROACH_RADIUS_WORLD out over its probe
    cells) where vehicles cannot cross now, grown by a track bed's reach: a track kept off these crosses the ring only
    through an approach the base already has."""
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(ground.approach_crossable.shape)
    distances_world: np.ndarray = np.hypot(columns * shaping.CELL - base_position[0],
                                           rows * shaping.CELL - base_position[1])
    inner_world: float = playability.BASE_APPROACH_RADIUS_WORLD - shaping.CELL
    outer_world: float = APPROACH_RING_OUTER_WORLD
    is_closed_band: np.ndarray = ((distances_world >= inner_world) & (distances_world <= outer_world)
                                  & ~ground.approach_crossable)
    return relief_raster.grow_mask(is_closed_band, math.ceil(TRACK_BED_REACH_WORLD / shaping.CELL))


def _measure_track_field(ground: SitingGround, base_position: sites.Point,
                         taken: list[TeamStructure]) -> layout_planner.WalkField:
    """The least-cost routes from the plate to every cell a track bed may be graded over: levelable ground, off the
    structures already sited and off the closed stretches of the approach ring (_find_closed_ring_cells)."""
    slope_degrees: np.ndarray = slope_rule.slope_plane_world(_read_track_heights_world(ground))
    cost: np.ndarray = 1.0 + TRACK_SLOPE_COST_RATIO * slope_degrees / slope_map.threshold_degrees()
    blocked: np.ndarray = ~ground.levelable_ground | _find_closed_ring_cells(ground, base_position)
    for other in taken:
        blocked |= masking.polygon_plane(other.footprint, blocked.shape)
    starts: list[layout_planner.TravelStart] = [layout_planner.TravelStart((int(row), int(column)), 0.0, 0.0)
                                                for row, column in np.argwhere(ground.plate_area)]
    return layout_planner.measure_travel_world(cost, blocked, starts)


def _trace_track_course(pad: np.ndarray, field: layout_planner.WalkField) -> tuple[sites.Point, ...] | None:
    """The routed course from the pad cell the plate reaches first back to the plate, pad end first; None when no
    route reaches the pad, and empty when the pad lies within a track's width of the plate (it meets it already)."""
    # length_world counts the planner's coarse steps, not this grid's cells, but orders the pad's cells all the same.
    walk_lengths: np.ndarray = np.where(pad & (field.start_index >= 0), field.length_world, np.inf)
    if not np.isfinite(walk_lengths).any():
        return None
    row: int
    column: int
    row, column = (int(index) for index in np.unravel_index(np.argmin(walk_lengths), walk_lengths.shape))
    cells: tuple[tuple[int, int], ...] = field.trace((row, column))[::-1]
    if (len(cells) - 1) * shaping.CELL <= OUTBUILDING_TRACK_WIDTH_WORLD:
        return ()
    return _smooth_course(cells)


def _smooth_course(cells: tuple[tuple[int, int], ...]) -> tuple[sites.Point, ...]:
    """The cells' world points under a moving mean of TRACK_SMOOTHING_CELLS, the two ends kept where they are."""
    points: np.ndarray = np.array([(column * shaping.CELL, row * shaping.CELL) for row, column in cells])
    half_cells: int = TRACK_SMOOTHING_CELLS // 2
    padded: np.ndarray = np.concatenate((np.repeat(points[:1], half_cells, axis=0), points,
                                         np.repeat(points[-1:], half_cells, axis=0)))
    kernel: np.ndarray = np.full(TRACK_SMOOTHING_CELLS, 1.0 / TRACK_SMOOTHING_CELLS)
    smoothed: np.ndarray = np.column_stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in (0, 1)])
    smoothed[0], smoothed[-1] = points[0], points[-1]
    return tuple((float(x), float(y)) for x, y in smoothed)


def _measure_course_arc_world(course: tuple[sites.Point, ...]) -> np.ndarray:
    """The distance along the course to each of its points."""
    steps_world: np.ndarray = np.hypot(*np.diff(np.asarray(course), axis=0).T)
    return np.concatenate(([0.0], np.cumsum(steps_world)))


def fit_track_profile_world(arc_world: np.ndarray, ground_world: np.ndarray, start_world: float,
                            end_world: float) -> np.ndarray:
    """Heights along a track's course that climb no faster than the track grade (_measure_track_grade_ratio), from
    ``start_world`` at its first point to ``end_world`` at its last, keeping near the ground between: the mean of the
    lowest profile within the grade on or above the ground (fill) and the highest on or below it (cut), held between
    the grade's lines from either end. A mean and a clamp of profiles within the grade stay within it. Meets both ends
    only when the rise between them fits the grade over the course (_is_track_gradeable)."""
    grade_ratio: float = _measure_track_grade_ratio()
    runs_world: np.ndarray = np.abs(arc_world[:, None] - arc_world[None, :])
    fill_world: np.ndarray = np.max(ground_world[None, :] - grade_ratio * runs_world, axis=1)
    cut_world: np.ndarray = np.min(ground_world[None, :] + grade_ratio * runs_world, axis=1)
    remaining_world: np.ndarray = arc_world[-1] - arc_world
    lowest_world: np.ndarray = np.maximum(start_world - grade_ratio * arc_world,
                                          end_world - grade_ratio * remaining_world)
    highest_world: np.ndarray = np.minimum(start_world + grade_ratio * arc_world,
                                           end_world + grade_ratio * remaining_world)
    return np.clip((fill_world + cut_world) * district.HALF_RATIO, lowest_world, highest_world)


def _is_track_gradeable(arc_world: np.ndarray, start_world: float, end_world: float) -> bool:
    return abs(end_world - start_world) <= _measure_track_grade_ratio() * float(arc_world[-1])


def plan_track_window(course: tuple[sites.Point, ...], heights_world: np.ndarray, start_world: float,
                      end_world: float, held: np.ndarray) -> shaping.Window | None:
    """A track's graded bed: each vertex within TRACK_BED_HALF_WIDTH_WORLD of the course takes the profile's height at
    its place along it (fit_track_profile_world), blending into the ground over TRACK_SIDE_FALLOFF_WORLD beyond;
    held vertices keep their height. None when no vertex lies on the map."""
    curve: np.ndarray = np.asarray(course)
    arc_world: np.ndarray = _measure_course_arc_world(course)
    ground_world: np.ndarray = sample_heights(heights_world, curve[:, 0], curve[:, 1])
    profile_world: np.ndarray = fit_track_profile_world(arc_world, ground_world, start_world, end_world)
    field: paths.PathField | None = paths.path_field(curve, arc_world, held.shape, TRACK_BED_REACH_WORLD)
    if field is None:
        return None
    weight: np.ndarray = shaping._smoothstep_falloff(field.distance - TRACK_BED_HALF_WIDTH_WORLD,
                                                     TRACK_SIDE_FALLOFF_WORLD)
    weight = np.where(field.inside & ~held[field.rows, field.cols], weight, 0.0)
    return shaping.Window(field.rows, field.cols, weight.astype(np.float32),
                          np.interp(field.along, arc_world, profile_world))


def plan_track_bed_cells(course: tuple[sites.Point, ...], held: np.ndarray) -> np.ndarray:
    """The vertices plan_track_window may move: within TRACK_BED_REACH_WORLD of the course, held ones excepted."""
    field: paths.PathField | None = paths.path_field(np.asarray(course), _measure_course_arc_world(course),
                                                     held.shape, TRACK_BED_REACH_WORLD)
    bed: np.ndarray = np.zeros(held.shape, dtype=bool)
    if field is not None:
        bed[field.rows, field.cols] = field.inside
    return bed & ~held


def measure_course_steepest_degrees(slope_degrees: np.ndarray, course: tuple[sites.Point, ...]) -> float:
    """The steepest slope at the vertices under a track's centre line, sampled every half cell along it."""
    curve: np.ndarray = np.asarray(course)
    arc_world: np.ndarray = _measure_course_arc_world(course)
    samples_world: np.ndarray = np.append(np.arange(0.0, arc_world[-1], shaping.CELL * district.HALF_RATIO),
                                          arc_world[-1])
    columns: np.ndarray = np.rint(np.interp(samples_world, arc_world, curve[:, 0]) / shaping.CELL).astype(int)
    rows: np.ndarray = np.rint(np.interp(samples_world, arc_world, curve[:, 1]) / shaping.CELL).astype(int)
    rows = np.clip(rows, 0, slope_degrees.shape[0] - 1)
    columns = np.clip(columns, 0, slope_degrees.shape[1] - 1)
    return float(slope_degrees[rows, columns].max())


def _read_track_heights_world(ground: SitingGround) -> np.ndarray:
    return ground.heights_world if ground.graded_heights_world is None else ground.graded_heights_world


def _plan_graded_track(candidate: TeamStructure, course: tuple[sites.Point, ...], pad: np.ndarray,
                       ground: SitingGround) -> GradedTrack | None:
    """The track from the levelled pad to the plate along ``course``, or None when the rise between them does not fit
    the track grade over the course or the graded bed would still read over the climb limit. The bed is judged on the
    site as built (_predict_built_heights_world), the pad's rough falloff included: judged on a pad levelled flat
    without it, an earlier desert test's tracks predicted at most 16.26 degrees were built at 16.8 and 18.3."""
    heights_world: np.ndarray = _read_track_heights_world(ground)
    pad_level_world: float = float(np.median(heights_world[pad]))
    plate_end: np.ndarray = np.asarray(course[-1:])
    plate_level_world: float = float(sample_heights(heights_world, plate_end[:, 0], plate_end[:, 1])[0])
    if not _is_track_gradeable(_measure_course_arc_world(course), pad_level_world, plate_level_world):
        return None
    window: shaping.Window | None = plan_track_window(course, heights_world, pad_level_world, plate_level_world,
                                                      ground.backing)
    if window is None:
        return None
    ground_world: np.ndarray = heights_world[window.rows, window.cols]
    moved_world: float = float(np.sum(np.abs(window.target - ground_world) * window.weight))
    # The steepest slope is measured on the heights this track builds, then filled in.
    track: GradedTrack = GradedTrack(course, 0.0, moved_world * shaping.CELL ** 2)
    built_world: np.ndarray = _predict_built_heights_world(replace(candidate, track=track), ground)
    steepest_degrees: float = measure_course_steepest_degrees(slope_rule.slope_plane_world(built_world), course)
    if steepest_degrees > slope_map.threshold_degrees():
        return None
    return replace(track, predicted_steepest_degrees=steepest_degrees)


def _measure_pad_earthwork_cubic_world(pad: np.ndarray, ground: SitingGround) -> float:
    """The earth levelling the pad to its median moves; none for a pad within CLEARING_LEVEL_TOLERANCE_WORLD."""
    pad_heights_world: np.ndarray = ground.heights_world[pad]
    if float(np.ptp(pad_heights_world)) <= CLEARING_LEVEL_TOLERANCE_WORLD:
        return 0.0
    return float(np.sum(np.abs(pad_heights_world - np.median(pad_heights_world)))) * shaping.CELL ** 2


def _plan_graded_track_site(candidate: TeamStructure, ground: SitingGround, base_position: sites.Point,
                            field: layout_planner.WalkField) -> tuple[float, TeamStructure] | None:
    """The candidate with the graded track its pad needs back to the plate, and the earth levelling the pad and
    grading the track move; None when no route over levelable ground reaches the pad, the route cannot be graded
    under the climb limit, or the built site would change the base's approaches (_changes_base_approaches)."""
    pad: np.ndarray = masking.polygon_plane(_plan_pad_outline(candidate, ground), ground.backing.shape)
    course: tuple[sites.Point, ...] | None = _trace_track_course(pad, field)
    if course is None:
        return None
    track: GradedTrack | None = (GradedTrack((), 0.0, 0.0) if not course
                                 else _plan_graded_track(candidate, course, pad, ground))
    if track is None:
        return None
    sited: TeamStructure = replace(candidate, track=track)
    if _changes_base_approaches(_plan_site_crossing(sited, ground), ground, base_position):
        return None
    return _measure_pad_earthwork_cubic_world(pad, ground) + track.earthwork_cubic_world, sited


def _measure_segment_gap_world(polygon: district.Polygon, start: sites.Point, end: sites.Point) -> float:
    """The shortest distance between a convex polygon and the segment start-end; 0 when they touch."""
    is_touching: bool = district.contains_point(polygon, start) or any(
        district.segments_cross(start, end, first, second) for first, second in district.edges(polygon))
    if is_touching:
        return 0.0
    corner_gaps_world: list[float] = [district.distance(corner, start, end) for corner in polygon]
    end_gaps_world: list[float] = [district.distance(point, first, second)
                                   for first, second in district.edges(polygon) for point in (start, end)]
    return min(corner_gaps_world + end_gaps_world)


def _blocks_exit(structure: TeamStructure, ground: SitingGround, base_position: sites.Point) -> bool:
    """Whether the structure stands within STRUCTURE_SPACING_WORLD of an exit's road corridor. A corridor, not an
    angle at the marker: an earlier run widened each exit's angle by the structure's half diagonal, which near the marker made
    three exits close the whole circle, so no core structure fitted under the plate. The corridor begins at
    ground.exit_start_world (the reference's core radius), so the three corridors do not crowd the core near the
    marker."""
    clearance_world: float = ground.exit_width_world * district.HALF_RATIO + STRUCTURE_SPACING_WORLD
    return any(_measure_segment_gap_world(structure.footprint,
                                          sites.point_at(base_position, bearing, ground.exit_start_world),
                                          sites.point_at(base_position, bearing, ground.exit_reach_world))
               < clearance_world for bearing in ground.exits)


def _plan_facing_structure(suffix: str, base_position: sites.Point, bearing: float,
                           distance_world: float, ground: SitingGround,
                           taken: list[TeamStructure]) -> TeamStructure | None:
    position: sites.Point = sites.point_at(base_position, bearing, distance_world)
    # The plate will be levelled; backing and existing structures still constrain the front and exit.
    slope_degrees: np.ndarray = np.where(ground.plate_area, 0.0, slope_rule.slope_plane_world(ground.heights_world))
    is_off_plate: bool = not district.contains_point(ground.plate_outline, position)
    if is_off_plate:
        # Judged as built: its pad is levelled and a track graded from it to the plate (_plan_graded_track_site), so
        # its apron stands on the levelled pad and needs no gentle route that exists already (a factory's
        # apron was judged on the ground as it stood, and needed such a route).
        pad: np.ndarray = masking.polygon_plane(_plan_pad_outline_at(suffix, position, ground.pad_seed),
                                                slope_degrees.shape)
        slope_degrees = np.where(pad, 0.0, slope_degrees)
    facing_context: FacingContext = FacingContext(
        own_base=base_position,
        clearing_centre=tuple(np.mean(ground.plate_outline, axis=0)),
        yard_points=ground.plate_outline,
        enemy_base=min(ground.other_bases, key=lambda other: math.dist(position, other)) if ground.other_bases else None,
        structures=tuple(ExistingStructure(f"{CANONICAL_TEAM_PREFIX}{other.type_suffix}", other.position,
                                            other.heading_degrees, _measure_half_diagonal_world(other.type_suffix))
                         for other in taken),
        backing=ground.backing,
        slope_degrees=slope_degrees,
        is_route_graded=is_off_plate)
    try:
        heading_degrees: float = resolve_structure_heading(f"{CANONICAL_TEAM_PREFIX}{suffix}", position, facing_context)
    except ValueError:
        # A sealed front rejects this position; the siting search tries the next candidate.
        return None
    return TeamStructure(None, suffix, position, heading_degrees,
                         plan_structure_footprint(suffix, position, heading_degrees))


def _list_bearings(rng: random.Random) -> list[float]:
    start_degrees: float = rng.uniform(0.0, sites.FULL_TURN_DEGREES)
    return [(start_degrees + step * STRUCTURE_BEARING_STEP_DEGREES) % sites.FULL_TURN_DEGREES
            for step in range(round(sites.FULL_TURN_DEGREES / STRUCTURE_BEARING_STEP_DEGREES))]


def _try_site(suffix: str, distance_world: float, farthest_world: float, ground: SitingGround,
              base_position: sites.Point, taken: list[TeamStructure], rng: random.Random,
              is_core_type: bool = False) -> TeamStructure | None:
    """The first checked site on each bearing, nearest the drawn distance first. A site on the plate wins outright
    (it moves no earth beyond the plate's); otherwise the outbuilding site whose pad levelling and track grading move
    the least earth among the first MAX_COMPARED_OUTBUILDING_SITES bearings that hold one, the nearer on a tie. A core
    type that found no core site takes the nearest of them instead: least earthwork put an earlier forest test's Command Center
    797-1288 from its marker."""
    track_field: layout_planner.WalkField | None = None
    outbuilding_sites: list[tuple[float, TeamStructure]] = []
    for bearing in _list_bearings(rng):
        for candidate_world in _list_site_distances_world(suffix, distance_world, farthest_world, bearing, ground,
                                                          base_position):
            candidate: TeamStructure | None = _plan_facing_structure(
                suffix, base_position, bearing, candidate_world, ground, taken)
            if candidate is None or _blocks_exit(candidate, ground, base_position) or not _is_spaced(
                    candidate, ground, taken):
                continue
            if _is_good_plate_site(candidate, ground):
                return candidate
            if not _is_good_outbuilding_site(candidate, ground, base_position):
                continue
            # The routes from the plate are measured once per search, and only once a candidate needs a track.
            track_field = track_field or _measure_track_field(ground, base_position, taken)
            sited: tuple[float, TeamStructure] | None = _plan_graded_track_site(candidate, ground, base_position,
                                                                               track_field)
            if sited is not None:
                outbuilding_sites.append(sited)
                break
        if len(outbuilding_sites) >= MAX_COMPARED_OUTBUILDING_SITES:
            break
    if not outbuilding_sites:
        return None
    if is_core_type:
        # Nearest first: least earthwork put an earlier forest test's Command Center 797-1288 from its marker.
        return min(outbuilding_sites, key=lambda site: (math.dist(site[1].position, base_position), site[0]))[1]
    # Equal earthwork (flat pads needing no track move none) goes to the site nearer the marker.
    return min(outbuilding_sites, key=lambda site: (site[0], math.dist(site[1].position, base_position)))[1]


def measure_yard_reach_world(profile: BaseLayoutProfile, plate_radius_world: float) -> float | None:
    """How far from the marker a yard base's core types may stand (SitingGround.yard_reach_world), or None when the
    plate holds the core. The marker inset caps the plate, so a reference core wider than the
    plate's capped reach stands round it as a yard, out to the core radius's own capped reach but never past the
    reference's farthest core structure;
    a layout without learned enclosures (the shipped cohort) has no yard to rank against."""
    is_yard: bool = (bool(profile.structure_enclosures_ratio)
                     and profile.core_radius_world > plate_radius_world * sites.PLATE_MAX_REACH_RATIO)
    if not is_yard:
        return None
    return min(profile.core_radius_world * sites.PLATE_MAX_REACH_RATIO, max(profile.core_distances_world))


def read_yard_wall(profile: BaseLayoutProfile, ground: SitingGround) -> YardWall:
    """The wall yard sites are ranked against, read once per siting search on the heights with the plate graded."""
    heights_world: np.ndarray = _read_track_heights_world(ground)
    wall: np.ndarray = slope_rule.steep_plane_world(heights_world) | ground.backing
    return YardWall(heights_world, wall, measure_wall_distances_world(wall),
                    float(np.median(heights_world[ground.plate_area])),
                    float(np.median(profile.structure_enclosures_ratio)),
                    float(np.median(profile.structure_wall_distances_world)),
                    float(np.percentile(profile.core_distances_world, WALLED_YARD_NEAREST_CORE_PERCENT))
                    if ground.is_walled_yard else 0.0)


def _list_yard_distances_world(suffix: str, distance_world: float, bearing: float, ground: SitingGround,
                               yard: YardWall, base_position: sites.Point) -> list[float]:
    """Every SITE_DISTANCE_STEP_WORLD along ``bearing`` from the first distance whose pad stands off the plate (on a
    walled yard, the yard's nearest site) out to the yard's reach, nearest the drawn distance first."""
    assert ground.yard_reach_world is not None, "only a yard base lists yard distances"
    outside_world: float = (yard.nearest_site_world if ground.is_walled_yard
                            else _measure_off_plate_distance_world(suffix, bearing, ground, base_position))
    step_count: int = max(0, math.floor((ground.yard_reach_world - outside_world) / SITE_DISTANCE_STEP_WORLD) + 1)
    return sorted((outside_world + step * SITE_DISTANCE_STEP_WORLD for step in range(step_count)),
                  key=lambda choice_world: abs(choice_world - distance_world))


def _is_on_yard_floor(candidate: TeamStructure, ground: SitingGround, yard: YardWall) -> bool:
    """The pad levels to its median ground (_predict_built_heights_world); within CLEARING_LEVEL_TOLERANCE_WORLD of the
    graded plate, the pad and the plate read as one yard floor."""
    pad: np.ndarray = masking.polygon_plane(_plan_pad_outline(candidate, ground), ground.backing.shape)
    pad_level_world: float = float(np.median(yard.graded_heights_world[pad]))
    return abs(pad_level_world - yard.plate_level_world) <= CLEARING_LEVEL_TOLERANCE_WORLD


def _rank_yard_site(candidate: TeamStructure, yard: YardWall, base_position: sites.Point,
                    taken: list[TeamStructure]) -> tuple[int, int]:
    """Closeness to the reference's enclosure and wall distance (the wall distance as a share of the enclosure's reach,
    so both run 0 to about 1), then the bearing gap to the nearest structure already sited, both in bands: lower
    ranks first."""
    enclosure_gap_ratio: float = abs(measure_enclosure_ratio(yard.wall, candidate.position)
                                     - yard.target_enclosure_ratio)
    wall_gap_world: float = abs(min(_read_vertex_value(yard.wall_distances_world, candidate.position),
                                    YARD_ENCLOSURE_REACH_WORLD) - yard.target_wall_distance_world)
    closeness_ratio: float = enclosure_gap_ratio + wall_gap_world / YARD_ENCLOSURE_REACH_WORLD
    bearing: float = sites.bearing_degrees(base_position, candidate.position)
    half_turn_degrees: float = sites.FULL_TURN_DEGREES * district.HALF_RATIO
    gaps_degrees: list[float] = [abs((bearing - sites.bearing_degrees(base_position, other.position)
                                      + half_turn_degrees) % sites.FULL_TURN_DEGREES - half_turn_degrees)
                                 for other in taken]
    return (math.floor(closeness_ratio / YARD_CLOSENESS_BAND_RATIO),
            math.floor(min(gaps_degrees, default=0.0) / YARD_ADJACENCY_BAND_DEGREES))


def _try_yard_site(suffix: str, distance_world: float, ground: SitingGround, yard: YardWall,
                   base_position: sites.Point, taken: list[TeamStructure], rng: random.Random) -> TeamStructure | None:
    """A core type's site in the yard round the plate (SitingGround.yard_reach_world): of every site on every bearing
    whose pad passes the outbuilding checks on the yard floor (_is_on_yard_floor), the best ranked (_rank_yard_site)
    whose track grades and keeps the base's approaches; among equal ranks the least earthwork, then the distance
    nearest the drawn one. First fit on a random bearing left an earlier Hoth test's structures on open ground (enclosure 0.31
    against the reference's 0.68), and one site per bearing lost a bearing whenever its track failed."""
    ranked: list[tuple[tuple[int, int], TeamStructure]] = []
    for bearing in _list_bearings(rng):
        for candidate_world in _list_yard_distances_world(suffix, distance_world, bearing, ground, yard,
                                                                base_position):
            candidate: TeamStructure | None = _plan_facing_structure(
                suffix, base_position, bearing, candidate_world, ground, taken)
            if candidate is None or _blocks_exit(candidate, ground, base_position):
                continue
            is_open_site: bool = (_is_spaced(candidate, ground, taken) and _is_good_outbuilding_site(
                candidate, ground, base_position, can_share_plate=ground.is_walled_yard))
            if is_open_site and _is_on_yard_floor(candidate, ground, yard):
                ranked.append((_rank_yard_site(candidate, yard, base_position, taken), candidate))
    track_field: layout_planner.WalkField | None = None
    for rank in sorted({rank for rank, _ in ranked}):
        track_field = track_field or _measure_track_field(ground, base_position, taken)
        sited: list[tuple[float, TeamStructure]] = [
            site for site in (_plan_graded_track_site(candidate, ground, base_position, track_field)
                              for candidate_rank, candidate in ranked if candidate_rank == rank) if site is not None]
        if sited:
            return min(sited, key=lambda site: (
                site[0], abs(math.dist(site[1].position, base_position) - distance_world)))[1]
    return None


def measure_plate_cut_cells(outline: district.Polygon, backing: np.ndarray) -> int:
    return int(np.count_nonzero(backing & masking.polygon_plane(outline, backing.shape)))


def _is_good_core_site(candidate: TeamStructure, ground: SitingGround, plate: CorePlate, base_position: sites.Point,
                       taken: list[TeamStructure], plate_footprints: list[district.Polygon]) -> bool:
    """Spaced, clear of the exit corridors, under the plate's capped reach, on levelable ground, and leaving a plate
    that still fits the bounds, cuts no more relief backing and opens no more of the approach ring than the bare
    plate. Cheapest checks first."""
    if not _is_spaced(candidate, ground, taken) or _blocks_exit(candidate, ground, base_position):
        return False
    if not is_on_plate(base_position, candidate, plate.radius_world):
        return False
    footprint_cells: np.ndarray = masking.polygon_plane(candidate.footprint, ground.levelable_ground.shape)
    if not footprint_cells.any() or not ground.levelable_ground[footprint_cells].all():
        return False
    outline: district.Polygon = sites.plan_base_plate_outline(
        base_position, (*plate_footprints, candidate.footprint), plate.radius_world, plate.seed)
    if not _is_inside_bounds(outline, plate.fitting_bounds):
        return False
    if measure_plate_cut_cells(outline, ground.backing) > plate.bare_cut_cells:
        return False
    graded_share_ratio: float = measure_graded_ring_open_share_ratio(outline, plate.falloff_world, ground,
                                                                     base_position)
    return graded_share_ratio <= plate.bare_graded_ring_open_share_ratio


def measure_graded_ring_open_share_ratio(outline: district.Polygon, falloff_world: float, ground: SitingGround,
                                         base_position: sites.Point) -> float:
    """The approach ring's open share once the plate is levelled, taking every cell within the falloff of the
    outline (backing excepted, the falloff skips it) as graded crossable: an upper bound, compared like with like.
    a plate stretched round its structures graded the ring 0.57 -> 0.65 open."""
    falloff_cells: int = round(falloff_world / shaping.CELL)
    graded: np.ndarray = relief_raster.grow_mask(masking.polygon_plane(outline, ground.backing.shape), falloff_cells)
    levelled: np.ndarray = ground.approach_crossable | (graded & ~ground.backing)
    return float(np.mean(playability.sample_base_approach_ring(levelled, base_position)))


def _list_core_distances_world(distance_world: float, farthest_world: float) -> list[float]:
    """Every SITE_DISTANCE_STEP_WORLD from the marker out to ``farthest_world`` through the drawn distance, nearest
    the drawn distance first, the nearer on a tie. Inward only left drawn at
    150-220, its footprint cleared the marker's keep-out only farther out."""
    inward_count: int = math.ceil(distance_world / SITE_DISTANCE_STEP_WORLD)
    outward_count: int = max(0, math.floor((farthest_world - distance_world) / SITE_DISTANCE_STEP_WORLD))
    distances_world: list[float] = [distance_world + step * SITE_DISTANCE_STEP_WORLD
                                    for step in range(1 - inward_count, outward_count + 1)]
    return sorted(distances_world, key=lambda choice_world: (abs(choice_world - distance_world), choice_world))


def _try_core_site(suffix: str, distance_world: float, ground: SitingGround, plate: CorePlate,
                   base_position: sites.Point, taken: list[TeamStructure],
                   plate_footprints: list[district.Polygon], rng: random.Random) -> TeamStructure | None:
    # A centre past the plate's capped reach leaves the footprint off the plate (is_on_plate).
    farthest_world: float = plate.radius_world * sites.PLATE_MAX_REACH_RATIO
    for bearing in _list_bearings(rng):
        for candidate_world in _list_core_distances_world(distance_world, farthest_world):
            candidate: TeamStructure | None = _plan_facing_structure(
                suffix, base_position, bearing, candidate_world, ground, taken)
            if candidate is not None and _is_good_core_site(candidate, ground, plate, base_position, taken, plate_footprints):
                return candidate
    return None


def plan_core_structures(profile: BaseLayoutProfile, base_position: sites.Point, existing: tuple[TeamStructure, ...],
                         ground: SitingGround, plate: CorePlate, seed: int) -> tuple[TeamStructure, ...]:
    """The reference's core types the team lacks, each sited under the plate before the plate is
    drawn (_is_good_core_site), at the fitting distance nearest its drawn core distance. A type with no core site is
    left to plan_team_structures, which pads it at the nearest site beyond the drawn plate."""
    rng: random.Random = random.Random(f"{seed}:core structures")
    missing: Counter[str] = Counter(profile.structure_types) - Counter(structure.type_suffix for structure in existing)
    core_suffixes: list[str] = _order_largest_first(suffix for suffix in missing.elements()
                                                    if _is_core_type(profile, suffix))
    taken: list[TeamStructure] = list(existing)
    plate_footprints: list[district.Polygon] = list(plate.footprints)
    planned: list[TeamStructure] = []
    for suffix in core_suffixes:
        site: TeamStructure | None = None
        for _ in range(STRUCTURE_DRAW_ATTEMPTS):
            site = _try_core_site(suffix, _draw_distance_world(profile, suffix, rng), ground, plate, base_position,
                                  taken, plate_footprints, rng)
            if site is not None:
                break
        if site is None:
            continue
        taken.append(site)
        plate_footprints.append(site.footprint)
        planned.append(site)
    return tuple(planned)


def _list_unstraddled_distances_world(suffix: str, distance_world: float, bearing: float, ground: SitingGround,
                                      base_position: sites.Point) -> list[float]:
    """The drawn distance, or when the structure would straddle the plate edge there, the nearest distances that put
    it wholly on the plate or its pad wholly off it (nearer first)."""
    edge_world: float = sites.measure_outline_radius_world(base_position, ground.plate_outline, bearing)
    inside_world: float = edge_world - _measure_half_diagonal_world(suffix)
    outside_world: float = _measure_off_plate_distance_world(suffix, bearing, ground, base_position)
    if not inside_world < distance_world < outside_world:
        return [distance_world]
    choices: list[float] = [outside_world] + ([inside_world] if inside_world > 0 else [])
    return sorted(choices, key=lambda choice_world: abs(choice_world - distance_world))


def _measure_off_plate_distance_world(suffix: str, bearing: float, ground: SitingGround,
                                      base_position: sites.Point) -> float:
    """The nearest distance along ``bearing`` at which the structure's pad stands wholly off the plate."""
    edge_world: float = sites.measure_outline_radius_world(base_position, ground.plate_outline, bearing)
    return edge_world + _measure_half_diagonal_world(suffix) + OUTBUILDING_PAD_MARGIN_WORLD + shaping.CELL


def _list_site_distances_world(suffix: str, distance_world: float, farthest_world: float, bearing: float,
                               ground: SitingGround, base_position: sites.Point) -> list[float]:
    """The unstraddled distances, then every SITE_DISTANCE_STEP_WORLD from the first distance off the plate out to
    the drawn distance, the reference's farthest structure, the ground a team builds on
    (playability.BUILDABLE_RADIUS_WORLD) or the first distance whose pad clears the approach ring, whichever is
    farthest, nearest the drawn distance first: on an earlier run desert, heaps and the playable bounds rejected the one drawn
    distance on most bearings, so the larger structures found no pad. On an earlier run desert, Team_01's pocket held its
    Heavy Vehicle Factory only on the approach ring, where its footprint closed an approach."""
    unstraddled: list[float] = _list_unstraddled_distances_world(suffix, distance_world, bearing, ground, base_position)
    outside_world: float = _measure_off_plate_distance_world(suffix, bearing, ground, base_position)
    beyond_ring_world: float = (APPROACH_RING_OUTER_WORLD + _measure_half_diagonal_world(suffix)
                                + OUTBUILDING_PAD_MARGIN_WORLD + shaping.CELL)
    reach_world: float = max(distance_world, farthest_world, playability.BUILDABLE_RADIUS_WORLD, beyond_ring_world)
    step_count: int = max(0, math.floor((reach_world - outside_world) / SITE_DISTANCE_STEP_WORLD))
    stepped: list[float] = sorted((outside_world + step * SITE_DISTANCE_STEP_WORLD for step in range(step_count)),
                                  key=lambda choice_world: abs(choice_world - distance_world))
    return unstraddled + stepped


def plan_team_structures(profile: BaseLayoutProfile, base_position: sites.Point, existing: tuple[TeamStructure, ...],
                         ground: SitingGround, seed: int, second_search_types: frozenset[str] = frozenset(),
                         ) -> tuple[tuple[TeamStructure, ...], tuple[str, ...]]:
    """The reference's structure types the team lacks, largest first, each at a distance drawn from the reference's
    measured distribution (core or outbuilding by type) on a checked site; returns the planned structures and the
    types no site was found for. A type in ``second_search_types`` (one the other team holds) that finds no site is
    searched again with its own draws once every other type is planned."""
    missing: Counter[str] = Counter(profile.structure_types) - Counter(structure.type_suffix for structure in existing)
    taken: list[TeamStructure] = list(existing)
    planned: list[TeamStructure] = []
    unplaced: list[str] = []
    ground = _append_structure_sites(profile, base_position, _order_largest_first(missing.elements()), ground,
                                     taken, planned, unplaced, random.Random(f"{seed}:structures"))
    retried: list[str] = [suffix for suffix in unplaced if suffix in second_search_types]
    still_unplaced: list[str] = [suffix for suffix in unplaced if suffix not in second_search_types]
    _append_structure_sites(profile, base_position, retried, ground, taken, planned, still_unplaced,
                            random.Random(f"{seed}:structures second search"))
    return tuple(planned), tuple(still_unplaced)


def _append_structure_sites(profile: BaseLayoutProfile, base_position: sites.Point, suffixes: list[str],
                            ground: SitingGround, taken: list[TeamStructure], planned: list[TeamStructure],
                            unplaced: list[str], rng: random.Random) -> SitingGround:
    """Sites each suffix in order, appending to ``taken`` and ``planned`` or to ``unplaced``; returns the ground with
    every planned pad's grading counted as crossable."""
    farthest_world: float = max(profile.core_distances_world + profile.outbuilding_distances_world)
    yard: YardWall | None = None if ground.yard_reach_world is None else read_yard_wall(profile, ground)
    for suffix in suffixes:
        site: TeamStructure | None = _site_structure(profile, suffix, ground, yard, base_position, taken,
                                                     farthest_world, rng)
        if site is None:
            unplaced.append(suffix)
            continue
        if not _is_good_plate_site(site, ground):
            # Later sites are judged with this one built, so together they keep the base's approaches.
            ground = replace(ground, approach_crossable=_plan_site_crossing(site, ground).expected)
        taken.append(site)
        planned.append(site)
    return ground


def _site_structure(profile: BaseLayoutProfile, suffix: str, ground: SitingGround, yard: YardWall | None,
                    base_position: sites.Point, taken: list[TeamStructure], farthest_world: float,
                    rng: random.Random) -> TeamStructure | None:
    """A core type of a yard base takes a yard site (_try_yard_site); any other type, or a core type the yard holds no
    site for, the site _try_site finds. Each search draws its own distance, up to STRUCTURE_DRAW_ATTEMPTS times."""
    is_core_type: bool = _is_core_type(profile, suffix)
    if yard is not None and is_core_type:
        for _ in range(STRUCTURE_DRAW_ATTEMPTS):
            yard_site: TeamStructure | None = _try_yard_site(suffix, _draw_distance_world(profile, suffix, rng),
                                                             ground, yard, base_position, taken, rng)
            if yard_site is not None:
                return yard_site
    for _ in range(STRUCTURE_DRAW_ATTEMPTS):
        site: TeamStructure | None = _try_site(suffix, _draw_distance_world(profile, suffix, rng), farthest_world,
                                               ground, base_position, taken, rng, is_core_type=is_core_type)
        if site is not None:
            return site
    return None
