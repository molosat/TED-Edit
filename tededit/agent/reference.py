"""Read-only reference statistics with shared discovery and per-game profiles; no Qt or disk writes."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import hashlib
import json
import logging
from math import ceil, cos, dist, pi, sin, sqrt
from statistics import median
from os import stat_result
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar, cast
from weakref import WeakKeyDictionary
from xml.etree.ElementTree import Element, ParseError

import numpy as np

from tededit import (
    balance,
    fields,
    gamedata,
    gameplay,
    headless,
    kernel,
    masking,
    paths,
    shaping,
    slope_map,
    slope_rule,
    space_backdrop,
    space_props,
    templates,
)
from tededit.agent.authoring import layout_planner, ramparts, relief_profile, relief_raster, route_profile
from tededit.agent.authoring.relief_profile import ROLLING_SLOPE_MAX_DEGREES, ROLLING_SLOPE_MIN_DEGREES
from tededit.catalogue import build_xml_catalogue
from tededit.definitions import ParsedXml, parsed_xml
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.templates import TemplateProvider, XmlCatalogue

from . import layer_profiles
from .layer_profiles import LayerProfiles
from .reference_spatial import DistanceTargets, build_distance_tree, nearest_distances

_LOG: logging.Logger = logging.getLogger(__name__)
HECTARE_SQUARE_WORLD_UNITS = 10_000.0
SLOPE_BAND_EDGES_DEGREES = (0.0, ROLLING_SLOPE_MIN_DEGREES, ROLLING_SLOPE_MAX_DEGREES, 45.0, 90.0)
STEEP_SLOPE_MIN_DEGREES = SLOPE_BAND_EDGES_DEGREES[2]
HEIGHT_BAND_EDGES_WORLD_UNITS = (0.0, 50.0, 150.0)
MIN_CLUSTERING_OBJECTS = 2
GRID_SPACING_WORLD_UNITS = 20.0
NEAR_FEATURE_WORLD_UNITS = 100.0
MIN_SKIRMISH_PLAYERS = 2
CLIFF_SLOPE_DEGREES = 45.0
# Without usable playable bounds the playable area is the map inset by this share of its shorter side.
PLAYABLE_FALLBACK_BORDER_SIDE_RATIO = 0.10
# Trail web: shipped Endor's paths are dirt and sand slots on flat-to-gentle ground, 0.20 of the playable
# area. Rock-named dirt and sand (W_DirtRock00, W_Sand_Rck00) are rough ground, and a slot that is the playable
# area's most common ground (Tatooine's sand) is the base, not a trail. Of the rest, only slots painted in long pieces
# are trails (route_profile.TRAIL_SLOT_MIN_LONG_PIECE_RATIO), and the network rule is route_profile.is_trail_network;
# a thick web of them is ground-zone paint (route_profile.is_ground_zone, find_ground_zone), not trails.
TRAIL_TEXTURE_NAME_FAMILIES = ("dirt", "sand")
TRAIL_EXCLUDED_NAME_FAMILIES = ("rock", "rck")
# The trail web share (plan_layout's learned trail share) counts trail paint on ground under this slope.
TRAIL_MAX_SLOPE_DEGREES = ROLLING_SLOPE_MIN_DEGREES
# A few stray dirt cells (Mandalore 0.0001) are no web.
TRAIL_WEB_MIN_SHARE_RATIO = route_profile.TRAIL_NETWORK_MIN_SHARE_RATIO
# Trail slot choices by a digest of the layer plane, its slot names and the playable mask: choosing thins every
# candidate slot's paint, and the census, the route gate and the purpose gate each ask for the same map's slots.
TRAIL_SLOT_CACHE_SIZE = 16
# A core strip's paint counts when it lies within this many vertex steps of the trails already chosen: paint-layer
# patches of the same slot elsewhere are ground, not part of the strip, and must not outvote it.
TRAIL_CORE_STRIP_REACH_VERTICES = 2
# Places a route can serve: how near a trail node must come to serve each kind, and the
# terrain thresholds that make a place.
BASE_REACH_WORLD = 500.0
SHORE_REACH_WORLD = 160.0                  # a trail node this near water serves the pond
# A route passing this near a pond reaches it: half again the shore reach, since shores are boggy or ringed by heaps.
POND_REACH_WORLD = 240.0
POND_MIN_CELLS = 10
RIM_REACH_WORLD = 160.0                    # a node this near the playable edge serves a rim exit
OVERLOOK_MIN_RISE_WORLD = 10.0             # over the route_profile.RISE_TREND_SCALE_WORLD trend
# A pocket is open ground whose ring of this radius is at least this share heap, water or impassable ground.
POCKET_RING_RADIUS_WORLD = 180.0
POCKET_RING_SAMPLES = 24
POCKET_MIN_BLOCKED_RATIO = 0.5
POCKET_MIN_CELLS = 10
PROP_CLUSTER_RADIUS_WORLD = 260.0
PROP_CLUSTER_MIN_PROPS = 6
# Clearings and overlooks are the highest cells within this radius, prop clusters within the cluster radius.
PLACE_PEAK_RADIUS_WORLD = 140.0
# Open ground and pockets are read for a soldier, corridors for a vehicle (the narrower of the two).
OPEN_GROUND_MOBILITY = "ground-infantry"
CORRIDOR_MOBILITY = "ground-vehicle"
# Corridor graph: crossable pieces under this size are not corridors; closing by this many cells keeps
# tree speckle from growing skeleton hairs.
CORRIDOR_MIN_PIECE_CELLS = 50
CORRIDOR_SMOOTH_STEPS = 2
# A choke is the narrowest corridor cell within this radius, under this width; chokes this many cells apart merge.
CHOKE_SEARCH_RADIUS_WORLD = 140.0
CHOKE_MAX_WIDTH_WORLD = 420.0
CHOKE_MERGE_STEPS = 3
# Marker kinds that are places, and the reach each serves within.
MARKER_PLACE_KINDS: dict[gameplay.Kind, str] = {
    gameplay.Kind.START: route_profile.PLACE_BASE, gameplay.Kind.CAPTURE: route_profile.PLACE_CAPTURE,
    gameplay.Kind.REINFORCEMENT: route_profile.PLACE_REINFORCEMENT, gameplay.Kind.PAD: route_profile.PLACE_PAD}
POINT_PLACE_REACHES_WORLD: dict[str, float] = {
    route_profile.PLACE_BASE: BASE_REACH_WORLD, route_profile.PLACE_CAPTURE: route_profile.MARKER_REACH_WORLD,
    route_profile.PLACE_REINFORCEMENT: route_profile.MARKER_REACH_WORLD,
    route_profile.PLACE_PAD: route_profile.MARKER_REACH_WORLD,
    route_profile.PLACE_STRUCTURE: route_profile.MARKER_REACH_WORLD}
# Object categories (lower case) that make a structure place, and the one that counts toward prop clusters.
STRUCTURE_CATEGORY_WORDS = ("structure", "buildable")
PROP_CATEGORY_WORD = "prop"
# Sidecar keys of the areas build_base_site and build_district record. Owned here; tools_paint and regularity import
# them.
BASE_PLATE_AREAS_KEY = "agent_base_plates_v1"
DISTRICT_ROUTE_AREAS_KEY = "agent_route_districts_v1"
# Sidecar key of the texture slots apply_layout and carve_path's roads carved routes with, a JSON list of slot
# indices: written by tools_paint.record_carved_trail_slot, read by find_trail_slots. Shipped maps record none.
CARVED_TRAIL_SLOTS_KEY = "agent_carved_trail_slots_v1"
# Sidecar key of the slot apply_layout painted down the trails' middle, part of the same authored network as the
# outer road paint: written by tools_paint.record_route_core_slot, read by find_trail_slots,
# tools_paint.protected_road_mask and tools_forest.
ROUTE_CORE_SLOT_KEY = "agent_route_core_slot_v1"
FEATURE_SAMPLE_SPACING_WORLD_UNITS = 10.0
DISTANCE_BAND_EDGES_WORLD_UNITS = (20.0, 100.0)
UNIFORM_NEAREST_NEIGHBOUR_FACTOR = 2.0
SPACE_FIELD_TAGS = ("IS_ASTEROID_FIELD", "IS_NEBULA", "IS_ION_STORM")
LAND_GAMEPLAY_CATEGORIES = (
    "neutral_reinforcement_points", "neutral_skirmish_build_pads", "outpost_pads",
    "turret_build_pads", "mineral_processor_pads", "bunker_pads", "other_build_pads",
    "team_turret_positions", "native_spawn_houses",
)
SPACE_GAMEPLAY_CATEGORIES = ("space_pads", "space_mining_pads")
# Native houses are flavour, never a requirement.
OPTIONAL_GAMEPLAY_CATEGORIES = ("native_spawn_houses",)
# Team turret slots and native houses are owned by design; other owned pads are faction starts, not neutral map objects.
OWNED_GAMEPLAY_CATEGORIES = ("team_turret_positions", "native_spawn_houses")
SPACE_SUBTYPE_SEPARATOR = ":"
# Urban modules: Mandalore's city is wall, half-wall and tunnel modules fencing blocks of about
# 450 x 900 world units, not facade frontage. Classes are matched in order, so HALFWALL wins over WALL.
URBAN_MODULE_CLASSES: tuple[tuple[str, str], ...] = (
    ("facade", "FACADE"), ("tunnel", "TUNNEL"), ("halfwall", "HALFWALL"), ("corner", "_CORNER"), ("wall", "WALL"))
URBAN_FENCE_CLASSES = ("tunnel", "halfwall", "corner", "wall")
URBAN_DENSE_CELL_WORLD = 500.0
URBAN_DENSE_CELL_MIN_MODULES = 8
# Wall rows are peaks of the fence-module coordinate histogram; peaks closer than the merge distance are one row.
URBAN_ROW_BIN_WORLD = 50.0
URBAN_ROW_MIN_MODULES = 6
URBAN_ROW_MERGE_WORLD = 150.0
MIN_URBAN_ROWS_FOR_SPACING = 2
# Ramparts: Mandalore's walls crown raised earth bands and its tunnels stand in their gaps at
# floor level, so the rampart height is the terrain under crest modules above the terrain under tunnels.
URBAN_CREST_CLASSES = ("halfwall", "wall", "facade")
URBAN_TUNNEL_CLASS = "tunnel"
URBAN_FACADE_CLASS = "facade"
URBAN_WALL_CLASS = "wall"
# Cross-section roles on a rampart: half-walls line both edges, walls and crest facades the centreline.
URBAN_PARAPET_CLASS = "halfwall"
URBAN_CENTRE_CLASSES = (URBAN_WALL_CLASS, URBAN_FACADE_CLASS)
URBAN_BUILDING_CLASSES = (URBAN_FACADE_CLASS,)
# The crest width is the band's cross-section where terrain stands above this share of the rampart height.
RAMPART_WIDTH_HEIGHT_RATIO = 0.5
RAMPART_WIDTH_SAMPLE_MAX_WORLD = 800.0
# Rampart lines: a row or column of raised cells spanning this share of the city is a line (a crossing band adds only
# its width); dash lengths keep their middle half, since a crossing merges two dashes and a gap into one run.
RAMPART_LINE_MIN_SPAN_RATIO = 0.3
RAMPART_DASH_RANGE_PERCENTILES = (25, 75)
# Modules within this distance share one spot when counting spacing (stacked modules count once).
RAMPART_SPOT_WORLD = 10.0
# A module bounding box within this share of the shorter map side from an edge touches that edge.
URBAN_EDGE_CONTACT_SIDE_RATIO = 0.05
URBAN_EDGE_CONTACT_CORNER = "corner"
URBAN_EDGE_CONTACT_EDGE_BAND = "edge_band"
URBAN_EDGE_CONTACT_INTERIOR = "interior"

MaterialValue = TypeVar("MaterialValue")


@dataclass(frozen=True)
class ReferenceMap:
    map: str
    kind: str
    size_world_units: tuple[float, float]
    planet: str | None
    environments: tuple[str, ...]
    skydomes: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class Band:
    name: str
    lower: float | None
    upper: float | None
    area_share: float


@dataclass(frozen=True)
class Material:
    hole: bool = False
    hard_edge: bool = False
    texture_scale_world_units: float = 100.0
    z_angle_degrees: float = 0.0
    tilt_angle_degrees: float = 0.0
    diffuse: tuple[float, ...] = (1.0, 1.0, 1.0)
    specular: tuple[float, ...] = (0.7, 0.7, 0.7)
    normal_texture: str = ""


@dataclass(frozen=True)
class TextureShare:
    slot: int | None
    name: str
    share: float
    by_slope_band: dict[str, float | None]
    by_height_band: dict[str, float | None]
    material: Material = Material()
    visible_share: float = 0.0


@dataclass(frozen=True)
class PlacementDistribution:
    by_slope_band: dict[str, float] = field(default_factory=dict)
    by_height_band: dict[str, float] = field(default_factory=dict)
    road_distances: tuple[Band, ...] = ()
    cliff_distances: tuple[Band, ...] = ()
    z_mean_world_units: float | None = None
    z_standard_deviation_world_units: float | None = None
    z_minimum_world_units: float | None = None
    z_maximum_world_units: float | None = None


@dataclass(frozen=True)
class Dressing:
    feature: str
    name: str
    count: int
    count_per_hectare: float
    mean_offset_world_units: float


@dataclass(frozen=True)
class Population:
    name: str
    count: int
    count_per_hectare: float
    clustering_ratio: float | None
    placement: PlacementDistribution = field(default_factory=PlacementDistribution)


@dataclass(frozen=True)
class Terrain:
    minimum_world_units: float
    maximum_world_units: float
    mean_world_units: float
    standard_deviation_world_units: float
    neighbour_rms_delta_world_units: float
    mean_slope_degrees: float
    slope_bands: tuple[Band, ...]
    height_bands: tuple[Band, ...]
    textures: tuple[TextureShare, ...]
    texture_transition_share: float = 0.0
    # Share of the map below the water table while water renders (Endor ponds 0.032, Mandalore canyons 0.090).
    water_bed_share: float = 0.0
    # Share of the playable area in the trail web (measure_trail_web_share); 0 when the map has no web.
    trail_web_share: float = 0.0


@dataclass(frozen=True)
class TeamLayout:
    team: str
    base_markers: tuple[str, ...]
    spawn_marker_count: float
    reinforcement_point_count: float
    build_pad_count: float


@dataclass(frozen=True)
class GameplayObjects:
    category: str
    count: int
    type_counts: dict[str, int]
    nearest_base_distances_world_units: tuple[float, ...] = ()
    lane_distances_world_units: tuple[float, ...] = ()
    nearest_capture_distances_world_units: tuple[float, ...] = ()


@dataclass(frozen=True)
class GameplayLayout:
    map: str
    num_players: int | None
    team_count: int
    teams: tuple[TeamLayout, ...]
    capture_point_count: int
    capture_type_names: tuple[str, ...]
    base_distances_world_units: tuple[float, ...]
    base_to_capture_distances_world_units: tuple[float, ...]
    objects: tuple[GameplayObjects, ...] = ()


@dataclass(frozen=True)
class GameplayProfile:
    maps: tuple[GameplayLayout, ...]
    player_counts: tuple[int, ...]
    team_counts: tuple[int, ...]
    teams: tuple[TeamLayout, ...]
    capture_point_count: float
    capture_type_names: tuple[str, ...]
    typical_base_distance_world_units: float | None
    typical_base_to_capture_distance_world_units: float | None


@dataclass(frozen=True)
class UrbanModules:
    """One map's urban city: module counts by class, its dense 500-unit cells and its wall-row spacing."""

    map: str
    class_counts: dict[str, int]
    module_count: int
    dense_cell_share_ratio: float
    # The city extent is the bounding box of the dense cells, streets and yards included, so it compares with a
    # build_district outline; dense cells alone would count only the packed wall rows.
    city_extent_hectares: float
    city_extent_module_count: int
    # Median spacing between fence rows across x and across y, ascending; one value when only one axis has rows.
    wall_row_spacing_world: tuple[float, ...]
    city_extent_class_counts: dict[str, int] = field(default_factory=dict)
    # Bounding box of every urban module over the map area: the share a new district outline should take.
    district_area_share_ratio: float = 0.0
    # Map edges ("left", "right", "bottom", "top") the module bounding box touches; an x and a y edge make a corner.
    touched_edges: tuple[str, ...] = ()
    edge_contact: str = URBAN_EDGE_CONTACT_INTERIOR
    module_centroid_world: tuple[float, float] = (0.0, 0.0)
    rampart_height_world: float = 0.0
    # None when no crest module stands on a rampart.
    rampart_width_world: float | None = None
    # How the ramparts run (lines, dashes, module spacing); None when no rampart line stands out.
    rampart_layout: ramparts.RampartLayout | None = None


@dataclass(frozen=True)
class PlayableObjectType:
    """One object type standing inside a map's playable bounds (measure_playable_object_types)."""

    name: str
    category: str
    slopes_degrees: tuple[float, ...]   # the slope under each object of the type
    # The (x, y) of each object of the type, in slopes_degrees' order; reference_dressing learns its spacing from them.
    positions_world: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class PlayableObjects:
    playable_hectares: float
    types: tuple[PlayableObjectType, ...]


@dataclass(frozen=True)
class PlayableInset:
    """World units from each map edge in to the playable bound on that side (measure_playable_inset_world)."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float


@dataclass(frozen=True)
class ReferenceProfile:
    maps: tuple[ReferenceMap, ...]
    kind: str
    area_hectares: float
    terrain: Terrain | None
    categories: tuple[Population, ...]
    prop_types: tuple[Population, ...]
    field_types: tuple[str, ...]
    backdrop_types: tuple[str, ...]
    planet_types: tuple[str, ...]
    road_path_types: tuple[str, ...]
    track_textures: tuple[str, ...] = ()
    nearby_dressing: tuple[Dressing, ...] = ()
    source: str = "shipped"
    gameplay_layout: GameplayProfile | None = None
    urban_modules: tuple[UrbanModules, ...] = ()
    # Filled by tools_reference (layer measurement needs census, which imports this module); None for space and for a
    # profile pooling several maps, whose maps each carry their own.
    layers: LayerProfiles | None = None


@dataclass
class ReferenceCache:
    maps: dict[str, ReferenceMap] = field(default_factory=dict)
    profiles: dict[str, ReferenceProfile] = field(default_factory=dict)
    stock_game: headless.Game | None = None
    discovery_completed: bool = False
    planet_profiles: dict[str, tuple[ReferenceProfile, ...]] = field(
        default_factory=dict
    )
    # Census frame type per land map path; tools_reference fills it, since census imports this module.
    frame_types: dict[str, str] = field(default_factory=dict)
    # Layer profiles per land map path, filled by tools_reference for the same reason.
    layers: dict[str, LayerProfiles] = field(default_factory=dict)
    # Playable inset per land map path (None: bounds unset), filled by tools_reference.read_playable_inset_world.
    playable_insets: dict[str, PlayableInset | None] = field(default_factory=dict)


# The server owns GameData for its run; weak keys also release replaced installs.
_CACHES: WeakKeyDictionary[GameData, ReferenceCache] = WeakKeyDictionary()
# Cache exclusions too: stock contexts must not reread campaign and story maps.
_DISCOVERED_MAPS: dict[tuple[str, int, int], kernel.MapInformation | None] = {}


def get_or_create_cache(game: GameData) -> ReferenceCache:
    if game not in _CACHES:
        _CACHES[game] = ReferenceCache()
    return _CACHES[game]


def read_reference_map(document: MapDocument, path: str, source: str) -> ReferenceMap:
    values: dict[str, list[str]] = {}
    wanted: set[str] = {
        "map.planet_name",
        "env.name",
        "env.skydome_primary",
        "env.skydome_secondary",
    }
    for setting in fields.list_fields(document):
        if setting.name not in wanted:
            continue
        values[setting.name] = [
            str(value)
            for target in setting.targets
            if (value := fields.read_value(document, setting.name, target))
        ]
    xmin, xmax, ymin, ymax = document.placement_bounds()
    planets: list[str] = values.get("map.planet_name", [])
    return ReferenceMap(
        path,
        document.kind,
        (xmax - xmin, ymax - ymin),
        planets[0] if planets else None,
        tuple(values.get("env.name", [])),
        tuple(
            values.get("env.skydome_primary", [])
            + values.get("env.skydome_secondary", [])
        ),
        source,
    )


def list_map_paths(game: GameData) -> tuple[str, ...]:
    cache: ReferenceCache = get_or_create_cache(game)
    if cache.discovery_completed:
        return tuple(cache.maps)
    for path in game.list("DATA/ART/MAPS/*.TED"):
        if path in cache.maps:
            continue
        fingerprint: str | None = game.source_fingerprint(path)
        identity: tuple[str, int, int] | None = None
        if fingerprint is not None:
            # Packed fingerprints name an entry; archive freshness distinguishes rewrites.
            source_file: Path = Path(json.loads(fingerprint)[1])
            stat: stat_result = source_file.stat()
            identity = (fingerprint, stat.st_size, stat.st_mtime_ns)
        information: kernel.MapInformation | None
        if identity is not None and identity in _DISCOVERED_MAPS:
            information = _DISCOVERED_MAPS[identity]
        else:
            information = kernel.read_map_information(game.read(path), min_players=MIN_SKIRMISH_PLAYERS)
            if identity is not None:
                _DISCOVERED_MAPS[identity] = information
        if information is None:
            continue
        source: str = "mod" if game.source_layer(path) in game.mods else "shipped"
        cache.maps[path] = ReferenceMap(path, information.kind, information.size_world_units,
                                       information.planet, information.environments,
                                       information.skydomes, source)
    cache.discovery_completed = True
    return tuple(cache.maps)


def list_reference_maps(
    game: GameData, kind: str | None = None, planet: str | None = None
) -> tuple[ReferenceMap, ...]:
    cache: ReferenceCache = get_or_create_cache(game)
    paths: tuple[str, ...] = list_map_paths(game)
    found: list[ReferenceMap] = []
    for path in paths:
        reference: ReferenceMap = cache.maps[path]
        if kind is not None and reference.kind != kind:
            continue
        tags: tuple[str, ...] = (reference.planet or "",) + reference.environments
        if planet is None or planet.casefold() in {tag.casefold() for tag in tags}:
            found.append(reference)
    return tuple(found)


def compute_clustering_ratio(
    points: np.ndarray, area_square_world_units: float
) -> float | None:
    count: int = len(points)
    if count < MIN_CLUSTERING_OBJECTS:
        return None
    nearest: np.ndarray = nearest_distances(points, points, exclude_self=True)
    expectation_world_units: float = (
        sqrt(area_square_world_units / count) / UNIFORM_NEAREST_NEIGHBOUR_FACTOR
    )
    return float(nearest.mean()) / expectation_world_units


def _sample_polyline(points: np.ndarray) -> np.ndarray:
    samples: list[np.ndarray] = []
    for first, last in zip(points, points[1:]):
        steps: int = max(1, int(np.ceil(np.linalg.norm(last - first) / FEATURE_SAMPLE_SPACING_WORLD_UNITS)))
        samples.append(np.linspace(first, last, steps + 1))
    return np.concatenate(samples) if samples else points.reshape(-1, 2)


def _feature_points(document: MapDocument) -> tuple[np.ndarray, np.ndarray, set[str]]:
    roads: list[np.ndarray] = []
    cliffs: list[np.ndarray] = []
    names: set[str] = set()
    sidecar_paths: tuple[paths.StoredPath, ...] = getattr(getattr(document, "sidecar", None), "paths", ())
    for path in sidecar_paths:
        is_road: bool = paths.is_land_route(path.recipe)
        if path.recipe.kind == "Cliff":
            cliffs.append(_sample_polyline(paths.curve_of(path.points)[0]))
        elif is_road and (path.recipe.texture or path.recipe.track == "Road track"):
            roads.append(_sample_polyline(paths.curve_of(path.points)[0]))
            names.add(path.name)
    for track in document.tracks or ():
        # Tracks also carry water and lights; only explicit road textures describe a route.
        tokens: set[str] = set(track.texture.casefold().replace(".", "_").replace("-", "_").split("_"))
        if tokens.intersection({"road", "roads", "street", "path"}) and track.points:
            roads.append(_sample_polyline(np.asarray(track.points)[:, :2]))
            names.add(track.texture)
    if document.kind == "land":
        rows: np.ndarray
        columns: np.ndarray
        rows, columns = np.nonzero(slope_rule.slope_plane(document.heights) >= CLIFF_SLOPE_DEGREES)
        cliffs.append(np.column_stack((columns, rows)) * GRID_SPACING_WORLD_UNITS)
    return (np.concatenate(roads) if roads else np.empty((0, 2)),
            np.concatenate(cliffs) if cliffs else np.empty((0, 2)), names)


def _placement_distribution(points: np.ndarray, document: MapDocument, terrain: Terrain | None,
                            roads: DistanceTargets, cliffs: DistanceTargets, slopes: np.ndarray | None) -> PlacementDistribution:
    z: np.ndarray = points[:, 2]
    if terrain is None:
        return PlacementDistribution(z_mean_world_units=float(z.mean()),
                                     z_standard_deviation_world_units=float(z.std()),
                                     z_minimum_world_units=float(z.min()), z_maximum_world_units=float(z.max()))
    columns: np.ndarray = np.clip(np.rint(points[:, 0] / GRID_SPACING_WORLD_UNITS).astype(int), 0, document.heights.shape[1] - 1)
    rows: np.ndarray = np.clip(np.rint(points[:, 1] / GRID_SPACING_WORLD_UNITS).astype(int), 0, document.heights.shape[0] - 1)
    sampled_slopes: np.ndarray = slopes[rows, columns]
    heights: np.ndarray = document.heights[rows, columns] * document.height_scale
    slope_shares: tuple[Band, ...] = _compute_bands(sampled_slopes, SLOPE_BAND_EDGES_DEGREES[1:-1], tuple(band.name for band in terrain.slope_bands))
    height_shares: tuple[Band, ...] = _compute_bands(heights, HEIGHT_BAND_EDGES_WORLD_UNITS, tuple(band.name for band in terrain.height_bands))
    return PlacementDistribution(
        {band.name: band.area_share for band in slope_shares},
        {band.name: band.area_share for band in height_shares},
        _distance_bands(points[:, :2], roads), _distance_bands(points[:, :2], cliffs))


def _distance_bands(points: np.ndarray, targets: DistanceTargets) -> tuple[Band, ...]:
    if isinstance(targets, np.ndarray) and not len(targets):
        return ()
    return _compute_bands(nearest_distances(points, targets), DISTANCE_BAND_EDGES_WORLD_UNITS,
                          ("beside", "near", "far"))


def _compute_dressing(groups: dict[str, list[tuple[float, float, float]]], area_hectares: float,
                      roads: DistanceTargets, cliffs: DistanceTargets) -> tuple[Dressing, ...]:
    dressing: list[Dressing] = []
    for feature, targets in (("road", roads), ("cliff", cliffs)):
        for name, positions in sorted(groups.items()):
            distances: np.ndarray = nearest_distances(np.asarray(positions)[:, :2], targets)
            nearby: np.ndarray = distances[distances < NEAR_FEATURE_WORLD_UNITS]
            if nearby.size:
                dressing.append(Dressing(feature, name, len(nearby), len(nearby) / area_hectares, float(nearby.mean())))
    return tuple(dressing)


def _compute_populations(
    groups: dict[str, list[tuple[float, float, float]]], area_hectares: float,
    document: MapDocument, terrain: Terrain | None, roads: DistanceTargets, cliffs: DistanceTargets, slopes: np.ndarray | None
) -> tuple[Population, ...]:
    return tuple(
        Population(
            name,
            len(points),
            len(points) / area_hectares,
            compute_clustering_ratio(
                np.asarray(points)[:, :2], area_hectares * HECTARE_SQUARE_WORLD_UNITS
            ),
            _placement_distribution(np.asarray(points), document, terrain, roads, cliffs, slopes),
        )
        for name, points in sorted(groups.items())
    )


def _compute_bands(
    values: np.ndarray, edges: tuple[float, ...], names: tuple[str, ...]
) -> tuple[Band, ...]:
    bounds: tuple[float | None, ...] = (None, *edges, None)
    return tuple(
        Band(
            name,
            lower,
            upper,
            float(
                np.mean(
                    (
                        (values >= lower)
                        if lower is not None
                        else np.ones(values.shape, bool)
                    )
                    & (
                        (values < upper)
                        if upper is not None
                        else np.ones(values.shape, bool)
                    )
                )
            ),
        )
        for name, lower, upper in zip(names, bounds, bounds[1:])
    )


def _band_shares(
    weights: np.ndarray, values: np.ndarray, bands: tuple[Band, ...]
) -> dict[str, float | None]:
    shares: dict[str, float | None] = {}
    for band in bands:
        mask: np.ndarray = np.ones(values.shape, bool)
        if band.lower is not None:
            mask &= values >= band.lower
        if band.upper is not None:
            mask &= values < band.upper
        shares[band.name] = float(weights[mask].mean()) if np.any(mask) else None
    return shares


def _read_material(document: MapDocument, slot: int) -> Material:
    defaults: Material = Material()
    return Material(
        hole=_read_material_value(document, slot, "hole", defaults.hole),
        hard_edge=_read_material_value(document, slot, "hard_edge", defaults.hard_edge),
        texture_scale_world_units=_read_material_value(document, slot, "texture_scale", defaults.texture_scale_world_units),
        z_angle_degrees=_read_material_value(document, slot, "z_angle", defaults.z_angle_degrees),
        tilt_angle_degrees=_read_material_value(document, slot, "tilt_angle", defaults.tilt_angle_degrees),
        diffuse=_read_material_value(document, slot, "diffuse", defaults.diffuse),
        specular=_read_material_value(document, slot, "specular", defaults.specular),
        normal_texture=_read_material_value(document, slot, "normal", defaults.normal_texture),
    )


def _read_material_value(document: MapDocument, slot: int, name: str, default: MaterialValue) -> MaterialValue:
    value: object = fields.read_value(document, "terrain.layer_" + name, {"slot": slot})
    if value is None:
        return default
    return cast(MaterialValue, tuple(value) if isinstance(default, tuple) else value)


def _texture_transitions(layers: np.ndarray) -> float:
    differences: np.ndarray = np.concatenate((np.diff(layers, axis=0).ravel(),
                                              np.diff(layers, axis=1).ravel()))
    return float(np.mean(differences != 0)) if differences.size else 0.0


def measure_playable_inset_world(document: MapDocument) -> PlayableInset | None:
    """The land map's playable inset per side, or None on a space map or when the bounds are unset (a new map stores
    them inverted, as build_playable_mask also reads)."""
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    if document.kind != "land" or bounds is None:
        return None
    is_inverted: bool = bounds[0][0] >= bounds[1][0] or bounds[0][1] >= bounds[1][1]
    if is_inverted:
        return None
    map_min_x: float
    map_max_x: float
    map_min_y: float
    map_max_y: float
    map_min_x, map_max_x, map_min_y, map_max_y = document.placement_bounds()
    min_x_world: float
    min_y_world: float
    max_x_world: float
    max_y_world: float
    (min_x_world, min_y_world), (max_x_world, max_y_world) = bounds
    return PlayableInset(min_x_world - map_min_x, min_y_world - map_min_y,
                         map_max_x - max_x_world, map_max_y - max_y_world)


def build_playable_mask(document: MapDocument) -> np.ndarray:
    """Vertices inside the playable bounds, or an inset interior when the bounds cover the whole map or are unset."""
    world: np.ndarray = document.heights
    grid_y: np.ndarray
    grid_x: np.ndarray
    grid_y, grid_x = np.indices(world.shape, dtype=np.float64) * shaping.CELL
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    if bounds is None:
        bounds = ((0.0, 0.0), (float(grid_x.max()), float(grid_y.max())))
    min_x_world: float
    min_y_world: float
    max_x_world: float
    max_y_world: float
    (min_x_world, min_y_world), (max_x_world, max_y_world) = bounds
    interior: np.ndarray = ((grid_x >= min_x_world) & (grid_x <= max_x_world)
                            & (grid_y >= min_y_world) & (grid_y <= max_y_world))
    if interior.all() or not interior.any():
        # Full-map or unset/inverted bounds have no usable frame; use an inset interior.
        border_world: float = min(float(grid_x.max()), float(grid_y.max())) * PLAYABLE_FALLBACK_BORDER_SIDE_RATIO
        interior = ((grid_x >= border_world) & (grid_x <= grid_x.max() - border_world)
                    & (grid_y >= border_world) & (grid_y <= grid_y.max() - border_world))
    if not interior.any() or interior.all():
        raise ValueError("The playable mask needs both interior and border vertices")
    return interior


def measure_playable_object_types(document: MapDocument, provider: TemplateProvider) -> PlayableObjects:
    """Every object type inside the playable bounds (build_playable_mask) with its category and the slope under each
    object; the playable area is the denominator, since rim scenery outside it is the frame's, not the dressing's."""
    playable: np.ndarray = build_playable_mask(document)
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    rows: int
    columns: int
    rows, columns = playable.shape
    found: dict[str, tuple[str, list[float], list[tuple[float, float]]]] = {}
    for placed in document.objects:
        column: int = min(max(round(placed.position[0] / shaping.CELL), 0), columns - 1)
        row: int = min(max(round(placed.position[1] / shaping.CELL), 0), rows - 1)
        if not playable[row, column]:
            continue
        name: str = provider.type_name(placed).upper()
        if name not in found:
            found[name] = (provider.category(templates.TemplateChoice(name, "map", placed.type_crc)), [], [])
        found[name][1].append(float(slopes_degrees[row, column]))
        found[name][2].append((float(placed.position[0]), float(placed.position[1])))
    playable_hectares: float = float(np.count_nonzero(playable)) * shaping.CELL ** 2 / HECTARE_SQUARE_WORLD_UNITS
    return PlayableObjects(playable_hectares, tuple(PlayableObjectType(name, category, tuple(slopes), tuple(positions))
                                                    for name, (category, slopes, positions) in sorted(found.items())))


def read_water_level_world(document: MapDocument) -> float | None:
    """The water table height while water renders, else None."""
    mode: object = fields.read_value(document, "terrain.water_render_mode")
    if str(mode).casefold() not in ("water", "1"):
        return None
    level: object = fields.read_value(document, "terrain.water_table_height")
    return float(level) if level is not None else None


def measure_water_bed_share(document: MapDocument) -> float:
    """Share of the map below the water table; 0 while water does not render, since dry ground below it is no bed."""
    level_world: float | None = read_water_level_world(document)
    if level_world is None:
        return 0.0
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    return float(np.mean(world < level_world))


def is_trail_texture(name: str) -> bool:
    folded: str = name.casefold()
    is_trail_family: bool = any(family in folded for family in TRAIL_TEXTURE_NAME_FAMILIES)
    return is_trail_family and not any(family in folded for family in TRAIL_EXCLUDED_NAME_FAMILIES)


_TRAIL_SLOT_CHOICES: dict[bytes, dict[int, str]] = {}


def _thin_and_prune(mask: np.ndarray) -> np.ndarray:
    # regularity imports this module for its sidecar keys, so its thinning is imported where it is used.
    from .regularity import thin_road_mask

    return route_profile.prune_spurs(thin_road_mask(mask))


def _is_painted_in_long_pieces(painted: np.ndarray, playable: np.ndarray, trails: np.ndarray | None = None) -> bool:
    """Whether a slot's paint lies mostly in long pieces (route_profile.TRAIL_SLOT_MIN_LONG_PIECE_RATIO), read
    together with the trails already chosen when given: a core strip down the middle of trails is painted in route-
    long pieces that only join up through the trail paint beside them, so only its paint beside those trails counts."""
    together: np.ndarray = painted if trails is None else painted | trails
    counted: np.ndarray = painted
    if trails is not None:
        counted = painted & relief_raster.grow_mask(trails, TRAIL_CORE_STRIP_REACH_VERTICES)
    web: np.ndarray = route_profile.clean_trail_web(together, playable)
    share: float = route_profile.measure_long_piece_share(web, _thin_and_prune(web),
                                                         route_profile.TRAIL_SLOT_MIN_PIECE_WORLD, counted)
    return share >= route_profile.TRAIL_SLOT_MIN_LONG_PIECE_RATIO


def read_carved_trail_slots(document: MapDocument) -> list[int]:
    """The slots the agent recorded carving routes with (CARVED_TRAIL_SLOTS_KEY), sorted; empty on shipped maps."""
    return sorted(json.loads(dict(document.sidecar.extra).get(CARVED_TRAIL_SLOTS_KEY, "[]")))


def find_trail_slots(document: MapDocument) -> dict[int, str]:
    """Recorded road and core slots, else dirt/sand inferred from long painted pieces outside the base ground.

    Shipped maps have no route records, so their texture geometry supplies the carrier evidence.
    """
    playable: np.ndarray = build_playable_mask(document)
    names: tuple[str, ...] = tuple(document.layer_names or ())
    carved_slots: list[int] = read_carved_trail_slots(document)
    if carved_slots:
        # Recorded carriers are authoritative. Inferring extra sand/dirt slots after painting adds unrelated
        # ground patches to the web and can make its unchanged roads fail the long-piece network rule.
        core_slot: str | None = dict(document.sidecar.extra).get(ROUTE_CORE_SLOT_KEY)
        recorded_slots: set[int] = set(carved_slots)
        if core_slot is not None:
            recorded_slots.add(int(core_slot))
        return {slot: names[slot] for slot in sorted(recorded_slots)}
    digest: bytes = hashlib.sha256(document.layers.tobytes() + np.packbits(playable).tobytes()
                                   + "|".join(names).encode("utf-8")
                                   ).digest()
    if digest in _TRAIL_SLOT_CHOICES:
        return dict(_TRAIL_SLOT_CHOICES[digest])
    base_slot: int = int(np.argmax(np.bincount(document.layers[playable], minlength=len(names))))
    candidates: dict[int, str] = {slot: name for slot, name in enumerate(names)
                                  if slot != base_slot and is_trail_texture(name)}
    chosen: dict[int, str] = {slot: name for slot, name in candidates.items()
                              if _is_painted_in_long_pieces((document.layers == slot) & playable, playable)}
    trails: np.ndarray = np.isin(document.layers, list(chosen)) & playable
    if trails.any():
        chosen.update({slot: name for slot, name in candidates.items() if slot not in chosen
                       and _is_painted_in_long_pieces((document.layers == slot) & playable, playable, trails)})
    if len(_TRAIL_SLOT_CHOICES) >= TRAIL_SLOT_CACHE_SIZE:
        _TRAIL_SLOT_CHOICES.pop(next(iter(_TRAIL_SLOT_CHOICES)))
    _TRAIL_SLOT_CHOICES[digest] = chosen
    return dict(chosen)


def protected_plate_mask(document: MapDocument) -> np.ndarray:
    """Vertices inside the recorded base plates and district areas; empty on shipped maps, which record none."""
    protected: np.ndarray = np.zeros(document.layers.shape, dtype=bool)
    extra: dict[str, str] = dict(document.sidecar.extra)
    for key in (BASE_PLATE_AREAS_KEY, DISTRICT_ROUTE_AREAS_KEY):
        polygons: list[list[list[float]]] = json.loads(extra.get(key, "[]"))
        for polygon in polygons:
            protected |= masking.polygon_plane(tuple(tuple(point) for point in polygon), protected.shape)
    return protected


def find_trail_slot_mask(document: MapDocument) -> np.ndarray:
    """Playable cells painted with a trail slot at any slope: the route layer reads the web's shape from it, since
    the slope cut find_trail_web makes for the share breaks trails where they climb."""
    return np.isin(document.layers, list(find_trail_slots(document))) & build_playable_mask(document)


def find_trail_network(document: MapDocument) -> np.ndarray:
    """The cleaned trail web (route_profile.clean_trail_web of find_trail_slot_mask, at any slope) when it is a
    painted network (route_profile.is_trail_network) and not ground-zone paint (find_ground_zone), else empty: the
    one network rule the route profile, the purpose census and find_trail_web read. Recorded plates and district pavement stay in the web (roads meet there) but out
    of the verdict: build_base_site paints plates in dirt or sand, and plates apart from the web read as short
    pieces. The pieces are measured with the plates in: the forest map's base and pad plates held 37% of its web,
    and cutting them out split a connected web into pieces under the network rule's length."""
    web: np.ndarray
    is_zone: bool
    web, is_zone = _read_painted_network(document)
    return np.zeros_like(web) if is_zone else web


def find_ground_zone(document: MapDocument) -> np.ndarray:
    """The cleaned web of the inferred dirt and sand slots when it passes the network rule but is ground-zone paint
    (route_profile.is_ground_zone: shipped Dantooine's dirt half), else empty. The zone is no trail web: its slots are
    patch ground that paint_from_reference paints, and the map has no route profile."""
    web: np.ndarray
    is_zone: bool
    web, is_zone = _read_painted_network(document)
    return web if is_zone else np.zeros_like(web)


def _read_painted_network(document: MapDocument) -> tuple[np.ndarray, bool]:
    """(web, is_zone): the cleaned trail-slot web when it passes the network rule, else empty, and whether it is
    ground-zone paint. Only inferred slots can be a zone: recorded carriers are routes the agent carved, and a carved
    web too wide must stay a web for the route gates to judge."""
    playable: np.ndarray = build_playable_mask(document)
    web: np.ndarray = route_profile.clean_trail_web(find_trail_slot_mask(document), playable)
    counted: np.ndarray = ~protected_plate_mask(document)
    if not route_profile.is_trail_network(web, _thin_and_prune(web), playable, counted):
        return np.zeros_like(web), False
    is_inferred: bool = not read_carved_trail_slots(document)
    return web, is_inferred and route_profile.is_ground_zone(web, counted)


def find_trail_web(document: MapDocument) -> np.ndarray:
    """Playable cells painted with a trail slot on ground under TRAIL_MAX_SLOPE_DEGREES, when the trail paint is a
    network (find_trail_network); else empty. The paint census reads it as the trail mask."""
    if not find_trail_network(document).any():
        return np.zeros(document.layers.shape, dtype=bool)
    gentle: np.ndarray = slope_rule.slope_plane(document.heights) < TRAIL_MAX_SLOPE_DEGREES
    return find_trail_slot_mask(document) & gentle


def measure_trail_web_share(document: MapDocument) -> float:
    """Share of the playable area in the trail web: the learned default for plan_layout's trail mesh."""
    share: float = float(np.count_nonzero(find_trail_web(document)) / np.count_nonzero(build_playable_mask(document)))
    return share if share >= TRAIL_WEB_MIN_SHARE_RATIO else 0.0


def _to_cells(distance_world: float) -> int:
    return round(distance_world / shaping.CELL)


def find_crossable_mask(document: MapDocument, mobility: str) -> np.ndarray:
    """Cells whose passability code mobility crosses (balance.crossable); every cell on a map without a passability
    plane. Object footprints are left out: a reference opened headless reports no occupied cells, and a session is
    judged against its reference on the same terms."""
    passability: np.ndarray | None = getattr(document, "passability", None)
    if passability is None:
        return np.ones(document.heights.shape, dtype=bool)
    return balance.crossable(passability, mobility)


def _pick_group_cells(mask: np.ndarray, score: np.ndarray, merge_steps: int) -> list[tuple[int, int]]:
    """One cell per group of mask cells within merge_steps of each other: the group's highest score."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.nonzero(mask)
    labels: np.ndarray
    labels, _ = relief_raster.label_components(relief_raster.grow_mask(mask, merge_steps))
    groups: np.ndarray = labels[rows, cols]
    picked: list[tuple[int, int]] = []
    for group in np.unique(groups):
        member_rows: np.ndarray = rows[groups == group]
        member_cols: np.ndarray = cols[groups == group]
        best: int = int(np.argmax(score[member_rows, member_cols]))
        picked.append((int(member_rows[best]), int(member_cols[best])))
    return picked


def _find_peak_cells(field: np.ndarray, radius_world: float, min_value: float,
                     region: np.ndarray) -> list[tuple[int, int]]:
    """Cells of region where field reaches min_value and is highest within radius_world; one per flat top."""
    in_region: np.ndarray = np.where(region, field, -np.inf)
    highest: np.ndarray = relief_raster.reduce_window(in_region, _to_cells(radius_world), np.maximum)
    return _pick_group_cells(region & (field >= min_value) & (in_region >= highest), field, 1)


def find_corridor_skeleton(document: MapDocument) -> route_profile.CorridorSkeleton:
    """The implied route graph: the skeleton of the playable ground a CORRIDOR_MOBILITY unit crosses,
    closed by CORRIDOR_SMOOTH_STEPS; the corridor width everywhere; chokes, the narrowest skeleton cell within
    CHOKE_SEARCH_RADIUS_WORLD when under CHOKE_MAX_WIDTH_WORLD; dead ends; and the dead ends within RIM_REACH_WORLD of
    the playable edge where a road can stand (rim exits, _can_road_stand_at). Painted trails play no part, so it
    measures maps without them."""
    playable: np.ndarray = build_playable_mask(document)
    crossable: np.ndarray = relief_raster.drop_small_components(
        find_crossable_mask(document, CORRIDOR_MOBILITY) & playable, CORRIDOR_MIN_PIECE_CELLS)
    ground: np.ndarray = relief_raster.shrink_mask(relief_raster.grow_mask(crossable, CORRIDOR_SMOOTH_STEPS),
                                                   CORRIDOR_SMOOTH_STEPS) & playable
    skeleton: np.ndarray = _thin_and_prune(ground)
    width_world: np.ndarray = relief_raster.measure_distance_cells(~ground) * 2 * shaping.CELL
    narrowest_world: np.ndarray = relief_raster.reduce_window(
        np.where(skeleton, width_world, np.inf), _to_cells(CHOKE_SEARCH_RADIUS_WORLD), np.minimum)
    is_choke: np.ndarray = skeleton & (width_world <= narrowest_world) & (width_world <= CHOKE_MAX_WIDTH_WORLD)
    dead_ends: list[tuple[int, int]] = route_profile.list_dead_end_cells(skeleton)
    rim_distance_world: np.ndarray = relief_raster.measure_distance_cells(~playable) * shaping.CELL
    touching_slope_degrees: np.ndarray = layout_planner.measure_cell_touching_slope_degrees(
        slope_rule.slope_plane(document.heights))
    rim_exits: tuple[tuple[int, int], ...] = tuple(
        cell for cell in dead_ends
        if rim_distance_world[cell] <= RIM_REACH_WORLD and _can_road_stand_at(touching_slope_degrees, cell))
    return route_profile.CorridorSkeleton(
        ground, skeleton, width_world, tuple(_pick_group_cells(is_choke, -width_world, CHOKE_MERGE_STEPS)),
        tuple(dead_ends), rim_exits)


def _can_road_stand_at(touching_slope_degrees: np.ndarray, cell: tuple[int, int]) -> bool:
    """Whether a road can end at vertex cell: its planning cell touches no ground over the climb limit, the
    planner's rule for a road cell (layout_planner's climb_mask). A rim exit no road can reach is no place the
    routes could serve (Endor seed 0: a corridor dead end on 26.2-degree ground)."""
    planning_cell: tuple[int, int] = layout_planner.to_cell(
        (cell[1] * shaping.CELL, cell[0] * shaping.CELL), touching_slope_degrees.shape)
    return bool(touching_slope_degrees[planning_cell] <= slope_map.threshold_degrees())


def measure_relief_corridor_width_world(document: MapDocument) -> float:
    """The median corridor width of the relief alone: the medial axis of the playable ground off heaps
    and water, closed by CORRIDOR_SMOOTH_STEPS, and twice its clearance there. A generated map reads it before
    dressing makes passability corridors (find_corridor_skeleton); 0 without open ground."""
    playable: np.ndarray = build_playable_mask(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    level_world: float | None = read_water_level_world(document)
    water: np.ndarray = heights_world < level_world if level_world is not None else np.zeros_like(playable)
    open_ground: np.ndarray = playable & ~relief_profile.find_outcrops(heights_world, playable) & ~water
    ground: np.ndarray = relief_raster.shrink_mask(relief_raster.grow_mask(open_ground, CORRIDOR_SMOOTH_STEPS),
                                                   CORRIDOR_SMOOTH_STEPS) & playable
    skeleton: np.ndarray = _thin_and_prune(ground)
    if not skeleton.any():
        return 0.0
    width_world: np.ndarray = relief_raster.measure_distance_cells(~ground) * 2 * shaping.CELL
    return float(np.median(width_world[skeleton]))


@dataclass(frozen=True, eq=False)
class _PlacePlanes:
    """The terrain planes places are read from (read_destination_map)."""
    playable: np.ndarray
    water: np.ndarray
    open_ground: np.ndarray                # playable, crossable for OPEN_GROUND_MOBILITY, off heaps and water
    open_radius_world: np.ndarray          # distance to the nearest blocker or the playable edge
    rise_world: np.ndarray                 # height over the RISE_TREND_SCALE_WORLD trend
    ring_blocked_ratio: np.ndarray         # share of the POCKET_RING_RADIUS_WORLD ring that is blocked
    heap_distance_world: np.ndarray


@dataclass(frozen=True, eq=False)
class _PlacePoints:
    """World (x, y) points of a map's markers and structures by place kind, and of its props."""
    by_kind: dict[str, np.ndarray]
    props: np.ndarray


def _measure_ring_blocked_ratio(blocked: np.ndarray) -> np.ndarray:
    """Per cell, the share of POCKET_RING_SAMPLES points on its POCKET_RING_RADIUS_WORLD ring that are blocked; the
    grid edge repeats outward."""
    radius_cells: float = POCKET_RING_RADIUS_WORLD / shaping.CELL
    pad_cells: int = ceil(radius_cells)
    padded: np.ndarray = np.pad(blocked, pad_cells, mode="edge")
    blocked_count: np.ndarray = np.zeros(blocked.shape)
    for angle in np.linspace(0.0, 2.0 * pi, POCKET_RING_SAMPLES, endpoint=False):
        row_start: int = pad_cells + round(radius_cells * sin(angle))
        col_start: int = pad_cells + round(radius_cells * cos(angle))
        blocked_count += padded[row_start:row_start + blocked.shape[0], col_start:col_start + blocked.shape[1]]
    return blocked_count / POCKET_RING_SAMPLES


def _read_place_planes(document: MapDocument) -> _PlacePlanes:
    playable: np.ndarray = build_playable_mask(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    heap: np.ndarray = relief_profile.find_outcrops(heights_world, playable)
    level_world: float | None = read_water_level_world(document)
    water: np.ndarray = (heights_world < level_world) & playable if level_world is not None else np.zeros_like(playable)
    blocked: np.ndarray = heap | water | ~find_crossable_mask(document, OPEN_GROUND_MOBILITY)
    open_ground: np.ndarray = playable & ~blocked
    return _PlacePlanes(
        playable, water, open_ground, relief_raster.measure_distance_cells(~open_ground) * shaping.CELL,
        heights_world - relief_raster.low_pass_relief(heights_world, route_profile.RISE_TREND_SCALE_WORLD),
        _measure_ring_blocked_ratio(blocked), relief_raster.measure_distance_cells(heap) * shaping.CELL)


def _read_place_points(document: MapDocument, provider: TemplateProvider,
                       planned_places: dict[str, tuple[tuple[float, float], ...]] | None = None) -> _PlacePoints:
    """planned_places (by place kind) stand in for a kind document has none of yet: the routes layer runs before the
    gameplay layer marks the bases and the dressing layer builds the landmark structures."""
    markers: tuple[gameplay.Row, ...] = gameplay.marker_report(document, provider).rows
    positions: dict[str, list[tuple[float, float]]] = {kind: [] for kind in POINT_PLACE_REACHES_WORLD}
    for row in markers:
        kind: str | None = MARKER_PLACE_KINDS.get(row.kind)
        # A start marker without a team is no player's base (an unassigned marker).
        is_player_base: bool = row.kind is not gameplay.Kind.START or row.team is not None
        if kind is not None and is_player_base:
            positions[kind].append(tuple(row.position[:2]))
    marker_ids: set[int] = {row.objectid for row in markers}
    props: list[tuple[float, float]] = []
    for placed in (item for item in document.objects if item.objectid not in marker_ids):
        choice: templates.TemplateChoice = templates.TemplateChoice(provider.type_name(placed), "map", placed.type_crc)
        category: str = provider.category(choice).casefold()
        if any(word in category for word in STRUCTURE_CATEGORY_WORDS):
            positions[route_profile.PLACE_STRUCTURE].append(tuple(placed.position[:2]))
        elif PROP_CATEGORY_WORD in category:
            props.append(tuple(placed.position[:2]))
    for kind, planned in (planned_places or {}).items():
        if not positions[kind]:
            positions[kind].extend(planned)
    return _PlacePoints({kind: np.asarray(points, dtype=np.float64).reshape(-1, 2)
                         for kind, points in positions.items()}, np.asarray(props, dtype=np.float64).reshape(-1, 2))


def _rasterize_points(points_world: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Per cell, how many of the (x, y) points fall on it."""
    counts: np.ndarray = np.zeros(shape)
    rows: np.ndarray = np.clip(np.rint(points_world[:, 1] / shaping.CELL).astype(int), 0, shape[0] - 1)
    cols: np.ndarray = np.clip(np.rint(points_world[:, 0] / shaping.CELL).astype(int), 0, shape[1] - 1)
    np.add.at(counts, (rows, cols), 1)
    return counts


def _count_points_within(points_world: np.ndarray, radius_world: float, shape: tuple[int, int]) -> np.ndarray:
    radius_cells: int = _to_cells(radius_world)
    offsets: np.ndarray = np.arange(-radius_cells, radius_cells + 1)
    disk: np.ndarray = (offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius_cells ** 2).astype(np.float64)
    return np.rint(relief_raster.convolve(_rasterize_points(points_world, shape), disk))


def _is_near_points(points_world: np.ndarray, reach_world: float, shape: tuple[int, int]) -> np.ndarray:
    """Cells within reach_world of any of the (x, y) points; maps hold tens of markers, so one pass per point."""
    y_world: np.ndarray
    x_world: np.ndarray
    y_world, x_world = np.indices(shape) * shaping.CELL
    is_near: np.ndarray = np.zeros(shape, dtype=bool)
    for point_x_world, point_y_world in points_world:
        is_near |= np.hypot(x_world - point_x_world, y_world - point_y_world) <= reach_world
    return is_near


def _find_pocket_ground(planes: _PlacePlanes) -> np.ndarray:
    return planes.ring_blocked_ratio >= POCKET_MIN_BLOCKED_RATIO


def _find_clearing_ground(planes: _PlacePlanes) -> np.ndarray:
    open_nearby_world: np.ndarray = relief_raster.reduce_window(
        planes.open_radius_world, _to_cells(route_profile.CLEARING_SEARCH_RADIUS_WORLD), np.maximum)
    return open_nearby_world >= route_profile.CLEARING_MIN_OPEN_RADIUS_WORLD


def read_pocket_ground(document: MapDocument) -> np.ndarray:
    """Vertices where a trail node serves a pocket: the pocket serves mask read_destination_map labels by."""
    return _find_pocket_ground(_read_place_planes(document))


def _build_serves_masks(planes: _PlacePlanes, points: _PlacePoints) -> dict[str, np.ndarray]:
    """Per place kind, the cells where a trail node serves a place of that kind."""
    shape: tuple[int, int] = planes.playable.shape
    serves: dict[str, np.ndarray] = {kind: _is_near_points(points.by_kind[kind], reach_world, shape)
                                     for kind, reach_world in POINT_PLACE_REACHES_WORLD.items()}
    serves.update({
        route_profile.PLACE_POND: (relief_raster.measure_distance_cells(planes.water) * shaping.CELL
                                   <= SHORE_REACH_WORLD),
        route_profile.PLACE_RIM_EXIT: (relief_raster.measure_distance_cells(~planes.playable) * shaping.CELL
                                       <= RIM_REACH_WORLD),
        route_profile.PLACE_OVERLOOK: planes.rise_world >= OVERLOOK_MIN_RISE_WORLD,
        route_profile.PLACE_POCKET: _find_pocket_ground(planes),
        route_profile.PLACE_CLEARING: _find_clearing_ground(planes),
        route_profile.PLACE_PROP_CLUSTER: (_count_points_within(points.props, PROP_CLUSTER_RADIUS_WORLD, shape)
                                           >= PROP_CLUSTER_MIN_PROPS)})
    return serves


def _make_cell_destination(kind: str, cell: tuple[int, int], reach_world: float) -> route_profile.Destination:
    return route_profile.Destination(kind, (cell[1] * shaping.CELL, cell[0] * shaping.CELL), np.array([cell]),
                                     reach_world)


def _list_area_destinations(kind: str, area: np.ndarray, min_cells: int, anchor_score: np.ndarray,
                            reach_world: float) -> list[route_profile.Destination]:
    """One place per piece of area of at least min_cells, anchored at its highest anchor_score."""
    labels: np.ndarray
    labels, _ = relief_raster.label_components(area)
    sizes: np.ndarray = np.bincount(labels.ravel())
    destinations: list[route_profile.Destination] = []
    for label in (index for index in range(1, len(sizes)) if sizes[index] >= min_cells):
        footprint: np.ndarray = np.argwhere(labels == label)
        anchor: np.ndarray = footprint[int(np.argmax(anchor_score[footprint[:, 0], footprint[:, 1]]))]
        destinations.append(route_profile.Destination(
            kind, (float(anchor[1]) * shaping.CELL, float(anchor[0]) * shaping.CELL), footprint, reach_world))
    return destinations


def _list_destinations(planes: _PlacePlanes, points: _PlacePoints,
                       corridor: route_profile.CorridorSkeleton) -> tuple[route_profile.Destination, ...]:
    """Every place, in PLACE_KINDS order. Ponds anchor at their middle and pockets at their most enclosed cell; a
    clearing is reached when a route enters its open disk."""
    marked: list[route_profile.Destination] = [
        route_profile.Destination(kind, (float(x_world), float(y_world)),
                                  np.argwhere(_rasterize_points(np.array([[x_world, y_world]]), planes.playable.shape)),
                                  reach_world)
        for kind, reach_world in POINT_PLACE_REACHES_WORLD.items() for x_world, y_world in points.by_kind[kind]]
    pockets: np.ndarray = planes.open_ground & (planes.ring_blocked_ratio >= POCKET_MIN_BLOCKED_RATIO)
    prop_counts: np.ndarray = _count_points_within(points.props, PROP_CLUSTER_RADIUS_WORLD, planes.playable.shape)
    found: list[route_profile.Destination] = [
        *marked,
        *_list_area_destinations(route_profile.PLACE_POND, planes.water, POND_MIN_CELLS,
                                 relief_raster.measure_distance_cells(~planes.water), POND_REACH_WORLD),
        *(_make_cell_destination(route_profile.PLACE_RIM_EXIT, cell, route_profile.PLACE_REACH_WORLD)
          for cell in corridor.rim_exit_cells),
        *(_make_cell_destination(route_profile.PLACE_OVERLOOK, cell, route_profile.PLACE_REACH_WORLD)
          for cell in _find_peak_cells(planes.rise_world, PLACE_PEAK_RADIUS_WORLD, OVERLOOK_MIN_RISE_WORLD,
                                       planes.open_ground)),
        *_list_area_destinations(route_profile.PLACE_POCKET, pockets, POCKET_MIN_CELLS, planes.ring_blocked_ratio,
                                 route_profile.PLACE_REACH_WORLD),
        *(_make_cell_destination(route_profile.PLACE_CLEARING, cell, float(planes.open_radius_world[cell]))
          for cell in _find_peak_cells(planes.open_radius_world, PLACE_PEAK_RADIUS_WORLD,
                                       route_profile.CLEARING_MIN_OPEN_RADIUS_WORLD, planes.playable)),
        *(_make_cell_destination(route_profile.PLACE_PROP_CLUSTER, cell, PROP_CLUSTER_RADIUS_WORLD)
          for cell in _find_peak_cells(prop_counts, PROP_CLUSTER_RADIUS_WORLD, PROP_CLUSTER_MIN_PROPS,
                                       planes.playable))]
    return tuple(sorted(found, key=lambda destination: route_profile.PLACE_KINDS.index(destination.kind)))


def read_destination_map(document: MapDocument, provider: TemplateProvider, corridor: route_profile.CorridorSkeleton,
                         planned_places: dict[str, tuple[tuple[float, float], ...]] | None = None
                         ) -> route_profile.DestinationMap:
    """document's places (find_destinations) with the cells where a trail node serves each kind and the planes the
    purpose census reads; corridor is document's find_corridor_skeleton, which gives the rim exits. planned_places
    stand in for kinds document has none of yet (_read_place_points)."""
    planes: _PlacePlanes = _read_place_planes(document)
    points: _PlacePoints = _read_place_points(document, provider, planned_places)
    return route_profile.DestinationMap(_list_destinations(planes, points, corridor),
                                        _build_serves_masks(planes, points), planes.playable,
                                        planes.heap_distance_world, planes.rise_world)


def find_destinations(document: MapDocument, provider: TemplateProvider) -> tuple[route_profile.Destination, ...]:
    """The places a route on document can serve, labelled by kind (route_profile.PLACE_KINDS): bases, captures,
    reinforcement points, build pads and structures from its objects; ponds, rim exits, overlooks, pockets, clearings
    and prop clusters from its water, corridors, relief and props. Reach and peak thresholds are this module's
    *_REACH_WORLD, *_RADIUS_WORLD and *_MIN_* constants."""
    return read_destination_map(document, provider, find_corridor_skeleton(document)).destinations


def compute_terrain(document: MapDocument) -> Terrain:
    if document.heights is None or document.layers is None:
        raise ValueError("Reference land map has no readable height or texture plane")
    heights: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    slopes: np.ndarray = slope_rule.slope_plane(document.heights)
    slope_bands: tuple[Band, ...] = _compute_bands(
        slopes, SLOPE_BAND_EDGES_DEGREES[1:-1], ("flat", "rolling", "steep", "cliff")
    )
    height_bands: tuple[Band, ...] = _compute_bands(
        heights, HEIGHT_BAND_EDGES_WORLD_UNITS, ("below_zero", "low", "middle", "high")
    )
    if np.any(document.layers >= len(document.layer_names)):
        raise ValueError("Reference map uses a texture slot outside its material table")
    materials: tuple[Material, ...] = tuple(_read_material(document, slot)
                                          for slot in range(len(document.layer_names)))
    visible: np.ndarray = ~np.isin(document.layers, [slot for slot, material in enumerate(materials) if material.hole])
    # Visible shares exclude holes, but remain vertex proxies for interpolated coverage.
    textures: tuple[TextureShare, ...] = tuple(
        TextureShare(
            slot,
            name,
            float(np.mean(document.layers == slot)),
            _band_shares(document.layers == slot, slopes, slope_bands),
            _band_shares(document.layers == slot, heights, height_bands),
            materials[slot],
            float(np.mean(document.layers[visible] == slot)) if np.any(visible) else 0.0,
        )
        for slot, name in enumerate(document.layer_names)
    )
    differences: np.ndarray = np.concatenate(
        (np.diff(heights, axis=0).ravel(), np.diff(heights, axis=1).ravel())
    )
    return Terrain(
        float(heights.min()),
        float(heights.max()),
        float(heights.mean()),
        float(heights.std()),
        float(np.sqrt(np.mean(np.square(differences)))) if differences.size else 0.0,
        float(slopes.mean()),
        slope_bands,
        height_bands,
        textures,
        _texture_transitions(document.layers),
        measure_water_bed_share(document),
        measure_trail_web_share(document),
    )


def _is_space_field(catalogue: XmlCatalogue, name: str) -> bool:
    synth: ModuleType
    chain: list[Element] | None
    synth, chain = templates._type_chain(catalogue, name)
    if chain is None:
        return False
    for tag in SPACE_FIELD_TAGS:
        node: Element | None = synth._nearest(chain, tag)
        if node is not None and space_props._flag(node.text) is True:
            return True
    return False


def classify_urban_module(type_name: str) -> str | None:
    upper_name: str = type_name.upper()
    if not upper_name.startswith("PROP"):
        return None
    return next((label for label, part in URBAN_MODULE_CLASSES if part in upper_name), None)


def _is_row_peak(counts: np.ndarray, index: int) -> bool:
    is_local_maximum: bool = counts[index] > counts[index - 1] and counts[index] >= counts[index + 1]
    return is_local_maximum and counts[index] >= URBAN_ROW_MIN_MODULES


def _measure_row_spacing_world(coordinates: np.ndarray, side_world: float) -> float | None:
    counts: np.ndarray
    edges: np.ndarray
    counts, edges = np.histogram(coordinates, bins=max(1, int(side_world // URBAN_ROW_BIN_WORLD)), range=(0.0, side_world))
    peaks: list[float] = [float(edges[index]) for index in range(1, len(counts) - 1) if _is_row_peak(counts, index)]
    rows: list[list[float]] = []
    for peak in peaks:
        if rows and peak - rows[-1][-1] <= URBAN_ROW_MERGE_WORLD:
            rows[-1].append(peak)
        else:
            rows.append([peak])
    if len(rows) < MIN_URBAN_ROWS_FOR_SPACING:
        return None
    centres: np.ndarray = np.array([np.mean(row) for row in rows])
    return float(np.median(np.diff(centres)))


def find_touched_edges(lower: np.ndarray, upper: np.ndarray, size_world_units: tuple[float, float]) -> tuple[str, ...]:
    reach_world: float = min(size_world_units) * URBAN_EDGE_CONTACT_SIDE_RATIO
    reaches: tuple[tuple[str, bool], ...] = (
        ("left", lower[0] <= reach_world), ("right", upper[0] >= size_world_units[0] - reach_world),
        ("bottom", lower[1] <= reach_world), ("top", upper[1] >= size_world_units[1] - reach_world))
    return tuple(name for name, is_touching in reaches if is_touching)


def classify_edge_contact(touched_edges: tuple[str, ...]) -> str:
    """corner: exactly one x edge and one y edge; edge_band: any other contact (a full-side band touches three);
    interior: none."""
    x_edge_count: int = len({"left", "right"} & set(touched_edges))
    y_edge_count: int = len({"bottom", "top"} & set(touched_edges))
    if x_edge_count == 1 and y_edge_count == 1:
        return URBAN_EDGE_CONTACT_CORNER
    return URBAN_EDGE_CONTACT_EDGE_BAND if touched_edges else URBAN_EDGE_CONTACT_INTERIOR


def _count_cells_above(world: np.ndarray, cell: tuple[int, int], step: tuple[int, int], threshold_world: float) -> int:
    """Cells above ``threshold_world`` walking from ``cell`` (included) by ``step``, up to the sample reach."""
    reach_cells: int = round(RAMPART_WIDTH_SAMPLE_MAX_WORLD / GRID_SPACING_WORLD_UNITS)
    row, column = cell
    for count in range(reach_cells):
        is_inside: bool = 0 <= row < world.shape[0] and 0 <= column < world.shape[1]
        if not is_inside or world[row, column] <= threshold_world:
            return count
        row += step[0]
        column += step[1]
    return reach_cells


def _measure_crest_width_cells(world: np.ndarray, cell: tuple[int, int], threshold_world: float) -> int:
    """Narrower of the x and y runs above ``threshold_world`` through ``cell``: the band's cross-section."""
    run_cells: list[int] = []
    for step_row, step_column in ((0, 1), (1, 0)):
        forward: int = _count_cells_above(world, cell, (step_row, step_column), threshold_world)
        backward: int = _count_cells_above(world, cell, (-step_row, -step_column), threshold_world)
        # The start cell is counted by both walks.
        run_cells.append(forward + backward - 1)
    return min(run_cells)


def measure_ramparts(world: np.ndarray, crest_cells: list[tuple[int, int]],
                     floor_cells: list[tuple[int, int]]) -> tuple[float, float | None]:
    """(rampart_height_world, rampart_width_world): median crest terrain above median floor terrain, and the median
    crest cross-section at RAMPART_WIDTH_HEIGHT_RATIO of that height."""
    if not crest_cells or not floor_cells:
        return 0.0, None
    floor_world: float = float(np.median([world[cell] for cell in floor_cells]))
    height_world: float = max(0.0, float(np.median([world[cell] for cell in crest_cells])) - floor_world)
    threshold_world: float = floor_world + height_world * RAMPART_WIDTH_HEIGHT_RATIO
    widths_cells: list[int] = [_measure_crest_width_cells(world, cell, threshold_world)
                               for cell in crest_cells if world[cell] > threshold_world]
    if height_world <= 0 or not widths_cells:
        return height_world, None
    return height_world, float(np.median(widths_cells)) * GRID_SPACING_WORLD_UNITS


@dataclass(frozen=True)
class _MeasuredLine:
    span_world: float
    extent_world: float
    dashes_world: list[float]
    gaps_world: list[float]


def _measure_line_profile(profile: np.ndarray, extent_world: float) -> _MeasuredLine:
    """Dash and gap runs between the first and last raised cell of one line's centre profile."""
    raised: np.ndarray = np.flatnonzero(profile)
    segment: np.ndarray = profile[raised[0]:raised[-1] + 1]
    run_starts: np.ndarray = np.concatenate(([0], np.flatnonzero(np.diff(segment.astype(np.int8))) + 1))
    run_lengths_world: np.ndarray = np.diff(np.concatenate((run_starts, [len(segment)]))) * GRID_SPACING_WORLD_UNITS
    is_dash: np.ndarray = segment[run_starts]
    return _MeasuredLine(len(segment) * GRID_SPACING_WORLD_UNITS, extent_world,
                         run_lengths_world[is_dash].tolist(), run_lengths_world[~is_dash].tolist())


def _measure_lines(raised: np.ndarray, along_array_axis: int) -> list[_MeasuredLine]:
    """Rampart lines running along ``along_array_axis`` (0: along y, 1: along x) of a raised-cell mask."""
    lengths_world: np.ndarray = raised.sum(axis=along_array_axis) * GRID_SPACING_WORLD_UNITS
    extent_world: float = raised.shape[along_array_axis] * GRID_SPACING_WORLD_UNITS
    line_indices: np.ndarray = np.flatnonzero(lengths_world >= RAMPART_LINE_MIN_SPAN_RATIO * extent_world)
    if not len(line_indices):
        return []
    groups: list[np.ndarray] = np.split(line_indices, np.flatnonzero(np.diff(line_indices) > 1) + 1)
    lines: list[_MeasuredLine] = []
    for group in groups:
        centre: int = int(group[len(group) // 2])
        profile: np.ndarray = raised[:, centre] if along_array_axis == 0 else raised[centre, :]
        lines.append(_measure_line_profile(profile, extent_world))
    return lines


def _calculate_spacing_world(lane_length_world: float, module_count: int, fallback_world: float) -> float:
    # A city without this module kind keeps the fallback spacing; its palette decides whether any are placed.
    return lane_length_world / module_count if module_count else fallback_world


def measure_rampart_layout(world: np.ndarray, points: list[tuple[float, float]], grid_cells: list[tuple[int, int]],
                           labels: list[str], floor_world: float, height_world: float) -> ramparts.RampartLayout | None:
    """Line counts per axis, span ratio, dash and gap lengths and module spacing of a city's ramparts, from the
    raised cells inside the module bounding box; None when no line stands out."""
    if height_world <= 0:
        return None
    threshold_world: float = floor_world + height_world * RAMPART_WIDTH_HEIGHT_RATIO
    cells: np.ndarray = np.asarray(grid_cells)
    lower: np.ndarray = cells.min(axis=0)
    upper: np.ndarray = cells.max(axis=0)
    raised: np.ndarray = world[lower[0]:upper[0] + 1, lower[1]:upper[1] + 1] > threshold_world
    along_x: list[_MeasuredLine] = _measure_lines(raised, 1)
    along_y: list[_MeasuredLine] = _measure_lines(raised, 0)
    lines: list[_MeasuredLine] = along_x + along_y
    if not lines:
        return None
    dashes_world: list[float] = [length for line in lines for length in line.dashes_world]
    gaps_world: list[float] = [length for line in lines for length in line.gaps_world]
    on_rampart: list[bool] = [bool(world[cell] > threshold_world) for cell in grid_cells]
    parapets: list[tuple[int, int]] = _list_module_spots(points, labels, on_rampart, (URBAN_PARAPET_CLASS,), is_on_rampart=True)
    centres: list[tuple[int, int]] = _list_module_spots(points, labels, on_rampart, URBAN_CENTRE_CLASSES, is_on_rampart=True)
    facades: list[tuple[int, int]] = _list_module_spots(points, labels, on_rampart, (URBAN_FACADE_CLASS,), is_on_rampart=True)
    tunnels: list[tuple[int, int]] = _list_module_spots(points, labels, on_rampart, (URBAN_TUNNEL_CLASS,), is_on_rampart=False)
    fallback: ramparts.RampartLayout = ramparts.MANDALORE_RAMPART_LAYOUT
    lower_percent, upper_percent = RAMPART_DASH_RANGE_PERCENTILES
    return ramparts.RampartLayout(
        line_counts=(len(along_x), len(along_y)),
        line_length_ratio=float(np.median([line.span_world / line.extent_world for line in lines])),
        dash_length_range_world=(float(np.percentile(dashes_world, lower_percent)),
                                 float(np.percentile(dashes_world, upper_percent))),
        gap_length_world=float(np.median(gaps_world)) if gaps_world else fallback.gap_length_world,
        parapet_spacing_world=_calculate_spacing_world(
            ramparts.PARAPET_LANE_COUNT * sum(dashes_world), len(set(parapets)), fallback.parapet_spacing_world),
        centre_spacing_world=_calculate_spacing_world(sum(dashes_world), len(set(centres)), fallback.centre_spacing_world),
        tunnel_spacing_world=_calculate_spacing_world(
            len(ramparts.TUNNEL_LANE_OFFSET_RATIOS) * sum(gaps_world), len(set(tunnels)), fallback.tunnel_spacing_world),
        centre_facade_share_ratio=len(facades) / len(centres) if centres else 0.0,
        parapet_modules_per_spot=len(parapets) / len(set(parapets)) if parapets else 1.0,
        tunnel_modules_per_spot=len(tunnels) / len(set(tunnels)) if tunnels else 1.0)


def _list_module_spots(points: list[tuple[float, float]], labels: list[str], on_rampart: list[bool],
                       classes: tuple[str, ...], is_on_rampart: bool) -> list[tuple[int, int]]:
    """Rounded positions of the modules of ``classes`` on (or off) the rampart, one entry per module: Mandalore
    stacks two tunnels on most tunnel spots and two half-walls on a third of its parapet spots."""
    return [(round(x / RAMPART_SPOT_WORLD), round(y / RAMPART_SPOT_WORLD))
            for (x, y), label, is_raised in zip(points, labels, on_rampart)
            if label in classes and is_raised == is_on_rampart]


def measure_urban_modules(document: MapDocument, provider: TemplateProvider, map_path: str,
                          size_world_units: tuple[float, float]) -> UrbanModules | None:
    """None when the map carries no urban module at all."""
    classes: dict[str, int] = {}
    labels: list[str] = []
    points: list[tuple[float, float]] = []
    fence_points: list[tuple[float, float]] = []
    for placed in document.objects:
        label: str | None = classify_urban_module(provider.type_name(placed))
        if label is None:
            continue
        classes[label] = classes.get(label, 0) + 1
        labels.append(label)
        points.append(placed.position[:2])
        if label in URBAN_FENCE_CLASSES:
            fence_points.append(placed.position[:2])
    if not points:
        return None
    cells: np.ndarray = np.floor(np.asarray(points) / URBAN_DENSE_CELL_WORLD).astype(int)
    cell_counts: Counter[tuple[int, int]] = Counter(map(tuple, cells.tolist()))
    dense_cells: list[tuple[int, int]] = [cell for cell, count in cell_counts.items() if count >= URBAN_DENSE_CELL_MIN_MODULES]
    cell_area_world: float = URBAN_DENSE_CELL_WORLD * URBAN_DENSE_CELL_WORLD
    extent_hectares: float = 0.0
    extent_module_count: int = 0
    extent_classes: Counter[str] = Counter()
    if dense_cells:
        lower_cell: np.ndarray = np.min(dense_cells, axis=0)
        upper_cell: np.ndarray = np.max(dense_cells, axis=0)
        extent_hectares = float(np.prod(upper_cell - lower_cell + 1)) * cell_area_world / HECTARE_SQUARE_WORLD_UNITS
        in_extent: np.ndarray = np.all((cells >= lower_cell) & (cells <= upper_cell), axis=1)
        extent_module_count = int(in_extent.sum())
        extent_classes = Counter(label for label, is_inside in zip(labels, in_extent) if is_inside)
    spacings: list[float] = []
    if fence_points:
        fences: np.ndarray = np.asarray(fence_points)
        for axis in range(len(size_world_units)):
            spacing: float | None = _measure_row_spacing_world(fences[:, axis], size_world_units[axis])
            if spacing is not None:
                spacings.append(spacing)
    module_points: np.ndarray = np.asarray(points)
    lower: np.ndarray = module_points.min(axis=0)
    upper: np.ndarray = module_points.max(axis=0)
    touched_edges: tuple[str, ...] = find_touched_edges(lower, upper, size_world_units)
    world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    grid_cells: list[tuple[int, int]] = [
        (min(world.shape[0] - 1, max(0, round(y / GRID_SPACING_WORLD_UNITS))),
         min(world.shape[1] - 1, max(0, round(x / GRID_SPACING_WORLD_UNITS)))) for x, y in points]
    crest_cells: list[tuple[int, int]] = [cell for cell, label in zip(grid_cells, labels) if label in URBAN_CREST_CLASSES]
    tunnel_cells: list[tuple[int, int]] = [cell for cell, label in zip(grid_cells, labels) if label == URBAN_TUNNEL_CLASS]
    rampart_height_world: float
    rampart_width_world: float | None
    # Tunnels mark the floor where a city has them; otherwise the floor is the median under every module.
    rampart_height_world, rampart_width_world = measure_ramparts(world, crest_cells, tunnel_cells or grid_cells)
    floor_world: float = float(np.median([world[cell] for cell in tunnel_cells or grid_cells]))
    layout: ramparts.RampartLayout | None = measure_rampart_layout(
        world, points, grid_cells, labels, floor_world, rampart_height_world)
    return UrbanModules(
        map=map_path, class_counts=dict(sorted(classes.items())), module_count=len(points),
        dense_cell_share_ratio=len(dense_cells) * cell_area_world / (size_world_units[0] * size_world_units[1]),
        city_extent_hectares=extent_hectares, city_extent_module_count=extent_module_count,
        wall_row_spacing_world=tuple(sorted(spacings)),
        city_extent_class_counts=dict(sorted(extent_classes.items())),
        district_area_share_ratio=float(np.prod(upper - lower)) / (size_world_units[0] * size_world_units[1]),
        touched_edges=touched_edges, edge_contact=classify_edge_contact(touched_edges),
        module_centroid_world=(float(module_points[:, 0].mean()), float(module_points[:, 1].mean())),
        rampart_height_world=rampart_height_world, rampart_width_world=rampart_width_world, rampart_layout=layout)


def compute_profile(
    document: MapDocument, provider: TemplateProvider, reference: ReferenceMap
) -> ReferenceProfile:
    width_world_units, height_world_units = reference.size_world_units
    area_hectares: float = (
        width_world_units * height_world_units / HECTARE_SQUARE_WORLD_UNITS
    )
    if area_hectares <= 0:
        raise ValueError("Reference map must have a positive area")
    categories: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    types: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    field_types: set[str] = set()
    backdrop_types: set[str] = set()
    planet_types: set[str] = set()
    terrain: Terrain | None = compute_terrain(document) if document.kind == "land" else None
    road_points: np.ndarray
    cliff_points: np.ndarray
    road_path_types: set[str]
    road_points, cliff_points, road_path_types = _feature_points(document)
    urban: UrbanModules | None = (measure_urban_modules(document, provider, reference.map, reference.size_world_units)
                                  if document.kind == "land" else None)
    roads: DistanceTargets = build_distance_tree(road_points) if len(road_points) else road_points
    cliffs: DistanceTargets = build_distance_tree(cliff_points) if len(cliff_points) else cliff_points
    slopes: np.ndarray | None = slope_rule.slope_plane(document.heights) if terrain is not None else None
    track_textures: tuple[str, ...] = tuple(sorted({track.texture for track in document.tracks or ()}))
    for placed in document.objects:
        name: str = provider.type_name(placed)
        category: str = provider.category(
            templates.TemplateChoice(name, "map", placed.type_crc)
        )
        point: tuple[float, float, float] = placed.position
        categories[category].append(point)
        types[name].append(point)
        if document.kind != "space" or provider.xml is None:
            continue
        if _is_space_field(provider.xml, name):
            field_types.add(name)
        if space_props.in_background(provider.xml, name):
            backdrop_types.add(name)
            if space_backdrop.group_of(name) != "other":
                planet_types.add(name)
    return ReferenceProfile(
        (reference,),
        document.kind,
        area_hectares,
        terrain,
        _compute_populations(categories, area_hectares, document, terrain, roads, cliffs, slopes),
        _compute_populations(types, area_hectares, document, terrain, roads, cliffs, slopes),
        tuple(sorted(field_types)),
        tuple(sorted(backdrop_types)),
        tuple(sorted(planet_types)),
        tuple(sorted(road_path_types)),
        track_textures,
        _compute_dressing(types, area_hectares, roads, cliffs),
        reference.source,
        summarize_gameplay((compute_gameplay_layout(document, provider, reference.map),)),
        (urban,) if urban is not None else (),
    )


def compute_gameplay_layout(document: MapDocument, provider: TemplateProvider, map_path: str) -> GameplayLayout:
    report: gameplay.MarkerReport = gameplay.marker_report(document, provider)
    starts: tuple[gameplay.StartMarkers, ...] = gameplay.start_markers(document, report.factions)
    teams: list[TeamLayout] = []
    for start in starts:
        base: gameplay.Row | None = report.row(start.start.objectid)
        # Owner-based EaW starts remain separate from FoC's Team_NN groups.
        members: list[gameplay.Row] = [row for row in report.rows if base is not None and row.player == base.player]
        teams.append(TeamLayout(
            start.key, (provider.type_name(document.objects[start.start.index]),), len(start.spawns),
            sum(row.kind == gameplay.Kind.REINFORCEMENT for row in members),
            sum(row.kind == gameplay.Kind.PAD or row.name.casefold().endswith("_buildpads_position")
                for row in members)))
    captures: list[gameplay.Row] = [row for row in report.rows if row.kind == gameplay.Kind.CAPTURE]
    bases: list[tuple[float, float]] = [(start.start.x, start.start.y) for start in starts]
    objects: tuple[GameplayObjects, ...] = _measure_gameplay_objects(document, provider, report, bases, captures)
    return GameplayLayout(
        map_path, report.num_players, len(starts), tuple(teams), len(captures),
        tuple(sorted({row.name for row in captures})),
        tuple(dist(base, other) for index, base in enumerate(bases) for other in bases[index + 1:]),
        tuple(dist(base, capture.position[:2]) for base in bases for capture in captures), objects)


def _gameplay_category(name: str) -> str | None:
    normalized: str = name.upper().replace(" ", "_")
    if normalized.endswith("_SPAWN_HOUSE"):
        return "native_spawn_houses"
    if gameplay.team_of(normalized) is not None:
        return "team_turret_positions" if normalized.endswith("_TURBOLASER_STRUCTURE_POSITION") else None
    if normalized.startswith("REINFORCEMENT_POINT"):
        return "neutral_reinforcement_points"
    if normalized == "SKIRMISH_BUILD_PAD":
        return "neutral_skirmish_build_pads"
    if normalized.endswith("_OUTPOST_PAD"):
        return "outpost_pads"
    if "MINERAL_PROCESSOR" in normalized and normalized.endswith("_PAD"):
        return "mineral_processor_pads"
    if normalized == "BUNKER_PAD":
        return "bunker_pads"
    # The shipped catalogue includes turbolaser, base shield and small shield variants.
    if normalized.startswith("N_") and normalized.endswith("_BUILD_PAD"):
        return "turret_build_pads"
    return "other_build_pads" if normalized.endswith("_BUILD_PAD") else None


def _lane_distances(points: np.ndarray, bases: list[tuple[float, float]]) -> tuple[float, ...]:
    distances: list[np.ndarray] = []
    for index, first in enumerate(bases):
        for last in bases[index + 1:]:
            direction: np.ndarray = np.asarray(last) - first
            length_squared: float = float(direction @ direction)
            if not length_squared:
                continue
            fractions: np.ndarray = np.clip((points - first) @ direction / length_squared, 0, 1)
            projections: np.ndarray = np.asarray(first) + fractions[:, None] * direction
            distances.append(np.linalg.norm(points - projections, axis=1))
    return tuple(map(float, np.min(distances, axis=0))) if distances else ()


def _measure_gameplay_objects(
    document: MapDocument, provider: TemplateProvider, report: gameplay.MarkerReport,
    bases: list[tuple[float, float]], captures: list[gameplay.Row],
) -> tuple[GameplayObjects, ...]:
    categories: tuple[str, ...] = SPACE_GAMEPLAY_CATEGORIES if document.kind == "space" else LAND_GAMEPLAY_CATEGORIES
    groups: dict[str, list[tuple[str, tuple[float, ...]]]] = {name: [] for name in categories}
    neutral: int | None = gameplay.neutral_index(report.factions)
    rows: dict[int, gameplay.Row] = {row.objectid: row for row in report.rows}
    for placed in document.objects:
        name: str = provider.type_name(placed)
        category: str | None = _gameplay_category(name)
        row: gameplay.Row | None = rows.get(placed.objectid)
        # Space pads are named by what they build, so the marker report's pad kind is the category.
        if document.kind == "space":
            category = ("space_mining_pads" if row is not None and row.kind == gameplay.Kind.MINING else
                        "space_pads" if row is not None and row.kind == gameplay.Kind.PAD else None)
        if category is None:
            continue
        is_owned: bool = placed.owner is not None and placed.owner != neutral
        if is_owned and category not in OWNED_GAMEPLAY_CATEGORIES:
            continue
        groups[category].append((name, placed.position))
        # Space cohorts differ by pad type (laser satellites, mining), so each type is also required on its own.
        if document.kind == "space":
            groups.setdefault(category + SPACE_SUBTYPE_SEPARATOR + name.upper(), []).append((name, placed.position))
    measured: list[GameplayObjects] = []
    for category, members in groups.items():
        type_counts: dict[str, int] = {}
        for name, position in members:
            type_counts[name] = type_counts.get(name, 0) + 1
        points: np.ndarray = np.asarray([position[:2] for name, position in members]).reshape(-1, 2)
        base_distances: tuple[float, ...] = tuple(map(float, nearest_distances(points, np.asarray(bases)))) if bases and members else ()
        capture_distances: tuple[float, ...] = tuple(map(float, nearest_distances(
            points, np.asarray([row.position[:2] for row in captures])))) if captures and members else ()
        measured.append(GameplayObjects(category, len(members), type_counts, base_distances,
                                        _lane_distances(points, bases) if members else (), capture_distances))
    return tuple(measured)


def summarize_gameplay(layouts: tuple[GameplayLayout, ...]) -> GameplayProfile | None:
    if not layouts:
        return None
    groups: dict[str, list[TeamLayout]] = defaultdict(list)
    for layout in layouts:
        for team in layout.teams:
            groups[team.team].append(team)
    teams: tuple[TeamLayout, ...] = tuple(TeamLayout(
        key, tuple(sorted({name for team in samples for name in team.base_markers})),
        sum(team.spawn_marker_count for team in samples) / len(samples),
        sum(team.reinforcement_point_count for team in samples) / len(samples),
        sum(team.build_pad_count for team in samples) / len(samples))
        for key, samples in sorted(groups.items()))
    base_distances: list[float] = [value for layout in layouts for value in layout.base_distances_world_units]
    capture_distances: list[float] = [value for layout in layouts for value in layout.base_to_capture_distances_world_units]
    return GameplayProfile(
        layouts, tuple(sorted({layout.num_players for layout in layouts if layout.num_players is not None})),
        tuple(sorted({layout.team_count for layout in layouts})), teams,
        sum(layout.capture_point_count for layout in layouts) / len(layouts),
        tuple(sorted({name for layout in layouts for name in layout.capture_type_names})),
        median(base_distances) if base_distances else None,
        median(capture_distances) if capture_distances else None)


def profile_map(game: headless.Game, path: str) -> ReferenceProfile:
    cache: ReferenceCache = get_or_create_cache(game.data)
    if path not in cache.profiles:
        document: MapDocument = MapDocument.from_bytes(
            game.data.read(path), persist_cache=False
        )
        source: str = (
            "mod" if game.data.source_layer(path) in game.data.mods else "shipped"
        )
        reference: ReferenceMap = cache.maps.get(path) or read_reference_map(
            document, path, source
        )
        cache.maps[path] = reference
        analysis_game: headless.Game = stock_context(game) if source == "shipped" and game.data.mods else game
        cache.profiles[path] = compute_profile(
            document, headless.provider_for(document, analysis_game), reference
        )
    return cache.profiles[path]


def _merge_placements(populations: list[Population]) -> PlacementDistribution:
    count: int = sum(population.count for population in populations)
    first: PlacementDistribution = populations[0].placement
    if first.z_mean_world_units is not None:
        mean: float = sum(population.count * population.placement.z_mean_world_units for population in populations) / count
        variance: float = sum(population.count * (population.placement.z_standard_deviation_world_units ** 2
                              + (population.placement.z_mean_world_units - mean) ** 2) for population in populations) / count
        return PlacementDistribution(z_mean_world_units=mean, z_standard_deviation_world_units=sqrt(variance),
                                     z_minimum_world_units=min(population.placement.z_minimum_world_units for population in populations),
                                     z_maximum_world_units=max(population.placement.z_maximum_world_units for population in populations))
    distributions: list[dict[str, float]] = []
    for attribute in ("by_slope_band", "by_height_band"):
        distributions.append({name: sum(population.count * getattr(population.placement, attribute).get(name, 0.0)
                                       for population in populations) / count for name in getattr(first, attribute)})
    distances: list[tuple[Band, ...]] = []
    for attribute in ("road_distances", "cliff_distances"):
        measured: list[Population] = [population for population in populations if getattr(population.placement, attribute)]
        measured_count: int = sum(population.count for population in measured)
        if not measured:
            distances.append(())
            continue
        distances.append(tuple(replace(band, area_share=sum(population.count * getattr(population.placement, attribute)[index].area_share
                                                           for population in measured) / measured_count)
                               for index, band in enumerate(getattr(measured[0].placement, attribute))))
    return PlacementDistribution(*distributions, *distances)


def _merge_dressing(profiles: tuple[ReferenceProfile, ...]) -> tuple[Dressing, ...]:
    groups: dict[tuple[str, str], list[Dressing]] = defaultdict(list)
    for profile in profiles:
        for dressing in profile.nearby_dressing:
            groups[dressing.feature, dressing.name].append(dressing)
    area: float = sum(profile.area_hectares for profile in profiles)
    merged: list[Dressing] = []
    for (feature, name), samples in groups.items():
        count: int = sum(sample.count for sample in samples)
        offset: float = sum(sample.count * sample.mean_offset_world_units for sample in samples) / count
        merged.append(Dressing(feature, name, count, count / area, offset))
    return tuple(merged)


def _merge_populations(
    profiles: tuple[ReferenceProfile, ...], attribute: str
) -> tuple[Population, ...]:
    groups: dict[str, list[Population]] = defaultdict(list)
    for profile in profiles:
        for population in getattr(profile, attribute):
            groups[population.name].append(population)
    area_hectares: float = sum(profile.area_hectares for profile in profiles)
    merged: list[Population] = []
    for name, populations in sorted(groups.items()):
        count: int = sum(population.count for population in populations)
        measured: list[Population] = [
            population
            for population in populations
            if population.clustering_ratio is not None
        ]
        ratio: float | None = (
            (
                sum(
                    population.count * population.clustering_ratio
                    for population in measured
                )
                / sum(population.count for population in measured)
            )
            if measured
            else None
        )
        merged.append(Population(name, count, count / area_hectares, ratio, _merge_placements(populations)))
    return tuple(merged)


def calculate_conditional_share(
    samples: list[tuple[float, float, float | None]], denominator: float
) -> float | None:
    """Pool area × band prevalence × conditional share, including absent textures as zero."""
    if denominator == 0:
        return None
    numerator: float = sum(area * prevalence * (share or 0.0) for area, prevalence, share in samples)
    return numerator / denominator


def _merge_texture_bands(terrains: list[Terrain], areas: np.ndarray, name: str, material: Material,
                         bands: tuple[Band, ...], *, slope: bool) -> dict[str, float | None]:
    shares: dict[str, float | None] = {}
    for index, band in enumerate(bands):
        samples: list[tuple[float, float, float | None]] = []
        for area, terrain in zip(areas, terrains):
            prevalence: float = (terrain.slope_bands if slope else terrain.height_bands)[index].area_share
            matching: list[TextureShare] = [texture for texture in terrain.textures if texture.name == name and texture.material == material]
            share: float = sum(((texture.by_slope_band if slope else texture.by_height_band)[band.name] or 0.0) for texture in matching)
            samples.append((float(area), prevalence, share))
        shares[band.name] = calculate_conditional_share(samples, band.area_share)
    return shares


def _merge_textures(terrains: list[Terrain], areas: np.ndarray, slope_bands: tuple[Band, ...],
                    height_bands: tuple[Band, ...]) -> tuple[TextureShare, ...]:
    keys: list[tuple[str, Material]] = list(dict.fromkeys((texture.name, texture.material)
                                                        for terrain in terrains for texture in terrain.textures))
    textures: list[TextureShare] = []
    visible_denominator: float = sum(area * sum(texture.share for texture in terrain.textures if not texture.material.hole)
                                     for area, terrain in zip(areas, terrains))
    for name, material in keys:
        share: float = sum(area * sum(texture.share for texture in terrain.textures
                                      if texture.name == name and texture.material == material)
                           for area, terrain in zip(areas, terrains))
        by_slope: dict[str, float | None] = _merge_texture_bands(terrains, areas, name, material, slope_bands, slope=True)
        by_height: dict[str, float | None] = _merge_texture_bands(terrains, areas, name, material, height_bands, slope=False)
        visible_share: float = share / visible_denominator if visible_denominator and not material.hole else 0.0
        textures.append(TextureShare(None, name, share, by_slope, by_height, material, visible_share))
    return tuple(textures)


def _merge_terrain(profiles: tuple[ReferenceProfile, ...]) -> Terrain:
    terrains: list[Terrain] = [
        profile.terrain for profile in profiles if profile.terrain is not None
    ]
    areas: np.ndarray = np.array([profile.area_hectares for profile in profiles])
    areas /= areas.sum()
    mean_world_units: float = sum(
        area * terrain.mean_world_units for area, terrain in zip(areas, terrains)
    )
    slope_bands: tuple[Band, ...] = tuple(
        replace(
            band,
            area_share=sum(
                area * terrain.slope_bands[index].area_share
                for area, terrain in zip(areas, terrains)
            ),
        )
        for index, band in enumerate(terrains[0].slope_bands)
    )
    height_bands: tuple[Band, ...] = tuple(
        replace(
            band,
            area_share=sum(
                area * terrain.height_bands[index].area_share
                for area, terrain in zip(areas, terrains)
            ),
        )
        for index, band in enumerate(terrains[0].height_bands)
    )
    textures: tuple[TextureShare, ...] = _merge_textures(terrains, areas, slope_bands, height_bands)
    return Terrain(
        min(terrain.minimum_world_units for terrain in terrains),
        max(terrain.maximum_world_units for terrain in terrains),
        mean_world_units,
        sqrt(
            sum(
                area
                * (
                    np.square(terrain.standard_deviation_world_units)
                    + np.square(terrain.mean_world_units - mean_world_units)
                )
                for area, terrain in zip(areas, terrains)
            )
        ),
        sqrt(
            sum(
                area * np.square(terrain.neighbour_rms_delta_world_units)
                for area, terrain in zip(areas, terrains)
            )
        ),
        sum(
            area * terrain.mean_slope_degrees for area, terrain in zip(areas, terrains)
        ),
        slope_bands,
        height_bands,
        tuple(textures),
        sum(area * terrain.texture_transition_share for area, terrain in zip(areas, terrains)),
        sum(area * terrain.water_bed_share for area, terrain in zip(areas, terrains)),
        sum(area * terrain.trail_web_share for area, terrain in zip(areas, terrains)),
    )


def aggregate_profiles(profiles: tuple[ReferenceProfile, ...]) -> ReferenceProfile:
    if not profiles or len({profile.kind for profile in profiles}) != 1:
        raise ValueError("Aggregate requires reference maps of one kind")
    if len({profile.source for profile in profiles}) != 1:
        raise ValueError("Aggregate requires reference maps of one source")
    return ReferenceProfile(
        tuple(reference for profile in profiles for reference in profile.maps),
        profiles[0].kind,
        sum(profile.area_hectares for profile in profiles),
        _merge_terrain(profiles) if profiles[0].kind == "land" else None,
        _merge_populations(profiles, "categories"),
        _merge_populations(profiles, "prop_types"),
        tuple(sorted({name for profile in profiles for name in profile.field_types})),
        tuple(
            sorted({name for profile in profiles for name in profile.backdrop_types})
        ),
        tuple(sorted({name for profile in profiles for name in profile.planet_types})),
        tuple(
            sorted({name for profile in profiles for name in profile.road_path_types})
        ),
        tuple(sorted({name for profile in profiles for name in profile.track_textures})),
        _merge_dressing(profiles),
        profiles[0].source,
        summarize_gameplay(tuple(layout for profile in profiles if profile.gameplay_layout is not None
                                 for layout in profile.gameplay_layout.maps)),
        tuple(urban for profile in profiles for urban in profile.urban_modules),
    )


def _stock_type_names(data: GameData) -> dict[int, str]:
    # The normal name loader persists its index; reference queries keep all derived data in memory.
    registered: ParsedXml = parsed_xml(data)
    names: dict[int, str] = {}
    for definition in registered.definitions.values():
        name: str = gamedata._name_attribute(definition)
        names.setdefault(gamedata.type_crc(name), name)
    for path in data.list("DATA/XML/*.XML"):
        if path in registered.roots:
            continue
        try:
            candidates: list[str] = gamedata._xml_names(data.read(path))
        except (ParseError, ValueError) as error:
            _LOG.warning("Cannot index stock XML %s: %s", path, error)
            continue
        for name in candidates:
            names.setdefault(gamedata.type_crc(name), name)
    return names


def stock_context(game: headless.Game) -> headless.Game:
    cache: ReferenceCache = get_or_create_cache(game.data)
    if cache.stock_game is None:
        data: GameData = GameData(game.data.root, patches=game.data.patches,
                                  cache_root=game.data.cache_root)
        catalogue: XmlCatalogue = build_xml_catalogue(data.root)
        names: dict[int, str] = _stock_type_names(data)
        cache.stock_game = headless.Game(data, names, catalogue, None)
    return cache.stock_game


def profile_planet(game: headless.Game, planet: str, source: str = "stock") -> tuple[ReferenceProfile, ...]:
    cache: ReferenceCache = get_or_create_cache(game.data)
    key: str = source + ":" + planet.casefold()
    if key in cache.planet_profiles:
        return cache.planet_profiles[key]
    contexts: list[tuple[headless.Game, str]] = []
    if source in ("stock", "both"):
        contexts.append((stock_context(game), "shipped"))
    if source in ("mod", "both"):
        contexts.append((game, "mod"))
    profiles: list[ReferenceProfile] = []
    for context, layer in contexts:
        maps: tuple[ReferenceMap, ...] = tuple(item for item in list_reference_maps(context.data, planet=planet)
                                               if item.source == layer)
        for kind in ("land", "space"):
            selected: tuple[ReferenceProfile, ...] = tuple(profile_map(context, item.map)
                                                         for item in maps if item.kind == kind)
            if selected:
                profiles.append(aggregate_profiles(selected))
    if not profiles:
        raise ValueError("No reference maps match that planet or environment in the selected source")
    cache.planet_profiles[key] = tuple(profiles)
    return cache.planet_profiles[key]


def profile_document_planet(game: headless.Game, document: MapDocument, planet: str,
                            source: str = "stock") -> tuple[ReferenceProfile, ...]:
    """Keep the legacy planet aggregate for skirmish tools and select a campaign map by size for campaign tools."""
    role: str = layer_profiles.read_document_role(document)
    if role == layer_profiles.ROLE_SKIRMISH:
        return profile_planet(game, planet, source)
    side_world: float = (max(document.heights.shape) - 1) * shaping.CELL
    rows: list[Mapping[str, Any]] = layer_profiles.read_pool_rows(game, role)
    match: Mapping[str, Any] | None = layer_profiles.find_planet_pool_row(rows, planet, side_world)
    if match is None:
        raise ValueError("No reference maps match that planet in the campaign pool")
    return (profile_map(stock_context(game), match["map"]),)
