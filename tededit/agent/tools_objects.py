"""Qt-free object placement tools; registry transactions own edits, scatter computes first."""
from __future__ import annotations

import math
import weakref
from dataclasses import asdict, dataclass, field, replace
from collections.abc import Callable
from typing import NotRequired, TypedDict, cast

import numpy as np

from tededit import (
    fields,
    headless,
    lint,
    object_layers,
    placement_tools,
    prefabs,
    scatter,
    seeded,
    shaping,
    slope_rule,
    splines,
    terrain,
)
from tededit.agent.authoring import district, forest_ground, landmarks
from tededit.document import (
    AgentNotificationFailed,
    Carried,
    MapDocument,
    PrefabPlacement,
    PrefabResult,
)
from tededit.palette import WEIGHT_MAX, WEIGHT_MIN, Palette
from tededit.sidecar import Sidecar
from tededit.agent.authoring.structure_facing import RENDER_ROTATION_DEGREES, read_front_profile, resolve_placement_heading
from tededit.templates import BROWSER_SOURCE_PREFERENCE, TemplateChoice, TemplateProvider

from . import bridge_decks, feature_bound_props, layer_profiles, reference
from .catalogue_match import closest_types
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult

DEFAULT_PLAYABLE_MARGIN_WORLD = 0.0
# rock_outcrop anchors centred 20 units from the terrain edge hung their models over the rim.
# Rim scenery stays this far inside the terrain rectangle, plus the model's own reach from its pivot;
# shipped natural maps keep 0-2 objects within 60 units of the edge.
RIM_INSET_WORLD = 120.0
PRESET_ANCHOR_RADIUS_RATIO = 0.15
PRESET_RIM_RADIUS_RATIO = 0.6
PRESET_ACCENT_DENSITY_RATIO = 0.08
PRESET_SCREE_DENSITY_RATIO = 1.5
PRESET_SMALL_ROCK_DENSITY_RATIO = 0.5
MAX_OUTCROP_ANCHORS_PER_CLUSTER = 2
# Presets give the smaller half of the measured types (by size) the rim or scree role.
PRESET_SMALL_SHARE_DIVISOR = 2
DRESSING_PRESETS = ("forest_stand", "rock_outcrop", "desert_scrub", "forest_floor")
FLOOR_PRESETS = ("desert_scrub", "forest_floor")
# Presets default to many small clusters: shipped Tatooine has 46 rock clusters, 28 of them 2-12 props
#, where the generic 24-per-centre default made a dozen 300-unit piles.
PRESET_CLUSTER_OBJECTS_PER_CENTRE = 8.0
PRESET_CLUSTER_RADIUS_RANGE_WORLD = (120.0, 180.0)
# rock_outcrop anchors come from the cluster count: at most this share of a preset's requested density.
PRESET_ANCHOR_SHARE_RATIO = MAX_OUTCROP_ANCHORS_PER_CLUSTER / PRESET_CLUSTER_OBJECTS_PER_CENTRE
# a whole-map forest_stand left 3.5 times the shipped map's dressing; a map past this multiple of its
# planet reference's per-hectare count of the preset's types gets a warning.
MAX_PRESET_REFERENCE_DENSITY_RATIO = 2.0
# dressing set by hand from category totals gave the forest 18% of Endor's ground cover and 95 rock clusters
# Endor has none of. reference_dressing places each prop type the planet's skirmish map holds inside its playable
# bounds at that map's own count per playable hectare, on the slopes it stands on there; it takes no density.
REFERENCE_DRESSING_PRESET = "reference_dressing"
# Fewer than this many of a type inside the reference's playable bounds is a one-off (a crate, a wreck), not dressing.
MIN_REFERENCE_PROP_COUNT = 8
# Wildlife (provider category Indigenous_Unit) and native spawn houses are gameplay, reported but never scattered.
WILDLIFE_CATEGORY_WORD = "indigenous"
SPAWN_HOUSE_NAME_SUFFIX = "_SPAWN_HOUSE"
# A fixed preset warns when more than this share of its types are absent from the planet's skirmish map (an earlier run:
# rock_outcrop on Endor placed the temperate fallback rocks, none of which Endor holds).
MAX_PRESET_FOREIGN_TYPE_SHARE_RATIO = 0.5
# A stand kept to forest ground (in_forest) warns when its forest holds under this share of the reference's trees per
# forest hectare (shipped Endor 0.92, Yavin 0.74).
MIN_FOREST_TREE_DENSITY_RATIO = 0.5
DENSITY_ROUND_DIGITS = 3
# Endor's reference maps place no rock_outcrop types; temperate planets borrow the stock temperate rock clusters.
TEMPERATE_ROCK_FALLBACK_TYPES = ("PROP_TEMPROCK_CLUSTER_00", "PROP_TEMPROCK_CLUSTER_01", "PROP_TEMPROCK_CLUSTER_02")
ROCK_NAME_PARTS = ("ROCK", "SCREE", "BOULDER", "ASTEROID")
TREE_NAME_PARTS = ("TREE", "CANOPY", "PINE", "PALM", "MAPLE")
GROUND_COVER_NAME_PARTS = ("GRASS", "FERN", "GROUNDCO", "GROUND_COVER", "WEED")
UNDERGROWTH_NAME_PARTS = ("BUSH",) + GROUND_COVER_NAME_PARTS
FALLEN_LOG_NAME_PARTS = ("LOG", "FALLEN")
# Shipped land maps stand no tree in water but Dagobah's swamp clusters: 5 of Endor's 684 trees stand at most 3.5 world
# units under its water table, at the shore, 3 Saleucami palms at most 5.4, and none on Water passability. The an earlier run
# forest's forest_stand stood 103 trees in its river, up to 66 deep and 44 on Water cells.
TREE_MAX_DEPTH_BELOW_WATER_WORLD = 6.0
WATER_TREE_NAME_PARTS = ("SWAMP",)
# rock_outcrop stood 92 rock forms where Tatooine holds 30, on ground with a median slope of 4 degrees
# against Tatooine's 17 and 23 under its two types. Each anchor type the planet's skirmish map places is held to this
# multiple of that map's count per hectare (whole map, both sides)...
MAX_ANCHOR_REFERENCE_COUNT_RATIO = 2.0
# ...and accepted by the slope under it: the reference's slopes under the type split into this many equally filled
# bins, each bin accepted in proportion to its reference share over the scatter area's share of it.
ANCHOR_SLOPE_BIN_COUNT = 4
MAX_SLOPE_DEGREES = 90.0
# The seeded.rng_for stream that draws anchor acceptance, so the placement stream stays as it was.
ANCHOR_ACCEPTANCE_STREAM = 1
SLOPE_ROUND_DIGITS = 1

POSITION_DIMENSIONS = 2
MAX_POSITION_DIMENSIONS = 3
MIN_POLYGON_CORNERS = 3
MAX_OVERLAP_SMALLER_FOOTPRINT_SHARE_RATIO = 0.5
MAX_REPORTED_OVERLAP_PAIRS = 10
OVERLAP_CLEARANCE_WORLD = 1.0
# These are layout guides or shield volumes, not occupied building geometry.
NON_SOLID_NAME_PARTS = (
    "MARKER", "_POSITION", "REINFORCEMENT_POINT", "BUILD_PAD", "BUILDPADS",
    "CRACKSTEAM", "WATERFALL_",
)
STACKABLE_DRESSING_NAME_PARTS = ("PROP_CRATE", "PROP_ELECTRICBOX")
NATURAL_DRESSING_NAME_PARTS = (
    "TREE", "BUSH", "GRASS", "ROCK", "GROUNDCO", "GROUND_COVER", "FERN",
    "FUNG", "PLANT", "VINE", "CATTAIL", "CANOPY", "BAMBOO", "MAPLE", "PINE",
    "SHROOM", "MUSHCAP", "TULIP", "PALM", "WEED",
)
# scattered trees and grass stood on and through bridge decks; this dressing keeps off them.
DECK_DRESSING_NAME_PARTS = NATURAL_DRESSING_NAME_PARTS + STACKABLE_DRESSING_NAME_PARTS + FALLEN_LOG_NAME_PARTS
MODULAR_DRESSING_NAME_PARTS = (
    "WALL", "WALK", "SQUARE", "CORNER", "TUNNEL", "PLATFORM", "RAIL", "BRIDGE",
    "BUILDFACADE", "BESPIN_BUILDING", "FUEL_PIPE", "FUEL_CELL",
)
# Yavin repeats this temple-and-attached-tower composition twice.
COMPOSITE_ARCHITECTURE_PAIRS: frozenset[frozenset[str]] = frozenset((
    frozenset(("PROP_MASSASSI_TEMPLE", "PROP_MASSASSI_OBSERVATIONTOWER")),
))
POINT: dict[str, object] = {"type": "array", "items": {"type": "number"},
                            "minItems": POSITION_DIMENSIONS, "maxItems": POSITION_DIMENSIONS}
POSITION: dict[str, object] = {**POINT, "maxItems": MAX_POSITION_DIMENSIONS}
POSITIVE_WORLD: dict[str, object] = {"type": "number", "exclusiveMinimum": 0}


class _ScatterExclusionZones(TypedDict):
    centres: list[list[float]]
    radius_world: float


class WeightedType(TypedDict):
    type: str
    weight: int


@dataclass(frozen=True)
class AnchorContext:
    """What the planet's skirmish map holds of one prop type: per hectare of the whole map (learn_prop_contexts) or of
    its playable area (learn_reference_dressing)."""
    type_name: str
    reference_per_hectare: float
    slope_bin_edges_degrees: tuple[float, ...]   # ANCHOR_SLOPE_BIN_COUNT quantile bins, outer edges 0 and 90
    # The reference's share of the type in each bin: equal unless tied slopes merge quantiles.
    slope_bin_shares: tuple[float, ...]
    slope_median_degrees: float
    # The steepest slope under the type there: none is placed steeper.
    slope_max_degrees: float
    # The median distance from each of the type's objects there to the nearest other; 0 below two objects.
    spacing_world: float
    # The water feature reference_dressing keeps the type beside (feature_bound_props); None places it by slope alone.
    binding: feature_bound_props.FeatureBinding | None = None


class AnchorReport(TypedDict):
    type: str
    cap_count: int
    reference_slope_median_degrees: float
    placed_count: int
    placed_slope_median_degrees: float | None


@dataclass(frozen=True)
class ReferenceDressing:
    """What reference_dressing places, learned from the planet's skirmish map (learn_reference_dressing)."""
    source: str
    # One per placed type: its count per playable hectare of the reference and the slope bins it stands on there.
    types: tuple[AnchorContext, ...]
    # Wildlife and spawn houses inside the reference's playable bounds, by type: counted, never scattered.
    gameplay_counts: dict[str, int]
    # Every tree type inside the reference's playable bounds, by count per playable hectare: never scattered here,
    # read by place_rock_shelves to cap its tree anchors.
    trees_per_hectare: dict[str, float] = field(default_factory=dict)

    def total_per_hectare(self) -> float:
        return sum(dressing_type.reference_per_hectare for dressing_type in self.types)


class BoundTypeReport(TypedDict):
    feature: str
    reach_world: int


class ReferenceDressingReport(TypedDict):
    source: str
    gameplay_objects_not_placed: dict[str, int]
    # Only when the reference binds a type to a feature: per bound type its feature and learned reach...
    bound_types: NotRequired[dict[str, BoundTypeReport]]
    # ...and the bound types left out because the map lacks their feature, with that feature.
    not_placed_needs_feature: NotRequired[dict[str, str]]


# A fixed preset's prop contexts, read by scatter_objects' prepare hook (the reference map read constructs a
# document, which compute_scatter must not) and taken by compute_scatter.
_PREPARED_PROP_CONTEXTS: weakref.WeakKeyDictionary[MapDocument, dict[str, AnchorContext]] = weakref.WeakKeyDictionary()
# Prop contexts by (game data id, planet, map side); shipped maps never change within a session.
_PROP_CONTEXT_CACHE: dict[tuple[int, str, str, float, str | None], dict[str, AnchorContext]] = {}
# reference_dressing's learned types, read and taken as _PREPARED_PROP_CONTEXTS; None when the planet has no
# shipped skirmish map.
_PREPARED_REFERENCE_DRESSING: weakref.WeakKeyDictionary[MapDocument, ReferenceDressing | None] = (
    weakref.WeakKeyDictionary())
# Learned before filtering to the session's catalogue, keyed as _PROP_CONTEXT_CACHE.
_REFERENCE_DRESSING_CACHE: dict[tuple[int, str, str, float, str | None], ReferenceDressing | None] = {}


@dataclass(frozen=True)
class OverlapObject:
    id: int
    type: str
    position: tuple[float, ...]
    footprint: district.Polygon


class OverlapPair(TypedDict):
    ids: tuple[int, int]
    types: tuple[str, str]
    positions: tuple[tuple[float, ...], tuple[float, ...]]
    smaller_footprint_share: float
    extra_separation_world: float


def _is_intentional_overlap(first: str, second: str) -> bool:
    # Stock scenery interlocks architectural modules and blends natural clusters;
    # cargo and electrical boxes are stacked or tucked under building awnings.
    if frozenset((first, second)) in COMPOSITE_ARCHITECTURE_PAIRS:
        return True
    both_props: bool = first.startswith("PROP_") and second.startswith("PROP_")
    both_natural: bool = all(
        any(part in name for part in NATURAL_DRESSING_NAME_PARTS)
        for name in (first, second)
    )
    has_modular_prop: bool = any(
        name.startswith("PROP_") and any(part in name for part in MODULAR_DRESSING_NAME_PARTS)
        for name in (first, second)
    )
    if has_modular_prop or (both_props and both_natural):
        return True
    return any(
        part in name for name in (first, second) for part in STACKABLE_DRESSING_NAME_PARTS
    )


def measure_footprint_overlap(first: district.Polygon, second: district.Polygon) -> tuple[float, float]:
    """Intersection share of the smaller rectangle and shortest separating translation."""
    if not district.intersects(first, second):
        return 0.0, 0.0
    separation_world: float = math.inf
    for polygon in (first, second):
        for start, end in district.edges(polygon):
            axis: np.ndarray = np.array((start[1] - end[1], end[0] - start[0]))
            axis /= np.linalg.norm(axis)
            left: np.ndarray = np.asarray(first) @ axis
            right: np.ndarray = np.asarray(second) @ axis
            separation_world = min(separation_world, float(min(left.max() - right.min(), right.max() - left.min())))
    intersection: list[district.Point] = list(first)
    for start, end in district.edges(second):
        clipped: list[district.Point] = []
        for previous, point in district.edges(tuple(intersection)):
            edge: np.ndarray = np.subtract(end, start)
            previous_offset: np.ndarray = np.subtract(previous, start)
            offset: np.ndarray = np.subtract(point, start)
            previous_side: float = float(edge[0] * previous_offset[1] - edge[1] * previous_offset[0])
            side: float = float(edge[0] * offset[1] - edge[1] * offset[0])
            if (side >= 0) != (previous_side >= 0):
                fraction: float = previous_side / (previous_side - side)
                clipped.append((previous[0] + fraction * (point[0] - previous[0]), previous[1] + fraction * (point[1] - previous[1])))
            if side >= 0:
                clipped.append(point)
        intersection = clipped
    smaller_area_world_squared: float = min(district.area(first), district.area(second))
    return district.area(tuple(intersection)) / smaller_area_world_squared, separation_world + OVERLAP_CLEARANCE_WORLD


def _resolve_overlap_footprint(context: AgentContext, type_crc: int, name: str,
                               unreadable: list[str]) -> district.Footprint | None:
    footprint: object = context.document.footprint_state(type_crc)
    # Non-obstacle dressing has no occupied footprint. Team building slots
    # need their preview model because their XML describes spawn instructions.
    needs_visual_footprint: bool = placement_tools.is_unresolved(footprint) or (
        footprint is None and name.upper().replace(" ", "_").startswith("TEAM_")
    )
    if needs_visual_footprint and context.game is not None:
        try:
            extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(
                context.game.data, context.game.catalogue, name,
            )
        except ValueError as error:
            unreadable.append(str(error))
            return None
        return (
            extent.size_x_world, extent.size_y_world,
            extent.centre_x_world - extent.size_x_world * district.HALF_RATIO,
            extent.centre_y_world - extent.size_y_world * district.HALF_RATIO,
        )
    if placement_tools.is_unresolved(footprint):
        unreadable.append(f"{name}: {footprint.reason}")
        return None
    return cast(district.Footprint | None, footprint)


def _collect_overlap_objects(context: AgentContext) -> tuple[list[OverlapObject], list[str]]:
    footprints: dict[int, district.Footprint | None] = {}
    unreadable: list[str] = []
    objects: list[OverlapObject] = []
    for placed in context.document.objects:
        name: str = context.provider.type_name(placed)
        normalized_name: str = name.upper().replace(" ", "_")
        is_shield_volume: bool = "BASE_SHIELD" in normalized_name and "GENERATOR" not in normalized_name
        if is_shield_volume or any(part in normalized_name for part in NON_SOLID_NAME_PARTS):
            continue
        if placed.type_crc not in footprints:
            footprints[placed.type_crc] = _resolve_overlap_footprint(context, placed.type_crc, name, unreadable)
        dimensions: district.Footprint | None = footprints[placed.type_crc]
        if dimensions is not None and min(dimensions[:POSITION_DIMENSIONS]) > 0:
            objects.append(OverlapObject(
                placed.objectid, name, placed.position,
                district.rectangle(placed.position[:POSITION_DIMENSIONS], placed.rotation[POSITION_DIMENSIONS], dimensions),
            ))
    return objects, unreadable


def find_object_overlaps(context: AgentContext, new_ids: set[int]) -> tuple[int, list[OverlapPair], list[str]]:
    if context.document.kind != "land" or not new_ids:
        return 0, [], []
    objects: list[OverlapObject]
    unreadable: list[str]
    objects, unreadable = _collect_overlap_objects(context)
    pairs: list[OverlapPair] = []
    count = 0
    horizontal_bounds: dict[int, tuple[float, float]] = {
        placed.id: (min(point[0] for point in placed.footprint), max(point[0] for point in placed.footprint))
        for placed in objects
    }
    objects.sort(key=lambda placed: horizontal_bounds[placed.id][0])
    for index, first in enumerate(objects):
        for second in objects[index + 1:]:
            if horizontal_bounds[second.id][0] > horizontal_bounds[first.id][1]:
                break
            if first.id not in new_ids and second.id not in new_ids:
                continue
            if _is_intentional_overlap(first.type.upper(), second.type.upper()):
                continue
            share_ratio: float
            separation_world: float
            share_ratio, separation_world = measure_footprint_overlap(first.footprint, second.footprint)
            if share_ratio <= MAX_OVERLAP_SMALLER_FOOTPRINT_SHARE_RATIO:
                continue
            count += 1
            if len(pairs) < MAX_REPORTED_OVERLAP_PAIRS:
                pairs.append(OverlapPair(
                    ids=(first.id, second.id), types=(first.type, second.type),
                    positions=(first.position, second.position), smaller_footprint_share=share_ratio,
                    extra_separation_world=separation_world,
                ))
    return count, pairs, unreadable


def _placed_objects_result(context: AgentContext, ids: list[int], off_map: int) -> ToolResult:
    count: int
    pairs: list[OverlapPair]
    unreadable: list[str]
    count, pairs, unreadable = find_object_overlaps(context, set(ids))
    warnings: list[str] = []
    if count:
        warnings.append(f"{count} footprint overlaps exceed {MAX_OVERLAP_SMALLER_FOOTPRINT_SHARE_RATIO:.0%} of the smaller footprint (showing up to {MAX_REPORTED_OVERLAP_PAIRS}): " + "; ".join(
            f"ids {pair['ids']}, types {pair['types']}, positions {pair['positions']}; extra separation {pair['extra_separation_world']:.2f} world units" for pair in pairs
        ))
    if unreadable:
        warnings.append("Overlap check incomplete: " + "; ".join(unreadable[:MAX_REPORTED_OVERLAP_PAIRS]))
    return ToolResult(f"Placed {len(ids)} objects", {"ids": ids, "off_map": off_map, "overlap_count": count, "overlaps": pairs}, warning=" ".join(warnings) or None)


@dataclass(frozen=True)
class ScatterPreview:
    document: weakref.ReferenceType[MapDocument]
    revision: int
    positions: tuple[tuple[float, float], ...]
    headings: tuple[float, ...]
    choices: tuple[TemplateChoice, ...]
    target: int
    existing: int
    clustering: tuple[CategoryClustering, ...] = ()
    centres: tuple[tuple[float, float], ...] = ()
    cluster_radius_world: float = 0.0
    rim_clipped_count: int = 0
    overhanging_count: int = 0
    deck_clipped_count: int = 0
    area_hectares: float = 0.0
    density_warning: str | None = None
    water_clipped_count: int = 0
    # The learned trees per forest hectare when the stand was kept to forest ground (in_forest); None otherwise.
    learned_trees_per_forest_hectare: float | None = None
    anchor_capped_count: int = 0
    anchor_reports: tuple[AnchorReport, ...] = ()
    foreign_type_warning: str | None = None
    reference_dressing: ReferenceDressingReport | None = None


def resolve_type(context: AgentContext, name: str) -> TemplateChoice:
    matches: list[TemplateChoice] = [choice for choice in context.provider.choices()
                                    if choice.name.casefold() == name.casefold()]
    if not matches:
        closest: list[str] = closest_types(context.provider, name)
        suffix: str = "; closest types: " + ", ".join(closest) if closest else "; the catalogue is empty"
        raise AgentToolError(f"Unknown object type {name!r}{suffix}")
    return min(matches, key=lambda choice: BROWSER_SOURCE_PREFERENCE.index(choice.source))


def place_objects(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    choice: TemplateChoice = resolve_type(context, cast(str, arguments["type"]))
    positions: list[list[float]] = cast(list[list[float]], arguments["positions"])
    heading: float | None = cast(float | None, arguments.get("heading"))
    headings: list[float] = [resolve_placement_heading(
        context.document, context.provider, choice.name, (point[0], point[1]), explicit_heading=heading)
        for point in positions]
    drop: bool = cast(bool, arguments.get("drop_to_terrain", True))
    if drop or context.document.kind == "space":
        ids: list[int] = context.document.place_objects(
            context.provider, choice, [tuple(point[:POSITION_DIMENSIONS]) for point in positions],
            headings=headings, zs=[point[POSITION_DIMENSIONS] if len(point) == MAX_POSITION_DIMENSIONS else 0.
                                 for point in positions] if context.document.kind == "space" else None)
        return _placed_objects_result(context, list(ids), 0)
    # Prefab placement is the document's atomic API for explicit land Z.
    placements: tuple[PrefabPlacement, ...] = tuple(
        PrefabPlacement(choice, point[0], point[1],
                       point[POSITION_DIMENSIONS] if len(point) == MAX_POSITION_DIMENSIONS else 0.,
                       (0., 0., resolved_heading), None, Carried((), None, None)) for point, resolved_heading in zip(positions, headings))
    result: PrefabResult = context.document.place_prefab(context.provider, placements, absolute_z=True)
    return _placed_objects_result(context, list(result.ids), result.off_map)


@dataclass(frozen=True)
class CategoryClustering:
    category: str
    count: int
    clark_evans_ratio: float | None


@dataclass(frozen=True)
class ScatterLayer:
    category: str
    weighted: tuple[WeightedType, ...]
    density_ratio: float = 1.0
    radius_ratio: float = 1.0
    inner_radius_ratio: float = 0.0
    downslope: bool = False
    # A one-type anchors layer's learned context (split_anchor_layers); None places by the polygon alone.
    context: AnchorContext | None = None


def is_deck_dressing(name: str) -> bool:
    """Whether a type is scenery that must never stand on a bridge deck (it would show through it)."""
    normalized: str = name.upper()
    # A rock-arch bridge names ROCK; it is the deck, not dressing on one.
    return "BRIDGE" not in normalized and any(part in normalized for part in DECK_DRESSING_NAME_PARTS)


def is_dry_land_tree(name: str) -> bool:
    """Whether a type is a tree that never stands in water (every tree but a swamp tree)."""
    normalized: str = name.upper()
    return (classify_dressing_category(normalized) == "trees"
            and not any(part in normalized for part in WATER_TREE_NAME_PARTS))


def is_in_water(ground: scatter.Ground, water_level_world: float | None, position: tuple[float, float]) -> bool:
    """Whether a point of a land map is river or lake: a Water passability vertex, or ground more than
    TREE_MAX_DEPTH_BELOW_WATER_WORLD under the rendered water table."""
    if not ground.land:
        return False
    rows: int
    columns: int
    rows, columns = ground.world.shape
    column: int = min(max(round(position[0] / shaping.CELL), 0), columns - 1)
    row: int = min(max(round(position[1] / shaping.CELL), 0), rows - 1)
    if ground.passability is not None and ground.passability[row, column] == lint.WATER:
        return True
    if water_level_world is None:
        return False
    return terrain.sample_height(ground.world, *position) < water_level_world - TREE_MAX_DEPTH_BELOW_WATER_WORLD


def classify_dressing_category(name: str) -> str:
    normalized: str = name.upper()
    if any(part in normalized for part in ROCK_NAME_PARTS):
        return "rocks"
    if any(part in normalized for part in TREE_NAME_PARTS):
        return "trees"
    if any(part in normalized for part in UNDERGROWTH_NAME_PARTS):
        return "undergrowth"
    return "props"


def _build_preset_layers(context: AgentContext, preset: str, reference_map: str | None = None) -> tuple[ScatterLayer, ...]:
    if context.document.kind != "land" or context.game is None:
        raise AgentToolError("Dressing presets require a land map and configured game reference profiles")
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if not planet and reference_map is None:
        raise AgentToolError("Set map.planet_name before choosing a dressing preset")
    profiles: tuple[reference.ReferenceProfile, ...] = _read_planet_profiles(context, planet, reference_map)
    populations: dict[str, int] = {}
    available: set[str] = {choice.name.upper() for choice in context.provider.choices()}
    for profile in profiles:
        if profile.kind != "land":
            continue
        for population in profile.prop_types:
            if population.name.upper() in available:
                populations[population.name] = populations.get(population.name, 0) + population.count
    groups: dict[str, list[WeightedType]] = {name: [] for name in ("trees", "undergrowth", "rocks", "logs")}
    for name, count in populations.items():
        category: str = "logs" if any(part in name.upper() for part in FALLEN_LOG_NAME_PARTS) else classify_dressing_category(name)
        if category in groups:
            groups[category].append(WeightedType(type=name, weight=max(WEIGHT_MIN, min(WEIGHT_MAX, count))))
    is_temperate: bool = landmarks.PLANET_FAMILIES.get(planet.casefold()) == landmarks.FAMILY_TEMPERATE
    use_temperate_fallback: bool = is_temperate and reference_map is None
    if preset == "rock_outcrop" and not groups["rocks"] and use_temperate_fallback:
        groups["rocks"] = [WeightedType(type=name, weight=WEIGHT_MIN) for name in TEMPERATE_ROCK_FALLBACK_TYPES
                           if name.upper() in available]
    if preset in FLOOR_PRESETS:
        return _build_floor_layers(groups, preset, planet)
    main: list[WeightedType] = groups["trees" if preset == "forest_stand" else "rocks"]
    if not main:
        raise AgentToolError(f"The {planet} reference profile has no suitable {preset} dressing types")
    # Model extents distinguish canopy/anchor sizes across planet naming schemes.
    sizes: dict[str, float] = {}
    for entry in main:
        try:
            extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(context.game.data, context.game.catalogue, entry["type"])
        except ValueError as error:
            raise AgentToolError(f"Preset size measurement failed: {error}") from error
        sizes[entry["type"]] = max(extent.size_x_world, extent.size_y_world, extent.size_z_world)
    main.sort(key=lambda entry: sizes[entry["type"]])
    split: int = max(1, len(main) // PRESET_SMALL_SHARE_DIVISOR)
    small: tuple[WeightedType, ...] = tuple(main[:split])
    large: tuple[WeightedType, ...] = tuple(main[split:] or main)
    if preset == "rock_outcrop":
        return (ScatterLayer("anchors", large, radius_ratio=PRESET_ANCHOR_RADIUS_RATIO),
                ScatterLayer("small_rocks", small, PRESET_SMALL_ROCK_DENSITY_RATIO, downslope=True),
                ScatterLayer("scree", small, PRESET_SCREE_DENSITY_RATIO, scatter.UNDERGROWTH_RADIUS_RATIO, downslope=True))
    ground_cover: tuple[WeightedType, ...] = tuple(entry for entry in groups["undergrowth"]
        if any(part in entry["type"].upper() for part in GROUND_COVER_NAME_PARTS))
    bushes: tuple[WeightedType, ...] = tuple(entry for entry in groups["undergrowth"] if entry not in ground_cover)
    rim: tuple[WeightedType, ...] = (*small, *bushes)
    accents: tuple[WeightedType, ...] = tuple(groups["logs"] or groups["rocks"])
    layers: list[ScatterLayer] = [ScatterLayer("canopy", large, radius_ratio=PRESET_RIM_RADIUS_RATIO),
        ScatterLayer("rim", rim, inner_radius_ratio=PRESET_RIM_RADIUS_RATIO)]
    if ground_cover:
        layers.append(ScatterLayer("ground_cover", ground_cover, scatter.UNDERGROWTH_DENSITY_RATIO, scatter.UNDERGROWTH_RADIUS_RATIO))
    if accents:
        layers.append(ScatterLayer("accents", accents, PRESET_ACCENT_DENSITY_RATIO))
    return tuple(layers)


def _read_planet_profiles(context: AgentContext, planet: str,
                          reference_map: str | None) -> tuple[reference.ReferenceProfile, ...]:
    assert context.game is not None, "planet reference profiles need configured game data"
    if reference_map is not None:
        from .tools_relief import _open_named_reference

        map_path, _ = _open_named_reference(context.game, reference_map)
        return (reference.profile_map(reference.stock_context(context.game), map_path),)
    try:
        return reference.profile_document_planet(context.game, context.document, planet,
                                                  "both" if context.game.mod else "stock")
    except ValueError as error:
        raise AgentToolError(str(error)) from error


def calculate_preset_base_density(density: float, layers: tuple[ScatterLayer, ...]) -> float:
    """The density each preset layer scales by its density_ratio, so that all the layers together place
    ``density``; outcrop anchors take their share from the cluster count first."""
    anchor_share_ratio: float = PRESET_ANCHOR_SHARE_RATIO if any(layer.category == "anchors" for layer in layers) else 0.
    ratio_total: float = sum(layer.density_ratio for layer in layers if layer.category != "anchors")
    return density * (1 - anchor_share_ratio) / ratio_total


def open_dressing_reference(game: headless.Game, planet: str, role: str, side_world: float,
                             reference_map: str | None) -> tuple[str, MapDocument] | None:
    from .tools_relief import _open_named_reference
    from .tools_terrain import open_planet_reference  # deferred: tools_terrain imports this module

    if reference_map is not None:
        return _open_named_reference(game, reference_map)
    return open_planet_reference(game, planet, role, side_world=side_world)


def learn_prop_contexts(context: AgentContext, reference_map: str | None = None) -> dict[str, AnchorContext]:
    """For each prop in the reference, learn its density and the distribution of slopes under it."""
    assert context.game is not None, "prop contexts need configured game data"
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[int, str, str, float, str | None] = (id(context.game.data), role, planet.casefold(), side_world, reference_map)
    if key in _PROP_CONTEXT_CACHE:
        return _PROP_CONTEXT_CACHE[key]
    found: tuple[str, MapDocument] | None = open_dressing_reference(context.game, planet, role, side_world, reference_map)
    if found is None:
        return {}
    document: MapDocument = found[1]
    provider: TemplateProvider = headless.provider_for(document, reference.stock_context(context.game))
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights)
    xmin, xmax, ymin, ymax = document.placement_bounds()
    map_hectares: float = (xmax - xmin) * (ymax - ymin) / scatter.AREA_UNIT
    samples_degrees: dict[str, list[float]] = {}
    positions_world: dict[str, list[tuple[float, float]]] = {}
    for placed in document.objects:
        name: str = provider.type_name(placed).upper()
        slope_degrees: float = float(sample_slopes_degrees(slopes_degrees, np.asarray([placed.position[:2]]))[0])
        samples_degrees.setdefault(name, []).append(slope_degrees)
        positions_world.setdefault(name, []).append((float(placed.position[0]), float(placed.position[1])))
    _PROP_CONTEXT_CACHE[key] = {name: build_anchor_context(name, slopes, map_hectares, positions_world[name])
                                for name, slopes in samples_degrees.items()}
    return _PROP_CONTEXT_CACHE[key]


def build_anchor_context(type_name: str, slopes_degrees: list[float], map_hectares: float,
                         positions_world: list[tuple[float, float]]) -> AnchorContext:
    edges_degrees: np.ndarray = np.quantile(slopes_degrees, np.linspace(0.0, 1.0, ANCHOR_SLOPE_BIN_COUNT + 1))
    # The outer bins run to flat ground and to vertical, so every slope falls in a bin.
    edges_degrees[0] = 0.0
    edges_degrees[-1] = MAX_SLOPE_DEGREES
    bin_ids: np.ndarray = find_slope_bins(edges_degrees, np.asarray(slopes_degrees))
    shares: np.ndarray = np.bincount(bin_ids, minlength=ANCHOR_SLOPE_BIN_COUNT) / bin_ids.size
    return AnchorContext(type_name, len(slopes_degrees) / map_hectares, tuple(float(edge) for edge in edges_degrees),
                         tuple(float(share) for share in shares), float(np.median(slopes_degrees)),
                         float(np.max(slopes_degrees)), measure_nearest_neighbour_median_world(positions_world))


def measure_nearest_neighbour_median_world(positions_world: list[tuple[float, float]]) -> float:
    """The median distance from each point to its nearest other point; 0 for fewer than two points."""
    if len(positions_world) < 2:
        return 0.0
    points: np.ndarray = np.asarray(positions_world, dtype=float)
    # One row of distances at a time: a reference type can hold thousands of objects.
    nearest_world: list[float] = []
    for index, point in enumerate(points):
        distances_world: np.ndarray = np.hypot(*(points - point).T)
        distances_world[index] = np.inf
        nearest_world.append(float(distances_world.min()))
    return float(np.median(nearest_world))


def sample_slopes_degrees(slopes_degrees: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """The slope plane at the vertex nearest each (x, y) point, clipped to the grid."""
    rows: int
    columns: int
    rows, columns = slopes_degrees.shape
    column_indices: np.ndarray = np.clip(np.rint(points_world[:, 0] / shaping.CELL).astype(int), 0, columns - 1)
    row_indices: np.ndarray = np.clip(np.rint(points_world[:, 1] / shaping.CELL).astype(int), 0, rows - 1)
    return slopes_degrees[row_indices, column_indices]


def learn_reference_dressing(context: AgentContext, reference_map: str | None = None) -> ReferenceDressing | None:
    """Learn the reference's dressing types that are available in the session's catalogue."""
    assert context.game is not None, "reference dressing needs configured game data"
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[int, str, str, float, str | None] = (id(context.game.data), role, planet.casefold(), side_world, reference_map)
    if key not in _REFERENCE_DRESSING_CACHE:
        found: tuple[str, MapDocument] | None = open_dressing_reference(
            context.game, planet, role, side_world, reference_map)
        _REFERENCE_DRESSING_CACHE[key] = None if found is None else bind_dressing_to_features(
            found[0], found[1], headless.provider_for(found[1], reference.stock_context(context.game)))
    learned: ReferenceDressing | None = _REFERENCE_DRESSING_CACHE[key]
    if learned is None:
        return None
    available: set[str] = {choice.name.upper() for choice in context.provider.choices()}
    return replace(learned, types=tuple(dressing_type for dressing_type in learned.types
                                        if dressing_type.type_name in available))


def bind_dressing_to_features(source: str, document: MapDocument, provider: TemplateProvider) -> ReferenceDressing:
    """The reference map's dressing (measure_reference_dressing), each type carrying the water feature it stands
    beside there, if any."""
    playable: reference.PlayableObjects = reference.measure_playable_object_types(document, provider)
    dressing: ReferenceDressing = measure_reference_dressing(source, playable)
    bindings: dict[str, feature_bound_props.FeatureBinding] = feature_bound_props.learn_feature_bindings(
        document, playable, {dressing_type.type_name for dressing_type in dressing.types})
    return replace(dressing, types=tuple(replace(dressing_type, binding=bindings.get(dressing_type.type_name))
                                         for dressing_type in dressing.types))


def measure_reference_dressing(source: str, playable: reference.PlayableObjects) -> ReferenceDressing:
    """Splits a reference's playable object types into the dressing reference_dressing places (props, not trees or
    landmarks, at least MIN_REFERENCE_PROP_COUNT of them), the wildlife and spawn houses it only reports and the tree
    densities place_rock_shelves caps its anchors at."""
    from .census import LARGE_PROP_TYPE_FAMILIES  # deferred: census imports this module

    dressing_types: list[AnchorContext] = []
    gameplay_counts: dict[str, int] = {}
    trees_per_hectare: dict[str, float] = {}
    for object_type in playable.types:
        category: str = object_type.category.casefold()
        is_gameplay: bool = WILDLIFE_CATEGORY_WORD in category or object_type.name.endswith(SPAWN_HOUSE_NAME_SUFFIX)
        if is_gameplay:
            gameplay_counts[object_type.name] = len(object_type.slopes_degrees)
            continue
        is_landmark: bool = any(family in object_type.name.casefold() for family in LARGE_PROP_TYPE_FAMILIES)
        is_tree: bool = classify_dressing_category(object_type.name) == "trees"
        if is_tree:
            trees_per_hectare[object_type.name.upper()] = len(object_type.slopes_degrees) / playable.playable_hectares
        is_dressing: bool = reference.PROP_CATEGORY_WORD in category and not is_landmark and not is_tree
        if is_dressing and len(object_type.slopes_degrees) >= MIN_REFERENCE_PROP_COUNT:
            dressing_types.append(build_anchor_context(object_type.name, list(object_type.slopes_degrees),
                                                       playable.playable_hectares, list(object_type.positions_world)))
    return ReferenceDressing(source, tuple(dressing_types), gameplay_counts, trees_per_hectare)


def build_reference_dressing_layers(dressing: ReferenceDressing) -> tuple[ScatterLayer, ...]:
    """One layer per learned type, taking its share of the total density and accepted by its own slope bins."""
    total_per_hectare: float = dressing.total_per_hectare()
    return tuple(ScatterLayer(classify_dressing_category(dressing_type.type_name),
                              (WeightedType(type=dressing_type.type_name, weight=WEIGHT_MIN),),
                              dressing_type.reference_per_hectare / total_per_hectare, context=dressing_type)
                 for dressing_type in dressing.types)


def describe_foreign_preset_types(preset: str, layers: tuple[ScatterLayer, ...],
                                  contexts: dict[str, AnchorContext]) -> str | None:
    """A warning when most of a fixed preset's types are absent from the planet's skirmish map; None without one."""
    if not contexts:
        return None
    type_names: set[str] = {entry["type"].upper() for layer in layers for entry in layer.weighted}
    foreign: list[str] = sorted(name for name in type_names if name not in contexts)
    if len(foreign) <= MAX_PRESET_FOREIGN_TYPE_SHARE_RATIO * len(type_names):
        return None
    return (f"{len(foreign)} of {preset}'s {len(type_names)} types are absent from the planet's skirmish map "
            f"({', '.join(foreign)}): call undo_edit and scatter preset {REFERENCE_DRESSING_PRESET} for the "
            "reference's own dressing")


def take_reference_dressing(context: AgentContext, arguments: dict[str, object]) -> ReferenceDressing:
    if "density_per_hectare" in arguments:
        raise AgentToolError(f"{REFERENCE_DRESSING_PRESET} places the reference's own densities; omit density_per_hectare")
    dressing: ReferenceDressing | None = _PREPARED_REFERENCE_DRESSING.pop(context.document, None)
    if dressing is None:
        raise AgentToolError(f"{REFERENCE_DRESSING_PRESET} needs a land map, game data and a shipped skirmish map of "
                             "map.planet_name to learn from")
    if not dressing.types:
        raise AgentToolError(f"{dressing.source} holds no prop type at least {MIN_REFERENCE_PROP_COUNT} times inside "
                             "its playable bounds that this game's catalogue has: there is no reference dressing to place")
    return dressing


def drop_featureless_bound_types(dressing: ReferenceDressing, feature_distances_world: dict[str, np.ndarray]
                                 ) -> tuple[ReferenceDressing, dict[str, str]]:
    """dressing without the types bound to a feature the map lacks, and those types with their feature: on a map
    with no waterfall, Dantooine's waterfall spray has nowhere it belongs."""
    featureless: dict[str, str] = {dressing_type.type_name: dressing_type.binding.feature
                                   for dressing_type in dressing.types
                                   if dressing_type.binding is not None
                                   and dressing_type.binding.feature not in feature_distances_world}
    kept: tuple[AnchorContext, ...] = tuple(dressing_type for dressing_type in dressing.types
                                            if dressing_type.type_name not in featureless)
    if not kept:
        raise AgentToolError(f"Every type {dressing.source} dresses with stands beside a feature this map lacks: "
                             + ", ".join(f"{name} needs a {feature}" for name, feature in featureless.items()))
    return replace(dressing, types=kept), featureless


def describe_reference_dressing(dressing: ReferenceDressing, featureless_bound_types: dict[str, str]
                                ) -> ReferenceDressingReport:
    """The source and unplaced gameplay objects, plus the bound types' features and reaches when there are any."""
    report: ReferenceDressingReport = ReferenceDressingReport(source=dressing.source,
                                                              gameplay_objects_not_placed=dressing.gameplay_counts)
    bound_types: dict[str, BoundTypeReport] = {
        dressing_type.type_name: BoundTypeReport(feature=dressing_type.binding.feature,
                                                 reach_world=round(dressing_type.binding.reach_world))
        for dressing_type in dressing.types if dressing_type.binding is not None}
    if bound_types:
        report["bound_types"] = bound_types
    if featureless_bound_types:
        report["not_placed_needs_feature"] = featureless_bound_types
    return report


def _prepare_scatter(context: AgentContext, arguments: dict[str, object]) -> None:
    # tools_review imports this module through blockers, so it is imported where it is used.
    from .tools_review import prepare_reference_check_counts

    # Props outside the playable bounds share the C1 budget, which the gate's reference counts set.
    if arguments.get("allow_outside_playable") and context.document.kind == "land":
        prepare_reference_check_counts(context, arguments)
    preset: object = arguments.get("preset")
    if preset is None or context.document.kind != "land" or context.game is None:
        return
    reference_map: str | None = cast(str | None, arguments.get("reference_map"))
    if preset == REFERENCE_DRESSING_PRESET:
        _PREPARED_REFERENCE_DRESSING[context.document] = (
            learn_reference_dressing(context, reference_map) if reference_map is not None
            else learn_reference_dressing(context))
        return
    _PREPARED_PROP_CONTEXTS[context.document] = (
        learn_prop_contexts(context, reference_map) if reference_map is not None else learn_prop_contexts(context))


def refuse_past_outside_budget(document: MapDocument, positions: tuple[tuple[float, float], ...]) -> None:
    """Refuse a scatter whose props outside the playable bounds would pass the C1 budget's remainder."""
    # Imported here for the same import cycle as in _prepare_scatter.
    from .tools_review import OutsideBoundsBudget, is_inside_playable, read_outside_bounds_budget

    budget: OutsideBoundsBudget | None = read_outside_bounds_budget(document)
    if budget is None:
        return
    outside_count: int = sum(not is_inside_playable(document, x_world, y_world) for x_world, y_world in positions)
    if outside_count <= budget.left_count:
        return
    raise AgentToolError(
        f"Refused: {outside_count} props would stand outside the playable bounds, over the {budget.left_count} the "
        f"check_map C1 budget has left (limit {budget.limit_count}, {budget.outside_count} already outside); scale "
        f"density_per_hectare by {budget.left_count}/{outside_count} or shrink the polygon")


def split_anchor_layers(layers: tuple[ScatterLayer, ...],
                        contexts: dict[str, AnchorContext]) -> tuple[ScatterLayer, ...]:
    """rock_outcrop's anchors layer as one layer per type the reference places, each taking the anchors' density in
    proportion to its reference count, so each type is accepted by its own slope; types the reference lacks (the
    temperate fallback) stay together in one layer placed as before."""
    split: list[ScatterLayer] = []
    for layer in layers:
        if layer.category != "anchors":
            split.append(layer)
            continue
        known: list[WeightedType] = [entry for entry in layer.weighted if entry["type"].upper() in contexts]
        unknown: tuple[WeightedType, ...] = tuple(entry for entry in layer.weighted if entry not in known)
        known_total_per_hectare: float = sum(contexts[entry["type"].upper()].reference_per_hectare for entry in known)
        # Known types share their part of the anchors (by type count, when some types are unknown) by reference count.
        for entry in known:
            anchor: AnchorContext = contexts[entry["type"].upper()]
            share_ratio: float = anchor.reference_per_hectare / known_total_per_hectare
            split.append(replace(layer, weighted=(entry,), density_ratio=share_ratio * len(known) / len(layer.weighted),
                                 context=anchor))
        if unknown:
            split.append(replace(layer, weighted=unknown, density_ratio=len(unknown) / len(layer.weighted)))
    return tuple(split)


def build_slope_acceptance(anchor: AnchorContext, area_slopes_degrees: np.ndarray) -> np.ndarray:
    """Per slope bin of anchor, the share of candidate points to accept: the reference's share of the type in the bin
    over the scatter area's share of the bin, scaled so the likeliest bin accepts every point; placed anchors then
    stand on slopes as the reference's do wherever the area offers them. Area steeper than the reference's steepest
    takes no share: nothing is placed there (measure_slope_acceptance)."""
    edges_degrees: np.ndarray = np.asarray(anchor.slope_bin_edges_degrees)
    in_range_slopes_degrees: np.ndarray = area_slopes_degrees[area_slopes_degrees <= anchor.slope_max_degrees]
    if not in_range_slopes_degrees.size:
        # An area holding no grid vertex of the type's slopes offers none to match, so no anchor of it stands there.
        return np.zeros(ANCHOR_SLOPE_BIN_COUNT)
    bin_ids: np.ndarray = find_slope_bins(edges_degrees, in_range_slopes_degrees)
    area_shares: np.ndarray = np.bincount(bin_ids, minlength=ANCHOR_SLOPE_BIN_COUNT) / bin_ids.size
    weights: np.ndarray = np.divide(np.asarray(anchor.slope_bin_shares), area_shares,
                                    out=np.zeros(ANCHOR_SLOPE_BIN_COUNT), where=area_shares > 0)
    return weights / weights.max()


def measure_mean_acceptance_ratio(anchor: AnchorContext, slope_acceptance: np.ndarray,
                                  area_slopes_degrees: np.ndarray, area_distance_acceptance: np.ndarray) -> float:
    """The share of the scatter area's vertices slope acceptance and a bound type's distance acceptance
    (area_distance_acceptance, all 1 for an unbound type) keep; 1 when nothing is kept. reference_dressing divides a
    type's density by it: the reference's count per hectare holds over the whole area, and the slope and distance bins
    only move where the objects stand."""
    if not area_slopes_degrees.size:
        return 1.0
    kept_ratios: np.ndarray = (measure_slope_acceptance(anchor, slope_acceptance, area_slopes_degrees)
                               * area_distance_acceptance)
    mean_ratio: float = float(np.mean(kept_ratios))
    return mean_ratio if mean_ratio > 0 else 1.0


def measure_slope_acceptance(anchor: AnchorContext, slope_acceptance: np.ndarray,
                             slopes_degrees: np.ndarray) -> np.ndarray:
    """Per slope, the share of points on it to accept: its bin's acceptance, and none past the reference's steepest
   ."""
    bins: np.ndarray = find_slope_bins(np.asarray(anchor.slope_bin_edges_degrees), slopes_degrees)
    return np.where(slopes_degrees <= anchor.slope_max_degrees, slope_acceptance[bins], 0.0)


class TypeSpacingIndex(scatter.SpacingIndex):
    """A learned type's own spacing over the call's shared min_spacing index: a point is too close within the shared
    spacing of any object, or within spacing_world of an object of the type."""

    def __init__(self, shared: scatter.SpacingIndex, own_points_world: list[tuple[float, float]],
                 spacing_world: float) -> None:
        self.shared: scatter.SpacingIndex = shared
        super().__init__((), spacing_world)
        # The shared index already holds these, so they skip this class's add.
        for x_world, y_world in own_points_world:
            super().add(x_world, y_world)

    def near(self, x: float, y: float) -> bool:
        return self.shared.near(x, y) or super().near(x, y)

    def add(self, x: float, y: float) -> None:
        super().add(x, y)
        self.shared.add(x, y)


def measure_type_spacing_world(document: MapDocument, anchor: AnchorContext, choice: TemplateChoice,
                               min_spacing_world: float) -> float:
    """How far apart a learned type's own objects stand: the reference's median nearest-neighbour distance, at least
    min_spacing and at least the smaller side of the type's obstacle footprint (closer, one footprint stands inside
    the other). with every type at min_spacing 25, reference_dressing piled 41 rock forms at a median
    nearest-neighbour distance of 32 where Tatooine's 30 stand 162 apart."""
    footprint: object = document.footprint_state(choice.type_crc)
    footprint_side_world: float = 0.0
    if footprint is not None and not placement_tools.is_unresolved(footprint):
        width_world, height_world, _, _ = cast(tuple[float, float, float, float], footprint)
        footprint_side_world = min(width_world, height_world)
    return max(min_spacing_world, anchor.spacing_world, footprint_side_world)


def measure_centre_count_ratio(radius_world: float, spacing_world: float) -> float:
    """How many times its share of the clusters a type spaced spacing_world apart needs: a preset cluster's objects
    over those one cluster of radius_world holds at that spacing (about a square grid at the spacing over the
    cluster's diameter), and at least 1, so its count spreads instead of being cut short."""
    if spacing_world <= 0:
        return 1.0
    capacity: int = max(1, math.floor((2 * radius_world / spacing_world) ** 2))
    return max(1.0, PRESET_CLUSTER_OBJECTS_PER_CENTRE / capacity)


def find_slope_bins(edges_degrees: np.ndarray, slopes_degrees: np.ndarray) -> np.ndarray:
    """Each slope's bin among the ANCHOR_SLOPE_BIN_COUNT bins edges_degrees bound; a slope on an inner edge falls in
    the bin above it."""
    return np.clip(np.digitize(slopes_degrees, edges_degrees[1:-1]), 0, ANCHOR_SLOPE_BIN_COUNT - 1)


def read_area_values(plane: np.ndarray, shape: scatter.ClippedPolygon) -> np.ndarray:
    """The plane's value (a slope, a feature distance) at every grid vertex inside the scatter shape."""
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(plane.shape)
    vertices_world: np.ndarray = np.column_stack((columns.ravel(), rows.ravel())) * shaping.CELL
    return plane.ravel()[shape.contains(vertices_world)]


def sample_anchor_centres(rng: np.random.Generator, shape: scatter.ClippedPolygon, count: int,
                          accept: Callable[[np.ndarray], np.ndarray], fallback_centres: np.ndarray) -> np.ndarray:
    """Up to count cluster centres inside shape that accept passes; fallback_centres when it passes none (the area
    offers no ground of the type's slopes, and its anchors stay as rare as the acceptance makes them)."""
    left, bottom, right, top = shape.bbox
    candidates: np.ndarray = rng.uniform((left, bottom), (max(left, right), max(bottom, top)),
                                         (count * scatter.ATTEMPTS_PER_POINT, POSITION_DIMENSIONS))
    accepted: np.ndarray = candidates[shape.contains(candidates) & accept(candidates)][:count]
    return accepted if len(accepted) else fallback_centres


def find_reach_vertices_world(distances_world: np.ndarray, shape: scatter.ClippedPolygon,
                              reach_world: float) -> np.ndarray:
    """The (x, y) of every grid vertex inside the scatter shape within reach_world of a feature."""
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(distances_world.shape)
    vertices_world: np.ndarray = np.column_stack((columns.ravel(), rows.ravel())) * shaping.CELL
    return vertices_world[shape.contains(vertices_world) & (distances_world.ravel() <= reach_world)]


def sample_bound_centres(rng: np.random.Generator, reach_vertices_world: np.ndarray, shape: scatter.ClippedPolygon,
                         count: int, accept: Callable[[np.ndarray], np.ndarray],
                         fallback_centres: np.ndarray) -> np.ndarray:
    """Up to count cluster centres for a feature-bound type, drawn about grid vertices within its reach and passed by
    accept; fallback_centres when none pass. centres drawn over the whole map almost never landed on the few
    vertices beside a waterfall that its distance bins favour, and no spray was placed."""
    if not len(reach_vertices_world):
        return fallback_centres
    picks: np.ndarray = rng.integers(len(reach_vertices_world), size=count * scatter.ATTEMPTS_PER_POINT)
    # Jittered within a cell, so centres are not pinned to the grid.
    candidates: np.ndarray = reach_vertices_world[picks] + rng.uniform(
        -shaping.CELL / 2, shaping.CELL / 2, (len(picks), POSITION_DIMENSIONS))
    accepted: np.ndarray = candidates[shape.contains(candidates) & accept(candidates)][:count]
    return accepted if len(accepted) else fallback_centres


def try_claim_anchor_cap(remaining_caps: dict[str, int], type_name: str) -> bool:
    """Whether one more of type_name may be placed, taking it from remaining_caps when the type has a cap; a type
    without one always may."""
    if type_name not in remaining_caps:
        return True
    if remaining_caps[type_name] <= 0:
        return False
    remaining_caps[type_name] -= 1
    return True


def count_anchor_caps(context: AgentContext, layers: tuple[ScatterLayer, ...]) -> dict[str, int]:
    """Per learned anchor type, how many more the map may hold: MAX_ANCHOR_REFERENCE_COUNT_RATIO times its reference
    count per hectare over the whole map, less those it already holds."""
    document: MapDocument = context.document
    xmin, xmax, ymin, ymax = document.placement_bounds()
    map_hectares: float = (xmax - xmin) * (ymax - ymin) / scatter.AREA_UNIT
    caps: dict[str, int] = {layer.context.type_name: math.floor(
        MAX_ANCHOR_REFERENCE_COUNT_RATIO * layer.context.reference_per_hectare * map_hectares)
        for layer in layers if layer.context is not None}
    for placed in document.objects:
        name: str = context.provider.type_name(placed).upper()
        if name in caps:
            caps[name] -= 1
    return {name: max(cap, 0) for name, cap in caps.items()}


def describe_anchor_placement(layers: tuple[ScatterLayer, ...], caps: dict[str, int],
                              placed_slopes_degrees: dict[str, list[float]]) -> tuple[AnchorReport, ...]:
    """Per learned anchor type, how many this call could place (count_anchor_caps), how many it placed, and the median
    slope under the reference's and under those placed."""
    reports: list[AnchorReport] = []
    for layer in layers:
        if layer.context is None:
            continue
        slopes: list[float] = placed_slopes_degrees.get(layer.context.type_name, [])
        reports.append(AnchorReport(
            type=layer.context.type_name, cap_count=caps[layer.context.type_name],
            reference_slope_median_degrees=round(layer.context.slope_median_degrees, SLOPE_ROUND_DIGITS),
            placed_count=len(slopes),
            placed_slope_median_degrees=round(float(np.median(slopes)), SLOPE_ROUND_DIGITS) if slopes else None))
    return tuple(reports)


def _measure_reference_density_per_hectare(context: AgentContext, type_names: set[str],
                                           reference_map: str | None) -> float | None:
    """Objects of these types per hectare across the planet's land reference maps; None without game data."""
    if context.game is None:
        return None
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    land_profiles: list[reference.ReferenceProfile] = [profile for profile in _read_planet_profiles(context, planet, reference_map)
                                                       if profile.kind == "land"]
    area_hectares: float = sum(profile.area_hectares for profile in land_profiles)
    count: int = sum(population.count for profile in land_profiles for population in profile.prop_types
                     if population.name.upper() in type_names)
    return count / area_hectares if area_hectares else None


def _describe_excess_density(context: AgentContext, preset: str, type_names: set[str], added_count: int,
                             reference_map: str | None) -> str | None:
    """A warning when the map's objects of the preset's types exceed MAX_PRESET_REFERENCE_DENSITY_RATIO times the
    planet reference's count per hectare; the whole map is compared because one stand is rightly denser locally."""
    reference_per_hectare: float | None = _measure_reference_density_per_hectare(context, type_names, reference_map)
    if not reference_per_hectare:
        return None
    document: MapDocument = context.document
    xmin, xmax, ymin, ymax = document.placement_bounds()
    map_hectares: float = (xmax - xmin) * (ymax - ymin) / scatter.AREA_UNIT
    map_count: int = added_count + sum(context.provider.type_name(placed).upper() in type_names
                                       for placed in document.objects)
    map_per_hectare: float = map_count / map_hectares
    if map_per_hectare <= MAX_PRESET_REFERENCE_DENSITY_RATIO * reference_per_hectare:
        return None
    return (f"DENSITY WARNING: with this {preset} the map holds {map_count:,} objects of its types, "
            f"{map_per_hectare:.2f} per hectare: {map_per_hectare / reference_per_hectare:.1f} times the planet "
            f"reference's {reference_per_hectare:.2f}. Call undo_edit or delete objects unless the map is meant to be this "
            "dense; density_per_hectare is the total over the preset's layers.")


def _build_floor_layers(groups: dict[str, list[WeightedType]], preset: str, planet: str) -> tuple[ScatterLayer, ...]:
    """desert_scrub: the planet's bushes with a few rocks; forest_floor: its ground cover with a few fallen logs."""
    main: list[WeightedType] = groups["undergrowth"]
    if not main:
        raise AgentToolError(f"The {planet} reference profile has no suitable {preset} dressing types")
    accents: list[WeightedType] = groups["rocks" if preset == "desert_scrub" else "logs"]
    layers: list[ScatterLayer] = [ScatterLayer("scrub" if preset == "desert_scrub" else "ground_cover", tuple(main))]
    if accents:
        layers.append(ScatterLayer("accents", tuple(accents), PRESET_ACCENT_DENSITY_RATIO))
    return tuple(layers)


def _shift_centres_downhill(centres: np.ndarray, radius_world: float, ground: scatter.Ground) -> np.ndarray:
    if not ground.land:
        return centres
    gradient_y, gradient_x = np.gradient(ground.world)
    width: int = ground.world.shape[1]
    height: int = ground.world.shape[0]
    x_indices: np.ndarray = np.clip(np.rint(centres[:, 0] / terrain.CELL_SIZE).astype(int), 0, width - 1)
    y_indices: np.ndarray = np.clip(np.rint(centres[:, 1] / terrain.CELL_SIZE).astype(int), 0, height - 1)
    downhill: np.ndarray = -np.column_stack((gradient_x[y_indices, x_indices], gradient_y[y_indices, x_indices]))
    lengths: np.ndarray = np.linalg.norm(downhill, axis=1)
    return centres + downhill / np.maximum(lengths[:, None], 1.) * radius_world * PRESET_RIM_RADIUS_RATIO


# Presets place density_per_hectare across all their layers; this budget, set when forest layers placed 4.08 times
# it, is four times Mandalore's 3,982 objects (largest single type: 1,084), so a whole-map stand always fits.
MAX_AGENT_SCATTER_OBJECTS = 16384


def compute_scatter(context: AgentContext, arguments: dict[str, object]) -> ScatterPreview:
    preset: str | None = cast(str | None, arguments.get("preset"))
    reference_map: str | None = cast(str | None, arguments.get("reference_map"))
    if preset is not None and "types_with_weights" in arguments:
        raise AgentToolError("Choose preset or types_with_weights, not both")
    if preset != REFERENCE_DRESSING_PRESET and "density_per_hectare" not in arguments:
        raise AgentToolError(f"density_per_hectare is required unless preset is {REFERENCE_DRESSING_PRESET}")
    layers: tuple[ScatterLayer, ...]
    preset_layers: tuple[ScatterLayer, ...] = ()
    foreign_type_warning: str | None = None
    reference_dressing: ReferenceDressing | None = None
    feature_distances_world: dict[str, np.ndarray] = {}
    featureless_bound_types: dict[str, str] = {}
    if preset == REFERENCE_DRESSING_PRESET:
        reference_dressing = take_reference_dressing(context, arguments)
        if any(dressing_type.binding is not None for dressing_type in reference_dressing.types):
            feature_distances_world = feature_bound_props.measure_feature_distances_world(context.document)
            reference_dressing, featureless_bound_types = drop_featureless_bound_types(reference_dressing,
                                                                                       feature_distances_world)
        preset_layers = build_reference_dressing_layers(reference_dressing)
        layers = preset_layers
    elif preset is not None:
        preset_layers = _build_preset_layers(context, preset, reference_map)
        contexts: dict[str, AnchorContext] = _PREPARED_PROP_CONTEXTS.pop(context.document, {})
        foreign_type_warning = describe_foreign_preset_types(preset, preset_layers, contexts)
        if preset == "rock_outcrop":
            preset_layers = split_anchor_layers(preset_layers, contexts)
        layers = preset_layers
    elif "types_with_weights" in arguments:
        layers = (ScatterLayer("main", tuple(cast(list[WeightedType], arguments["types_with_weights"]))),)
    else:
        raise AgentToolError("Supply types_with_weights or preset")
    if "undergrowth_types_with_weights" in arguments:
        layers += (ScatterLayer("undergrowth", tuple(cast(list[WeightedType], arguments["undergrowth_types_with_weights"])),
                               scatter.UNDERGROWTH_DENSITY_RATIO, scatter.UNDERGROWTH_RADIUS_RATIO),)
    polygon: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in arguments["polygon"])
    if not scatter.encloses_area(polygon):
        raise AgentToolError("The scatter polygon must enclose an area")
    height_range: list[float] | None = cast(list[float] | None, arguments.get("height_range"))
    if height_range is not None and height_range[0] > height_range[1]:
        raise AgentToolError("height_range minimum must not exceed maximum")
    filters: scatter.Filters = scatter.Filters(
        max_slope=cast(float, arguments.get("slope_max", 0.)),
        height_min=None if height_range is None else height_range[0],
        height_max=None if height_range is None else height_range[1], codes=None, skip_occupied=False)
    document: MapDocument = context.document
    in_forest: bool = bool(arguments.get("in_forest", False))
    learned_trees_per_forest_hectare: float | None = None
    if in_forest:
        filters = replace(filters, codes=frozenset({forest_ground.INFANTRY_ONLY_CODE}))
        learned_trees_per_forest_hectare = read_learned_trees_per_forest_hectare(context, reference_map)
    revision: int = document.revision
    ground: scatter.Ground = scatter.Ground.of(document)
    if document.kind == "space":
        # Agent rim opt-in needs the physical extent; editor space ground stays playable-only.
        xmin, xmax, ymin, ymax = document.placement_bounds()
        ground = scatter.Ground((xmin, ymin, xmax, ymax))
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = document.playable_bounds()
    shape: scatter.ClippedPolygon = scatter.ClippedPolygon(scatter.PolygonShape(polygon), ground.extent)
    is_rim_scenery: bool = document.kind == "land" and bool(arguments.get("allow_outside_playable", False))
    if is_rim_scenery:
        xmin, ymin, xmax, ymax = ground.extent
        shape = scatter.ClippedPolygon(scatter.PolygonShape(polygon), (
            xmin + RIM_INSET_WORLD, ymin + RIM_INSET_WORLD, xmax - RIM_INSET_WORLD, ymax - RIM_INSET_WORLD))
    if bounds is not None and not arguments.get("allow_outside_playable", False):
        margin_world: float = cast(float, arguments.get("playable_margin_world", DEFAULT_PLAYABLE_MARGIN_WORLD))
        (xmin, ymin), (xmax, ymax) = bounds
        shape = scatter.ClippedPolygon(scatter.PolygonShape(polygon), (
            max(ground.extent[0], xmin - margin_world), max(ground.extent[1], ymin - margin_world),
            min(ground.extent[2], xmax + margin_world), min(ground.extent[3], ymax + margin_world)))
    area_world_squared: float = shape.area_world_squared
    # The documented contract: a polygon wholly outside the clip makes no edit and reports zero placed.
    if area_world_squared <= 0:
        return ScatterPreview(weakref.ref(document), revision, (), (), (), 0, 0)
    density: float = (reference_dressing.total_per_hectare() if reference_dressing is not None
                      else cast(float, arguments["density_per_hectare"]))
    if density == 0:
        return ScatterPreview(weakref.ref(document), revision, (), (), (), 0, 0)
    # forest_stand layers each took the full density, placing 5,012 objects where 0.575/ha asked for 1,281.
    base_density: float = calculate_preset_base_density(density, preset_layers) if preset is not None else density
    default_count: int
    default_radius: float
    default_count, default_radius = scatter.calculate_cluster_defaults(area_world_squared, base_density)
    if preset is not None:
        # About PRESET_CLUSTER_OBJECTS_PER_CENTRE objects per cluster across all layers, as the description states.
        default_count = max(1, math.ceil(area_world_squared * density / scatter.AREA_UNIT / PRESET_CLUSTER_OBJECTS_PER_CENTRE))
    default_count = min(default_count, scatter.MAX_FIELD_OBJECTS)
    has_cluster_arguments: bool = any(key in arguments for key in ("cluster_count", "cluster_radius_world", "cluster_falloff"))
    auto_cluster: bool = area_world_squared > scatter.AUTO_CLUSTER_AREA_HECTARES * scatter.AREA_UNIT
    needs_clusters: bool = len(layers) > 1 or preset is not None
    cluster_count: int = cast(int, arguments.get("cluster_count", default_count if auto_cluster or has_cluster_arguments or needs_clusters else 0))
    if cluster_count == 0 and needs_clusters:
        raise AgentToolError("Undergrowth and presets require clusters; omit cluster_count or use a positive count")
    if cluster_count:
        default_radius = math.sqrt(area_world_squared * scatter.CLUSTER_COVERAGE_RATIO / (math.pi * cluster_count))
    if preset is not None:
        default_radius = min(max(default_radius, PRESET_CLUSTER_RADIUS_RANGE_WORLD[0]), PRESET_CLUSTER_RADIUS_RANGE_WORLD[1])
    radius_world: float = cast(float, arguments.get("cluster_radius_world", default_radius))
    falloff: float = cast(float, arguments.get("cluster_falloff", scatter.DEFAULT_CLUSTER_FALLOFF))
    rng: np.random.Generator = seeded.rng_for(arguments["seed"], 0)
    positions: list[tuple[float, float]] = []
    headings: list[float] = []
    chosen: list[TemplateChoice] = []
    category_points: dict[str, list[tuple[float, float]]] = {}
    reaches_world: dict[str, float] = {}
    rim_clipped_count = 0
    overhanging_count = 0
    deck_clipped_count = 0
    water_clipped_count = 0
    decks: list[bridge_decks.BridgeDeck] = bridge_decks.find_recorded_decks(document) if document.kind == "land" else []
    water_level_world: float | None = reference.read_water_level_world(document) if document.kind == "land" else None
    # reference_dressing stood waterfall spray in Team 0's yard; it keeps off the recorded base plates and
    # district pavement for every type.
    dressing_free_plates: np.ndarray | None = (reference.protected_plate_mask(document) if reference_dressing is not None
                                               else None)
    total_target = 0
    total_existing = 0
    anchor_caps: dict[str, int] = count_anchor_caps(context, layers)
    remaining_anchor_caps: dict[str, int] = dict(anchor_caps)
    anchor_capped_count = 0
    placed_anchor_slopes_degrees: dict[str, list[float]] = {}
    slopes_degrees: np.ndarray = slope_rule.slope_plane(document.heights) if anchor_caps else np.empty((0, 0))
    area_slopes_degrees: np.ndarray = (read_area_values(slopes_degrees, shape) if anchor_caps
                                       else np.empty(0))
    acceptance_rng: np.random.Generator = seeded.rng_for(arguments["seed"], ANCHOR_ACCEPTANCE_STREAM)
    centres: np.ndarray = np.empty((0, POSITION_DIMENSIONS))
    spacing_world: float = cast(float, arguments["min_spacing"])
    all_names: set[int] = {scatter.name_crc(entry["type"]) for layer in layers for entry in layer.weighted}
    spacing: scatter.SpacingIndex = scatter.SpacingIndex(
        [placed.position[:POSITION_DIMENSIONS] for placed in document.objects if placed.type_crc in all_names], spacing_world)
    zones: _ScatterExclusionZones | None = cast(_ScatterExclusionZones | None, arguments.get("exclusion_zones"))
    # Exclusion zones filter eligible ground, so they use a separate index from the one for placed objects.
    exclusions: scatter.SpacingIndex | None = (
        scatter.SpacingIndex(zones["centres"], zones["radius_world"]) if zones is not None else None)

    def accept_ground(points: np.ndarray) -> np.ndarray:
        mask: np.ndarray = scatter.accept_mask(points, ground, filters)
        if exclusions is not None:
            # Test the coordinates that will be stored in the map's float32 object records.
            stored_points: np.ndarray = points.astype(np.float32)
            mask &= np.fromiter((not exclusions.near(float(x), float(y)) for x, y in stored_points),
                                dtype=bool, count=len(points))
        return mask

    try:
        if cluster_count:
            # Stands kept to forest ground draw their cluster centres there too, so no cluster falls on open ground.
            centres = scatter.sample_cluster_centres(rng, shape, cluster_count,
                                                     accept_ground if in_forest else None)
        for layer in layers:
            palette: Palette = Palette(tuple((entry["type"], entry["weight"]) for entry in layer.weighted))
            choices: dict[str, TemplateChoice] = {name.upper(): resolve_type(context, name) for name in palette.names}
            anchor: AnchorContext | None = layer.context
            slope_acceptance: np.ndarray | None = (None if anchor is None
                                                   else build_slope_acceptance(anchor, area_slopes_degrees))
            binding: feature_bound_props.FeatureBinding | None = None if anchor is None else anchor.binding
            area_feature_distances_world: np.ndarray = (np.empty(0) if binding is None else read_area_values(
                feature_distances_world[binding.feature], shape))
            distance_bin_acceptance: np.ndarray = (np.empty(0) if binding is None else
                                                   feature_bound_props.build_distance_acceptance(
                                                       binding, area_feature_distances_world))
            def accept(points: np.ndarray) -> np.ndarray:
                mask: np.ndarray = accept_ground(points)
                if dressing_free_plates is not None:
                    mask &= ~feature_bound_props.sample_plane_at_points(dressing_free_plates, points)
                # slope_acceptance is None exactly when anchor is; both are named for the type checker's narrowing.
                if anchor is None or slope_acceptance is None:
                    return mask
                point_acceptance: np.ndarray = measure_slope_acceptance(
                    anchor, slope_acceptance, sample_slopes_degrees(slopes_degrees, points))
                if binding is not None:
                    point_acceptance = point_acceptance * feature_bound_props.measure_distance_acceptance(
                        binding, distance_bin_acceptance, feature_bound_props.sample_plane_at_points(
                            feature_distances_world[binding.feature], points))
                return mask & (acceptance_rng.random(len(points)) < point_acceptance)
            layer_spacing: scatter.SpacingIndex = spacing
            centre_count_ratio: float = 1.0
            if anchor is not None:
                anchor_choice: TemplateChoice = choices[anchor.type_name]
                type_spacing_world: float = measure_type_spacing_world(document, anchor, anchor_choice, spacing_world)
                own_points_world: list[tuple[float, float]] = [
                    (placed.position[0], placed.position[1]) for placed in document.objects
                    if placed.type_crc == scatter.name_crc(anchor_choice.name)]
                layer_spacing = TypeSpacingIndex(spacing, own_points_world, type_spacing_world)
                centre_count_ratio = measure_centre_count_ratio(radius_world * layer.radius_ratio, type_spacing_world)
            layer_density: float = base_density * layer.density_ratio
            if reference_dressing is not None and anchor is not None and slope_acceptance is not None:
                area_distance_acceptance: np.ndarray = (
                    np.ones(area_slopes_degrees.size) if binding is None
                    else feature_bound_props.measure_distance_acceptance(binding, distance_bin_acceptance,
                                                                         area_feature_distances_world))
                layer_density /= measure_mean_acceptance_ratio(anchor, slope_acceptance, area_slopes_degrees,
                                                               area_distance_acceptance)
            if preset == "rock_outcrop" and layer.category == "anchors":
                layer_density = (cluster_count * MAX_OUTCROP_ANCHORS_PER_CLUSTER * scatter.AREA_UNIT / area_world_squared
                                 * layer.density_ratio)
            if cluster_count:
                layer_members: set[int] = {scatter.name_crc(name) for name in palette.names}
                layer_present: int = sum(bool(shape.contains(np.asarray([placed.position[:POSITION_DIMENSIONS]]))[0])
                    for placed in document.objects if placed.type_crc in layer_members)
                layer_centres: np.ndarray = _shift_centres_downhill(centres, radius_world, ground) if layer.downslope else centres
                if anchor is not None:
                    # on shared centres, mostly on flat ground, the first anchor type crowded the few on
                    # slopes and PROP_TATOOINE_ROCKFORM01 stood on 1.5 degrees against the reference's 23. Each learned
                    # type draws centres on its own slope context, and the later layers cluster round them too.
                    # a few clusters held only part of a ribbon's cattails; a bound type takes a centre per
                    # expected object, spread along its feature as the reference's stand.
                    expected_count: int = math.ceil(layer_density * area_world_squared / scatter.AREA_UNIT)
                    centre_count: int = math.ceil(cluster_count * layer.density_ratio * centre_count_ratio)
                    centre_count = centre_count if binding is None else max(centre_count, expected_count)
                    layer_centres = (sample_anchor_centres(rng, shape, centre_count, accept, centres) if binding is None
                                     else sample_bound_centres(rng, find_reach_vertices_world(
                                         feature_distances_world[binding.feature], shape, binding.reach_world),
                                         shape, centre_count, accept, centres))
                    centres = np.unique(np.concatenate((centres, layer_centres)), axis=0)
                # A bound type's cluster spreads no wider than its reach, where its points are accepted.
                layer_radius_world: float = (radius_world * layer.radius_ratio if binding is None
                                             else min(radius_world * layer.radius_ratio, binding.reach_world))
                sample: scatter.Sample = scatter.sample_and_claim_clustered_points(rng, shape, layer_density, layer_spacing, accept, layer_centres,
                    layer_radius_world, falloff, inner_radius_ratio=layer.inner_radius_ratio, present_count=layer_present,
                    max_per_centre=MAX_OUTCROP_ANCHORS_PER_CLUSTER if layer.category == "anchors" else None,
                    max_objects=MAX_AGENT_SCATTER_OBJECTS)
            else:
                sample = scatter.area_points(rng, shape, base_density, spacing_world, spacing, accept_ground,
                                             max_objects=MAX_AGENT_SCATTER_OBJECTS)
            total_target += sample.target
            total_existing += sample.existing
            for point, pick in zip(sample.points, sample.picks):
                choice: TemplateChoice = choices[palette.pick(float(pick[0])).upper()]
                xy: tuple[float, float] = tuple(float(value) for value in point)
                reach_world: float = measure_model_reach_world(context, choice.name, reaches_world)
                edge_distance_world: float = _measure_edge_distance_world(xy, ground.extent)
                if is_rim_scenery and edge_distance_world < RIM_INSET_WORLD + reach_world:
                    rim_clipped_count += 1
                    continue
                if any(bridge_decks.measure_deck_distance_world(deck, xy) <= reach_world for deck in decks):
                    deck_clipped_count += 1
                    continue
                if is_dry_land_tree(choice.name) and is_in_water(ground, water_level_world, xy):
                    water_clipped_count += 1
                    continue
                if not try_claim_anchor_cap(remaining_anchor_caps, choice.name.upper()):
                    anchor_capped_count += 1
                    continue
                if choice.name.upper() in anchor_caps:
                    placed_anchor_slopes_degrees.setdefault(choice.name.upper(), []).append(
                        float(sample_slopes_degrees(slopes_degrees, np.asarray([xy]))[0]))
                overhanging_count += edge_distance_world < reach_world
                positions.append(xy)
                presentation_degrees: float | None = read_front_profile(choice.name).preferred_heading_degrees
                scatter_heading_degrees: float = (presentation_degrees if presentation_degrees is not None
                                                   else float(pick[1]) * splines.FULL_TURN_DEGREES)
                headings.append(resolve_placement_heading(
                    document, context.provider, choice.name, xy,
                    explicit_heading=cast(float | None, arguments.get("heading")),
                    fallback_heading=scatter_heading_degrees))
                chosen.append(choice)
                category_points.setdefault(classify_dressing_category(choice.name), []).append(xy)
            if len(positions) > MAX_AGENT_SCATTER_OBJECTS:
                raise scatter.AreaTooLarge("The combined layers exceed the object budget; lower density or area")
    except (scatter.AreaTooLarge, ValueError) as error:
        raise AgentToolError(str(error)) from error
    clustering: tuple[CategoryClustering, ...] = tuple(CategoryClustering(category, len(points),
        reference.compute_clustering_ratio(np.asarray(points), area_world_squared)) for category, points in sorted(category_points.items()))
    density_warning: str | None = None
    if preset is not None:
        preset_type_names: set[str] = {entry["type"].upper() for layer in preset_layers for entry in layer.weighted}
        density_warning = _describe_excess_density(context, preset, preset_type_names, len(positions), reference_map)
    dressing_report: ReferenceDressingReport | None = None
    if reference_dressing is not None:
        dressing_report = describe_reference_dressing(reference_dressing, featureless_bound_types)
    return ScatterPreview(weakref.ref(document), revision, tuple(positions), tuple(headings), tuple(chosen),
                          total_target, total_existing, clustering, tuple(tuple(point) for point in centres), radius_world if cluster_count else 0.,
                          rim_clipped_count, overhanging_count, deck_clipped_count, area_world_squared / scatter.AREA_UNIT,
                          density_warning, water_clipped_count, learned_trees_per_forest_hectare, anchor_capped_count,
                          describe_anchor_placement(layers, anchor_caps, placed_anchor_slopes_degrees),
                          foreign_type_warning, dressing_report)


def find_forest_ground(document: MapDocument) -> np.ndarray:
    """The playable cells holding forest ground (close_forest_ground's InfantryOnly)."""
    if document.passability is None:
        return np.zeros(document.heights.shape, dtype=bool)
    return ((np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE)
            & reference.build_playable_mask(document))


def read_learned_trees_per_forest_hectare(context: AgentContext, reference_map: str | None = None) -> float:
    """The reference's trees per forest hectare; raises on a map without forest ground, where in_forest has nowhere
    to stand."""
    if not find_forest_ground(context.document).any():
        raise AgentToolError("This map holds no forest ground: call close_forest_ground first, or drop in_forest")
    if reference_map is not None:
        from .census import measure_forest_layer
        from .tools_relief import _open_named_reference

        if context.game is None:
            raise AgentToolError("reference_map reads a shipped map; configure the game first")
        _, document = _open_named_reference(context.game, reference_map)
        provider: TemplateProvider = headless.provider_for(document, reference.stock_context(context.game))
        forest: forest_ground.ForestProfile | None = measure_forest_layer(document, provider)
        return forest.trees_per_forest_hectare if forest is not None else 0.0
    targets: layer_profiles.LayerTargets = layer_profiles.read_layer_targets(context)[0]
    return layer_profiles.choose_forest_profile(targets).trees_per_forest_hectare


def measure_trees_per_forest_hectare(context: AgentContext) -> float:
    """Trees standing on playable forest ground per hectare of it; 0 without forest ground."""
    document: MapDocument = context.document
    forest: np.ndarray = find_forest_ground(document)
    forest_cells: int = int(np.count_nonzero(forest))
    if not forest_cells:
        return 0.0
    rows_count, cols_count = forest.shape
    tree_count: int = 0
    for placed in document.objects:
        if classify_dressing_category(context.provider.type_name(placed)) != "trees":
            continue
        row: int = round(placed.position[1] / shaping.CELL)
        col: int = round(placed.position[0] / shaping.CELL)
        is_on_grid: bool = 0 <= row < rows_count and 0 <= col < cols_count
        if is_on_grid and forest[row, col]:
            tree_count += 1
    return tree_count / (forest_cells * forest_ground.CELL_HECTARES)


def describe_forest_density(context: AgentContext, learned_per_hectare: float) -> tuple[dict[str, float], str | None]:
    """The stand's trees per forest hectare beside the learned one, with a warning under MIN_FOREST_TREE_DENSITY_RATIO of it."""
    measured_per_hectare: float = measure_trees_per_forest_hectare(context)
    warning: str | None = None
    if measured_per_hectare < learned_per_hectare * MIN_FOREST_TREE_DENSITY_RATIO:
        warning = (f"Forest ground holds {measured_per_hectare:.2f} trees per hectare, under "
                   f"{MIN_FOREST_TREE_DENSITY_RATIO:g} of the reference's {learned_per_hectare:.2f}: scatter another "
                   "forest_stand with in_forest")
    return {"trees_per_forest_hectare": round(measured_per_hectare, DENSITY_ROUND_DIGITS),
            "learned_trees_per_forest_hectare": round(learned_per_hectare, DENSITY_ROUND_DIGITS)}, warning


def measure_model_reach_world(context: AgentContext, type_name: str, reach_cache_world: dict[str, float]) -> float:
    """How far a model reaches from its pivot at any heading; 0 when the game or its model is unavailable.
    Memoises each measured type into ``reach_cache_world``."""
    if type_name in reach_cache_world:
        return reach_cache_world[type_name]
    reach_world = 0.0
    if context.game is not None:
        try:
            extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(
                context.game.data, context.game.catalogue, type_name)
            reach_world = (math.hypot(extent.centre_x_world, extent.centre_y_world)
                           + math.hypot(extent.size_x_world, extent.size_y_world) * district.HALF_RATIO)
        except ValueError:
            # A type without a measurable model (markers, proxies) is placed by its pivot alone.
            reach_world = 0.0
    reach_cache_world[type_name] = reach_world
    return reach_world


def _measure_edge_distance_world(position: tuple[float, float], extent: tuple[float, float, float, float]) -> float:
    xmin, ymin, xmax, ymax = extent
    return min(position[0] - xmin, position[1] - ymin, xmax - position[0], ymax - position[1])


def commit_scatter(context: AgentContext, preview: object) -> ToolResult:
    if not isinstance(preview, ScatterPreview):
        raise AgentToolError("The job returned no scatter preview")
    document: MapDocument = context.document
    if preview.document() is not document or preview.revision != document.revision:
        raise AgentToolError("The map changed while this ran; try again")
    ids: list[int] = []
    if preview.positions:
        if not document.script_running:
            try:
                with document.agent_step("Agent: Scatter objects"):
                    result: ToolResult = commit_scatter(context, preview)
                    if context.check_cancelled is not None:
                        context.check_cancelled()
            except AgentNotificationFailed as error:
                return replace(result, warning=" ".join(filter(None, (result.warning, str(error)))))
            return result
        refuse_past_outside_budget(document, preview.positions)
        ids = document.place_objects(context.provider, preview.choices[0], preview.positions,
                                     headings=preview.headings, choices=preview.choices)
    forest_density: dict[str, float] = {}
    forest_warning: str | None = None
    if preview.learned_trees_per_forest_hectare is not None:
        forest_density, forest_warning = describe_forest_density(context, preview.learned_trees_per_forest_hectare)
    return ToolResult(f"Scattered {len(ids)} objects", {"ids": list(ids), "count": len(ids), "changed": bool(ids),
                                                     "target": preview.target, "existing": preview.existing,
                                                     "clustering": [asdict(item) for item in preview.clustering],
                                                     "cluster_centres": list(preview.centres),
                                                     "cluster_radius_world": preview.cluster_radius_world,
                                                     "rim_clipped_count": preview.rim_clipped_count,
                                                     "overhanging_count": preview.overhanging_count,
                                                     "deck_clipped_count": preview.deck_clipped_count,
                                                     "water_clipped_count": preview.water_clipped_count,
                                                     "placed_per_hectare": len(ids) / preview.area_hectares if preview.area_hectares else 0.0,
                                                     "anchor_capped_count": preview.anchor_capped_count,
                                                     "anchors": list(preview.anchor_reports),
                                                     **({} if preview.reference_dressing is None
                                                        else {"reference_dressing": preview.reference_dressing}),
                                                     **forest_density},
                      warning="; ".join(filter(None, (preview.density_warning, forest_warning,
                                                      preview.foreign_type_warning))) or None)


def scatter_objects(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return commit_scatter(context, compute_scatter(context, arguments))


def place_along_spline(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    choice: TemplateChoice = resolve_type(context, cast(str, arguments["type"]))
    points: list[tuple[float, float]] = [tuple(point) for point in arguments["points"]]
    raw: list[tuple[float, float, float]] = splines.spline_positions(
        points, arguments["spacing"], heading_mode="tangent" if arguments.get("align", True) else "fixed",
        lateral_offset=cast(float, arguments.get("offset", 0.)))
    if not raw:
        raise AgentToolError("A spline needs at least two distinct points")
    raw = [(x, y, resolve_placement_heading(
        context.document, context.provider, choice.name, (x, y),
        explicit_heading=cast(float | None, arguments.get("heading")), fallback_heading=heading,
        target_bearing_degrees=heading + RENDER_ROTATION_DEGREES if arguments.get("align", True) else None))
        for x, y, heading in raw]
    xmin, xmax, ymin, ymax = context.document.placement_bounds()
    plan: splines.SplinePlan = splines.plan_positions(raw, [choice] * len(raw), extent=(xmin, ymin, xmax, ymax))
    ids: list[int] = context.document.place_objects(context.provider, choice, plan.positions, headings=plan.headings)
    return ToolResult(f"Placed {len(ids)} objects along spline", {"ids": list(ids), "off_map": plan.dropped})


def place_prefab(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    name: str = cast(str, arguments["name"])
    library: prefabs.Library
    notes: tuple[str, ...]
    library, notes = prefabs.load()
    prefab: prefabs.Prefab | None = next((item for item in (*library.prefabs, *prefabs.STARTERS)
                                         if item.name.casefold() == name.casefold()), None)
    if prefab is None:
        raise AgentToolError(f"Unknown prefab {name!r}")
    if prefab.kind != context.document.kind:
        raise AgentToolError(f"This prefab requires a {prefab.kind} map")
    choices: dict[str, TemplateChoice] = {name: resolve_type(context, name) for name in prefab.types}
    position: list[float] = cast(list[float], arguments["position"])
    xy: np.ndarray
    headings: np.ndarray
    xy, headings = prefabs.layout(prefab, position, cast(float, arguments["heading"]))
    z_world: float = position[POSITION_DIMENSIONS] if len(position) == MAX_POSITION_DIMENSIONS else 0.
    placements: tuple[PrefabPlacement, ...] = tuple(
        PrefabPlacement(choices[item.type_name], float(point[0]), float(point[1]),
                       item.z + (z_world if prefab.kind == "space" else 0.),
                       (*item.rotation[:POSITION_DIMENSIONS], float(heading)), item.team_entry,
                       Carried(item.fields, item.marker_hint, item.starting_object))
        for item, point, heading in zip(prefab.objects, xy, headings))
    result: PrefabResult = context.document.place_prefab(context.provider, placements)
    return ToolResult(f"Placed prefab {name}: {len(result.ids)} objects", {
        "ids": list(result.ids), "off_map": result.off_map, "dropped": result.dropped, "warnings": list(notes)})


def group_objects(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    ids: tuple[int, ...] = _membership_ids(context, arguments)
    name: str = cast(str, arguments["name"]).strip()
    if not name:
        raise AgentToolError("A group needs a name")
    if len(ids) < object_layers.MIN_GROUP_MEMBERS:
        raise AgentToolError("Select at least 2 objects")
    if object_layers.unreadable(context.document.sidecar, "groups"):
        raise AgentToolError(object_layers.GROUPS_UNREADABLE)
    before: Sidecar = context.document.sidecar
    if any(group.name.casefold() == name.casefold() for group in before.groups):
        raise AgentToolError(f"A group named {name} exists")
    grouped: Sidecar = object_layers.with_group(before, ids, name)
    moved: list[int] = [oid for oid in ids if object_layers.layer_name_of(before, oid)
                        != object_layers.layer_name_of(grouped, oid)]
    changed: bool = context.document.set_sidecar(grouped, label="Group")
    return ToolResult(f"Grouped {len(ids)} objects as {name}",
                      {"changed": changed, "ids": list(ids), "moved_ids": moved})


def _membership_ids(context: AgentContext, arguments: dict[str, object]) -> tuple[int, ...]:
    ids: tuple[int, ...] = tuple(cast(list[int], arguments["ids"]))
    if len(set(ids)) != len(ids):
        raise AgentToolError("An object is listed twice")
    valid: tuple[int, ...]
    shared: int
    valid, shared = object_layers.unique_ids(context.document.objects, ids)
    if shared:
        raise AgentToolError("Every membership ID must name exactly one map object")
    return valid


def set_object_layer(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    ids: tuple[int, ...] = _membership_ids(context, arguments)
    name: str = cast(str, arguments["layer"]).strip()
    if not name:
        raise AgentToolError("A layer needs a name")
    sidecar: Sidecar = context.document.sidecar
    if object_layers.unreadable(sidecar, "layers"):
        raise AgentToolError(object_layers.LAYERS_UNREADABLE)
    existing: str | None = next((layer.name for layer in sidecar.layers if layer.name.casefold() == name.casefold()), None)
    if existing is None:
        categories = object_layers.category_names(name)
        if categories:
            if any(context.document.category_of_type(context.document.object(oid).type_crc) not in categories
                   for oid in ids):
                raise AgentToolError("Category membership follows object types. Use a user layer to assign individual objects.")
            return ToolResult(f"{len(ids)} objects already match {name}",
                              {"changed": False, "ids": list(ids), "moved_ids": []})
        colour = object_layers.user_layer_colour(len(sidecar.layers))
        sidecar = replace(sidecar, layers=(*sidecar.layers, object_layers.UserLayer(name, colour=colour)))
    target: str = existing or name
    assigned: tuple[int, ...] = object_layers.assignment_ids(sidecar, ids)
    moved: list[int] = [oid for oid in assigned if object_layers.layer_name_of(sidecar, oid) != target]
    changed: bool = context.document.set_sidecar(object_layers.with_assignment(sidecar, ids, target),
                                                 label="Assign to layer")
    return ToolResult(f"Assigned {len(assigned)} objects to {target}",
                      {"changed": changed, "ids": list(assigned), "moved_ids": moved})


def set_object_layer_state(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    sidecar = context.document.sidecar
    if object_layers.unreadable(sidecar, "layers"):
        raise AgentToolError(object_layers.LAYERS_UNREADABLE)
    name = cast(str, arguments["layer"]).strip()
    flags = {flag: cast(bool, arguments[flag]) for flag in ("hidden", "locked") if flag in arguments}
    if not flags:
        raise AgentToolError("Supply hidden, locked, or both")
    user_layer = next((layer for layer in sidecar.layers if layer.name.casefold() == name.casefold()), None)
    if user_layer is not None:
        layers = tuple(replace(layer, **flags) if layer is user_layer else layer for layer in sidecar.layers)
        sidecar = replace(sidecar, layers=layers)
        names = (user_layer.name,)
    else:
        names = object_layers.category_names(name)
        if not names:
            raise AgentToolError(f"No layer named {name}")
        sidecar = object_layers.with_category_state(sidecar, names, **flags)
    changed = context.document.set_sidecar(sidecar, label="Set layer visibility and lock")
    return ToolResult(f"Set layer state for {name}", {"changed": changed, "layers": list(names)})


def register_object_tools() -> None:
    ids: dict[str, object] = {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 0}}
    weighted_types: dict[str, object] = {"type": "array", "minItems": 1, "items": {
        "type": "object", "additionalProperties": False, "required": ["type", "weight"], "properties": {
        "type": {"type": "string"}, "weight": {"type": "integer", "minimum": WEIGHT_MIN, "maximum": WEIGHT_MAX}}}}
    specs: tuple[tuple[str, str, dict[str, object], list[str], object], ...] = (
        ("place_objects", "Place objects", {"type": {"type": "string"}, "positions": {"type": "array", "minItems": 1, "items": POSITION},
         "heading": {"type": "number", "description": "Explicit stored heading in degrees; omitted auto-faces structures using model fronts and site access."}, "drop_to_terrain": {"type": "boolean"}}, ["type", "positions"], place_objects),
        ("scatter_objects", "Scatter objects", {"types_with_weights": weighted_types,
         "heading": {"type": "number", "description": "Explicit stored heading; omitted auto-faces structures and keeps natural props random."},
         "undergrowth_types_with_weights": weighted_types,
         "preset": {"type": "string", "enum": [*DRESSING_PRESETS, REFERENCE_DRESSING_PRESET]},
         "cluster_count": {"type": "integer", "minimum": 0, "maximum": scatter.MAX_FIELD_OBJECTS},
         "cluster_radius_world": POSITIVE_WORLD, "cluster_falloff": {"type": "number", "minimum": 0},
         "playable_margin_world": {"type": "number", "minimum": 0},
         "allow_outside_playable": {"type": "boolean"},
         "reference_map": {"type": "string", "description": "Shipped map path or filename to learn the preset from."},
         "polygon": {"type": "array", "minItems": MIN_POLYGON_CORNERS, "items": POINT},
         "density_per_hectare": {"type": "number", "minimum": 0}, "min_spacing": {"type": "number", "minimum": 0},
         "slope_max": {"type": "number", "minimum": 0}, "height_range": POINT, "seed": {"type": "integer"},
         "in_forest": {"type": "boolean"},
         "exclusion_zones": {"type": "object", "additionalProperties": False,
                             "properties": {
                                 "centres": {"type": "array", "items": POINT}, "radius_world": POSITIVE_WORLD,
                             },
                             "required": ["centres", "radius_world"]}},
         ["polygon", "min_spacing", "seed"], scatter_objects),
        ("place_along_spline", "Place along spline", {"type": {"type": "string"},
         "points": {"type": "array", "minItems": POSITION_DIMENSIONS, "items": POINT}, "spacing": POSITIVE_WORLD,
         "heading": {"type": "number", "description": "Explicit stored heading; omitted auto-faces structures along the route when align is true."},
         "align": {"type": "boolean"}, "offset": {"type": "number"}}, ["type", "points", "spacing"], place_along_spline),
        ("place_prefab", "Place prefab", {"name": {"type": "string"}, "position": POSITION, "heading": {"type": "number"}},
         ["name", "position", "heading"], place_prefab),
        ("group_objects", "Group objects", {"ids": ids, "name": {"type": "string"}}, ["ids", "name"], group_objects),
        ("set_object_layer", "Set object layer", {"ids": ids, "layer": {"type": "string"}}, ["ids", "layer"], set_object_layer),
        ("set_object_layer_state", "Set object layer state", {
            "layer": {"type": "string"}, "hidden": {"type": "boolean"}, "locked": {"type": "boolean"},
        }, ["layer"], set_object_layer_state),
    )
    for name, title, properties, required, run in specs:
        description: str = f"{title} with editor rules; positions, spacing and offsets are world units, headings are degrees."
        if name in ("place_objects", "scatter_objects", "place_along_spline"):
            description += " Omitted heading auto-faces structures using their model fronts and site access; natural props retain their existing heading rules."
        if name == "scatter_objects":
            description += f" Supply weighted types or a preset from the map planet reference profile: forest_stand (trees), rock_outcrop (rocks; temperate planets without reference rocks use the stock PROP_TEMPROCK clusters), desert_scrub (bushes with a few rocks) or forest_floor (ground cover with a few fallen logs). Presets default to small clusters of about {PRESET_CLUSTER_OBJECTS_PER_CENTRE:g} objects at radius {PRESET_CLUSTER_RADIUS_RANGE_WORLD[0]:g}-{PRESET_CLUSTER_RADIUS_RANGE_WORLD[1]:g} world units. A preset's density_per_hectare is the total across all its layers (canopy, rim, ground cover, accents), so the reference category's count_per_hectare reproduces the reference count; placed_per_hectare reports what landed, and a warning flags a map holding more than {MAX_PRESET_REFERENCE_DENSITY_RATIO:g} times the planet reference's per-hectare count of the preset's types. Polygons above {scatter.AUTO_CLUSTER_AREA_HECTARES:g} hectares cluster automatically; cluster_count=0 retains even placement. cluster_radius_world bounds each cluster; density decays as (1-r/radius)**cluster_falloff. Undergrowth uses {scatter.UNDERGROWTH_DENSITY_RATIO:g} times the density within {scatter.UNDERGROWTH_RADIUS_RATIO:g} cluster radii. Default clip is playable bounds with playable_margin_world=0; allow_outside_playable enables rim scenery on land from {RIM_INSET_WORLD:g} world units inside the terrain edge plus each model's own reach (rim_clipped_count reports dropped props; overhanging_count counts placed props whose model crosses the terrain edge), and is refused when its props outside the playable bounds pass what the check_map C1 budget has left (frame_map's outside_bounds_budget). Reports Clark-Evans clustering per category."
            description += f" rock_outcrop learns each anchor type from the planet's shipped skirmish map: its anchors stand on slopes as that map's do (accepted by {ANCHOR_SLOPE_BIN_COUNT} slope bins of the reference's), and the map holds at most {MAX_ANCHOR_REFERENCE_COUNT_RATIO:g} times that map's count per hectare of each; anchor_capped_count and anchors (per type: cap_count, placed_count, reference and placed median slope) report it."
            description += f" Preset {REFERENCE_DRESSING_PRESET} takes no density_per_hectare (every other call needs one): it places each prop type (not trees, not landmarks) that the planet's shipped skirmish map nearest in size holds at least {MIN_REFERENCE_PROP_COUNT} of inside its playable bounds, at that map's count per playable hectare and accepted by its {ANCHOR_SLOPE_BIN_COUNT} slope bins there; types the reference lacks are never placed. It reports reference_dressing (source map and gameplay_objects_not_placed: the reference's wildlife and native spawn houses by type, for place_objects), and anchors per type. A fixed preset warns when more than {MAX_PRESET_FOREIGN_TYPE_SHARE_RATIO:.0%} of its types are absent from that map."
            description += f" Places up to {MAX_AGENT_SCATTER_OBJECTS:,} objects across all layers in one undo step; full-map forest stands at shipped density are supported."
            description += f" in_forest keeps every object and cluster centre on forest ground (close_forest_ground's InfantryOnly cells; it refuses a map without any), where density_per_hectare counts over the forest part of the polygon only; it reports trees_per_forest_hectare beside the reference's and warns under {MIN_FOREST_TREE_DENSITY_RATIO:g} of it."
        if name == "place_objects":
            description += f" Warns when a new non-marker footprint overlaps more than {MAX_OVERLAP_SMALLER_FOOTPRINT_SHARE_RATIO:.0%} of the smaller footprint; returns up to {MAX_REPORTED_OVERLAP_PAIRS} pairs with ids, types, positions and extra separation in world units. Layout markers, build pads, base shield volumes and known scenery assemblies (modular architecture, natural clusters, stacked cargo) are excluded."
        if name == "group_objects":
            description = ("Group the objects in their majority user layer, counting objects without a user layer "
                           "together. Ties follow user layer order. Returns the ids whose memberships moved.")
        if name == "set_object_layer":
            description = ("Assign objects and their whole groups to a user layer. Returns the ids whose memberships "
                           "moved. When given an automatic category, check membership without changing it. "
                           "Props matches all prop categories and Gameplay markers matches Markers.")
        if name == "set_object_layer_state":
            description = ("Set hidden and/or locked on a user layer or automatic category. Categories: "
                           f"{', '.join(object_layers.AUTOMATIC)}. Props applies to all prop categories "
                           "and Gameplay markers applies to Markers.")
        register(ToolSpec(name, title, description,
                          {"type": "object", "additionalProperties": False, "properties": properties, "required": required},
                          True, run, compute_scatter if name == "scatter_objects" else None,
                          commit_scatter if name == "scatter_objects" else None,
                          # Cold presets read other maps before commit_scatter opens the undo step.
                          transaction="own" if name == "scatter_objects" else "agent_step",
                          prepare=_prepare_scatter if name == "scatter_objects" else None))
