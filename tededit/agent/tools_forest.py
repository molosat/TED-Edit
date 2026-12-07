"""close_forest_ground (layer 6, Dressing): closes the learned share of woods beyond the road shoulder to vehicles
with InfantryOnly, keeping roads, base yards, drop rings, markers, trail ends and base approaches open, grows woods
wedges between a base's road exits as the reference's woods separate its approaches, and reports forest_gate. It
reads the places from the document, the learned ForestProfile from the census and the separator widths from the
reference's approach rings; the masks are forest_ground's. It places no trees (scatter_objects in_forest does). On a
map that already holds forest it plans the woods again with the existing forest ranked first: what new places need
reopens, the share re-closes elsewhere, and it refuses when a base would still lose approaches.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import TypedDict
from weakref import WeakKeyDictionary

import numpy as np

from tededit import balance, fields, gameplay, headless, shaping, slope_rule
from tededit.agent.authoring import forest_ground, landmarks, relief_generator, relief_raster, route_profile, sites
from tededit.document import MapDocument
from tededit.agent.authoring.forest_ground import ForestProfile, KeepOpenDisc
from tededit.templates import TemplateProvider
from tededit.agent.authoring.landmarks import Family

from . import base_backing, bridge_decks, census, layer_profiles, playability, reference, regularity, tools_layout
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import ToolResult
from .tools_objects import POSITION_DIMENSIONS, classify_dressing_category, find_forest_ground
from .tools_paint import ROUTE_CORE_SLOT_KEY
from .tools_sites import GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD
from .tools_sites_pockets import build_approach_crossable, read_base_exits, read_reference_approach_range
from .tools_terrain import open_planet_reference, require_land

CLOSE_FOREST_TITLE = "Close forest ground"
# A reinforcement point keeps its drop ring plus two cells: the blocker guard refuses any edit crowding the ring.
DROP_RING_MARGIN_WORLD = 40.0
# The Team_00 base's vehicle region is the map's main vehicle ground; every marker must attach to it.
HOME_TEAM = 0
ROUND_DIGITS = 3
HECTARE_ROUND_DIGITS = 1
FOREST_GATE_REMEDY = ("undo and rerun close_forest_ground with another seed, or move the marker to road-side "
                      "ground")
# Shipped Endor (2026-11-16, playability's ring sampler on the stock map): approaches 481-1,163 wide (median 652),
# split by woods arcs 160, 180, 281 and 582 wide on ground the slope rule reads Clear; each base's widest blocked
# arc (622, 1,544) backs it. A map whose reference cannot be opened (no game data) separates with these.
ENDOR_SEPARATOR_WIDTHS_WORLD: tuple[float, ...] = (160.0, 180.0, 281.0, 582.0)
ENDOR_MIN_OPENING_WIDTH_WORLD = playability.SHIPPED_NARROWEST_OPENING_WIDTH_WORLD
ENDOR_MEDIAN_OPENING_WIDTH_WORLD = 652.0
ENDOR_SEPARATORS_SOURCE = "shipped Endor calibration (no planet reference)"
# A blocked arc of the reference's ring separates by passability (woods), not relief, when at least this share of
# its samples stand on slope-rule Clear ground (Endor 1.0 on every arc, Tatooine's rock 0.05-0.5).
SEPARATOR_MIN_CLEAR_SHARE_RATIO = 0.5
# The base yard forest keeps open ends where the reference's trees begin: the inner edge of the first ring round its
# base markers (all bases pooled) holding at least this share of the map's trees per playable hectare. Shipped Endor
# (2026-11-18): rings 150-200 0.09, 200-250 0.07, 250-300 0.29 trees per hectare against 0.25, so a 250 yard where
# relief's fixed BASE_YARD_RADIUS_WORLD kept 400 bare.
YARD_TREE_DENSITY_RATIO = 0.5
YARD_RING_WIDTH_WORLD = 50.0
# Trees first reaching the threshold beyond the approach ring are woods past the base, not its yard edge; such a
# reference (or one without trees or bases) keeps relief's yard.
YARD_SEARCH_MAX_WORLD = playability.BASE_APPROACH_RADIUS_WORLD
# Learned profiles are read before the undo step opens (the reference's base approaches open a map document).
_PREPARED_FOREST: WeakKeyDictionary[MapDocument, LearnedForest] = WeakKeyDictionary()
# Reference separators by (game data id, planet, map side); shipped maps never change within a session.
_SEPARATOR_CACHE: dict[tuple[int, str, str, float], LearnedSeparators] = {}
# Reference yard radii, keyed like _SEPARATOR_CACHE.
_YARD_CACHE: dict[tuple[int, str, str, float], float] = {}


@dataclass(frozen=True)
class LearnedSeparators:
    """How the reference's woods split its base approaches, read on playability's approach ring."""
    separator_widths_world: tuple[float, ...]    # passability-class blocked arcs, each base's widest (backing) out
    min_opening_width_world: float
    median_opening_width_world: float
    source: str


ENDOR_SEPARATORS = LearnedSeparators(ENDOR_SEPARATOR_WIDTHS_WORLD, ENDOR_MIN_OPENING_WIDTH_WORLD,
                                     ENDOR_MEDIAN_OPENING_WIDTH_WORLD, ENDOR_SEPARATORS_SOURCE)


@dataclass(frozen=True)
class LearnedForest:
    profile: ForestProfile
    source: str
    approach_count_range: tuple[int, int]
    separators: LearnedSeparators
    yard_radius_world: float                     # read_reference_yard_radius_world


@dataclass(frozen=True)
class WedgeRule:
    """How grow_separator_wedges splits one base's approaches."""
    separators: LearnedSeparators
    # The reference's fewest approaches per base: a base already that open gets no wedge, so woods never push it
    # past the range relief (shape_reference_relief's separator heaps) aims for.
    target_count: int
    radii_world: tuple[float, float]             # a wedge runs from the yard's edge out past the approach ring


@dataclass(frozen=True)
class ForestPlaces:
    """What forest never closes, read from the document."""
    keep_open: np.ndarray
    clearings: list[tuple[str, np.ndarray]]       # marker discs, by marker name, that need a vehicle way home
    home_world: tuple[float, float] | None        # the Team_00 base marker or the supplied home
    trail_web: np.ndarray
    shoulder_world: np.ndarray                    # the road shoulder drawn at each cell (build_shoulder_field)
    wedge_barred: np.ndarray                      # roads with the learned p10 shoulder, and every disc


def read_learned_forest(context: AgentContext, arguments: CloseForestGroundArguments) -> LearnedForest:
    """The planet reference's forest profile, else the family (or cohort) pool's; see read_layer_targets."""
    targets: layer_profiles.LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(context, arguments.get("family"),
                                                        arguments.get("reference_map"))
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    return LearnedForest(layer_profiles.choose_forest_profile(targets), source,
                         read_reference_approach_range(context, planet), read_reference_separators(context, planet),
                         read_reference_yard_radius_world(context, planet))


def read_reference_yard_radius_world(context: AgentContext, planet: str) -> float:
    """The planet's shipped skirmish map's yard (measure_yard_radius_world), cached per game, planet and map size;
    relief's BASE_YARD_RADIUS_WORLD when no reference opens or it measures none."""
    if context.game is None or not planet:
        return relief_generator.BASE_YARD_RADIUS_WORLD
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key in _YARD_CACHE:
        return _YARD_CACHE[key]
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, role, side_world=side_world)
    if found is None:
        return relief_generator.BASE_YARD_RADIUS_WORLD
    document: MapDocument = found[1]
    provider: TemplateProvider = headless.provider_for(document, reference.stock_context(context.game))
    measured_world: float | None = measure_yard_radius_world(document, provider)
    _YARD_CACHE[key] = relief_generator.BASE_YARD_RADIUS_WORLD if measured_world is None else measured_world
    return _YARD_CACHE[key]


def measure_yard_radius_world(document: MapDocument, provider: TemplateProvider) -> float | None:
    """The inner edge of the first YARD_RING_WIDTH_WORLD ring round the Team base markers (pooled) whose trees per
    hectare reach YARD_TREE_DENSITY_RATIO of the map's trees per playable hectare; None without trees or base markers,
    or when no ring inside YARD_SEARCH_MAX_WORLD reaches it."""
    markers: tuple[base_backing.TeamMarker, ...] = base_backing.read_team_markers(document, provider)
    tree_positions_world: np.ndarray = np.asarray(
        [placed.position[:2] for placed in document.objects
         if classify_dressing_category(provider.type_name(placed)) == "trees"], dtype=float).reshape(-1, 2)
    playable: np.ndarray = reference.build_playable_mask(document)
    tree_cols: np.ndarray = np.clip(np.rint(tree_positions_world[:, 0] / shaping.CELL).astype(int), 0,
                                    playable.shape[1] - 1)
    tree_rows: np.ndarray = np.clip(np.rint(tree_positions_world[:, 1] / shaping.CELL).astype(int), 0,
                                    playable.shape[0] - 1)
    playable_trees: int = int(np.count_nonzero(playable[tree_rows, tree_cols]))
    if not markers or not playable_trees:
        return None
    map_per_hectare: float = playable_trees / (np.count_nonzero(playable) * forest_ground.CELL_HECTARES)
    distances_world: np.ndarray = np.concatenate([
        np.hypot(*(tree_positions_world - marker.position_world).T) for marker in markers])
    for inner_world in np.arange(0.0, YARD_SEARCH_MAX_WORLD, YARD_RING_WIDTH_WORLD):
        outer_world: float = inner_world + YARD_RING_WIDTH_WORLD
        ring_trees: int = int(np.count_nonzero((distances_world >= inner_world) & (distances_world < outer_world)))
        ring_hectares: float = (len(markers) * math.pi * (outer_world ** 2 - inner_world ** 2)
                                / route_profile.HECTARE_SQUARE_WORLD)
        if ring_trees / ring_hectares >= YARD_TREE_DENSITY_RATIO * map_per_hectare:
            return float(inner_world)
    return None


def read_reference_separators(context: AgentContext, planet: str) -> LearnedSeparators:
    """The planet's shipped skirmish map's separators (measure_ring_separators), cached per game, planet and map
    size; the Endor calibration when no reference opens or its ring has no opening."""
    if context.game is None or not planet:
        return ENDOR_SEPARATORS
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[int, str, str, float] = (id(context.game.data), role, planet.casefold(), side_world)
    if key in _SEPARATOR_CACHE:
        return _SEPARATOR_CACHE[key]
    found: tuple[str, MapDocument] | None = open_planet_reference(
        context.game, planet, role, side_world=side_world)
    if found is None:
        return ENDOR_SEPARATORS
    path, document = found
    provider: TemplateProvider = headless.provider_for(document, reference.stock_context(context.game))
    _SEPARATOR_CACHE[key] = measure_ring_separators(document, provider, path) or ENDOR_SEPARATORS
    return _SEPARATOR_CACHE[key]


def measure_ring_separators(document: MapDocument, provider: TemplateProvider,
                            source: str) -> LearnedSeparators | None:
    """On each base's approach ring (playability's sampler): the widths of its vehicle openings and of the blocked
    arcs between them that stand on slope-rule Clear ground (woods, not relief), each base's widest blocked arc left
    out because it backs the base. None when no base has an opening."""
    crossable: np.ndarray = build_approach_crossable(document, provider)
    passability: np.ndarray = np.asarray(document.passability)
    rule_clear: np.ndarray = (slope_rule.reset_slope_codes(np.ones_like(passability), document.heights)
                              == slope_rule.CLEAR)
    openings_world: list[float] = []
    separators_world: list[float] = []
    for marker in base_backing.read_team_markers(document, provider):
        ring: np.ndarray = playability.sample_base_approach_ring(crossable, marker.position_world)
        sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / ring.size
        openings_world.extend(length * sample_world for _, length in playability.list_ring_runs(ring)
                              if length * sample_world >= playability.APPROACH_MIN_WIDTH_WORLD)
        blocked: list[tuple[int, int]] = sorted(playability.list_ring_runs(~ring), key=lambda run: run[1])
        for start, length in blocked[:-1]:
            samples: list[int] = [(start + step) % ring.size for step in range(length)]
            arc: np.ndarray = build_opening_arc(rule_clear.shape, marker.position_world, samples, ring.size)
            is_woods: bool = arc.any() and np.mean(rule_clear[arc]) >= SEPARATOR_MIN_CLEAR_SHARE_RATIO
            if is_woods:
                separators_world.append(length * sample_world)
    if not openings_world:
        return None
    return LearnedSeparators(tuple(sorted(separators_world)), min(openings_world), float(np.median(openings_world)),
                             source)


def _prepare_close_forest_ground(context: AgentContext, arguments: CloseForestGroundArguments) -> None:
    if context.document.kind == "land":
        _PREPARED_FOREST[context.document] = read_learned_forest(context, arguments)


def build_marker_discs(document: MapDocument, provider: TemplateProvider,
                       yard_radius_world: float) -> list[KeepOpenDisc]:
    """A base yard round each Team base marker, a drop ring plus margin round each reinforcement point and the
    gameplay keep-clear radius round every other marker."""
    discs: list[KeepOpenDisc] = []
    for row in gameplay.marker_report(document, provider).rows:
        radius_world: float = GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD
        if row.kind is gameplay.Kind.START and row.team is not None:
            radius_world = yard_radius_world
        elif row.kind is gameplay.Kind.REINFORCEMENT:
            radius_world = sites.TEAM_DROP_RADIUS_WORLD + DROP_RING_MARGIN_WORLD
        discs.append(KeepOpenDisc(row.name, (float(row.position[0]), float(row.position[1])), radius_world))
    return discs


def build_dead_end_discs(trail_web: np.ndarray) -> list[KeepOpenDisc]:
    """A clearing at every trail end, as far as the purpose census reads a place served."""
    centre: np.ndarray = route_profile.prune_spurs(regularity.thin_road_mask(trail_web))
    return [KeepOpenDisc(f"trail end {index}", (col * shaping.CELL, row * shaping.CELL),
                         route_profile.PLACE_REACH_WORLD)
            for index, (row, col) in enumerate(route_profile.list_dead_end_cells(centre))]


def read_forest_places(context: AgentContext, profile: ForestProfile, generator: np.random.Generator,
                       yard_radius_world: float = relief_generator.BASE_YARD_RADIUS_WORLD, *,
                       fallback_home_world: tuple[float, float] | None = None) -> ForestPlaces:
    """The places forest keeps open; close_forest_ground passes its learned yard, while layout and woodland callers,
    which never read the reference map, keep relief's yard."""
    document: MapDocument = context.document
    trail_web: np.ndarray = reference.find_trail_network(document)
    shoulder_world: np.ndarray = forest_ground.build_shoulder_field(trail_web, profile, generator)
    marker_discs: list[KeepOpenDisc] = build_marker_discs(document, context.provider, yard_radius_world)
    discs: list[KeepOpenDisc] = [*marker_discs, *build_dead_end_discs(trail_web)] if trail_web.any() else marker_discs
    keep_open: np.ndarray = forest_ground.build_keep_open(trail_web, shoulder_world, discs)
    # Shipped woods come as near a trail as the learned p10 shoulder, so a separator may stand that close to a road.
    nearest_woods_world: np.ndarray = np.full(trail_web.shape, profile.shoulder_p10_world)
    wedge_barred: np.ndarray = (forest_ground.build_keep_open(trail_web, nearest_woods_world, discs)
                                | playability.rasterize_land_route_reach(document, profile.shoulder_p10_world))
    clearings: list[tuple[str, np.ndarray]] = [
        (disc.name, forest_ground.measure_grid_distances_world(trail_web.shape, disc.position_world)
         <= disc.radius_world) for disc in marker_discs]
    # GC uses the defender site as the vehicle anchor because it has no Team_00 base marker.
    home_world: tuple[float, float] | None = next((marker.position_world for marker in base_backing.read_team_markers(
        document, context.provider) if marker.team == HOME_TEAM), fallback_home_world)
    return ForestPlaces(keep_open, clearings, home_world, trail_web, shoulder_world, wedge_barred)


def find_bridge_ground(document: MapDocument, reach_world: float) -> np.ndarray:
    """Cells within reach_world of a recorded bridge deck's footprint, and every cell its bridge graded (pads and both
    ramps to their feet): forest never closes a crossing. the woods closed deck 4's east ramp 250 past
    the deck end against a 212 reach, so vehicles left the deck into closed forest."""
    shape: tuple[int, int] = document.heights.shape
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    points_world: np.ndarray = np.column_stack((cols.ravel(), rows.ravel())) * shaping.CELL
    near: np.ndarray = np.zeros(rows.size, dtype=bool)
    for crossing in bridge_decks.find_recorded_crossings(document):
        near |= bridge_decks.measure_deck_distances_world(crossing.deck, points_world) <= reach_world
        graded: bridge_decks.GradedGround | None = crossing.graded_ground
        # A record from before graded ground was kept, or on a map resized since, holds the reach alone.
        if graded is not None and list(shape) == graded["shape"]:
            near[np.asarray(graded["indices"], dtype=np.intp)] = True
    return near.reshape(shape)


def find_eligible_ground(context: AgentContext, profile: ForestProfile) -> np.ndarray:
    """Clear cells of the ground the census reads forest on (gentle, dry, playable, named slots), off the bridge
    decks and their shoulder; Water, Steep, Impassable and every other code are never changed. Closing Clear cells
    beside a slope wrote a fifth of Endor seed 2's forest where no census reads it."""
    document: MapDocument = context.document
    planes: forest_ground.ForestPlanes = census.read_forest_planes(document, context.provider)
    gentle: np.ndarray = forest_ground.find_gentle_ground(planes.rule_steep, planes.playable, planes.wet)
    return ((planes.passability == slope_rule.CLEAR) & gentle & ~planes.unnamed_slot
            & ~find_bridge_ground(document, profile.shoulder_p90_world))


def attach_to_vehicle_cell(vehicle_ground: np.ndarray, position_world: tuple[float, float]) -> tuple[int, int] | None:
    """The (row, col) of the vehicle cell position_world attaches to (balance.attach), None when none is near."""
    attached: tuple[int, int] | None = balance.attach(vehicle_ground, *position_world)
    # balance.attach returns (col, row).
    return None if attached is None else (attached[1], attached[0])


def measure_vehicle_share(document: MapDocument) -> float:
    playable: np.ndarray = reference.build_playable_mask(document)
    crossable: np.ndarray = balance.crossable(np.asarray(document.passability), playability.APPROACH_CLASS)
    return float(np.count_nonzero(crossable & playable) / np.count_nonzero(playable))


def list_base_approaches(context: AgentContext,
                         sliver_max_width_world: float = playability.APPROACH_MIN_WIDTH_WORLD
                         ) -> list[playability.BaseApproach]:
    crossable: np.ndarray = base_backing.build_vehicle_crossable(context)
    return [playability.measure_base_approach(crossable, marker.team, marker.position_world, sliver_max_width_world)
            for marker in base_backing.read_team_markers(context.document, context.provider)]


def read_sliver_max_width_world(learned: LearnedForest) -> float:
    """Forest counts approaches without slivers, judged against the reference's narrowest opening (woods kept
    two 60-80 wide openings open because they counted toward the base's approaches)."""
    return playability.measure_sliver_max_width_world(learned.separators.min_opening_width_world)


def is_approach_count_kept(count_before: int, count_after: int, count_range: tuple[int, int]) -> bool:
    """Whether forest kept a base's approach count: inside the learned range, or no farther from it than before."""
    def measure_miss(count: int) -> int:
        return max(count_range[0] - count, count - count_range[1], 0)
    return measure_miss(count_after) <= measure_miss(count_before)


def find_released_footprint(inputs: balance.BalanceInputs, open_codes: np.ndarray, object_id: int) -> np.ndarray:
    """The cells of the object's own footprint that it alone blocks, on open codes: balance.run's rule that a pad
    or a start never blocks its own path. outpost pads' 106-cell footprints covered their whole attach
    radius, so the gate called them sealed while check_map's reachability reached them."""
    released: np.ndarray = np.zeros(open_codes.shape, dtype=bool)
    height, width = open_codes.shape
    for col, row in inputs.own.get(object_id, ()):
        if 0 <= col < width and 0 <= row < height and inputs.block_count[row, col] == 1:
            released[row, col] = open_codes[row, col]
    return released


def read_approach_open_codes(context: AgentContext) -> tuple[balance.BalanceInputs, np.ndarray]:
    """The balance inputs for vehicles and the playable cells whose codes vehicles cross, objects not yet taken out:
    the one reading of open ground the forest gate and its approach lanes share."""
    inputs: balance.BalanceInputs = balance.prepare(context.document, context.provider, playability.APPROACH_CLASS)
    open_codes: np.ndarray = (balance.crossable(inputs.passability, playability.APPROACH_CLASS)
                              & reference.build_playable_mask(context.document))
    return inputs, open_codes


def list_unreachable_markers(context: AgentContext) -> list[str]:
    """Gameplay markers that attach to no vehicle ground of the Team_00 base's region, each marker's and the base's
    own footprint released (find_released_footprint)."""
    inputs: balance.BalanceInputs
    open_codes: np.ndarray
    inputs, open_codes = read_approach_open_codes(context)
    crossable: np.ndarray = open_codes & ~(inputs.block_count > 0)
    rows: list[gameplay.Row] = list(gameplay.marker_report(context.document, context.provider).rows)
    home: list[gameplay.Row] = [row for row in rows if row.kind is gameplay.Kind.START and row.team == HOME_TEAM]
    if not home:
        return [row.name for row in rows]
    home_ground: np.ndarray = crossable | find_released_footprint(inputs, open_codes, home[0].objectid)
    home_cell: tuple[int, int] | None = attach_to_vehicle_cell(home_ground, home[0].position[:2])
    home_labels: np.ndarray = relief_raster.label_components(home_ground)[0]
    unreachable: list[str] = []
    for row in rows:
        released: np.ndarray = find_released_footprint(inputs, open_codes, row.objectid)
        marker_ground: np.ndarray = home_ground | released
        # Most markers have no footprint of their own, so the home labels serve them without a relabel.
        labels: np.ndarray = relief_raster.label_components(marker_ground)[0] if released.any() else home_labels
        attached: tuple[int, int] | None = attach_to_vehicle_cell(marker_ground, row.position[:2])
        is_reached: bool = home_cell is not None and attached is not None and labels[attached] == labels[home_cell]
        if not is_reached:
            unreachable.append(row.name)
    return unreachable


def _measure_learned_gate(value: float, learned: float, digits: int | None = None, *,
                          note: str | None = None) -> dict[str, object]:
    factor: float = tools_layout.PURPOSE_GATE_FACTOR_RATIO
    minimum: float = learned / factor
    maximum: float = learned * factor
    is_passing: bool | None = minimum <= value <= maximum if note is None else None
    return {**tools_layout._gate(tools_layout.GATE_LEARNED, round(value, digits), round(learned, digits),
                                 is_passing, note), "minimum": minimum, "maximum": maximum}


def judge_corridor_agreement(context: AgentContext) -> dict[str, object] | None:
    """apply_layout's corridor_agreement entry on the current map; None without a stored plan with a learned purpose
    profile."""
    stored: tools_layout.StoredLayoutPlan | None = context.document._agent_layout_plan
    if stored is None or stored.request.purpose_profile is None:
        return None
    has_core: bool = ROUTE_CORE_SLOT_KEY in dict(context.document.sidecar.extra)
    gate: dict[str, dict[str, object]] = tools_layout.judge_purpose_gate(
        context, stored, has_core, reference.measure_relief_corridor_width_world(context.document))
    # A map without a trail web reports the trail_network invariant in place of corridor_agreement.
    return gate.get("corridor_agreement", gate.get("trail_network"))


def judge_base_approaches(context: AgentContext, learned: LearnedForest,
                          approaches_before: list[playability.BaseApproach]) -> dict[str, dict[str, object]]:
    """Per base, the invariant base_approach_team_NN: forest leaves its approach count (slivers not counted) inside
    the learned range or no farther from it than before this call (is_approach_count_kept), and a ring no more open
    than before; and the described entry base_approach_learned_team_NN: the learned
    count range and playability's open cap, which the relief and base-backing layers own (base_backing warnings,
    build_base_site); forest only adds the separator wedges between road exits (grow_separator_wedges), never within
    the learned p10 shoulder of a road, so it reports them. A team with no reading before (a read-only judgement)
    is held to nothing."""
    low, high = learned.approach_count_range
    cap: float = playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO
    before_by_team: dict[int, playability.BaseApproach] = {base.team: base for base in approaches_before}
    gate: dict[str, dict[str, object]] = {}
    for base in list_base_approaches(context, read_sliver_max_width_world(learned)):
        before: playability.BaseApproach = before_by_team.get(base.team, playability.BaseApproach(base.team, 0, 1.0))
        is_kept: bool = (is_approach_count_kept(before.approach_count, base.approach_count, (low, high))
                         and base.approach_ring_open_share <= before.approach_ring_open_share)
        open_share: float = round(base.approach_ring_open_share, ROUND_DIGITS)
        gate[f"base_approach_team_{base.team:02d}"] = tools_layout._gate(
            tools_layout.GATE_INVARIANT,
            {"count": base.approach_count, "open_share": open_share},
            {"count_in_or_toward": [low, high], "count_before": before.approach_count,
             "open_share_at_most": round(before.approach_ring_open_share, ROUND_DIGITS)}, is_kept)
        gate[f"base_approach_learned_team_{base.team:02d}"] = tools_layout._gate(
            tools_layout.GATE_LEARNED, {"count": base.approach_count, "open_share": open_share},
            {"count": [low, high], "open_share_max": cap}, None,
            "described: the relief and base-backing layers own the learned approach range and the ring cap")
    return gate


def judge_forest_gate(context: AgentContext, learned: LearnedForest, measured: ForestProfile,
                      approaches_before: list[playability.BaseApproach]) -> dict[str, dict[str, object]]:
    """Invariants: every marker reaches the home vehicle region, every drop ring free, no base left with fewer
    approaches or a more open ring than before this call (judge_base_approaches). Learned (reported, never iterated
    toward): corridor agreement, forest share and shoulder p50 within PURPOSE_GATE_FACTOR_RATIO; described: each
    base's learned approach range and ring cap."""
    invariant: str = tools_layout.GATE_INVARIANT
    unreachable: list[str] = list_unreachable_markers(context)
    rings: list[float] = [round(ring.free_share_ratio, ROUND_DIGITS)
                          for ring in sites.measure_team_drop_rings(context.document, context.provider)]
    minimum_ring_share: float = sites.MIN_TEAM_DROP_FREE_SHARE_RATIO
    gate: dict[str, dict[str, object]] = {
        "markers_reachable": tools_layout._gate(invariant, unreachable, [], not unreachable),
        "drop_rings_free": {**tools_layout._gate(invariant, rings, minimum_ring_share,
                                                 all(share >= minimum_ring_share for share in rings)),
                            "minimum": minimum_ring_share},
        **judge_base_approaches(context, learned, approaches_before)}
    agreement: dict[str, object] | None = judge_corridor_agreement(context)
    if agreement is not None:
        gate["corridor_agreement"] = agreement
    profile: ForestProfile = learned.profile
    gate["forest_share"] = _measure_learned_gate(measured.forest_share, profile.forest_share, ROUND_DIGITS)
    shoulder_note: str | None = None if profile.has_trail_bands else "grove mode keeps no learned road shoulder"
    gate["shoulder_p50"] = _measure_learned_gate(
        measured.shoulder_p50_world, profile.shoulder_p50_world, note=shoulder_note)
    return gate


def list_forest_gate_warnings(gate: dict[str, dict[str, object]], unreachable_clearings: tuple[str, ...]) -> list[str]:
    warnings: list[str] = [f"No way through eligible ground reaches {name}'s clearing: {FOREST_GATE_REMEDY}"
                           for name in unreachable_clearings]
    for name, entry in gate.items():
        if entry["check"] == tools_layout.GATE_INVARIANT and entry["is_passing"] is False:
            warnings.append(f"forest_gate {name} fails ({entry['value']} against {entry['target']}): "
                            f"{FOREST_GATE_REMEDY}")
    return warnings


def measure_written_forest(context: AgentContext) -> ForestProfile:
    """measure_forest_profile on the map as written, with forest ground standing in for the vegetation its stands
    will hold (scatter_objects in_forest comes next)."""
    planes: forest_ground.ForestPlanes = census.read_forest_planes(context.document, context.provider)
    forest: np.ndarray = find_forest_ground(context.document)
    return forest_ground.measure_forest_profile(replace(planes, vegetation_cells=forest))


def write_passability(document: MapDocument, passability: np.ndarray) -> int:
    full: tuple[slice, slice] = (slice(0, passability.shape[0]), slice(0, passability.shape[1]))
    return document._apply_plane("passability", *full, passability, label=CLOSE_FOREST_TITLE)


def build_base_back_arcs(context: AgentContext, playable: np.ndarray, learned: LearnedForest) -> np.ndarray:
    """Behind each base, from its yard out past playability's approach ring by the learned widest woods: backing
    that stopped short of the ring (yard plus woods, 544 on Endor) left the ring open behind the base, and the bands
    then split its front into up to 6 approaches (Yavin seed 1)."""
    sites_backed: tuple[base_backing.TeamBaseSite, ...] = base_backing.read_base_sites(context, playable,
                                                                                       skip_backed=False)
    bases: list[forest_ground.BackedBase] = [forest_ground.BackedBase(site.position_world,
                                                                      site.site.back_bearing_radians)
                                             for site in sites_backed]
    yard_world: float = learned.yard_radius_world
    depth_world: float = (playability.BASE_APPROACH_RADIUS_WORLD - yard_world
                          + learned.profile.closed_width_p90_world)
    return forest_ground.build_back_arcs(playable.shape, bases, yard_world, depth_world)


def build_lane_choke_flanks(context: AgentContext, crossable: np.ndarray, profile: ForestProfile) -> np.ndarray:
    """Ground within the learned widest woods of each vehicle choke on a base-to-base lane (the chokes playability
    reads for capture context)."""
    inputs: balance.BalanceInputs = balance.prepare(context.document, context.provider, playability.APPROACH_CLASS)
    chokes_world: np.ndarray = playability.measure_choke_positions_world(inputs, crossable)
    return forest_ground.build_choke_flanks(crossable.shape, chokes_world, profile.closed_width_p90_world)


def build_fill_order(places: ForestPlaces, profile: ForestProfile, generator: np.random.Generator) -> np.ndarray:
    """Per cell, the order forest closes it in within its purpose, lowest first: road bands or groves by profile."""
    if profile.has_trail_bands:
        return forest_ground.build_band_fill_order(places.trail_web, places.shoulder_world)
    return forest_ground.build_grove_fill_order(places.trail_web.shape, profile, generator)


def find_base_fronts(context: AgentContext, back_arcs: np.ndarray, profile: ForestProfile) -> np.ndarray:
    """Within each base's approach ring plus the learned widest woods, everything but its back arc: the ranked
    woods stay out of a base's front, which the roads cross. Woods there split the approach ring into more approaches
    than shipped bases have (3 to 6 on the router sessions, against 1 to 3); the front's only woods are the
    separator wedges grow_separator_wedges places between its road exits."""
    shape: tuple[int, int] = back_arcs.shape
    reach_world: float = playability.BASE_APPROACH_RADIUS_WORLD + profile.closed_width_p90_world
    near_a_base: np.ndarray = np.zeros(shape, dtype=bool)
    for marker in base_backing.read_team_markers(context.document, context.provider):
        near_a_base |= forest_ground.measure_grid_distances_world(shape, marker.position_world) <= reach_world
    return near_a_base & ~back_arcs


def build_base_reaches(context: AgentContext) -> list[np.ndarray]:
    """The ground within playability's BUILDABLE_RADIUS_WORLD of each Team base marker."""
    shape: tuple[int, int] = context.document.heights.shape
    return [forest_ground.measure_grid_distances_world(shape, marker.position_world)
            <= playability.BUILDABLE_RADIUS_WORLD
            for marker in base_backing.read_team_markers(context.document, context.provider)]


def plan_new_forest(context: AgentContext, learned: LearnedForest, places: ForestPlaces,
                    generator: np.random.Generator, kept: np.ndarray | None = None) -> forest_ground.ApproachLanes:
    """The forest of a first call: the learned share of the playable area, closed by purpose (base backing, then
    choke flanks, then the road bands or groves) and no further, no team falling further behind in buildable ground
    (what that trims near the bases closes beyond them), woods wedges splitting each base's front between its road
    exits (their cells come off the far woods), with lanes opened to every cut-off marker clearing and to every base
    approach the woods closed. ``kept`` (a later call's existing forest) ranks before every purpose, so the woods stay
    where they stood wherever the places still allow."""
    document: MapDocument = context.document
    profile: ForestProfile = learned.profile
    playable: np.ndarray = reference.build_playable_mask(document)
    crossable: np.ndarray = base_backing.build_vehicle_crossable(context)
    back_arcs: np.ndarray = build_base_back_arcs(context, playable, learned)
    eligible: np.ndarray = find_eligible_ground(context, profile)
    candidates: np.ndarray = eligible & ~places.keep_open & ~find_base_fronts(context, back_arcs, profile)
    purposes: list[np.ndarray] = [back_arcs, build_lane_choke_flanks(context, crossable, profile)]
    if kept is not None:
        purposes.insert(0, kept)
    rank: np.ndarray = forest_ground.rank_forest_candidates(candidates, purposes,
                                                            build_fill_order(places, profile, generator))
    target_cells: int = round(profile.forest_share * np.count_nonzero(playable))
    reaches: list[np.ndarray] = build_base_reaches(context)
    closed: np.ndarray = forest_ground.close_ranked_cells(rank, target_cells)
    buildable: np.ndarray = playability.build_buildable_mask(document, crossable)
    spread_kept: np.ndarray = forest_ground.keep_buildable_spread(closed, rank, buildable, reaches)
    refilled: np.ndarray = forest_ground.refill_beyond_reaches(spread_kept, rank, target_cells, reaches)
    wedges: np.ndarray = grow_separator_wedges(context, refilled, learned, eligible & ~places.wedge_barred)
    forest: np.ndarray = forest_ground.trim_last_ranked(refilled | wedges, rank, target_cells, wedges)
    return keep_base_approaches(context, open_lanes(context, forest, places), learned, places.trail_web)


def grow_separator_wedges(context: AgentContext, forest: np.ndarray, learned: LearnedForest,
                          wedge_ground: np.ndarray) -> np.ndarray:
    """The woods wedges (on wedge_ground only) that split the front of each base with fewer approaches than the
    reference's fewest until it has that many, between its road exits (read_base_exits); shipped Endor's three approaches per base are parted by woods, and
    forest that only backed the bases left one opening 2,346 wide."""
    wedge_rule: WedgeRule = WedgeRule(
        learned.separators, learned.approach_count_range[0],
        (learned.yard_radius_world,
         playability.BASE_APPROACH_RADIUS_WORLD + learned.profile.closed_width_p90_world))
    crossable: np.ndarray = base_backing.build_vehicle_crossable(context)
    wedged: np.ndarray = forest.copy()
    for marker in base_backing.read_team_markers(context.document, context.provider):
        exits_degrees: tuple[float, ...] = read_base_exits(context.document, marker.position_world, fallback=())
        wedged = separate_base_approaches(crossable, wedged, wedge_ground, marker, exits_degrees, wedge_rule)
    return wedged & ~forest


def separate_base_approaches(crossable: np.ndarray, forest: np.ndarray, wedge_ground: np.ndarray,
                             marker: base_backing.TeamMarker, exits_degrees: tuple[float, ...],
                             wedge_rule: WedgeRule) -> np.ndarray:
    """forest unchanged when the base already has wedge_rule.target_count approaches (measured first); else with
    wedges added one at a time, each kept only when it raises the count, until it has that many or no opening can
    be split."""
    if not wedge_rule.separators.separator_widths_world:
        return forest
    separated: np.ndarray = forest
    while True:
        approach_count: int = playability.measure_base_approach(crossable & ~separated, marker.team,
                                                                marker.position_world).approach_count
        if approach_count >= wedge_rule.target_count:
            return separated
        wedged: np.ndarray | None = add_one_wedge(crossable, separated, wedge_ground, marker, exits_degrees,
                                                  wedge_rule, approach_count)
        if wedged is None:
            return separated
        separated = wedged


def add_one_wedge(crossable: np.ndarray, forest: np.ndarray, wedge_ground: np.ndarray,
                  marker: base_backing.TeamMarker, exits_degrees: tuple[float, ...], wedge_rule: WedgeRule,
                  count_before: int) -> np.ndarray | None:
    """forest with one wedge that splits an opening of the base, widest opening first; None when none does."""
    ring: np.ndarray = playability.sample_base_approach_ring(crossable & ~forest, marker.position_world)
    radius_world: float = playability.BASE_APPROACH_RADIUS_WORLD
    for start, length in sorted(playability.list_ring_runs(ring), key=lambda run: -run[1]):
        for bearing_radians, width_world in list_wedge_placements(start, length, ring.size, exits_degrees,
                                                                  wedge_rule.separators):
            wedge: np.ndarray = forest_ground.build_separator_wedge(
                forest.shape, marker.position_world, bearing_radians, width_world, radius_world,
                wedge_rule.radii_world) & wedge_ground
            wedged: np.ndarray = forest | wedge
            if playability.measure_base_approach(crossable & ~wedged, marker.team,
                                                 marker.position_world).approach_count > count_before:
                return wedged
    return None


def list_wedge_placements(run_start: int, run_length: int, sample_count: int, exits_degrees: tuple[float, ...],
                          separators: LearnedSeparators) -> list[tuple[float, float]]:
    """(bearing in radians, width) of each wedge that would split the ring run (run_start, run_length samples of
    sample_count) leaving both sides at least the learned minimum opening (and playability's vehicle minimum), most
    even split first, the median learned separator width before the narrowest. A wedge stands midway between two road
    exits in the run; a base without exits is split at the learned median opening from the run's start, else midway.
    A run holding fewer than two exits is not split: every opening keeps its road."""
    sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / sample_count
    min_opening_samples: float = max(separators.min_opening_width_world,
                                     playability.APPROACH_MIN_WIDTH_WORLD) / sample_world
    exit_offsets: list[float] = sorted(
        offset for offset in ((bearing / sites.FULL_TURN_DEGREES * sample_count - run_start) % sample_count
                              for bearing in exits_degrees) if offset < run_length)
    exit_midpoints: list[float] = [(first + second) / 2 for first, second in zip(exit_offsets, exit_offsets[1:])]
    widths_world: list[float] = sorted({float(np.median(separators.separator_widths_world)),
                                        min(separators.separator_widths_world)}, reverse=True)
    placements: list[tuple[float, float, float]] = []
    for width_world in widths_world:
        half_samples: float = width_world / 2 / sample_world
        centres: list[float] = (exit_midpoints if exits_degrees else
                                [separators.median_opening_width_world / sample_world + half_samples, run_length / 2])
        for centre in centres:
            narrower_side: float = min(centre, run_length - centre) - half_samples
            if narrower_side >= min_opening_samples:
                placements.append(((run_start + centre) * math.tau / sample_count, width_world, narrower_side))
    placements.sort(key=lambda placement: (-placement[1], -placement[2]))
    return [(bearing_radians, width_world) for bearing_radians, width_world, _ in placements]


def find_ring_cell(shape: tuple[int, int], base_world: tuple[float, float], sample: int,
                   sample_count: int) -> tuple[int, int] | None:
    """The (row, col) of approach-ring sample `sample` of sample_count, as playability.sample_base_approach_ring
    places it; None off the grid."""
    angle_radians: float = sample * math.tau / sample_count
    radius_world: float = playability.BASE_APPROACH_RADIUS_WORLD
    col: int = round((base_world[0] + radius_world * math.cos(angle_radians)) / shaping.CELL)
    row: int = round((base_world[1] + radius_world * math.sin(angle_radians)) / shaping.CELL)
    return (row, col) if 0 <= row < shape[0] and 0 <= col < shape[1] else None


def list_pre_forest_openings(crossable: np.ndarray, base_world: tuple[float, float],
                             sliver_max_width_world: float) -> tuple[list[list[int]], int]:
    """(the ring samples of each approach the base had before forest, the ring's sample count); slivers are not
    approaches, so forest never reopens one."""
    ring: np.ndarray = playability.sample_base_approach_ring(crossable, base_world)
    sample_world: float = math.tau * playability.BASE_APPROACH_RADIUS_WORLD / ring.size
    min_width_world: float = max(sliver_max_width_world, playability.APPROACH_MIN_WIDTH_WORLD)
    openings: list[list[int]] = [[(start + step) % ring.size for step in range(length)]
                                 for start, length in playability.list_ring_runs(ring)
                                 if length * sample_world >= min_width_world]
    return openings, ring.size


def build_opening_arc(shape: tuple[int, int], base_world: tuple[float, float], samples: list[int],
                      sample_count: int) -> np.ndarray:
    """The cells of an approach's ring samples (find_ring_cell), those on the grid."""
    arc: np.ndarray = np.zeros(shape, dtype=bool)
    for sample in samples:
        ring_cell: tuple[int, int] | None = find_ring_cell(shape, base_world, sample, sample_count)
        if ring_cell is not None:
            arc[ring_cell] = True
    return arc


def reopen_base_approaches(crossable: np.ndarray, forest: np.ndarray, marker: base_backing.TeamMarker,
                           needed_count: int, trail_web: np.ndarray, sliver_max_width_world: float,
                           yard_radius_world: float = relief_generator.BASE_YARD_RADIUS_WORLD
                           ) -> tuple[np.ndarray, list[str]]:
    """forest with each pre-forest approach of the base the woods partly closed opened again along its whole arc of
    the approach ring, with lanes out to the road web beyond the ring and in to the yard, until the base has
    needed_count approaches or no such approach is left; and the lanes' names. Only where an approach was: forest
    never makes a new one. A lane at the arc's middle alone merged into the next opening (Endor seed 0)."""
    distance_world: np.ndarray = forest_ground.measure_grid_distances_world(forest.shape, marker.position_world)
    outer_web: np.ndarray = trail_web & (distance_world > playability.BASE_APPROACH_RADIUS_WORLD)
    yard: np.ndarray = distance_world <= yard_radius_world
    names: list[str] = []
    if not outer_web.any():
        return forest, names
    openings, sample_count = list_pre_forest_openings(crossable, marker.position_world, sliver_max_width_world)
    for samples in openings:
        open_ground: np.ndarray = crossable & ~forest
        if playability.measure_base_approach(open_ground, marker.team, marker.position_world,
                                             sliver_max_width_world).approach_count >= needed_count:
            break
        if playability.sample_base_approach_ring(open_ground, marker.position_world)[samples].all():
            continue
        arc: np.ndarray = build_opening_arc(forest.shape, marker.position_world, samples, sample_count)
        opened_arc: np.ndarray = forest & ~relief_raster.grow_mask(arc, forest_ground.APPROACH_LANE_HALF_WIDTH_CELLS)
        outward: np.ndarray | None = forest_ground.open_lane(opened_arc, crossable & ~opened_arc, arc, outer_web)
        if outward is None:
            continue
        inward: np.ndarray | None = forest_ground.open_lane(outward, crossable & ~outward, arc, yard)
        forest = outward if inward is None else inward
        names.append(f"Team_{marker.team:02d} approach {len(names) + 1}")
    return forest, names


def keep_base_approaches(context: AgentContext, lanes: forest_ground.ApproachLanes, learned: LearnedForest,
                         trail_web: np.ndarray) -> forest_ground.ApproachLanes:
    """lanes with each base's closed approaches reopened (reopen_base_approaches) until it has its pre-forest count
    held inside the learned range (a surplus approach may stay closed), where its terrain had that many."""
    crossable: np.ndarray = base_backing.build_vehicle_crossable(context)
    low, high = learned.approach_count_range
    sliver_max_width_world: float = read_sliver_max_width_world(learned)
    forest: np.ndarray = lanes.forest
    opened: list[str] = list(lanes.opened)
    for marker in base_backing.read_team_markers(context.document, context.provider):
        before: playability.BaseApproach = playability.measure_base_approach(crossable, marker.team,
                                                                             marker.position_world,
                                                                             sliver_max_width_world)
        needed_count: int = max(min(before.approach_count, high), low)
        names: list[str]
        forest, names = reopen_base_approaches(crossable, forest, marker, needed_count, trail_web,
                                               sliver_max_width_world, learned.yard_radius_world)
        opened.extend(names)
    return forest_ground.ApproachLanes(forest, tuple(opened), lanes.unreachable)


def build_marker_vehicle_ground(context: AgentContext) -> np.ndarray:
    """Vehicle ground (base_backing.build_vehicle_crossable) with every gameplay marker's own footprint released
    (find_released_footprint), so a pad whose footprint covers its clearing still has ground to reach."""
    inputs: balance.BalanceInputs
    open_codes: np.ndarray
    inputs, open_codes = read_approach_open_codes(context)
    vehicle_ground: np.ndarray = open_codes & ~(inputs.block_count > 0)
    for row in gameplay.marker_report(context.document, context.provider).rows:
        vehicle_ground |= find_released_footprint(inputs, open_codes, row.objectid)
    return vehicle_ground


def open_lanes(context: AgentContext, forest: np.ndarray, places: ForestPlaces) -> forest_ground.ApproachLanes:
    vehicle_ground: np.ndarray = build_marker_vehicle_ground(context) & ~forest
    home_cell: tuple[int, int] | None = (None if places.home_world is None
                                         else attach_to_vehicle_cell(vehicle_ground, places.home_world))
    if home_cell is None:
        return forest_ground.ApproachLanes(forest, (), tuple(name for name, _ in places.clearings))
    return forest_ground.open_approach_lanes(forest, vehicle_ground, home_cell, places.clearings)


def apply_reopening(document: MapDocument, reopened: np.ndarray) -> int:
    """reopened cells set back to the slope rule's Clear or Steep."""
    passability: np.ndarray = np.asarray(document.passability)
    cleared: np.ndarray = np.where(reopened, slope_rule.CLEAR, passability).astype(passability.dtype)
    ruled: np.ndarray = slope_rule.reset_slope_codes(cleared, document.heights).astype(passability.dtype)
    return write_passability(document, np.where(reopened, ruled, passability).astype(passability.dtype))


def list_markers_on_ring(context: AgentContext, base_world: tuple[float, float],
                         yard_radius_world: float) -> list[str]:
    """Gameplay markers whose kept-open disc reaches the base's approach ring (playability's ring radius)."""
    names: list[str] = []
    for disc in build_marker_discs(context.document, context.provider, yard_radius_world):
        distance_world: float = math.dist(disc.position_world, base_world)
        if abs(distance_world - playability.BASE_APPROACH_RADIUS_WORLD) <= disc.radius_world:
            names.append(disc.name)
    return names


def refuse_merged_base_approaches(context: AgentContext, approaches_before: list[playability.BaseApproach],
                                  learned: LearnedForest) -> None:
    """A later call refuses, rolling back, when the places it must keep open leave a base fewer approaches than
    before it: re-closing elsewhere holds the share, but kept-open marker
    clearings on the ring merged Team_00's and Team_01's openings (3 -> 2 each) wherever the woods went. A ring
    only more open (one pad on it) is left to forest_gate's base_approach invariant, which warns."""
    before_by_team: dict[int, playability.BaseApproach] = {base.team: base for base in approaches_before}
    markers: dict[int, tuple[float, float]] = {marker.team: marker.position_world for marker in
                                                base_backing.read_team_markers(context.document, context.provider)}
    problems: list[str] = []
    for after in list_base_approaches(context, read_sliver_max_width_world(learned)):
        before: playability.BaseApproach | None = before_by_team.get(after.team)
        if before is None or is_approach_count_kept(before.approach_count, after.approach_count,
                                                    learned.approach_count_range):
            continue
        on_ring: list[str] = list_markers_on_ring(context, markers[after.team], learned.yard_radius_world)
        problems.append(f"Team_{after.team:02d} {after.approach_count} approaches (was {before.approach_count}), "
                        f"ring {after.approach_ring_open_share:.0%} open (was {before.approach_ring_open_share:.0%}); "
                        f"markers kept open on its approach ring: {', '.join(on_ring) or 'none'}")
    if problems:
        raise AgentToolError(
            "close_forest_ground refused, nothing changed: re-planning the woods round the new places would leave "
            + "; ".join(problems) + ". Move those markers off the approach ring, or undo_edit back to before the "
            "first close_forest_ground, place them, then close the forest.")


def describe_missing_layer(context: AgentContext, mode: str, places: ForestPlaces) -> str | None:
    if places.home_world is None:
        return "no Team_00 base marker: place the Team markers (layer 1) first"
    if mode == forest_ground.FOREST_MODE_BAND and not reference.find_trail_network(context.document).any():
        return "no trail network: the reference bands its woods round roads, so carve the routes (layer 4) first"
    return None


def describe_approaches(bases: list[playability.BaseApproach]) -> list[dict[str, object]]:
    return [{"team": base.team, "count": base.approach_count,
             "open_share": round(base.approach_ring_open_share, ROUND_DIGITS)} for base in bases]


def close_forest_ground(context: AgentContext, arguments: CloseForestGroundArguments) -> ToolResult:
    """Close the learned woods to vehicles, or on a map that already holds forest ground, reopen what new roads and
    markers need; one undo step."""
    document: MapDocument = require_land(context)
    learned: LearnedForest = _PREPARED_FOREST.pop(document, None) or read_learned_forest(context, arguments)
    seed: int = int(arguments["seed"])
    mode: str = forest_ground.choose_forest_mode(learned.profile)
    learned_data: dict[str, object] = {"profile_source": learned.source, "mode": mode,
                                       "learned": asdict(learned.profile),
                                       "learned_separators": asdict(learned.separators),
                                       "learned_yard_radius_world": learned.yard_radius_world}
    if mode == forest_ground.FOREST_MODE_NONE:
        return ToolResult(f"No forest ground closed: {learned.source} closes no forest ground (forest share "
                          f"{learned.profile.forest_share:.3f} under {forest_ground.FOREST_MIN_SHARE_RATIO:g})",
                          {"changed": False, **learned_data})
    # One seeded stream draws the shoulder, then the groves, so a seed always gives the same mask.
    generator: np.random.Generator = np.random.default_rng(seed)
    home: list[float] | None = arguments.get("home")
    fallback_home_world: tuple[float, float] | None = (home[0], home[1]) if home is not None else None
    places: ForestPlaces = read_forest_places(context, learned.profile, generator, learned.yard_radius_world,
                                             fallback_home_world=fallback_home_world)
    missing: str | None = describe_missing_layer(context, mode, places)
    if missing is not None:
        return ToolResult(f"No forest ground closed: {missing}", {"changed": False, **learned_data})
    vehicle_share_before: float = measure_vehicle_share(document)
    approaches_before: list[playability.BaseApproach] = list_base_approaches(context,
                                                                             read_sliver_max_width_world(learned))
    passability_before: np.ndarray = np.asarray(document.passability).copy()
    existing: np.ndarray = find_forest_ground(document)
    is_later_call: bool = bool(existing.any())
    lanes: forest_ground.ApproachLanes
    if is_later_call:
        # Planned again on bare ground with the old woods ranked first: new places reopen and the learned share
        # re-closes elsewhere. Reopening alone took 1808 cells for new markers, 308 -> 236 ha,
        # and left Team_01 with 2 approaches instead of 3.
        apply_reopening(document, existing)
        lanes = plan_new_forest(context, learned, places, generator, kept=existing)
    else:
        lanes = plan_new_forest(context, learned, places, generator)
    passability: np.ndarray = np.asarray(document.passability)
    write_passability(document, np.where(lanes.forest, forest_ground.INFANTRY_ONLY_CODE, passability)
                      .astype(passability.dtype))
    if is_later_call:
        refuse_merged_base_approaches(context, approaches_before, learned)
    changed: int = int(np.count_nonzero(np.asarray(document.passability) != passability_before))
    return describe_result(context, learned, lanes, approaches_before, learned_data, {
        "changed": changed > 0, "changed_cells": changed, "seed": seed, "later_call": is_later_call,
        "reopened_cells": int(np.count_nonzero(existing & ~lanes.forest)),
        "reclosed_cells": int(np.count_nonzero(lanes.forest & ~existing)),
        "vehicle_share_before": round(vehicle_share_before, ROUND_DIGITS),
        "base_approaches_before": describe_approaches(approaches_before), "clearings": len(places.clearings)})


def describe_result(context: AgentContext, learned: LearnedForest, lanes: forest_ground.ApproachLanes,
                    approaches_before: list[playability.BaseApproach], learned_data: dict[str, object],
                    call_data: dict[str, object]) -> ToolResult:
    document: MapDocument = context.document
    measured: ForestProfile = measure_written_forest(context)
    forest_cells: int = int(np.count_nonzero(find_forest_ground(document)))
    gate: dict[str, dict[str, object]] = judge_forest_gate(context, learned, measured, approaches_before)
    approaches_after: list[playability.BaseApproach] = list_base_approaches(context,
                                                                            read_sliver_max_width_world(learned))
    low, high = learned.approach_count_range
    # Woods that bring a count into the learned range are the forest's job; a change that leaves it outside is
    # named at this call.
    out_of_range_after: dict[int, playability.BaseApproach] = {
        base.team: base for base in approaches_after if not low <= base.approach_count <= high}
    warnings: list[str] = [*list_forest_gate_warnings(gate, lanes.unreachable),
                           *playability.describe_approach_changes({base.team: base for base in approaches_before},
                                                                  out_of_range_after)]
    data: dict[str, object] = {
        **learned_data, **call_data,
        "forest_hectares": round(forest_cells * forest_ground.CELL_HECTARES, HECTARE_ROUND_DIGITS),
        "forest_share": round(measured.forest_share, ROUND_DIGITS),
        "vehicle_share_after": round(measure_vehicle_share(document), ROUND_DIGITS),
        "shoulder_p10_p50_p90_world": [round(measured.shoulder_p10_world), round(measured.shoulder_p50_world),
                                       round(measured.shoulder_p90_world)],
        "approach_lanes": list(lanes.opened), "unreachable_clearings": list(lanes.unreachable),
        "base_approaches_after": describe_approaches(approaches_after),
        "forest_gate": gate}
    if warnings:
        data["warnings"] = warnings
    action: str = (f"reopened {call_data['reopened_cells']} forest cells and re-closed {call_data['reclosed_cells']} "
                   f"elsewhere, {data['forest_hectares']} ha of forest ground" if call_data["later_call"]
                   else f"closed {data['forest_hectares']} ha of forest ground")
    summary: str = (f"{CLOSE_FOREST_TITLE} ({learned_data['mode']} mode, {learned.source}): {action}; vehicle share "
                    f"{call_data['vehicle_share_before']} -> {data['vehicle_share_after']}, "
                    f"{len(lanes.opened)} approach lanes")
    return ToolResult(summary, data, warning="; ".join(warnings) or None)


class _CloseForestGroundArgumentsRequired(TypedDict):
    """The keys close_forest_ground's schema requires."""
    seed: int


class CloseForestGroundArguments(_CloseForestGroundArgumentsRequired, total=False):
    """The close_forest_ground tool's optional arguments, over the required base (schema in register_forest_tools)."""
    home: list[float]
    reference_map: str
    family: Family


def register_forest_tools() -> None:
    register(ToolSpec("close_forest_ground", CLOSE_FOREST_TITLE,
        "Layer 6, before the tree stands: close the woods beyond the road shoulder to vehicles with InfantryOnly "
        "passability (infantry still walk them), as shipped forest maps band closed ground round their trails "
        "(Endor, Yavin, Felucia) or close it in groves (Naboo, Bothawui). Learns the forest share, the road shoulder "
        "(p10, p50, p90 from the trail edge), the patch size and whether the woods band the roads from the planet's "
        "shipped skirmish map, else the planet family's pool. A reference whose forest share is under "
        f"{forest_ground.FOREST_MIN_SHARE_RATIO:g} closes nothing. It closes the learned share of the playable area "
        "and no more, by purpose: an arc behind each base beyond its yard, then the flanks of the vehicle lane "
        "chokes, then (band mode) bands outward from a shoulder that wanders along the roads between the learned "
        "p10 and p90, or (grove mode) noise groves; no team falls further behind in the ground it builds on. "
        "Each base's front stays open except woods wedges between its road exits (no closer to a road than the "
        "learned p10 shoulder), as wide as the reference's woods separators, each kept only when it adds an approach, "
        "only at a base with fewer approaches than the reference's fewest and only until it has that many, each "
        "opening at least the reference's narrowest; their "
        "cells come off the far woods. Always kept open: the roads and shoulder, a yard round each Team marker "
        "as wide as the reference's treeless ground round its bases (the first "
        f"{YARD_RING_WIDTH_WORLD:g}-unit ring holding {YARD_TREE_DENSITY_RATIO:g} of its trees per playable hectare; "
        f"{relief_generator.BASE_YARD_RADIUS_WORLD:g} without one; reported as learned_yard_radius_world), each "
        "reinforcement point's "
        f"drop ring plus {DROP_RING_MARGIN_WORLD:g}, {GAMEPLAY_KEEP_CLEAR_RADIUS_WORLD:g} round every other marker, "
        f"{route_profile.PLACE_REACH_WORLD:g} round every trail end, bridge decks; a marker the woods cut off, and a "
        "base approach they close while the base is under its pre-forest count or the learned minimum, gets a lane "
        f"{2 * forest_ground.APPROACH_LANE_HALF_WIDTH_CELLS + 1} cells wide. Water, Steep, Impassable and "
        "protected cells never change. Called again on a map that holds forest ground (after new roads, markers or "
        "base sites), it plans the woods again with the existing forest kept first: it reopens what the new places "
        "need and re-closes the learned share elsewhere by the same purposes, and refuses (nothing changed) when "
        "the places kept open would leave a base's approaches farther from the learned range. Reports forest_gate: "
        "invariants markers_reachable, drop_rings_free, base_approach_team_NN (an approach count inside the learned "
        "range or no farther from it than before, slivers under half the reference's narrowest opening never "
        "counted, and no more open a ring than before); learned "
        "corridor_agreement, forest_share, shoulder_p50; described base_approach_learned_team_NN (the learned "
        "approach range and ring cap, which relief and base backing own).", {
            "type": "object", "additionalProperties": False, "required": ["seed"], "properties": {
                "seed": {"type": "integer"},
                "home": {"type": "array", "items": {"type": "number"},
                         "minItems": POSITION_DIMENSIONS, "maxItems": POSITION_DIMENSIONS,
                         "description": "Use [x, y] in world units as home when there is no Team_00 base marker."},
                "reference_map": {"type": "string",
                                  "description": "Shipped land map path or file name to learn from, e.g. "
                                                 "_MP_LAND_ENDOR.TED."},
                "family": {"type": "string", "enum": list(landmarks.FAMILIES),
                           "description": "Learn from this planet family's pool of shipped maps instead."}}},
        True, close_forest_ground, prepare=_prepare_close_forest_ground, stage_on_worker=True))
