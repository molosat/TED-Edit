"""The plan_layout and apply_layout agent tools: a lane-graph plan with an overlay image, then its roads in one undo step.

Planning lives in tededit/agent/authoring/layout_planner.py; this module reads bases, captures, reinforcement points and the session's
own places from the document, draws the plan overlay, carves the planned roads with the stored-path corridor rules and
judges the carved trails' purpose (judge_purpose_gate). It never raises landforms itself. apply_layout and the
regrade_route tool regrade stored roads over the climb limit through route_regrade.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from typing import Any, Literal, TypedDict, cast
from weakref import WeakKeyDictionary

import numpy as np

from tededit import brushes, fields, gameplay, headless, paths, shaping, slope_map, slope_rule, terrain_noise
from tededit.agent.authoring import (
    forest_ground,
    frame_builder,
    landmarks,
    layout_planner,
    relief_profile,
    relief_raster,
    route_profile,
)
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.agent.authoring.route_profile import NO_ROUTE_PROFILE, PurposeProfile, RouteProfile
from tededit.terrain import sample_heights
from tededit.agent.authoring.landmarks import Family

from . import (base_separators, census, layer_profiles, novelty_calibration, playability, reference, river_crossings,
               route_regrade, tools_paint, tools_water)
from .registry import AgentContext, AgentToolError, ToolSpec, register
from .results import RenderedImage, ToolResult
from .tools_frame import read_play_rect
from .tools_render import encode_png
from .tools_terrain import (HEAP_KIND, PATH_ORGANIC_DEFAULTS, OrganicPathDefaults, POINT, POLYGON,
                            find_widest_accepted_bridge, mint_path_names, open_planet_reference,
                            read_generated_heaps,
                            read_generated_valley_skeleton, read_kept_ground, require_land)

TEAM_COUNT = 2
DEFAULT_LANE_COUNT = 2
DEFAULT_CHOKE_COUNT = 2
MAX_CHOKE_COUNT = 6
DEFAULT_SEED = 0
# Places found at a peak, an open spot or the playable edge: the census reads each by a label at the vertex, so a road
# ending on a planning cell serves one only where that cell reads as the place (read_session_places).
CELL_CHECKED_PLACE_KINDS: frozenset[str] = frozenset({route_profile.PLACE_OVERLOOK, route_profile.PLACE_POCKET,
                                                       route_profile.PLACE_CLEARING, route_profile.PLACE_RIM_EXIT})
# Captures plan_markers chooses when no learned purpose profile gives the reference's count, or the reference has none.
DEFAULT_CAPTURE_COUNT = 2
# plan_markers' bases argument further than this from a placed base marker is a what-if (describe_what_if_bases).
WHAT_IF_BASE_TOLERANCE_WORLD = shaping.CELL
# The reason a suggested landform separates two lanes; apply_layout keeps those suggestions off the stored roads.
SEPARATE_LANES_REASON = "separate lanes"
# A suggested ridge needs at least this many points to draw a line.
MIN_SUGGESTED_RIDGE_POINTS = 2
MAX_APPLY_BALANCE_SPREAD_RATIO = layout_planner.MAX_APPLY_BALANCE_SPREAD_RATIO
# Trail mesh trails are measured as this recipe paints them: plan_layout has no recipe argument.
TRAIL_RECIPE = "Dirt road"
# apply_layout's default where the learned routes paint no trails (shipped Tatooine's trail_share is 0): Dirt road's
# width and smoothing, graded with no carve and no paint.
GRADE_ONLY_RECIPE = "Grade only"
# apply_layout's road recipes. Path carve is left out: its 40-unit bed ends in a square step, so an earlier desert test warned
# 56-65 degrees at every route end and trenched the map. carve_path still offers it for canyons.
ROAD_RECIPE_PRESETS: dict[str, paths.Recipe] = {
    TRAIL_RECIPE: paths.PRESETS[TRAIL_RECIPE], "Road": paths.PRESETS["Road"],
    GRADE_ONLY_RECIPE: replace(paths.PRESETS[TRAIL_RECIPE], carve=0.0, texture=False)}
ROAD_RECIPE_ORGANIC_DEFAULTS: dict[str, OrganicPathDefaults] = {
    TRAIL_RECIPE: PATH_ORGANIC_DEFAULTS["dirt road"], "Road": PATH_ORGANIC_DEFAULTS["road"],
    GRADE_ONLY_RECIPE: PATH_ORGANIC_DEFAULTS["dirt road"]}
ROAD_RECIPES: tuple[str, ...] = tuple(ROAD_RECIPE_PRESETS)
TRAIL_SHARE_SOURCE_ARGUMENT = "argument"
TRAIL_SHARE_SOURCE_DEFAULT = "default"
# Route profile fields a family pool takes as medians; pool_route_profile takes the rest from one member.
POOLED_ROUTE_FIELDS: tuple[str, ...] = (
    "trail_share", "width_p50_world", "width_p90_world", "junctions_per_km", "dead_ends_per_km",
    "enclosed_cells_per_km2", "mean_route_slope_degrees", "heap_overlap_share", "core_width_ratio",
    "core_skeleton_share", "coverage_gap_p90_world", "rim_share_ratio")
# The route report after apply_layout (route_gate): the painted web's densities, large cell, ring roads, coverage gap
# and rim share beside the learned ones. Descriptive since the purpose-driven routes: statistics are
# checks, not targets; the purpose gate passes or fails.
ROUTE_GATE_METRICS: tuple[str, ...] = ("junctions_per_km", "dead_ends_per_km", "enclosed_cells_per_km2")
LARGE_CELL_GATE = "large_cell_hectares"
RING_ROAD_GATE = "ring_road_count"
COVERAGE_GAP_GATE = "coverage_gap_p90_world"
RIM_SHARE_GATE = "rim_share_ratio"
# The purpose gate after apply_layout. Learned shares and the low-share gap
# are met within the census departure factor; markers (bases, captures, reinforcement points, structures) are all
# reached, pads and clearings to at least layout_planner.REQUIRED_REACH_MIN_SHARE when the reference reaches that
# many, and other kinds within the factor of the learned reach share. Trails beside heaps are at most this share of
# the playable ground's (shipped Endor 0.10 against 0.51).
PURPOSE_GATE_FACTOR_RATIO = census.REFERENCE_DEPARTURE_FACTOR_RATIO
# Purpose gate classes, in the order the gate and its warning list them: invariants the
# construction guarantees (a failure is a bug), learned statistics (checks, judged across seeds, not targets), and
# relief-dependent gates (judged only when the generated relief has corridors like the reference's).
GATE_INVARIANT = "invariant"
GATE_LEARNED = "learned"
GATE_RELIEF = "relief"
GATE_CHECKS: tuple[str, ...] = (GATE_INVARIANT, GATE_LEARNED, GATE_RELIEF)
# The route report's entry for the generated relief's corridor width p50 beside the reference relief's, both read
# by reference.measure_relief_corridor_width_world.
CORRIDOR_WIDTH_GATE = "relief_corridor_width_p50_world"
ALL_REACHED_KINDS: tuple[str, ...] = (route_profile.PLACE_BASE, route_profile.PLACE_CAPTURE,
                                      route_profile.PLACE_REINFORCEMENT, route_profile.PLACE_STRUCTURE)
MAX_HEAP_NEAR_SHARE_RATIO = 0.5
# A planned trail is painted this much wider than its learned painted width: ragged edges read about a fifth narrower
# (T4's Endor seeds, minor trails painted ~21% under plan).
TRAIL_PAINT_EDGE_LOSS_RATIO = 0.2
# The lanes carry the core along all their length: the census's main tier runs base to base over exit stubs and
# secondary trails too, so lanes painted to only the learned main share leave it short of that share.
LANE_CORE_SHARE_RATIO = 1.0
# The sidecar extra key naming the paths apply_layout stored last, so the next apply replaces them instead of adding a
# second set.
LAYOUT_PATHS_KEY = "agent_layout_paths_v1"
# Destinations are drawn at this radius for the destination novelty correlation.
DESTINATION_NOVELTY_RADIUS_WORLD = 200.0
# Shipped Endor's trails have ragged rims; a web's paint edge wanders this much (the path default is
# terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO).
TRAIL_WEB_EDGE_ROUGHNESS_RATIO = 0.6
# A ragged painted road keeps at least this half width everywhere (cap_edge_roughness): one vertex either side of its
# centreline, so its paint stays in one piece.
MIN_PAINTED_HALF_WIDTH_WORLD = shaping.CELL
# The busiest roads carry the core first, by tier (route_profile.ROUTE_TIERS: main, secondary, pad, minor).
CORE_ROUTE_ORDER: tuple[str, ...] = route_profile.ROUTE_TIERS
OVERLAY_SIZE_PX = 768
LIGHT_DIRECTION: tuple[float, float, float] = (-0.5, 0.5, 0.7)
SHADE_FLOOR_RATIO = 0.35
TERRAIN_TINT_RGB: tuple[int, int, int] = (150, 140, 110)
HIGH_TINT_RGB: tuple[int, int, int] = (210, 200, 185)
HIGH_TINT_RISE_WORLD = 250.0
LINE_SAMPLE_PX = 0.5
LANE_RADIUS_PX = 2
MARKER_RADIUS_PX = 6
SITE_RADIUS_PX = 9
OUTLINE_RADIUS_PX = 1
DESTINATION_RADIUS_PX = 4
OPAQUE_ALPHA = 255
COLOURS: dict[str, tuple[int, int, int]] = {
    "lane": (250, 220, 40), "branch": (255, 140, 30), "trail": (200, 160, 110), "base": (40, 230, 80), "capture": (240, 70, 230),
    "choke": (230, 40, 40), "separator": (60, 140, 255), "landmark": (60, 230, 230), "play": (255, 255, 255),
    "avoid": (120, 120, 120), "destination": (40, 120, 255), "unserved": (255, 255, 255),
    "reinforcement": (160, 90, 255)}

PLAN_PROPERTIES: dict[str, Any] = {
    "bases": {"type": "array", "minItems": TEAM_COUNT, "maxItems": TEAM_COUNT, "items": POINT,
              "description": "Team_00 then Team_01 base positions; default the placed team base markers."},
    "captures": {"type": "array", "items": POINT,
                 "description": "Capture positions; default the placed capture markers (place_marker kind capture). "
                                "Routes need captures: plan_layout refuses without any."},
    "reinforcements": {"type": "array", "items": POINT,
                       "description": "Reinforcement point positions; default the placed reinforcement markers "
                                      "(place_marker kind neutral_reinforcement). When the reference has reinforcement "
                                      "points, plan_layout refuses without any: trails serve them."},
    "lane_count": {"type": "integer", "minimum": 1, "maximum": layout_planner.MAX_LANE_COUNT,
                   "description": f"Base-to-base lanes; default {DEFAULT_LANE_COUNT}."},
    "choke_count": {"type": "integer", "minimum": 0, "maximum": MAX_CHOKE_COUNT,
                    "description": f"Chokes wanted; missing ones come back as flank hills to raise. Default {DEFAULT_CHOKE_COUNT}."},
    "seed": {"type": "integer"},
    "avoid": {"type": "array", "items": POLYGON,
              "description": "Polygons roads must avoid, such as landmark sites or lakes."},
    "trail_mesh": {"type": "boolean",
                   "description": "Add trails beyond the lanes. When the reference paints a trail network "
                                  "(purpose_profile.has_trail_network in the result), every trail leads somewhere: "
                                  "exit trails from each base exit, secondary trails to captures and reinforcement "
                                  "points (forking at a clearing), pad trails, joins to every clearing, spurs to "
                                  "ponds, overlooks, pockets, the rim and landmark sites in the learned mix, and "
                                  "shortcuts round a heap where two trails nearly touch, then rings round islands of "
                                  "heap or climb ground the size of the reference's cells, each closing a cell, until "
                                  "the learned junction or enclosed-cell density or trail share is reached "
                                  "(destinations in the result, each unserved one with the wall that blocked it; "
                                  "mesh_cells reports each island's ring or why it got none). "
                                  "Otherwise trails join captures and build pads, nearest pairs first, until roads "
                                  "cover trail_share_ratio. Default: the learned has_trail_network."},
    "family": {"type": "string", "enum": list(landmarks.FAMILIES),
               "description": "Learn the route profile from this planet family's shipped maps instead of the planet "
                              "reference."},
    "reference_map": {"type": "string",
                      "description": "Learn the route profile from this shipped land skirmish map (list_reference_maps) "
                                     "instead of the planet's own."},
    "trail_share_ratio": {"type": "number", "minimum": 0, "maximum": 1,
                          "description": "Trail mesh painted-share target; default the planet reference's measured "
                                         "trail_web_share (reference_profile), else "
                                         f"{layout_planner.TRAIL_SHARE_RATIO}. Omit it to use the learned value."},
    "trail_width": {"type": "number", "minimum": 1,
                    "description": "Carved trail width; pass the apply_layout width. The share is measured at the "
                                   f"width {TRAIL_RECIPE} paints, {paths.PRESETS[TRAIL_RECIPE].texture_width:g}/"
                                   f"{paths.PRESETS[TRAIL_RECIPE].width:g} of it. Default: for a trail network the "
                                   "width that paints the learned main-tier width (purpose_profile."
                                   "tier_width_p50_world), else "
                                   f"{layout_planner.DEFAULT_TRAIL_WIDTH_WORLD:g}. Each other tier is carved at its "
                                   "learned width over the main tier's."}}


@dataclass(frozen=True)
class TrailShareTarget:
    ratio: float
    source: str  # TRAIL_SHARE_SOURCE_ARGUMENT, TRAIL_SHARE_SOURCE_DEFAULT or the reference map path


# Trail web shares measured on shipped references per game install and (planet, map side); None records a reference
# without a web. Never serialized.
_LEARNED_TRAIL_SHARES: WeakKeyDictionary[GameData, dict[tuple[str, str, float], TrailShareTarget | None]] = (
    WeakKeyDictionary())

# Base approach count ranges measured on shipped references per game install and reference map path; None records
# a reference without bases. apply_layout fills it in its prepare step, because a reference map cannot be opened
# inside the tool's undo step. Never serialized.
_REFERENCE_APPROACH_RANGES: WeakKeyDictionary[GameData, dict[str, tuple[int, int] | None]] = WeakKeyDictionary()

# Shares of open web cells (read_learned_open_cell_share) measured on shipped references per game install and
# reference map path; filled in apply_layout's prepare step like the approach ranges. Never serialized.
_REFERENCE_OPEN_CELL_SHARES: WeakKeyDictionary[GameData, dict[str, float]] = WeakKeyDictionary()


def calculate_painted_width_world(recipe_name: str, carved_width_world: float) -> float:
    """The width a road recipe paints for a carved width, in the preset's texture_width to width proportion."""
    preset: paths.Recipe = ROAD_RECIPE_PRESETS[recipe_name]
    return carved_width_world * preset.texture_width / preset.width


def read_learned_trail_share(context: AgentContext) -> TrailShareTarget | None:
    """The trail_web_share of the planet's shipped skirmish map, picked as compare_to_census picks it; None without
    a game, a planet reference or a trail web on it."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    if context.game is None or not planet:
        return None
    side_world: float = (max(context.document.heights.shape) - 1) * shaping.CELL
    learned: dict[tuple[str, str, float], TrailShareTarget | None] = _LEARNED_TRAIL_SHARES.setdefault(context.game.data, {})
    role: str = layer_profiles.read_document_role(context.document)
    key: tuple[str, str, float] = (role, planet.casefold(), side_world)
    if key not in learned:
        found: tuple[str, MapDocument] | None = open_planet_reference(
            context.game, planet, role, side_world=side_world)
        share: float = reference.measure_trail_web_share(found[1]) if found is not None else 0.0
        learned[key] = TrailShareTarget(share, found[0]) if found is not None and share > 0 else None
    return learned[key]


def choose_trail_share(context: AgentContext, arguments: PlanLayoutArguments | ApplyLayoutArguments,
                       is_trail_mesh: bool) -> TrailShareTarget:
    """trail_share_ratio if passed; else, for a trail mesh, the learned reference share; else the fallback."""
    if "trail_share_ratio" in arguments:
        return TrailShareTarget(float(arguments["trail_share_ratio"]), TRAIL_SHARE_SOURCE_ARGUMENT)
    learned: TrailShareTarget | None = read_learned_trail_share(context) if is_trail_mesh else None
    return learned or TrailShareTarget(layout_planner.TRAIL_SHARE_RATIO, TRAIL_SHARE_SOURCE_DEFAULT)


@dataclass(frozen=True)
class LearnedRoutes:
    profile: RouteProfile
    source: str  # read_layer_targets' label: the planet reference map, the family pool or the cohort
    # What the reference's routes serve; None when its rows were measured without a template provider.
    purpose: PurposeProfile | None = None


def _find_nearest_web_member(pool: layer_profiles.FamilyLayerTargets) -> layer_profiles.LayerProfiles | None:
    """The pool member with a trail web nearest the pool's median trail share; None when the median map has none."""
    share_target: layer_profiles.FieldTarget | None = pool.fields.get("route_trail_share")
    if share_target is None or share_target.median == 0:
        return None
    webs: list[layer_profiles.LayerProfiles] = [profile for profile in pool.profiles
                                                if profile.routes is not None and profile.routes.trail_share > 0]
    return min(webs, key=lambda profile: abs(profile.routes.trail_share - share_target.median))


def pool_route_profile(pool: layer_profiles.FamilyLayerTargets) -> RouteProfile:
    """The pool's median route layer: no web when the median map has none. Fields without a median (cell sizes, the
    core texture, loops) come from the member with a web nearest the median trail share."""
    nearest: layer_profiles.LayerProfiles | None = _find_nearest_web_member(pool)
    if nearest is None:
        return NO_ROUTE_PROFILE
    medians: dict[str, float] = {name: pool.fields[f"route_{name}"].median for name in POOLED_ROUTE_FIELDS}
    return replace(nearest.routes, **medians)


def pool_purpose_profile(pool: layer_profiles.FamilyLayerTargets) -> PurposeProfile | None:
    """The purpose profile of the pool member pool_route_profile takes its web from; None without a web."""
    nearest: layer_profiles.LayerProfiles | None = _find_nearest_web_member(pool)
    return nearest.route_purpose if nearest is not None else None


def read_learned_routes(context: AgentContext,
                        arguments: PlanLayoutArguments | PlanMarkersArguments | ApplyLayoutArguments) -> LearnedRoutes:
    """The planet reference's route and purpose profiles, else the family (or cohort) pool's; see
    read_layer_targets."""
    targets: layer_profiles.LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(context, arguments.get("family"),
                                                        arguments.get("reference_map"))
    if targets.reference is None:
        assert targets.pool is not None, "layer targets without a reference carry a pool"
        return LearnedRoutes(pool_route_profile(targets.pool), source, pool_purpose_profile(targets.pool))
    return LearnedRoutes(targets.reference.routes or NO_ROUTE_PROFILE, source, targets.reference.route_purpose)


def read_session_places(context: AgentContext) -> tuple[layout_planner.Place, ...]:
    """The session map's own places a trail can serve (reference.read_destination_map): every kind
    layout_planner.SERVED_PLACE_KINDS names, read from its relief, water and edge, a rim exit, overlook, pocket or
    clearing only where its planning cell can be served (_can_serve_at_planning_cell), and no clearing on a recorded
    base plate or district area."""
    document: MapDocument = context.document
    destination_map: route_profile.DestinationMap = reference.read_destination_map(
        document, context.provider, reference.find_corridor_skeleton(document))
    road_ground: np.ndarray = layout_planner.find_open_road_ground(slope_rule.slope_plane(document.heights),
                                                                   reference.build_playable_mask(document),
                                                                   tools_water.rasterize_pond_keep_off(document))
    plates: np.ndarray = reference.protected_plate_mask(document)
    places: list[layout_planner.Place] = []
    for item in destination_map.destinations:
        position: tuple[float, float] = (float(item.position_world[0]), float(item.position_world[1]))
        if item.kind not in layout_planner.SERVED_PLACE_KINDS:
            continue
        # A recorded plate's flat pan reads as a clearing, but a trail ending there climbs its rim.
        is_on_plate: bool = bool(plates[round(position[1] / shaping.CELL), round(position[0] / shaping.CELL)])
        if item.kind == route_profile.PLACE_CLEARING and is_on_plate:
            continue
        # A pocket's spur end lands up to a vertex aside, so its planning cell must read as the pocket that far round.
        side_tolerance_vertices: int = (layout_planner.POCKET_TIP_SIDE_TOLERANCE_VERTICES
                                        if item.kind == route_profile.PLACE_POCKET else 0)
        if item.kind in CELL_CHECKED_PLACE_KINDS and not _can_serve_at_planning_cell(
                destination_map.serves_masks[item.kind], road_ground, position, side_tolerance_vertices):
            continue
        places.append(layout_planner.Place(item.kind, position, float(item.reach_world)))
    return tuple(places)


def _can_serve_at_planning_cell(serves: np.ndarray, road_ground: np.ndarray, position: tuple[float, float],
                                side_tolerance_vertices: int) -> bool:
    """A road ends on a 40-unit planning cell; a place whose planning cell does not read as the place (its census
    label at the cell's vertex and every vertex within side_tolerance_vertices of it) or lies off the open road
    ground (layout_planner.find_open_road_ground) cannot be served. Endor seed 1 offered two rim exits in pockets the
    climb limit and the playable edge close."""
    cell: layout_planner.Cell = layout_planner.to_cell(position, road_ground.shape)
    cell_world: layout_planner.Point = layout_planner.to_world(cell)
    vertex: tuple[int, int] = (min(round(cell_world[1] / shaping.CELL), serves.shape[0] - 1),
                               min(round(cell_world[0] / shaping.CELL), serves.shape[1] - 1))
    nearby: np.ndarray = serves[max(vertex[0] - side_tolerance_vertices, 0):vertex[0] + side_tolerance_vertices + 1,
                                max(vertex[1] - side_tolerance_vertices, 0):vertex[1] + side_tolerance_vertices + 1]
    return bool(nearby.all()) and bool(road_ground[cell])


def _read_marker_positions(report: gameplay.MarkerReport, kind: gameplay.Kind) -> list[tuple[float, float]]:
    return [(float(row.position[0]), float(row.position[1])) for row in report.rows if row.kind is kind]


def _require_route_markers(captures: list[tuple[float, float]], reinforcements: list[tuple[float, float]],
                           purpose: PurposeProfile | None) -> None:
    """Routes lead to the captures and reinforcement points, so those exist before routes."""
    if not captures:
        raise AgentToolError("plan_layout needs capture points before routes: choose fair ones with plan_markers, "
                             "place them with place_marker (kind capture), or pass captures")
    has_learned_reinforcements: bool = (purpose is not None
                                        and purpose.destination_counts.get(route_profile.PLACE_REINFORCEMENT, 0) > 0)
    if has_learned_reinforcements and not reinforcements:
        raise AgentToolError("plan_layout needs reinforcement points before routes (the reference has "
                             f"{purpose.destination_counts[route_profile.PLACE_REINFORCEMENT]}): choose them with "
                             "plan_markers, place them with place_marker (kind neutral_reinforcement), or pass "
                             "reinforcements")


def read_bases(arguments: PlanLayoutArguments | PlanMarkersArguments | ApplyLayoutArguments,
               report: gameplay.MarkerReport | None, tool_name: str) -> list[tuple[float, float]]:
    """The bases argument, else each team's placed base marker; refuses without exactly TEAM_COUNT."""
    bases: list[tuple[float, float]] = [tuple(point) for point in arguments.get("bases", ())]
    if report is not None and not bases:
        bases = read_placed_bases(report)
    if len(bases) != TEAM_COUNT:
        raise AgentToolError(f"{tool_name} needs exactly {TEAM_COUNT} bases; found {len(bases)}. "
                             "Pass bases or place Team_00 and Team_01 base markers first")
    return bases


def read_placed_bases(report: gameplay.MarkerReport) -> list[tuple[float, float]]:
    """Each team's placed base marker, by team."""
    team_bases: dict[int, tuple[float, float]] = {}
    for row in report.rows:
        # A team's first base marker in file order is its start, as balance_report reads it.
        if row.kind is gameplay.Kind.START and row.team is not None:
            team_bases.setdefault(row.team, (float(row.position[0]), float(row.position[1])))
    return [team_bases[team] for team in sorted(team_bases)]


def describe_what_if_bases(context: AgentContext, arguments: PlanMarkersArguments) -> str | None:
    """A warning when plan_markers' bases argument stands apart from the placed base markers (the
    agent moved bases through it after relief): its markers are a what-if, and the bases stay where the relief backed
    them. None without the argument or without both bases placed, when there is nothing to differ from."""
    if "bases" not in arguments:
        return None
    placed: list[tuple[float, float]] = read_placed_bases(gameplay.marker_report(context.document, context.provider))
    if len(placed) != TEAM_COUNT:
        return None
    asked: list[tuple[float, float]] = [tuple(point) for point in arguments["bases"]]
    if all(math.dist(first, second) <= WHAT_IF_BASE_TOLERANCE_WORLD for first, second in zip(asked, placed)):
        return None
    return (f"bases {[[round(value) for value in point] for point in asked]} differ from the placed base markers "
            f"{[[round(value) for value in point] for point in placed]}: these markers are a what-if for bases that "
            "are not there. The bases stay where the relief backed them, and plan_layout and apply_layout read the "
            "placed markers; omit bases to choose markers for them")


def read_layout_approach_range(context: AgentContext, source: str) -> tuple[int, int] | None:
    """Use the selected reference's physical base openings, rather than branches in its corridor skeleton."""
    map_path: str | None = _read_reference_map_path(source)
    if context.game is None or map_path is None:
        # A family pool or a session without game data has no physical base measurement; use its purpose profile.
        return None
    measured_ranges: dict[str, tuple[int, int] | None] = _REFERENCE_APPROACH_RANGES.setdefault(context.game.data, {})
    if map_path not in measured_ranges:
        document: MapDocument | None = _open_reference_map(context, source)
        assert document is not None, "a reference map path with a game opens"
        stock: headless.Game = reference.stock_context(context.game)
        measured: playability.PlayabilityMeasurement = playability.measure_playability(
            document, headless.provider_for(document, stock))
        counts: list[int] = [base.approach_count for base in measured.bases]
        measured_ranges[map_path] = (min(counts), max(counts)) if counts else None
    return measured_ranges[map_path]


def read_exit_spacing_world(context: AgentContext) -> float:
    """How far apart a base's exits stand along the approach ring (LayoutRequest.exit_spacing_world): the planet
    reference's median opening plus its narrow (10th percentile) separator, the spacing base_separators seats its heaps
    at, so a separator fits between every two exit roads."""
    planet: str = str(fields.read_value(context.document, "map.planet_name") or "")
    separation: base_separators.BaseSeparation = base_separators.read_base_separation(context, planet)
    return separation.opening_width_p50_world + separation.separator_width_p10_world


def read_learned_open_cell_share(context: AgentContext, source: str) -> float:
    """The planet reference's share of web cells that hold no rough ground (measure_reference_open_cell_share), which
    the mesh pass may close; 0 for a family pool or without a game, so the pass then closes no open cell."""
    map_path: str | None = _read_reference_map_path(source)
    if context.game is None or map_path is None:
        return 0.0
    shares: dict[str, float] = _REFERENCE_OPEN_CELL_SHARES.setdefault(context.game.data, {})
    if map_path not in shares:
        document: MapDocument | None = _open_reference_map(context, source)
        assert document is not None, "a reference map path with a game opens"
        shares[map_path] = measure_reference_open_cell_share(document)
    return shares[map_path]


def measure_reference_open_cell_share(document: MapDocument) -> float:
    """layout_planner.measure_open_cell_share on a map's painted trail web, reading heap (outcrop) ground, slopes from
    the rolling slope up and woods (InfantryOnly passability) as rough: the ground the planner's mesh pass reads as
    rough (layout_planner._build_rough_mask)."""
    playable: np.ndarray = reference.build_playable_mask(document)
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    is_steep: np.ndarray = slope_rule.slope_plane(document.heights) >= relief_profile.ROLLING_SLOPE_MIN_DEGREES
    woods: np.ndarray = np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE
    rough: np.ndarray = relief_profile.find_outcrops(heights_world, playable) | is_steep | woods
    return layout_planner.measure_open_cell_share(playable, reference.find_trail_network(document), rough,
                                                  shaping.CELL)


def prepare_layout_reference(context: AgentContext, arguments: ApplyLayoutArguments) -> None:
    """Measure the reference's base approaches, ring widths and open-cell share before apply_layout's undo step
    opens."""
    source: str = read_learned_routes(context, arguments).source
    read_layout_approach_range(context, source)
    read_exit_spacing_world(context)
    read_learned_open_cell_share(context, source)


def read_layout_request(context: AgentContext,
                        arguments: PlanLayoutArguments | ApplyLayoutArguments) -> layout_planner.LayoutRequest:
    report: gameplay.MarkerReport | None = None
    learned_routes: LearnedRoutes = read_learned_routes(context, arguments)
    learned: RouteProfile = learned_routes.profile
    purpose: PurposeProfile | None = learned_routes.purpose
    has_network: bool = purpose is not None and purpose.has_trail_network
    # A reference that paints a trail network gets purpose routes; trail_mesh overrides the learned choice.
    is_trail_mesh: bool = bool(arguments.get("trail_mesh", has_network))
    is_web: bool = is_trail_mesh and has_network
    if "bases" not in arguments or "captures" not in arguments or "reinforcements" not in arguments or is_trail_mesh:
        report = gameplay.marker_report(context.document, context.provider)
    bases: list[tuple[float, float]] = read_bases(arguments, report, "plan_layout")
    captures: list[tuple[float, float]] = [tuple(point) for point in arguments.get("captures", ())]
    if report is not None and "captures" not in arguments:
        captures = _read_marker_positions(report, gameplay.Kind.CAPTURE)
    reinforcements: list[tuple[float, float]] = [tuple(point) for point in arguments.get("reinforcements", ())]
    if report is not None and "reinforcements" not in arguments:
        reinforcements = _read_marker_positions(report, gameplay.Kind.REINFORCEMENT)
    _require_route_markers(captures, reinforcements, purpose)
    avoid: tuple[tuple[tuple[float, float], ...], ...] = tuple(
        tuple((float(x), float(y)) for x, y in polygon) for polygon in arguments.get("avoid", ()))
    pads: tuple[tuple[float, float], ...] = ()
    if is_trail_mesh and report is not None:
        pads = tuple((float(row.position[0]), float(row.position[1])) for row in report.rows if row.kind is gameplay.Kind.PAD)
    painted_width_world: float = calculate_painted_width_world(
        TRAIL_RECIPE, arguments.get("trail_width", layout_planner.DEFAULT_TRAIL_WIDTH_WORLD))
    if is_web and "trail_width" not in arguments:
        painted_width_world = _choose_main_painted_width_world(learned, purpose)
    return layout_planner.LayoutRequest(
        (bases[0], bases[1]), tuple(captures), arguments.get("lane_count", DEFAULT_LANE_COUNT),
        arguments.get("choke_count", DEFAULT_CHOKE_COUNT), arguments.get("seed", DEFAULT_SEED), avoid,
        is_trail_mesh=is_trail_mesh, pads=pads,
        trail_share_ratio=choose_trail_share(context, arguments, is_trail_mesh).ratio,
        trail_width_world=painted_width_world, route_profile=learned if is_web else None,
        reinforcements=tuple(reinforcements), destinations=read_session_places(context) if is_web else (),
        purpose_profile=purpose if is_web else None,
        approach_count_range=read_layout_approach_range(context, learned_routes.source) if is_web else None,
        exit_spacing_world=read_exit_spacing_world(context) if is_web else None,
        open_cell_share=read_learned_open_cell_share(context, learned_routes.source) if is_web else 0.0)


def _choose_main_painted_width_world(learned: RouteProfile, purpose: PurposeProfile | None) -> float:
    """The width the main tier is planned at: its learned painted width, widened by TRAIL_PAINT_EDGE_LOSS_RATIO; the
    learned p90 width without a tier table."""
    if purpose is None or route_profile.TIER_MAIN not in purpose.tier_width_p50_world:
        return learned.width_p90_world
    widest_world: float = max(purpose.tier_width_p50_world.values())
    return widest_world / (1.0 - TRAIL_PAINT_EDGE_LOSS_RATIO)


def read_terrain(document: MapDocument, request: layout_planner.LayoutRequest) -> layout_planner.Terrain:
    """The planner's view of the map; every road keeps off recorded ponds, crosses water only on recorded bridges and
    follows the valleys shape_reference_relief generated, and a trail web also reads the heaps."""
    play_mask: np.ndarray = read_play_rect(document)[1]
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    heap_mask: np.ndarray | None = (relief_profile.find_outcrops(heights_world, play_mask)
                                    if layout_planner.is_trail_web(request) else None)
    water_mask: np.ndarray = river_crossings.rasterize_water(document)
    from .tools_canyon import read_canyon_valley_skeleton  # deferred: tools_canyon imports tools_terrain

    canyon_valleys: np.ndarray = read_canyon_valley_skeleton(document)
    valley_skeleton: np.ndarray | None = read_generated_valley_skeleton(document)
    if canyon_valleys.any():
        valley_skeleton = canyon_valleys if valley_skeleton is None else valley_skeleton | canyon_valleys
    return layout_planner.Terrain(heights_world, slope_rule.slope_plane(document.heights), play_mask,
                                  float(np.median(heights_world[play_mask])),
                                  tools_water.rasterize_pond_keep_off(document), heap_mask,
                                  read_generated_heaps(document), valley_skeleton,
                                  water_mask, water_mask | river_crossings.rasterize_channel_beds(document),
                                  river_crossings.list_planner_crossings(document),
                                  playability.rasterize_channel_reach(document,
                                                                      playability.CHANNEL_LIP_CLEARANCE_BANKS),
                                  (reference.read_pocket_ground(document)
                                   if layout_planner.is_trail_web(request) else None),
                                  np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE,
                                  held_mask=read_choke_held_ground(document))


def read_choke_held_ground(document: MapDocument) -> np.ndarray:
    """The ground a choke flank hill keeps off: what relief edits hold (read_kept_ground: plates, stored corridors,
    separators, the frame footprint) and what roads keep (bridge decks, their approach pads and water). an earlier desert test:
    three of four flanks fell on a stored corridor, and shape_landform moved them by 3 vertices or none."""
    return read_kept_ground(document) | river_crossings.rasterize_route_holds(document).held_ground


def with_planned_woods(context: AgentContext, arguments: PlanLayoutArguments,
                      terrain: layout_planner.Terrain) -> layout_planner.Terrain:
    """terrain with the ground close_forest_ground will close (forest-eligible ground off the markers' keep-open
    discs) and the learned road shoulder, while the map holds no forest yet and the reference closes some (a review
    gap 2: routes are planned before the forest, so the woods read empty and no connector round them counted)."""
    from . import tools_forest  # deferred: tools_forest imports tools_layout

    if terrain.woods_mask is not None and terrain.woods_mask.any():
        return terrain
    # The profile alone, as tools_forest.read_learned_forest reads it: its approach range and separators open and
    # measure the reference map, which the woods to come do not need.
    targets: layer_profiles.LayerTargets
    targets, _ = layer_profiles.read_layer_targets(context, arguments.get("family"), arguments.get("reference_map"))
    profile: forest_ground.ForestProfile = layer_profiles.choose_forest_profile(targets)
    if forest_ground.choose_forest_mode(profile) == forest_ground.FOREST_MODE_NONE:
        return terrain
    # The plan's seed draws the road shoulder round any trail web already painted, which the forest keeps open.
    places: tools_forest.ForestPlaces = tools_forest.read_forest_places(
        context, profile, np.random.default_rng(arguments.get("seed", DEFAULT_SEED)))
    planned_woods: np.ndarray = tools_forest.find_eligible_ground(context, profile) & ~places.keep_open
    return replace(terrain, planned_woods_mask=planned_woods, planned_woods_shoulder_world=profile.shoulder_p50_world)


def _round_points(points: tuple[tuple[float, float], ...]) -> list[list[int]]:
    return [[round(x), round(y)] for x, y in points]


def describe_destinations(plan: layout_planner.LayoutPlan) -> list[dict[str, object]]:
    """Every planned destination with whether a route serves it, and an unserved one with the wall that kept trails
    from it (layout_planner.describe_unserved_wall); exits carry their base and bearing."""
    walls: dict[layout_planner.PlannedDestination, str] = dict(zip(plan.unserved, plan.unserved_walls))
    described: list[dict[str, object]] = []
    for destination in plan.destinations:
        row: dict[str, object] = {"kind": destination.kind,
                                  "position": [round(value) for value in destination.position],
                                  "role": destination.role, "is_served": destination not in walls}
        if destination in walls:
            row["blocked_by"] = walls[destination]
        if destination.role == layout_planner.ROLE_EXIT:
            row.update(base=destination.base_index, bearing_degrees=round(destination.bearing_degrees))
        described.append(row)
    return described


def describe_plan(plan: layout_planner.LayoutPlan) -> dict[str, object]:
    routes: list[dict[str, object]] = [{"kind": route.kind, "tier": route.tier, "points": _round_points(route.points),
                                        "length_world_units": round(route.length_world), "ends_at": route.ends_at}
                                       for route in plan.routes]
    separators: list[dict[str, object]] = []
    suggestions: list[dict[str, object]] = []
    for separator in plan.separators:
        separators.append({"lanes": list(separator.lanes), "is_landform": separator.is_landform,
                           "obstacle_area_square_world_units": round(separator.obstacle_area_square_world)})
        if not separator.is_landform:
            suggestions.append({"tool": "shape_landform", "reason": f"{SEPARATE_LANES_REASON} {list(separator.lanes)}",
                                "arguments": {"kind": "ridges", "points": _round_points(separator.suggested_points),
                                              "width": round(separator.suggested_width_world),
                                              "amplitude": layout_planner.SEPARATOR_AMPLITUDE_WORLD,
                                              "feature_scale": layout_planner.SEPARATOR_FEATURE_SCALE_WORLD}})
    chokes: list[dict[str, object]] = []
    for choke in plan.chokes:
        chokes.append({"lane": choke.lane, "is_proposed": choke.is_proposed, "centre": [round(value) for value in choke.centre],
                       "width_world_units": round(choke.width_world), "polygon": _round_points(choke.polygon),
                       "deck_id": choke.deck_id})
        # A heap, not hills: hills noise filled the flank's box and stood as a flat-topped block.
        suggestions.extend({"tool": "shape_landform", "reason": f"choke flank on lane {choke.lane}",
                            "arguments": {"kind": HEAP_KIND, "polygon": _round_points(flank),
                                          "amplitude": layout_planner.CHOKE_FLANK_AMPLITUDE_WORLD,
                                          "feature_scale": layout_planner.CHOKE_FLANK_WIDTH_WORLD}}
                           for flank in choke.flank_polygons)
    balance_rows: list[dict[str, object]] = [
        {"capture": [round(value) for value in row.capture],
         "team_distances_world_units": [None if math.isinf(value) else round(value) for value in row.team_distances_world]}
        for row in plan.capture_balance]
    checks: dict[str, object] = asdict(plan.checks)
    checks["loop_problems"] = list(plan.checks.loop_problems)
    checks["balance_spread_ratio"] = (None if math.isinf(plan.checks.balance_spread_ratio)
                                      else round(plan.checks.balance_spread_ratio, 3))
    checks["mirror_ratio"] = round(plan.checks.mirror_ratio, 3)
    checks["balance_tolerance_ratio"] = layout_planner.BALANCE_TOLERANCE_RATIO
    checks["max_apply_balance_spread_ratio"] = MAX_APPLY_BALANCE_SPREAD_RATIO
    # apply_layout's own balance refusal, read before applying (an infinite spread is an unreached capture).
    checks["unreachable_captures"] = list_unreachable_captures(plan)
    checks["is_under_apply_limit"] = plan.checks.balance_spread_ratio < MAX_APPLY_BALANCE_SPREAD_RATIO
    checks["max_mirror_ratio"] = layout_planner.MAX_MIRROR_RATIO
    return {"routes": routes, "separators": separators, "chokes": chokes,
            "landmark_sites": [{"centre": [round(x), round(y)], "radius_world_units": layout_planner.LANDMARK_RADIUS_WORLD}
                               for x, y in plan.landmark_sites],
            "capture_balance": balance_rows, "checks": checks, "suggested_landforms": suggestions,
            "trail_share_ratio": round(plan.trail_share_ratio, 3),
            "trail_web": asdict(plan.network_shape) if plan.network_shape is not None else None,
            "mesh_cells": asdict(plan.mesh) if plan.mesh is not None else None,
            "destinations": describe_destinations(plan),
            "crossings": [{"route": route_crossing.route_index, "kind": plan.routes[route_crossing.route_index].kind,
                           "deck_id": route_crossing.crossing.deck_id, "ford_path": route_crossing.crossing.ford_path}
                          for route_crossing in plan.crossings],
            "is_split_by_channel": plan.is_split_by_channel,
            "attempts": plan.attempts, "warnings": list(plan.warnings)}


def list_failed_rules(plan: layout_planner.LayoutPlan, *, for_application: bool = False) -> list[str]:
    checks: layout_planner.LayoutChecks = plan.checks
    failed: list[str] = list(checks.loop_problems)
    if not checks.has_capture_lane:
        failed.append("no lane ends at a capture")
    if not checks.is_balanced:
        if for_application:
            failed.append(f"Team distance spread {checks.balance_spread_ratio:.1%} is under the "
                          f"{MAX_APPLY_BALANCE_SPREAD_RATIO:.0%} apply limit; fix the remainder with pad placement")
        else:
            failed.append(describe_plan_spread(plan))
    if not checks.is_mirror_free:
        failed.append(f"road network mirrors itself ({checks.mirror_ratio:.0%} of road cells match)")
    return failed + list(plan.warnings)


def list_cell_density_warnings(plan: layout_planner.LayoutPlan, terrain: layout_planner.Terrain,
                               learned: RouteProfile | None) -> list[str]:
    """A warning while the planned trail web encloses fewer cells per playable km2 than the reference's range allows
    (census.REFERENCE_DEPARTURE_FACTOR_RATIO under the learned density), with the islands ringed and why the others
    got no ring."""
    if plan.network_shape is None or plan.mesh is None or learned is None:
        return []
    playable_km2: float = (float(np.count_nonzero(terrain.play_mask)) * shaping.CELL ** 2
                           / route_profile.SQUARE_KILOMETRE_SQUARE_WORLD)
    cells_per_km2: float = plan.network_shape.cell_count / playable_km2
    lower_per_km2: float = learned.enclosed_cells_per_km2 / census.REFERENCE_DEPARTURE_FACTOR_RATIO
    if cells_per_km2 >= lower_per_km2:
        return []
    reason_counts: Counter[str] = Counter(item.outcome for item in plan.mesh.outcomes
                                          if item.outcome != layout_planner.MESH_ADDED)
    reasons: str = ", ".join(f"{count} {reason.replace('_', ' ')}" for reason, count in sorted(reason_counts.items()))
    return [f"The trail web encloses {plan.network_shape.cell_count} cells ({cells_per_km2:.3f} per km2), under the "
            f"reference's range from {lower_per_km2:.3f}; {plan.mesh.added_count} islands ringed, "
            f"{len(plan.mesh.oversize_island_hectares)} too large to ring, islands without a ring: "
            f"{reasons or 'none'} (mesh_cells.outcomes). Open ground round heaps off climbs and pond bands, or reseed"]


def list_unreachable_captures(plan: layout_planner.LayoutPlan) -> list[list[int]]:
    """The captures no planned road reaches (an infinite team distance), rounded as the tool output shows them."""
    return [[round(value) for value in row.capture] for row in plan.capture_balance
            if math.isinf(max(row.team_distances_world))]


def describe_plan_spread(plan: layout_planner.LayoutPlan) -> str:
    """plan_layout's warning for an unbalanced plan, judged as apply_layout will judge it, so the agent replans
    before applying: an unreached capture or a spread at the apply limit is refused, a smaller one only warned."""
    spread_ratio: float = plan.checks.balance_spread_ratio
    unreachable: list[list[int]] = list_unreachable_captures(plan)
    if unreachable:
        return (f"apply_layout will refuse this plan: no road reaches the capture(s) at {unreachable}; move them "
                "onto open ground or choose captures again with plan_markers")
    if spread_ratio >= MAX_APPLY_BALANCE_SPREAD_RATIO:
        return (f"apply_layout will refuse this plan: team distance spread {spread_ratio:.1%} is not under the "
                f"{MAX_APPLY_BALANCE_SPREAD_RATIO:.0%} apply limit; reseed plan_layout or choose captures again "
                "with plan_markers")
    return (f"team distances to captures differ by {spread_ratio:.1%}, above "
            f"{layout_planner.BALANCE_TOLERANCE_RATIO:.0%} (apply_layout accepts it under the "
            f"{MAX_APPLY_BALANCE_SPREAD_RATIO:.0%} apply limit with a pad-placement warning); move captures toward "
            "fairness")


def shade_terrain(document: MapDocument, size_px: int) -> np.ndarray:
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    rows: np.ndarray = np.linspace(heights_world.shape[0] - 1, 0, size_px).round().astype(int)
    cols: np.ndarray = np.linspace(0, heights_world.shape[1] - 1, size_px).round().astype(int)
    gradient_y: np.ndarray
    gradient_x: np.ndarray
    gradient_y, gradient_x = np.gradient(heights_world, shaping.CELL)
    normals: np.ndarray = np.stack((-gradient_x, -gradient_y, np.ones_like(gradient_x)))
    normals /= np.linalg.norm(normals, axis=0)
    light: np.ndarray = np.asarray(LIGHT_DIRECTION) / np.linalg.norm(LIGHT_DIRECTION)
    shade: np.ndarray = np.clip(np.tensordot(light, normals, axes=1), SHADE_FLOOR_RATIO, 1.0)[np.ix_(rows, cols)]
    rise_ratio: np.ndarray = np.clip((heights_world - np.median(heights_world)) / HIGH_TINT_RISE_WORLD, 0, 1)[np.ix_(rows, cols)]
    tint: np.ndarray = (np.asarray(TERRAIN_TINT_RGB) * (1 - rise_ratio[..., None])
                        + np.asarray(HIGH_TINT_RGB) * rise_ratio[..., None])
    image: np.ndarray = np.full((size_px, size_px, 4), OPAQUE_ALPHA, dtype=np.uint8)
    image[..., :3] = np.clip(tint * shade[..., None], 0, OPAQUE_ALPHA).astype(np.uint8)
    return image


class OverlayCanvas:
    """World-to-pixel drawing on a top-down image with y up, as the agent top views show the map."""

    def __init__(self, image: np.ndarray, extent_world: tuple[float, float]) -> None:
        self.image: np.ndarray = image
        self.size_px: int = image.shape[0]
        self.extent_world: tuple[float, float] = extent_world

    def to_pixel(self, point: tuple[float, float]) -> tuple[float, float]:
        column_px: float = point[0] / self.extent_world[0] * (self.size_px - 1)
        row_px: float = (self.size_px - 1) - point[1] / self.extent_world[1] * (self.size_px - 1)
        return column_px, row_px

    def draw_disc(self, point: tuple[float, float], radius_px: int, colour: tuple[int, int, int]) -> None:
        column_px, row_px = self.to_pixel(point)
        row: int = round(row_px)
        column: int = round(column_px)
        self.image[max(0, row - radius_px):row + radius_px + 1, max(0, column - radius_px):column + radius_px + 1, :3] = colour

    def draw_polyline(self, points: tuple[tuple[float, float], ...], radius_px: int, colour: tuple[int, int, int],
                      *, closed: bool = False) -> None:
        corners: list[tuple[float, float]] = list(points) + ([points[0]] if closed and points else [])
        for start, end in zip(corners, corners[1:]):
            start_px: np.ndarray = np.asarray(self.to_pixel(start))
            end_px: np.ndarray = np.asarray(self.to_pixel(end))
            steps: int = max(1, int(np.linalg.norm(end_px - start_px) / LINE_SAMPLE_PX))
            for ratio in np.linspace(0.0, 1.0, steps + 1):
                column_px, row_px = start_px + (end_px - start_px) * ratio
                row: int = round(row_px)
                column: int = round(column_px)
                self.image[max(0, row - radius_px):row + radius_px + 1,
                           max(0, column - radius_px):column + radius_px + 1, :3] = colour


def render_plan_overlay(document: MapDocument, request: layout_planner.LayoutRequest,
                        plan: layout_planner.LayoutPlan) -> RenderedImage:
    extent_world: tuple[float, float] = ((document.heights.shape[1] - 1) * shaping.CELL,
                                         (document.heights.shape[0] - 1) * shaping.CELL)
    canvas: OverlayCanvas = OverlayCanvas(shade_terrain(document, OVERLAY_SIZE_PX), extent_world)
    play: frame_builder.PlayRect = read_play_rect(document)[0]
    canvas.draw_polyline(((play.min_x, play.min_y), (play.max_x, play.min_y), (play.max_x, play.max_y),
                          (play.min_x, play.max_y)), OUTLINE_RADIUS_PX, COLOURS["play"], closed=True)
    for polygon in request.avoid:
        canvas.draw_polyline(polygon, OUTLINE_RADIUS_PX, COLOURS["avoid"], closed=True)
    for separator in plan.separators:
        if separator.suggested_points:
            canvas.draw_polyline(separator.suggested_points, LANE_RADIUS_PX, COLOURS["separator"])
    for choke in plan.chokes:
        canvas.draw_polyline(choke.polygon, OUTLINE_RADIUS_PX, COLOURS["choke"], closed=True)
        for flank in choke.flank_polygons:
            canvas.draw_polyline(flank, OUTLINE_RADIUS_PX, COLOURS["choke"], closed=True)
    for route in plan.routes:
        canvas.draw_polyline(route.points, LANE_RADIUS_PX, COLOURS[route.kind])
    for site in plan.landmark_sites:
        canvas.draw_disc(site, SITE_RADIUS_PX, COLOURS["landmark"])
    unserved: set[layout_planner.PlannedDestination] = set(plan.unserved)
    for destination in plan.destinations:
        if destination.role != layout_planner.ROLE_OPTIONAL or destination in unserved:
            canvas.draw_disc(destination.position, DESTINATION_RADIUS_PX,
                             COLOURS["unserved" if destination in unserved else "destination"])
    for base in request.bases:
        canvas.draw_disc(base, MARKER_RADIUS_PX, COLOURS["base"])
    for capture in request.captures:
        canvas.draw_disc(capture, MARKER_RADIUS_PX, COLOURS["capture"])
    for reinforcement in request.reinforcements:
        canvas.draw_disc(reinforcement, MARKER_RADIUS_PX, COLOURS["reinforcement"])
    caption: str = ("Layout plan: yellow lanes, orange secondary trails, tan trails, green bases, magenta captures, "
                    "violet reinforcement points, blue squares destinations served (white: unserved), red chokes "
                    "and flank hills, blue separator ridges to raise, cyan landmark sites, white playable bounds")
    return RenderedImage(encode_png(canvas.image), caption)


@dataclass(frozen=True)
class StoredLayoutPlan:
    request: layout_planner.LayoutRequest
    plan: layout_planner.LayoutPlan
    terrain_revision: int
    heights_digest: bytes
    heights_shape: tuple[int, ...]
    height_scale: float
    playable_bounds: tuple[tuple[float, float], tuple[float, float]] | None
    # plan_layout's novelty readings ("web_novelty", "destination_novelty"), which apply_layout's purpose gate reports.
    novelty: dict[str, novelty_calibration.NoveltyResult] | None = None


def store_plan(document: MapDocument, request: layout_planner.LayoutRequest, plan: layout_planner.LayoutPlan,
               novelty: dict[str, novelty_calibration.NoveltyResult] | None = None) -> None:
    # Keep this on the document: live calls recreate their context between tools.
    document._agent_layout_plan = StoredLayoutPlan(
        request, plan, document.revision, hashlib.sha256(document.heights.tobytes()).digest(), document.heights.shape,
        document.height_scale, document.playable_bounds(), novelty)


def _list_terrain_changes(document: MapDocument, stored: StoredLayoutPlan) -> list[str]:
    """What moved on since plan_layout stored this plan: heights, grid, height scale or playable bounds."""
    changed: list[str] = []
    if stored.heights_digest != hashlib.sha256(document.heights.tobytes()).digest():
        changed.append("terrain heights")
    if stored.heights_shape != document.heights.shape:
        changed.append("terrain grid size")
    if stored.height_scale != document.height_scale:
        changed.append("terrain height scale")
    if stored.playable_bounds != document.playable_bounds():
        changed.append("playable bounds")
    return changed


def is_stored_plan_current(document: MapDocument) -> bool:
    """Whether a stored plan exists and still matches the map's terrain and bounds. plan_layout is no undo step, so an
    undo past apply_layout leaves a plan whose ground moved on; such a plan must hold nothing."""
    stored: StoredLayoutPlan | None = cast(StoredLayoutPlan | None, document._agent_layout_plan)
    return stored is not None and not _list_terrain_changes(document, stored)


def read_stored_plan(document: MapDocument, request: layout_planner.LayoutRequest) -> StoredLayoutPlan:
    stored: StoredLayoutPlan | None = cast(StoredLayoutPlan | None, document._agent_layout_plan)
    if stored is None:
        raise AgentToolError("Replan: call plan_layout on the finished terrain before apply_layout")
    changed: list[str] = _list_terrain_changes(document, stored)
    if stored.request != request:
        changed.append("layout arguments or base/capture markers")
    if changed:
        raise AgentToolError(f"Replan: {', '.join(changed)} changed since plan_layout "
                             f"at terrain revision {stored.terrain_revision}; call plan_layout again")
    return stored


def plan_layout(context: AgentContext, arguments: PlanLayoutArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    request: layout_planner.LayoutRequest = read_layout_request(context, arguments)
    terrain: layout_planner.Terrain = read_terrain(document, request)
    if layout_planner.is_trail_web(request):
        terrain = with_planned_woods(context, arguments, terrain)
    plan: layout_planner.LayoutPlan = layout_planner.plan_layout(terrain, request)
    failed: list[str] = list_failed_rules(plan) + list_cell_density_warnings(plan, terrain, request.route_profile)
    base_travel: layout_planner.BaseTravel = layout_planner.measure_base_travel(terrain, request)
    # The captures' fairness on the ground itself, before roads: plan_markers chooses captures that keep it low.
    travel_spread_ratio: float = layout_planner.measure_travel_spread(base_travel, request.captures)
    lanes: int = sum(route.kind == "lane" for route in plan.routes)
    summary: str = (f"Planned {lanes} lanes and {len(plan.routes) - lanes} capture branches, "
                    f"{len(plan.chokes)} chokes, {len(plan.landmark_sites)} landmark sites; no edits")
    learned: LearnedRoutes = read_learned_routes(context, arguments)
    novelty: novelty_calibration.NoveltyResult = measure_web_novelty(context, document, request, plan, learned.source)
    destination_novelty: novelty_calibration.NoveltyResult = measure_destination_novelty(context, plan, learned.source)
    for label, reading in (("trail web", novelty), ("destination pattern", destination_novelty)):
        if novelty_calibration.is_novelty_exceeded(reading):
            failed.append(f"the {label} correlates {reading['max_reference_correlation']:.2f} with the reference's, "
                          f"above {reading['novelty_warning_correlation']:g} (the best unrelated shipped map's plus "
                          f"{novelty_calibration.NOVELTY_NULL_MARGIN:g}): reseed, it should be new, not a copy")
    store_plan(document, request, plan, {"web_novelty": novelty, "destination_novelty": destination_novelty})
    return ToolResult(summary, {**describe_plan(plan), "terrain_revision": document.revision,
                                "suggested_crossings": suggest_crossings(context, terrain, request, plan, base_travel),
                                # read_layout_request chose it already; the learned share is a cache hit here.
                                "trail_share_target": asdict(choose_trail_share(context, arguments,
                                                                                request.is_trail_mesh)),
                                "route_profile": {**asdict(learned.profile), "source": learned.source},
                                "purpose_profile": (asdict(learned.purpose) if learned.purpose is not None
                                                    else None),
                                "trail_web_novelty": novelty, "destination_novelty": destination_novelty,
                                "capture_travel_spread_ratio": _round_ratio(travel_spread_ratio)},
                      (render_plan_overlay(document, request, plan),),
                      warning="; ".join(failed) or None)


def suggest_crossings(context: AgentContext, terrain: layout_planner.Terrain, request: layout_planner.LayoutRequest,
                      plan: layout_planner.LayoutPlan,
                      base_travel: layout_planner.BaseTravel) -> list[dict[str, object]]:
    """place_bridge start and end points for the bridges a channel-split map still needs, one per lane without a
    crossing of its own (lanes sharing a deck count once), a lane separation apart, within the widest accepted
    bridge's reach and the fairest for the bases' walks first; empty on a map no stored river or canyon splits."""
    if not plan.is_split_by_channel:
        return []
    document: MapDocument = context.document
    lanes_by_crossing: dict[layout_planner.Crossing, list[int]] = layout_planner.group_lanes_by_crossing(
        plan.routes, plan.crossings)
    side_world: float = min(document.heights.shape) * shaping.CELL
    sites: list[river_crossings.CrossingSite] = river_crossings.propose_crossing_sites(
        document, terrain.play_mask, request.lane_count - len(lanes_by_crossing),
        side_world * layout_planner.LANE_SEPARATION_SIDE_RATIO, find_widest_accepted_bridge(context), base_travel)
    from .tools_canyon import report_crossing  # deferred: tools_canyon imports tools_terrain

    return [report_crossing(site.canyon_site, site.path_name) if site.canyon_site is not None else
            {"tool": "place_bridge", "start": [round(value) for value in site.start],
             "end": [round(value) for value in site.end],
             "bank_heights": [round(value) for value in site.bank_heights_world], "channel": site.path_name}
            for site in sites]


def _round_ratio(ratio: float) -> float | None:
    """A spread for the tool output: None when a marker cannot be reached (inf)."""
    return None if math.isinf(ratio) else round(ratio, 3)


def read_marker_request(context: AgentContext, arguments: PlanMarkersArguments) -> layout_planner.LayoutRequest:
    """plan_markers' view of the session: the bases, the learned route and purpose profiles (only with a trail
    network) and the session's own places, as a layout request without markers."""
    report: gameplay.MarkerReport | None = (None if "bases" in arguments
                                            else gameplay.marker_report(context.document, context.provider))
    bases: list[tuple[float, float]] = read_bases(arguments, report, "plan_markers")
    learned_routes: LearnedRoutes = read_learned_routes(context, arguments)
    purpose: PurposeProfile | None = learned_routes.purpose
    has_network: bool = purpose is not None and purpose.has_trail_network
    painted_width_world: float = (_choose_main_painted_width_world(learned_routes.profile, purpose) if has_network
                                  else layout_planner.DEFAULT_TRAIL_WIDTH_WORLD)
    return layout_planner.LayoutRequest(
        (bases[0], bases[1]), (), DEFAULT_LANE_COUNT, 0, arguments.get("seed", DEFAULT_SEED),
        is_trail_mesh=has_network, trail_width_world=painted_width_world,
        route_profile=learned_routes.profile if has_network else None,
        destinations=read_session_places(context), purpose_profile=purpose if has_network else None,
        approach_count_range=read_layout_approach_range(context, learned_routes.source) if has_network else None,
        exit_spacing_world=read_exit_spacing_world(context) if has_network else None,
        reinforcement_spacing_world=purpose.capture_reinforcement_spacing_world if purpose is not None else None)


def count_marker_pairs(arguments: PlanMarkersArguments, name: str, purpose: PurposeProfile | None, place_kind: str,
                       fallback_count: int, *, is_required: bool = False) -> int:
    """Pairs of a marker kind, one marker per team in each pair, so an odd count rounds up: the argument; else the
    reference's count; else fallback_count when there is no learned profile, or when is_required and the reference
    has none; else 0."""
    learned_count: int = purpose.destination_counts.get(place_kind, 0) if purpose is not None else fallback_count
    if is_required and learned_count == 0:
        learned_count = fallback_count
    return math.ceil(int(arguments.get(name, learned_count)) / TEAM_COUNT)


def plan_markers(context: AgentContext, arguments: PlanMarkersArguments) -> ToolResult:
    """Captures and reinforcement points at the session's clearings and pockets, in fair pairs
    (layout_planner.place_fair_markers); no edits."""
    document: MapDocument = require_land(context)
    request: layout_planner.LayoutRequest = read_marker_request(context, arguments)
    # The marker counts default to the reference's own, even when it paints no trail network to plan routes by.
    purpose: PurposeProfile | None = read_learned_routes(context, arguments).purpose
    # plan_layout refuses without captures (routes lead to them), so a reference with none (shipped Felucia, a
    # three-team map) still gets DEFAULT_CAPTURE_COUNT.
    placement: layout_planner.FairMarkerPlan = layout_planner.place_fair_markers(
        read_terrain(document, request), request,
        count_marker_pairs(arguments, "capture_count", purpose, route_profile.PLACE_CAPTURE, DEFAULT_CAPTURE_COUNT,
                           is_required=True),
        count_marker_pairs(arguments, "reinforcement_count", purpose, route_profile.PLACE_REINFORCEMENT, 0),
        np.random.default_rng(request.seed))
    warnings: list[str] = list(placement.warnings)
    what_if: str | None = describe_what_if_bases(context, arguments)
    if what_if is not None:
        warnings.insert(0, what_if)
    positions: dict[str, list[list[int]]] = {route_profile.PLACE_CAPTURE: [], route_profile.PLACE_REINFORCEMENT: []}
    for marker in placement.markers:
        positions[marker.kind].append([round(value) for value in marker.position])
    markers: list[dict[str, object]] = [
        {"kind": marker.kind, "position": [round(value) for value in marker.position], "place": marker.place_kind,
         "team_travel_world_units": [round(value) for value in marker.travel_world], "on_lane": marker.is_on_lane,
         # A capture off the lanes is paired on the roads its one trail is predicted to give each team.
         "planned_team_road_world_units": ([round(value) for value in marker.road_world]
                                           if marker.road_world is not None else None)}
        for marker in placement.markers]
    return ToolResult(f"Chose {len(positions[route_profile.PLACE_CAPTURE])} captures and "
                      f"{len(positions[route_profile.PLACE_REINFORCEMENT])} reinforcement points in fair pairs; "
                      "no edits",
                      {"captures": positions[route_profile.PLACE_CAPTURE],
                       "reinforcements": positions[route_profile.PLACE_REINFORCEMENT], "markers": markers,
                       "capture_travel_spread_ratio": _round_ratio(placement.capture_spread_ratio),
                       "capture_road_spread_ratio": _round_ratio(placement.capture_road_spread_ratio),
                       "pair_tolerance_ratio": layout_planner.MARKER_PAIR_TOLERANCE_RATIO},
                      warning="; ".join(warnings) or None)


def rasterize_planned_web(plan: layout_planner.LayoutPlan, request: layout_planner.LayoutRequest,
                          shape: tuple[int, int]) -> np.ndarray:
    """The plan's roads at their painted widths on the vertex grid (the planner paints on its coarse grid)."""
    coarse_shape: tuple[int, int] = tuple(math.ceil(side / layout_planner.COARSE_STEP_VERTICES) for side in shape)
    coarse: np.ndarray = layout_planner.rasterize_route_widths(
        [(route.cells, route.width_ratio) for route in plan.routes], coarse_shape, request.trail_width_world)
    block: np.ndarray = np.ones((layout_planner.COARSE_STEP_VERTICES,) * 2, dtype=bool)
    return np.kron(coarse, block)[:shape[0], :shape[1]].astype(bool)


def _read_reference_map_path(source: str) -> str | None:
    """The map path in a read_learned_routes source label; None for a pool."""
    prefix: str = f"{layer_profiles.SOURCE_PLANET_REFERENCE} "
    return source[len(prefix):] if source.startswith(prefix) else None


def _open_reference_map(context: AgentContext, source: str) -> MapDocument | None:
    """The planet reference map read_learned_routes learned from; None for a pool or without a game."""
    map_path: str | None = _read_reference_map_path(source)
    if context.game is None or map_path is None:
        return None
    return MapDocument.from_bytes(reference.stock_context(context.game).data.read(map_path), persist_cache=False)


def _rasterize_served_places(context: AgentContext, document: MapDocument) -> novelty_calibration.Raster:
    """Discs of DESTINATION_NOVELTY_RADIUS_WORLD at a shipped map's places of every served kind, over its playable
    area: the destination null's raster."""
    places: tuple[route_profile.Destination, ...] = reference.find_destinations(
        document, headless.provider_for(document, reference.stock_context(context.game)))
    points: list[tuple[float, float]] = [item.position_world for item in places
                                         if item.kind in layout_planner.SERVED_PLACE_KINDS]
    return (_rasterize_points(points, document.heights.shape, DESTINATION_NOVELTY_RADIUS_WORLD),
            reference.build_playable_mask(document))


def _rasterize_reference_web(document: MapDocument) -> novelty_calibration.Raster:
    playable: np.ndarray = reference.build_playable_mask(document)
    web: np.ndarray = route_profile.clean_trail_web(reference.find_trail_slot_mask(document), playable)
    return web.astype(np.float64), playable


def _rasterize_points(points: list[tuple[float, float]], shape: tuple[int, int], radius_world: float) -> np.ndarray:
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(shape)
    discs: np.ndarray = np.zeros(shape)
    for x_world, y_world in points:
        discs[np.hypot(cols * shaping.CELL - x_world, rows * shaping.CELL - y_world) <= radius_world] = 1.0
    return discs


def measure_destination_novelty(context: AgentContext, plan: layout_planner.LayoutPlan,
                                source: str) -> novelty_calibration.NoveltyResult:
    """The planned destinations' highest correlation with the reference's places of the same kinds, drawn as discs
    of DESTINATION_NOVELTY_RADIUS_WORLD, over every turn and mirror (tools_water.measure_layout_correlation); empty
    without planned destinations or a reference map to read."""
    planned: list[layout_planner.PlannedDestination] = [
        item for item in plan.destinations if item.kind in layout_planner.SERVED_PLACE_KINDS
        and item.role != layout_planner.ROLE_OPTIONAL]
    reference_document: MapDocument | None = _open_reference_map(context, source) if planned else None
    if reference_document is None:
        return {}
    kinds: set[str] = {item.kind for item in planned}
    reference_places: tuple[route_profile.Destination, ...] = reference.find_destinations(
        reference_document, headless.provider_for(reference_document, reference.stock_context(context.game)))
    reference_points: list[tuple[float, float]] = [item.position_world for item in reference_places
                                                   if item.kind in kinds]
    session_field: np.ndarray = _rasterize_points([item.position for item in planned], context.document.heights.shape,
                                                  DESTINATION_NOVELTY_RADIUS_WORLD)
    reference_field: np.ndarray = _rasterize_points(reference_points, reference_document.heights.shape,
                                                    DESTINATION_NOVELTY_RADIUS_WORLD)
    correlation: float = tools_water.measure_layout_correlation(
        session_field, read_play_rect(context.document)[1], reference_field,
        reference.build_playable_mask(reference_document))
    map_path: str | None = _read_reference_map_path(source)
    assert map_path is not None, "an opened reference map came from a planet reference source"
    # The null compares every served kind, so it is cached once per reference whatever kinds a plan serves.
    null_correlation: float | None = novelty_calibration.read_reference_null_correlation(
        context.game, novelty_calibration.DESTINATION_PATTERN_KIND, map_path,
        _rasterize_served_places(context, reference_document),
        lambda document: _rasterize_served_places(context, document), tools_water.measure_layout_correlation,
        role=layer_profiles.read_document_role(context.document))
    return novelty_calibration.describe_novelty(correlation, null_correlation)


def measure_web_novelty(context: AgentContext, document: MapDocument, request: layout_planner.LayoutRequest,
                        plan: layout_planner.LayoutPlan, source: str) -> novelty_calibration.NoveltyResult:
    """The planned trail web's highest correlation with the planet reference's painted web over every turn and
    mirror (tools_water.measure_layout_correlation); empty without a trail web or a reference map to read."""
    reference_document: MapDocument | None = (_open_reference_map(context, source) if plan.network_shape is not None
                                              else None)
    if reference_document is None:
        return {}
    reference_web: novelty_calibration.Raster = _rasterize_reference_web(reference_document)
    session_web: np.ndarray = rasterize_planned_web(plan, request, document.heights.shape)
    correlation: float = tools_water.measure_layout_correlation(
        session_web.astype(np.float64), read_play_rect(document)[1], *reference_web)
    map_path: str | None = _read_reference_map_path(source)
    assert map_path is not None, "an opened reference map came from a planet reference source"
    null_correlation: float | None = novelty_calibration.read_reference_null_correlation(
        context.game, novelty_calibration.TRAIL_WEB_KIND, map_path, reference_web, _rasterize_reference_web,
        tools_water.measure_layout_correlation, role=layer_profiles.read_document_role(context.document))
    return novelty_calibration.describe_novelty(correlation, null_correlation)


def choose_road_recipe(context: AgentContext, arguments: ApplyLayoutArguments) -> str:
    """recipe if passed; else Dirt road where the learned routes paint trails, and Grade only where they paint none."""
    if "recipe" in arguments:
        return arguments["recipe"]
    learned: RouteProfile = read_learned_routes(context, arguments).profile
    return TRAIL_RECIPE if learned.trail_share > 0 else GRADE_ONLY_RECIPE


def build_road_recipe(document: MapDocument, arguments: ApplyLayoutArguments) -> paths.OrganicRecipe:
    name: str = arguments["recipe"]
    preset: paths.Recipe = ROAD_RECIPE_PRESETS[name]
    if preset.texture and "texture_slot" not in arguments:
        slots: str = ", ".join(f"{slot}: {texture}" for slot, texture in enumerate(document.layer_names or ()) if texture)
        raise AgentToolError(f"Choose texture_slot for {name}; available slots: {slots or 'none'}")
    defaults: OrganicPathDefaults = ROAD_RECIPE_ORGANIC_DEFAULTS[name]
    width_world: float = arguments.get("width", preset.width)
    # a 170-wide trail painted the preset's 70-wide ribbon, so the planned trail web nearly vanished.
    texture_width_world: float = arguments.get("texture_width", calculate_painted_width_world(name, width_world))
    return paths.OrganicRecipe(
        kind=preset.kind, width=width_world, bank=preset.bank, grade=preset.grade,
        smoothing=preset.smoothing, end_height=preset.end_height, carve=preset.carve, texture=preset.texture,
        texture_slot=arguments.get("texture_slot"), texture_width=texture_width_world, track=preset.track,
        passability=preset.passability, side=preset.side, height=preset.height, face_width=preset.face_width,
        top_width=preset.top_width, impassable=preset.impassable, width_variation=defaults.width_variation_ratio,
        edge_roughness=terrain_noise.DEFAULT_EDGE_ROUGHNESS_RATIO, seed=arguments.get("seed", DEFAULT_SEED))


def join_trails_to_carved_roads(routes: tuple[layout_planner.Route, ...], recipe: paths.OrganicRecipe,
                                meander_ratio: float) -> tuple[layout_planner.Route, ...]:
    """routes with each trail's first point, and a road-ending trail's last point, moved onto the nearest point of
    the roads carved before it, as carve_routes will meander them: a trail leaves its road at a planning cell, but the
    road's smoothed, meandered centre drifts off its cells, and a trail starting there painted apart from it."""
    joined: list[layout_planner.Route] = []
    carved: list[np.ndarray] = []
    for index, route in enumerate(routes):
        points: list[tuple[float, float]] = list(route.points)
        if carved and route.kind != "lane":
            carved_points: np.ndarray = np.concatenate(carved)
            points[0] = _find_nearest_point(carved_points, points[0])
            if route.ends_at == layout_planner.ROUTE_END_ROAD:
                points[-1] = _find_nearest_point(carved_points, points[-1])
        joined.append(replace(route, points=tuple(points)))
        carved.append(terrain_noise.meander_curve(joined[-1].points, recipe.width, meander_ratio, recipe.seed + index,
                                                  straight_spans=route.crossing_spans)[0])
    return tuple(joined)


def _find_nearest_point(points_world: np.ndarray, point: tuple[float, float]) -> tuple[float, float]:
    nearest: int = int(np.argmin(np.hypot(points_world[:, 0] - point[0], points_world[:, 1] - point[1])))
    return float(points_world[nearest, 0]), float(points_world[nearest, 1])


def cap_edge_roughness(roughness_ratio: float, width_variation_ratio: float, texture_width_world: float) -> float:
    """The edge roughness a painted road of texture_width_world can take and stay one piece: its narrowest painted
    half width, after width variation and the ragged rim (paths.corridor), keeps MIN_PAINTED_HALF_WIDTH_WORLD. Narrow
    minor trails painted at the full web roughness broke into dashes the census dropped from the web."""
    half_width_world: float = texture_width_world * paths.DIAMETER_TO_RADIUS_RATIO * (1.0 - width_variation_ratio)
    if half_width_world <= MIN_PAINTED_HALF_WIDTH_WORLD:
        return 0.0
    return min(roughness_ratio, 1.0 - MIN_PAINTED_HALF_WIDTH_WORLD / half_width_world)


def carve_routes(document: MapDocument, routes: tuple[layout_planner.Route, ...],
                 recipe: paths.OrganicRecipe, meander_ratio: float, holds: river_crossings.RouteHolds
                 ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Heights, a texture mask, the centre curve of each carved road's bed, and of each whole painted road, each road
    carved in turn on a working copy so later roads grade over earlier ones. A trail into a clearing or onto an
    overlook is carved only up to the place's reach and painted on from there (split_at_uncarved_end,
    paint_route_tail), so its painted road runs on past its bed. No road reshapes holds.held_ground or paints under a
    deck (holds.deck_footprints): a road over a bridge runs on the deck and pads place_bridge graded, so bridges
    placed before the roads survive them."""
    carved_curves: list[np.ndarray] = []
    road_curves: list[np.ndarray] = []
    working: np.ndarray = document.heights.copy()
    painted: np.ndarray = np.zeros(working.shape, dtype=bool)
    # How fully the roads carved so far grade each vertex: 1 on a bed, falling to 0 across its bank.
    graded_weight: np.ndarray = np.zeros(working.shape, dtype=np.float32)
    for index, route in enumerate(routes):
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = terrain_noise.meander_curve(route.points, recipe.width, meander_ratio, recipe.seed + index,
                                                 straight_spans=route.crossing_spans)
        uncarved: np.ndarray = curve[-1:]
        if route.uncarved_end is not None:
            curve, arc, uncarved = split_at_uncarved_end(curve, arc, route.uncarved_end)
        texture_width_world: float = recipe.texture_width * route.width_ratio
        route_recipe: paths.OrganicRecipe = replace(
            recipe, width=recipe.width * route.width_ratio, texture_width=texture_width_world,
            edge_roughness=cap_edge_roughness(recipe.edge_roughness, recipe.width_variation, texture_width_world))
        field: paths.PathField | None = paths.path_field(curve, arc, working.shape, paths.reach_of(route_recipe))
        if field is None:
            continue  # Reported through the carved count: a road whose corridor lies off the map carves nothing.
        world: np.ndarray = working.astype(np.float32) * document.height_scale
        curve_cells: np.ndarray = np.clip(np.rint(curve / shaping.CELL).astype(int), 0,
                                          np.array(working.shape[::-1]) - 1)
        curve_earlier_weight: np.ndarray = graded_weight[curve_cells[:, 1], curve_cells[:, 0]].astype(np.float64)
        # A road keeps the beds of the roads carved before it: grading over a neighbour's bed left a step across it
        # (Path 25, forking off Path 14 with their beds overlapping, raised half of Path 14's bed at
        # y 4140 from 52 to 71, 37.8 degrees). So where its centre line runs on an earlier road, its grade starts
        # from that road's bed, and it leaves those beds as they are.
        ground_on_curve: np.ndarray = np.asarray(sample_heights(world, curve[:, 0], curve[:, 1]), dtype=np.float64)
        centre: np.ndarray = (paths.centreline(curve, arc, world, route_recipe) * (1.0 - curve_earlier_weight)
                              + ground_on_curve * curve_earlier_weight)
        corridor: paths.CorridorPlan = paths.corridor(field, world, route_recipe, centre, arc)
        held: np.ndarray = holds.held_ground[field.rows, field.cols]
        earlier_weight: np.ndarray = graded_weight[field.rows, field.cols]
        is_earlier_bed: np.ndarray = earlier_weight >= 1.0
        # Over earlier banks it grades the share they left ungraded where it only runs beside them, handing over to
        # their beds, and in full over their banks where its own centre line crosses them (their beds stay as they
        # are), so a trail climbs out of its road's cut on its own grade.
        centre_earlier_weight: np.ndarray = np.interp(field.along, arc, curve_earlier_weight)
        bank_weight: np.ndarray = corridor.window.weight * (1.0 - earlier_weight * (1.0 - centre_earlier_weight))
        weight: np.ndarray = np.where(held | is_earlier_bed, 0.0, bank_weight)
        window: shaping.Window = replace(corridor.window, weight=weight.astype(np.float32))
        carved: np.ndarray
        carved, _ = shaping.blend(working[field.rows, field.cols], window, document.height_scale)
        working[field.rows, field.cols] = carved
        graded_weight[field.rows, field.cols] = np.maximum(earlier_weight, corridor.window.weight)
        painted[field.rows, field.cols] |= corridor.texture & ~holds.deck_footprints[field.rows, field.cols]
        tail: tuple[tuple[float, float], ...] = tuple(map(tuple, uncarved))
        if route.painted_tip is not None:
            tail += (route.painted_tip,)
        road_curve: np.ndarray = curve
        if len(tail) > 1:
            road_curve = np.concatenate((curve, paint_route_tail(painted, world, tail, route_recipe)[1:]))
        carved_curves.append(curve)
        road_curves.append(road_curve)
    return working, painted, carved_curves, road_curves


def split_at_uncarved_end(curve: np.ndarray, arc: np.ndarray, place: layout_planner.PlannedDestination
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """curve and arc up to where curve enters the place's reach (a clearing's open disk or an overlook's top,
    reach_world round its position), and the rest of curve from the last point kept, to be painted but not carved:
    carving roughens the ground beside its bed, which the census reads as heap, so a bed inside the disk ate the
    clearing round the trail's end (Endor seed 0, Yavin seed 2), and a bed onto an overlook cut its rise. A curve
    that starts inside the reach is all carved: there is no bed outside it to end on."""
    is_inside: np.ndarray = np.hypot(curve[:, 0] - place.position[0],
                                     curve[:, 1] - place.position[1]) <= place.reach_world
    first_inside: int = int(np.argmax(is_inside))
    # A carved curve needs two points.
    if not is_inside.any() or first_inside <= 1:
        return curve, arc, curve[-1:]
    return curve[:first_inside], arc[:first_inside], curve[first_inside - 1:]


def paint_route_tail(painted: np.ndarray, world: np.ndarray, tail: tuple[tuple[float, float], ...],
                     route_recipe: paths.OrganicRecipe) -> np.ndarray:
    """Adds to painted the road's texture along tail without carving it, from the carved curve's last point through
    the uncarved rest of the trail and on to its painted tip (layout_planner.Route.painted_tip); returns the tail's
    centre curve. world is the heights before this road's carve: the tail only needs its centreline."""
    tail_curve: np.ndarray
    tail_arc: np.ndarray
    tail_curve, tail_arc = paths.curve_of(tail)
    field: paths.PathField | None = paths.path_field(tail_curve, tail_arc, painted.shape, paths.reach_of(route_recipe))
    if field is None:
        return tail_curve  # A tail wholly off the map paints nothing; the carved road still ends where it does.
    centre: np.ndarray = paths.centreline(tail_curve, tail_arc, world, route_recipe)
    painted[field.rows, field.cols] |= paths.corridor(field, world, route_recipe, centre, tail_arc).texture
    return tail_curve


def list_carved_climb_warnings(heights: np.ndarray, carved_curves: list[np.ndarray],
                               road_width_world: float) -> list[str]:
    """Each carved road whose graded centre climbs over the climb limit (slope_map.threshold_degrees), named at its
    steepest point with the fix its cause needs (describe_climb_fix). The plan keeps roads under it, but a graded bed
    ending against steeper ground (a marker at the foot of a climb) can still steepen its last stretch, and the
    playability report judges the carved roads."""
    slopes_degrees: np.ndarray = slope_rule.slope_plane(heights)
    limit_degrees: float = slope_map.threshold_degrees()
    warnings: list[str] = []
    for index, curve in enumerate(carved_curves):
        cells: np.ndarray = np.clip(np.rint(curve / shaping.CELL).astype(int), 0,
                                    np.array(slopes_degrees.shape[::-1]) - 1)
        curve_slopes_degrees: np.ndarray = slopes_degrees[cells[:, 1], cells[:, 0]]
        steepest: int = int(curve_slopes_degrees.argmax())
        if curve_slopes_degrees[steepest] <= limit_degrees:
            continue
        warnings.append(f"Carved road {index} climbs {curve_slopes_degrees[steepest]:.1f} degrees at "
                        f"{list(map(round, curve[steepest]))}, over the {limit_degrees:.2f}-degree climb limit; "
                        f"{playability.describe_climb_fix(curve, steepest, road_width_world)}")
    return warnings


def read_layout_path_names(document: MapDocument) -> tuple[str, ...]:
    """The names of the paths apply_layout stored last (LAYOUT_PATHS_KEY); empty before any apply."""
    return tuple(json.loads(dict(document.sidecar.extra).get(LAYOUT_PATHS_KEY, "[]")))


def store_layout_paths(document: MapDocument, curves: list[np.ndarray], recipe: paths.OrganicRecipe) -> None:
    """Stores curves as new paths in place of the ones the previous apply_layout stored; paths stored by other tools
    stay. Stored like carve_path roads so the editor path list, the census road skeleton and closed_route all see
    them. An apply that carved nothing still drops the previous set: its roads are no longer the plan's. Names are
    minted before the old set goes, so a replaced path's name is never reused."""
    names: tuple[str, ...] = mint_path_names(document, len(curves))
    stored: tuple[paths.StoredPath, ...] = tuple(
        paths.StoredPath(name, tuple(map(tuple, curve)), recipe) for name, curve in zip(names, curves))
    replaced: frozenset[str] = frozenset(read_layout_path_names(document))
    kept: tuple[paths.StoredPath, ...] = tuple(path for path in document.sidecar.paths if path.name not in replaced)
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[LAYOUT_PATHS_KEY] = json.dumps(list(names))
    document.set_sidecar(replace(document.sidecar, paths=kept + stored, extra=tuple(sorted(extra.items()))),
                         label="Apply layout")


def build_web_road_recipe(document: MapDocument, arguments: ApplyLayoutArguments,
                          request: layout_planner.LayoutRequest) -> paths.OrganicRecipe:
    """build_road_recipe, except a trail web defaults its width to the one plan_layout measured the share at and
    gets ragged rims (TRAIL_WEB_EDGE_ROUGHNESS_RATIO)."""
    if not layout_planner.is_trail_web(request):
        return build_road_recipe(document, arguments)
    preset: paths.Recipe = ROAD_RECIPE_PRESETS[arguments["recipe"]]
    carved_width_world: float = request.trail_width_world * preset.width / preset.texture_width
    recipe: paths.OrganicRecipe = build_road_recipe(document, {"width": carved_width_world, **arguments})
    return replace(recipe, edge_roughness=TRAIL_WEB_EDGE_ROUGHNESS_RATIO)


def apply_layout(context: AgentContext, arguments: ApplyLayoutArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    request: layout_planner.LayoutRequest = read_layout_request(context, arguments)
    arguments = {**arguments, "recipe": choose_road_recipe(context, arguments)}
    recipe: paths.OrganicRecipe = build_web_road_recipe(document, arguments, request)
    slot: int | None = recipe.texture_slot if recipe.texture else None
    for locked_slot in (slot, arguments.get("core_slot")):
        if locked_slot is not None and fields.read_value(document, "terrain.layer_lock", {"slot": locked_slot}):
            raise AgentToolError(f"Slot {locked_slot} is locked")
    stored: StoredLayoutPlan = read_stored_plan(document, request)
    plan: layout_planner.LayoutPlan = stored.plan
    unreachable: list[list[int]] = list_unreachable_captures(plan)
    if unreachable:
        raise AgentToolError(f"Replan: no road reaches the capture(s) at {unreachable}; move them onto open ground "
                             "or choose captures again with plan_markers, then plan_layout")
    if plan.checks.balance_spread_ratio >= MAX_APPLY_BALANCE_SPREAD_RATIO:
        raise AgentToolError(f"Replan: team distance spread {plan.checks.balance_spread_ratio:.1%} must be under "
                             f"{MAX_APPLY_BALANCE_SPREAD_RATIO:.0%} before apply_layout")
    meander_ratio: float = ROAD_RECIPE_ORGANIC_DEFAULTS[arguments["recipe"]].meander_ratio
    heights: np.ndarray
    painted: np.ndarray
    carved_curves: list[np.ndarray]
    road_curves: list[np.ndarray]
    routes: tuple[layout_planner.Route, ...] = (join_trails_to_carved_roads(plan.routes, recipe, meander_ratio)
                                                if layout_planner.is_trail_web(request) else plan.routes)
    approaches_before: dict[int, playability.BaseApproach] = playability.read_team_approaches(document,
                                                                                              context.provider)
    holds: river_crossings.RouteHolds = river_crossings.rasterize_route_holds(document)
    heights, painted, carved_curves, road_curves = carve_routes(document, routes, recipe, meander_ratio, holds)
    carved_count: int = len(carved_curves)
    full: tuple[slice, slice] = (slice(0, heights.shape[0]), slice(0, heights.shape[1]))
    slope_heights: np.ndarray = (heights if document.protected is None else
                                  np.where(document.protected, document.heights, heights))
    passability: np.ndarray | None = None
    if document.passability is not None:
        # A deck's footprint stays Clear as place_bridge wrote it: the slope rule would mark Steep the edge vertices
        # its causeway's falloff tilts.
        passability = np.where(holds.deck_footprints, document.passability,
                               slope_rule.reset_slope_codes(document.passability, slope_heights))
    changed: int = document.apply_shape(*full, heights, label="Apply layout", passability=passability,
                                         offsets=document.ground_offsets())
    if slot is not None and painted.any():
        window: shaping.Window = shaping.Window(*full, painted.astype(np.float32), np.zeros(painted.shape))
        try:
            changed += brushes.fill_window(document, window, "layers", slot, label="Apply layout")
        except brushes.BrushRefused as error:
            raise AgentToolError(str(error)) from error
        tools_paint.record_carved_trail_slot(document, slot, label="Apply layout")
    failed: list[str] = list_failed_rules(plan, for_application=True)
    core_slot: int | None = arguments.get("core_slot")
    profile: RouteProfile | None = request.route_profile
    if core_slot is not None and profile is not None and profile.core_texture:
        tier_core_shares: dict[str, float] = (
            {**request.purpose_profile.tier_core_share, route_profile.TIER_MAIN: LANE_CORE_SHARE_RATIO}
            if request.purpose_profile is not None else {})
        changed += paint_route_cores(document, routes, recipe, meander_ratio, profile, core_slot,
                                     tier_core_shares)
        tools_paint.record_route_core_slot(document, core_slot)
    elif core_slot is not None:
        failed.append("core_slot was not painted: the plan has no trail web with a learned core texture")
    # The whole painted roads, uncarved tails too: later layers protect, reach and join roads by the stored paths, and
    # paint_from_reference painted over tails left out of them (temperate replay: clearing and structure reach lost).
    store_layout_paths(document, road_curves, recipe)
    # Last edit: the gate judges every stored road, painted tails included.
    regrade: route_regrade.RegradeResult = route_regrade.regrade_routes(document, None, "Apply layout")
    changed += regrade.changed
    failed.extend(route_regrade.describe_trimmed(tip) for tip in regrade.trimmed_tips)
    failed.extend(route_regrade.describe_unregraded(run) for run in regrade.unregraded)
    # Carving made these climbs (a graded bed against steeper ground), so they lead the warning.
    failed = [*list_carved_climb_warnings(document.heights, carved_curves, recipe.width), *failed]
    if not recipe.texture and "texture_slot" in arguments:
        failed.append(f"texture_slot {arguments['texture_slot']} was not painted: {arguments['recipe']} paints "
                      f"nothing; pass recipe {TRAIL_RECIPE} to paint the roads")
    if carved_count < len(plan.routes):
        failed.append(f"{len(plan.routes) - carved_count} planned roads lie off the map and were not carved")
    route_gate: dict[str, dict[str, object]] | None = None
    purpose_gate: dict[str, dict[str, object]]
    if profile is not None:
        route_gate = describe_route_gate(document, profile)
    if request.purpose_profile is not None:
        corridor_width_world: float = reference.measure_relief_corridor_width_world(document)
        if route_gate is not None:
            route_gate[CORRIDOR_WIDTH_GATE] = {
                "value": round(corridor_width_world),
                "target": round(request.purpose_profile.relief_corridor_width_p50_world)}
        purpose_gate = judge_purpose_gate(context, stored, core_slot is not None, corridor_width_world)
    else:
        purpose_gate = judge_plan_purpose_gate(stored, document.heights.shape)
    failed.extend(f"purpose gate {name} ({gate['check']}): {gate['value']} against {gate['target']}"
                  for name, gate in purpose_gate.items() if gate["is_passing"] is False)
    # The slope reset keeps InfantryOnly, so roads carved through forest ground stay closed until it reopens them.
    if np.any(np.asarray(document.passability) == forest_ground.INFANTRY_ONLY_CODE):
        failed.append("the map holds forest ground: call close_forest_ground again so the new roads and their "
                      "places are reopened")
    failed.extend(playability.describe_approach_changes(
        approaches_before, playability.read_team_approaches(document, context.provider)))
    return ToolResult(f"Carved {carved_count} of {len(plan.routes)} planned roads with {arguments['recipe']}: {changed} changes",
                      {"changed": changed, "recipe": arguments["recipe"], "planned_terrain_revision": stored.terrain_revision,
                       **drop_separator_suggestions_in_corridors(document, describe_plan(plan)),
                       "route_gate": route_gate, "purpose_gate": purpose_gate, "route_regrade": asdict(regrade)},
                      (render_plan_overlay(document, request, plan),), warning="; ".join(failed) or None)


def drop_separator_suggestions_in_corridors(document: MapDocument, described: dict[str, Any]) -> dict[str, Any]:
    """described (describe_plan) with each suggested lane-separator ridge cut to its points outside every stored land
    route's reach widened by the ridge's half width, and dropped when fewer than MIN_SUGGESTED_RIDGE_POINTS remain:
    an earlier run suggestion at call 148 lay inside the two lanes' own carved corridors, since the lanes shared one course."""
    kept: list[dict[str, Any]] = []
    for suggestion in described["suggested_landforms"]:
        if not suggestion["reason"].startswith(SEPARATE_LANES_REASON):
            kept.append(suggestion)
            continue
        ridge: dict[str, Any] = suggestion["arguments"]
        corridors: np.ndarray = playability.rasterize_land_route_reach(document, ridge["width"] / 2)
        cells: np.ndarray = np.rint(np.asarray(ridge["points"], dtype=float) / shaping.CELL).astype(int)
        cells = np.clip(cells, 0, np.array(corridors.shape[::-1]) - 1)
        points: list[list[int]] = [point for point, (col, row) in zip(ridge["points"], cells) if not corridors[row, col]]
        if len(points) >= MIN_SUGGESTED_RIDGE_POINTS:
            kept.append({**suggestion, "arguments": {**ridge, "points": points}})
    return {**described, "suggested_landforms": kept}


def list_planned_places(request: layout_planner.LayoutRequest, plan: layout_planner.LayoutPlan
                        ) -> dict[str, tuple[tuple[float, float], ...]]:
    """The plan's places by kind, standing in for places not marked or built yet: the gameplay layer marks the bases,
    an agent may pass captures and reinforcement points as arguments, and the dressing layer builds the landmarks."""
    return {route_profile.PLACE_BASE: request.bases, route_profile.PLACE_CAPTURE: request.captures,
            route_profile.PLACE_REINFORCEMENT: request.reinforcements,
            route_profile.PLACE_STRUCTURE: plan.landmark_sites}


def list_planned_rim_exit_cells(plan: layout_planner.LayoutPlan) -> tuple[tuple[int, int], ...]:
    """The (row, col) vertices of the rim exits the plan chose (census.measure_route_purpose_layer judges these): every
    required one, and each quota one a route reached. the gate read the session's own rim exits, none,
    while the plan served 24 candidates (layout_planner.list_rim_exit_places)."""
    unserved: set[layout_planner.PlannedDestination] = set(plan.unserved)
    cells: list[tuple[int, int]] = []
    for item in plan.destinations:
        is_dropped_quota: bool = item.role == layout_planner.ROLE_QUOTA and item in unserved
        if item.kind != route_profile.PLACE_RIM_EXIT or is_dropped_quota:
            continue
        cells.append((round(item.position[1] / shaping.CELL), round(item.position[0] / shaping.CELL)))
    return tuple(cells)


def _is_required_kind(kind: str, learned: PurposeProfile | None) -> bool:
    """Whether the purpose gate needs every place of kind reached, or at least REQUIRED_REACH_MIN_SHARE of them
    (_judge_reach)."""
    if kind in ALL_REACHED_KINDS:
        return True
    learned_share: float = learned.reach_shares.get(kind, 0.0) if learned is not None else 0.0
    return kind != route_profile.PLACE_PROP_CLUSTER and learned_share >= layout_planner.REQUIRED_REACH_MIN_SHARE


def _order_core_routes(routes: tuple[layout_planner.Route, ...]) -> list[int]:
    """Route indices busiest tier first (CORE_ROUTE_ORDER), then wider and longer first within a tier."""
    return sorted(range(len(routes)), key=lambda index: (CORE_ROUTE_ORDER.index(routes[index].tier),
                                                         -routes[index].width_ratio, -routes[index].length_world))


def paint_route_cores(document: MapDocument, routes: tuple[layout_planner.Route, ...], recipe: paths.OrganicRecipe,
                      meander_ratio: float, profile: RouteProfile, core_slot: int,
                      tier_core_shares: dict[str, float]) -> int:
    """Paint core_slot down the middle of the busiest roads, at the learned core width share of each road's painted
    width, until each tier's learned share of its length carries a core (tier_core_shares, the purpose profile's);
    a tier it does not name, or every tier without it, takes the learned share of the whole web. Returns the changed
    vertex count."""
    world: np.ndarray = document.heights.astype(np.float32) * document.height_scale
    core: np.ndarray = np.zeros(world.shape, dtype=bool)
    total_by_tier_world: dict[str, float] = {}
    for route in routes:
        total_by_tier_world[route.tier] = total_by_tier_world.get(route.tier, 0.0) + route.length_world
    covered_by_tier_world: dict[str, float] = dict.fromkeys(total_by_tier_world, 0.0)
    for index in _order_core_routes(routes):
        route: layout_planner.Route = routes[index]
        share: float = tier_core_shares.get(route.tier, profile.core_skeleton_share)
        if covered_by_tier_world[route.tier] >= share * total_by_tier_world[route.tier]:
            continue
        # The core's ragged edges read narrower than painted, as a trail's do (TRAIL_PAINT_EDGE_LOSS_RATIO).
        core_recipe: paths.OrganicRecipe = replace(
            recipe, texture_width=recipe.texture_width * route.width_ratio * profile.core_width_ratio
            / (1.0 - TRAIL_PAINT_EDGE_LOSS_RATIO))
        # The same seeded meander carve_routes drew, so the core runs down the carved road's middle.
        curve: np.ndarray
        arc: np.ndarray
        curve, arc = terrain_noise.meander_curve(route.points, recipe.width, meander_ratio, recipe.seed + index,
                                                 straight_spans=route.crossing_spans)
        field: paths.PathField | None = paths.path_field(curve, arc, world.shape, paths.reach_of(core_recipe))
        if field is None:
            continue
        centre: np.ndarray = paths.centreline(curve, arc, world, core_recipe)
        core[field.rows, field.cols] |= paths.corridor(field, world, core_recipe, centre, arc).texture
        covered_by_tier_world[route.tier] += route.length_world
    if not core.any():
        return 0
    full: tuple[slice, slice] = (slice(0, core.shape[0]), slice(0, core.shape[1]))
    window: shaping.Window = shaping.Window(*full, core.astype(np.float32), np.zeros(core.shape))
    try:
        return brushes.fill_window(document, window, "layers", core_slot, label="Apply layout")
    except brushes.BrushRefused as error:
        raise AgentToolError(str(error)) from error


def describe_route_gate(document: MapDocument, learned: RouteProfile) -> dict[str, dict[str, object]]:
    """The painted web's route statistics beside the learned ones, as a report with no pass or fail:
    ROUTE_GATE_METRICS, the large (p90) cell, ring roads, the coverage gap and the rim share."""
    built: RouteProfile = census.measure_route_layer(document)
    report: dict[str, dict[str, object]] = {
        name: {"value": round(getattr(built, name), 3), "target": round(getattr(learned, name), 3)}
        for name in ROUTE_GATE_METRICS}
    report[LARGE_CELL_GATE] = {"value": round(built.enclosed_cell_hectares[1], 1),
                               "target": round(learned.enclosed_cell_hectares[1], 1)}
    report[RING_ROAD_GATE] = {"value": built.ring_road_count, "target": learned.ring_road_count}
    report[COVERAGE_GAP_GATE] = {"value": round(built.coverage_gap_p90_world),
                                 "target": round(learned.coverage_gap_p90_world)}
    report[RIM_SHARE_GATE] = {"value": round(built.rim_share_ratio, 3), "target": round(learned.rim_share_ratio, 3)}
    return report


def _gate(check: str, value: object, target: object, is_passing: bool | None,
          note: str | None = None) -> dict[str, object]:
    """One purpose gate entry of a GATE_CHECKS class; is_passing None is a gate not judged here, with note saying
    why."""
    entry: dict[str, object] = {"check": check, "value": value, "target": target, "is_passing": is_passing}
    if note is not None:
        entry["note"] = note
    return entry


def _judge_reach(built: PurposeProfile, learned: PurposeProfile) -> dict[str, dict[str, object]]:
    """Per place kind the session has, the share its trails reach: every one of ALL_REACHED_KINDS and at least
    REQUIRED_REACH_MIN_SHARE of a kind the reference reaches that much of are invariants; other kinds are within
    PURPOSE_GATE_FACTOR_RATIO of the learned share. Spur-end kinds the reference reaches less than
    REQUIRED_REACH_MIN_SHARE are chosen to the dead-end label mix, and prop clusters are labels only, so their reach is
    reported, not judged."""
    gates: dict[str, dict[str, object]] = {}
    for kind, share in built.reach_shares.items():
        learned_share: float = learned.reach_shares.get(kind, 0.0)
        is_spur_end: bool = (kind in layout_planner.SPUR_END_KINDS
                             and learned_share < layout_planner.REQUIRED_REACH_MIN_SHARE)
        if is_spur_end or kind == route_profile.PLACE_PROP_CLUSTER:
            gates[f"reach_{kind}"] = _gate(GATE_LEARNED, round(share, 3), round(learned_share, 3), None,
                                           "served as spur ends to the dead-end label mix, not to a reach share")
            continue
        check: str = GATE_INVARIANT
        target: float = layout_planner.REQUIRED_REACH_MIN_SHARE
        if kind in ALL_REACHED_KINDS:
            target = 1.0
        elif not _is_required_kind(kind, learned):
            check, target = GATE_LEARNED, learned_share / PURPOSE_GATE_FACTOR_RATIO
        gates[f"reach_{kind}"] = _gate(check, round(share, 3), round(target, 3), share >= target)
    return gates


def _judge_base_exits(plan: layout_planner.LayoutPlan, request: layout_planner.LayoutRequest,
                      shape: tuple[int, int]) -> dict[str, object]:
    """The plan's exits are the truth: each base's approach ring is crossed by the planned web
    (route_profile.measure_exit_bearings_degrees) exactly as often as the plan publishes exits for it."""
    planned_web: np.ndarray = rasterize_planned_web(plan, request, shape)
    counts: list[int] = [len(route_profile.measure_exit_bearings_degrees(planned_web, base)) for base in request.bases]
    published: list[int] = [sum(item.role == layout_planner.ROLE_EXIT and item.base_index == index
                                for item in plan.destinations) for index in range(len(request.bases))]
    return _gate(GATE_INVARIANT, counts, published, counts == published)


def _judge_novelty(novelty: dict[str, novelty_calibration.NoveltyResult] | None) -> dict[str, dict[str, object]]:
    """The trail web and destination novelty plan_layout measured; not judged without a reference."""
    gates: dict[str, dict[str, object]] = {}
    for name in ("web_novelty", "destination_novelty"):
        reading: novelty_calibration.NoveltyResult = (novelty or {}).get(name, {})
        gates[name] = (_gate(GATE_INVARIANT, None, relief_profile.NOVELTY_MAX_CORRELATION, None,
                             "no planet reference map to compare")
                       if not reading else
                       _gate(GATE_INVARIANT, reading["max_reference_correlation"],
                             reading["novelty_warning_correlation"],
                             not novelty_calibration.is_novelty_exceeded(reading)))
    return gates


def _judge_hierarchy_widths(built: PurposeProfile) -> dict[str, object]:
    widths: dict[str, float] = built.tier_width_p50_world
    minor_world: float = widths.get(route_profile.TIER_MINOR, 0.0)
    busy_world: float = min((widths[tier] for tier in (route_profile.TIER_MAIN, route_profile.TIER_SECONDARY)
                             if tier in widths), default=minor_world)
    return _gate(GATE_INVARIANT, {tier: round(width) for tier, width in widths.items()},
                 "main and secondary >= minor", busy_world >= minor_world)


def _judge_learned_checks(built: PurposeProfile, learned: PurposeProfile,
                          has_core: bool) -> dict[str, dict[str, object]]:
    """Learned statistics, each within PURPOSE_GATE_FACTOR_RATIO of the reference's: junctions in open ground,
    corridor agreement (judged only on a corridor graph like the reference's, is_corridor_graph_like_reference;
    otherwise reported with a note) and the core on the main tier (with core_slot)."""
    factor: float = PURPOSE_GATE_FACTOR_RATIO
    gates: dict[str, dict[str, object]] = {
        "junction_open_share": _gate(GATE_LEARNED, round(built.junction_open_share, 3),
                                     round(learned.junction_open_share / factor, 3),
                                     built.junction_open_share >= learned.junction_open_share / factor)}
    agreement_target: float = round(learned.corridor_agreement / factor, 3)
    # Shipped vehicle corridors are passability bands painted round the trails, so agreement there means every band
    # has its trail. Before dressing, slope codes leave most of a session's map vehicle ground, so its corridor
    # skeleton is longer than the whole trail web. Agreement is judged once the corridors are the reference's kind.
    if not is_corridor_graph_like_reference(built, learned):
        built_value: float | None = round(built.corridor_agreement, 3) if built.corridor_km > 0 else None
        note: str = (f"the session's vehicle corridors are not the reference's kind yet "
                     f"({measure_corridor_km_per_km2(built):.2f} km per km2 at p50 {built.corridor_width_p50_world:.0f} "
                     f"vs learned {measure_corridor_km_per_km2(learned):.2f} at "
                     f"{learned.corridor_width_p50_world:.0f}): dressing closes off-trail ground and makes them")
        gates["corridor_agreement"] = _gate(GATE_LEARNED, built_value, agreement_target, None, note)
    else:
        gates["corridor_agreement"] = _gate(GATE_LEARNED, round(built.corridor_agreement, 3), agreement_target,
                                            built.corridor_agreement >= agreement_target)
    learned_core: float = learned.tier_core_share.get(route_profile.TIER_MAIN, 0.0)
    built_core: float = built.tier_core_share.get(route_profile.TIER_MAIN, 0.0)
    gates["core_main_share"] = (_gate(GATE_LEARNED, round(built_core, 3), round(learned_core / factor, 3),
                                      built_core >= learned_core / factor)
                                if has_core and learned_core > 0 else
                                _gate(GATE_LEARNED, round(built_core, 3), round(learned_core, 3), None,
                                      "no core_slot passed or no learned core"))
    return gates


def is_relief_like_reference(corridor_width_p50_world: float, learned: PurposeProfile) -> bool:
    """Whether the generated relief's corridors are as wide as the reference relief's, within
    PURPOSE_GATE_FACTOR_RATIO: both the relief's own heap-gap width (reference.measure_relief_corridor_width_world),
    never the dressed passability corridors, which a generated map has none of yet. False when the reference's was
    not measured."""
    learned_world: float = learned.relief_corridor_width_p50_world
    return learned_world > 0 and learned_world / PURPOSE_GATE_FACTOR_RATIO <= corridor_width_p50_world <= (
        learned_world * PURPOSE_GATE_FACTOR_RATIO)


def measure_corridor_km_per_km2(profile: PurposeProfile) -> float:
    """The corridor skeleton's length per playable square kilometre; 0 when the playable area was not measured."""
    return profile.corridor_km / profile.playable_km2 if profile.playable_km2 > 0 else 0.0


def is_corridor_graph_like_reference(built: PurposeProfile, learned: PurposeProfile) -> bool:
    """Whether the session's vehicle corridors are the reference's kind, both within PURPOSE_GATE_FACTOR_RATIO either
    way: corridor km per playable km2 and corridor width p50. False when either profile has no corridors or no
    playable area measured."""
    for profile in (built, learned):
        if profile.playable_km2 == 0 or profile.corridor_km == 0 or profile.corridor_width_p50_world == 0:
            return False
    density_ratio: float = measure_corridor_km_per_km2(built) / measure_corridor_km_per_km2(learned)
    width_ratio: float = built.corridor_width_p50_world / learned.corridor_width_p50_world
    return all(1 / PURPOSE_GATE_FACTOR_RATIO <= ratio <= PURPOSE_GATE_FACTOR_RATIO
               for ratio in (density_ratio, width_ratio))


def judge_terrain_gates(built: PurposeProfile, learned: PurposeProfile,
                        corridor_width_p50_world: float) -> dict[str, dict[str, object]]:
    """The relief-dependent gates: the trail low-share gap within PURPOSE_GATE_FACTOR_RATIO of
    the learned, and trails beside heaps at most MAX_HEAP_NEAR_SHARE_RATIO of the playable ground's share. Trails can
    keep to valley floors only where the relief has them, so both are judged only when the generated corridors are as
    wide as the reference's (is_relief_like_reference); otherwise not judged, with a note naming the relief."""
    is_judged: bool = is_relief_like_reference(corridor_width_p50_world, learned)
    note: str | None = None
    if learned.relief_corridor_width_p50_world == 0:
        note = "the reference relief's corridor width was not measured (a census row from before it was learned)"
    elif not is_judged:
        note = (f"relief has no valley floors like the reference's (relief corridor p50 "
                f"{corridor_width_p50_world:.0f} vs learned {learned.relief_corridor_width_p50_world:.0f}): the relief "
                "layer is the gap, not the routes")
    low_target: float = learned.trail_low_share_gap / PURPOSE_GATE_FACTOR_RATIO
    heap_near_limit: float = built.playable_heap_near_share * MAX_HEAP_NEAR_SHARE_RATIO
    return {
        "trail_low_share_gap": _gate(GATE_RELIEF, round(built.trail_low_share_gap, 3), round(low_target, 3),
                                     built.trail_low_share_gap >= low_target if is_judged else None, note),
        "trail_heap_near_share": _gate(GATE_RELIEF, round(built.trail_heap_near_share, 3), round(heap_near_limit, 3),
                                       built.trail_heap_near_share <= heap_near_limit if is_judged else None, note)}


def judge_purpose_gate(context: AgentContext, stored: StoredLayoutPlan, has_core: bool,
                       corridor_width_p50_world: float) -> dict[str, dict[str, object]]:
    """The carved trails' purpose census (census.measure_route_purpose_layer) against the learned purpose profile
   , in GATE_CHECKS order. Invariants: every dead end labelled, reach of the
    markers and required places (_judge_reach), base exits as published (_judge_base_exits), web and destination
    novelty under the reference's calibrated warning (novelty_calibration), main and secondary trails no narrower
    than minor ones.
    Learned checks (_judge_learned_checks; corridor agreement only on a corridor graph like the reference's).
    Relief-dependent gates (judge_terrain_gates), judged against the generated relief's corridor width p50."""
    request: layout_planner.LayoutRequest = stored.request
    learned: PurposeProfile | None = request.purpose_profile
    assert learned is not None, "the purpose gate judges a plan with a learned purpose profile"
    core_texture: str = (request.route_profile.core_texture
                         if has_core and request.route_profile is not None else "")
    # The plan's places stand in for those not marked or built yet: the gameplay layer marks the bases, an agent may
    # pass captures and reinforcement points as arguments, and the dressing layer builds the landmarks.
    built: PurposeProfile = census.measure_route_purpose_layer(
        context.document, context.provider, list_planned_places(request, stored.plan), core_texture,
        list_planned_rim_exit_cells(stored.plan))
    if not built.has_trail_network:
        return {"trail_network": _gate(GATE_INVARIANT, False, True, False,
                                       "the painted trails read as no network (reference.find_trail_network)")}
    gates: dict[str, dict[str, object]] = {
        "unlabelled_dead_ends": _gate(GATE_INVARIANT, built.unlabelled_dead_end_count, 0,
                                      built.unlabelled_dead_end_count == 0),
        **_judge_reach(built, learned),
        "base_exits": _judge_base_exits(stored.plan, request, context.document.heights.shape),
        **_judge_novelty(stored.novelty),
        "hierarchy_widths": _judge_hierarchy_widths(built),
        **_judge_learned_checks(built, learned, has_core),
        **judge_terrain_gates(built, learned, corridor_width_p50_world)}
    return dict(sorted(gates.items(), key=lambda item: GATE_CHECKS.index(str(item[1]["check"]))))


def measure_planned_reach_share(plan: layout_planner.LayoutPlan, points: tuple[tuple[float, float], ...]) -> float:
    """The share of points a planned road passes within MARKER_REACH_WORLD of, as measure_balance reaches a capture."""
    if not points:
        return 1.0
    cells_world: np.ndarray = np.array([layout_planner.to_world(cell) for route in plan.routes for cell in route.cells])
    if not len(cells_world):
        return 0.0
    reached: int = sum(bool(np.min(np.hypot(cells_world[:, 0] - x, cells_world[:, 1] - y))
                            <= route_profile.MARKER_REACH_WORLD) for x, y in points)
    return reached / len(points)


def judge_plan_purpose_gate(stored: StoredLayoutPlan, shape: tuple[int, int]) -> dict[str, dict[str, object]]:
    """The purpose gate of a plan without a learned trail network (an urban or paved reference paints none, so
    read_layout_request plans lanes and capture branches): the invariants judged on the plan itself, since the carved
    roads' paint (a street texture) is no trail web the purpose census reads. Every dead end ends at a capture, the
    bases and captures are reached and the trail web and destination patterns are new; base exits, reinforcement and
    landmark reach, the learned and the relief checks are reported as not judged, with the reason."""
    plan: layout_planner.LayoutPlan = stored.plan
    request: layout_planner.LayoutRequest = stored.request
    no_network_reason: str = "the reference paints no trail network to learn from"
    branch_ends: tuple[tuple[float, float], ...] = tuple(route.points[-1] for route in plan.routes
                                                         if route.kind == "branch")
    unlabelled_count: int = sum(min((math.dist(end, capture) for capture in request.captures), default=math.inf)
                                > route_profile.MARKER_REACH_WORLD for end in branch_ends)
    planned_web: np.ndarray = rasterize_planned_web(plan, request, shape)
    exit_counts: list[int] = [len(route_profile.measure_exit_bearings_degrees(planned_web, base))
                            for base in request.bases]
    gates: dict[str, dict[str, object]] = {
        "unlabelled_dead_ends": _gate(GATE_INVARIANT, unlabelled_count, 0, unlabelled_count == 0)}
    for kind, points in ((route_profile.PLACE_BASE, request.bases), (route_profile.PLACE_CAPTURE, request.captures)):
        share: float = measure_planned_reach_share(plan, points)
        gates[f"reach_{kind}"] = _gate(GATE_INVARIANT, round(share, 3), 1.0, share >= 1.0)
    unrouted_note: str = "a plan without a trail network routes lanes and capture branches only"
    gates[f"reach_{route_profile.PLACE_REINFORCEMENT}"] = _gate(
        GATE_INVARIANT, round(measure_planned_reach_share(plan, request.reinforcements), 3), 1.0, None, unrouted_note)
    gates[f"reach_{route_profile.PLACE_STRUCTURE}"] = _gate(
        GATE_INVARIANT, round(measure_planned_reach_share(plan, plan.landmark_sites), 3), 1.0, None, unrouted_note)
    gates["base_exits"] = _gate(GATE_INVARIANT, exit_counts, None, None,
                                "the plan publishes no base exits: without a trail network lanes leave each base "
                                "from its hub")
    gates.update(_judge_novelty(stored.novelty))
    width_ratios: dict[str, float] = {route.tier: route.width_ratio for route in plan.routes}
    minor_ratio: float = width_ratios.get(route_profile.TIER_MINOR, 0.0)
    busy_ratio: float = min((width_ratios[tier] for tier in (route_profile.TIER_MAIN, route_profile.TIER_SECONDARY)
                             if tier in width_ratios), default=minor_ratio)
    gates["hierarchy_widths"] = _gate(GATE_INVARIANT, width_ratios, "main and secondary >= minor",
                                      busy_ratio >= minor_ratio)
    for name in ("junction_open_share", "corridor_agreement", "core_main_share"):
        gates[name] = _gate(GATE_LEARNED, None, None, None, no_network_reason)
    for name in ("trail_low_share_gap", "trail_heap_near_share"):
        gates[name] = _gate(GATE_RELIEF, None, None, None, no_network_reason)
    return gates


def regrade_route(context: AgentContext, arguments: RegradeRouteArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    name: str = arguments["path"]
    route: paths.StoredPath | None = next((path for path in document.sidecar.paths if path.name == name), None)
    if route is None or not paths.is_land_route(route.recipe):
        land_names: list[str] = [path.name for path in document.sidecar.paths if paths.is_land_route(path.recipe)]
        raise AgentToolError(f"No stored land route named {name!r}; stored land routes: {', '.join(land_names) or 'none'}")
    regrade: route_regrade.RegradeResult = route_regrade.regrade_routes(document, frozenset((name,)), "Regrade route")
    notes: list[str] = [*map(route_regrade.describe_trimmed, regrade.trimmed_tips),
                        *map(route_regrade.describe_unregraded, regrade.unregraded)]
    return ToolResult(f"Regraded {len(regrade.regraded_spans)} spans of {name}; {len(regrade.unregraded)} runs left "
                      f"over the climb limit: {regrade.changed} changes", asdict(regrade),
                      warning="; ".join(notes) or None)


def forget_path(context: AgentContext, arguments: ForgetPathArguments) -> ToolResult:
    document: MapDocument = require_land(context)
    name: str = arguments["name"]
    stored_names: list[str] = [path.name for path in document.sidecar.paths]
    if name not in stored_names:
        raise AgentToolError(f"No stored path named {name!r}; stored paths: {', '.join(stored_names) or 'none'}")
    kept: tuple[paths.StoredPath, ...] = tuple(path for path in document.sidecar.paths if path.name != name)
    document.set_sidecar(replace(document.sidecar, paths=kept), label="Forget path")
    return ToolResult(f"Forgot stored path {name}; its carved terrain and texture stay",
                      {"forgotten": name, "stored_paths": [path.name for path in kept]})


class ForgetPathArguments(TypedDict):
    """The forget_path tool's arguments (schema in register_layout_tools): all required."""
    name: str


class RegradeRouteArguments(TypedDict):
    """The regrade_route tool's arguments (schema in register_layout_tools): all required."""
    path: str


class PlanLayoutArguments(TypedDict, total=False):
    """The plan_layout tool's arguments (schema in register_layout_tools): all optional."""
    bases: list[list[float]]
    captures: list[list[float]]
    reinforcements: list[list[float]]
    lane_count: int
    choke_count: int
    seed: int
    avoid: list[list[list[float]]]
    trail_mesh: bool
    family: Family
    reference_map: str
    trail_share_ratio: float
    trail_width: float


class PlanMarkersArguments(TypedDict, total=False):
    """The plan_markers tool's arguments (schema in register_layout_tools): all optional."""
    bases: list[list[float]]
    capture_count: int
    reinforcement_count: int
    seed: int
    family: Family
    reference_map: str


class ApplyLayoutArguments(TypedDict, total=False):
    """The apply_layout tool's arguments (schema in register_layout_tools): all optional."""
    bases: list[list[float]]
    captures: list[list[float]]
    reinforcements: list[list[float]]
    lane_count: int
    choke_count: int
    seed: int
    avoid: list[list[list[float]]]
    trail_mesh: bool
    family: Family
    reference_map: str
    trail_share_ratio: float
    trail_width: float
    recipe: Literal["Dirt road", "Road", "Grade only"]
    texture_slot: int
    width: float
    texture_width: float
    core_slot: int


def register_layout_tools() -> None:
    register(ToolSpec("forget_path", "Forget path", (
        "Remove one stored path record by name (as build_base_site, closed_route and the editor path list show it) "
        "in one undo step. The terrain, texture and passability it carved stay; only the record goes, so it no longer "
        "joins approach roads or closes a stored-path loop. Use it for records left by retried carve_path or apply_layout calls."),
        {"type": "object", "properties": {"name": {"type": "string", "description": "Stored path name, such as \"Path 4\"."}},
         "required": ["name"], "additionalProperties": False}, True, forget_path))
    register(ToolSpec("regrade_route", "Regrade route", (
        "Regrade one stored land route in one undo step: ramp its bed along its own course over every run steeper "
        "than the climb limit, from before the run to after it and as long as its height change needs, so an even "
        "incline smoothing cannot remove passes. Bridge decks and their pads, water, recorded plates and protected "
        "regions keep their heights, as do other stored routes' beds (a ramp that puts another route over the limit "
        "is undone); a dead-end tip no ramp fits, such as one climbing a rim mass, is cut back to its last stretch "
        "under the limit. The result lists each run it could not regrade with the reason. apply_layout "
        "already regrades every stored route; use this after later edits steepen one (playability_report names it)."),
        {"type": "object", "properties": {"path": {"type": "string", "description": "Stored path name, such as \"Path 9\"."}},
         "required": ["path"], "additionalProperties": False}, True, regrade_route))
    register(ToolSpec("plan_layout", "Plan layout", (
        "Plan the lane graph on finished terrain; no map edits. Stores this exact plan and terrain revision for apply_layout. Returns base-to-base lanes and dead-end capture "
        "branches as world polylines bending around high ground and the frame, choke polygons (existing, or flank "
        "hills to raise), landmark sites off the base-to-base axis, per-team road distance to each capture, rule "
        "checks (no ring roads, lanes split by a landform, a lane ending at a capture, balance, no mirror image), "
        "suggested shape_landform calls and an overlay image. Roads cross water (Water passability, river ribbons) "
        "only on place_bridge bridges or carve_path Fords, laid along each; crossings names the deck or ford each road "
        "crosses. Where a stored river or canyon splits the bases and lanes share a crossing or lack one, it warns "
        "and suggested_crossings gives place_bridge start and end points: place them, then plan again. "
        "Apply immediately with the same arguments; terrain or marker changes require an explicit replan. "
        f"Team distance spread under {MAX_APPLY_BALANCE_SPREAD_RATIO:.0%} may be applied with a pad-placement warning."),
        {"type": "object", "properties": PLAN_PROPERTIES, "additionalProperties": False},
        False, plan_layout, stage_on_worker=True))
    register(ToolSpec("plan_markers", "Plan markers", (
        "Choose capture and reinforcement point positions before routes; no map edits. Each marker stands at one of "
        "the session's own clearings or pockets, in pairs, one on each team's side, whose least-cost walks from the "
        "two bases match crosswise, so the roads plan_layout joins them by are fair by construction. One pair is the "
        "lane pair (on_lane): the lanes run by way of it. A capture off the lanes is served by one trail to a lane, "
        "so its pair is matched on the roads that trail is predicted to give each team "
        "(planned_team_road_world_units), and fewer pairs are returned, with a warning, when none matches. Returns "
        "captures and reinforcements (place them with place_marker, or pass them to plan_layout), each marker's "
        "place and walk from each base, the captures' walk spread and their predicted road spread. Counts default "
        "to the reference's own."),
        {"type": "object", "properties": {
            "bases": PLAN_PROPERTIES["bases"],
            "capture_count": {"type": "integer", "minimum": 1,
                              "description": "Captures wanted, rounded up to a pair per team; default the "
                                             "reference's count, else (no reference count, or a reference without "
                                             f"captures) {DEFAULT_CAPTURE_COUNT}."},
            "reinforcement_count": {"type": "integer", "minimum": 0,
                                    "description": "Reinforcement points wanted, rounded up to a pair per team; "
                                                   "default the reference's count, else none."},
            "seed": {"type": "integer"},
            "family": PLAN_PROPERTIES["family"],
            "reference_map": PLAN_PROPERTIES["reference_map"]},
         "additionalProperties": False}, False, plan_markers))
    register(ToolSpec("apply_layout", "Apply layout", (
        "Carve the exact stored plan_layout result with the same arguments and seed in one undo step using a "
        "road recipe and texture slot. Refuses with a replan message naming changed terrain, bounds or markers; never silently replans. "
        "Keeps every place_bridge deck, its abutment pads and the water as they are, so bridges placed first survive. "
        f"Accepts team distance spread under {MAX_APPLY_BALANCE_SPREAD_RATIO:.0%}, warning to fix remaining imbalance with pad placement. Shape landforms before the final plan."),
        {"type": "object", "properties": {
            **PLAN_PROPERTIES,
            "recipe": {"type": "string", "enum": list(ROAD_RECIPES),
                       "description": f"Stored-path road recipe; none carves a bed. Default {TRAIL_RECIPE} where the "
                                      f"learned routes paint trails, else {GRADE_ONLY_RECIPE} ({TRAIL_RECIPE}'s "
                                      "grading with no paint)."},
            "texture_slot": {"type": "integer", "minimum": 0,
                             "description": f"Road texture slot; required for {TRAIL_RECIPE} and Road."},
            "width": {"type": "number", "minimum": paths.RANGES["width"][1], "maximum": paths.RANGES["width"][2],
                      "description": "Road width override in world units."},
            "texture_width": {"type": "number", "minimum": paths.RANGES["texture_width"][1],
                              "maximum": paths.RANGES["texture_width"][2],
                              "description": "Painted width in world units; default the carved width in the recipe's "
                                             f"proportion ({TRAIL_RECIPE} paints "
                                             f"{paths.PRESETS[TRAIL_RECIPE].texture_width:g} of every "
                                             f"{paths.PRESETS[TRAIL_RECIPE].width:g}), the width plan_layout "
                                             "measures the trail share at."},
            "core_slot": {"type": "integer", "minimum": 0,
                          "description": "Trail web only: the slot holding the learned core texture "
                                         "(route_profile.core_texture, such as shipped Endor's sand), painted down "
                                         "the middle of the busiest roads at the learned core width."}},
         "additionalProperties": False}, True, apply_layout, prepare=prepare_layout_reference))
