"""Purpose router (layered map method, Tasks R3 and R3c, R4's purpose gate): plan_markers stands the markers on fair
ground, plan_destinations and plan_purpose_routes lead every trail somewhere, apply_layout's purpose gate judges that
by class, and the one network rule picks which references get a trail web. Synthetic census rows carry Endor-like and
Yavin-like route and purpose profiles (test_agent_routes_layer has the session helpers); novelty and the shipped
network verdicts need TEDEDIT_GAME_ROOT."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from tededit import headless, shaping, slope_map, slope_rule
from tededit.agent.authoring import layout_planner, relief_profile, relief_raster, route_profile, sites
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import (AgentContext, base_backing, census, layer_profiles, playability, reference, regularity, run_tool,
                           tools_layout, tools_water)
from tededit.agent.registry import AgentToolError
from tededit.agent.results import ToolResult
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from tededit.agent.authoring.route_profile import NO_ROUTE_PROFILE, PurposeProfile, RouteProfile
from test_agent_routes_layer import (DAGOBAH_MAP, DIRT_SLOT, ENDOR_MAP, ENDOR_PURPOSE, ENDOR_ROUTES, SAND_SLOT,
                                     SAND_TEXTURE, SEEDS, SHIPPED_SIDE_WORLD, TATOOINE_MAP, layout_arguments,
                                     make_layer_row, make_session, plan_with_fair_markers)
from test_agent_relief_massifs import BACKING_BASES_WORLD, make_backing_context
from test_agent_terrain_w7 import configured_game_root

YAVIN_MAP = "DATA/ART/MAPS/_MP_LAND_YAVIN.TED"
# Shipped Yavin's route and purpose census (2026-11-11), rounded: a denser web of narrower minor trails, two or three
# exits per base and no ponds.
YAVIN_ROUTES = RouteProfile(
    trail_share=0.253, width_p50_world=80.0, width_p90_world=164.9, junctions_per_km=1.873, dead_ends_per_km=1.906,
    enclosed_cells_per_km2=0.546, enclosed_cell_hectares=(16.7, 65.5), mean_route_slope_degrees=2.97,
    heap_overlap_share=0.006, has_loops=True, core_texture=SAND_TEXTURE, core_width_ratio=0.277,
    core_skeleton_share=0.393, ring_road_count=0, coverage_gap_p90_world=475.0, rim_share_ratio=0.387)
# Its corridor km is shipped Yavin's (17.3 km on its 12.82 playable km2, 1.35 per km2), which the corridor_agreement
# gate compares; its corridor width stays Endor's 360 (shipped Yavin 402) because the planner reads it.
YAVIN_PURPOSE: PurposeProfile = replace(
    ENDOR_PURPOSE, corridor_km=17.3,
    destination_counts={"base": 2, "capture": 2, "reinforcement": 5, "pad": 23, "structure": 0, "pond": 0,
                        "rim_exit": 1, "overlook": 16, "pocket": 28, "clearing": 18, "prop_cluster": 21},
    corridor_base_exit_mean=2.5, trail_base_exit_mean=3.0, dead_end_count=57, junction_count=56,
    dead_end_label_shares={"pad": 0.298, "prop_cluster": 0.246, "base": 0.175, "clearing": 0.14,
                           "reinforcement": 0.035, "pocket": 0.035, "overlook": 0.035, "capture": 0.018,
                           "rim_exit": 0.018},
    junction_open_share=0.875,
    reach_shares={"base": 1.0, "capture": 0.5, "reinforcement": 1.0, "pad": 0.957, "rim_exit": 0.0, "overlook": 0.75,
                  "pocket": 0.786, "clearing": 1.0, "prop_cluster": 0.476},
    trail_low_share_gap=0.122, trail_heap_near_share=0.072, playable_heap_near_share=0.299, corridor_agreement=0.939,
    tier_width_p50_world={"main": 89.4, "secondary": 89.4, "pad": 56.6, "minor": 40.0},
    tier_core_share={"main": 0.5, "secondary": 0.568, "pad": 0.365, "minor": 0.321},
    corridor_base_exit_range=(2, 3), playable_km2=12.82, relief_corridor_width_p50_world=560.0)
# A planet without a trail network: only its places and corridors are measured.
NO_NETWORK_PURPOSE: PurposeProfile = replace(
    ENDOR_PURPOSE, has_trail_network=False, trail_base_exit_mean=None, dead_end_count=None, junction_count=None,
    dead_end_label_shares={}, unlabelled_dead_end_count=None, junction_open_share=None, reach_shares={},
    trail_low_share_gap=None, trail_heap_near_share=None, corridor_agreement=None, tier_width_p50_world={},
    tier_core_share={})
ROUTER_ROWS: list[census.CensusRow] = [
    make_layer_row(ENDOR_MAP, "Endor", ENDOR_ROUTES, ENDOR_PURPOSE),
    make_layer_row(YAVIN_MAP, "Yavin", YAVIN_ROUTES, YAVIN_PURPOSE),
    make_layer_row(TATOOINE_MAP, "Tatooine", NO_ROUTE_PROFILE, NO_NETWORK_PURPOSE),
    make_layer_row(DAGOBAH_MAP, "Dagobah", NO_ROUTE_PROFILE, NO_NETWORK_PURPOSE),
]
WEB_PLANETS: tuple[str, ...] = ("Endor", "Yavin")
# Design decision 1: the shipped maps the one network rule reads as a trail network, and some it does not. Yavin's
# dirt web is ground-zone paint, not trails.
NETWORK_PLANETS: tuple[str, ...] = ("Endor", "Felucia")
NO_NETWORK_PLANETS: tuple[str, ...] = ("Tatooine", "Dagobah", "Yavin")
# Learned checks are judged on their median over the seeds; no single seed may fall under this share of its target
#.
OUTLIER_TARGET_RATIO = 0.5
# A trail's skeleton dead end lies within this many painted widths of its painted end: thinning the flat-cut tip and
# pruning its fork pull it back by up to about one width (test_place_trails_end_where_the_census_serves_a_place).
DEAD_END_MATCH_WIDTHS = 2.0
# A synthetic valley between two ridges (test_trails_keep_to_a_valley_floor): the map, the valley's middle line
# winding along x, the ridges either side, and the floor band a trail must keep to.
VALLEY_SIDE_VERTICES = 161
VALLEY_PLAYABLE_INSET_VERTICES = 10
VALLEY_HALF_WIDTH_WORLD = 400.0
VALLEY_BEND_AMPLITUDE_WORLD = 300.0
VALLEY_BEND_WAVELENGTH_WORLD = 2400.0
RIDGE_HEIGHT_WORLD = 120.0
RIDGE_SIGMA_WORLD = 60.0
# Ridge ground over this height is heap ground. The floor is the valley's middle 30%: without the corridor-floor
# toll a trail cuts the inside of each bend and leaves it.
RIDGE_HEAP_MIN_WORLD = 30.0
FLOOR_HALF_WIDTH_WORLD = VALLEY_HALF_WIDTH_WORLD * 0.3
VALLEY_ENDS_X_WORLD: tuple[float, float] = (500.0, 2700.0)
VALLEY_TRAIL_WIDTH_WORLD = 80.0
# Relief corridor widths the relief-qualified gates are judged at: a heaps-on-a-plain relief far narrower than shipped
# Endor's relief corridors (ENDOR_PURPOSE.relief_corridor_width_p50_world), and one near them.
UNLIKE_CORRIDOR_WORLD = 150.0
LIKE_CORRIDOR_WORLD = 450.0
# A flat map with a river between the bases (test_river_captures_come_in_fair_pairs), the shape of the real an earlier forest test
# map: 6200 units a side, playable 680 in from the edge, a 240-wide river down the middle crossed at bridges this
# share of the side down it, and the bases either side of the river. The agent's map had one passable crossing when it
# got no captures, and two later.
RIVER_SIDE_VERTICES = 311
RIVER_PLAYABLE_INSET_WORLD = 680.0
RIVER_HALF_WIDTH_WORLD = 120.0
RIVER_BRIDGE_HALF_WIDTH_WORLD = 120.0
RIVER_BRIDGE_LAYOUTS: dict[str, tuple[float, ...]] = {"one bridge": (0.34,), "two bridges": (0.34, 0.68)}
RIVER_BASES_WORLD: tuple[tuple[float, float], tuple[float, float]] = ((1240.0, 2960.0), (4980.0, 3230.0))
RIVER_CAPTURE_PAIRS = 4
# One bridge leaves room for fewer fair pairs than asked: plan_markers returns fewer rather than unfair ones.
RIVER_MIN_CAPTURE_PAIRS = 2
# plan_markers flags one lane pair: a lane capture on each flank.
LANE_CAPTURE_COUNT = 2
RIVER_REINFORCEMENT_PAIRS = 2
RIVER_SEEDS: tuple[int, ...] = (1511, 1512, 1513)
NO_NETWORK_LANE_COUNT = 2
# Outside every session's playable area, so no road reaches a capture there.
OFF_MAP_CAPTURE_WORLD: tuple[int, int] = (60, 60)
# A ridge across the middle of a flat map between two bases (test_lanes_keep_under_the_climb_limit): its Gaussian
# flanks peak at about 25 degrees, over the 16.26-degree climb limit and under the 30-degree road limit, with a notch
# near the top edge as the one gentle way across, or none.
RIDGE_MAP_SIDE_VERTICES = 161
RIDGE_PLAYABLE_INSET_VERTICES = 10
RIDGE_CREST_HEIGHT_WORLD = 120.0
RIDGE_FLANK_SIGMA_WORLD = 156.0
RIDGE_NOTCH_Y_RATIO = 0.8
RIDGE_NOTCH_SIGMA_WORLD = 260.0
RIDGE_BASE_X_RATIOS: tuple[float, float] = (0.2, 0.8)
RIDGE_BASE_Y_RATIO = 0.5
# Markers asked for across the ridge with no notch (test_markers_stand_under_the_climb_limit).
RIDGE_CAPTURE_PAIRS = 2
RIDGE_REINFORCEMENT_PAIRS = 2
# A join from the grid's corner to a road down one column, with blocked ground (a pond band) beside the road on the
# first rows (test_a_join_keeps_off_blocked_ground_beside_the_road).
JOIN_GRID_CELLS = 9
JOIN_ROAD_COLUMN = 4
JOIN_BAND_ROWS = 5
# Flat ground with two square ponds' keep-off ground (vertex row and column slices), far from the bases on the bottom
# rows, and the first pond's shore point (test_every_pond_gets_a_band, test_a_later_lane_keeps_to_the_earlier_lane).
BAND_MAP_SIDE_VERTICES = 161
BAND_PLAYABLE_INSET_VERTICES = 4
BAND_POND_VERTEX_SLICES: tuple[tuple[slice, slice], ...] = ((slice(30, 41), slice(60, 71)),
                                                            (slice(110, 121), slice(60, 71)))
BAND_BASES_WORLD: tuple[tuple[float, float], tuple[float, float]] = ((400.0, 2800.0), (2800.0, 2800.0))
BAND_POND_SHORE_WORLD: tuple[float, float] = (1300.0, 700.0)
# A second planned pond's shore point below the first pond, inside its band: two ponds whose keep-off rings merged
# (test_ponds_on_one_keep_off_piece_share_its_band).
BAND_SECOND_SHORE_WORLD: tuple[float, float] = (1300.0, 880.0)
# Planning-cell rows of a lane through each pond's band, beside its keep-off ground, from column to column across it.
BAND_LANE_ROWS: tuple[int, int] = (13, 52)
BAND_LANE_COLUMNS: tuple[int, int] = (20, 46)
# A leg from one side of the first pond's band to the other, on a row through the pond itself, so it must pass the
# pond above or below.
BAND_LEG_ROW = 16
BAND_LEG_COLUMNS: tuple[int, int] = (20, 45)
# Generated valleys on flat ground (test_lanes_follow_the_generated_valley): massifs everywhere but a winding band, its
# middle line the skeleton; a lane must keep inside the band.
GENERATED_VALLEY_HALF_WIDTH_WORLD = 240.0
# A carved-road check (test_carved_roads_over_the_climb_limit_are_named): flat ground, then a ramp rising this many
# height steps per vertex, steep at any height scale the kernel uses.
CARVED_SIDE_VERTICES = 41
CARVED_RAMP_STEPS_PER_VERTEX = 400
CARVED_ROAD_WIDTH_WORLD = 80.0
# Points along a dense carved curve (test_climb_warning_names_the_fix_its_cause_needs).
CARVED_CURVE_POINTS = 60
# Dressing as shipped Endor and Yavin show it (test_corridor_agreement_passes_once_off_trail_ground_is_closed): vehicle
# ground farther than this from the trail web is closed, since their corridors run p50 360-400 wide on 89-wide trails.
SHOULDER_CELLS = 7
# A generated session's vehicle corridors before dressing (2.2-2.5 km per km2 at p50 534-671), against shipped
# Endor's 1.53 at 360 (test_corridor_graph_is_like_the_reference_only_at_its_density_and_width).
UNDRESSED_CORRIDOR_KM_PER_KM2 = 2.4
UNDRESSED_CORRIDOR_WIDTH_WORLD = 600.0

# Flat open ground with a square pond keep-off ring, as vertex slices (test_rim_exits_keep_off_pond_rings): the
# ring's outer and inner squares, and planning cells (layout_planner.COARSE_STEP_VERTICES 2 vertices a side) in the
# ring, sealed inside it, and outside it.
RING_MAP_SIDE_VERTICES = 41
RING_OUTER_VERTICES = slice(10, 31)
RING_INNER_VERTICES = slice(14, 27)
RING_CELL: tuple[int, int] = (5, 10)
SEALED_CELL: tuple[int, int] = (10, 10)
OPEN_CELL: tuple[int, int] = (2, 2)

# The temperate replay's small clearing (test_a_clearing_trail_tip_stays_where_the_census_reads_the_clearing): its
# open radius at the middle, the trail's planning-cell end past the middle, and the painted width it overran by;
# and a clearing open far wider, which keeps the full overrun.
SMALL_CLEARING_REACH_WORLD = 215.0
WIDE_CLEARING_REACH_WORLD = 430.0
CLEARING_END_PAST_MIDDLE_WORLD = 20.0
CLEARING_OVERRUN_WORLD = 111.8
# Pocket ground running down a vertex grid from a trail end (test_a_pocket_trail_tip_stays_on_the_pocket_ground):
# vertex columns that read as the pocket, the trail end's vertex, the row the ground narrows from and the column it
# loses there (the walls closing in on one side, Endor seed 0), and the full width the paint runs on.
POCKET_GROUND_SIDE_VERTICES = 30
POCKET_GROUND_COLUMNS: tuple[int, int] = (4, 9)
POCKET_TRAIL_END_VERTEX: tuple[int, int] = (5, 6)
POCKET_NARROWING_ROW = 8
POCKET_NARROWING_COLUMN = 7
POCKET_OVERRUN_WORLD = 111.8

BACKING_EXIT_TEST_SEEDS: tuple[int, ...] = (0, 1, 2)
BACKING_EXIT_LANE_COUNT = 2


@pytest.fixture
def router_rows(monkeypatch: pytest.MonkeyPatch) -> list[census.CensusRow]:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: ROUTER_ROWS)
    return ROUTER_ROWS


@dataclass(frozen=True)
class AppliedSession:
    """A planet's generated session after plan_markers, plan_layout and apply_layout with the sand core."""
    context: AgentContext
    places: tuple[layout_planner.Place, ...]   # the session's places before the routes were carved
    arguments: dict[str, Any]
    plan: dict[str, Any]                       # plan_layout's result
    gate: dict[str, dict[str, Any]]            # apply_layout's purpose gate


# Each (planet, seed) session is built once per test process: several tests read the same plan and gate.
_APPLIED_SESSIONS: dict[tuple[str, int], AppliedSession] = {}


def apply_session(planet: str, seed: int) -> AppliedSession:
    """The planet's seeded session with fair markers, its first plan and that plan applied, on ROUTER_ROWS."""
    key: tuple[str, int] = (planet, seed)
    if key in _APPLIED_SESSIONS:
        return _APPLIED_SESSIONS[key]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: ROUTER_ROWS)
        context: AgentContext = make_session(planet, seed)
        places: tuple[layout_planner.Place, ...] = tools_layout.read_session_places(context)
        arguments: dict[str, Any] = layout_arguments(context, seed)
        plan: dict[str, Any] = run_tool(context, "plan_layout", arguments).data
        applied: ToolResult = run_tool(context, "apply_layout", {
            **arguments, "recipe": "Dirt road", "texture_slot": DIRT_SLOT, "core_slot": SAND_SLOT})
    _APPLIED_SESSIONS[key] = AppliedSession(context, places, arguments, plan, applied.data["purpose_gate"])
    return _APPLIED_SESSIONS[key]


def read_stored_plan(session: AppliedSession) -> tools_layout.StoredLayoutPlan:
    return session.context.document._agent_layout_plan


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_markers_stand_on_matched_ground(planet: str, seed: int) -> None:
    """Fair by construction: plan_markers' captures give a spread apply_layout accepts on the first
    plan, with no nudging, and every marker stands at one of the session's clearings or pockets, else on the open
    ground lattice where no pair of places matches (between massifs the bases' walks often meet in a valley with no
    clearing on it: the lane pair stands there). Most stand at places."""
    session: AppliedSession = apply_session(planet, seed)
    assert session.plan["checks"]["balance_spread_ratio"] < tools_layout.MAX_APPLY_BALANCE_SPREAD_RATIO, (
        session.plan["checks"], session.plan["capture_balance"])
    marker_places: set[tuple[float, float]] = {place.position for place in session.places
                                               if place.kind in layout_planner.MARKER_PLACE_KINDS}
    markers: list[tuple[float, float]] = [tuple(map(float, position)) for position in
                                          (*session.arguments["captures"], *session.arguments["reinforcements"])]
    off_places: list[tuple[float, float]] = [position for position in markers if position not in marker_places]
    for position in off_places:
        assert all(value % layout_planner.OPEN_GROUND_SPACING_WORLD == 0 for value in position), position
    assert len(off_places) * 2 < len(markers), off_places


@pytest.mark.parametrize("planet", WEB_PLANETS)
def test_plan_layout_result_serializes_as_json(planet: str) -> None:
    # The MCP server sends results as JSON; a numpy count in the trail web broke plan_layout for a real agent.
    json.dumps(apply_session(planet, SEEDS[0]).plan)


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_each_capture_is_joined_once(planet: str, seed: int) -> None:
    """No fair links: a capture is served by the lane routed by it or by exactly one trail ending at it."""
    stored: tools_layout.StoredLayoutPlan = read_stored_plan(apply_session(planet, seed))
    lane_points_world: np.ndarray = np.array([layout_planner.to_world(cell) for route in stored.plan.routes
                                              if route.kind == "lane" for cell in route.cells])
    for capture in stored.request.captures:
        trails: int = sum(route.ends_at == route_profile.PLACE_CAPTURE and route.points[-1] == capture
                          for route in stored.plan.routes)
        lane_gap_world: float = float(np.min(np.hypot(*(lane_points_world - capture).T)))
        on_lane: bool = lane_gap_world <= route_profile.MARKER_REACH_WORLD
        assert trails + on_lane == 1, (capture, trails, on_lane)


def test_later_trails_never_raise_the_team_spread(router_rows: list[census.CensusRow],
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """The balance ratchet: once the markers are joined, the spread may not rise past the larger of
    BALANCE_TOLERANCE_RATIO and the spread then."""
    spreads_after_markers: list[float] = []
    real_plan_marker_trails = layout_planner.plan_marker_trails

    def record_marker_trails(router: Any) -> None:
        real_plan_marker_trails(router)
        spreads_after_markers.append(layout_planner.measure_balance(router.list_network(), router.request,
                                                                    router.grid.base_cost.shape)[1])

    monkeypatch.setattr(layout_planner, "plan_marker_trails", record_marker_trails)
    context: AgentContext = make_session("Endor", SEEDS[0])
    run_tool(context, "plan_layout", layout_arguments(context, SEEDS[0]))
    stored: tools_layout.StoredLayoutPlan = context.document._agent_layout_plan
    final_spread_ratio: float = stored.plan.checks.balance_spread_ratio
    assert spreads_after_markers
    assert final_spread_ratio <= max(layout_planner.BALANCE_TOLERANCE_RATIO, *spreads_after_markers) + 1e-9


def list_pond_rings(stored: tools_layout.StoredLayoutPlan, document: MapDocument) -> list[np.ndarray]:
    """Planning-cell regions the planned roads close round one of the document's recorded ponds
    (layout_planner.list_pond_rings): one touch serves a pond, so no plan may close one."""
    step: int = layout_planner.COARSE_STEP_VERTICES
    ponds: np.ndarray = tools_water.rasterize_pond_keep_off(document)[::step, ::step]
    roads: np.ndarray = np.zeros(ponds.shape, dtype=bool)
    for route in stored.plan.routes:
        roads[tuple(np.array(route.cells).T)] = True
    return layout_planner.list_pond_rings(roads, ponds)


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_a_pond_is_a_leaf(planet: str, seed: int) -> None:
    """A pond is touched once: no planned road closes a ring round a pond, at most one road runs
    inside any pond's band (trails along two sides of a pond read as a ring even when they do not close one), and no
    junction stands within a shore's reach of a pond. Ground just round a base's approach ring is left out: trails
    there leave by a base exit, which the pond bands do not govern."""
    session: AppliedSession = apply_session(planet, seed)
    stored: tools_layout.StoredLayoutPlan = read_stored_plan(session)
    document: MapDocument = session.context.document
    assert not list_pond_rings(stored, document)
    step: int = layout_planner.COARSE_STEP_VERTICES
    shore: np.ndarray = tools_water.rasterize_pond_keep_off(document, reference.SHORE_REACH_WORLD)[::step, ::step]
    adjacency: dict[tuple[int, int], set[tuple[int, int]]] = layout_planner._build_adjacency(
        [route.cells for route in stored.plan.routes])
    approach_discs: np.ndarray = layout_planner.find_approach_discs(shore.shape, stored.request)
    approach_rings: np.ndarray = relief_raster.grow_mask(approach_discs, 1)
    junctions: list[tuple[int, int]] = [cell for cell, neighbours in adjacency.items()
                                        if len(neighbours) >= layout_planner.JUNCTION_MIN_ROADS]
    assert not [cell for cell in junctions if shore[cell] and not approach_rings[cell]]
    exit_ground: np.ndarray = relief_raster.grow_mask(approach_discs, layout_planner.POND_SIDE_STEPS)
    keep_off: np.ndarray = tools_water.rasterize_pond_keep_off(document)[::step, ::step]
    labels: np.ndarray
    count: int
    labels, count = relief_raster.label_components(keep_off)
    for label in range(1, count + 1):
        band: np.ndarray = relief_raster.grow_mask(labels == label, layout_planner.POND_SIDE_STEPS) & ~exit_ground
        # Lanes on the same cells inside a band are one road there: a later lane inside a band an earlier lane runs in
        # keeps to that lane's cells (the later-lane rule), so footprints are counted, not routes.
        footprints: dict[frozenset[tuple[int, int]], list[str]] = {}
        for route in stored.plan.routes:
            inside: frozenset[tuple[int, int]] = frozenset(cell for cell in route.cells if band[cell])
            if inside:
                footprints.setdefault(inside, []).append(f"{route.kind} to {route.ends_at}")
        assert len(footprints) <= 1, (label, list(footprints.values()))


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_place_trails_end_where_the_census_serves_a_place(planet: str, seed: int) -> None:
    """Every road leads somewhere, as the census reads it: the skeleton dead end of each trail planned to end at a
    place (a pond, clearing, overlook, pocket or rim exit) lies where the census's serves masks label it, so the
    purpose gate's unlabelled dead ends name no planned trail (Endor seeds 0 and 2, Yavin seeds 1 and 2 had one)."""
    session: AppliedSession = apply_session(planet, seed)
    stored: tools_layout.StoredLayoutPlan = read_stored_plan(session)
    document: MapDocument = session.context.document
    web: np.ndarray = reference.find_trail_network(document)
    dead_ends: np.ndarray = np.array(route_profile.list_dead_end_cells(
        route_profile.prune_spurs(regularity.thin_road_mask(web))))
    serves_masks: dict[str, np.ndarray] = reference.read_destination_map(
        document, session.context.provider, reference.find_corridor_skeleton(document),
        tools_layout.list_planned_places(stored.request, stored.plan)).serves_masks
    for index, route in enumerate(stored.plan.routes):
        if route.ends_at not in layout_planner.SERVED_PLACE_KINDS:
            continue
        painted_end: tuple[float, float] = route.painted_tip or route.points[-1]
        gaps_world: np.ndarray = np.hypot(dead_ends[:, 1] * shaping.CELL - painted_end[0],
                                          dead_ends[:, 0] * shaping.CELL - painted_end[1])
        match_world: float = DEAD_END_MATCH_WIDTHS * stored.request.trail_width_world * route.width_ratio
        # A tip the paint merges into another road leaves no dead end of its own to label.
        if gaps_world.min() > match_world:
            continue
        dead_end: tuple[int, int] = tuple(dead_ends[int(np.argmin(gaps_world))])
        label: str = route_profile.label_cell(serves_masks, dead_end)
        assert label != route_profile.NO_PLACE_LABEL, (index, route.ends_at, painted_end, dead_end)


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_base_exits_are_the_published_ones(planet: str, seed: int) -> None:
    """The plan's exits are the truth: each base is left by as many paths as the reference's bases
    (design decision 2), or the plan says why not (a base hemmed in by massifs has fewer bearings under the climb limit),
    and the planned web crosses each approach ring exactly where a published exit is."""
    session: AppliedSession = apply_session(planet, seed)
    stored: tools_layout.StoredLayoutPlan = read_stored_plan(session)
    learned: PurposeProfile | None = stored.request.purpose_profile
    assert learned is not None
    fewest, most = learned.corridor_base_exit_range
    planned_web: np.ndarray = tools_layout.rasterize_planned_web(stored.plan, stored.request,
                                                                 session.context.document.heights.shape)
    exits: list[dict[str, Any]] = [item for item in session.plan["destinations"]
                                   if item["kind"] == layout_planner.DESTINATION_BASE_EXIT]
    for base_index, base in enumerate(stored.request.bases):
        crossings: int = len(route_profile.measure_exit_bearings_degrees(planned_web, base))
        published: int = sum(item["base"] == base_index for item in exits)
        is_shortfall_warned: bool = any(warning.startswith(f"Base {base_index} at ")
                                        for warning in session.plan["warnings"])
        assert fewest <= crossings or is_shortfall_warned, (base_index, crossings)
        assert crossings <= most, (base_index, crossings)
        assert crossings == published, (base_index, crossings, published)


@pytest.mark.parametrize("planet", WEB_PLANETS)
def test_purpose_gates_by_class(planet: str) -> None:
    """invariants hold on each seed (every trail ends at what it serves, every
    landmark reached without snapping); learned statistics are checks on the seeds' median, with no seed under
    OUTLIER_TARGET_RATIO of its target; relief-dependent gates are reported, and say why when not judged."""
    gates: list[dict[str, dict[str, Any]]] = [apply_session(planet, seed).gate for seed in SEEDS]
    learned_values: dict[str, list[float]] = {}
    learned_targets: dict[str, float] = {}
    for seed, gate in zip(SEEDS, gates):
        stored: tools_layout.StoredLayoutPlan = read_stored_plan(apply_session(planet, seed))
        labels: set[str] = {*route_profile.PLACE_KINDS, layout_planner.DESTINATION_LANDMARK,
                            layout_planner.ROUTE_END_ROAD}
        assert all(route.ends_at in labels for route in stored.plan.routes if route.kind == "trail")
        assert gate["unlabelled_dead_ends"]["value"] == 0, (seed, gate["unlabelled_dead_ends"])
        assert gate.get("reach_structure", {"value": 1.0})["value"] == 1.0, (seed, gate["reach_structure"])
        for name, entry in gate.items():
            if entry["check"] == tools_layout.GATE_INVARIANT:
                assert entry["is_passing"] is not False, (seed, name, entry)
            elif entry["check"] == tools_layout.GATE_LEARNED and entry["is_passing"] is not None:
                learned_values.setdefault(name, []).append(entry["value"])
                learned_targets[name] = entry["target"]
            elif entry["check"] == tools_layout.GATE_RELIEF and entry["is_passing"] is None:
                assert "relief" in entry["note"], (seed, name, entry)
    assert learned_values
    for name, values in learned_values.items():
        assert float(np.median(values)) >= learned_targets[name], (name, values, learned_targets[name])
        assert min(values) >= learned_targets[name] * OUTLIER_TARGET_RATIO, (name, values, learned_targets[name])


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_corridor_agreement_waits_for_trail_made_corridors(planet: str, seed: int) -> None:
    """Before dressing a session's vehicle ground is nearly the whole map, a corridor graph unlike the reference's
    trail-made bands: corridor_agreement is reported with its value and a note, not judged."""
    entry: dict[str, Any] = apply_session(planet, seed).gate["corridor_agreement"]
    assert entry["is_passing"] is None, entry
    assert isinstance(entry["value"], float), entry
    assert "corridor" in entry["note"], entry


@pytest.mark.parametrize("planet", WEB_PLANETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_corridor_agreement_passes_once_off_trail_ground_is_closed(planet: str, seed: int,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """The same plan, with ground farther than SHOULDER_CELLS from the trail web closed as shipped dressing closes
    it, has corridors like the reference's, and they follow the trails: the gate is judged and passes."""
    session: AppliedSession = apply_session(planet, seed)
    document: MapDocument = session.context.document
    read_crossable: Callable[[MapDocument, str], np.ndarray] = reference.find_crossable_mask
    monkeypatch.setattr(reference, "find_crossable_mask", lambda dressed, mobility: (
        read_crossable(dressed, mobility)
        & relief_raster.grow_mask(reference.find_trail_network(dressed), SHOULDER_CELLS)))
    gate: dict[str, dict[str, object]] = tools_layout.judge_purpose_gate(
        session.context, read_stored_plan(session), True, reference.measure_relief_corridor_width_world(document))
    assert gate["corridor_agreement"]["is_passing"] is True, gate["corridor_agreement"]


def test_corridor_graph_is_like_the_reference_only_at_its_density_and_width() -> None:
    """is_corridor_graph_like_reference: like at the learned corridor density and width; unlike at an undressed
    session's density or width; never like without a measured playable area."""
    undressed_km: float = UNDRESSED_CORRIDOR_KM_PER_KM2 * ENDOR_PURPOSE.playable_km2
    assert tools_layout.is_corridor_graph_like_reference(ENDOR_PURPOSE, ENDOR_PURPOSE)
    assert not tools_layout.is_corridor_graph_like_reference(replace(ENDOR_PURPOSE, corridor_km=undressed_km),
                                                             ENDOR_PURPOSE)
    assert not tools_layout.is_corridor_graph_like_reference(
        replace(ENDOR_PURPOSE, corridor_width_p50_world=UNDRESSED_CORRIDOR_WIDTH_WORLD), ENDOR_PURPOSE)
    assert not tools_layout.is_corridor_graph_like_reference(replace(ENDOR_PURPOSE, playable_km2=0.0), ENDOR_PURPOSE)


def make_valley_terrain() -> tuple[layout_planner.Terrain, np.ndarray]:
    """Two ridges either side of a winding valley on flat ground, and the valley's middle y at each column."""
    side_world: float = (VALLEY_SIDE_VERTICES - 1) * shaping.CELL
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices((VALLEY_SIDE_VERTICES, VALLEY_SIDE_VERTICES))
    x_world: np.ndarray = cols * shaping.CELL
    middle_world: np.ndarray = side_world * 0.5 + VALLEY_BEND_AMPLITUDE_WORLD * np.sin(
        2 * np.pi * x_world / VALLEY_BEND_WAVELENGTH_WORLD)
    offset_world: np.ndarray = rows * shaping.CELL - middle_world
    heights_world: np.ndarray = sum(
        RIDGE_HEIGHT_WORLD * np.exp(-0.5 * ((offset_world - side * VALLEY_HALF_WIDTH_WORLD) / RIDGE_SIGMA_WORLD) ** 2)
        for side in (-1.0, 1.0))
    play_mask: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    inset: int = VALLEY_PLAYABLE_INSET_VERTICES
    play_mask[inset:-inset, inset:-inset] = True
    terrain: layout_planner.Terrain = layout_planner.Terrain(
        heights_world, relief_raster.measure_slope_degrees(heights_world), play_mask,
        float(np.median(heights_world[play_mask])), None, heights_world > RIDGE_HEAP_MIN_WORLD)
    return terrain, middle_world[0]


def test_trails_keep_to_a_valley_floor() -> None:
    """One corridor-floor toll: on ridge-and-valley relief a trail between two floor points keeps to
    the floor, and so the low-share and heap-near gates pass together: they disagree only where the relief has no
    valley floors."""
    terrain: layout_planner.Terrain
    middle_world: np.ndarray
    terrain, middle_world = make_valley_terrain()
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(
        ((0.0, 0.0), (0.0, 0.0)), (), 1, 0, 0, is_trail_mesh=True, trail_width_world=VALLEY_TRAIL_WIDTH_WORLD,
        purpose_profile=ENDOR_PURPOSE)
    grid: layout_planner.CoarseGrid = layout_planner.build_coarse_grid(terrain, request, request.seed)
    ends: list[tuple[int, int]] = [
        layout_planner.to_cell((x_world, float(middle_world[round(x_world / shaping.CELL)])), grid.base_cost.shape)
        for x_world in VALLEY_ENDS_X_WORLD]
    goal: np.ndarray = np.zeros(grid.base_cost.shape, dtype=bool)
    goal[ends[1]] = True
    trail: tuple[tuple[int, int], ...] = layout_planner.find_least_cost_path(
        layout_planner.measure_trail_cost(grid, []), grid.blocked | grid.climb_mask, ends[0], goal)
    assert trail
    step: int = layout_planner.COARSE_STEP_VERTICES
    for row, col in trail:
        offset_world: float = row * layout_planner.COARSE_STEP_WORLD - float(middle_world[col * step])
        assert abs(offset_world) <= FLOOR_HALF_WIDTH_WORLD, (row, col, offset_world)
    painted: np.ndarray = layout_planner.rasterize_route_widths([(trail, 1.0)], grid.base_cost.shape,
                                                                 VALLEY_TRAIL_WIDTH_WORLD) & grid.play_mask
    low: np.ndarray = (terrain.heights_world - relief_raster.low_pass_relief(
        terrain.heights_world, route_profile.RISE_TREND_SCALE_WORLD))[::step, ::step] < 0
    heap_near: np.ndarray = layout_planner.measure_distance_world(
        grid.heap_mask, route_profile.HEAP_NEAR_WORLD + 1) <= route_profile.HEAP_NEAR_WORLD
    low_share_gap: float = float(low[painted].mean() - low[grid.play_mask].mean())
    assert low_share_gap >= ENDOR_PURPOSE.trail_low_share_gap / tools_layout.PURPOSE_GATE_FACTOR_RATIO
    assert heap_near[painted].mean() <= heap_near[grid.play_mask].mean() * tools_layout.MAX_HEAP_NEAR_SHARE_RATIO


def make_ridge_terrain(has_notch: bool) -> layout_planner.Terrain:
    """Flat ground with a ridge across its middle from edge to edge, notched to the floor near the top edge when
    has_notch."""
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices((RIDGE_MAP_SIDE_VERTICES, RIDGE_MAP_SIDE_VERTICES))
    side_world: float = (RIDGE_MAP_SIDE_VERTICES - 1) * shaping.CELL
    across: np.ndarray = np.exp(-0.5 * ((cols * shaping.CELL - side_world * 0.5) / RIDGE_FLANK_SIGMA_WORLD) ** 2)
    along: np.ndarray = np.ones(across.shape)
    if has_notch:
        notch_offset_world: np.ndarray = rows * shaping.CELL - side_world * RIDGE_NOTCH_Y_RATIO
        along -= np.exp(-0.5 * (notch_offset_world / RIDGE_NOTCH_SIGMA_WORLD) ** 2)
    heights_world: np.ndarray = RIDGE_CREST_HEIGHT_WORLD * across * along
    play_mask: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    inset: int = RIDGE_PLAYABLE_INSET_VERTICES
    play_mask[inset:-inset, inset:-inset] = True
    return layout_planner.Terrain(heights_world, relief_raster.measure_slope_degrees(heights_world), play_mask,
                                  float(np.median(heights_world[play_mask])))


def list_ridge_bases() -> tuple[tuple[float, float], tuple[float, float]]:
    """The two bases either side of make_ridge_terrain's ridge, halfway down the map."""
    side_world: float = (RIDGE_MAP_SIDE_VERTICES - 1) * shaping.CELL
    return ((side_world * RIDGE_BASE_X_RATIOS[0], side_world * RIDGE_BASE_Y_RATIO),
            (side_world * RIDGE_BASE_X_RATIOS[1], side_world * RIDGE_BASE_Y_RATIO))


def plan_ridge_lane(terrain: layout_planner.Terrain) -> layout_planner.LayoutPlan:
    return layout_planner.plan_layout(terrain, layout_planner.LayoutRequest(list_ridge_bases(), (), 1, 0, 0))


def test_carved_roads_over_the_climb_limit_are_named() -> None:
    """apply_layout's check on the graded roads names a road whose centre climbs over the climb limit, at its
    steepest point, and leaves a road on flat ground unnamed."""
    ramp_start: int = CARVED_SIDE_VERTICES // 2
    heights: np.ndarray = np.zeros((CARVED_SIDE_VERTICES, CARVED_SIDE_VERTICES), dtype=np.int16)
    heights[:, ramp_start:] = (np.arange(CARVED_SIDE_VERTICES - ramp_start) * CARVED_RAMP_STEPS_PER_VERTEX)[None, :]
    middle_world: float = ramp_start * shaping.CELL
    assert slope_rule.slope_plane(heights)[ramp_start, ramp_start + 1] > slope_map.threshold_degrees()
    # The flat road stops two vertices short of the ramp; the climbing road crosses it on row 4.
    flat_road: np.ndarray = np.array([[shaping.CELL, middle_world], [middle_world - 2 * shaping.CELL, middle_world]])
    climbing_road: np.ndarray = np.array([[shaping.CELL, shaping.CELL * 4], [middle_world * 1.5, shaping.CELL * 4]])
    warnings: list[str] = tools_layout.list_carved_climb_warnings(heights, [flat_road, climbing_road],
                                                                  CARVED_ROAD_WIDTH_WORLD)
    assert len(warnings) == 1 and warnings[0].startswith("Carved road 1 climbs"), warnings


@pytest.mark.parametrize("end_ratio,fix", [(None, "the road ends against steeper ground"),
                                            (1.5, "the road crosses steeper ground on its way")])
def test_climb_warning_names_the_fix_its_cause_needs(end_ratio: float | None, fix: str) -> None:
    """the agent softened the ground at the markers, as the warning said, for climbs whose cause lay
    elsewhere. A road ending one vertex onto the ramp ends against it; one running on past it crosses it."""
    ramp_start: int = CARVED_SIDE_VERTICES // 2
    heights: np.ndarray = np.zeros((CARVED_SIDE_VERTICES, CARVED_SIDE_VERTICES), dtype=np.int16)
    heights[:, ramp_start:] = (np.arange(CARVED_SIDE_VERTICES - ramp_start) * CARVED_RAMP_STEPS_PER_VERTEX)[None, :]
    end_x_world: float = ((ramp_start + 1) * shaping.CELL if end_ratio is None
                          else ramp_start * shaping.CELL * end_ratio)
    road: np.ndarray = np.stack((np.linspace(shaping.CELL, end_x_world, CARVED_CURVE_POINTS),
                                 np.full(CARVED_CURVE_POINTS, shaping.CELL * 4)), axis=1)
    warnings: list[str] = tools_layout.list_carved_climb_warnings(heights, [road], CARVED_ROAD_WIDTH_WORLD)
    assert len(warnings) == 1 and fix in warnings[0], warnings


def test_lanes_keep_under_the_climb_limit() -> None:
    """a lane goes round a ridge whose flanks pass the climb limit, by the notch, though the ridge
    is under the 30-degree road limit; with no notch it crosses on the road limit and the plan names the stretch."""
    limit_degrees: float = slope_map.threshold_degrees()
    terrain: layout_planner.Terrain = make_ridge_terrain(has_notch=True)
    notched: layout_planner.LayoutPlan = plan_ridge_lane(terrain)
    assert layout_planner.MAX_ROAD_SLOPE_DEGREES > float(terrain.slope_degrees.max()) > limit_degrees
    lane: layout_planner.Route = notched.routes[0]
    step: int = layout_planner.COARSE_STEP_VERTICES
    assert max(float(terrain.slope_degrees[row * step, col * step]) for row, col in lane.cells) <= limit_degrees
    assert not any("climb limit" in warning for warning in notched.warnings), notched.warnings
    walled: layout_planner.LayoutPlan = plan_ridge_lane(make_ridge_terrain(has_notch=False))
    assert walled.routes, "with no way under the climb limit the lane still joins the bases on the road limit"
    assert any(warning.startswith("No way between the bases") for warning in walled.warnings), walled.warnings
    assert any(warning.startswith(f"Road 0 (lane) climbs over the {limit_degrees:.2f}-degree climb limit")
               for warning in walled.warnings), walled.warnings


def test_markers_stand_under_the_climb_limit() -> None:
    """R5c probe, Endor seed 2: with no way between the bases under the climb limit the walks cross steep ground, and
    plan_markers stood a reinforcement point on a 27-degree massif flank, whose trail's graded end climbed 39 degrees.
    Across a ridge with no gentle way over, every marker stands where a road arrives under the climb limit."""
    terrain: layout_planner.Terrain = make_ridge_terrain(has_notch=False)
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(list_ridge_bases(), (), 1, 0, 0)
    placement: layout_planner.FairMarkerPlan = layout_planner.place_fair_markers(
        terrain, request, RIDGE_CAPTURE_PAIRS, RIDGE_REINFORCEMENT_PAIRS, np.random.default_rng(request.seed))
    touching_slope_degrees: np.ndarray = layout_planner.measure_touching_slope_degrees(terrain)
    assert placement.markers
    for marker in placement.markers:
        cell: tuple[int, int] = layout_planner.to_cell(marker.position, touching_slope_degrees.shape)
        assert touching_slope_degrees[cell] <= slope_map.threshold_degrees(), (marker, touching_slope_degrees[cell])


def test_markers_warn_when_pond_clearances_disconnect_the_bases() -> None:
    terrain: layout_planner.Terrain = make_river_terrain(())
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(RIVER_BASES_WORLD, (), 1, 0, 0)
    travel: layout_planner.BaseTravel = layout_planner.measure_base_travel(terrain, request)
    assert np.isinf(travel.base_to_base_world)
    placement: layout_planner.FairMarkerPlan = layout_planner.place_fair_markers(
        terrain, request, RIVER_CAPTURE_PAIRS, RIVER_REINFORCEMENT_PAIRS, np.random.default_rng(request.seed))
    assert placement.warnings
    assert all("no walk between them under the climb limit and off pond clearances" in warning
               and "move ponds or massifs" in warning for warning in placement.warnings)


def test_a_join_keeps_off_blocked_ground_beside_the_road() -> None:
    """R5c pond-leaf failure, Endor seed 0: a join aims at the road's one-cell halo, and the halo was opened even where
    it lay in another pond's band, so a rim-exit spur stepped through the band beside a lane. A join now reaches the
    road only through open halo cells."""
    shape: tuple[int, int] = (JOIN_GRID_CELLS, JOIN_GRID_CELLS)
    road: np.ndarray = np.zeros(shape, dtype=bool)
    road[:, JOIN_ROAD_COLUMN] = True
    blocked: np.ndarray = np.zeros(shape, dtype=bool)
    blocked[:JOIN_BAND_ROWS, JOIN_ROAD_COLUMN - 1] = True
    start: tuple[int, int] = (0, 0)
    join: tuple[tuple[int, int], ...] = layout_planner._find_join(np.ones(shape), blocked, start, road)
    assert join and road[join[0]] and join[-1] == start
    assert not any(blocked[cell] for cell in join), join


def test_rim_exits_keep_off_pond_rings() -> None:
    """Every road is blocked on pond keep-off ground, so a rim exit (or overlook, pocket, clearing) whose planning
    cell lies in a keep-off ring, or on ground the rings seal off, is no open road ground and is not offered
    (read_session_places); without the rings the same cells are open."""
    shape: tuple[int, int] = (RING_MAP_SIDE_VERTICES, RING_MAP_SIDE_VERTICES)
    flat_degrees: np.ndarray = np.zeros(shape)
    playable: np.ndarray = np.ones(shape, dtype=bool)
    keep_off: np.ndarray = np.zeros(shape, dtype=bool)
    keep_off[RING_OUTER_VERTICES, RING_OUTER_VERTICES] = True
    keep_off[RING_INNER_VERTICES, RING_INNER_VERTICES] = False
    without_rings: np.ndarray = layout_planner.find_open_road_ground(flat_degrees, playable)
    with_rings: np.ndarray = layout_planner.find_open_road_ground(flat_degrees, playable, keep_off)
    assert without_rings[RING_CELL] and without_rings[SEALED_CELL] and without_rings[OPEN_CELL]
    assert not with_rings[RING_CELL] and not with_rings[SEALED_CELL] and with_rings[OPEN_CELL]


def test_a_clearing_trail_tip_stays_where_the_census_reads_the_clearing() -> None:
    """A trail's paint runs on past a clearing's middle only while the census still reads the clearing there
    (open CLEARING_MIN_OPEN_RADIUS_WORLD within CLEARING_SEARCH_RADIUS_WORLD): the temperate replay's
    branch ran a full painted width on from a planning cell already past a small clearing's middle, to ground open
    80 units, and left an unlabelled dead end. A wide clearing keeps the full overrun."""
    middle: tuple[float, float] = (0.0, 0.0)
    end: tuple[float, float] = (0.0, CLEARING_END_PAST_MIDDLE_WORLD)
    direction: np.ndarray = np.array([0.0, 1.0])
    served_world: float = (SMALL_CLEARING_REACH_WORLD - route_profile.CLEARING_MIN_OPEN_RADIUS_WORLD
                           + route_profile.CLEARING_SEARCH_RADIUS_WORLD)
    for reach_world, expected_world in ((SMALL_CLEARING_REACH_WORLD, served_world - CLEARING_END_PAST_MIDDLE_WORLD),
                                        (WIDE_CLEARING_REACH_WORLD, CLEARING_OVERRUN_WORLD)):
        clearing: layout_planner.PlannedDestination = layout_planner.PlannedDestination(
            route_profile.PLACE_CLEARING, middle, reach_world, layout_planner.ROLE_REQUIRED)
        overrun_world: float = layout_planner.measure_clearing_overrun_world(end, direction, clearing,
                                                                             CLEARING_OVERRUN_WORLD)
        assert overrun_world == pytest.approx(expected_world), (reach_world, overrun_world)


def test_a_pocket_trail_tip_stays_on_the_pocket_ground() -> None:
    """Endor seed 0: a pocket spur's paint ran a full width on past the pocket into ground narrowing between the
    walls, and its skeleton dead end, a vertex off the centre line, read ring-blocked 0.46 (an unlabelled dead end).
    The paint runs its full width while the ground a vertex either side of its centre line reads as the pocket, and
    stops at the last step that does."""
    ground: np.ndarray = np.zeros((POCKET_GROUND_SIDE_VERTICES, POCKET_GROUND_SIDE_VERTICES), dtype=bool)
    ground[:, slice(*POCKET_GROUND_COLUMNS)] = True
    end: tuple[float, float] = (POCKET_TRAIL_END_VERTEX[1] * shaping.CELL, POCKET_TRAIL_END_VERTEX[0] * shaping.CELL)
    direction: np.ndarray = np.array([0.0, 1.0])
    assert layout_planner.measure_pocket_overrun_world(end, direction, ground, POCKET_OVERRUN_WORLD) == (
        POCKET_OVERRUN_WORLD)
    assert layout_planner.measure_pocket_overrun_world(end, direction, None, POCKET_OVERRUN_WORLD) == (
        POCKET_OVERRUN_WORLD)
    ground[POCKET_NARROWING_ROW:, POCKET_NARROWING_COLUMN] = False
    # The first step's window (end row + 1, a vertex either side) stays above the narrowing row; the second reaches it.
    assert layout_planner.measure_pocket_overrun_world(end, direction, ground, POCKET_OVERRUN_WORLD) == shaping.CELL


def make_band_grid() -> tuple[layout_planner.CoarseGrid, layout_planner.LayoutRequest]:
    """The planning grid of flat ground with BAND_POND_VERTEX_SLICES' ponds kept off, and a request for its bases."""
    shape: tuple[int, int] = (BAND_MAP_SIDE_VERTICES, BAND_MAP_SIDE_VERTICES)
    keep_off: np.ndarray = np.zeros(shape, dtype=bool)
    for rows, cols in BAND_POND_VERTEX_SLICES:
        keep_off[rows, cols] = True
    play_mask: np.ndarray = np.zeros(shape, dtype=bool)
    inset: int = BAND_PLAYABLE_INSET_VERTICES
    play_mask[inset:-inset, inset:-inset] = True
    flat_world: np.ndarray = np.zeros(shape)
    terrain: layout_planner.Terrain = layout_planner.Terrain(flat_world, flat_world, play_mask, 0.0, keep_off,
                                                             np.zeros(shape, dtype=bool))
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(BAND_BASES_WORLD, (), 1, 0, 0)
    return layout_planner.build_coarse_grid(terrain, request, request.seed), request


def make_band_lane(row: int) -> tuple[tuple[int, int], ...]:
    return tuple((row, col) for col in range(*BAND_LANE_COLUMNS))


def test_every_pond_gets_a_band() -> None:
    """Pond-leaf rule, temperate replay: ponds no destination planned had no band, so lanes and reinforcement
    branches forked beside them. Every keep-off piece now has a band; one no planned pond owns stays open until a road
    runs in it, then closes, while a planned pond's band stays closed to all but its own spur."""
    grid: layout_planner.CoarseGrid
    request: layout_planner.LayoutRequest
    grid, request = make_band_grid()
    shape: tuple[int, int] = grid.base_cost.shape
    approach_discs: np.ndarray = layout_planner.find_approach_discs(shape, request)
    pond: layout_planner.PlannedDestination = layout_planner.PlannedDestination(
        layout_planner.PLACE_POND, BAND_POND_SHORE_WORLD, layout_planner.PLACE_REACH_WORLD,
        layout_planner.ROLE_OPTIONAL)
    bands: list[tuple[tuple[layout_planner.PlannedDestination, ...], np.ndarray]] = layout_planner._build_pond_bands(
        grid, (pond,), approach_discs)
    assert [owners for owners, _ in bands] == [(pond,), ()]
    router: layout_planner._Router = layout_planner._Router(grid, request, [], approach_discs,
                                                           np.zeros(shape, dtype=bool), bands)
    open_ground: np.ndarray = ~(grid.blocked | grid.climb_mask | approach_discs)
    planned_band: np.ndarray = bands[0][1] & open_ground
    unowned_band: np.ndarray = bands[1][1] & open_ground
    assert unowned_band.any() and not router.build_trail_blocked_mask()[unowned_band].any()
    router.lanes = [make_band_lane(BAND_LANE_ROWS[1])]
    assert router.build_trail_blocked_mask()[unowned_band].all()
    assert router.build_trail_blocked_mask()[planned_band].all()
    assert not router.build_trail_blocked_mask(pond)[planned_band].any()


def test_ponds_on_one_keep_off_piece_share_its_band() -> None:
    """Endor seed 2, Yavin seeds 1 and 2: planned ponds whose keep-off rings merged into one piece each had that
    piece's band as their own, so each band shut the other ponds out of their own shores, and their spurs ended outside
    it, beyond the census's shore reach (unlabelled dead ends). Ponds on one piece share one band: any of their spurs
    may enter it, and the first road in it is the one touch that serves them all."""
    grid: layout_planner.CoarseGrid
    request: layout_planner.LayoutRequest
    grid, request = make_band_grid()
    shape: tuple[int, int] = grid.base_cost.shape
    approach_discs: np.ndarray = layout_planner.find_approach_discs(shape, request)
    ponds: tuple[layout_planner.PlannedDestination, ...] = tuple(
        layout_planner.PlannedDestination(layout_planner.PLACE_POND, shore, layout_planner.PLACE_REACH_WORLD,
                                          layout_planner.ROLE_OPTIONAL)
        for shore in (BAND_POND_SHORE_WORLD, BAND_SECOND_SHORE_WORLD))
    bands: list[tuple[tuple[layout_planner.PlannedDestination, ...], np.ndarray]] = layout_planner._build_pond_bands(
        grid, ponds, approach_discs)
    assert [owners for owners, _ in bands] == [ponds, ()]
    router: layout_planner._Router = layout_planner._Router(grid, request, [], approach_discs,
                                                           np.zeros(shape, dtype=bool), bands)
    second_shore: tuple[int, int] = layout_planner.to_cell(BAND_SECOND_SHORE_WORLD, shape)
    shared_band: np.ndarray = bands[0][1] & ~(grid.blocked | grid.climb_mask | approach_discs)
    assert shared_band[second_shore] and not router.is_in_other_pond_band(second_shore, ponds[1])
    assert not router.build_trail_blocked_mask(ponds[1])[shared_band].any()
    assert not router.is_pond_touched(ponds[1])
    router.lanes = [make_band_lane(BAND_LANE_ROWS[0])]
    assert router.is_pond_touched(ponds[1])


def test_a_later_lane_keeps_to_the_earlier_lane() -> None:
    """Pond-leaf rule, temperate replay: two lanes forked beside two ponds. Inside a band an earlier lane runs in,
    only that lane's cells stay open to a later one, so a least-cost leg past the pond keeps to the earlier lane there;
    a band no lane runs in stays open."""
    grid: layout_planner.CoarseGrid
    request: layout_planner.LayoutRequest
    grid, request = make_band_grid()
    shape: tuple[int, int] = grid.base_cost.shape
    bands: list[tuple[tuple[layout_planner.PlannedDestination, ...], np.ndarray]] = layout_planner._build_pond_bands(
        grid, (), layout_planner.find_approach_discs(shape, request))
    lane: tuple[tuple[int, int], ...] = make_band_lane(BAND_LANE_ROWS[0])
    lane_cells: np.ndarray = layout_planner._route_mask(shape, [lane])
    closed: np.ndarray = layout_planner._build_closed_band_mask(shape, bands, [lane])
    touched_band: np.ndarray = bands[0][1]
    assert closed[touched_band & ~lane_cells].all() and not closed[lane_cells].any()
    assert not closed[bands[1][1]].any()
    goal: np.ndarray = np.zeros(shape, dtype=bool)
    goal[BAND_LEG_ROW, BAND_LEG_COLUMNS[1]] = True
    start: tuple[int, int] = (BAND_LEG_ROW, BAND_LEG_COLUMNS[0])
    leg: tuple[tuple[int, int], ...] = layout_planner.find_least_cost_path(np.ones(shape), grid.blocked | closed,
                                                                           start, goal)
    in_band: list[tuple[int, int]] = [cell for cell in leg if touched_band[cell]]
    assert in_band and all(lane_cells[cell] for cell in in_band), in_band


def test_lanes_follow_the_generated_valley() -> None:
    """On flat ground the lane cost reads a generated valley skeleton as the corridor floor (R5b): a lane between the
    valley's ends keeps inside the valley rather than cut across the massifs either side."""
    terrain: layout_planner.Terrain
    middle_world: np.ndarray
    terrain, middle_world = make_valley_terrain()
    rows: np.ndarray = np.indices(terrain.heights_world.shape)[0]
    offset_world: np.ndarray = rows * shaping.CELL - middle_world[None, :]
    flat_world: np.ndarray = np.zeros(terrain.heights_world.shape)
    skeleton: np.ndarray = np.abs(offset_world) <= shaping.CELL * 0.5
    valley_terrain: layout_planner.Terrain = layout_planner.Terrain(
        flat_world, flat_world, terrain.play_mask, 0.0,
        massif_mask=np.abs(offset_world) > GENERATED_VALLEY_HALF_WIDTH_WORLD, valley_skeleton=skeleton)
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(((0.0, 0.0), (0.0, 0.0)), (), 1, 0, 0)
    grid: layout_planner.CoarseGrid = layout_planner.build_coarse_grid(valley_terrain, request, request.seed)
    ends: list[tuple[int, int]] = [
        layout_planner.to_cell((x_world, float(middle_world[round(x_world / shaping.CELL)])), grid.base_cost.shape)
        for x_world in VALLEY_ENDS_X_WORLD]
    goal: np.ndarray = np.zeros(grid.base_cost.shape, dtype=bool)
    goal[ends[1]] = True
    lane: tuple[tuple[int, int], ...] = layout_planner.find_least_cost_path(
        layout_planner.measure_lane_cost(grid), grid.blocked, ends[0], goal)
    assert lane
    step: int = layout_planner.COARSE_STEP_VERTICES
    for row, col in lane:
        lane_offset_world: float = row * layout_planner.COARSE_STEP_WORLD - float(middle_world[col * step])
        assert abs(lane_offset_world) <= GENERATED_VALLEY_HALF_WIDTH_WORLD, (row, col, lane_offset_world)


def make_river_terrain(bridge_ratios: tuple[float, ...]) -> layout_planner.Terrain:
    """Flat ground with a river down the middle that roads keep off, open at a bridge at each share of the side."""
    side_world: float = (RIVER_SIDE_VERTICES - 1) * shaping.CELL
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices((RIVER_SIDE_VERTICES, RIVER_SIDE_VERTICES))
    river: np.ndarray = np.abs(cols * shaping.CELL - side_world * 0.5) <= RIVER_HALF_WIDTH_WORLD
    for bridge_ratio in bridge_ratios:
        river &= np.abs(rows * shaping.CELL - side_world * bridge_ratio) > RIVER_BRIDGE_HALF_WIDTH_WORLD
    inset: int = round(RIVER_PLAYABLE_INSET_WORLD / shaping.CELL)
    play_mask: np.ndarray = np.zeros(river.shape, dtype=bool)
    play_mask[inset:-inset, inset:-inset] = True
    heights_world: np.ndarray = np.zeros(river.shape)
    return layout_planner.Terrain(heights_world, np.zeros(river.shape), play_mask, 0.0, river,
                                  np.zeros(river.shape, dtype=bool))


@pytest.mark.parametrize("layout", RIVER_BRIDGE_LAYOUTS)
@pytest.mark.parametrize("seed", RIVER_SEEDS)
def test_river_captures_come_in_fair_pairs(layout: str, seed: int) -> None:
    """Real a river between the bases left contested ground (CAPTURE_MIN_OWN_TRAVEL_RATIO) only at
    its crossings, on one flank of the base axis, so no capture pair stood; then the pairs stood, matched on their
    walks, but one trail serves a capture off the lanes, so the far team's road ran 1.3-1.9 times its walk and
    apply_layout refused every plan (road spread 0.16-0.39). Captures off the lanes are now matched on their predicted
    roads, so plan_layout's roads stay under apply_layout's limit, with fewer pairs, warned, where no more are fair."""
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(
        RIVER_BASES_WORLD, (), 2, 0, seed, is_trail_mesh=True, trail_width_world=ENDOR_ROUTES.width_p50_world,
        route_profile=ENDOR_ROUTES, purpose_profile=ENDOR_PURPOSE)
    terrain: layout_planner.Terrain = make_river_terrain(RIVER_BRIDGE_LAYOUTS[layout])
    placement: layout_planner.FairMarkerPlan = layout_planner.place_fair_markers(
        terrain, request, RIVER_CAPTURE_PAIRS, RIVER_REINFORCEMENT_PAIRS, np.random.default_rng(seed))
    captures: list[layout_planner.FairMarker] = [marker for marker in placement.markers
                                                 if marker.kind == route_profile.PLACE_CAPTURE]
    assert RIVER_MIN_CAPTURE_PAIRS * 2 <= len(captures) <= RIVER_CAPTURE_PAIRS * 2
    assert bool(placement.warnings) == (len(captures) < RIVER_CAPTURE_PAIRS * 2), placement.warnings
    reinforcements: tuple[tuple[float, float], ...] = tuple(
        marker.position for marker in placement.markers if marker.kind == route_profile.PLACE_REINFORCEMENT)
    plan: layout_planner.LayoutPlan = layout_planner.plan_layout(terrain, replace(
        request, captures=tuple(marker.position for marker in captures), reinforcements=reinforcements))
    assert plan.checks.balance_spread_ratio < tools_layout.MAX_APPLY_BALANCE_SPREAD_RATIO, plan.capture_balance
    assert sum(marker.is_on_lane for marker in captures) == LANE_CAPTURE_COUNT


def test_terrain_gates_are_judged_only_on_relief_like_the_reference() -> None:
    """generated relief corridors far narrower than the reference relief's leave the
    low-share and heap-near gates unjudged with a note naming the relief; corridors near it get a verdict; a reference
    whose relief corridors were never measured leaves them unjudged too."""
    built: PurposeProfile = replace(ENDOR_PURPOSE, trail_low_share_gap=0.0, trail_heap_near_share=0.3)
    unlike: dict[str, dict[str, object]] = tools_layout.judge_terrain_gates(built, ENDOR_PURPOSE, UNLIKE_CORRIDOR_WORLD)
    like: dict[str, dict[str, object]] = tools_layout.judge_terrain_gates(built, ENDOR_PURPOSE, LIKE_CORRIDOR_WORLD)
    for name in ("trail_low_share_gap", "trail_heap_near_share"):
        assert unlike[name]["is_passing"] is None and "valley floors" in str(unlike[name]["note"]), unlike[name]
        assert like[name]["is_passing"] is False and "note" not in like[name], like[name]
    unmeasured: PurposeProfile = replace(ENDOR_PURPOSE, relief_corridor_width_p50_world=0.0)
    for gate in tools_layout.judge_terrain_gates(built, unmeasured, LIKE_CORRIDOR_WORLD).values():
        assert gate["is_passing"] is None and "not measured" in str(gate["note"]), gate


def test_reference_without_a_network_gets_lanes_and_branches(router_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_session("Tatooine", SEEDS[0])
    plan: dict[str, Any] = run_tool(context, "plan_layout", layout_arguments(context, SEEDS[0])).data
    assert plan["trail_web"] is None and not plan["destinations"]
    assert {route["kind"] for route in plan["routes"]} <= {"lane", "branch"}


@pytest.mark.parametrize("seed", RIVER_SEEDS)
def test_captures_stay_fair_on_a_map_without_a_trail_network(seed: int) -> None:
    """Real an earlier run urban map (shipped Corellia paints no trail network): plan_markers paired the captures on roads it
    predicted by way of the lane captures, but plan_layout ran its lanes through seeded waypoints and hung the captures
    off them, so apply_layout refused five plans (team spread 19-32%). Its lanes now run by way of the lane captures
    and its branches join them as predicted, so the plan's spread stays under apply_layout's limit."""
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(RIVER_BASES_WORLD, (), NO_NETWORK_LANE_COUNT,
                                                                         0, seed)
    terrain: layout_planner.Terrain = make_river_terrain(RIVER_BRIDGE_LAYOUTS["one bridge"])
    placement: layout_planner.FairMarkerPlan = layout_planner.place_fair_markers(
        terrain, request, RIVER_CAPTURE_PAIRS, RIVER_REINFORCEMENT_PAIRS, np.random.default_rng(seed))
    captures: tuple[tuple[float, float], ...] = tuple(
        marker.position for marker in placement.markers if marker.kind == route_profile.PLACE_CAPTURE)
    plan: layout_planner.LayoutPlan = layout_planner.plan_layout(terrain, replace(request, captures=captures))
    assert plan.checks.balance_spread_ratio < tools_layout.MAX_APPLY_BALANCE_SPREAD_RATIO, plan.capture_balance


def test_map_without_a_trail_network_judges_its_invariants(router_rows: list[census.CensusRow]) -> None:
    """Real apply_layout returned no purpose gate on a reference without a trail network, so no
    invariant was judged. The plan's own invariants are judged now; the learned and relief checks say why not."""
    context: AgentContext = make_session("Tatooine", SEEDS[0])
    arguments: dict[str, Any]
    arguments, _ = plan_with_fair_markers(context, layout_arguments(context, SEEDS[0]))
    applied: ToolResult = run_tool(context, "apply_layout", {**arguments, "recipe": "Road", "texture_slot": DIRT_SLOT})
    gate: dict[str, dict[str, Any]] = applied.data["purpose_gate"]
    json.dumps(applied.data)  # the gate must serialize as the tool output
    for name in ("unlabelled_dead_ends", "reach_base", "reach_capture", "hierarchy_widths"):
        assert gate[name]["check"] == tools_layout.GATE_INVARIANT and gate[name]["is_passing"] is True, gate[name]
    unjudged: list[dict[str, Any]] = [entry for entry in gate.values() if entry["check"] != tools_layout.GATE_INVARIANT]
    assert unjudged and all(entry["is_passing"] is None and entry["note"] for entry in unjudged), unjudged


def test_an_unreached_capture_is_named_not_an_infinite_spread(router_rows: list[census.CensusRow]) -> None:
    """Real a capture moved off the roads' ground made apply_layout refuse with 'spread inf%'. Both
    plan_layout and apply_layout now name the capture, and plan_layout says apply_layout will refuse."""
    context: AgentContext = make_session("Tatooine", SEEDS[0])
    arguments: dict[str, Any] = layout_arguments(context, SEEDS[0])
    arguments["captures"] = [*arguments["captures"], list(OFF_MAP_CAPTURE_WORLD)]
    plan: ToolResult = run_tool(context, "plan_layout", arguments)
    assert plan.data["checks"]["unreachable_captures"] == [list(OFF_MAP_CAPTURE_WORLD)]
    assert not plan.data["checks"]["is_under_apply_limit"]
    assert "apply_layout will refuse" in str(plan.warning) and str(list(OFF_MAP_CAPTURE_WORLD)) in str(plan.warning)
    refusal: str = f"no road reaches the capture(s) at {[list(OFF_MAP_CAPTURE_WORLD)]}"
    with pytest.raises(AgentToolError, match=re.escape(refusal)):
        run_tool(context, "apply_layout", {**arguments, "recipe": "Road", "texture_slot": DIRT_SLOT})


def test_family_fallback_plans_purpose_routes_from_the_pooled_web(monkeypatch: pytest.MonkeyPatch) -> None:
    """A mod planet without a shipped map takes its family pool's web and purpose: three web members pool to one."""
    webbed_rows: list[census.CensusRow] = [make_layer_row(f"web{index}", "Dagobah", ENDOR_ROUTES, ENDOR_PURPOSE)
                                           for index in range(3)]
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: webbed_rows)
    context: AgentContext = make_session("Felucia", SEEDS[0])
    plan: dict[str, Any] = run_tool(context, "plan_layout", layout_arguments(context, SEEDS[0])).data
    assert plan["route_profile"]["source"].startswith(layer_profiles.SOURCE_FAMILY)
    assert plan["trail_web"] is not None and plan["purpose_profile"] is not None
    assert any(route["tier"] == route_profile.TIER_SECONDARY for route in plan["routes"])


def test_plan_layout_names_the_tool_that_places_missing_markers(router_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_session("Endor", SEEDS[0])
    arguments: dict[str, Any] = layout_arguments(context, SEEDS[0])
    with pytest.raises(AgentToolError, match="place_marker"):
        run_tool(context, "plan_layout", {**arguments, "captures": []})
    with pytest.raises(AgentToolError, match="reinforcement"):
        run_tool(context, "plan_layout", {**arguments, "reinforcements": []})


@pytest.fixture(scope="module")
def shipped_game() -> headless.Game:
    return headless.load_game(configured_game_root())


@pytest.fixture(scope="module")
def described_rows(shipped_game: headless.Game) -> list[census.CensusRow]:
    """The census row of only Endor: conftest's empty cache folder would rebuild the whole stock census."""
    stock: headless.Game = reference.stock_context(shipped_game)
    return [census.describe_map(stock, ENDOR_MAP)]


def test_trails_and_destinations_are_new(shipped_game: headless.Game, described_rows: list[census.CensusRow],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Generate, never copy: neither the trail web nor the destination pattern correlates with the reference's under
    any turn or mirror. Endor is the shipped trail web; Yavin's dirt is ground-zone paint (NETWORK_PLANETS)."""
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: described_rows)
    context: AgentContext = make_session("Endor", SEEDS[0], shipped_game)
    plan: dict[str, Any] = run_tool(context, "plan_layout", layout_arguments(context, SEEDS[0])).data
    for name in ("trail_web_novelty", "destination_novelty"):
        assert plan[name]["max_reference_correlation"] < relief_profile.NOVELTY_MAX_CORRELATION, (name, plan[name])


@pytest.mark.parametrize(("planet", "is_network"), [*((planet, True) for planet in NETWORK_PLANETS),
                                                    *((planet, False) for planet in NO_NETWORK_PLANETS)])
def test_one_network_rule_reads_the_shipped_maps(shipped_game: headless.Game, planet: str, is_network: bool) -> None:
    found: tuple[str, MapDocument] | None = open_planet_reference(
        shipped_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None, planet
    assert reference.find_trail_network(found[1]).any() == is_network


@pytest.mark.parametrize("family", ("arid", "temperate"))
@pytest.mark.parametrize("seed", BACKING_EXIT_TEST_SEEDS)
def test_base_exits_use_open_runs_of_the_approach_ring(family: str, seed: int) -> None:
    context: AgentContext = make_backing_context()
    result: ToolResult = run_tool(context, "shape_reference_relief", {"family": family, "seed": seed})
    request: layout_planner.LayoutRequest = layout_planner.LayoutRequest(
        (BACKING_BASES_WORLD[0], BACKING_BASES_WORLD[1]), (), BACKING_EXIT_LANE_COUNT, 0, seed,
        is_trail_mesh=True, route_profile=ENDOR_ROUTES, purpose_profile=ENDOR_PURPOSE)
    terrain: layout_planner.Terrain = tools_layout.read_terrain(context.document, request)
    travel: layout_planner.BaseTravel = layout_planner.measure_base_travel(terrain, request)
    exits: list[layout_planner.PlannedDestination] = layout_planner.choose_base_exits(
        terrain, request, ENDOR_PURPOSE, np.random.default_rng(seed), travel)
    assert exits
    crossable: np.ndarray = base_backing.build_vehicle_crossable(context)
    reports: dict[int, dict[str, object]] = {report["team"]: report for report in result.data["base_backing"]}
    for base_exit in exits:
        ring: np.ndarray = playability.sample_base_approach_ring(crossable, request.bases[base_exit.base_index])
        assert ring[round(base_exit.bearing_degrees / sites.FULL_TURN_DEGREES * len(ring)) % len(ring)], (
            family, seed, base_exit.base_index, base_exit.bearing_degrees, reports[base_exit.base_index],
            [item.bearing_degrees for item in exits if item.base_index == base_exit.base_index])
