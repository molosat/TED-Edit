"""Route layer (layered map method, verification criteria and the purpose addendum): the learned RouteProfile and PurposeProfile, the
purpose routes plan_layout plans from them, and the census, apply_layout's purpose gate and its descriptive route
report. Synthetic census rows carry Endor-like route and purpose profiles; learning from shipped maps and the novelty
check need TEDEDIT_GAME_ROOT. test_agent_route_router covers the router's purposes in depth."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from typing import Any

import numpy as np
import pytest

from tededit import headless, kernel, shaping
from tededit.agent.authoring import layout_planner, relief_profile, route_profile
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import (AgentContext, census, layer_profiles, reference, regularity, run_tool, tools_layout,
                           tools_water)
from tededit.agent.results import ToolResult
from tededit.agent.layer_profiles import LayerProfiles
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from tededit.agent.authoring.route_profile import NO_ROUTE_PROFILE, PurposeProfile, RouteProfile
from gameplay_helpers import catalogue
from test_agent_compare_census import make_row
from test_agent_terrain_w7 import configured_game_root
from test_agent_water import ENDOR_WATER, SHIPPED_SIDE_WORLD, _list_departing_metrics, make_relief_context

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

SEEDS: tuple[int, ...] = (0, 1, 2)
# plan_markers' walks leave each base by its exits as the roads do, so the first plan is nearly always under
# apply_layout's spread limit; the bend noise and later trails can still push one just past it, and an agent then
# reruns plan_markers on the next seed, at most this many seeds in all.
FAIR_MARKER_SEED_ATTEMPTS = 2
ENDOR_MAP = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
TATOOINE_MAP = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"
DAGOBAH_MAP = "DATA/ART/MAPS/_MP_LAND_DAGOBAH.TED"
SAND_TEXTURE = "W_Temperate_Sand00.tga"
DIRT_TEXTURE = "W_SmoothDirt00.tga"
DIRT_SLOT = 3
SAND_SLOT = 2
# Shipped Endor as route_profile measures it (2026-11-11). The plan's 3.1 junctions/km and 4.2 cells/km2 were a review
# raw counts, made mostly of speck holes (83 of 92 under 0.6 ha) and edge-ripple spurs; on the cleaned web Endor has 9
# cells of 5-173 ha and 37 junctions on 39 km of trail. Widths match a review p50/p90 of 89/144. Its lattice leaves dry
# ground at most 422 units from a trail (p90) and paints its rim band as densely as its middle (0.98).
ENDOR_ROUTES = RouteProfile(
    trail_share=0.196, width_p50_world=89.4, width_p90_world=144.2, junctions_per_km=1.035, dead_ends_per_km=0.802,
    enclosed_cells_per_km2=0.407, enclosed_cell_hectares=(36.9, 171.6), mean_route_slope_degrees=1.05,
    heap_overlap_share=0.006, has_loops=True, core_texture=SAND_TEXTURE, core_width_ratio=0.354,
    core_skeleton_share=0.624, ring_road_count=0, coverage_gap_p90_world=422.0, rim_share_ratio=0.978)
# Shipped Endor's purpose census (route_profile.measure_purpose_profile, 2026-11-11), rounded: what its trails serve.
ENDOR_PURPOSE = PurposeProfile(
    destination_counts={"base": 2, "capture": 2, "reinforcement": 7, "pad": 30, "structure": 4, "pond": 10,
                        "rim_exit": 3, "overlook": 16, "pocket": 73, "clearing": 29, "prop_cluster": 53},
    corridor_km=33.86, corridor_width_p50_world=360.0, choke_count=63, choke_width_p50_world=215.4,
    corridor_dead_end_count=24, corridor_rim_exit_count=3,
    corridor_dead_end_label_shares={"pad": 0.25, "pocket": 0.25, "clearing": 0.125, "capture": 0.083,
                                    "structure": 0.083, "pond": 0.083, "base": 0.042, "reinforcement": 0.042,
                                    "prop_cluster": 0.042},
    corridor_base_exit_mean=5.5, has_trail_network=True, trail_base_exit_mean=5.0, dead_end_count=30,
    junction_count=39,
    dead_end_label_shares={"pad": 0.233, "clearing": 0.167, "prop_cluster": 0.133, "rim_exit": 0.1, "pond": 0.1,
                           "capture": 0.067, "structure": 0.067, "pocket": 0.067, "base": 0.033,
                           "reinforcement": 0.033},
    unlabelled_dead_end_count=0, junction_open_share=0.821,
    reach_shares={"base": 1.0, "capture": 1.0, "reinforcement": 1.0, "pad": 0.8, "structure": 1.0, "pond": 0.6,
                  "rim_exit": 1.0, "overlook": 0.438, "pocket": 0.795, "clearing": 0.966, "prop_cluster": 0.547},
    trail_low_share_gap=0.098, trail_heap_near_share=0.097, playable_heap_near_share=0.511,
    corridor_agreement=0.934,
    tier_width_p50_world={"main": 89.4, "secondary": 89.4, "pad": 89.4, "minor": 89.4},
    tier_core_share={"main": 0.754, "secondary": 0.607, "pad": 0.698, "minor": 0.596},
    corridor_base_exit_range=(5, 6), playable_km2=22.11, relief_corridor_width_p50_world=481.0)
LEARNED_TOLERANCE_RATIO = 0.15
GATE_FACTOR_RATIO = census.REFERENCE_DEPARTURE_FACTOR_RATIO
SESSION_TEXTURES: tuple[str, ...] = ("W_GrndMoss00.tga", "W_Mud00.tga", SAND_TEXTURE, DIRT_TEXTURE)
# The first base as a fraction of the map side; the second is its point mirror. Captures and reinforcement points
# come from plan_markers (fair pairs at the session's clearings and pockets), never fixed fractions.
BASE_FRACTIONS: tuple[float, float] = (0.25, 0.3)
BASE_MARKER_TYPES: tuple[str, ...] = ("TEAM_00_BASE_POSITION_MARKER", "TEAM_01_BASE_POSITION_MARKER")
PLAN_SEED = 1444
LANE_COUNT = 2
LADDER_CELLS = 2
LADDER_JUNCTIONS = 6
LADDER_ENDS = 4
# A cross of two painted trails CROSS_WIDTH_CELLS wide, out to CROSS_SHORT_REACH_CELLS from the middle or to the
# playable edge.
CROSS_WIDTH_CELLS = 4
CROSS_PLAYABLE_BORDER_CELLS = 5
CROSS_SHORT_REACH_CELLS = 20


def make_layer_row(map_path: str, planet: str, routes: RouteProfile,
                   purpose: PurposeProfile | None = None) -> census.CensusRow:
    return make_row(map=map_path, planet=planet, size_world_units=[SHIPPED_SIDE_WORLD, SHIPPED_SIDE_WORLD],
                    layers=asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, water=ENDOR_WATER, routes=routes,
                                                route_purpose=purpose)))


SHIPPED_ROWS: list[census.CensusRow] = [
    make_layer_row(ENDOR_MAP, "Endor", ENDOR_ROUTES, ENDOR_PURPOSE),
    make_layer_row(TATOOINE_MAP, "Tatooine", NO_ROUTE_PROFILE),
    make_layer_row(DAGOBAH_MAP, "Dagobah", NO_ROUTE_PROFILE),
]


@pytest.fixture
def shipped_rows(monkeypatch: pytest.MonkeyPatch) -> list[census.CensusRow]:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: SHIPPED_ROWS)
    return SHIPPED_ROWS


def make_session(planet: str, seed: int, game: headless.Game | None = None) -> AgentContext:
    """A fresh map with heap relief and the planet's ponds, its trail textures in DIRT_SLOT and SAND_SLOT."""
    context: AgentContext = make_relief_context(planet, seed, game)
    if game is None:
        # Headless sessions offer no Team marker types, so place_marker needs them supplied.
        context.provider.xml = replace(catalogue(), offered={"land": BASE_MARKER_TYPES, "space": ()})
    for slot, name in enumerate(SESSION_TEXTURES):
        context.document.set_field("terrain.layer_color", {"slot": slot}, name)
    side_world: float = (context.document.heights.shape[0] - 1) * shaping.CELL
    base: list[float] = [fraction * side_world for fraction in BASE_FRACTIONS]
    for player, position in enumerate((base, [side_world - value for value in base])):
        run_tool(context, "place_marker", {"kind": "team", "player": player, "position": position})
    run_tool(context, "sink_ponds", {"seed": seed})
    return context


def choose_fair_markers(context: AgentContext, arguments: dict[str, Any]) -> dict[str, Any]:
    """arguments with captures and reinforcement points from plan_markers on its bases and seed, as an agent places
    them before routes; without bases plan_markers reads the placed base markers."""
    bases: dict[str, Any] = {"bases": arguments["bases"]} if "bases" in arguments else {}
    markers: dict[str, Any] = run_tool(context, "plan_markers", {**bases, "seed": arguments["seed"]}).data
    return {**arguments, "captures": markers["captures"], "reinforcements": markers["reinforcements"]}


def layout_arguments(context: AgentContext, seed: int) -> dict[str, Any]:
    """The frame's point-mirrored bases, then plan_markers' captures and reinforcement points."""
    document: MapDocument = context.document
    side_world: float = (document.heights.shape[0] - 1) * shaping.CELL
    base: list[float] = [fraction * side_world for fraction in BASE_FRACTIONS]
    # Sessions without a game cannot read the reference's painted share, so they pass the learned one (with a game
    # plan_layout reads shipped Endor's own): a web held to the 14% fallback cannot reach Endor's coverage.
    return choose_fair_markers(context, {
        "bases": [base, [side_world - base[0], side_world - base[1]]], "lane_count": LANE_COUNT, "choke_count": 0,
        "seed": PLAN_SEED + seed, "trail_share_ratio": ENDOR_ROUTES.trail_share})


def plan_with_fair_markers(context: AgentContext, arguments: dict[str, Any]) -> tuple[dict[str, Any], ToolResult]:
    """plan_layout on arguments with plan_markers' captures and reinforcement points, on the next marker seed while
    the plan's team spread is over apply_layout's limit, at most FAIR_MARKER_SEED_ATTEMPTS seeds; returns both."""
    fair: dict[str, Any] = {}
    plan: ToolResult | None = None
    for attempt in range(FAIR_MARKER_SEED_ATTEMPTS):
        fair = choose_fair_markers(context, {**arguments, "seed": arguments["seed"] + attempt})
        plan = run_tool(context, "plan_layout", fair)
        if plan.data["checks"]["balance_spread_ratio"] < tools_layout.MAX_APPLY_BALANCE_SPREAD_RATIO:
            break
    assert plan is not None, "FAIR_MARKER_SEED_ATTEMPTS must be at least 1"
    assert plan.data["checks"]["balance_spread_ratio"] < tools_layout.MAX_APPLY_BALANCE_SPREAD_RATIO, (
        plan.data["checks"], plan.data["capture_balance"])
    return fair, plan


def test_measure_counts_cells_junctions_and_ends_of_a_painted_ladder() -> None:
    """Two rails and three rungs: two enclosed cells, six junctions where rungs meet rails, and the rails' four ends."""
    side_cells: int = 101
    playable: np.ndarray = np.zeros((side_cells, side_cells), dtype=bool)
    playable[5:-5, 5:-5] = True
    painted: np.ndarray = np.zeros_like(playable)
    painted[30:34, 10:91] = True
    painted[66:70, 10:91] = True
    for column in (20, 50, 80):
        painted[30:70, column:column + 4] = True
    web: np.ndarray = route_profile.clean_trail_web(painted, playable)
    profile: RouteProfile = route_profile.measure_route_profile(
        painted, web, regularity.thin_road_mask(web), float(painted.mean()), np.zeros(playable.shape), playable,
        np.zeros_like(playable), np.zeros_like(playable), np.zeros(playable.shape, dtype=np.int32), {0: DIRT_TEXTURE})
    playable_km2: float = float(playable.sum()) * shaping.CELL ** 2 / route_profile.SQUARE_KILOMETRE_SQUARE_WORLD
    assert profile.has_loops
    assert round(profile.enclosed_cells_per_km2 * playable_km2) == LADDER_CELLS
    assert profile.junctions_per_km / profile.dead_ends_per_km == pytest.approx(LADDER_JUNCTIONS / LADDER_ENDS)


def _paint_cross(playable: np.ndarray, reach_cells: int) -> np.ndarray:
    middle: int = playable.shape[0] // 2
    half_width: int = CROSS_WIDTH_CELLS // 2
    # Clamped: a negative slice start would wrap round to the far side of the grid.
    arm: slice = slice(max(0, middle - reach_cells), middle + reach_cells + 1)
    painted: np.ndarray = np.zeros_like(playable)
    painted[middle - half_width:middle + half_width, arm] = True
    painted[arm, middle - half_width:middle + half_width] = True
    return painted & playable


def test_coverage_tells_a_web_bunched_in_the_middle_from_one_run_out_to_the_rim() -> None:
    side_cells: int = 101
    border: int = CROSS_PLAYABLE_BORDER_CELLS
    playable: np.ndarray = np.zeros((side_cells, side_cells), dtype=bool)
    playable[border:-border, border:-border] = True
    dry: np.ndarray = np.zeros_like(playable)
    bunched: np.ndarray = _paint_cross(playable, CROSS_SHORT_REACH_CELLS)
    spread: np.ndarray = _paint_cross(playable, side_cells)
    assert route_profile.measure_coverage_gap_world(spread, playable, dry, shaping.CELL) < (
        route_profile.measure_coverage_gap_world(bunched, playable, dry, shaping.CELL))
    assert route_profile.measure_rim_share_ratio(bunched, playable) == 0
    assert route_profile.measure_rim_share_ratio(spread, playable) > 0


def test_mesh_is_chosen_from_the_learned_profile(shipped_rows: list[census.CensusRow]) -> None:
    """A purpose network reference gets purpose routes, each ending at what it serves; one without gets lanes."""
    endor: AgentContext = make_session("Endor", SEEDS[0])
    endor_plan: dict[str, Any] = run_tool(endor, "plan_layout", layout_arguments(endor, SEEDS[0])).data
    assert endor_plan["route_profile"]["has_loops"] and endor_plan["trail_web"] is not None
    tiers: set[str] = {route["tier"] for route in endor_plan["routes"]}
    assert {route_profile.TIER_MAIN, route_profile.TIER_SECONDARY} <= tiers, tiers
    trail_ends: set[str] = {route["ends_at"] for route in endor_plan["routes"] if route["kind"] == "trail"}
    assert trail_ends and trail_ends <= {*route_profile.PLACE_KINDS, layout_planner.DESTINATION_LANDMARK,
                                         layout_planner.ROUTE_END_ROAD}, trail_ends
    tatooine: AgentContext = make_session("Tatooine", SEEDS[0])
    tatooine_plan: dict[str, Any] = run_tool(tatooine, "plan_layout",
                                             layout_arguments(tatooine, SEEDS[0])).data
    assert tatooine_plan["trail_web"] is None
    assert not any(route["kind"] == "trail" for route in tatooine_plan["routes"])
    # trail_mesh stays an override: a Tatooine mesh joins objectives, it never becomes a web.
    forced: dict[str, Any] = run_tool(tatooine, "plan_layout",
                                      {**layout_arguments(tatooine, SEEDS[0]), "trail_mesh": True}).data
    assert forced["trail_web"] is None
    assert all(route["ends_at"] == "objective" for route in forced["routes"] if route["kind"] == "trail")


def test_mesh_from_profile(shipped_rows: list[census.CensusRow]) -> None:
    """apply_layout reports the route statistics beside the learned ones with the relief's corridor width, and the
    purpose gate lists its classes in order (test_agent_route_router judges them over every seed)."""
    context: AgentContext = make_session("Endor", SEEDS[0])
    arguments: dict[str, Any] = layout_arguments(context, SEEDS[0])
    plan: dict[str, Any] = run_tool(context, "plan_layout", arguments).data
    assert plan["checks"]["balance_spread_ratio"] < tools_layout.MAX_APPLY_BALANCE_SPREAD_RATIO
    applied: ToolResult = run_tool(context, "apply_layout", {
        **arguments, "recipe": "Dirt road", "texture_slot": DIRT_SLOT, "core_slot": SAND_SLOT})
    # The route statistics are a report now (statistics are checks, not targets): values beside targets, no verdict.
    report: dict[str, dict[str, Any]] = applied.data["route_gate"]
    assert all(set(entry) == {"value", "target"} for entry in report.values()), report
    assert report[tools_layout.CORRIDOR_WIDTH_GATE]["target"] == round(ENDOR_PURPOSE.relief_corridor_width_p50_world)
    checks: list[str] = [entry["check"] for entry in applied.data["purpose_gate"].values()]
    assert checks == sorted(checks, key=tools_layout.GATE_CHECKS.index), checks
    assert census.measure_route_layer(context.document).has_loops


def test_routes_keep_off_ponds(shipped_rows: list[census.CensusRow]) -> None:
    context: AgentContext = make_session("Endor", SEEDS[1])
    document: MapDocument = context.document
    assert tools_water.read_recorded_ponds(document)
    plan: dict[str, Any] = run_tool(context, "plan_layout", layout_arguments(context, SEEDS[1])).data
    keep_off: np.ndarray = tools_water.rasterize_pond_keep_off(document)
    # apply_layout reads the cell routes of the last plan from the document; the tool output only has world points.
    stored: layout_planner.LayoutPlan = document._agent_layout_plan.plan
    # A pond spur's last cell is the pond's shore point, which may lie on the keep-off ring: the spur touches the shore
    # there so the painted end reads as serving the pond.
    route_cells: list[tuple[int, int]] = [cell for route in stored.routes
                                          for cell in (route.cells[:-1] if route.ends_at == route_profile.PLACE_POND
                                                       else route.cells)]
    on_keep_off: list[tuple[int, int]] = [cell for cell in route_cells if keep_off[
        cell[0] * layout_planner.COARSE_STEP_VERTICES, cell[1] * layout_planner.COARSE_STEP_VERTICES]]
    assert plan["routes"] and not on_keep_off


def test_family_fallback_without_reference(shipped_rows: list[census.CensusRow]) -> None:
    """A mod planet with no shipped map pools its family; temperate's median map has no web, so no trail web."""
    targets, source = layer_profiles.choose_layer_targets(SHIPPED_ROWS, "Kashyyyk", SHIPPED_SIDE_WORLD,
                                                          family="swamp")
    assert source.startswith(layer_profiles.SOURCE_FAMILY)
    assert tools_layout.pool_route_profile(targets.pool) == NO_ROUTE_PROFILE
    webbed_rows: list[census.CensusRow] = [make_layer_row(f"web{index}", "Dagobah", ENDOR_ROUTES) for index in range(3)]
    webbed_targets, _ = layer_profiles.choose_layer_targets(webbed_rows, "Felucia", SHIPPED_SIDE_WORLD)
    pooled: RouteProfile = tools_layout.pool_route_profile(webbed_targets.pool)
    assert pooled.has_loops and pooled.junctions_per_km == pytest.approx(ENDOR_ROUTES.junctions_per_km)
    assert tools_layout.pool_purpose_profile(targets.pool) is None
    context: AgentContext = make_session("Kashyyyk", SEEDS[0])
    plan: dict[str, Any] = run_tool(context, "plan_layout", {**layout_arguments(context, SEEDS[0]),
                                                             "family": "swamp"}).data
    assert plan["route_profile"]["source"].startswith(layer_profiles.SOURCE_FAMILY)
    assert plan["trail_web"] is None


def test_census_judges_the_web_only_against_a_web_reference() -> None:
    sparse: RouteProfile = replace(ENDOR_ROUTES, junctions_per_km=ENDOR_ROUTES.junctions_per_km / 2,
                                   enclosed_cells_per_km2=ENDOR_ROUTES.enclosed_cells_per_km2 * 2)
    against_endor: census.CensusComparison = census.compare_rows(make_layer_row("session", "Endor", sparse),
                                                                 SHIPPED_ROWS, {})
    assert set(census.ROUTE_REFERENCE_METRICS) <= set(_list_departing_metrics(against_endor))
    assert against_endor["metrics"]["route_junctions_per_km"]["verdict"] == "below"
    within: census.CensusComparison = census.compare_rows(make_layer_row("session", "Endor", ENDOR_ROUTES),
                                                          SHIPPED_ROWS, {})
    assert not any(name.startswith(census.ROUTE_METRIC_PREFIX) for name in _list_departing_metrics(within))
    against_tatooine: census.CensusComparison = census.compare_rows(make_layer_row("session", "Tatooine", sparse),
                                                                    SHIPPED_ROWS, {})
    assert not any(name.startswith(census.ROUTE_METRIC_PREFIX) for name in _list_departing_metrics(against_tatooine))
    assert against_tatooine["metrics"]["route_junctions_per_km"]["verdict"] == "descriptive"


def test_route_profile_survives_json_round_trip() -> None:
    row: census.CensusRow = make_layer_row(ENDOR_MAP, "Endor", ENDOR_ROUTES)
    restored: LayerProfiles | None = layer_profiles.read_row_layers(json.loads(json.dumps(row)))
    assert restored is not None and restored.routes == ENDOR_ROUTES


@pytest.fixture(scope="module")
def shipped_game() -> headless.Game:
    return headless.load_game(configured_game_root())


def _measure_shipped(game: headless.Game, planet: str) -> RouteProfile:
    found: tuple[str, MapDocument] | None = open_planet_reference(
        game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None, planet
    return census.measure_route_layer(found[1])


def test_endor_routes_learned(shipped_game: headless.Game) -> None:
    endor: RouteProfile = _measure_shipped(shipped_game, "Endor")
    for name in ("junctions_per_km", "enclosed_cells_per_km2", "dead_ends_per_km", "width_p50_world",
                 "width_p90_world", "coverage_gap_p90_world", "rim_share_ratio"):
        assert getattr(endor, name) == pytest.approx(getattr(ENDOR_ROUTES, name), rel=LEARNED_TOLERANCE_RATIO), name
    assert endor.has_loops and endor.core_texture == SAND_TEXTURE
    assert endor.ring_road_count == ENDOR_ROUTES.ring_road_count


@pytest.mark.parametrize("planet", ("Tatooine", "Dagobah", "Mandalore"))
def test_maps_without_a_trail_web_have_no_loops(shipped_game: headless.Game, planet: str) -> None:
    """Tatooine is a tree of paths, and neither Dagobah nor Mandalore paints a dirt or sand web."""
    assert _measure_shipped(shipped_game, planet) == NO_ROUTE_PROFILE


@pytest.fixture(scope="module")
def measured_rows(shipped_game: headless.Game) -> list[census.CensusRow]:
    # describe_map, not measure_layer_profiles alone: the purpose layer needs the map's object catalogue.
    return [census.describe_map(reference.stock_context(shipped_game), ENDOR_MAP)]


@pytest.mark.parametrize("seed", SEEDS)
def test_trail_web_is_new(shipped_game: headless.Game, measured_rows: list[census.CensusRow], seed: int,
                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: measured_rows)
    context: AgentContext = make_session("Endor", seed, shipped_game)
    plan: dict[str, Any] = run_tool(context, "plan_layout", layout_arguments(context, seed)).data
    assert plan["trail_web_novelty"]["max_reference_correlation"] < relief_profile.NOVELTY_MAX_CORRELATION
