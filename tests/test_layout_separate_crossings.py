"""River lanes reserve separate crossings and preserve the reference's approach count; no game data needed."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tededit import shaping
from tededit.agent.authoring import layout_planner as planner, route_profile
from tededit.agent import river_crossings, tools_layout
from test_agent_routes_layer import ENDOR_PURPOSE, ENDOR_ROUTES

# A 4.8 km synthetic river separates two bases; 100-unit bridges stand 2 km apart.
SIDE_CELLS = 241
RIVER_COLUMNS = slice(117, 124)
BASES_WORLD = ((800.0, 2400.0), (4000.0, 2400.0))
BRIDGE_ROWS_WORLD = (1400.0, 3400.0)
BRIDGE_WIDTH_WORLD = 100.0
BRIDGE_START_WORLD = 2160.0
BRIDGE_END_WORLD = 2640.0
APPROACH_COUNT = 3
LANE_COUNT = 2
CAPTURES_WORLD = ((2000.0, 1400.0), (2800.0, 1400.0))
SEEDS = (0, 1, 2)

# Two 195-unit clearings admit the required 250-unit drop-ring open share only near their centres.
# Their centres lie between the ordinary 200-unit candidate samples on a 4 km connecting walk.
DROP_TEST_SIDE_CELLS = 201
DROP_TEST_SIDE_WORLD = 4000.0
DROP_TEST_AXIS_WORLD = 2000.0
DROP_TEST_ROOM_RADIUS_WORLD = 195.0
DROP_TEST_ROOM_CENTRES_WORLD = (1280.0, 2720.0)


def make_river(crossing_count: int = len(BRIDGE_ROWS_WORLD)) -> planner.Terrain:
    heights: np.ndarray = np.zeros((SIDE_CELLS, SIDE_CELLS))
    river: np.ndarray = np.zeros_like(heights, dtype=bool)
    river[:, RIVER_COLUMNS] = True
    crossings: tuple[planner.Crossing, ...] = tuple(
        planner.Crossing(index, (BRIDGE_START_WORLD, row), (BRIDGE_END_WORLD, row), BRIDGE_WIDTH_WORLD)
        for index, row in enumerate(BRIDGE_ROWS_WORLD[:crossing_count])
    )
    return planner.Terrain(heights, heights.copy(), np.ones_like(river), 0.0,
                           water_mask=river, channel_mask=river, crossings=crossings)


def make_request(seed: int, *, has_web: bool) -> planner.LayoutRequest:
    return planner.LayoutRequest(
        BASES_WORLD, CAPTURES_WORLD, LANE_COUNT, 0, seed,
        is_trail_mesh=has_web, route_profile=ENDOR_ROUTES if has_web else None,
        purpose_profile=replace(ENDOR_PURPOSE, destination_counts={}, reach_shares={}) if has_web else None,
        approach_count_range=(APPROACH_COUNT, APPROACH_COUNT) if has_web else None)


@pytest.mark.parametrize('seed', SEEDS)
@pytest.mark.parametrize('has_web', (False, True))
def test_lanes_use_distinct_available_bridges(seed: int, has_web: bool) -> None:
    plan: planner.LayoutPlan = planner.plan_layout(make_river(), make_request(seed, has_web=has_web))
    lanes: dict[planner.Crossing, list[int]] = planner.group_lanes_by_crossing(plan.routes, plan.crossings)
    assert len(lanes) == len(BRIDGE_ROWS_WORLD)
    assert all(len(indices) == 1 for indices in lanes.values())


def test_one_bridge_is_reported_as_a_shared_crossing() -> None:
    request: planner.LayoutRequest = make_request(SEEDS[0], has_web=True)
    plan: planner.LayoutPlan = planner.plan_layout(make_river(1), request)
    assert planner.list_lane_crossing_warnings(plan.routes, plan.crossings, request.lane_count)


@pytest.mark.parametrize('has_corridor_exits', (False, True))
def test_reference_approaches_survive_the_purpose_plan(has_corridor_exits: bool) -> None:
    request: planner.LayoutRequest = make_request(SEEDS[0], has_web=True)
    if not has_corridor_exits:
        request = replace(request, purpose_profile=replace(request.purpose_profile,
                          corridor_base_exit_range=(0, 0), corridor_base_exit_mean=0.0))
    plan: planner.LayoutPlan = planner.plan_layout(make_river(), request)
    painted: np.ndarray = tools_layout.rasterize_planned_web(plan, request, (SIDE_CELLS, SIDE_CELLS))
    for base_index in range(len(BASES_WORLD)):
        assert len(route_profile.measure_exit_bearings_degrees(painted, BASES_WORLD[base_index])) == APPROACH_COUNT
        exits: list[planner.PlannedDestination] = [item for item in plan.destinations
            if item.role == planner.ROLE_EXIT and item.base_index == base_index]
        assert len(exits) == APPROACH_COUNT
        assert not set(exits).intersection(plan.unserved)


def test_unroutable_approaches_remain_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exit route rejected after its stub was selected must survive in the shortfall report."""
    def refuse_exit(router: planner._Router, destination: planner.PlannedDestination,
                    destinations: list[planner.PlannedDestination], *, defer_balance: bool = False) -> None:
        router.unserved.append(destination)

    monkeypatch.setattr(planner, "_plan_exit_route", refuse_exit)
    request: planner.LayoutRequest = make_request(SEEDS[0], has_web=True)
    plan: planner.LayoutPlan = planner.plan_layout(make_river(), request)
    missing: tuple[planner.PlannedDestination, ...] = tuple(
        item for item in plan.unserved if item.role == planner.ROLE_EXIT)
    assert missing
    assert not set(missing).intersection(plan.destinations)
    assert planner.list_exit_shortfall_warnings(request, plan.destinations, missing)


def test_marker_search_finds_clear_drop_rings_between_coarse_samples() -> None:
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices((DROP_TEST_SIDE_CELLS, DROP_TEST_SIDE_CELLS)) * shaping.CELL
    play_mask: np.ndarray = rows_world == DROP_TEST_AXIS_WORLD
    for centre_world in DROP_TEST_ROOM_CENTRES_WORLD:
        play_mask |= np.hypot(cols_world - centre_world, rows_world - DROP_TEST_AXIS_WORLD) <= DROP_TEST_ROOM_RADIUS_WORLD
    heights: np.ndarray = np.zeros(play_mask.shape)
    terrain: planner.Terrain = planner.Terrain(heights, heights.copy(), play_mask, 0.0)
    request: planner.LayoutRequest = planner.LayoutRequest(
        ((0.0, DROP_TEST_AXIS_WORLD), (DROP_TEST_SIDE_WORLD, DROP_TEST_AXIS_WORLD)), (), LANE_COUNT, 0, SEEDS[0])
    coarse: planner.FairMarkerPlan = planner._place_fair_markers_at_spacing(
        terrain, request, 0, 1, np.random.default_rng(SEEDS[0]), planner.OPEN_GROUND_SPACING_WORLD)
    assert not coarse.markers
    placement: planner.FairMarkerPlan = planner.place_fair_markers(
        terrain, request, 0, 1, np.random.default_rng(SEEDS[0]))
    assert len(placement.markers) == 2
    first, second = placement.markers
    assert first.kind == second.kind == planner.PLACE_REINFORCEMENT
    assert first.travel_world == second.travel_world[::-1]
    assert all(planner.has_clear_drop_ring(terrain, marker.position) for marker in placement.markers)
    assert not placement.warnings


# a lane crossed deck 13, then ran beside deck 3's long ramp strip on both banks. Snapping it onto
# deck 3 erased its deck 13 leg, yet both decks were listed. Deck 3 here is the long strip, deck 13 the short one.
LONG_DECK_ID = 3
SHORT_DECK_ID = 13
LONG_DECK_ROW_WORLD = 1000.0
SHORT_DECK_ROW_WORLD = 1400.0
LONG_DECK_X_WORLD = (700.0, 1400.0)
SHORT_DECK_X_WORLD = (850.0, 1250.0)
ROUTE_POINT_SPACING_WORLD = 40.0
# The road runs beside the long strip, inside its snap margin, on each bank.
ROUTE_BESIDE_LONG_DECK_ROW_WORLD = 1080.0
ROUTE_CORNERS_WORLD: tuple[tuple[float, float], ...] = (
    (300.0, ROUTE_BESIDE_LONG_DECK_ROW_WORLD), (750.0, ROUTE_BESIDE_LONG_DECK_ROW_WORLD),
    (800.0, SHORT_DECK_ROW_WORLD), (1300.0, SHORT_DECK_ROW_WORLD),
    (1350.0, ROUTE_BESIDE_LONG_DECK_ROW_WORLD), (1800.0, ROUTE_BESIDE_LONG_DECK_ROW_WORLD))
SEPARATE_SPREAD_RATIO = 0.198
SHORTFALL_CAPTURE_PAIRS = 8


def make_detour_route() -> planner.Route:
    points: list[tuple[float, float]] = [ROUTE_CORNERS_WORLD[0]]
    for start, end in zip(ROUTE_CORNERS_WORLD, ROUTE_CORNERS_WORLD[1:]):
        count: int = max(1, round(float(np.hypot(end[0] - start[0], end[1] - start[1])) / ROUTE_POINT_SPACING_WORLD))
        points.extend((float(x), float(y)) for x, y in zip(np.linspace(start[0], end[0], count + 1)[1:],
                                                           np.linspace(start[1], end[1], count + 1)[1:]))
    return planner.Route("lane", (), tuple(points), planner.measure_polyline_world(tuple(points)), "base")


@pytest.mark.parametrize('is_short_deck_first', (True, False))
def test_route_crossings_list_only_touched_decks(is_short_deck_first: bool) -> None:
    long_deck: planner.Crossing = planner.Crossing(
        LONG_DECK_ID, (LONG_DECK_X_WORLD[0], LONG_DECK_ROW_WORLD), (LONG_DECK_X_WORLD[1], LONG_DECK_ROW_WORLD),
        BRIDGE_WIDTH_WORLD)
    short_deck: planner.Crossing = planner.Crossing(
        SHORT_DECK_ID, (SHORT_DECK_X_WORLD[0], SHORT_DECK_ROW_WORLD), (SHORT_DECK_X_WORLD[1], SHORT_DECK_ROW_WORLD),
        BRIDGE_WIDTH_WORLD)
    crossings: tuple[planner.Crossing, ...] = ((short_deck, long_deck) if is_short_deck_first
                                               else (long_deck, short_deck))
    snapped: list[planner.Route]
    found: list[planner.RouteCrossing]
    snapped, found = planner.snap_routes_to_crossings([make_detour_route()], crossings)
    assert [route_crossing.crossing.deck_id for route_crossing in found] == [SHORT_DECK_ID]
    assert short_deck.start in snapped[0].points and short_deck.end in snapped[0].points
    assert snapped[0].crossing_spans == ((short_deck.start, short_deck.end),)


def test_lane_warning_names_unused_deck() -> None:
    """both lanes shared deck 3 while deck 13 stood unused, and the warning counted only the decks lanes
    used; the plan with a lane on each deck had been refused at a 19.8% team spread. The warning now names the idle
    deck and that cost."""
    terrain: planner.Terrain = make_river()
    used, idle = terrain.crossings
    lane: planner.Route = planner.Route("lane", ((0, 0),), BASES_WORLD,
                                        float(np.hypot(*np.subtract(*BASES_WORLD))), "base")
    shared: tuple[planner.RouteCrossing, ...] = (planner.RouteCrossing(0, used), planner.RouteCrossing(1, used))
    costed: list[str] = planner.list_lane_crossing_warnings((lane, lane), shared, LANE_COUNT, terrain.crossings,
                                                            SEPARATE_SPREAD_RATIO)
    assert f"{idle.describe()} stands unused" in costed[-1]
    assert f"{SEPARATE_SPREAD_RATIO:.1%}" in costed[-1]
    assert f"{planner.MAX_APPLY_BALANCE_SPREAD_RATIO:.0%}" in costed[-1]
    uncosted: list[str] = planner.list_lane_crossing_warnings((lane, lane), shared, LANE_COUNT, terrain.crossings)
    assert f"{idle.describe()} stands unused" in uncosted[-1]
    assert "spread" not in uncosted[-1]


def test_plan_markers_reports_rejecting_rule() -> None:
    """plan_markers said "Only 1 of 2 capture pairs" with no reason. The warning now counts, rung by rung,
    the candidates and the pairs each rule turned away."""
    request: planner.LayoutRequest = make_request(SEEDS[0], has_web=False)
    placement: planner.FairMarkerPlan = planner.place_fair_markers(
        make_river(1), request, SHORTFALL_CAPTURE_PAIRS, 0, np.random.default_rng(SEEDS[0]))
    shortfall: str = next(warning for warning in placement.warnings if warning.startswith("Only "))
    assert "rung 1 (walked through, straddling" in shortfall, shortfall
    for rule_loss in ("candidates", "under the own share", "unmatched", "crowded", "unstraddled", "stood"):
        assert rule_loss in shortfall, shortfall


# the suggested crossing stood 2,150 from the base axis, ranked by its banks alone (34.9% spread once
# placed). Here the bases stand on a slant across the river; the fair site, midway between their rows, has the worst
# bank match of three.
SLANTED_BASES_WORLD = ((800.0, 1400.0), (4000.0, 3400.0))
CANDIDATE_ROWS_WORLD = (1400.0, 2400.0, 4400.0)
CANDIDATE_BANK_DIFFERENCES_WORLD = (0.0, 15.0, 5.0)
FAIR_ROW_WORLD = 2400.0


def test_suggested_crossing_is_nearest_fair_site() -> None:
    request: planner.LayoutRequest = replace(make_request(SEEDS[0], has_web=False), bases=SLANTED_BASES_WORLD)
    travel: planner.BaseTravel = planner.measure_base_travel(make_river(0), request)
    candidates: list[tuple[float, river_crossings.CrossingSite]] = [
        (difference, river_crossings.CrossingSite((BRIDGE_START_WORLD, row), (BRIDGE_END_WORLD, row),
                                                  (0.0, difference), "River"))
        for row, difference in zip(CANDIDATE_ROWS_WORLD, CANDIDATE_BANK_DIFFERENCES_WORLD)]
    ranked: list[river_crossings.CrossingSite] = river_crossings.rank_sites_by_fair_travel(candidates, travel)
    assert ranked[0].start[1] == FAIR_ROW_WORLD
    by_banks: list[river_crossings.CrossingSite] = river_crossings.rank_sites_by_fair_travel(candidates, None)
    assert by_banks[0].start[1] == CANDIDATE_ROWS_WORLD[0]


# its east strip ended in a 24-unit step at x 3320 and the warning said "move the captures". Here
# a steep wall encloses the second deck's east foot against the river and the map's south edge; the wall is one vertex
# thick over SEAL_ROWS_WORLD and SEAL_EXTRA_VERTICES thicker elsewhere, so the seal named is the thin stretch.
WALL_COLUMN = 150
WALL_TOP_ROW = 140
SEAL_EXTRA_VERTICES = 4
SEAL_ROWS_WORLD = (3400.0, 3800.0)
WALL_SLOPE_DEGREES = 45.0


def test_unused_deck_warning_names_sealed_far_bank() -> None:
    terrain: planner.Terrain = make_river()
    slopes_degrees: np.ndarray = terrain.slope_degrees.copy()
    river_east_column: int = RIVER_COLUMNS.stop
    slopes_degrees[WALL_TOP_ROW:WALL_TOP_ROW + SEAL_EXTRA_VERTICES + 1, river_east_column:WALL_COLUMN] = WALL_SLOPE_DEGREES
    slopes_degrees[WALL_TOP_ROW:, WALL_COLUMN:WALL_COLUMN + SEAL_EXTRA_VERTICES + 1] = WALL_SLOPE_DEGREES
    seal_rows: slice = slice(round(SEAL_ROWS_WORLD[0] / shaping.CELL), round(SEAL_ROWS_WORLD[1] / shaping.CELL) + 1)
    slopes_degrees[seal_rows, WALL_COLUMN + 1:WALL_COLUMN + SEAL_EXTRA_VERTICES + 1] = 0.0
    sealed: planner.Terrain = replace(terrain, slope_degrees=slopes_degrees)
    plan: planner.LayoutPlan = planner.plan_layout(sealed, make_request(SEEDS[0], has_web=False))
    cut_off_deck: planner.Crossing = sealed.crossings[1]
    message: str = next(warning for warning in plan.warnings if f"{cut_off_deck.describe()} " in warning
                        and "cut off" in warning)
    assert "move the captures" not in message
    assert "climb limit" in message
    seal_y_world: float = float(message.split("sealed at [")[1].split("]")[0].split(", ")[1])
    assert SEAL_ROWS_WORLD[0] <= seal_y_world <= SEAL_ROWS_WORLD[1]
