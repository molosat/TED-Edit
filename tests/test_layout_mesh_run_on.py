"""the mesh pass runs dead ends on to the nearest other road only while the web's dead-end
share stands above the reference's, so the web keeps the reference's dead ends. A synthetic comb of spurs between two
roads on flat terrain; the ring judge and the mesh pass's other stops are stubbed, so only the dead-end rule decides.
the dead-end stop waits for the learned cell density, an unused crossing joins the web on both
banks, and pond bands leave crossing strips open."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tededit.agent.authoring import layout_planner, relief_raster
from tededit.agent.authoring.route_profile import NO_ROUTE_PROFILE, RouteProfile
from test_agent_base_exits_r46 import make_exit_request, make_flat_terrain

# Planning-cell rows of the two roads and the columns they span; spurs rise from the first road and stop a few cells
# short of the second, so each spur's nearest other road is the second one, straight ahead.
FIRST_ROAD_ROW = 40
SECOND_ROAD_ROW = 74
SPUR_TIP_ROW = 70
ROAD_FIRST_COL = 10
ROAD_LAST_COL = 118
SPUR_COLS: tuple[int, ...] = (20, 40, 60, 80, 100)
# Learned rates whose dead-end share (0.55) the comb's share passes after two spurs run on: 9 dead ends (5 spurs, 4 road
# ends) over 5 junctions reads 0.64, then 8/14 = 0.57, then 7/14 = 0.50.
LEARNED_JUNCTIONS_PER_KM = 0.45
LEARNED_DEAD_ENDS_PER_KM = 0.55
EXPECTED_RUN_ON_COUNT = 2
ROAD_END_COUNT = 4
# No painted-share limit: the stubbed stops leave the dead-end rule alone in charge.
NO_SHARE_LIMIT_RATIO = 1.0
# a review 1.1: while the web's cells per km2 stand under the learned density, the dead-end share does not stop
# the run on; a learned density no comb reaches keeps every spur running on.
UNREACHED_CELLS_PER_KM2 = 100.0
# A crossing strip between the roads that no road runs over, one both roads already reach, and
# a pond's keep-off ring beside the unused strip's upper foot.
UNUSED_STRIP_ROWS: tuple[int, int] = (50, 64)
UNUSED_STRIP_COLS: tuple[int, int] = (108, 110)
USED_STRIP_COL = 114
POND_ROWS: tuple[int, int] = (63, 65)
POND_COLS: tuple[int, int] = (102, 104)


def build_road(row: int) -> tuple[layout_planner.Cell, ...]:
    return tuple((row, col) for col in range(ROAD_FIRST_COL, ROAD_LAST_COL + 1))


def make_comb_router() -> layout_planner._Router:
    terrain: layout_planner.Terrain = make_flat_terrain()
    request: layout_planner.LayoutRequest = make_exit_request(0)
    grid: layout_planner.CoarseGrid = layout_planner.build_coarse_grid(terrain, request, request.seed, noise_ratio=0.0)
    shape: tuple[int, int] = grid.base_cost.shape
    empty: np.ndarray = np.zeros(shape, dtype=bool)
    router: layout_planner._Router = layout_planner._Router(
        grid, request, [build_road(FIRST_ROAD_ROW), build_road(SECOND_ROAD_ROW)], empty, empty, [])
    for col in SPUR_COLS:
        spur: tuple[layout_planner.Cell, ...] = tuple((row, col) for row in range(FIRST_ROAD_ROW, SPUR_TIP_ROW + 1))
        router.add(spur, layout_planner.TIER_MINOR, layout_planner.PLACE_CLEARING, ())
    return router


def test_run_on_stops_at_reference_dead_end_share(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layout_planner, "_judge_ring", lambda *_arguments: layout_planner.MESH_ADDED)
    monkeypatch.setattr(layout_planner, "_read_mesh_stop", lambda *_arguments: None)
    learned: RouteProfile = replace(NO_ROUTE_PROFILE, junctions_per_km=LEARNED_JUNCTIONS_PER_KM,
                                    dead_ends_per_km=LEARNED_DEAD_ENDS_PER_KM)
    router: layout_planner._Router = make_comb_router()
    run_on_count: int = layout_planner.run_on_dead_ends(router, learned, NO_SHARE_LIMIT_RATIO)
    network: layout_planner.NetworkShape = layout_planner.measure_planned_mesh(router)[0]
    learned_share: float = layout_planner.measure_dead_end_share(LEARNED_JUNCTIONS_PER_KM, LEARNED_DEAD_ENDS_PER_KM)
    assert run_on_count == EXPECTED_RUN_ON_COUNT
    assert layout_planner.measure_dead_end_share(network.junction_count, network.dead_end_count) <= learned_share
    # The spurs left over keep their dead ends.
    assert network.dead_end_count == len(SPUR_COLS) - EXPECTED_RUN_ON_COUNT + ROAD_END_COUNT


def test_run_on_ignores_dead_end_share_under_learned_cell_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layout_planner, "_judge_ring", lambda *_arguments, **_options: layout_planner.MESH_ADDED)
    monkeypatch.setattr(layout_planner, "_read_mesh_stop", lambda *_arguments: None)
    learned: RouteProfile = replace(NO_ROUTE_PROFILE, junctions_per_km=LEARNED_JUNCTIONS_PER_KM,
                                    dead_ends_per_km=LEARNED_DEAD_ENDS_PER_KM,
                                    enclosed_cells_per_km2=UNREACHED_CELLS_PER_KM2)
    router: layout_planner._Router = make_comb_router()
    assert layout_planner.run_on_dead_ends(router, learned, NO_SHARE_LIMIT_RATIO) == len(SPUR_COLS)


def make_crossing_router() -> tuple[layout_planner._Router, np.ndarray]:
    """The comb with an unused crossing strip between its roads and a used one across both; and the unused strip."""
    comb: layout_planner._Router = make_comb_router()
    unused: np.ndarray = np.zeros(comb.grid.base_cost.shape, dtype=bool)
    unused[UNUSED_STRIP_ROWS[0]:UNUSED_STRIP_ROWS[1] + 1, UNUSED_STRIP_COLS[0]:UNUSED_STRIP_COLS[1] + 1] = True
    used: np.ndarray = np.zeros_like(unused)
    used[FIRST_ROAD_ROW:SECOND_ROAD_ROW + 1, USED_STRIP_COL] = True
    grid: layout_planner.CoarseGrid = replace(comb.grid, crossing_mask=unused | used)
    return replace(comb, grid=grid, routes=list(comb.routes)), unused


def test_unused_crossing_joins_the_web_on_both_banks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layout_planner, "_judge_ring", lambda *_arguments, **_options: layout_planner.MESH_ADDED)
    monkeypatch.setattr(layout_planner, "_read_mesh_stop", lambda *_arguments: None)
    router: layout_planner._Router
    unused: np.ndarray
    router, unused = make_crossing_router()
    network_before: list[tuple[layout_planner.Cell, ...]] = router.list_network()
    assert layout_planner.join_unused_crossings(router, NO_ROUTE_PROFILE, NO_SHARE_LIMIT_RATIO) == 1
    joined: tuple[layout_planner.Cell, ...] = router.routes[-1].cells
    feet: tuple[layout_planner.Cell, layout_planner.Cell] = layout_planner._find_strip_feet(unused)
    assert feet[0] in joined and feet[1] in joined
    roads_before: np.ndarray = layout_planner._route_mask(unused.shape, network_before)
    # Both ends of the join meet the web.
    assert roads_before[joined[0]] and roads_before[joined[-1]]


def test_pond_band_leaves_a_crossing_strip_open() -> None:
    router: layout_planner._Router
    unused: np.ndarray
    router, unused = make_crossing_router()
    pond: np.ndarray = np.zeros_like(unused)
    pond[POND_ROWS[0]:POND_ROWS[1] + 1, POND_COLS[0]:POND_COLS[1] + 1] = True
    grid: layout_planner.CoarseGrid = replace(router.grid, keep_off_mask=pond)
    bands: list[tuple[tuple[layout_planner.PlannedDestination, ...], np.ndarray]] = layout_planner._build_pond_bands(
        grid, (), np.zeros_like(unused))
    band: np.ndarray = np.logical_or.reduce([mask for _, mask in bands])
    crossing_ground: np.ndarray = relief_raster.grow_mask(grid.crossing_mask, layout_planner.POND_SIDE_STEPS)
    assert band.any()
    assert not (band & crossing_ground).any()
