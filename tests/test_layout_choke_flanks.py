"""Proposed choke flank hills keep off held ground, and a lane over a bridge counts its deck as its choke (a review
brief G); synthetic terrains, no game data needed."""
from __future__ import annotations

import numpy as np

from tededit import shaping
from tededit.agent.authoring import layout_planner as planner
from test_layout_separate_crossings import BASES_WORLD as RIVER_BASES_WORLD, CAPTURES_WORLD as RIVER_CAPTURES_WORLD
from test_layout_separate_crossings import make_river

# A flat 4 km map with one lane between two bases and no captures.
SIDE_VERTICES = 201
BASES_WORLD = ((600.0, 2000.0), (3400.0, 2000.0))
SEED = 3
LANE_COUNT = 1
CHOKE_COUNT = 1


def _flat_terrain(held_mask: np.ndarray | None = None) -> planner.Terrain:
    heights: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES))
    return planner.Terrain(heights, heights.copy(), np.ones(heights.shape, dtype=bool), 0.0, held_mask=held_mask)


def _flank_request() -> planner.LayoutRequest:
    return planner.LayoutRequest(BASES_WORLD, (), LANE_COUNT, CHOKE_COUNT, SEED)


def _rasterize_vertices(polygons: tuple[tuple[planner.Point, ...], ...]) -> np.ndarray:
    columns: np.ndarray
    rows: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES), dtype=np.float64)
    mask: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    for polygon in polygons:
        mask |= shaping.inside_polygon(list(polygon), columns * shaping.CELL, rows * shaping.CELL)
    return mask


def _list_flanks(plan: planner.LayoutPlan) -> tuple[tuple[planner.Point, ...], ...]:
    return tuple(flank for choke in plan.chokes for flank in choke.flank_polygons)


def test_choke_flanks_avoid_held_ground() -> None:
    free_plan: planner.LayoutPlan = planner.plan_layout(_flat_terrain(), _flank_request())
    free_flanks: tuple[tuple[planner.Point, ...], ...] = _list_flanks(free_plan)
    assert free_flanks, "open flat ground fits a proposed choke"
    # Hold the ground under the flanks the planner chose on free ground, as a stored corridor would.
    held: np.ndarray = _rasterize_vertices(free_flanks)
    plan: planner.LayoutPlan = planner.plan_layout(_flat_terrain(held), _flank_request())
    flanks: tuple[tuple[planner.Point, ...], ...] = _list_flanks(plan)
    assert flanks, "the choke moves along the lane instead of being dropped"
    for flank in flanks:
        flank_vertices: np.ndarray = _rasterize_vertices((flank,))
        assert flank_vertices.any()
        assert float(np.mean(held[flank_vertices])) <= planner.CHOKE_FLANK_MAX_HELD_RATIO


def test_choke_flanks_on_wholly_held_ground_are_not_proposed() -> None:
    held: np.ndarray = np.ones((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    plan: planner.LayoutPlan = planner.plan_layout(_flat_terrain(held), _flank_request())
    assert not _list_flanks(plan)
    assert any("held ground" in warning for warning in plan.warnings)


def test_bridge_counts_as_choke() -> None:
    terrain: planner.Terrain = make_river()
    # More chokes wanted than lanes: every lane is bridged, so none may get flank hills.
    choke_count: int = len(terrain.crossings) + 1
    request: planner.LayoutRequest = planner.LayoutRequest(RIVER_BASES_WORLD, RIVER_CAPTURES_WORLD,
                                                           len(terrain.crossings), choke_count, SEED)
    plan: planner.LayoutPlan = planner.plan_layout(terrain, request)
    bridged_lanes: set[int] = {route_crossing.route_index for route_crossing in plan.crossings
                               if plan.routes[route_crossing.route_index].kind == "lane"}
    deck_chokes: list[planner.Choke] = [choke for choke in plan.chokes if choke.deck_id is not None]
    assert bridged_lanes and {choke.lane for choke in deck_chokes} == bridged_lanes
    assert {choke.deck_id for choke in deck_chokes} == {crossing.deck_id for crossing in terrain.crossings}
    assert not any(choke.flank_polygons for choke in plan.chokes if choke.lane in bridged_lanes)
