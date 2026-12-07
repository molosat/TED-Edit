"""plan_layout spreads a base's exits one per intended opening (far enough apart
along the approach ring for a separator, on the base's front), and a road keeps straight on a bridge leg instead of
meandering across the deck. Synthetic flat terrain and routes; no game data."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tededit import shaping, terrain_noise
from tededit.agent.authoring import layout_planner, relief_raster
from tededit.agent import playability, tools_layout
from test_agent_routes_layer import ENDOR_PURPOSE

FLAT_MAP_SIDE_VERTICES = 257
PLAYABLE_INSET_VERTICES = 8
BASE_INSET_RATIO = 0.25
# Shipped Endor's ring (base_separators calibration): narrowest opening 481, narrow (10th percentile) separator 170.
ENDOR_EXIT_SPACING_WORLD = 481.0 + 170.0
APPROACH_RANGE = (3, 3)
SEEDS = (0, 1, 2, 3, 4, 5)
# A deck and the road crossing it, the deck along y = DECK_AXIS_Y_WORLD from DECK_START_X to DECK_END_X.
DECK_AXIS_Y_WORLD = 1000.0
DECK_START_X_WORLD = 800.0
DECK_END_X_WORLD = 1400.0
DECK_WIDTH_WORLD = 161.0
ROAD_WIDTH_WORLD = 160.0
ROAD_SPAN_WORLD = 2400.0
ROAD_POINT_STEP_WORLD = 80.0
ROAD_SWAY_WORLD = 60.0
ROAD_SWAY_WAVELENGTH_WORLD = 900.0
DECK_AXIS_TOLERANCE_RATIO = 0.25


def make_flat_terrain() -> layout_planner.Terrain:
    heights_world: np.ndarray = np.zeros((FLAT_MAP_SIDE_VERTICES, FLAT_MAP_SIDE_VERTICES))
    play_mask: np.ndarray = np.zeros(heights_world.shape, dtype=bool)
    play_mask[PLAYABLE_INSET_VERTICES:-PLAYABLE_INSET_VERTICES, PLAYABLE_INSET_VERTICES:-PLAYABLE_INSET_VERTICES] = True
    return layout_planner.Terrain(heights_world, relief_raster.measure_slope_degrees(heights_world), play_mask, 0.0)


def make_exit_request(seed: int) -> layout_planner.LayoutRequest:
    side_world: float = (FLAT_MAP_SIDE_VERTICES - 1) * shaping.CELL
    middle_world: float = side_world / 2
    bases: tuple[tuple[float, float], tuple[float, float]] = (
        (side_world * BASE_INSET_RATIO, middle_world), (side_world * (1 - BASE_INSET_RATIO), middle_world))
    return layout_planner.LayoutRequest(bases, (), tools_layout.DEFAULT_LANE_COUNT, 0, seed, is_trail_mesh=True,
                                        purpose_profile=ENDOR_PURPOSE, approach_count_range=APPROACH_RANGE,
                                        exit_spacing_world=ENDOR_EXIT_SPACING_WORLD)


def measure_ring_gap_world(first_degrees: float, second_degrees: float) -> float:
    turn_degrees: float = layout_planner._measure_turn_degrees(first_degrees, second_degrees)
    return math.radians(turn_degrees) * playability.BASE_APPROACH_RADIUS_WORLD


@pytest.mark.parametrize("seed", SEEDS)
def test_exits_stand_a_separator_apart_on_the_front(seed: int) -> None:
    request: layout_planner.LayoutRequest = make_exit_request(seed)
    terrain: layout_planner.Terrain = make_flat_terrain()
    travel: layout_planner.BaseTravel = layout_planner.measure_base_travel(terrain, request)
    exits: list[layout_planner.PlannedDestination] = layout_planner.choose_base_exits(
        terrain, request, ENDOR_PURPOSE, np.random.default_rng(seed), travel)
    for base_index, base in enumerate(request.bases):
        bearings: list[float] = [item.bearing_degrees for item in exits if item.base_index == base_index]
        assert len(bearings) == APPROACH_RANGE[0], (seed, base_index, bearings)
        other: tuple[float, float] = request.bases[1 - base_index]
        front_degrees: float = math.degrees(math.atan2(other[1] - base[1], other[0] - base[0]))
        for index, bearing in enumerate(bearings):
            assert (layout_planner._measure_turn_degrees(bearing, front_degrees)
                    <= layout_planner.EXIT_FRONT_HALF_TURN_DEGREES), (seed, base_index, bearings)
            for other_bearing in bearings[index + 1:]:
                assert measure_ring_gap_world(bearing, other_bearing) >= ENDOR_EXIT_SPACING_WORLD, (
                    seed, base_index, bearings)


def build_deck_crossing_route() -> layout_planner.Route:
    """A swaying road from west to east over the deck, snapped onto it as plan_layout snaps roads."""
    xs_world: np.ndarray = np.arange(0.0, ROAD_SPAN_WORLD + 1, ROAD_POINT_STEP_WORLD)
    ys_world: np.ndarray = DECK_AXIS_Y_WORLD + ROAD_SWAY_WORLD * np.sin(math.tau * xs_world / ROAD_SWAY_WAVELENGTH_WORLD)
    points: tuple[tuple[float, float], ...] = tuple((float(x), float(y)) for x, y in zip(xs_world, ys_world))
    route: layout_planner.Route = layout_planner.Route(
        "lane", (), points, layout_planner.measure_polyline_world(points), "base")
    crossing: layout_planner.Crossing = layout_planner.Crossing(
        4, (DECK_START_X_WORLD, DECK_AXIS_Y_WORLD), (DECK_END_X_WORLD, DECK_AXIS_Y_WORLD), DECK_WIDTH_WORLD)
    snapped: list[layout_planner.Route]
    snapped, _ = layout_planner.snap_routes_to_crossings([route], (crossing,))
    return snapped[0]


def measure_deck_drift_world(curve: np.ndarray) -> float:
    on_deck: np.ndarray = (curve[:, 0] >= DECK_START_X_WORLD) & (curve[:, 0] <= DECK_END_X_WORLD)
    return float(np.abs(curve[on_deck, 1] - DECK_AXIS_Y_WORLD).max())


def test_a_crossing_span_keeps_to_the_deck_axis_under_the_meander() -> None:
    route: layout_planner.Route = build_deck_crossing_route()
    assert route.crossing_spans == (((DECK_START_X_WORLD, DECK_AXIS_Y_WORLD), (DECK_END_X_WORLD, DECK_AXIS_Y_WORLD)),)
    meander_ratio: float = tools_layout.ROAD_RECIPE_ORGANIC_DEFAULTS[tools_layout.TRAIL_RECIPE].meander_ratio
    tolerance_world: float = DECK_WIDTH_WORLD * DECK_AXIS_TOLERANCE_RATIO
    for seed in SEEDS:
        straight, _ = terrain_noise.meander_curve(route.points, ROAD_WIDTH_WORLD, meander_ratio, seed,
                                                  straight_spans=route.crossing_spans)
        assert measure_deck_drift_world(straight) <= tolerance_world, seed
    wandering: list[float] = [
        measure_deck_drift_world(terrain_noise.meander_curve(route.points, ROAD_WIDTH_WORLD, meander_ratio, seed)[0])
        for seed in SEEDS]
    assert max(wandering) > tolerance_world, "the meander alone wanders off the deck axis, so the test bites"


def test_the_meander_fades_back_in_past_the_ramp_feet() -> None:
    route: layout_planner.Route = build_deck_crossing_route()
    meander_ratio: float = tools_layout.ROAD_RECIPE_ORGANIC_DEFAULTS[tools_layout.TRAIL_RECIPE].meander_ratio
    straight, arc = terrain_noise.meander_curve(route.points, ROAD_WIDTH_WORLD, meander_ratio, SEEDS[0],
                                                straight_spans=route.crossing_spans)
    plain, _ = terrain_noise.meander_curve(route.points, ROAD_WIDTH_WORLD, meander_ratio, SEEDS[0])
    fade_world: float = ROAD_WIDTH_WORLD * terrain_noise.STRAIGHT_SPAN_FADE_WIDTHS
    is_far_off_deck: np.ndarray = ((straight[:, 0] < DECK_START_X_WORLD - 2 * fade_world)
                                   | (straight[:, 0] > DECK_END_X_WORLD + 2 * fade_world))
    np.testing.assert_allclose(straight[is_far_off_deck], plain[is_far_off_deck], atol=1.0)
    steps_world: np.ndarray = np.linalg.norm(np.diff(straight, axis=0), axis=1)
    assert float(steps_world.max()) < 2 * float(np.median(steps_world)), "no kink where the meander fades"
