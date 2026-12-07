"""a River's crossing points pin its bent course, carve_path records its crossings so sink_ponds
keeps ponds and their bands off them, and an unbridged River's approach change reads as unbridged, not as a fault.
Synthetic maps only; no game data."""
from __future__ import annotations

import numpy as np
import pytest
from test_agent_crossings_r52 import COURSE_BEND_WORLD, OFF_COURSE_WORLD, TEST_BRIDGE, carve_bent_canyon
from test_agent_terrain import R47_RIVER_MEANDER_RATIO, R47_RIVER_POINTS, R47_RIVER_WIDTH_WORLD, RIVER_MAP_PATCHES
from test_agent_terrain_r46 import make_context, side_world

from tededit import paths, shaping
from tededit.agent.authoring import water_profile
from tededit.agent import AgentContext, AgentToolError, playability, tools_terrain, tools_water
from tededit.agent.results import ToolResult
from tededit.document import MapDocument

HALF_RATIO = 0.5
# The drawn vertex an earlier run bends swing farthest from (its middle), as an earlier forest test's crossing on a drawn vertex.
PINNED_VERTEX_INDEX = 3
RIVER_SEED = 7
# A ruler-straight drawn river over an earlier run map side, and crossing points on it at a third and two thirds of its length,
# where the learned bends swing far off it: pinned there, every attempt reads ruler straight.
STRAIGHT_RIVER_POINTS: tuple[tuple[float, float], ...] = ((2200, 0), (2200, 3100), (2200, 6200))
STRAIGHT_RIVER_PINS: tuple[tuple[float, float], ...] = ((2200, 2067), (2200, 4133))
# A test pond's square side, and how far past a crossing's ramp foot (along the crossing) it stands: well inside the
# keep-off ring plus band, or well beyond it.
POND_SIDE_WORLD = 80.0
POND_NEAR_FOOT_WORLD = tools_water.ROUTE_POND_CLEARANCE_WORLD + POND_SIDE_WORLD
POND_FAR_FOOT_WORLD = 4 * tools_water.ROUTE_POND_BAND_WORLD


def test_crossing_point_on_the_drawn_polyline_pins_the_bent_course() -> None:
    """crossing points on drawn vertices ended 926-999 world units off the course the bends drew."""
    document: MapDocument = MapDocument.new("land", patches=RIVER_MAP_PATCHES)
    recipe: paths.OrganicRecipe = paths.OrganicRecipe(width=R47_RIVER_WIDTH_WORLD, seed=RIVER_SEED)
    pin: np.ndarray = np.asarray(R47_RIVER_POINTS[PINNED_VERTEX_INDEX], dtype=np.float64)
    free: tools_terrain.RiverCourse = tools_terrain._bend_river_course(
        document, R47_RIVER_POINTS, recipe, R47_RIVER_MEANDER_RATIO,
        water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO, ())
    pinned: tools_terrain.RiverCourse = tools_terrain._bend_river_course(
        document, R47_RIVER_POINTS, recipe, R47_RIVER_MEANDER_RATIO,
        water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO, (pin,))
    reach_world: float = paths.reach_of(recipe)
    assert float(np.hypot(*(np.asarray(free.points) - pin).T).min()) > reach_world
    assert float(np.hypot(*(np.asarray(pinned.points) - pin).T).min()) < shaping.CELL
    assert not tools_terrain._is_straight_river_course(pinned)


def test_pinned_course_is_the_natural_attempt_pulled_least() -> None:
    document: MapDocument = MapDocument.new("land", patches=RIVER_MAP_PATCHES)
    recipe: paths.OrganicRecipe = paths.OrganicRecipe(width=R47_RIVER_WIDTH_WORLD, seed=RIVER_SEED)
    pins: tuple[np.ndarray, ...] = (np.asarray(R47_RIVER_POINTS[PINNED_VERTEX_INDEX], dtype=np.float64),)
    chosen: tools_terrain.RiverCourse = tools_terrain._bend_river_course(
        document, R47_RIVER_POINTS, recipe, R47_RIVER_MEANDER_RATIO,
        water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO, pins)
    drawn: water_profile.ChannelCourse = water_profile.measure_channel_course(np.asarray(R47_RIVER_POINTS, dtype=float))
    missing_world: float = (water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO - drawn.excursion_chord_ratio) * (
        drawn.chord_world)
    natural_pulls_world: list[float] = []
    for attempt in range(tools_terrain.RIVER_BEND_ATTEMPTS):
        course: tools_terrain.RiverCourse = tools_terrain._draw_river_bends(
            document, R47_RIVER_POINTS, recipe.width, R47_RIVER_MEANDER_RATIO,
            recipe.seed + attempt * tools_terrain.RIVER_BEND_RETRY_SEED_STEP, missing_world, pins)
        if not tools_terrain._is_straight_river_course(course):
            natural_pulls_world.append(course.total_pin_pull_world)
    assert chosen.total_pin_pull_world == min(natural_pulls_world)


def test_pins_that_would_straighten_the_river_refuse_and_name_where() -> None:
    """two crossing points on a near-straight polyline pinned the bends out (sinuosity 1.20, a 4%
    swing). The bends are kept and carve_path refuses, naming where the bends ran past each crossing."""
    document: MapDocument = MapDocument.new("land", patches=RIVER_MAP_PATCHES)
    recipe: paths.OrganicRecipe = paths.OrganicRecipe(width=R47_RIVER_WIDTH_WORLD, seed=RIVER_SEED)
    pins: tuple[np.ndarray, ...] = tuple(np.asarray(point, dtype=np.float64) for point in STRAIGHT_RIVER_PINS)
    with pytest.raises(AgentToolError, match=r"ruler straight.*crossing \[\d+, \d+\]: the bends ran \d+ world units "
                                             r"off it, at \[\d+, \d+\].*Draw the bends into the polyline"):
        tools_terrain._bend_river_course(document, STRAIGHT_RIVER_POINTS, recipe, R47_RIVER_MEANDER_RATIO,
                                         water_profile.NATURAL_RIVER_EXCURSION_CHORD_RATIO, pins)


def test_off_course_refusal_names_the_nearest_course_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_terrain, "find_widest_accepted_bridge", lambda _context: TEST_BRIDGE)
    context: AgentContext = make_context("Tatooine")
    side: float = side_world(context.document)
    with pytest.raises(AgentToolError, match=r"the nearest course point is \[\d+, \d+\]"):
        carve_bent_canyon(context, {"crossing_points": [[side * HALF_RATIO, side * HALF_RATIO + OFF_COURSE_WORLD]]})


def test_unbridged_river_approach_change_says_bridge_next() -> None:
    """"approaches 3 -> 0" on a River with no bridge yet made the agent undo it."""
    before: dict[int, playability.BaseApproach] = {0: playability.BaseApproach(0, 3, 1.0)}
    after: dict[int, playability.BaseApproach] = {0: playability.BaseApproach(0, 0, 0.0)}
    warnings: list[str] = playability.describe_unbridged_river_approaches(before, after)
    assert len(warnings) == 1
    assert "unbridged" in warnings[0] and "place_bridge" in warnings[0] and "->" not in warnings[0]
    assert playability.describe_unbridged_river_approaches(before, before) == []


def make_square_pond_mask(shape: tuple[int, int], centre_world: np.ndarray) -> np.ndarray:
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(shape) * shaping.CELL
    half_world: float = POND_SIDE_WORLD * HALF_RATIO
    return (np.abs(cols_world - centre_world[0]) <= half_world) & (np.abs(rows_world - centre_world[1]) <= half_world)


def test_ponds_and_their_bands_keep_off_a_recorded_crossing(monkeypatch: pytest.MonkeyPatch) -> None:
    """a pond sunk before the bridge laid its band over the east ramp foot, and no trail reached
    the deck. carve_path records the crossing's ramp feet; a pond whose ring or band covers one is refused."""
    monkeypatch.setattr(tools_terrain, "find_widest_accepted_bridge", lambda _context: TEST_BRIDGE)
    context: AgentContext = make_context("Tatooine")
    side: float = side_world(context.document)
    crossing_point: list[float] = [side * HALF_RATIO, side * HALF_RATIO + COURSE_BEND_WORLD]
    carved: ToolResult = carve_bent_canyon(context, {"crossing_points": [crossing_point]})
    assert carved.data["crossings"]
    recorded: tuple[tools_terrain.RecordedRiverCrossing, ...] = tools_terrain.read_recorded_river_crossings(
        context.document)
    assert len(recorded) == 1
    crossing_ways: np.ndarray | None = tools_water._build_crossing_ways(context.document)
    assert crossing_ways is not None
    shape: tuple[int, int] = context.document.heights.shape
    empty: np.ndarray = np.zeros(shape, dtype=bool)
    ground: tools_water.SiteGround = tools_water.SiteGround(empty, empty, np.zeros(shape), empty, ~empty, ~empty,
                                                            np.ones(shape), crossing_ways=crossing_ways)
    foot: np.ndarray = np.asarray(recorded[0].feet[1], dtype=np.float64)
    outward: np.ndarray = foot - np.asarray(recorded[0].feet[0], dtype=np.float64)
    outward /= float(np.linalg.norm(outward))
    near: np.ndarray = make_square_pond_mask(shape, foot + outward * POND_NEAR_FOOT_WORLD)
    far: np.ndarray = make_square_pond_mask(shape, foot + outward * POND_FAR_FOOT_WORLD)
    assert tools_water._is_covering_crossing_way(ground, near)
    assert not tools_water._is_covering_crossing_way(ground, far)
    assert context.document.undo()
    assert tools_terrain.read_recorded_river_crossings(context.document) == ()

