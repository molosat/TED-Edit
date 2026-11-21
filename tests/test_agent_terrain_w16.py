"""W16 terrain: an earlier run desert canyon fin. A Cliff refuses carve_depth (it raises a step, so the run's canyon
Cliff left a raised strip that a later River cut to a thin fin at the map edge), and a River on raised ground keeps
its bed carve_depth under the ground at the far end instead of descending to world height 0. Synthetic maps only."""
from __future__ import annotations

import numpy as np
import pytest

from tededit import headless, shaping
from tededit.agent import AgentContext, AgentToolError, run_tool
from tededit.document import MapDocument

MAP_PATCHES = "6x6"
# an earlier run desert raised its relief by 65 world units before carving; any ground well above 0 shows the sink.
BASE_HEIGHT_WORLD = 120.0
CARVE_DEPTH_WORLD = 100.0
CLIFF_WIDTH_WORLD = 400.0
RIVER_WIDTH_WORLD = 500.0
# an earlier run canyon points, top map edge to bottom map edge on its 3720-unit map.
ROUND_32_CANYON_POINTS_WORLD: list[list[float]] = [[1740.0, 0.0], [1980.0, 660.0], [1790.0, 1390.0],
                                                   [1970.0, 2110.0], [1740.0, 2840.0], [1910.0, 3720.0]]
ROUND_32_RIVER_POINTS_WORLD: list[list[float]] = [[1710.0, 0.0], [2150.0, 720.0], [1690.0, 1470.0],
                                                  [2110.0, 2230.0], [1640.0, 3000.0], [2050.0, 3720.0]]
# Rows at each map edge whose deepest bed is measured.
EDGE_ROWS = 5
# Bank smoothing and grid sampling leave the bed within a few units of its graded depth.
BED_TOLERANCE_WORLD = 10.0


def _raised_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    # its River is a dry canyon, which keeps carve_depth under the graded ground. A wet River
    # sets its bed from the water table instead (tools_water.plan_river_water) and refuses a 100 carve.
    document.set_field("map.planet_name", None, "Tatooine")
    document.heights[:] = np.int16(round(BASE_HEIGHT_WORLD / document.height_scale))
    return AgentContext(document, None, headless.provider_for(document, None))


def test_cliff_refuses_carve_depth_and_names_the_canyon_recipes() -> None:
    context: AgentContext = _raised_context()
    before: np.ndarray = context.document.heights.copy()
    with pytest.raises(AgentToolError, match="takes no carve_depth.*River.*Path carve"):
        run_tool(context, "carve_path", {"recipe": "Cliff", "points": ROUND_32_CANYON_POINTS_WORLD, "width": CLIFF_WIDTH_WORLD,
                                         "carve_depth": CARVE_DEPTH_WORLD, "texture_slot": 0})
    np.testing.assert_array_equal(context.document.heights, before)


def test_river_on_raised_ground_keeps_its_depth_at_the_far_edge() -> None:
    context: AgentContext = _raised_context()
    document: MapDocument = context.document
    side_world: float = (document.heights.shape[0] - 1) * shaping.CELL
    assert side_world == ROUND_32_CANYON_POINTS_WORLD[-1][1]
    run_tool(context, "carve_path", {"recipe": "River", "points": ROUND_32_RIVER_POINTS_WORLD, "texture_slot": 0,
                                     "width": RIVER_WIDTH_WORLD, "carve_depth": CARVE_DEPTH_WORLD})
    heights_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    graded_bed_world: float = BASE_HEIGHT_WORLD - CARVE_DEPTH_WORLD
    for edge_rows in (heights_world[:EDGE_ROWS], heights_world[-EDGE_ROWS:]):
        assert float(edge_rows.min()) == pytest.approx(graded_bed_world, abs=BED_TOLERANCE_WORLD)
