"""a channel is judged once, on its stored course clipped to the map, when it is cut and when
find_regular_shapes reviews it; a River's declared width is its width in water; its crossings' lips stand at the low
bank. Synthetic maps only; no game data."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_agent_crossings_r52 import TEST_BRIDGE
from test_agent_water import (RIVER_WIDTH_WORLD, carve_wet_river, make_context, raise_flat_floor,  # noqa: F401
                              shipped_rows)
from test_canyon_generator import SEED, main_points
from test_canyon_generator import make_context as make_canyon_context

from tededit import paths, shaping
from tededit.agent.authoring import water_profile
from tededit.agent import AgentContext, AgentToolError, census, regularity, run_tool, tools_terrain, tools_water
from tededit.agent.results import ToolResult
from tededit.document import MapDocument

HALF_RATIO = 0.5
# A straight River slanted this far across the map, so both ends meet the map edge at a slant and run past it.
SLANT_WORLD = 400.0
# The course numbers carve_path returns must equal find_regular_shapes' up to float noise.
COURSE_TOLERANCE = 1e-9
# The wet width band: a review accepts 150-190 for a declared 150; the wet share is read on 20-unit cells,
# so a cell's width either side reads a little under.
MIN_WET_WIDTH_RATIO = 0.9
MAX_WET_WIDTH_RATIO = 1.25
# A carve_depth leaving the water this far under the table's floor gap reads as a ribbon over mud.
SHALLOW_CARVE_DEPTH_WORLD = 7.0
# A heap this high and wide stands on the north bank at the crossing; its flank is what the lips used to climb.
HEAP_RISE_WORLD = 80.0
HEAP_RADIUS_WORLD = 400.0
HEAP_OFFSET_WORLD = 350.0
# A crossing this far along the river from the heap's centre has its pads on open ground.
OPEN_CROSSING_OFFSET_WORLD = 800.0
# crossing abutments stand at most 10 over the water table.
MAX_ABUTMENT_OVER_TABLE_WORLD = 10.0
# A course swinging this far aside of its chord passes the natural floors.
CANYON_BEND_WORLD = 500.0


def slanted_river_points(document: MapDocument) -> list[list[float]]:
    side_world: float = (document.width - 1) * shaping.CELL
    middle_world: float = side_world * HALF_RATIO
    return [[0.0, middle_world - SLANT_WORLD], [side_world, middle_world + SLANT_WORLD]]


def test_clipped_course_drops_the_overrun() -> None:
    """the stored course ran 250 past each map edge, so its chord read 6,715 on a 6,200 map."""
    shape: tuple[int, int] = (101, 101)
    side_world: float = (shape[0] - 1) * shaping.CELL
    on_map: np.ndarray = np.array(((0.0, 0.0), (side_world * HALF_RATIO, CANYON_BEND_WORLD), (side_world, 0.0)))
    overrun: np.ndarray = np.vstack(((0.0, -CANYON_BEND_WORLD), on_map, (side_world, -CANYON_BEND_WORLD)))
    clipped: water_profile.ChannelCourse = regularity.measure_stored_channel_course(overrun, shape)
    assert clipped == water_profile.measure_channel_course(on_map)


def test_river_warning_matches_find_regular_shapes(shipped_rows: list[census.CensusRow]) -> None:
    """carve_path judged the drawn points and find_regular_shapes the stored course past the map edge, so
    a River passed when carved and failed after paint. Both now read the same numbers."""
    context: AgentContext = make_context("Endor")
    raise_flat_floor(context.document)
    result: ToolResult = carve_wet_river(context, points=slanted_river_points(context.document))
    assert any("ruler straight" in warning for warning in result.data["warnings"]), result.data
    findings: list[regularity.Finding] = [
        finding for finding in regularity.find_regular_shapes(context.document)["findings"]
        if finding["kind"] == "straight_channel"]
    assert len(findings) == 1
    for name, value in result.data["course"].items():
        assert findings[0]["size"][name] == pytest.approx(value, abs=COURSE_TOLERANCE), name


def test_river_wet_width_is_declared_width(shipped_rows: list[census.CensusRow]) -> None:
    """a default River declared 150 stood 327 wide in water, most of each bank drowned."""
    context: AgentContext = make_context("Endor")
    raise_flat_floor(context.document)
    result: ToolResult = carve_wet_river(context)
    river: paths.StoredPath = context.document.sidecar.paths[-1]
    wet_width_world: float = tools_water.measure_river_wet_width_world(context.document, river)
    assert MIN_WET_WIDTH_RATIO * RIVER_WIDTH_WORLD <= wet_width_world <= MAX_WET_WIDTH_RATIO * RIVER_WIDTH_WORLD
    assert result.data["wet_width_world_units"] == round(wet_width_world)
    assert result.data["bed_width_world_units"] < RIVER_WIDTH_WORLD


def test_shallow_river_warns_without_carve_depth_advice(shipped_rows: list[census.CensusRow]) -> None:
    """the wet width warning told the agent to carve shallower, and 3 units of water over mud followed."""
    context: AgentContext = make_context("Endor")
    raise_flat_floor(context.document)
    result: ToolResult = carve_wet_river(context, carve_depth=SHALLOW_CARVE_DEPTH_WORLD)
    warnings: list[str] = result.data["warnings"]
    assert any("flat ribbon" in warning for warning in warnings), warnings
    assert not any("carve_depth nearer" in warning for warning in warnings)


def raise_heap_beside_crossing(document: MapDocument, crossing_world: np.ndarray) -> np.ndarray:
    """A HEAP_RISE_WORLD dome on the north bank beside crossing_world; returns its footprint."""
    rows_world: np.ndarray
    cols_world: np.ndarray
    rows_world, cols_world = np.indices(document.heights.shape) * shaping.CELL
    distance_world: np.ndarray = np.hypot(cols_world - crossing_world[0],
                                          rows_world - crossing_world[1] - HEAP_OFFSET_WORLD)
    rise_world: np.ndarray = HEAP_RISE_WORLD * np.clip(1.0 - distance_world / HEAP_RADIUS_WORLD, 0.0, 1.0)
    document.heights[:] += np.rint(rise_world / document.height_scale).astype(document.heights.dtype)
    return rise_world > 0


def prepare_heap_map(context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    """Flat floor with a heap on the north bank at the map's centre, read as the map's heaps, and the test bridge."""
    raise_flat_floor(context.document)
    side_world: float = (context.document.width - 1) * shaping.CELL
    heap: np.ndarray = raise_heap_beside_crossing(context.document, np.array((side_world * HALF_RATIO,) * 2))
    monkeypatch.setattr(tools_terrain, "find_widest_accepted_bridge", lambda _context: TEST_BRIDGE)
    monkeypatch.setattr(tools_terrain, "_find_playable_heaps", lambda _document: heap)


def test_crossing_on_heap_names_the_nearest_open_banks(shipped_rows: list[census.CensusRow],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """crossings through heaps raised their lips toward the heap, 54 and 76 high, with 507-unit
    approaches. A crossing whose pads would stand on heap ground is refused with the nearest open banks."""
    context: AgentContext = make_context("Endor")
    prepare_heap_map(context, monkeypatch)
    before: np.ndarray = context.document.heights.copy()
    side_world: float = (context.document.width - 1) * shaping.CELL
    with pytest.raises(AgentToolError, match="heap ground") as refusal:
        carve_wet_river(context, crossing_points=[[side_world * HALF_RATIO] * 2])
    assert "nearest open banks" in str(refusal.value)
    assert np.array_equal(context.document.heights, before)


def test_crossing_lips_sit_at_low_bank(shipped_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch) -> None:
    """Off the heap the crossing's lips stand at the river's low bank, so the deck sits just over the water."""
    context: AgentContext = make_context("Endor")
    prepare_heap_map(context, monkeypatch)
    side_world: float = (context.document.width - 1) * shaping.CELL
    open_crossing_world: list[float] = [side_world * HALF_RATIO + OPEN_CROSSING_OFFSET_WORLD, side_world * HALF_RATIO]
    result: ToolResult = carve_wet_river(context, crossing_points=[open_crossing_world])
    crossing: dict[str, Any] = result.data["crossings"][0]
    table_world: float = result.data["water_table_world"]
    assert crossing["abutment_height_world"] <= table_world + MAX_ABUTMENT_OVER_TABLE_WORLD, crossing


def test_canyon_refuses_course_under_natural_floors(tmp_path: Path) -> None:
    """generate_canyon ran four times on one near-straight polyline, which find_regular_shapes then
    flagged (sinuosity 1.06, excursion 0.050); 32 steps were undone. The cut course is now judged before anything
    changes."""
    context: AgentContext = make_canyon_context(tmp_path)
    before: np.ndarray = context.document.heights.copy()
    with pytest.raises(AgentToolError, match="ruler straight"):
        run_tool(context, "generate_canyon",
                 {"landform_class": "stepped_canyon", "points": main_points().tolist(), "seed": SEED})
    assert np.array_equal(context.document.heights, before)
