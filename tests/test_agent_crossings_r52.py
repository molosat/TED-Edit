"""a River narrows its banks at crossing_points for the widest accepted bridge, place_bridge sends a
wet river to crossing_points rather than a Ford, the forest gate releases a marker's own footprint, and place_marker
places a spawn on land. Synthetic maps only; no game data."""
from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from test_agent_bridge import (ARGUMENTS, START_WORLD, WIDE_CHANNEL_MIDDLE_WORLD, FakeModelData, bridge_context,
                               model_data, widen_channel)  # noqa: F401
from test_agent_gameplay import MARKER_POSITION_WORLD, marker_context  # noqa: F401
from test_agent_terrain_r46 import make_context, side_world

from tededit import balance, gameplay, paths
from tededit.agent import AgentContext, AgentToolError, ToolResult, reference, run_tool, tools_forest, tools_terrain
from tededit.document import MapDocument

HALF_RATIO = 0.5
RIVER_WIDTH_WORLD = 140.0
# A dry canyon carved this deep keeps walls steep enough for place_bridge to read lips on both banks.
CANYON_DEPTH_WORLD = 100.0
# Course ends this far in from the map edges, and the middle point this far aside, so the course is bent.
COURSE_EDGE_MARGIN_WORLD = 300.0
COURSE_BEND_WORLD = 200.0
# The test bridge reaches 200 lip to lip (a 120 deck plus two 40 pads), under the canyon's ~210 lips.
TEST_BRIDGE: tools_terrain.BridgeMeasurement = tools_terrain.BridgeMeasurement("PROP_TEST_BRIDGE", None, 100.0, 60.0,
                                                                               120.0)
# Far enough from the crossing along the river that the fade has ended.
FAR_FROM_CROSSING_WORLD = (tools_terrain.CROSSING_NARROW_HOLD_WORLD + tools_terrain.CROSSING_NARROW_FADE_WORLD) * 2
# A point this far from the course lies outside a 140-wide River's reach.
OFF_COURSE_WORLD = 600.0
# The bridge fixture's channel floor is -50 and its banks 100: a table between them makes it a wet river.
WET_CHANNEL_TABLE_WORLD = -20.0
# A pad footprint covering every vertex within the attach radius of its marker, standing on open ground.
FOREST_MAP_PATCHES = "2x2"
PAD_ID = 7
HOME_ID = 1
HOME_POSITION_WORLD: tuple[float, float] = (200.0, 200.0)
PAD_POSITION_WORLD: tuple[float, float] = (800.0, 800.0)
PAD_FOOTPRINT_HALF_CELLS = 5
CLOSED_CODE = paths.IMPASSABLE


def carve_bent_canyon(context: AgentContext, extra: dict[str, Any]) -> ToolResult:
    side: float = side_world(context.document)
    points: list[list[float]] = [[COURSE_EDGE_MARGIN_WORLD, side * HALF_RATIO],
                                 [side * HALF_RATIO, side * HALF_RATIO + COURSE_BEND_WORLD],
                                 [side - COURSE_EDGE_MARGIN_WORLD, side * HALF_RATIO]]
    return run_tool(context, "carve_path", {"recipe": "River", "points": points, "texture_slot": 0, "meander": 0,
                                            "width": RIVER_WIDTH_WORLD, "carve_depth": CANYON_DEPTH_WORLD, **extra})


def measure_lip_span_world(document: MapDocument, crossing: dict[str, Any]) -> float:
    start: np.ndarray = np.asarray(crossing["start"], dtype=np.float64)
    end: np.ndarray = np.asarray(crossing["end"], dtype=np.float64)
    direction: np.ndarray = (end - start) / float(np.linalg.norm(end - start))
    ground_world: np.ndarray = document.heights.astype(np.float64) * document.height_scale
    deck_span_world: float = cast(float, TEST_BRIDGE.deck_span_world_units)
    return sum(tools_terrain.measure_channel_lip_distances_world(
        ground_world, (start + end) * HALF_RATIO, direction, cast(float, TEST_BRIDGE.deck_width_world_units),
        tools_terrain.measure_lip_search_world(deck_span_world)))


def test_river_narrows_at_crossing_points(monkeypatch: pytest.MonkeyPatch) -> None:
    """the River's banks stood 416-491 apart where lanes had to cross, against the only walkable deck's
    349 reach. A crossing point narrows the lips there to the bridge's reach and nowhere else."""
    monkeypatch.setattr(tools_terrain, "find_widest_accepted_bridge", lambda _context: TEST_BRIDGE)
    reach_world: float = tools_terrain.measure_bridge_reach_world(cast(float, TEST_BRIDGE.deck_span_world_units))
    context: AgentContext = make_context("Tatooine")
    plain: ToolResult = carve_bent_canyon(context, {})
    assert set(plain.data["lip_width_world_units"]) == {"p10", "p50", "p90"}
    assert plain.data["lip_width_world_units"]["p50"] > reach_world
    assert context.document.undo()
    side: float = side_world(context.document)
    crossing_point: list[float] = [side * HALF_RATIO, side * HALF_RATIO + COURSE_BEND_WORLD]
    narrowed: ToolResult = carve_bent_canyon(context, {"crossing_points": [crossing_point]})
    crossing: dict[str, Any] = narrowed.data["crossings"][0]
    assert crossing["bridge"] == TEST_BRIDGE.type
    assert crossing["lip_width_world_units"] <= reach_world
    assert measure_lip_span_world(context.document, crossing) <= reach_world
    far: dict[str, Any] = {**crossing, "start": [crossing["start"][0] + FAR_FROM_CROSSING_WORLD, crossing["start"][1]],
                           "end": [crossing["end"][0] + FAR_FROM_CROSSING_WORLD, crossing["end"][1]]}
    assert measure_lip_span_world(context.document, far) > reach_world


def test_crossing_points_refuse_a_point_off_the_course(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_terrain, "find_widest_accepted_bridge", lambda _context: TEST_BRIDGE)
    context: AgentContext = make_context("Tatooine")
    side: float = side_world(context.document)
    before: bytes = context.document.preview_bytes
    with pytest.raises(AgentToolError, match="from the River's course"):
        carve_bent_canyon(context, {"crossing_points": [[side * HALF_RATIO, side * HALF_RATIO + OFF_COURSE_WORLD]]})
    assert context.document.preview_bytes == before


def test_wet_river_refusal_names_crossing_points_not_a_ford(
    bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """place_bridge's refusal suggested a ford, and the Ford across the wet River was refused
    by the river-bed guard. Over water the refusal now points at crossing_points."""
    widen_channel(bridge_context.document)
    monkeypatch.setattr(reference, "read_water_level_world", lambda _document: WET_CHANNEL_TABLE_WORLD)
    with pytest.raises(AgentToolError) as refusal:
        run_tool(bridge_context, "place_bridge", {
            **ARGUMENTS, "start": [WIDE_CHANNEL_MIDDLE_WORLD - 1, START_WORLD[1]],
            "end": [WIDE_CHANNEL_MIDDLE_WORLD + 1, START_WORLD[1]]})
    assert "crossing_points" in str(refusal.value)
    assert "ford" not in str(refusal.value)


def make_forest_gate_context(monkeypatch: pytest.MonkeyPatch, pad_ring_closed: bool) -> AgentContext:
    """An open land map with a Team_00 base and a pad whose own footprint covers its attach radius; with
    pad_ring_closed, the ground round the footprint is closed, so the pad is truly sealed."""
    document: MapDocument = MapDocument.new("land", patches=FOREST_MAP_PATCHES)
    context: AgentContext = AgentContext(document, None, None)
    shape: tuple[int, int] = document.heights.shape
    passability: np.ndarray = np.ones(shape, dtype=np.uint32)
    block_count: np.ndarray = np.zeros(shape, dtype=np.int32)
    pad_col: int = round(PAD_POSITION_WORLD[0] / balance.STEP)
    pad_row: int = round(PAD_POSITION_WORLD[1] / balance.STEP)
    footprint: slice = slice(-PAD_FOOTPRINT_HALF_CELLS, PAD_FOOTPRINT_HALF_CELLS + 1)
    rows: slice = slice(pad_row + footprint.start, pad_row + footprint.stop)
    cols: slice = slice(pad_col + footprint.start, pad_col + footprint.stop)
    if pad_ring_closed:
        passability[rows.start - 1:rows.stop + 1, cols.start - 1:cols.stop + 1] = CLOSED_CODE
        passability[rows, cols] = 1
    block_count[rows, cols] = 1
    own_cells: list[tuple[int, int]] = [(col, row) for row in range(rows.start, rows.stop)
                                        for col in range(cols.start, cols.stop)]
    inputs: balance.BalanceInputs = balance.BalanceInputs(balance.DEFAULT_CLASS, None, passability, block_count,
                                                          {PAD_ID: own_cells}, (), ())
    marker_rows: tuple[gameplay.Row, ...] = (
        gameplay.Row(HOME_ID, gameplay.Kind.START, "Team_00_Base_Position_Marker", 0, None, (*HOME_POSITION_WORLD, 0.0)),
        gameplay.Row(PAD_ID, gameplay.Kind.PAD, "Skirmish_Outpost_Pad", None, None, (*PAD_POSITION_WORLD, 0.0)))
    monkeypatch.setattr(balance, "prepare", lambda *_arguments: inputs)
    monkeypatch.setattr(gameplay, "marker_report", lambda *_arguments: gameplay.MarkerReport(marker_rows, {}, None, 0, ()))
    monkeypatch.setattr(reference, "build_playable_mask", lambda _document: np.ones(shape, dtype=bool))
    return context


def test_forest_gate_releases_own_footprint(monkeypatch: pytest.MonkeyPatch) -> None:
    """outpost pads' 106-cell footprints covered their whole attach radius, so close_forest_ground called
    them unreachable while check_map reached them. A marker's own footprint is now open to its own search."""
    open_context: AgentContext = make_forest_gate_context(monkeypatch, pad_ring_closed=False)
    assert tools_forest.list_unreachable_markers(open_context) == []
    # The approach lanes read the same released footprint, so the pad's clearing has ground to open a lane to.
    pad_cell: tuple[int, int] = (round(PAD_POSITION_WORLD[1] / balance.STEP), round(PAD_POSITION_WORLD[0] / balance.STEP))
    assert tools_forest.build_marker_vehicle_ground(open_context)[pad_cell]
    sealed: AgentContext = make_forest_gate_context(monkeypatch, pad_ring_closed=True)
    assert tools_forest.list_unreachable_markers(sealed) == ["Skirmish_Outpost_Pad"]


def test_place_marker_spawn_on_land(marker_context: AgentContext) -> None:
    """place_marker refused kind spawn on land, so agents placed Team_NN_Spawn_Point_Marker with place_objects."""
    result: ToolResult = run_tool(marker_context, "place_marker", {"kind": "spawn", "player": 0,
                                                                   "position": MARKER_POSITION_WORLD})
    assert result.data["type"] == "TEAM_00_SPAWN_POINT_MARKER"
    assert tuple(marker_context.document.objects[0].position[:2]) == tuple(MARKER_POSITION_WORLD)


def test_place_marker_refuses_spawn_on_closed_ground(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    assert document.passability is not None
    col: int = round(MARKER_POSITION_WORLD[0] / balance.STEP)
    row: int = round(MARKER_POSITION_WORLD[1] / balance.STEP)
    document.passability[row, col] = paths.WATER
    with pytest.raises(AgentToolError, match="cannot cross"):
        run_tool(marker_context, "place_marker", {"kind": "spawn", "position": MARKER_POSITION_WORLD})
    assert document.objects == ()
