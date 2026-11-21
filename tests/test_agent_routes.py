"""Test agent road topology, land bottlenecks and space arrival estimates without user state."""
from __future__ import annotations

from types import SimpleNamespace
from typing import cast
import json

import numpy as np
import pytest

from gameplay_helpers import record, space_gameplay_map, space_provider_for, gameplay_map, provider_for
from tededit import paths, shaping
from tededit.agent import AgentContext, AgentToolError, TOOLS, ToolResult, run_tool
from tededit.agent import regularity
from tededit.agent.tools_chokes import measure_lane_choke, measure_space_arrival
from tededit.agent.tools_paint import _passability_honesty_warnings
from tededit.document import MapDocument
from test_agent_paint import paint_context as paint_context

SIDE_VERTICES = 101
CELL_WORLD_UNITS = 20.0
RING_LOW_CELL = 15
RING_HIGH_CELL = 85
LANE_NARROW_WIDTH_WORLD_UNITS = 80.0
FIELD_CROSSING_LENGTH_WORLD_UNITS = 400.0
IMPASSABLE_CODE = 0x100
GRID_BLOCK_SIDE_CELLS = 10
SPACE_TEST_SPEED_WORLD_UNITS_PER_SECOND = 100.0


def make_ring() -> np.ndarray:
    road: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    road[RING_LOW_CELL:RING_HIGH_CELL + 1, RING_LOW_CELL] = True
    road[RING_LOW_CELL:RING_HIGH_CELL + 1, RING_HIGH_CELL] = True
    road[RING_LOW_CELL, RING_LOW_CELL:RING_HIGH_CELL + 1] = True
    road[RING_HIGH_CELL, RING_LOW_CELL:RING_HIGH_CELL + 1] = True
    return road


@pytest.mark.parametrize("has_gap", (False, True))
def test_graph_ring_with_junctions_and_open_negative(has_gap: bool) -> None:
    road: np.ndarray = make_ring()
    road[RING_HIGH_CELL, RING_HIGH_CELL:] = True
    road[RING_LOW_CELL:RING_HIGH_CELL + 1, SIDE_VERTICES // 2] = True
    if has_gap:
        road[RING_LOW_CELL:RING_HIGH_CELL + 1, RING_LOW_CELL] = False
        road[RING_LOW_CELL:RING_HIGH_CELL + 1, RING_HIGH_CELL] = False
    findings: list[regularity.Finding] = regularity.find_closed_routes(road, np.array([CELL_WORLD_UNITS] * 2))
    assert bool(findings) is not has_gap
    if findings:
        assert max(item["size"]["area_map_ratio"] for item in findings) > regularity.MIN_CLOSED_ROUTE_AREA_MAP_RATIO
        assert all(item["kind"] == "closed_route" for item in findings)


def test_thick_irregular_ring_is_detected() -> None:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    angle: np.ndarray = np.arctan2(rows - 50, columns - 50)
    radius: np.ndarray = np.hypot(rows - 50, columns - 50)
    road: np.ndarray = np.abs(radius - (30 + 5 * np.sin(5 * angle))) <= 3
    findings: list[regularity.Finding] = regularity.find_closed_routes(road, np.array([CELL_WORLD_UNITS] * 2))
    assert len(findings) == 1


def test_outer_cycle_survives_small_cross_linked_blocks() -> None:
    road: np.ndarray = make_ring()
    road[RING_LOW_CELL:RING_HIGH_CELL + 1:GRID_BLOCK_SIDE_CELLS, RING_LOW_CELL:RING_HIGH_CELL + 1] = True
    road[RING_LOW_CELL:RING_HIGH_CELL + 1, RING_LOW_CELL:RING_HIGH_CELL + 1:GRID_BLOCK_SIDE_CELLS] = True
    findings: list[regularity.Finding] = regularity.find_closed_routes(road, np.array([CELL_WORLD_UNITS] * 2))
    assert len(findings) == 1
    assert findings[0]["size"]["area_map_ratio"] > regularity.MIN_CLOSED_ROUTE_AREA_MAP_RATIO


def test_small_cycle_does_not_flag() -> None:
    road: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    road[20:25, 20:25] = True
    road[21:24, 21:24] = False
    assert regularity.find_closed_routes(road, np.array([CELL_WORLD_UNITS] * 2)) == []


@pytest.mark.parametrize(("corner_cells", "is_flagged"), (
    (((RING_LOW_CELL, RING_LOW_CELL), (RING_HIGH_CELL, RING_HIGH_CELL)), False),
    (((RING_LOW_CELL, RING_LOW_CELL),), True),
))
def test_loop_through_two_team_bases_is_a_lane_pair_not_a_ring(
    corner_cells: tuple[tuple[int, int], ...], is_flagged: bool,
) -> None:
    bases: np.ndarray = np.array(corner_cells, dtype=float) * CELL_WORLD_UNITS
    findings: list[regularity.Finding] = regularity.find_closed_routes(
        make_ring(), np.array([CELL_WORLD_UNITS] * 2), team_base_positions=bases)
    assert bool(findings) is is_flagged


def test_only_cycles_wholly_inside_a_district_are_exempt() -> None:
    road: np.ndarray = make_ring()
    exempt: np.ndarray = np.ones_like(road)
    assert not regularity.find_closed_routes(road, np.array([CELL_WORLD_UNITS] * 2), exempt_mask=exempt)
    exempt[RING_LOW_CELL, RING_LOW_CELL] = False
    assert regularity.find_closed_routes(road, np.array([CELL_WORLD_UNITS] * 2), exempt_mask=exempt)


def test_district_step_records_undoable_sidecar_area(paint_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace
    from tededit.agent.tools_write import write_plane
    from tededit.sidecar import Sidecar

    # Stands in for build_district: one layer edit, then the same area record the real tool makes.
    def build_synthetic_district(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        result: ToolResult = write_plane(context, {"plane": "layers", "rows": [5, 6], "cols": [5, 6],
            "values": [[0 if context.document.layers[5, 5] else 1]]})
        regularity.record_district_route_area(context.document, cast(list[list[float]], arguments["area"]))
        return result

    monkeypatch.setitem(TOOLS, "build_district", replace(TOOLS["build_district"], run=build_synthetic_district))
    polygon: list[list[float]] = [[40., 40.], [180., 40.], [180., 180.], [40., 180.]]
    run_tool(paint_context, "build_district", {"area": polygon})
    serialized: str = dict(paint_context.document.sidecar.extra)[regularity.DISTRICT_ROUTE_AREAS_KEY]
    assert json.loads(serialized) == [polygon]
    restored: MapDocument = cast(MapDocument, SimpleNamespace(heights=paint_context.document.heights,
        sidecar=Sidecar(extra=((regularity.DISTRICT_ROUTE_AREAS_KEY, serialized),))))
    assert regularity._district_geometry_mask(restored)[5, 5]
    assert not regularity._district_geometry_mask(restored)[0, 0]
    assert paint_context.document.undo()
    assert regularity.DISTRICT_ROUTE_AREAS_KEY not in dict(paint_context.document.sidecar.extra)


def test_stored_road_segments_join_into_ring_without_texture() -> None:
    points: list[tuple[float, float]] = [(300., 300.), (1700., 300.), (1700., 1700.), (300., 1700.)]
    # A real Recipe: the stored-path findings read every recipe field (track, carve), as saved paths always carry them.
    stored_paths: tuple[SimpleNamespace, ...] = tuple(
        SimpleNamespace(points=(start, end), recipe=paths.Recipe(texture=True))
        for start, end in zip(points, [*points[1:], points[0]]))
    document: MapDocument = cast(MapDocument, SimpleNamespace(kind="land", heights=np.zeros((SIDE_VERTICES, SIDE_VERTICES)),
        height_scale=1.0, layers=np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=np.uint8),
        objects=(), sidecar=SimpleNamespace(paths=stored_paths), playable_bounds=lambda: None))
    findings: list[regularity.Finding] = regularity.find_regular_shapes(document)["findings"]
    assert len([item for item in findings if item["kind"] == "closed_route" and item["layer"] == "stored_paths"]) == 1


def test_lane_narrowest_section_and_open_negative() -> None:
    mask: np.ndarray = np.ones((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    mask[:48, 45:56] = False
    mask[52:, 45:56] = False
    path: np.ndarray = np.column_stack((np.arange(10, 91) * CELL_WORLD_UNITS, np.full(81, 1000.)))
    section = measure_lane_choke(mask, path)
    assert section is not None
    assert section["width_world_units"] == LANE_NARROW_WIDTH_WORLD_UNITS
    assert 900 <= section["position_world_units"][0] <= 1100
    open_section = measure_lane_choke(np.ones_like(mask), path)
    assert open_section is not None
    assert open_section["width_world_units"] > section["width_world_units"]


@pytest.mark.parametrize("row", (49, 50))
@pytest.mark.parametrize("width_cells", (1, 3))
def test_choke_width_is_independent_of_grid_parity(row: int, width_cells: int) -> None:
    mask: np.ndarray = np.zeros((SIDE_VERTICES, SIDE_VERTICES), dtype=bool)
    mask[row - width_cells // 2:row + width_cells // 2 + 1, :] = True
    path: np.ndarray = np.column_stack((np.arange(10, 91) * CELL_WORLD_UNITS, np.full(81, row * CELL_WORLD_UNITS)))
    section = measure_lane_choke(mask, path)
    assert section is not None
    assert section["width_world_units"] == width_cells * CELL_WORLD_UNITS


def test_choke_tool_reports_both_classes_nearby_objective_and_cover() -> None:
    codes: np.ndarray = np.ones((SIDE_VERTICES, SIDE_VERTICES), dtype=np.uint32)
    codes[:48, 45:56] = IMPASSABLE_CODE
    codes[52:, 45:56] = IMPASSABLE_CODE
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (200., 1000., 0.)),
        record(2, "Team_01_Base_Position_Marker", (1800., 1000., 0.)),
        record(3, "Skirmish_Build_Pad", (1000., 1100., 0.), pad=True),
        record(4, "Rock", (1000., 1060., 0.)),
    ], size=SIDE_VERTICES, codes=codes)
    document.object_cells = lambda objectid: frozenset(((50, 53),)) if objectid == 4 else frozenset()
    context: AgentContext = AgentContext(document, None, provider_for(document, names=("Rock",)))
    result = run_tool(context, "choke_report", {})
    lanes = result.data["lanes"]
    assert len(lanes) == 2
    assert all(lane["reachable"] and lane["objective_nearby"] for lane in lanes)
    assert all(lane["cover_object_count"] == 1 for lane in lanes)
    assert not TOOLS["choke_report"].mutates


def test_choke_tool_refuses_unreadable_land_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit import balance
    from tededit.agent.tools_chokes import choke_report

    monkeypatch.setattr(balance, "prepare", lambda *arguments: SimpleNamespace(passability=None, block_count=None))
    context: AgentContext = cast(AgentContext, SimpleNamespace(document=SimpleNamespace(kind="land"), provider=None, check_cancelled=None))
    with pytest.raises(AgentToolError, match="no readable passability"):
        choke_report(context, {})


def test_passability_tool_warns_on_flat_empty_paint(paint_context: AgentContext) -> None:
    paint_context.document.heights[:] = 0
    result = run_tool(paint_context, "paint_passability", {"code": IMPASSABLE_CODE,
        "polygon": [[40., 40.], [180., 40.], [180., 180.], [40., 180.]]})
    assert "player sees no reason" in str(result.data["warnings"])
    assert "steeper walls or water" in str(result.warning)


@pytest.mark.parametrize("reason", ("passable", "steep", "blocking_prop", "empty"))
def test_honesty_warning_has_physical_exceptions(reason: str) -> None:
    heights: np.ndarray = np.zeros((11, 11))
    if reason == "steep":
        heights[:, 5:] = 1000.0
    weight: np.ndarray = np.ones_like(heights)
    if reason == "empty":
        weight[:] = 0
    document: MapDocument = cast(MapDocument, SimpleNamespace(heights=heights, height_scale=1.0,
        objects=(SimpleNamespace(objectid=1),) if reason == "blocking_prop" else (),
        object_cells=lambda objectid: ((5, 5),)))
    window: shaping.Window = shaping.Window(slice(0, 11), slice(0, 11), weight, np.zeros_like(weight))
    assert not _passability_honesty_warnings(document, window, 1 if reason == "passable" else IMPASSABLE_CODE)


def test_space_density_penalty_counts_crossings_and_overlaps() -> None:
    start: np.ndarray = np.array([0., 0.])
    end: np.ndarray = np.array([1000., 0.])
    empty_cost, empty_penalty = measure_space_arrival(start, end, np.empty((0, 2)))
    cost, penalty = measure_space_arrival(start, end, np.array([[500., 0.], [500., 0.], [500., 1000.]]))
    assert empty_cost == 1000.
    assert empty_penalty == 0.
    assert penalty == FIELD_CROSSING_LENGTH_WORLD_UNITS * 2
    assert cost == empty_cost + penalty


def test_space_balance_produces_symmetric_mining_arrivals() -> None:
    document: MapDocument = space_gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (0., 0., 0.)),
        record(2, "Team_01_Base_Position_Marker", (1000., 0., 0.)),
        record(3, "Mineral_Extractor_Pad", (500., 0., 0.), pad=True),
    ])
    context: AgentContext = AgentContext(document, None, space_provider_for(document))
    result = run_tool(context, "balance_report", {})
    report = result.data["report"]
    assert report["mode"] == "space"
    assert len(report["lanes"]) == 2
    assert report["nearest_objective_spread_ratio"] == 0.
    assert all(lane["arrival_cost_world_units"] == 500. for lane in report["lanes"])
    assert not report["warnings"]


def test_space_balance_uses_xml_fields_and_flags_unequal_arrivals() -> None:
    document: MapDocument = space_gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (0., 0., 0.)),
        record(2, "Team_01_Base_Position_Marker", (1000., 0., 0.)),
        record(3, "Mineral_Extractor_Pad", (500., 0., 0.), pad=True),
        record(4, "Asteroid Field Small", (250., 0., 0.)),
    ])
    context: AgentContext = AgentContext(document, None, space_provider_for(document))
    result = run_tool(context, "balance_report", {"speed": SPACE_TEST_SPEED_WORLD_UNITS_PER_SECOND})
    report = result.data["report"]
    assert report["field_object_count"] == 1
    by_team = {lane["team"]: lane for lane in report["lanes"]}
    assert by_team[0]["hazard_penalty_world_units"] == FIELD_CROSSING_LENGTH_WORLD_UNITS
    assert by_team[1]["hazard_penalty_world_units"] == 0.
    assert by_team[0]["arrival_seconds"] == by_team[0]["arrival_cost_world_units"] / SPACE_TEST_SPEED_WORLD_UNITS_PER_SECOND
    assert report["warnings"]
