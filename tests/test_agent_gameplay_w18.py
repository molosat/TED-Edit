"""W18 playability gaps: base approach count, capture context, buildable area between teams and stored-route slope.
Synthetic maps judge against the shipped fallback ranges; the shipped-map test needs the stock game."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gameplay_helpers import gameplay_map, provider_for, record
from tededit import headless, paths, slope_map
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import AgentContext, ToolResult, playability, run_tool, tools_review
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from test_agent_sites import stock_game as stock_game

SIDE_VERTICES = 101
CELL_WORLD = 20.0
FULL_BOUNDS_WORLD = ((20.0, 20.0), (1980.0, 1980.0))
IMPASSABLE_CODE = 0x100
CENTRE_WORLD = (1000.0, 1000.0)
# An impassable wall ring crossing the approach ring, opened at its east and west points; each opening is wider than
# a sliver (half the shipped narrowest opening, playability.measure_sliver_max_width_world).
WALL_INNER_RADIUS_WORLD = 550.0
WALL_OUTER_RADIUS_WORLD = 650.0
WALL_OPENING_HALF_WIDTH_WORLD = 160.0
WALLED_OPENINGS = 2
# Two bases mirrored about the centre; an impassable block takes most of one base's buildable disc.
LEFT_BASE_WORLD = (500.0, 1000.0)
RIGHT_BASE_WORLD = (1500.0, 1000.0)
BLOCK_COLUMNS = slice(60, 101)
# A ramp steeper than the climb limit under one stored corridor.
# Height counts are about 0.05 world units, so 200 counts per 20-unit cell climbs about 26 degrees.
RAMP_RISE_PER_CELL_HEIGHT_COUNTS = 200
SHIPPED_PLANETS = ("Tatooine", "Endor", "Mandalore")
SHIPPED_SIDE_WORLD = 6200.0


def _grid_world() -> tuple[np.ndarray, np.ndarray]:
    rows, columns = np.indices((SIDE_VERTICES, SIDE_VERTICES))
    return columns * CELL_WORLD, rows * CELL_WORLD


def _walled_base_codes() -> np.ndarray:
    x_world, y_world = _grid_world()
    distance_world: np.ndarray = np.hypot(x_world - CENTRE_WORLD[0], y_world - CENTRE_WORLD[1])
    wall: np.ndarray = (distance_world >= WALL_INNER_RADIUS_WORLD) & (distance_world <= WALL_OUTER_RADIUS_WORLD)
    opening: np.ndarray = np.abs(y_world - CENTRE_WORLD[1]) <= WALL_OPENING_HALF_WIDTH_WORLD
    codes: np.ndarray = np.ones((SIDE_VERTICES, SIDE_VERTICES), dtype=np.uint32)
    codes[wall & ~opening] = IMPASSABLE_CODE
    return codes


def read_gates(result: ToolResult) -> tuple[tools_review.GateResult, ...]:
    return tuple(tools_review.GateResult(**gate) for gate in result.data["gates"])


def _context(document: MapDocument) -> AgentContext:
    return AgentContext(document, None, provider_for(document))


def test_base_approach_count_reported() -> None:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (1000.0, 100.0, 0.0)),
    ], size=SIDE_VERTICES, codes=_walled_base_codes(), bounds=FULL_BOUNDS_WORLD)
    result: ToolResult = run_tool(_context(document), "playability_report", {})
    bases: list[dict[str, object]] = result.data["bases"]
    walled: dict[str, object] = next(base for base in bases if base["team"] == 0)
    assert walled["approach_count"] == WALLED_OPENINGS
    assert walled["approach_ring_open_share"] < playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO
    # No game, so no planet reference: the shipped range judges and the report says so.
    assert result.data["reference_source"] == playability.SHIPPED_FALLBACK_SOURCE
    assert result.data["reference_approach_count_range"] == list(playability.SHIPPED_BASE_APPROACH_COUNT_RANGE)
    gate: tools_review.GateResult = next(gate for gate in read_gates(result)
                                         if gate.metric == "base_approach_count_team_00")
    assert gate.is_passing and gate.value == WALLED_OPENINGS and gate.layer == "gameplay"


def test_open_base_fails_the_approach_gate() -> None:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (1000.0, 100.0, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD)
    result: ToolResult = run_tool(_context(document), "playability_report", {})
    open_base: dict[str, object] = next(base for base in result.data["bases"] if base["team"] == 0)
    assert open_base["approach_ring_open_share"] == 1.0
    assert any("open on all sides" in warning for warning in result.data["warnings"])


def test_buildable_area_spread_warns() -> None:
    codes: np.ndarray = np.ones((SIDE_VERTICES, SIDE_VERTICES), dtype=np.uint32)
    codes[:, BLOCK_COLUMNS] = IMPASSABLE_CODE
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, codes=codes, bounds=FULL_BOUNDS_WORLD)
    result: ToolResult = run_tool(_context(document), "playability_report", {})
    assert result.data["buildable_area_spread_ratio"] > playability.MAX_BUILDABLE_AREA_SPREAD_RATIO
    assert any("buildable area" in warning for warning in result.data["warnings"])
    gate: tools_review.GateResult = next(gate for gate in read_gates(result)
                                         if gate.metric == "buildable_area_spread_ratio")
    assert not gate.is_passing


def test_even_buildable_area_passes() -> None:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD)
    result: ToolResult = run_tool(_context(document), "playability_report", {})
    assert result.data["buildable_area_spread_ratio"] == pytest.approx(0.0, abs=0.01)
    assert not any("buildable area" in warning for warning in result.data["warnings"])


def test_route_slope_above_the_climb_limit_warns() -> None:
    ramp_cells: np.ndarray = np.maximum(0, np.arange(SIDE_VERTICES) - SIDE_VERTICES // 2)
    heights: np.ndarray = np.tile(ramp_cells * RAMP_RISE_PER_CELL_HEIGHT_COUNTS, (SIDE_VERTICES, 1))
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD, heights=heights.astype(np.int16))
    document.sidecar = replace(document.sidecar, paths=(
        paths.StoredPath("climb", ((200.0, 1000.0), (1800.0, 1000.0)), paths.Recipe()),))
    result: ToolResult = run_tool(_context(document), "playability_report", {})
    assert result.data["route_max_slope_degrees"] > slope_map.threshold_degrees()
    assert result.data["climb_limit_degrees"] == pytest.approx(slope_map.threshold_degrees())
    assert any("climb limit" in warning for warning in result.data["warnings"])


def test_map_without_routes_reports_no_route_slope() -> None:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*LEFT_BASE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (*RIGHT_BASE_WORLD, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD)
    result: ToolResult = run_tool(_context(document), "playability_report", {})
    assert result.data["route_max_slope_degrees"] is None
    assert not [gate for gate in read_gates(result) if gate.metric == "route_max_slope_degrees"]


def test_report_gates_reach_the_review_state() -> None:
    document: MapDocument = gameplay_map([
        record(1, "Team_00_Base_Position_Marker", (*CENTRE_WORLD, 0.0)),
        record(2, "Team_01_Base_Position_Marker", (1000.0, 100.0, 0.0)),
    ], size=SIDE_VERTICES, bounds=FULL_BOUNDS_WORLD)
    run_tool(_context(document), "playability_report", {})
    remembered: tuple[tools_review.GateResult, ...] = tools_review.ensure_review_state(document).gates[
        "playability_report"]
    assert any(gate.metric == "base_approach_count_team_00" and not gate.is_passing for gate in remembered)


@pytest.mark.parametrize("planet", SHIPPED_PLANETS)
def test_shipped_map_meets_its_own_reference(stock_game: headless.Game, planet: str) -> None:
    found: tuple[str, MapDocument] | None = open_planet_reference(
        stock_game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
    assert found is not None
    document: MapDocument = found[1]
    headless.attach_game(document, stock_game)
    context: AgentContext = AgentContext(document, stock_game, headless.provider_for(document, stock_game))
    result: ToolResult = run_tool(context, "playability_report", {})
    assert result.data["reference_source"].endswith(found[0])
    failing: list[str] = [gate.metric for gate in read_gates(result) if not gate.is_passing]
    assert not failing, (failing, result.data)
