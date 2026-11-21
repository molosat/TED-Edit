"""Terrain review regressions exercise agent edits and refusals without user settings."""
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tededit import shaping, slope_rule
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import census, tools_reference, tools_terrain
from tededit.agent.background import BackgroundSession
from tededit.agent.tools_write import MAX_RAW_HEIGHT_WRITE_MAP_AREA_RATIO
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from tededit.sidecar import ProtectRegion
from editing_helpers import retype_provider
from script_helpers import script_map
from test_agent_registry import land_context as land_context
from test_agent_paint import paint_context as paint_context

DELTA_WORLD = 10.0
PIVOT_WORLD = 20.0
RELIEF_FACTOR = 0.5
HEIGHT_COUNTS = 100
FALLOFF_WORLD = 40.0
POLYGON_WORLD: list[list[float]] = [[40., 40.], [120., 40.], [120., 120.], [40., 120.]]
STEEP_DEGREES = 50.0
PROTECTED_POLYGON_WORLD = ((70., 70.), (90., 70.), (90., 90.), (70., 90.))
WRITE_SIDE_VERTICES = 100
REFUSED_WRITE_ROWS = 3


@pytest.mark.parametrize("polygon", [None, POLYGON_WORLD])
@pytest.mark.parametrize("tool,arguments", [
    ("offset_heights", {"delta": DELTA_WORLD}),
    ("scale_heights", {"factor": RELIEF_FACTOR, "pivot_height": PIVOT_WORLD}),
])
def test_height_transforms_and_single_undo(land_context: AgentContext, polygon: list[list[float]] | None,
                                         tool: str, arguments: dict[str, Any]) -> None:
    document: MapDocument = land_context.document
    document.heights[:] = HEIGHT_COUNTS
    before: np.ndarray = document.heights.copy()
    codes_before: np.ndarray = document.passability.copy()
    request: dict[str, Any] = dict(arguments)
    weight: np.ndarray = np.ones_like(before, dtype=np.float64)
    written: tuple[slice, slice] = (slice(0, before.shape[0]), slice(0, before.shape[1]))
    if polygon is not None:
        request.update(polygon=polygon, falloff=tools_terrain.SCALE_FALLOFF_MIN_WORLD)
        weight[:] = 0
        window: shaping.Window = shaping.plateau_window(shaping.PlateauSpec(
            tuple(map(tuple, polygon)), 0.0, tools_terrain.SCALE_FALLOFF_MIN_WORLD, "both"), before.shape)
        weight[window.rows, window.cols] = window.weight
        written = (window.rows, window.cols)
    session: BackgroundSession = BackgroundSession("height-transform", document, None)
    result: ToolResult = session.call(tool, request)
    old_world: np.ndarray = before.astype(np.float64) * document.height_scale
    target_world: np.ndarray = (old_world + DELTA_WORLD if tool == "offset_heights" else
                               PIVOT_WORLD + (old_world - PIVOT_WORLD) * RELIEF_FACTOR)
    blended: np.ndarray = np.rint(before + weight * (target_world / document.height_scale - before))
    expected: np.ndarray = np.where(weight > 0, blended, before).astype(np.int16)
    np.testing.assert_array_equal(document.heights, expected)
    # A height write also rewrites the slope rule's Clear/Steep codes in the same undo step, and counts them.
    expected_codes: np.ndarray = codes_before.copy()
    expected_codes[written] = slope_rule.reset_region(codes_before, expected, *written)
    np.testing.assert_array_equal(document.passability, expected_codes)
    assert result.data["changed"] == np.count_nonzero(expected != before) + np.count_nonzero(expected_codes != codes_before)
    assert len(document.history.entries()[0]) == 1
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


def test_offset_falloff_and_protection(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    document.heights[:] = 0
    document.set_sidecar(replace(document.sidecar, protect=(
        ProtectRegion("Protected vertex", PROTECTED_POLYGON_WORLD),)), label="Protect vertex")
    run_tool(land_context, "offset_heights", {"polygon": POLYGON_WORLD, "delta": DELTA_WORLD,
                                            "falloff": tools_terrain.SCALE_FALLOFF_MIN_WORLD})
    assert document.heights[4, 4] == 0
    assert document.heights[3, 3] * document.height_scale == pytest.approx(DELTA_WORLD, abs=document.height_scale)
    assert 0 < document.heights[3, 1] * document.height_scale < DELTA_WORLD
    assert document.heights[-1, -1] == 0
    assert document.undo()
    assert not document.heights.any()


@pytest.mark.parametrize("arguments", [{"delta": DELTA_WORLD, "falloff": FALLOFF_WORLD},
                                       {"delta": DELTA_WORLD, "falloff": -1.},
                                       {"delta": DELTA_WORLD, "polygon": POLYGON_WORLD},
                                       {"delta": DELTA_WORLD, "polygon": POLYGON_WORLD, "falloff": FALLOFF_WORLD}])
def test_invalid_offset_preserves_history(land_context: AgentContext, arguments: dict[str, Any]) -> None:
    before: bytes = land_context.document.preview_bytes
    with pytest.raises(AgentToolError):
        run_tool(land_context, "offset_heights", arguments)
    assert land_context.document.preview_bytes == before
    assert land_context.document.history.entries() == ((), ())


@pytest.mark.parametrize("tool,arguments", [
    ("offset_heights", {"delta": DELTA_WORLD}),
    ("scale_heights", {"factor": RELIEF_FACTOR, "pivot_height": PIVOT_WORLD}),
])
def test_polygon_relief_without_falloff_names_the_step(land_context: AgentContext, tool: str,
                                                       arguments: dict[str, Any]) -> None:
    with pytest.raises(AgentToolError, match="straight one-cell terrain step"):
        run_tool(land_context, tool, {**arguments, "polygon": POLYGON_WORLD})
    assert land_context.document.history.entries() == ((), ())


@pytest.mark.parametrize("tool,arguments", [
    ("plateau", {"polygon": POLYGON_WORLD, "height": PIVOT_WORLD, "falloff": 0.}),
    ("shape_landform", {"polygon": POLYGON_WORLD, "kind": "mesa", "amplitude": PIVOT_WORLD,
                        "feature_scale": FALLOFF_WORLD, "edge_roughness": 0., "seed": 0}),
    ("carve_path", {"points": [[20., 80.], [180., 80.]], "recipe": "River", "texture_slot": 0}),
    ("erode", {"preset": "thermal", "iterations": 1}),
])
def test_unpainted_blockout_is_quiet(land_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
                                    tool: str, arguments: dict[str, Any]) -> None:
    monkeypatch.setattr(census.slope_rule, "slope_plane", lambda heights: np.full_like(heights, STEEP_DEGREES))
    result: ToolResult = run_tool(land_context, tool, arguments)
    assert not any("steep_non_rock_share" in warning for warning in result.data.get("warnings", []))
    assert census.measure_steep_non_rock_share(land_context.document) == 1.


def test_auto_paint_warns_without_rock_then_clears_with_rock(paint_context: AgentContext,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(census.slope_rule, "slope_plane", lambda heights: np.full_like(heights, STEEP_DEGREES))
    result: ToolResult = run_tool(paint_context, "auto_paint", {"rules": [{"texture": "sand"}]})
    assert "steep_non_rock_share" in result.warning
    assert result.data["steep_non_rock_share"] == 1.
    result = run_tool(paint_context, "auto_paint", {"rules": [{"texture": "rock"}]})
    assert result.data["steep_non_rock_share"] == 0.
    assert not result.warning or "steep_non_rock_share" not in result.warning


@pytest.mark.parametrize("repair,reason,allowed", [(False, "", False), (True, "", False),
    (True, "  ", False), (False, "Repair", False), (True, "Repair damaged samples", True)])
def test_raw_height_guard_and_reason(repair: bool, reason: str, allowed: bool) -> None:
    document: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    document.heights = np.zeros((WRITE_SIDE_VERTICES, WRITE_SIDE_VERTICES), dtype=np.int16)
    # Every plane matches the height grid on a real map; the river-bed guard reads heights and passability together.
    document.passability = np.zeros(document.heights.shape, dtype=document.passability.dtype)
    context: AgentContext = AgentContext(document, None, TemplateProvider(document))
    request: dict[str, Any] = {"plane": "heights", "rows": [0, REFUSED_WRITE_ROWS],
        "cols": [0, WRITE_SIDE_VERTICES], "values": [], "repair": repair, "reason": reason}
    # Empty values establish that refusal happens before conversion, with no edit.
    with pytest.raises(AgentToolError, match="values have shape" if allowed else "repair=true"):
        run_tool(context, "write_plane", request)
    assert document.history.entries() == ((), ())


def test_raw_height_boundary_and_logged_override(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    count: int = max(1, int(document.heights.size * MAX_RAW_HEIGHT_WRITE_MAP_AREA_RATIO))
    run_tool(land_context, "write_plane", {"plane": "heights", "rows": [0, 1], "cols": [0, count],
        "values": [[HEIGHT_COUNTS] * count]})
    result: ToolResult = run_tool(land_context, "write_plane", {"plane": "heights", "rows": [0, document.height],
        "cols": [0, document.width], "values": np.full_like(document.heights, HEIGHT_COUNTS).tolist(),
        "repair": True, "reason": "Repair damaged samples"})
    assert "repair reason: Repair damaged samples" in result.summary


def test_empty_regularity_summary_limits_claims(land_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools_reference.regularity, "find_regular_shapes",
                        lambda *_, **__: {"findings": [], "metrics": {}, "symmetry": None})
    result: ToolResult = run_tool(land_context, "find_regular_shapes", {})
    assert "No findings of the kinds checked" in result.summary
    for kind in ("straight edges", "arcs", "blobs", "bands", "rows", "plane mirror"):
        assert kind in result.summary


@pytest.mark.parametrize("tool,arguments", [
    ("offset_heights", {"delta": DELTA_WORLD}),
    ("scale_heights", {"factor": RELIEF_FACTOR, "pivot_height": PIVOT_WORLD}),
])
def test_transforms_reseat_ground_objects(tmp_path: Path, tool: str, arguments: dict[str, Any]) -> None:
    document: MapDocument = script_map(tmp_path)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    before: bytes = document.preview_bytes
    offsets: dict[int, float] = document.ground_offsets()
    run_tool(context, tool, arguments)
    assert document.ground_offsets() == pytest.approx(offsets)
    assert document.undo()
    assert document.preview_bytes == before


@pytest.mark.parametrize("plane", ["layers", "passability"])
def test_non_height_planes_allow_bulk_writes(land_context: AgentContext, plane: str) -> None:
    document: MapDocument = land_context.document
    values: np.ndarray = np.ones_like(getattr(document, plane))
    result: ToolResult = run_tool(land_context, "write_plane", {"plane": plane,
        "rows": [0, document.height], "cols": [0, document.width], "values": values.tolist()})
    np.testing.assert_array_equal(getattr(document, plane), values)
    assert "repair reason" not in result.summary
