"""Analytic agent decal/track transactions; fixtures stay inside the test workspace."""
from __future__ import annotations

import math
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent.registry import TOOLS
from tededit.agent.tools_features import register_feature_tools
from tededit.document import MapDocument
from tededit.features import DecalInfo, TrackInfo
from tededit.templates import TemplateProvider
from tededit.terrain import sample_height

DECAL_POSITION_WORLD = (60.0, 80.0, 0.0)
DECAL_SCALE_WORLD = (30.0, 15.0)
DECAL_ANGLE_RADIANS = math.pi / 4
DECAL_RENDER_MODE = 2
TRACK_POINTS_WORLD = [[10.0, 15.0], [30.0, 25.0], [40.0, 50.0]]
TRACK_WIDTH_WORLD = 25.0
TRACK_OPACITY_RATIO = 0.5
MISSING_RECORD_INDEX = 999


@pytest.fixture(autouse=True)
def feature_tools() -> None:
    if "place_decal" not in TOOLS:
        register_feature_tools()


@pytest.fixture
def feature_context(tmp_path: Path) -> AgentContext:
    # Import inside the fixture so schema checks still run when the kernel is absent.
    from test_features import build_feature_map
    from test_settings import settings_map

    document: MapDocument
    document, _ = build_feature_map(settings_map.__wrapped__(tmp_path))
    return AgentContext(document, None, TemplateProvider(document))


def decal_arguments() -> dict[str, object]:
    return {"x": DECAL_POSITION_WORLD[0], "y": DECAL_POSITION_WORLD[1], "texture": [1, 2],
            "scale": list(DECAL_SCALE_WORLD), "angle": DECAL_ANGLE_RADIANS,
            "render_mode": DECAL_RENDER_MODE}


@pytest.mark.parametrize("tool,arguments,refusal", [
    ("place_decal", {**decal_arguments(), "scale": [0, 1]}, "must exceed"),
    ("place_decal", {**decal_arguments(), "texture": "D_Master_Decal.tga"}, "must be array"),
    ("place_decal", {**decal_arguments(), "angle": float("nan")}, "must be finite"),
    ("edit_decals", {"changes": [{"index": 0, "position": [1]}]}, "too few items"),
    ("create_track", {"points": TRACK_POINTS_WORLD[:2]}, "too few items"),
    ("edit_track", {"track": 0, "changes": [{"action": "run_code"}]}, "must be one of"),
    ("edit_track", {"track": 0, "changes": [{"action": "property", "property": "bad", "value": 0}]}, "must be one of"),
])
def test_feature_schemas_reject_before_document_access(tool: str, arguments: dict[str, object], refusal: str) -> None:
    context: AgentContext = cast(AgentContext, Mock(spec=AgentContext))
    with pytest.raises(AgentToolError, match=refusal):
        run_tool(context, tool, arguments)
    assert context.mock_calls == []


def test_place_decal_exact_fields_and_one_undo(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    before: bytes = document.preview_bytes
    count: int = len(document.decals)
    result: ToolResult = run_tool(feature_context, "place_decal", decal_arguments())
    assert result.data == {"index": count}
    assert len(document.decals) == count + 1
    decal: DecalInfo = document.decals[count]
    assert decal.position == DECAL_POSITION_WORLD
    assert decal.scale == DECAL_SCALE_WORLD
    assert decal.angle == pytest.approx(DECAL_ANGLE_RADIANS)
    assert decal.picker == (1, 2)
    assert decal.render_mode == DECAL_RENDER_MODE
    assert document.history.entries() == (("Agent: Place decal",), ())
    assert document.undo()
    assert document.preview_bytes == before


def test_edit_decals_applies_fields_and_pre_call_deletion_indices(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    run_tool(feature_context, "place_decal", decal_arguments())
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(feature_context, "edit_decals", {"changes": [
        {"index": 0, "delete": True},
        {"index": 1, "position": [100, 120], "texture": [2, 3], "scale": [20, 40],
         "angle": 0, "render_mode": 1, "intensity": TRACK_OPACITY_RATIO}]})
    assert result.data == {"count": 2}
    assert len(document.decals) == 1
    decal: DecalInfo = document.decals[0]
    assert decal.position == (100.0, 120.0, 0.0)
    assert decal.picker == (2, 3)
    assert decal.scale == (20.0, 40.0)
    assert decal.angle == 0
    assert decal.render_mode == 1
    assert decal.intensity == TRACK_OPACITY_RATIO
    assert document.history.labels[-1] == "Agent: Edit decals"
    assert document.undo()
    assert document.preview_bytes == before


def test_edit_decals_failure_rolls_back_prior_edit_and_redo(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    run_tool(feature_context, "place_decal", decal_arguments())
    assert document.undo()
    before: bytes = document.preview_bytes
    history: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()
    with pytest.raises(AgentToolError, match="missing"):
        run_tool(feature_context, "edit_decals", {"changes": [
            {"index": 0, "angle": 0}, {"index": MISSING_RECORD_INDEX, "delete": True}]})
    assert document.preview_bytes == before
    assert document.history.entries() == history


def test_create_track_samples_terrain_with_exact_points_and_one_undo(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    before: bytes = document.preview_bytes
    count: int = len(document.tracks)
    result: ToolResult = run_tool(feature_context, "create_track", {
        "points": TRACK_POINTS_WORLD, "texture": "W_New_Road.dds"})
    assert result.data == {"track": count}
    assert len(document.tracks) == count + 1
    track: TrackInfo = document.tracks[count]
    assert track.texture == "W_New_Road.dds"
    assert track.widths == (20.0, 20.0, 20.0)
    for point, (x, y) in zip(track.points, TRACK_POINTS_WORLD, strict=True):
        assert point == pytest.approx((x, y, sample_height(document.heights, x, y) * document.height_scale))
    assert document.history.entries() == (("Agent: Create track",), ())
    assert document.undo()
    assert document.preview_bytes == before


def test_create_track_explicit_z_is_retained(feature_context: AgentContext) -> None:
    points: list[list[float]] = [[10, 10, 3], [20, 20, 4], [30, 30, 5]]
    run_tool(feature_context, "create_track", {"points": points})
    assert feature_context.document.tracks[-1].points == tuple(tuple(point) for point in points)


def test_create_track_bad_texture_rolls_back_creation_and_preserves_redo(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    run_tool(feature_context, "create_track", {"points": TRACK_POINTS_WORLD})
    assert document.undo()
    before: bytes = document.preview_bytes
    history: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()
    with pytest.raises(AgentToolError):
        run_tool(feature_context, "create_track", {"points": TRACK_POINTS_WORLD, "texture": "folder/W_Bad.tga"})
    assert document.preview_bytes == before
    assert document.history.entries() == history


def test_edit_track_exact_points_widths_and_properties(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    before: bytes = document.preview_bytes
    original_count: int = len(document.tracks[0].points)
    run_tool(feature_context, "edit_track", {"track": 0, "changes": [
        {"action": "texture", "texture": "W_New_Road.dds"},
        {"action": "property", "property": "opacity", "value": TRACK_OPACITY_RATIO},
        {"action": "move_point", "point": 0, "position": [10, 20, 30]},
        {"action": "point_width", "point": 0, "width": TRACK_WIDTH_WORLD},
        {"action": "add_point", "position": [40, 50, 60], "width": TRACK_WIDTH_WORLD}]})
    track: TrackInfo = document.tracks[0]
    assert track.texture == "W_New_Road.dds"
    assert dict(track.properties)["opacity"] == TRACK_OPACITY_RATIO
    assert len(track.points) == original_count + 1
    assert track.points[0] == (10.0, 20.0, 30.0)
    assert track.points[-1] == (40.0, 50.0, 60.0)
    assert track.widths[0] == track.widths[-1] == TRACK_WIDTH_WORLD
    assert document.history.entries() == (("Agent: Edit track",), ())
    assert document.undo()
    assert document.preview_bytes == before


def test_edit_track_point_delete_and_track_delete(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    run_tool(feature_context, "create_track", {"points": TRACK_POINTS_WORLD})
    index: int = len(document.tracks) - 1
    run_tool(feature_context, "edit_track", {"track": index, "changes": [
        {"action": "add_point", "position": [60, 70, 80]}, {"action": "delete_point", "point": 1}]})
    assert document.tracks[index].points[1][:2] == tuple(TRACK_POINTS_WORLD[-1])
    assert len(document.tracks[index].points) == len(TRACK_POINTS_WORLD)
    before: bytes = document.preview_bytes
    run_tool(feature_context, "edit_track", {"track": index, "changes": [{"action": "delete"}]})
    assert len(document.tracks) == index
    assert document.undo()
    assert document.preview_bytes == before


def test_edit_track_failure_rolls_back_and_preserves_redo(feature_context: AgentContext) -> None:
    document: MapDocument = feature_context.document
    run_tool(feature_context, "create_track", {"points": TRACK_POINTS_WORLD})
    assert document.undo()
    before: bytes = document.preview_bytes
    history: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()
    with pytest.raises(AgentToolError):
        run_tool(feature_context, "edit_track", {"track": 0, "changes": [
            {"action": "texture", "texture": "W_New_Road.dds"},
            {"action": "move_point", "point": MISSING_RECORD_INDEX, "position": [10, 20, 30]}]})
    assert document.preview_bytes == before
    assert document.history.entries() == history


@pytest.mark.parametrize("tool,arguments,refusal", [
    ("edit_decals", {"changes": [{"index": 0}, {"index": 0}]}, "listed twice"),
    ("edit_decals", {"changes": [{"index": 0, "delete": True, "angle": 0}]}, "cannot be combined"),
    ("edit_track", {"track": MISSING_RECORD_INDEX, "changes": [{"action": "delete"}]}, "missing"),
    ("edit_track", {"track": 0, "changes": [{"action": "move_point"}]}, "requires"),
    ("edit_track", {"track": 0, "changes": [{"action": "delete"}, {"action": "delete_point", "point": 0}]}, "cannot be combined"),
])
def test_feature_semantic_refusals_preserve_map(feature_context: AgentContext, tool: str,
                                               arguments: dict[str, object], refusal: str) -> None:
    document: MapDocument = feature_context.document
    before: bytes = document.preview_bytes
    with pytest.raises(AgentToolError, match=refusal):
        run_tool(feature_context, tool, arguments)
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())
