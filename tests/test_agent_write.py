"""Agent raw writes and bulk object edits over real documents, without user settings."""
import math
from pathlib import Path
import time
from unittest.mock import Mock

import numpy as np
import pytest

from tededit import kernel
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent.catalogue_match import closest_types
from tededit.agent.registry import MAX_PLANE_VALUES
from tededit.agent.tools_write import DELETE_BATCH_OBJECTS
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

from editing_helpers import object_map, retype_provider
from test_agent_registry import land_context as land_context
from script_helpers import script_map

WRITTEN_HEIGHT_COUNTS = 77
WRITTEN_LAYER_CODE = 1
WRITTEN_PASSABILITY_CODE = 128
TEST_HEADING_DEGREES = 90.
TEST_POSITION_WORLD = (100., 120.)
TEST_HEALTH_PERCENT = 50
PERCENT_SCALE = 100
# an agent deleted 5,012 scattered objects in one edit_objects call and the server never answered.
BULK_OBJECT_COUNT = 5000
BULK_GRID_COLUMNS = 100
BULK_GRID_SPACING_WORLD = 6.
BULK_GRID_ORIGIN_WORLD = 10.
BULK_MOVE_OFFSET_WORLD = 2.
# Thread CPU time, so a loaded machine does not fail it; one-by-one edits took over 15 minutes.
BULK_EDIT_CPU_BUDGET_SECONDS = 60.


@pytest.fixture
def object_context() -> AgentContext:
    document: MapDocument = object_map()
    return AgentContext(document, None, retype_provider(document))


def test_agent_category_state_accepts_names_and_legacy_aliases(object_context: AgentContext) -> None:
    document = object_context.document
    document.automatic_layers = {document.object(11).type_crc: "Rocks & cliffs",
                                 document.object(14).type_crc: "Units"}
    result = run_tool(object_context, "set_object_layer_state", {"layer": "Props", "hidden": True})
    assert "Rocks & cliffs" in result.data["layers"]
    run_tool(object_context, "set_object_layer_state", {"layer": "Gameplay markers", "locked": True})
    assert next(layer for layer in document.sidecar.auto_layers if layer.name == "Markers").locked
    result = run_tool(object_context, "set_object_layer", {"layer": "Rocks & cliffs", "ids": [11]})
    assert not result.data["changed"] and not document.sidecar.layers
    result = run_tool(object_context, "edit_objects",
                      {"changes": [{"id": 11, "delete": True}, {"id": 14, "delete": True}]})
    assert result.data["count"] == 1
    assert {placed.objectid for placed in document.objects} == {11, 12, 13, 15, 16}


@pytest.mark.parametrize("plane,value", [("heights", WRITTEN_HEIGHT_COUNTS),
                                        ("layers", WRITTEN_LAYER_CODE),
                                        ("passability", WRITTEN_PASSABILITY_CODE)])
def test_write_plane_changes_window_and_undoes(land_context: AgentContext, plane: str, value: int) -> None:
    document: MapDocument = land_context.document
    before: np.ndarray = getattr(document, plane).copy()
    expected: np.ndarray = before.copy()
    expected[:1, :1] = value
    result: ToolResult = run_tool(land_context, "write_plane", {
        "plane": plane, "rows": [0, 1], "cols": [0, 1], "values": [[value]]})
    assert result.data["changed"] == 1
    np.testing.assert_array_equal(getattr(document, plane), expected)
    assert document.history.entries() == (("Agent: Write plane",), ())
    assert document.undo()
    np.testing.assert_array_equal(getattr(document, plane), before)


@pytest.mark.parametrize("arguments,refusal", [
    ({"rows": [1, 0]}, "rows must be a non-empty window"),
    ({"cols": [0, 999]}, "cols must be a non-empty window"),
    ({"values": [[1, 1]]}, "values have shape"),
    ({"values": [[1.5]]}, "whole numbers"),
    ({"values": [[40000]]}, "whole numbers"),
    ({"values": [[float("nan")]]}, "must be finite"),
    ({"values": [[True]]}, "must be number"),
    ({"values": [["bad"]]}, "must be number"),
])
def test_write_plane_refuses_bad_input(land_context: AgentContext, arguments: dict[str, object], refusal: str) -> None:
    before: bytes = land_context.document.preview_bytes
    request: dict[str, object] = {"plane": "heights", "rows": [0, 1], "cols": [0, 1], "values": [[1]]}
    request.update(arguments)
    with pytest.raises(AgentToolError, match=refusal):
        run_tool(land_context, "write_plane", request)
    assert land_context.document.preview_bytes == before
    assert land_context.document.history.entries() == ((), ())


def test_write_plane_caps_window_before_converting_values() -> None:
    document: MapDocument = MapDocument.new("land", patches="12x12")
    context: AgentContext = AgentContext(document, None, TemplateProvider(document))
    assert document.heights.size > MAX_PLANE_VALUES
    with pytest.raises(AgentToolError, match="limited to 65536"):
        run_tool(context, "write_plane", {"plane": "heights", "rows": [0, document.height],
                                         "cols": [0, document.width], "values": []})
    assert document.history.entries() == ((), ())


def test_write_plane_keeps_protection_and_reseats_objects(tmp_path: Path) -> None:
    document: MapDocument = script_map(tmp_path)
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    before: np.ndarray = document.heights.copy()
    offsets: dict[int, float] = document.ground_offsets()
    values: np.ndarray = before.astype(np.int32) + WRITTEN_HEIGHT_COUNTS
    run_tool(context, "write_plane", {"plane": "heights", "rows": [0, document.height],
                                      "cols": [0, document.width], "values": values.tolist(),
                                      "repair": True, "reason": "Repair corrupted height samples"})
    np.testing.assert_array_equal(document.heights[document.protected], before[document.protected])
    np.testing.assert_array_equal(document.heights[~document.protected], values[~document.protected])
    assert document.ground_offsets() == pytest.approx(offsets)
    assert document.history.entries() == (("Agent: Write plane",), ())


def test_edit_objects_all_operations_form_one_undo(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(object_context, "edit_objects", {"changes": [
        {"id": 11, "move": list(TEST_POSITION_WORLD), "heading": TEST_HEADING_DEGREES,
         "set_field": {"key": "health", "value": TEST_HEALTH_PERCENT}},
        {"id": 12, "replace_type": "PROP_C"}, {"id": 13, "delete": True}]})
    assert document.object(11).position[:2] == TEST_POSITION_WORLD
    assert document.object(11).rotation[2] == TEST_HEADING_DEGREES
    assert document.object(11).health == TEST_HEALTH_PERCENT / PERCENT_SCALE
    mapping: dict[int, int] = result.data["replaced_ids"]
    assert document.object(mapping[12]).type_crc == kernel.import_kernel_module("crc").eaw_crc32("PROP_C")
    assert {12, 13}.isdisjoint(placed.objectid for placed in document.objects)
    assert document.history.entries() == (("Agent: Edit objects",), ())
    assert document.undo()
    assert document.preview_bytes == before


@pytest.mark.parametrize("change,refusal", [
    ({"id": 999, "delete": True}, "Object 999 is missing"),
    ({"id": 11, "move": [1]}, "too few items"),
    ({"id": 11, "move": [1, 1, 1]}, "Land object z follows terrain"),
    ({"id": 11, "heading": float("nan")}, "must be finite"),
    ({"id": 11, "delete": True, "heading": 1}, "delete cannot be combined"),
    ({"id": 11, "set_field": {"key": "bad", "value": 1}}, "must be one of"),
    ({"id": 11, "set_field": {"key": "health", "value": "bad"}}, "Invalid health value"),
])
def test_edit_objects_refuses_bad_input(object_context: AgentContext, change: dict[str, object], refusal: str) -> None:
    before: bytes = object_context.document.preview_bytes
    with pytest.raises(AgentToolError, match=refusal):
        run_tool(object_context, "edit_objects", {"changes": [change]})
    assert object_context.document.preview_bytes == before
    assert object_context.document.history.entries() == ((), ())


def test_edit_objects_failure_rolls_back_prior_edit_and_preserves_redo(object_context: AgentContext) -> None:
    document: MapDocument = object_context.document
    run_tool(object_context, "edit_objects", {"changes": [{"id": 11, "heading": TEST_HEADING_DEGREES}]})
    assert document.undo()
    before: bytes = document.preview_bytes
    history: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()
    with pytest.raises(AgentToolError, match="Land object z follows terrain"):
        run_tool(object_context, "edit_objects", {"changes": [
            {"id": 11, "move": list(TEST_POSITION_WORLD)}, {"id": 12, "move": [1, 1, 1]}]})
    assert document.preview_bytes == before
    assert document.history.entries() == history


def test_unknown_type_names_closest_matches(object_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="Unknown object type 'PROP_CX'.*PROP_C"):
        run_tool(object_context, "edit_objects", {"changes": [{"id": 11, "replace_type": "PROP_CX"}]})
    matches: list[str] = closest_types(object_context.provider, "prop_cx")
    assert matches[0] == "PROP_C"
    assert len(matches) <= 5
    assert len(closest_types(object_context.provider, "PROP_C", limit=1)) == 1
    assert closest_types(object_context.provider, "PROP_C", limit=0) == []


def test_bulk_place_move_and_delete_stay_linear(object_context: AgentContext,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = object_context.document
    before: bytes = document.preview_bytes
    positions: list[list[float]] = [[BULK_GRID_ORIGIN_WORLD + (index % BULK_GRID_COLUMNS) * BULK_GRID_SPACING_WORLD,
                                     BULK_GRID_ORIGIN_WORLD + (index // BULK_GRID_COLUMNS) * BULK_GRID_SPACING_WORLD]
                                    for index in range(BULK_OBJECT_COUNT)]
    started_seconds: float = time.thread_time()
    ids: list[int] = run_tool(object_context, "place_objects", {"type": "PROP_C", "positions": positions}).data["ids"]
    move_objects: Mock = Mock(wraps=document.move_objects)
    monkeypatch.setattr(document, "move_objects", move_objects)
    run_tool(object_context, "edit_objects", {"changes": [
        {"id": object_id, "move": [x + BULK_MOVE_OFFSET_WORLD, y]} for object_id, (x, y) in zip(ids, positions)]})
    delete_objects: Mock = Mock(wraps=document.delete_objects)
    monkeypatch.setattr(document, "delete_objects", delete_objects)
    run_tool(object_context, "edit_objects", {"changes": [{"id": object_id, "delete": True} for object_id in ids]})
    elapsed_seconds: float = time.thread_time() - started_seconds
    assert move_objects.call_count == 1
    assert delete_objects.call_count == math.ceil(BULK_OBJECT_COUNT / DELETE_BATCH_OBJECTS)
    assert elapsed_seconds < BULK_EDIT_CPU_BUDGET_SECONDS
    assert set(ids).isdisjoint(placed.objectid for placed in document.objects)
    assert document.history.entries()[0][-1] == "Agent: Edit objects"
    # Place, move and delete are one undo entry each.
    assert document.undo() and document.undo() and document.undo()
    assert document.preview_bytes == before


def test_edit_objects_rejects_duplicate_ids(object_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="listed twice"):
        run_tool(object_context, "edit_objects", {"changes": [{"id": 11}, {"id": 11}]})
    assert object_context.document.history.entries() == ((), ())
