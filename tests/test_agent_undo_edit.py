"""undo_edit: it undoes the newest agent steps with their sidecar records and refuses, undoing nothing, past them.
Relief cases need the kernel; the rest use a test tool on a blank map."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
import json

import numpy as np
import pytest

from tededit import headless, kernel
from tededit.agent import AgentContext, AgentToolError, ToolResult, ToolSpec, TOOLS, register, run_tool, tools_relief
from tededit.agent.tools_undo import KEPT_SESSION_MEMORY_BY_TOOL
from tededit.document import MapDocument

RELIEF_PATCHES = "4x4"
BASE_HEIGHT_WORLD = 100.0
SEED = 7
TEST_RECORD_KEY = "test_undo_record"


def _is_kernel_missing() -> bool:
    try:
        kernel.locate_kernel()
    except kernel.KernelNotFound:
        return True
    return False


@pytest.fixture
def land_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=RELIEF_PATCHES)
    document.heights[:] = np.int16(round(BASE_HEIGHT_WORLD / document.height_scale))
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.fixture(autouse=True)
def remove_test_tools() -> Iterator[None]:
    original: set[str] = set(TOOLS)
    yield
    for name in set(TOOLS) - original:
        del TOOLS[name]


def _raise_corner_and_record(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    document: MapDocument = context.document
    document.apply_shape(slice(0, 1), slice(0, 1), document.heights[:1, :1].copy() + 1,
                         label="Raise", offsets=document.ground_offsets())
    extra: dict[str, str] = dict(document.sidecar.extra)
    extra[TEST_RECORD_KEY] = str(int(extra.get(TEST_RECORD_KEY, "0")) + 1)
    document.set_sidecar(replace(document.sidecar, extra=tuple(sorted(extra.items()))), label="Record")
    return ToolResult("Raised", {})


@pytest.fixture
def raise_tool() -> str:
    register(ToolSpec("test_undo_raise", "Test undo raise", "Test only", {"type": "object"}, True,
                      _raise_corner_and_record))
    return "test_undo_raise"


def test_undo_edit_is_registered_without_its_own_agent_step() -> None:
    assert TOOLS["undo_edit"].mutates is False
    for name in KEPT_SESSION_MEMORY_BY_TOOL:
        assert name in TOOLS


@pytest.mark.skipif(_is_kernel_missing(), reason="shape_reference_relief needs the kernel")
def test_undo_edit_restores_relief_heights_and_keeps_the_rerun_count(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    heights_before: np.ndarray = document.heights.copy()
    run_tool(land_context, "shape_reference_relief", {"family": "arid", "seed": SEED})
    assert not np.array_equal(document.heights, heights_before)
    result: ToolResult = run_tool(land_context, "undo_edit", {})
    # The MCP reply serializes the result data.
    json.dumps(result.data)
    np.testing.assert_array_equal(document.heights, heights_before)
    assert result.data["undone"] == [TOOLS["shape_reference_relief"].title]
    assert result.data["remaining_agent_steps"] == 0
    assert result.data["session_memory_kept"] == [KEPT_SESSION_MEMORY_BY_TOOL["shape_reference_relief"]]
    assert tools_relief._RELIEF_CALL_COUNTS[document] == 1


def test_undo_edit_restores_the_sidecar_record_of_each_step(land_context: AgentContext, raise_tool: str) -> None:
    document: MapDocument = land_context.document
    heights_before: np.ndarray = document.heights.copy()
    run_tool(land_context, raise_tool, {})
    run_tool(land_context, raise_tool, {})
    assert dict(document.sidecar.extra)[TEST_RECORD_KEY] == "2"
    result: ToolResult = run_tool(land_context, "undo_edit", {"count": 2})
    assert result.data["undone"] == ["Test undo raise", "Test undo raise"]
    assert result.data["remaining_undo_entries"] == 0
    assert TEST_RECORD_KEY not in dict(document.sidecar.extra)
    np.testing.assert_array_equal(document.heights, heights_before)


def test_undo_edit_refuses_a_user_edit_on_top(land_context: AgentContext, raise_tool: str) -> None:
    document: MapDocument = land_context.document
    run_tool(land_context, raise_tool, {})
    document.apply_shape(slice(1, 2), slice(1, 2), document.heights[1:2, 1:2].copy() + 1,
                         label="User raise", offsets=document.ground_offsets())
    labels_before: tuple[str, ...] = document.history.labels
    with pytest.raises(AgentToolError, match="'User raise' is not an agent step"):
        run_tool(land_context, "undo_edit", {})
    assert document.history.labels == labels_before


def test_undo_edit_refuses_more_steps_than_are_available(land_context: AgentContext, raise_tool: str) -> None:
    document: MapDocument = land_context.document
    run_tool(land_context, raise_tool, {})
    run_tool(land_context, raise_tool, {})
    labels_before: tuple[str, ...] = document.history.labels
    with pytest.raises(AgentToolError, match="Only 2 agent steps can be undone, not 3; nothing was undone"):
        run_tool(land_context, "undo_edit", {"count": 3})
    assert document.history.labels == labels_before


def test_undo_edit_refuses_when_nothing_is_left(land_context: AgentContext) -> None:
    with pytest.raises(AgentToolError, match="Nothing to undo"):
        run_tool(land_context, "undo_edit", {})


def _change_nothing(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
    return ToolResult("Changed nothing", {"changed": 0})


def test_undo_edit_counts_a_no_step_call_without_undoing_an_older_step(land_context: AgentContext,
                                                                       raise_tool: str) -> None:
    """a changed-0 paint left no step, and count 2 meant for two paints undid an earlier Sculpt."""
    register(ToolSpec("test_undo_nothing", "Test undo nothing", "Test only", {"type": "object"}, True, _change_nothing))
    document: MapDocument = land_context.document
    run_tool(land_context, raise_tool, {})
    run_tool(land_context, "test_undo_nothing", {})
    run_tool(land_context, raise_tool, {})
    result: ToolResult = run_tool(land_context, "undo_edit", {"count": 2})
    assert result.data["undone"] == ["Test undo raise"]
    assert result.data["no_step_calls"] == ["Test undo nothing"]
    assert dict(document.sidecar.extra)[TEST_RECORD_KEY] == "1"
    # The no-step call was consumed: the next undo takes the older step.
    assert run_tool(land_context, "undo_edit", {}).data["undone"] == ["Test undo raise"]
