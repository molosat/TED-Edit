"""Agent registry validation and atomic edits; no application settings are used."""
from collections.abc import Callable, Iterator
from dataclasses import replace
import logging
from pathlib import Path
from unittest.mock import Mock
import subprocess
import sys

import numpy as np
import pytest

from tededit import headless, kernel
from tededit.paths import PRESETS, StoredPath
from tededit.agent import AgentContext, AgentToolError, ToolResult, ToolSpec, TOOLS, register, run_tool
from tededit.document import MapDocument, SaveRefused, ScriptDirectWrite

IMPORT_TIMEOUT_SECONDS = 60


@pytest.fixture
def land_context() -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches="1x1")
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.fixture(autouse=True)
def remove_test_tools() -> Iterator[None]:
    original: set[str] = set(TOOLS)
    yield
    for name in set(TOOLS) - original:
        del TOOLS[name]


def register_raise(*, fails: bool = False, mutates: bool = True) -> None:
    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        document: MapDocument = context.document
        values: np.ndarray = document.heights[:1, :1].copy() + 1
        document.apply_shape(slice(0, 1), slice(0, 1), values,
                             label="Raise", offsets=document.ground_offsets())
        document.apply_shape(slice(0, 1), slice(1, 2), values,
                             label="Second raise", offsets=document.ground_offsets())
        if fails:
            raise AgentToolError("test failure")
        return ToolResult("Raised", {})
    register(ToolSpec("test_raise", "Test raise", "Test only", {"type": "object"}, mutates, run))


def test_mutating_tool_is_one_undo_entry_with_agent_label(land_context: AgentContext) -> None:
    register_raise()
    document: MapDocument = land_context.document
    before: np.ndarray = document.heights.copy()
    run_tool(land_context, "test_raise", {})
    assert document.history.entries() == (("Agent: Test raise",), ())
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


def test_failing_mutating_tool_leaves_map_and_redo_unchanged(land_context: AgentContext) -> None:
    register_raise()
    document: MapDocument = land_context.document
    run_tool(land_context, "test_raise", {})
    document.undo()
    before: np.ndarray = document.heights.copy()
    history: tuple[tuple[str, ...], tuple[str, ...]] = document.history.entries()
    del TOOLS["test_raise"]
    register_raise(fails=True)
    with pytest.raises(AgentToolError, match="test failure"):
        run_tool(land_context, "test_raise", {})
    np.testing.assert_array_equal(document.heights, before)
    assert document.history.entries() == history


def test_noop_preserves_redo(land_context: AgentContext) -> None:
    register_raise()
    run_tool(land_context, "test_raise", {})
    land_context.document.undo()
    before: tuple[tuple[str, ...], tuple[str, ...]] = land_context.document.history.entries()
    register(ToolSpec("test_noop", "Noop", "Test only", {}, True,
                      lambda context, arguments: ToolResult("No change", {})))
    run_tool(land_context, "test_noop", {})
    assert land_context.document.history.entries() == before


def test_duplicate_and_unknown_tools(land_context: AgentContext) -> None:
    register_raise()
    with pytest.raises(AgentToolError, match="test_raise"):
        register_raise()
    with pytest.raises(AgentToolError, match="missing"):
        run_tool(land_context, "missing", {})


@pytest.mark.parametrize("arguments", [
    {"plane": "heights", "rows": "all"},
    {"plane": "invalid", "rows": [0, 1], "cols": [0, 1]},
    {"plane": "heights", "rows": [-1, 1], "cols": [0, 1]},
    {"plane": "heights", "rows": [False, 1], "cols": [0, 1]},
    {"plane": "heights", "rows": [0], "cols": [0, 1]},
    {"plane": "heights", "rows": [0, 1], "cols": [0, 1], "extra": 1},
])
def test_invalid_arguments_are_refused_before_running(land_context: AgentContext,
                                                     arguments: dict[str, object],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    spec: ToolSpec = TOOLS["read_plane"]
    body: Mock = Mock(side_effect=spec.run)
    monkeypatch.setitem(TOOLS, spec.name, replace(spec, run=body))
    before: tuple[tuple[str, ...], tuple[str, ...]] = land_context.document.history.entries()
    with pytest.raises(AgentToolError):
        run_tool(land_context, "read_plane", arguments)
    body.assert_not_called()
    assert land_context.document.history.entries() == before


def test_import_is_qt_free() -> None:
    code = ("import sys; import tededit.agent; "
            "assert not any(n == 'PySide6' or n.startswith(('PySide6.', 'tededit.ui')) "
            "for n in sys.modules)")
    result: subprocess.CompletedProcess[bytes] = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=IMPORT_TIMEOUT_SECONDS)
    assert result.returncode == 0, result.stderr.decode()


def test_read_only_tool_does_not_open_transaction(land_context: AgentContext,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_transaction(label: str) -> None:
        pytest.fail("A read-only tool opened an edit transaction")
    monkeypatch.setattr(land_context.document, "agent_step", refuse_transaction)
    run_tool(land_context, "map_summary", {})


@pytest.mark.parametrize("arguments", [{}, {"amount": 0}, {"amount": True}, {"amount": "1"}, {"amount": 2}])
def test_validation_precedes_mutating_tool(land_context: AgentContext, arguments: dict[str, object]) -> None:
    def should_not_run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        pytest.fail("Invalid arguments reached the tool")
    register(ToolSpec("test_validation", "Test validation", "Test only", {
        "type": "object", "required": ["amount"],
        "properties": {"amount": {"type": "integer", "minimum": 1, "maximum": 1}}},
        True, should_not_run))
    with pytest.raises(AgentToolError, match="amount"):
        run_tool(land_context, "test_validation", arguments)
    assert land_context.document.history.entries() == ((), ())


def test_agent_step_refuses_nested_script_transaction(land_context: AgentContext) -> None:
    register_raise()
    document: MapDocument = land_context.document
    before: np.ndarray = document.heights.copy()
    with document.script_run():
        with pytest.raises(AgentToolError, match="single undo entry"):
            run_tool(land_context, "test_raise", {})
    np.testing.assert_array_equal(document.heights, before)
    assert document.history.entries() == ((), ())


@pytest.mark.parametrize("tool", ["test_raise", "set_map_fields"])
@pytest.mark.parametrize("source", ["document", "history"])
def test_committed_notification_failure_returns_warning(land_context: AgentContext,
                                                         caplog: pytest.LogCaptureFixture,
                                                         source: str, tool: str) -> None:
    register_raise()
    document: MapDocument = land_context.document
    before: tuple[bytes, bytes] = (document.preview_bytes, document.heights.tobytes())

    def _on_document_changed(*arguments: object) -> None:
        raise RuntimeError("listener broke")

    callbacks: list[Callable[..., None]] = document.callbacks if source == "document" else document.history.callbacks
    callbacks.append(_on_document_changed)
    with caplog.at_level(logging.ERROR):
        arguments: dict[str, object] = ({"fields": [{"name": "map.name", "value": "Notification test"}]}
                                        if tool == "set_map_fields" else {})
        result: ToolResult = run_tool(land_context, tool, arguments)
    callbacks.remove(_on_document_changed)
    assert result.summary == ("Updated map fields" if tool == "set_map_fields" else "Raised")
    assert result.warning == "RuntimeError: listener broke"
    label: str = "Agent: Set map fields" if tool == "set_map_fields" else "Agent: Test raise"
    assert document.history.entries() == ((label,), ())
    assert (document.preview_bytes, document.heights.tobytes()) != before
    assert any(record.levelno == logging.ERROR and record.exc_info
               and "listener broke" in caplog.text for record in caplog.records)
    assert document.undo()
    assert (document.preview_bytes, document.heights.tobytes()) == before


@pytest.mark.parametrize("operation", ["apply_path", "mirror_half"])
def test_own_tool_uses_one_atomic_document_entry(operation: str, tmp_path: Path) -> None:
    from editing_helpers import path_map

    document: MapDocument = path_map(tmp_path, slope=1)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    before: np.ndarray = document.heights.copy()

    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        if operation == "apply_path":
            path: StoredPath = StoredPath("Test road", ((200., 640.), (1080., 640.)),
                                          replace(PRESETS["Path carve"], texture=False))
            context.document.apply_path(context.document.plan_path(path, index=None))
        else:
            context.document.mirror_half("X", "left", 0, False, context.provider)
        return ToolResult("Applied", {})

    register(ToolSpec("test_own", "Atomic edit", "Test only", {}, True, run, transaction="own"))
    assert run_tool(context, "test_own", {}).summary == "Applied"
    assert document.history.entries() == (("Agent: Atomic edit",), ())
    assert not np.array_equal(document.heights, before)
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before)


@pytest.mark.parametrize("entry_count", [0, 2])
def test_own_tool_refuses_wrong_entry_count(land_context: AgentContext, entry_count: int) -> None:
    register_raise(mutates=False)

    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        for _ in range(entry_count):
            TOOLS["test_raise"].run(context, {})
        return ToolResult("Applied", {})

    register(ToolSpec("test_own", "Atomic edit", "Test only", {}, True, run, transaction="own"))
    with pytest.raises(AgentToolError, match="exactly one undo entry"):
        run_tool(land_context, "test_own", {})


def test_own_tool_relabels_when_history_is_at_capacity(land_context: AgentContext) -> None:
    register_raise()
    document: MapDocument = land_context.document
    document.history.max_entries = 1
    run_tool(land_context, "test_raise", {})

    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        context.document.apply_shape(slice(0, 1), slice(0, 1),
                                     context.document.heights[:1, :1].copy() + 1, label="Raise",
                                     offsets=context.document.ground_offsets())
        return ToolResult("Applied", {})

    register(ToolSpec("test_own", "Atomic edit", "Test only", {}, True, run, transaction="own"))
    run_tool(land_context, "test_own", {})
    assert document.history.entries() == (("Agent: Atomic edit",), ())
    assert document.history.evicted == 1


@pytest.mark.parametrize("failure", [TypeError("bug"), ValueError("bug"), AssertionError("bug"),
                                     ScriptDirectWrite("provenance"), KeyboardInterrupt()])
def test_programming_errors_and_signals_propagate(land_context: AgentContext,
                                                  failure: BaseException) -> None:
    register_raise()
    before: np.ndarray = land_context.document.heights.copy()

    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        TOOLS["test_raise"].run(context, {})
        raise failure

    register(ToolSpec("test_bug", "Bug", "Test only", {}, True, run))
    with pytest.raises(type(failure)) as caught:
        run_tool(land_context, "test_bug", {})
    assert caught.value is failure
    assert land_context.document.history.entries() == ((), ())
    np.testing.assert_array_equal(land_context.document.heights, before)


@pytest.mark.parametrize("failure", [kernel.WriteRefusal("test", "refused"),
                                     SaveRefused("test", "refused"), AgentToolError("refused")])
def test_domain_refusals_become_tool_errors(land_context: AgentContext, failure: Exception) -> None:
    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        raise failure

    register(ToolSpec("test_refusal", "Refusal", "Test only", {}, False, run))
    with pytest.raises(AgentToolError, match="refused"):
        run_tool(land_context, "test_refusal", {})


def test_exclusive_maximum_refuses_boundary_before_execution(land_context: AgentContext) -> None:
    body: Mock = Mock(return_value=ToolResult("Ran", {}))
    register(ToolSpec("test_maximum", "Maximum", "Test only", {
        "type": "object", "properties": {"amount": {"type": "integer", "exclusiveMaximum": 1}}},
        True, body))
    with pytest.raises(AgentToolError, match="less than 1"):
        run_tool(land_context, "test_maximum", {"amount": 1})
    body.assert_not_called()
    assert land_context.document.history.entries() == ((), ())
    assert run_tool(land_context, "test_maximum", {"amount": 0}).summary == "Ran"
    body.assert_called_once()


@pytest.mark.parametrize("schema", [
    {"pattern": "a"},
    {"properties": {"amount": {"multipleOf": 2}}},
    {"items": {"uniqueItems": True}},
    {"additionalProperties": {"type": "string"}},
])
def test_register_refuses_unsupported_schema(schema: dict[str, object]) -> None:
    with pytest.raises(AgentToolError, match="unsupported|must be boolean"):
        register(ToolSpec("test_schema", "Schema", "Test only", schema, False, Mock()))
    assert "test_schema" not in TOOLS
