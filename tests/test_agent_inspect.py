"""Agent inspection caps and CLI-compatible checks over generated maps."""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from tededit.gamedata import GameData
from tededit.model import ObjectInfo
from tededit.templates import XmlCatalogue
from tededit import balance, kernel

import numpy as np
import pytest

from tededit import cli, headless, lint
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool, tools_check
from tededit.agent.registry import MAX_PLANE_VALUES, MAX_LISTED_OBJECTS
from tededit.document import MapDocument
from test_agent_registry import land_context as land_context


def test_read_plane_caps_large_windows() -> None:
    document: MapDocument = MapDocument.new("land", patches="12x12")
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    result: ToolResult = run_tool(context, "read_plane", {"plane": "heights", "rows": [0, document.height], "cols": [0, document.width]})
    assert result.data["truncated"] is True
    assert np.asarray(result.data["values"]).size <= MAX_PLANE_VALUES
    assert result.data["next"]


@pytest.mark.parametrize("plane", ["heights", "layers", "passability"])
def test_read_plane_matches_document(land_context: AgentContext, plane: str) -> None:
    result: ToolResult = run_tool(land_context, "read_plane", {"plane": plane, "rows": [0, 1], "cols": [0, 1]})
    assert result.data["values"] == getattr(land_context.document, plane)[:1, :1].tolist()
    assert result.data["truncated"] is False


def test_invalid_windows_and_space_planes(land_context: AgentContext) -> None:
    for rows in ([1, 0], [0, 999]):
        with pytest.raises(AgentToolError, match="rows"):
            run_tool(land_context, "read_plane", {"plane": "heights", "rows": rows, "cols": [0, 1]})
    document: MapDocument = MapDocument.new("space", extent="1000x1000")
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    with pytest.raises(AgentToolError, match="heights"):
        run_tool(context, "read_plane", {"plane": "heights", "rows": [0, 1], "cols": [0, 1]})
    assert run_tool(context, "map_summary", {}).data["kind"] == "space"


def lint_findings(result: ToolResult) -> list[dict[str, object]]:
    """check_map findings minus the agent-only advisories, which CLI lint deliberately lacks."""
    return [row for row in result.data["findings"] if row["rule"] not in tools_check.ADVISORY_RULES]


def test_check_map_matches_cli_lint_json(land_context: AgentContext, tmp_path: Path,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    path: Path = tmp_path / "land.ted"
    land_context.document.save(path)
    status: int = cli.main(["lint", str(path), "--json"])
    expected: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert status == (cli.FINDINGS if expected["errors"] else cli.OK)
    result: ToolResult = run_tool(land_context, "check_map", {})
    assert lint_findings(result) == expected["findings"]
    assert result.summary.startswith(expected["summary"])
    assert any(finding["message"] == cli.SKIPPED_C6 for finding in result.data["findings"])


def test_inspection_is_read_only(land_context: AgentContext) -> None:
    document: MapDocument = land_context.document
    before: bytes = document.preview_bytes
    for name in ("map_summary", "list_objects", "object_catalogue", "texture_slots", "environment_fields"):
        assert run_tool(land_context, name, {}).summary
    assert document.preview_bytes == before
    assert document.history.entries() == ((), ())


def test_list_objects_caps_filtered_pages(land_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    count: int = MAX_LISTED_OBJECTS + 1
    roster: tuple[ObjectInfo, ...] = tuple(
        ObjectInfo(index, 1, (float(index), 0., 0.), (0., 0., 0.), False) for index in range(count))
    monkeypatch.setattr(land_context.document, "objects", roster)
    rectangle: list[float] = [0., 0., float(count), 0.]
    first: ToolResult = run_tool(land_context, "list_objects", {"rectangle": rectangle, "category": "Unknown"})
    assert len(first.data["objects"]) == MAX_LISTED_OBJECTS
    assert first.data["truncated"] is True
    last: ToolResult = run_tool(land_context, "list_objects", first.data["next"])
    assert last.data["truncated"] is False
    assert [item["objectid"] for item in last.data["objects"]] == [MAX_LISTED_OBJECTS]
    assert run_tool(land_context, "list_objects", {"category": "missing"}).data["objects"] == []


def test_catalogue_filters_with_headless_game(land_context: AgentContext, tmp_path: Path) -> None:
    parse: Any = kernel.import_kernel_module("xml_tolerant").parse_bytes
    catalogue: XmlCatalogue = XmlCatalogue(
        {"TREE": parse(b'<Prop><Planet_Type>Forest, Urban</Planet_Type></Prop>')[0],
         "ROCK": parse(b'<Prop><Planet_Type>Desert</Planet_Type></Prop>')[0]},
        [], ("TREE", "ROCK"), {"land": ("TREE", "ROCK"), "space": ()})
    crc: Any = kernel.import_kernel_module("crc").eaw_crc32
    game: headless.Game = headless.Game(cast(GameData, SimpleNamespace(root=tmp_path)),
                         {crc("TREE"): "TREE", crc("ROCK"): "ROCK"}, catalogue)
    context: AgentContext = AgentContext(land_context.document, game, headless.provider_for(land_context.document, game))
    result: ToolResult = run_tool(context, "object_catalogue", {"category": "Prop", "planet": "forest", "text": "tr"})
    assert [item["name"] for item in result.data["objects"]] == ["TREE"]
    assert run_tool(context, "object_catalogue", {"planet": "missing"}).data["objects"] == []


def test_plane_continuations_cover_the_requested_window(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = MapDocument.new("land", patches="12x12")
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    expected: np.ndarray = np.arange(document.layers.size).reshape(document.layers.shape)
    monkeypatch.setattr(document, "layers", expected)
    coverage: np.ndarray = np.zeros(expected.shape[:2], dtype=np.int64)
    unique_values: set[int] = set()
    pending: list[dict[str, object]] = [{"plane": "layers", "rows": [0, document.height],
                                       "cols": [0, document.width]}]
    returned_values = 0
    while pending:
        result: ToolResult = run_tool(context, "read_plane", pending.pop())
        size: int = np.asarray(result.data["values"]).size
        assert size <= MAX_PLANE_VALUES
        returned_values += size
        rows: list[int] = result.data["rows"]
        cols: list[int] = result.data["cols"]
        window: tuple[slice, slice] = (slice(*rows), slice(*cols))
        coverage[window] += 1
        values: np.ndarray = np.asarray(result.data["values"])
        np.testing.assert_array_equal(values, expected[window])
        page_values: set[int] = set(values.ravel().tolist())
        assert unique_values.isdisjoint(page_values)
        unique_values.update(page_values)
        if result.data["next"] is not None:
            pending.append(result.data["next"])
        pending.extend(result.data["remaining"])
    assert returned_values == document.layers.size
    assert len(unique_values) == document.layers.size
    np.testing.assert_array_equal(coverage, np.ones_like(coverage))


def test_balance_report_wraps_existing_report(land_context: AgentContext) -> None:
    expected: balance.BalanceReport = balance.report(land_context.document, land_context.provider)
    result: ToolResult = run_tool(land_context, "balance_report", {})
    assert result.data["report"]["cls"] == expected.cls
    assert result.data["report"]["warnings"] == list(expected.warnings)
    json.dumps(result.data, allow_nan=False)


@pytest.mark.parametrize("arguments", [{"speed": 0}, {"speed": float("nan")},
                                       {"class": "unknown"}, {"speed": True}])
def test_balance_rejects_invalid_arguments(land_context: AgentContext, arguments: dict[str, object]) -> None:
    with pytest.raises(AgentToolError):
        run_tool(land_context, "balance_report", arguments)


@pytest.mark.parametrize("unreadable", [False, True])
def test_incomplete_check_matches_cli_error_outcome(land_context: AgentContext, tmp_path: Path,
                                                    capsys: pytest.CaptureFixture[str],
                                                    monkeypatch: pytest.MonkeyPatch,
                                                    unreadable: bool) -> None:
    def failing_rule(context: lint.Context) -> list[lint.Finding]:
        if unreadable:
            return [lint.Finding("C1", "info", lint.CONFIDENCE["C1"],
                                 "Skipped: bounds unreadable", unreadable=True)]
        raise TypeError("injected rule failure")

    monkeypatch.setitem(lint.CHECKS, "C1", failing_rule)
    path: Path = tmp_path / "land.ted"
    land_context.document.save(path)
    status: int = cli.main(["lint", str(path), "--json"])
    expected: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert status == cli.USAGE
    with pytest.raises(AgentToolError, match="not fully checked") as caught:
        run_tool(land_context, "check_map", {})
    result: ToolResult | None = caught.value.result
    assert result is not None
    assert lint_findings(result) == expected["findings"]
    assert result.summary.startswith(expected["summary"])
    assert expected["summary"] in str(caught.value)
