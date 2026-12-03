"""Exercise the background GC build and review handoff through the MCP tool dispatcher."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import cast

import pytest

from tededit import fields, gamedata, headless
from tededit.agent import AgentContext, AgentToolError, ToolResult, reference
from tededit.agent.background import GameFolders
from tededit.agent.bridge_protocol import endpoint_directory
from tededit.agent.gc_skeleton import DEFENDER_NAME, ENTRY_NAME, GcSkeleton
from tededit.agent.map_builder import MAX_LAYER_NOTES
from tededit.agent.map_brief import BRIEF_INPUT_SCHEMA, LAYER_NAMES, ResolvedBrief, parse_brief
from tededit.agent.map_layers import FailingMeasure, LayerOutcome
from tededit.agent.results import REPLY_BUDGET_CHARACTERS, RenderedImage
from tededit.agent.server import call_tool, tool_schema
from tededit.agent.sessions import SessionTable
from tededit.document import MapDocument
from tededit.sites import Point
from tededit.templates import TemplateProvider, XmlCatalogue
from test_agent_terrain_w7 import configured_game_root

DESERT_BRIEF: dict[str, object] = {
    "map_type": "gc_land", "family": "arid", "features": [{"kind": "canyon"}],
}
STYLE_MAP = "DATA/ART/MAPS/_LAND_PLANET_TATOOINE_02.TED"
STUB_SIDE_PATCHES = 4
STUB_TIMEOUT_SECONDS = 10
POLL_INTERVAL_SECONDS = 0.02
DESERT_TIMEOUT_SECONDS = 1800
LONG_NOTE_CHARACTERS = REPLY_BUDGET_CHARACTERS
RIM_FAILURE = FailingMeasure("rim_rise_world_units", 40.0, None, 20.0)
COURSE_NOTE = "canyon could not fit centre; used the nearest valid course."
SKELETON = GcSkeleton(base_site=(1600.0, 1600.0), base_radius_world=100.0,
                      entry=(400.0, 400.0), reinforcement_anchors=())


def wait_for_build(table: SessionTable, build_id: str, timeout_seconds: float) -> ToolResult:
    deadline_seconds: float = time.monotonic() + timeout_seconds
    while True:
        result: ToolResult = call_tool(table, "read_build", {"build_id": build_id})
        if result.data["status"] != "running":
            return result
        assert time.monotonic() < deadline_seconds, f"Build {build_id} timed out: {result.data}"
        time.sleep(POLL_INTERVAL_SECONDS)


@pytest.fixture
def stub_table(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SessionTable:
    from tededit.agent import map_builder

    (tmp_path / "Data").mkdir()
    game: headless.Game = headless.Game(gamedata.GameData(tmp_path), {}, XmlCatalogue({}, [], (), {}))
    resolved: ResolvedBrief = ResolvedBrief(
        parse_brief(DESERT_BRIEF), "arid family", (STYLE_MAP,), STYLE_MAP, "arid", "Tatooine",
        STUB_SIDE_PATCHES, "Desert draft", dict.fromkeys(LAYER_NAMES, 1), {}, (),
    )
    table: SessionTable = SessionTable(GameFolders)
    monkeypatch.setattr(table, "configured_game", lambda: game)
    monkeypatch.setattr(map_builder, "resolve_brief", lambda _game, _brief: resolved)
    monkeypatch.setattr(map_builder, "read_pool_rows", lambda _game, _role: [])
    monkeypatch.setattr(map_builder, "plan_brief_skeleton", lambda _document, _brief, _rows: SKELETON)
    monkeypatch.setattr(map_builder, "place_skeleton_markers", lambda _context, _skeleton: None)
    monkeypatch.setattr(map_builder, "render_view", lambda _context, _arguments: ToolResult(
        "Overview", {}, (RenderedImage(b"overview", "Overview"),)))
    monkeypatch.setattr(map_builder, "run_layer", stub_layer)
    return table


def stub_layer(
    context: AgentContext, layer: str, resolved: ResolvedBrief, skeleton: GcSkeleton | None,
    pool: list[Mapping[str, object]],
) -> LayerOutcome:
    rim_failing: tuple[FailingMeasure, ...] = (RIM_FAILURE,) if layer == "water" else ()
    return LayerOutcome(layer, "passed", 1, (resolved.layer_seeds[layer],), (), ("x" * LONG_NOTE_CHARACTERS,),
                        rim_failing)


def test_build_runs_in_background_and_read_build_returns_result(
    stub_table: SessionTable, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tededit.agent import map_builder

    entered: Event = Event()
    release: Event = Event()
    calls: list[str] = []

    def hold_frame(context: AgentContext, layer: str, resolved: ResolvedBrief, skeleton: GcSkeleton | None,
                   pool: list[Mapping[str, object]]) -> LayerOutcome:
        calls.append(layer)
        if layer == "frame":
            assert skeleton is None
            entered.set()
            assert release.wait(STUB_TIMEOUT_SECONDS), "Test did not release the frame layer"
        outcome: LayerOutcome = stub_layer(context, layer, resolved, skeleton, pool)
        if layer == "relief":
            ordinary_notes: tuple[str, ...] = tuple(f"Warning {index}" for index in range(MAX_LAYER_NOTES))
            return replace(outcome, notes=(*ordinary_notes, COURSE_NOTE))
        return outcome

    def plan_skeleton(_document: MapDocument, _resolved: ResolvedBrief,
                      _rows: list[Mapping[str, object]]) -> GcSkeleton:
        assert calls == ["frame"]
        return SKELETON

    monkeypatch.setattr(map_builder, "run_layer", hold_frame)
    monkeypatch.setattr(map_builder, "plan_brief_skeleton", plan_skeleton)
    started: ToolResult = call_tool(stub_table, "build_map", {"brief": DESERT_BRIEF})
    build_id: str = str(started.data["build_id"])
    session: str = str(started.data["session"])
    try:
        assert started.data["brief"]["planet_tag"] == "Tatooine"
        assert entered.wait(STUB_TIMEOUT_SECONDS)
        running: ToolResult = call_tool(stub_table, "read_build", {"build_id": build_id})
        assert running.data["status"] == "running"
        assert running.data["layer"] == "frame"
        for tool in ("map_summary", "close_map"):
            with pytest.raises(AgentToolError, match=build_id):
                call_tool(stub_table, tool, {"session": session})
    finally:
        release.set()
        finished: ToolResult = wait_for_build(stub_table, build_id, STUB_TIMEOUT_SECONDS)

    assert finished.data["status"] == "finished", finished.data
    assert len(finished.images) == 1
    assert calls == list(LAYER_NAMES)
    scorecard: list[dict[str, object]] = cast(list[dict[str, object]], finished.data["scorecard"])
    rim: dict[str, object] = next(row for row in scorecard if row["layer"] == "rim")
    assert rim["status"] == "short_of_bar"
    assert rim["failing"][0]["metric"] == RIM_FAILURE.metric
    relief: dict[str, object] = next(row for row in scorecard if row["layer"] == "relief")
    relief_notes: list[str] = cast(list[str], relief["notes"])
    assert len(relief_notes) == MAX_LAYER_NOTES
    assert relief_notes[0] == COURSE_NOTE
    assert finished.data["brief_as_built"]["seeds_used"]["water"] == [1]
    path: Path = Path(str(finished.data["working_path"]))
    assert path.parent == endpoint_directory() / "maps"
    assert path.stem != "Desert draft"
    assert path.is_file()
    assert call_tool(stub_table, "map_summary", {"session": session}).data["kind"] == "land"
    with pytest.raises(AgentToolError, match="record_review"):
        call_tool(stub_table, "save_map_as", {"session": session, "path": str(path.with_name("Desert draft.ted"))})


def test_second_build_refused_while_running(stub_table: SessionTable, monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.agent import map_builder

    release: Event = Event()

    def hold_frame(context: AgentContext, layer: str, resolved: ResolvedBrief, skeleton: GcSkeleton | None,
                   pool: list[Mapping[str, object]]) -> LayerOutcome:
        assert release.wait(STUB_TIMEOUT_SECONDS), "Test did not release the frame layer"
        return stub_layer(context, layer, resolved, skeleton, pool)

    monkeypatch.setattr(map_builder, "run_layer", hold_frame)
    started: ToolResult = call_tool(stub_table, "build_map", {"brief": DESERT_BRIEF})
    build_id: str = str(started.data["build_id"])
    try:
        with pytest.raises(AgentToolError, match=build_id):
            call_tool(stub_table, "build_map", {"brief": DESERT_BRIEF})
    finally:
        release.set()
        wait_for_build(stub_table, build_id, STUB_TIMEOUT_SECONDS)


def test_unknown_build_id_refused() -> None:
    table: SessionTable = SessionTable(GameFolders)
    with pytest.raises(AgentToolError, match="unknown-id"):
        call_tool(table, "read_build", {"build_id": "unknown-id"})


def test_build_tools_take_session_free_arguments() -> None:
    assert tool_schema("build_map")["properties"] == {"brief": BRIEF_INPUT_SCHEMA}
    assert tool_schema("read_build")["properties"] == {"build_id": {"type": "string"}}


def test_worker_failure_is_reported(stub_table: SessionTable, monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.agent import map_builder

    def fail_layer(context: AgentContext, layer: str, resolved: ResolvedBrief, skeleton: GcSkeleton | None,
                   pool: list[Mapping[str, object]]) -> LayerOutcome:
        raise RuntimeError("Relief cache unreadable")

    monkeypatch.setattr(map_builder, "run_layer", fail_layer)
    started: ToolResult = call_tool(stub_table, "build_map", {"brief": DESERT_BRIEF})
    result: ToolResult = wait_for_build(stub_table, str(started.data["build_id"]), STUB_TIMEOUT_SECONDS)
    assert result.data["status"] == "failed"
    assert "Relief cache unreadable" in str(result.data["error"])


def test_reply_stays_under_budget(stub_table: SessionTable) -> None:
    started: ToolResult = call_tool(stub_table, "build_map", {"brief": DESERT_BRIEF})
    result: ToolResult = wait_for_build(stub_table, str(started.data["build_id"]), STUB_TIMEOUT_SECONDS)
    assert result.data["status"] == "finished", result.data
    assert len(result.summary + "\n" + json.dumps(result.data)) < REPLY_BUDGET_CHARACTERS


@pytest.mark.hang_timeout(DESERT_TIMEOUT_SECONDS)
def test_desert_brief_builds_a_campaign_map(
    monkeypatch: pytest.MonkeyPatch, tests_conftest: ModuleType,
) -> None:
    game_root: Path = configured_game_root()
    table: SessionTable = SessionTable(lambda: GameFolders(game_root))
    # The fixtures isolate build output. Load the game against the regular census cache.
    with monkeypatch.context() as cache_environment:
        if tests_conftest._PROFILE is not None:
            cache_environment.setenv("LOCALAPPDATA", tests_conftest._PROFILE)
        else:
            cache_environment.delenv("LOCALAPPDATA", raising=False)
        game: headless.Game | None = table.configured_game()
    assert game is not None

    started: ToolResult = call_tool(table, "build_map", {"brief": DESERT_BRIEF})
    result: ToolResult = wait_for_build(table, str(started.data["build_id"]), DESERT_TIMEOUT_SECONDS)
    assert result.data["status"] == "finished", result.data
    assert len(result.images) == 1
    built: dict[str, object] = cast(dict[str, object], result.data["brief_as_built"])
    document: MapDocument = MapDocument.open(Path(str(result.data["working_path"])))
    provider: TemplateProvider = headless.provider_for(document, game)
    bounds: tuple[Point, Point] | None = document.playable_bounds()
    assert bounds is not None
    (left, bottom), (right, top) = bounds
    for marker_name in (ENTRY_NAME, DEFENDER_NAME):
        positions: list[tuple[float, float, float]] = [
            placed.position for placed in document.objects
            if provider.type_name(placed).casefold() == marker_name.casefold()
        ]
        assert positions, f"Missing {marker_name}"
        assert all(left <= horizontal <= right and bottom <= vertical <= top
                   for horizontal, vertical, _ in positions), (marker_name, positions, bounds)
    assert fields.read_value(document, "map.planet_name") == built["planet_tag"]
    assert fields.read_value(document, "map.name") == built["map_name"]
    style: MapDocument = MapDocument.from_bytes(reference.stock_context(game).data.read(str(built["style_map"])),
                                                persist_cache=False)
    assert set(filter(None, document.layer_names)) == set(filter(None, style.layer_names))
    scorecard: list[dict[str, object]] = cast(list[dict[str, object]], result.data["scorecard"])
    assert [row["layer"] for row in scorecard] == list(LAYER_NAMES)
    for row in scorecard:
        assert row["status"] == ("short_of_bar" if row["failing"] else "passed")
    assert len(result.summary + "\n" + json.dumps(result.data)) < REPLY_BUDGET_CHARACTERS
