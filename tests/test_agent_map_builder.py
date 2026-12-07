"""Exercise the background GC build and review handoff through the MCP tool dispatcher."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from math import dist
from pathlib import Path
from threading import Event
from typing import cast

import pytest

from tededit import fields, gamedata, headless
from tededit.agent import (
    AgentContext, AgentToolError, ToolResult, census, layer_profiles, map_brief, map_builder, reference, run_tool,
)
from tededit.agent.background import GameFolders
from tededit.agent.base_build_pads import BUILD_PAD_STRUCTURE_CLEARANCE_WORLD
from tededit.agent.bridge_protocol import endpoint_directory
from tededit.agent.gc_layout import GcArrangementProfile, measure_gc_arrangement
from tededit.agent.gc_skeleton import DEFENDER_NAME, ENTRY_NAME, GcSkeleton
from tededit.agent.map_builder import MAX_LAYER_NOTES
from tededit.agent.map_brief import (
    BRIEF_INPUT_SCHEMA, GAMEPLAY_LAYOUT_PREFIXES, LAYER_NAMES, ResolvedBrief, parse_brief,
)
from tededit.agent.map_layers import FailingMeasure, LayerOutcome
from tededit.agent.results import REPLY_BUDGET_CHARACTERS, RenderedImage
from tededit.agent.server import call_tool, tool_schema
from tededit.agent.sessions import SessionTable
from tededit.document import MapDocument
from tededit.gameplay import GC_MARKER_TYPES, REINFORCEMENT_CAP_TYPES, REINFORCEMENT_PREFIX
from tededit.agent.authoring.sites import Point
from tededit.templates import TemplateProvider, XmlCatalogue
from editing_helpers import object_map, retype_provider
from test_agent_objects import SCATTER_ARGUMENTS
from test_agent_terrain_w7 import configured_game_root

STYLE_MAP = "DATA/ART/MAPS/_LAND_PLANET_TATOOINE_02.TED"
DESERT_REINFORCEMENT_COUNT = 3
DESERT_BRIEF: dict[str, object] = {
    "map_type": "gc_land", "family": "arid", "features": [{"kind": "canyon"}],
    "gameplay": {"reinforcement_points": DESERT_REINFORCEMENT_COUNT},
}
STUB_SIDE_PATCHES = 4
STUB_TIMEOUT_SECONDS = 10
POLL_INTERVAL_SECONDS = 0.02
DESERT_TIMEOUT_SECONDS = 1800
LONG_NOTE_CHARACTERS = REPLY_BUDGET_CHARACTERS
RIM_FAILURE = FailingMeasure("rim_rise_world_units", 40.0, None, 20.0)
COURSE_NOTE = "canyon could not fit centre; used the nearest valid course."
GAMEPLAY_NOTES = (*(f"Arrangement fallback {index}" for index in range(MAX_LAYER_NOTES)),
                  "placed 2 of 4 turbolaser: no standable ground for the rest")
CAMPAIGN_WARNING: dict[str, object] = {
    "rule": "C15", "title": "Campaign markers", "severity": "warning",
    "message": "Reinforcement marker needs a cap type", "position": None, "objectids": [],
}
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
        if layer == "gameplay":
            return replace(outcome, notes=GAMEPLAY_NOTES)
        return outcome

    def plan_skeleton(_document: MapDocument, _resolved: ResolvedBrief,
                      _rows: list[Mapping[str, object]]) -> GcSkeleton:
        assert calls == ["frame"]
        return SKELETON

    def run_with_campaign_warning(context: AgentContext, name: str, arguments: dict[str, object]) -> ToolResult:
        result: ToolResult = run_tool(context, name, arguments)
        if name == "check_map":
            result.data["findings"].append(CAMPAIGN_WARNING)
        return result

    monkeypatch.setattr(map_builder, "run_layer", hold_frame)
    monkeypatch.setattr(map_builder, "plan_brief_skeleton", plan_skeleton)
    monkeypatch.setattr(map_builder, "run_tool", run_with_campaign_warning)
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
    assert next(row for row in scorecard if row["layer"] == "gameplay")["notes"] == list(GAMEPLAY_NOTES)
    assert finished.data["check_map"]["campaign_findings"] == [CAMPAIGN_WARNING]
    assert CAMPAIGN_WARNING not in finished.data["check_map"]["errors"]
    assert finished.data["brief_as_built"]["seeds_used"]["water"] == [1]
    path: Path = Path(str(finished.data["working_path"]))
    assert path.parent == endpoint_directory() / "maps"
    assert path.stem != "Desert draft"
    assert path.is_file()
    assert call_tool(stub_table, "map_summary", {"session": session}).data["kind"] == "land"
    with pytest.raises(AgentToolError, match="record_review"):
        call_tool(stub_table, "save_map_as", {"session": session, "path": str(path.with_name("Desert draft.ted"))})


def test_second_build_refused_while_running(stub_table: SessionTable, monkeypatch: pytest.MonkeyPatch) -> None:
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


@pytest.mark.parametrize("cluster_count", (0, 1))
def test_scatter_exclusion_zones_keep_dressing_clear(cluster_count: int) -> None:
    document: MapDocument = object_map()
    context: AgentContext = AgentContext(document, None, retype_provider(document))
    arguments: dict[str, object] = {**SCATTER_ARGUMENTS, "cluster_count": cluster_count}
    original: ToolResult = run_tool(context, "scatter_objects", arguments)
    marker_pos: list[float] = list(document.object(original.data["ids"][0]).position[:2])
    assert document.undo()

    protected: ToolResult = run_tool(context, "scatter_objects", {
        **arguments, "exclusion_zones": {"centres": [marker_pos], "radius_world": BUILD_PAD_STRUCTURE_CLEARANCE_WORLD},
    })
    assert protected.data["ids"]
    for object_id in protected.data["ids"]:
        assert dist(document.object(object_id).position[:2], marker_pos) >= BUILD_PAD_STRUCTURE_CLEARANCE_WORLD


def _patch_desert_pool(game: headless.Game, monkeypatch: pytest.MonkeyPatch) -> list[census.CensusRow]:
    # Describe a single real reference so every build subprocess can start with an isolated cache.
    rows: list[census.CensusRow] = [census.describe_map(reference.stock_context(game), STYLE_MAP)]
    monkeypatch.setattr(layer_profiles, "read_pool_rows", lambda _game, _role: rows)
    monkeypatch.setattr(map_brief, "read_pool_rows", layer_profiles.read_pool_rows)
    monkeypatch.setattr(map_builder, "read_pool_rows", layer_profiles.read_pool_rows)
    monkeypatch.setattr(census, "build_census", lambda *_arguments, **_options: census.CensusBuild(rows))
    return rows


def _assert_gameplay_counts(counts: Counter[str], profile: GcArrangementProfile, notes: list[str]) -> None:
    brief_counts: Mapping[str, int] = parse_brief(DESERT_BRIEF).gameplay
    for kind, measured in profile.kinds.items():
        type_name: str = GC_MARKER_TYPES[kind].casefold()
        placed: int = counts[type_name]
        if any(f" {kind.replace('_', ' ')}:" in note and " of " in note for note in notes):
            continue
        brief_key: str | None = next((key for key, prefix in GAMEPLAY_LAYOUT_PREFIXES.items()
                                     if prefix == type_name), None)
        if brief_key is not None and brief_key in brief_counts:
            assert placed == brief_counts[brief_key], (kind, placed)
        else:
            assert min(measured.counts) <= placed <= max(measured.counts), (kind, placed, measured.counts)


def _assert_marker_clearance(document: MapDocument, provider: TemplateProvider) -> None:
    marker_names: set[str] = {name.casefold() for name in (ENTRY_NAME, *GC_MARKER_TYPES.values(),
                                                        *REINFORCEMENT_CAP_TYPES)}
    markers: list[Point] = []
    props: list[Point] = []
    for placed in document.objects:
        positions: list[Point] = markers if provider.type_name(placed).casefold() in marker_names else props
        positions.append((placed.position[0], placed.position[1]))
    for prop in props:
        assert all(dist(prop, marker) >= BUILD_PAD_STRUCTURE_CLEARANCE_WORLD for marker in markers), prop


@pytest.mark.hang_timeout(DESERT_TIMEOUT_SECONDS)
def test_desert_brief_builds_a_playable_campaign_map(monkeypatch: pytest.MonkeyPatch) -> None:
    game_root: Path = configured_game_root()
    table: SessionTable = SessionTable(lambda: GameFolders(game_root))
    game: headless.Game | None = table.configured_game()
    assert game is not None
    rows: list[census.CensusRow] = _patch_desert_pool(game, monkeypatch)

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
    # The campaign layers this milestone adds must never refuse a tool, whatever the layer or tool name.
    for row in scorecard:
        if row["layer"] not in ("gameplay", "routes"):
            continue
        failures: list[dict[str, object]] = cast(list[dict[str, object]], row["failing"])
        assert not any(str(failure["metric"]).endswith("_refused") for failure in failures), row
    counts: Counter[str] = Counter(provider.type_name(placed).casefold() for placed in document.objects)
    assert counts[ENTRY_NAME.casefold()] == 1
    caps: set[str] = {name.casefold() for name in REINFORCEMENT_CAP_TYPES}
    reinforcements: set[str] = {name for name in counts if name.startswith(REINFORCEMENT_PREFIX.casefold())}
    assert reinforcements <= caps
    gameplay_notes: list[str] = cast(list[str], next(row["notes"] for row in scorecard if row["layer"] == "gameplay"))
    if not any(" reinforcement point:" in note and " of " in note for note in gameplay_notes):
        assert sum(counts[name] for name in reinforcements) == DESERT_REINFORCEMENT_COUNT
    _assert_gameplay_counts(counts, measure_gc_arrangement([("arid", rows)]), gameplay_notes)
    checked: ToolResult = call_tool(table, "check_map", {"session": result.data["session"]})
    campaign_errors: list[dict[str, object]] = [
        finding for finding in checked.data["findings"]
        if finding["rule"] in ("C13", "C14") and finding["severity"] == "error"
    ]
    assert not campaign_errors, [finding["message"] for finding in campaign_errors]
    _assert_marker_clearance(document, provider)
    assert len(result.summary + "\n" + json.dumps(result.data)) < REPLY_BUDGET_CHARACTERS
