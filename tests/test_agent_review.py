"""Review evidence validation and agent save gates; all writes stay in test directories."""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from gameplay_helpers import gameplay_map, provider_for, record

from tededit import gameplay
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool, tools_review
from tededit.document import MapDocument
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.registry import TOOLS
from tededit.agent.server import call_tool
from tededit.agent.sessions import SessionTable
from tededit.agent.tools_review import ensure_review_state

PASS_SCORE = 4
LOW_SCORE = 3
DRESSING_GATE = tools_review.GateResult("base_dressing_density", 0.0, "dressing", tools_review.CENSUS_GATE_SOURCE, False)


def review_rows(score: int = PASS_SCORE, defect: str = "none") -> list[dict[str, object]]:
    return [{"view_label": "base 1", "reference_shows": "A framed base clearing",
             "mine_shows": "Structures and an approach road", "worst_defect": defect, "score": score,
             "layer": "dressing"}]


@pytest.fixture
def session() -> BackgroundSession:
    table: SessionTable = SessionTable(GameFolders)
    background: BackgroundSession = cast(BackgroundSession, table.new_background("land", {"width": 1, "height": 1}))
    background.context.document.set_field("map.name", None, "Review gate test")
    return background


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("is_campaign", [False, True], ids=["skirmish", "gc_land"])
def test_check_map_omits_c5_on_gc_land(is_campaign: bool, full: bool) -> None:
    entry_position_world: tuple[float, float, float] = (100., 100., 0.)
    markers: list[bytes] = [record(1, gameplay.ENTRY_NAME, entry_position_world)] if is_campaign else []
    document: MapDocument = gameplay_map(markers)
    context: AgentContext = AgentContext(document, None, provider_for(document))
    result: ToolResult = run_tool(context, "check_map", {"full": full})
    findings: list[dict[str, object]] = cast(list[dict[str, object]], result.data["findings"])
    has_c5: bool = any(finding["rule"] == "C5" for finding in findings)
    assert has_c5 == (not is_campaign)


@pytest.mark.parametrize("row_change", [
    {"score": 0}, {"score": 6}, {"score": True}, {"score": 4.0},
    {"worst_defect": "looks bad"}, {"view_label": " "}, {"reference_shows": ""}, {"mine_shows": " "},
    {"extra": "unexpected"},
])
def test_review_validation(session: BackgroundSession, row_change: dict[str, object]) -> None:
    rows: list[dict[str, object]] = review_rows()
    rows[0].update(row_change)
    with pytest.raises(AgentToolError):
        session.call("record_review", {"rows": rows})
    assert not ensure_review_state(session.context.document).records


@pytest.mark.parametrize("rows", [[], [{"view_label": "base"}], review_rows() * 2])
def test_review_requires_complete_distinct_rows(session: BackgroundSession, rows: list[dict[str, object]]) -> None:
    with pytest.raises(AgentToolError):
        session.call("record_review", {"rows": rows})


@pytest.mark.parametrize("save_as", [False, True])
@pytest.mark.parametrize("gate", ["missing", "stale", "low", "name"])
def test_save_gates_write_nothing(session: BackgroundSession, tmp_path: Path, save_as: bool, gate: str) -> None:
    document: MapDocument = session.context.document
    original: Path = tmp_path / "original.ted"
    document.save_copy(original)
    rows: list[dict[str, object]] = review_rows()
    if gate == "low":
        # Only a low score backed by a failing gate on its layer blocks the save (tests/test_agent_review_layers.py).
        tools_review.remember_gates(document, tools_review.CENSUS_GATE_SOURCE, (DRESSING_GATE,))
        rows = review_rows(LOW_SCORE, "bare base plate")
        rows[0].update(gate_metric=DRESSING_GATE.metric, gate_value=DRESSING_GATE.value)
    if gate != "missing":
        session.call("record_review", {"rows": rows})
    if gate == "stale":
        document.set_field("map.name", None, "Edited after review")
    if gate == "name":
        document.set_field("map.name", None, " ")
    before: dict[str, bytes] = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    table: SessionTable = SessionTable(GameFolders)
    table.sessions[session.session_id] = session
    arguments: dict[str, object] = {"session": session.session_id}
    if save_as:
        arguments["path"] = str(tmp_path / "refused.ted")
    messages: dict[str, str] = {"missing": "after the last edit", "stale": "after the last edit",
        "low": f"below {tools_review.MIN_SAVE_SCORE}", "name": "map.name"}
    with pytest.raises(AgentToolError, match=messages[gate]):
        call_tool(table, "save_map_as" if save_as else "save_map", arguments)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("save_as", [False, True])
def test_good_review_and_escape(session: BackgroundSession, tmp_path: Path, save_as: bool) -> None:
    table: SessionTable = SessionTable(GameFolders)
    table.sessions[session.session_id] = session
    document: MapDocument = session.context.document
    document.save_copy(tmp_path / "original.ted")
    arguments: dict[str, object] = {"session": session.session_id}
    if save_as:
        arguments["path"] = str(tmp_path / "copy.ted")
    operation: str = "save_map_as" if save_as else "save_map"
    session.call("record_review", {"rows": review_rows()})
    generation: int = ensure_review_state(document).edit_generation
    call_tool(table, operation, arguments)
    call_tool(table, operation, arguments)
    assert ensure_review_state(document).edit_generation == generation
    document.set_field("map.name", None, "Needs a new review")
    result: ToolResult = call_tool(table, operation, {**arguments, "unreviewed_reason": "Human requested a draft"})
    assert result.data["unreviewed_reason"] == "Human requested a draft"


@pytest.mark.parametrize("reason", ["", " ", 1])
def test_invalid_escape(session: BackgroundSession, tmp_path: Path, reason: object) -> None:
    with pytest.raises(AgentToolError, match="unreviewed_reason"):
        run_tool(session.context, "save_reviewed_map", {"path": str(tmp_path / "copy.ted"), "unreviewed_reason": reason})
    assert not list(tmp_path.iterdir())


def test_escape_does_not_bypass_name(session: BackgroundSession, tmp_path: Path) -> None:
    session.context.document.set_field("map.name", None, "")
    with pytest.raises(AgentToolError, match="map.name"):
        run_tool(session.context, "save_reviewed_map", {"path": str(tmp_path / "copy.ted"),
                                                       "unreviewed_reason": "Draft"})
    assert not list(tmp_path.iterdir())


def test_review_records_generation_and_undo_invalidates(session: BackgroundSession) -> None:
    first: ToolResult = session.call("record_review", {"rows": review_rows(defect="ring road")})
    session.call("record_review", {"rows": review_rows(defect="ring road")})
    document: MapDocument = session.context.document
    assert document.undo()
    latest: ToolResult = session.call("record_review", {"rows": review_rows()})
    assert latest.data["edit_generation"] > first.data["edit_generation"]
    assert first.data["rows"][0]["worst_defect"] == "ring road"
    assert len(ensure_review_state(document).records) == 3


def test_review_survives_first_save_of_reopened_map(session: BackgroundSession, tmp_path: Path) -> None:
    target: Path = tmp_path / "named.ted"
    session.context.document.save_copy(target)
    table: SessionTable = SessionTable(GameFolders)
    reopened: BackgroundSession = cast(BackgroundSession, table.open_background(target))
    reopened.call("record_review", {"rows": review_rows()})
    generation: int = ensure_review_state(reopened.context.document).edit_generation
    arguments: dict[str, object] = {"session": reopened.session_id}
    call_tool(table, "save_map", arguments)
    call_tool(table, "save_map", arguments)
    assert ensure_review_state(reopened.context.document).edit_generation == generation


def test_stretched_cliff_texture_names_the_cliff_facing_pass() -> None:
    """the defect named no tool that lays cliffs by facing, so the agent hand-painted polygons on channel walls."""
    assert "paint_cliff_facings" in tools_review.REVIEW_DEFECT_FIX_TOOLS["stretched cliff texture"]
    assert "paint_cliff_facings" in TOOLS
