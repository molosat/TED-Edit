"""Live lifecycle routing uses the editor and injected endpoints, never user settings."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import pytest
from PySide6.QtWidgets import QApplication

from tededit.agent.background import GameFolders
from tededit.agent.bridge_protocol import CLOSED_MAP, LIVE_UNAVAILABLE
from tededit.agent.live import LiveSession
from tededit.agent.registry import AgentToolError
from tededit.agent.results import ToolResult
from tededit.agent.sessions import Session, SessionTable
from tededit.agent.tools_sessions import close_map, new_land_map, new_space_map, open_map, save_map_as
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow

from test_ui_agent_bridge import app, fake_3d, make_window, bridge_window, worker, finish  # noqa: F401


def test_missing_endpoint_is_actionable(tmp_path: Path) -> None:
    with pytest.raises(AgentToolError, match=LIVE_UNAVAILABLE):
        LiveSession(tmp_path)


def test_attach_current_map_and_save_copy(app: QApplication, bridge_window: MainWindow,
    worker: ThreadPoolExecutor, tmp_path: Path) -> None:
    table: SessionTable = SessionTable(GameFolders, bridge_directory=bridge_window.agent_bridge.directory)
    opened: ToolResult = finish(app, worker.submit(open_map, table, {"mode": "live"}))
    session: Session = table.get(opened.data["session"])
    assert session.mode == "live" and session.path is None
    bridge_window.document.set_field("map.name", None, "Live save")
    target: Path = tmp_path / "copy.ted"
    saved: ToolResult = finish(app, worker.submit(save_map_as, table, {"unreviewed_reason": "Live save regression test", "session": session.session_id, "path": str(target)}))
    assert saved.data["written"] and target.exists()
    assert saved.data["session"] == session.session_id and saved.data["mode"] == "live"
    session.close()


@pytest.mark.parametrize("kind", ["land", "space"])
def test_new_live_maps(app: QApplication, bridge_window: MainWindow,
    worker: ThreadPoolExecutor, kind: str) -> None:
    table: SessionTable = SessionTable(GameFolders, bridge_directory=bridge_window.agent_bridge.directory)
    opener: Callable[[SessionTable, dict[str, object]], ToolResult] = new_land_map if kind == "land" else new_space_map
    arguments: dict[str, object] = ({"mode": "live", "width_patches": 1, "height_patches": 1}
        if kind == "land" else {"mode": "live", "width": 10000, "height": 8000})
    result: ToolResult = finish(app, worker.submit(opener, table, arguments))
    assert bridge_window.document.kind == kind
    table.close(result.data["session"])


def test_live_path_open_uses_normal_unsaved_gate(app: QApplication, bridge_window: MainWindow,
    worker: ThreadPoolExecutor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target: Path = tmp_path / "other.ted"
    MapDocument.new("land", patches="1x1", persist_cache=False).save_copy(target)
    previous: MapDocument = bridge_window.document
    asked: list[bool] = []

    def refuse() -> bool:
        asked.append(True)
        return False

    monkeypatch.setattr(bridge_window, "_confirm_unsaved", refuse)
    future: Future[LiveSession] = worker.submit(LiveSession, bridge_window.agent_bridge.directory, path=target)
    with pytest.raises(AgentToolError, match="cancelled"):
        finish(app, future)
    assert asked == [True]
    assert bridge_window.document is previous


def test_bridge_quit_refuses_next_call(app: QApplication, bridge_window: MainWindow,
    worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch) -> None:
    session: LiveSession = finish(app, worker.submit(LiveSession, bridge_window.agent_bridge.directory))
    monkeypatch.setattr(bridge_window, "_confirm_unsaved", lambda: True)
    assert bridge_window.close()
    future: Future[ToolResult] = worker.submit(session.call, "map_summary", {})
    with pytest.raises(AgentToolError, match=CLOSED_MAP):
        finish(app, future)
    session.close()


def test_lighting_save_policy_survives_between_live_calls(app: QApplication, bridge_window: MainWindow,
    worker: ThreadPoolExecutor) -> None:
    session: LiveSession = finish(app, worker.submit(LiveSession, bridge_window.agent_bridge.directory))
    result: ToolResult = finish(app, worker.submit(session.call, "bake_lighting", {"on": True}))
    assert result.data["recompute_lighting"]
    assert any(options.recompute_lighting for options in bridge_window.agent_bridge._save_options.values())
    session.close()


@pytest.mark.parametrize("decision", ["is_open", "require_available", "open_background"])
def test_editor_save_as_refreshes_live_writer_exclusion(app: QApplication, bridge_window: MainWindow,
    worker: ThreadPoolExecutor, tmp_path: Path, decision: str) -> None:
    table: SessionTable = SessionTable(lambda: GameFolders(None, None),
                                       bridge_directory=bridge_window.agent_bridge.directory)
    session: Session = finish(app, worker.submit(table.open_live))
    target: Path = tmp_path / "editor-save-as.ted"
    bridge_window.document.save_copy(target)
    try:
        if decision == "is_open":
            assert finish(app, worker.submit(table.is_open, target)) == "live"
        else:
            with pytest.raises(AgentToolError, match="already open in live"):
                finish(app, worker.submit(getattr(table, decision), target))
        assert session.path == target
    finally:
        table.close(session.session_id)


def test_live_close_is_tracked_and_preserves_editor_document(app: QApplication,
    bridge_window: MainWindow, worker: ThreadPoolExecutor) -> None:
    table: SessionTable = SessionTable(GameFolders, bridge_directory=bridge_window.agent_bridge.directory)
    session: Session = finish(app, worker.submit(table.open_live))
    previous: MapDocument = bridge_window.document
    started: list[str] = []
    bridge_window.agent_bridge.agent_call_started.connect(started.append)
    finish(app, worker.submit(close_map, table, {"session": session.session_id}))
    assert started == ["Close"]
    assert session.session_id not in table.sessions
    assert bridge_window.document is previous
    assert bridge_window.agent_bridge._pending is None



@pytest.mark.parametrize("save_as", [False, True])
def test_live_review_gate_and_escape(app: QApplication, bridge_window: MainWindow,
    worker: ThreadPoolExecutor, tmp_path: Path, save_as: bool) -> None:
    document: MapDocument = bridge_window.document
    document.set_field("map.name", None, "Live review")
    original: Path = tmp_path / "original.ted"
    document.save_copy(original)
    session: LiveSession = finish(app, worker.submit(LiveSession, bridge_window.agent_bridge.directory))
    arguments: dict[str, object] = {"path": str(tmp_path / "copy.ted")} if save_as else {}
    operation: str = "save_map_as" if save_as else "save_map"
    try:
        with pytest.raises(AgentToolError, match="after the last edit"):
            finish(app, worker.submit(session.call, operation, arguments))
        rows: list[dict[str, object]] = [{"view_label": "base", "reference_shows": "Clearing",
            "mine_shows": "Base", "worst_defect": "none", "score": 4, "layer": "gameplay"}]
        finish(app, worker.submit(session.call, "record_review", {"rows": rows}))
        saved: ToolResult = finish(app, worker.submit(session.call, operation, arguments))
        assert saved.data["written"] or Path(saved.data["path"]).exists()
        document.set_field("map.name", None, "GUI edit after review")
        with pytest.raises(AgentToolError, match="after the last edit"):
            finish(app, worker.submit(session.call, operation, arguments))
        escaped: ToolResult = finish(app, worker.submit(session.call, operation,
            {**arguments, "unreviewed_reason": "Human draft"}))
        assert escaped.data["unreviewed_reason"] == "Human draft"
        document.set_field("map.name", None, "")
        with pytest.raises(AgentToolError, match="map.name"):
            finish(app, worker.submit(session.call, operation,
                {**arguments, "unreviewed_reason": "Human draft"}))
    finally:
        session.close()
