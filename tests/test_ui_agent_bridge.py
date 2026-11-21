"""Authenticated live editor calls, cancellation and stale snapshot protection."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from threading import Event, get_ident
from time import monotonic
from typing import TypeVar

import numpy as np
import pytest
from PySide6.QtCore import QObject, QRect, QThread, Signal
from PySide6.QtNetwork import QLocalSocket
from PySide6.QtWidgets import QApplication, QWidget
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt

from tededit.agent.bridge_protocol import CHANGED_MAP, CLOSED_MAP, LineDecoder, encode_frame
from tededit.agent.live import LiveSession
from tededit.agent.registry import TOOLS, AgentContext, AgentToolError, ToolSpec
from tededit.agent.results import ToolResult
from tededit.document import MapDocument
from tededit.ui.agent_bridge import AgentBridge, PendingCall
from tededit.ui.agent_indicator import AgentIndicator
from tededit.ui.main_window import MainWindow
from tededit.scripting import _write_plane

from test_ui_shells import app, fake_3d, make_window  # noqa: F401
from test_agent_reference import reference_context as reference_context

WAIT_TIMEOUT_SECONDS = 10.0
CALL_WORKERS = 1
LAYOUT_SETTLE_MS = 50
URBAN_TEXTURE_NAME = "w_urban_asphalt"
URBAN_PLAYER_COUNT = 4
PRESET_SUN_INTENSITY_RATIO = 0.5
SPACE_WIDTH_WORLD = 10000
SPACE_HEIGHT_WORLD = 8000
MIRROR_SOURCE_HEIGHT_RAW = 100
CENSUS_UNSAVED_HEIGHT_RAW = 1000
CENSUS_LAND_COMPARISON_COUNT = 4
T = TypeVar("T")


class MemoryConnection(QLocalSocket):
    """Exercise dispatch and framing when the worker sandbox denies named pipes."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.replies: Queue[bytes] = Queue()

    def write(self, payload: bytes) -> int:
        self.replies.put(payload)
        return len(payload)

    def flush(self) -> bool:
        return True

    def abort(self) -> None:
        self.replies.put(b"")
        self.disconnected.emit()

    def disconnectFromServer(self) -> None:
        self.abort()

    def deleteLater(self) -> None:
        # Pending replies must remain readable until the blocking client sees EOF.
        return None


class MemoryTransport(QObject):
    # The client's worker emits a request; Qt delivers it to the GUI thread.
    request_received = Signal(object)
    # Stream owners announce closure; the GUI thread releases socket state.
    connection_closed = Signal(object)

    def __init__(self, bridge: AgentBridge) -> None:
        super().__init__(bridge)
        self.bridge: AgentBridge = bridge
        self.request_received.connect(self._on_client_request_received)
        self.connection_closed.connect(self._on_client_connection_closed)

    def _on_client_connection_closed(self, connection: MemoryConnection) -> None:
        connection.abort()

    def _on_client_request_received(self, payload: tuple[MemoryConnection, bytes]) -> None:
        connection: MemoryConnection
        encoded: bytes
        connection, encoded = payload
        if connection not in self.bridge._decoders:
            connection.setParent(self)
            self.bridge._decoders[connection] = LineDecoder()
            connection.disconnected.connect(self.bridge._on_socket_disconnected)
        for request in self.bridge._decoders[connection].feed(encoded):
            self.bridge._dispatch(connection, request)

    def open_stream(self, path: str, mode: str, buffering: int) -> MemoryStream:
        connection: MemoryConnection = MemoryConnection()
        connection.moveToThread(self.thread())
        return MemoryStream(self, connection)


class MemoryStream:
    def __init__(self, transport: MemoryTransport, connection: MemoryConnection) -> None:
        self.transport: MemoryTransport = transport
        self.connection: MemoryConnection = connection

    def write(self, payload: bytes) -> int:
        self.transport.request_received.emit((self.connection, payload))
        return len(payload)

    def read(self, size: int) -> bytes:
        return self.connection.replies.get(timeout=WAIT_TIMEOUT_SECONDS)

    def close(self) -> None:
        self.transport.connection_closed.emit(self.connection)


def spin_until(app: QApplication, predicate: Callable[[], bool]) -> None:
    deadline: float = monotonic() + WAIT_TIMEOUT_SECONDS
    while not predicate():
        app.processEvents()
        if monotonic() > deadline:
            pytest.fail("Timed out waiting for agent bridge")


@pytest.fixture
def worker() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(max_workers=CALL_WORKERS) as executor:
        yield executor


def finish(app: QApplication, future: Future[T]) -> T:
    spin_until(app, future.done)
    return future.result()


@pytest.fixture
def bridge_window(make_window: Callable[[], MainWindow], tmp_path: Path,
                  monkeypatch: pytest.MonkeyPatch) -> Iterator[MainWindow]:
    window: MainWindow = make_window()
    window.show_document(MapDocument.new("land", patches="1x1", persist_cache=False))
    window.agent_bridge = AgentBridge(window, tmp_path)
    window._register_agent_bridge_handlers()
    window.set_agent_bridge(True)
    if not window.agent_bridge.server.isListening():
        assert "Access is denied" in window.agent_bridge.server.errorString()
        from tededit.agent import live

        # Keep the real transport test below; only editor logic uses this fallback.
        transport: MemoryTransport = MemoryTransport(window.agent_bridge)
        monkeypatch.setattr(window.agent_bridge.server, "listen", lambda pipe: True)
        monkeypatch.setattr(window.agent_bridge.server, "isListening", lambda: bool(window.agent_bridge.token))
        monkeypatch.setattr(window.agent_bridge.server, "close", lambda: setattr(window.agent_bridge, "token", ""))
        monkeypatch.setattr(live, "open", transport.open_stream, raising=False)
        window._memory_transport: MemoryTransport = transport
        window.agent_bridge.token = ""
        window.set_agent_bridge(True)
    yield window
    window.agent_bridge.stop()


@pytest.fixture
def client(app: QApplication, bridge_window: MainWindow, worker: ThreadPoolExecutor) -> Iterator[LiveSession]:
    session: LiveSession = finish(app, worker.submit(LiveSession, bridge_window.agent_bridge.directory))
    yield session
    session.close()
    app.processEvents()


@pytest.mark.parametrize("shell", ["modern", "legacy"])
def test_bridge_off_by_default_and_indicator_hidden(
    make_window: Callable[[], MainWindow], shell: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tededit.ui.agent_bridge.endpoint_directory", lambda: tmp_path)
    window: MainWindow = make_window()
    window._replace_shell(shell)
    assert window.agent_bridge is None
    assert not window.settings.value("agentBridge", False, type=bool)
    constructed: AgentBridge = AgentBridge(window)
    assert constructed.directory == tmp_path
    assert not constructed.server.isListening()
    assert not (tmp_path / "agent-bridge.json").exists()
    indicators: list[AgentIndicator] = window.findChildren(AgentIndicator)
    assert indicators and all(indicator.isHidden() for indicator in indicators)


def test_wrong_token_is_refused_and_logged(app: QApplication, bridge_window: MainWindow,
                                          caplog: pytest.LogCaptureFixture) -> None:
    endpoint: dict[str, object] = json.loads(bridge_window.agent_bridge.endpoint_path.read_text())
    encoded: bytes = encode_frame({"token": "wrong", "id": "bad", "op": "hello", "arguments": {}})
    connection: QLocalSocket
    if hasattr(bridge_window, "_memory_transport"):
        connection = MemoryConnection(bridge_window._memory_transport)
        bridge_window._memory_transport._on_client_request_received((connection, encoded))
    else:
        connection = QLocalSocket()
        connection.connectToServer(endpoint["pipe"])
        assert connection.waitForConnected()
        connection.write(encoded)
    replies: list[dict[str, object]] = []
    decoder: LineDecoder = LineDecoder()

    def received() -> bool:
        chunk: bytes = connection.replies.get_nowait() if isinstance(connection, MemoryConnection) else bytes(connection.readAll())
        replies.extend(decoder.feed(chunk))
        return bool(replies)

    spin_until(app, received)
    assert replies == [{"id": "bad", "ok": False, "error": "Invalid agent bridge token"}]
    assert "invalid token" in caplog.text
    assert not bridge_window._agent_connected


@pytest.mark.parametrize("tool,arguments,title", [
    ("sculpt", {"op": "raise", "centre": [100., 100.], "radius": 100., "strength": 10.}, "Sculpt"),
    ("offset_heights", {"delta": 10.}, "Offset heights"),
    ("scale_heights", {"factor": 0., "pivot_height": 10.}, "Scale heights"),
])
@pytest.mark.parametrize("shell", ["modern", "legacy"])
def test_live_call_lands_in_editor_undo_history(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, shell: str,
    tool: str, arguments: dict[str, object], title: str) -> None:
    bridge_window._replace_shell(shell)
    original: np.ndarray = bridge_window.document.heights.copy()
    result: ToolResult = finish(app, worker.submit(client.call, tool, arguments))
    assert result.data["changed"] > 0
    assert bridge_window.document.history.undo_label == f"Agent: {title}"
    assert any(indicator.isVisible() for indicator in bridge_window.findChildren(AgentIndicator))
    bridge_window.document.history.undo()
    np.testing.assert_array_equal(bridge_window.document.heights, original)


def test_map_closed_mid_session_refuses_next_call(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor) -> None:
    bridge_window.show_document(MapDocument.new("land", patches="1x1", persist_cache=False))
    future: Future[ToolResult] = worker.submit(client.call, "map_summary", {})
    spin_until(app, future.done)
    with pytest.raises(AgentToolError, match=CLOSED_MAP):
        future.result()


@pytest.fixture
def heavy_tool(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[list[Event], list[Event], list[int]]]:
    started: list[Event] = [Event(), Event()]
    released: list[Event] = [Event(), Event()]
    threads: list[int] = []

    def compute(context: AgentContext, arguments: dict[str, object]) -> object:
        index: int = len(threads)
        threads.append(get_ident())
        assert not context.document.heights.flags.writeable
        started[index].set()
        assert released[index].wait(WAIT_TIMEOUT_SECONDS)
        return None

    def commit(context: AgentContext, outcome: object) -> ToolResult:
        assert QThread.currentThread() == QApplication.instance().thread()
        _write_plane(context.document, "heights", [[10]], slice(0, 1), slice(0, 1))
        return ToolResult("Raised", {"changed": 1})

    monkeypatch.setitem(TOOLS, "test_heavy", ToolSpec("test_heavy", "Test heavy", "Test", {
        "type": "object", "additionalProperties": False,
    }, True, lambda context, arguments: commit(context, None), compute, commit))
    yield started, released, threads
    for event in released:
        event.set()


def test_stop_agent_cancels_heavy_call_and_leaves_map_unchanged(app: QApplication,
    bridge_window: MainWindow, client: LiveSession, worker: ThreadPoolExecutor,
    heavy_tool: tuple[list[Event], list[Event], list[int]]) -> None:
    started: list[Event]
    released: list[Event]
    _threads: list[int]
    started, released, _threads = heavy_tool
    original: np.ndarray = bridge_window.document.heights.copy()
    future: Future[ToolResult] = worker.submit(client.call, "test_heavy", {})
    spin_until(app, started[0].is_set)
    indicators: list[AgentIndicator] = bridge_window.findChildren(AgentIndicator)
    QTest.mouseClick(next(indicator for indicator in indicators if indicator.isVisible()).stop_button,
                     Qt.MouseButton.LeftButton)
    released[0].set()
    spin_until(app, future.done)
    with pytest.raises(AgentToolError):
        future.result()
    np.testing.assert_array_equal(bridge_window.document.heights, original)
    assert not bridge_window.document.history.labels
    assert not bridge_window.agent_bridge.server.isListening()
    assert not bridge_window.agent_bridge.endpoint_path.exists()
    assert not bridge_window.settings.value("agentBridge", True, type=bool)
    assert all(indicator.isHidden() for indicator in indicators)


def test_user_edit_during_compute_recomputes_then_refuses(app: QApplication,
    bridge_window: MainWindow, client: LiveSession, worker: ThreadPoolExecutor,
    heavy_tool: tuple[list[Event], list[Event], list[int]]) -> None:
    started: list[Event]
    released: list[Event]
    threads: list[int]
    started, released, threads = heavy_tool
    future: Future[ToolResult] = worker.submit(client.call, "test_heavy", {})
    for index in range(len(started)):
        spin_until(app, started[index].is_set)
        _write_plane(bridge_window.document, "heights", [[index + 1]], slice(0, 1), slice(0, 1))
        released[index].set()
    spin_until(app, future.done)
    with pytest.raises(AgentToolError, match=CHANGED_MAP):
        future.result()
    assert len(threads) == len(started)
    assert all(thread != get_ident() for thread in threads)
    assert bridge_window.document.heights[0, 0] == len(started)
    assert not any(label.startswith("Agent:") for label in bridge_window.document.history.labels)


def test_one_user_edit_recomputes_and_commits(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor,
    heavy_tool: tuple[list[Event], list[Event], list[int]]) -> None:
    started: list[Event]
    released: list[Event]
    threads: list[int]
    started, released, threads = heavy_tool
    future: Future[ToolResult] = worker.submit(client.call, "test_heavy", {})
    spin_until(app, started[0].is_set)
    _write_plane(bridge_window.document, "heights", [[1]], slice(0, 1), slice(0, 1))
    released[0].set()
    spin_until(app, started[1].is_set)
    released[1].set()
    assert finish(app, future).data["changed"] == 1
    assert len(threads) == len(started)
    assert bridge_window.document.history.undo_label == "Agent: Test heavy"
    bridge_window.document.history.undo()
    assert bridge_window.document.heights[0, 0] == 1


def test_map_replaced_during_compute_never_changes_replacement(app: QApplication,
    bridge_window: MainWindow, client: LiveSession, worker: ThreadPoolExecutor,
    heavy_tool: tuple[list[Event], list[Event], list[int]]) -> None:
    started: list[Event]
    released: list[Event]
    threads: list[int]
    started, released, threads = heavy_tool
    future: Future[ToolResult] = worker.submit(client.call, "test_heavy", {})
    spin_until(app, started[0].is_set)
    replacement: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    bridge_window.show_document(replacement)
    released[0].set()
    with pytest.raises(AgentToolError, match=CLOSED_MAP):
        finish(app, future)
    assert not replacement.history.labels
    assert len(threads) == 1


def test_stop_inside_commit_rolls_back_agent_step(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch) -> None:
    original: np.ndarray = bridge_window.document.heights.copy()

    def commit_and_stop(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        assert QThread.currentThread() == app.thread()
        _write_plane(context.document, "heights", [[10]], slice(0, 1), slice(0, 1))
        indicator: AgentIndicator = next(indicator for indicator in bridge_window.findChildren(AgentIndicator)
                                           if indicator.isVisible())
        QTest.mouseClick(indicator.stop_button, Qt.MouseButton.LeftButton)
        return ToolResult("Changed", {"changed": 1})

    monkeypatch.setitem(TOOLS, "test_stop_commit", ToolSpec("test_stop_commit", "Stop commit", "Test", {
        "type": "object", "additionalProperties": False,
    }, True, commit_and_stop))
    future: Future[ToolResult] = worker.submit(client.call, "test_stop_commit", {})
    with pytest.raises(AgentToolError):
        finish(app, future)
    np.testing.assert_array_equal(bridge_window.document.heights, original)
    assert not bridge_window.document.history.labels


def test_real_erosion_preview_commits_on_original_document(app: QApplication,
    bridge_window: MainWindow, client: LiveSession, worker: ThreadPoolExecutor) -> None:
    _write_plane(bridge_window.document, "heights", [[1000]], slice(1, 2), slice(1, 2))
    original: np.ndarray = bridge_window.document.heights.copy()
    result: ToolResult = finish(app, worker.submit(client.call, "erode", {"preset": "thermal", "iterations": 1}))
    assert result.data["changed"] > 0
    assert bridge_window.document.history.undo_label == "Agent: Erode"
    bridge_window.document.history.undo()
    np.testing.assert_array_equal(bridge_window.document.heights, original)


def test_committed_notification_failure_is_a_warning(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor) -> None:
    def listener_failed(_document: MapDocument) -> None:
        raise RuntimeError("test listener failed")

    bridge_window.document.callbacks.append(listener_failed)
    try:
        result: ToolResult = finish(app, worker.submit(client.call, "write_plane", {
            "plane": "heights", "rows": [0, 1], "cols": [0, 1], "values": [[10]],
        }))
    finally:
        bridge_window.document.callbacks.remove(listener_failed)
    assert result.warning == "RuntimeError: test listener failed"
    assert bridge_window.document.history.undo_label == "Agent: Write plane"


def test_real_local_pipe_endpoint(make_window: Callable[[], MainWindow], tmp_path: Path) -> None:
    window: MainWindow = make_window()
    bridge: AgentBridge = AgentBridge(window, tmp_path)
    assert bridge.server.socketOptions() == bridge.server.SocketOption.UserAccessOption
    try:
        bridge.start()
    except AgentToolError as error:
        if "Access is denied" in str(error):
            pytest.skip("This worker sandbox denies Windows named-pipe creation; lead must run outside sandbox")
        raise
    assert bridge.endpoint_path.exists()
    bridge.stop()
    assert not bridge.endpoint_path.exists()


def test_busy_request_keeps_original_call(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor,
    heavy_tool: tuple[list[Event], list[Event], list[int]]) -> None:
    started: list[Event] = heavy_tool[0]
    released: list[Event] = heavy_tool[1]
    with ThreadPoolExecutor(max_workers=CALL_WORKERS) as second_worker:
        second: LiveSession = finish(app, second_worker.submit(LiveSession, bridge_window.agent_bridge.directory))
        future: Future[ToolResult] = worker.submit(client.call, "test_heavy", {})
        spin_until(app, started[0].is_set)
        pending: PendingCall = bridge_window.agent_bridge._pending
        try:
            with pytest.raises(AgentToolError, match="already running"):
                finish(app, second_worker.submit(second.call, "map_summary", {}))
            with pytest.raises(AgentToolError, match="already running"):
                finish(app, second_worker.submit(second.call, "close_map", {}))
            assert bridge_window.agent_bridge._pending is pending
        finally:
            released[0].set()
            second.close()
        assert finish(app, future).data["changed"] == 1


def test_menu_persists_setting_and_restart_rotates_token(bridge_window: MainWindow) -> None:
    old_token: str = bridge_window.agent_bridge.token
    assert bridge_window.agent_bridge_action.isChecked()
    bridge_window.agent_bridge_action.trigger()
    assert not bridge_window.settings.value("agentBridge", True, type=bool)
    assert not bridge_window.agent_bridge.endpoint_path.exists()
    bridge_window.agent_bridge_action.trigger()
    assert bridge_window.settings.value("agentBridge", False, type=bool)
    assert bridge_window.agent_bridge_action.isChecked()
    assert bridge_window.agent_bridge.token != old_token
    assert bridge_window.agent_bridge.endpoint_path.exists()


def test_indicator_returns_after_parked_shell_switches(app: QApplication, bridge_window: MainWindow,
    client: LiveSession) -> None:
    for destination in ("modern", "legacy", "modern", "legacy", "modern"):
        bridge_window.request_interface(destination)
        spin_until(app, lambda: bridge_window.interface_switcher.pending is None)
        indicator: AgentIndicator = (bridge_window.shell.agent_indicator if destination == "modern"
                                     else bridge_window.shell.status.agent_indicator)
        assert indicator.isVisibleTo(bridge_window)
        assert indicator.label.isVisibleTo(bridge_window)
        assert indicator.stop_button.isVisibleTo(bridge_window)


def test_failed_listen_leaves_editor_usable_and_setting_off(bridge_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch) -> None:
    bridge_window.set_agent_bridge(False)

    def refuse_start() -> None:
        raise AgentToolError("Test pipe unavailable")

    monkeypatch.setattr(bridge_window.agent_bridge, "start", refuse_start)
    bridge_window.set_agent_bridge(True)
    assert not bridge_window.agent_bridge_action.isChecked()
    assert not bridge_window.settings.value("agentBridge", True, type=bool)
    assert "Test pipe unavailable" in bridge_window.statusBar().currentMessage()
    assert not bridge_window.agent_bridge.endpoint_path.exists()


def test_disconnect_hides_indicator_without_disabling_bridge(app: QApplication,
    bridge_window: MainWindow, client: LiveSession) -> None:
    client.close()
    spin_until(app, lambda: not bridge_window._agent_connected)
    assert bridge_window.agent_bridge.server.isListening()
    assert bridge_window.settings.value("agentBridge", False, type=bool)
    assert all(indicator.isHidden() for indicator in bridge_window.findChildren(AgentIndicator))


def test_window_close_removes_endpoint_but_preserves_preference(bridge_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bridge_window, "_confirm_unsaved", lambda: True)
    bridge_window.close()
    assert not bridge_window.agent_bridge.endpoint_path.exists()
    assert bridge_window.settings.value("agentBridge", False, type=bool)


@pytest.mark.parametrize("operation", ["open", "new_land_map", "new_space_map"])
@pytest.mark.parametrize("interruption", ["stop", "disconnect", "replace"])
def test_session_prompt_rechecks_request(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path, operation: str, interruption: str) -> None:
    previous: MapDocument = bridge_window.document
    replacement: MapDocument = MapDocument.new("land", patches="1x1", persist_cache=False)
    target: Path = tmp_path / "open.ted"
    previous.save_copy(target)
    arguments: dict[str, object] = {"path": str(target)}
    if operation == "new_land_map":
        arguments = {"width_patches": 1, "height_patches": 1}
    elif operation == "new_space_map":
        arguments = {"width": SPACE_WIDTH_WORLD, "height": SPACE_HEIGHT_WORLD}

    def confirm() -> bool:
        assert bridge_window.agent_bridge._pending is not None
        if interruption == "stop":
            bridge_window.stop_agent()
        elif interruption == "disconnect":
            bridge_window.agent_bridge._pending.socket.abort()
        else:
            bridge_window.show_document(replacement)
        app.processEvents()
        return True

    monkeypatch.setattr(bridge_window, "_confirm_unsaved", confirm)
    with pytest.raises(AgentToolError):
        finish(app, worker.submit(client._request, {"op": operation, "arguments": arguments}))
    assert bridge_window.document is (replacement if interruption == "replace" else previous)


def test_stop_inside_owned_mirror_commit_rolls_back(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = bridge_window.document
    _write_plane(document, "heights", [[MIRROR_SOURCE_HEIGHT_RAW]], slice(1, 2), slice(1, 2))
    original: np.ndarray = document.heights.copy()
    labels: tuple[str, ...] = tuple(document.history.labels)
    apply_plane: Callable[..., object] = document._apply_plane
    stopped = False

    def apply_and_stop(*arguments: object, **keywords: object) -> object:
        nonlocal stopped
        result: object = apply_plane(*arguments, **keywords)
        if not stopped:
            stopped = True
            indicator: AgentIndicator = next(indicator for indicator in bridge_window.findChildren(AgentIndicator)
                                               if indicator.isVisible())
            QTest.mouseClick(indicator.stop_button, Qt.MouseButton.LeftButton)
        return result

    monkeypatch.setattr(document, "_apply_plane", apply_and_stop)
    with pytest.raises(AgentToolError):
        finish(app, worker.submit(client.call, "mirror_half", {"mode": "X", "source": "left"}))
    assert stopped
    np.testing.assert_array_equal(document.heights, original)
    assert tuple(document.history.labels) == labels
    assert not document.history.can_redo


@pytest.mark.parametrize("damage", ["malformed", "replaced", "replaced_during_read", "deleted", "read_error", "unlink_error"])
@pytest.mark.parametrize("action", ["disable", "close"])
def test_endpoint_cleanup_never_interrupts_teardown(bridge_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, damage: str, action: str) -> None:
    bridge: AgentBridge = bridge_window.agent_bridge
    endpoint_path: Path = bridge.endpoint_path
    if damage == "malformed":
        endpoint_path.write_text("{broken", encoding="utf-8")
    elif damage == "replaced":
        endpoint_path.write_text('{"token":"someone else"}', encoding="utf-8")
    elif damage == "deleted":
        endpoint_path.unlink()
    elif damage == "replaced_during_read":
        read_text: Callable[..., str] = Path.read_text

        def replace_during_read(path: Path, *arguments: object, **keywords: object) -> str:
            contents: str = read_text(path, *arguments, **keywords)
            if path == endpoint_path:
                path.write_text('{"token":"someone else"}', encoding="utf-8")
            return contents

        monkeypatch.setattr(Path, "read_text", replace_during_read)
    else:
        original: Callable[..., object] = Path.read_text if damage == "read_error" else Path.unlink

        def fail_endpoint(path: Path, *arguments: object, **keywords: object) -> object:
            if path == endpoint_path:
                raise PermissionError("test endpoint permission")
            return original(path, *arguments, **keywords)

        monkeypatch.setattr(Path, "read_text" if damage == "read_error" else "unlink", fail_endpoint)
    monkeypatch.setattr(bridge_window, "_confirm_unsaved", lambda: True)
    if action == "disable":
        bridge_window.set_agent_bridge(False)
        assert not bridge_window.settings.value("agentBridge", True, type=bool)
    else:
        assert bridge_window.close()
        assert bridge_window._closed
    assert not bridge.token
    assert bridge._endpoint is None
    assert not bridge.server.isListening()
    if damage in ("replaced", "replaced_during_read"):
        assert endpoint_path.read_text() == '{"token":"someone else"}'
    else:
        assert "Agent endpoint cleanup failed" in caplog.text


@pytest.mark.parametrize("field,value", [
    ("id", None), ("id", 1), ("token", []), ("tool", []), ("arguments", []),
    ("arguments", None), ("op", "hello"), ("document", 1),
])
def test_invalid_envelope_never_runs_tool(bridge_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch, field: str, value: object) -> None:
    bridge: AgentBridge = bridge_window.agent_bridge
    connection: MemoryConnection = MemoryConnection(bridge)
    bridge._decoders[connection] = LineDecoder()
    called: list[bool] = []

    def run(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        called.append(True)
        return ToolResult("Unexpected", {})

    monkeypatch.setitem(TOOLS, "test_envelope", ToolSpec("test_envelope", "Envelope", "Test",
        {"type": "object"}, True, run))
    request: dict[str, object] = {"id": "test", "token": bridge.token, "tool": "test_envelope",
                                  "arguments": {}, "document": bridge._map_state()["document"]}
    if value is None and field == "id":
        request.pop(field)
    else:
        request[field] = value
    bridge._dispatch(connection, request)
    reply: dict[str, object] = json.loads(connection.replies.get_nowait())
    assert not reply["ok"]
    assert not called
    assert not bridge_window.document.history.labels


@pytest.mark.parametrize("operation,arguments", [
    ("save_map", {}), ("save_map_as", {"path": "unexpected.ted"}),
    ("new_land_map", {"width_patches": 0, "height_patches": 1}),
    ("new_space_map", {"width": -1, "height": 1}),
    ("open", {"path": 1}), ("hello", {"unexpected": True}),
    ("new_land_map", {"width_patches": 1, "height_patches": 1, "mode": "background"}),
])
def test_session_arguments_validated_before_prompt(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch,
    operation: str, arguments: dict[str, object]) -> None:
    asked: list[bool] = []

    def confirm() -> bool:
        asked.append(True)
        return True

    monkeypatch.setattr(bridge_window, "_confirm_unsaved", confirm)
    previous: MapDocument = bridge_window.document
    with pytest.raises(AgentToolError):
        finish(app, worker.submit(client._request, {"op": operation, "arguments": arguments}))
    assert not asked
    assert bridge_window.document is previous


@pytest.mark.parametrize("operation", ["open", "new_land_map", "new_space_map"])
def test_session_prompt_serializes_second_client(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path, operation: str) -> None:
    previous: MapDocument = bridge_window.document
    target: Path = tmp_path / "serialize.ted"
    previous.save_copy(target)
    arguments: dict[str, object] = {"path": str(target)}
    if operation == "new_land_map":
        arguments = {"width_patches": 1, "height_patches": 1}
    elif operation == "new_space_map":
        arguments = {"width": SPACE_WIDTH_WORLD, "height": SPACE_HEIGHT_WORLD}
    with ThreadPoolExecutor(max_workers=CALL_WORKERS) as second_worker:
        second: LiveSession = finish(app, second_worker.submit(LiveSession, bridge_window.agent_bridge.directory))

        def confirm() -> bool:
            pending: object = bridge_window.agent_bridge._pending
            with pytest.raises(AgentToolError, match="already running"):
                finish(app, second_worker.submit(second.call, "map_summary", {}))
            assert bridge_window.agent_bridge._pending is pending
            return True

        monkeypatch.setattr(bridge_window, "_confirm_unsaved", confirm)
        try:
            finish(app, worker.submit(client._request, {"op": operation, "arguments": arguments}))
            assert bridge_window.document is not previous
        finally:
            second.close()


def test_endpoint_access_time_change_still_removes_owned_file(bridge_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch) -> None:
    bridge: AgentBridge = bridge_window.agent_bridge
    read_text: Callable[..., str] = Path.read_text

    def read_and_change_access_time(path: Path, *arguments: object, **keywords: object) -> str:
        contents: str = read_text(path, *arguments, **keywords)
        if path == bridge.endpoint_path:
            published: os.stat_result = path.stat()
            os.utime(path, ns=(0, published.st_mtime_ns))
        return contents

    monkeypatch.setattr(Path, "read_text", read_and_change_access_time)
    bridge_window.set_agent_bridge(False)
    assert not bridge.endpoint_path.exists()

@pytest.mark.parametrize("shell", ["modern", "legacy"])
@pytest.mark.parametrize("browser_collapsed", [False, True])
def test_indicator_preserves_editor_geometry(
    app: QApplication, make_window: Callable[[], MainWindow], shell: str, browser_collapsed: bool,
) -> None:
    window: MainWindow = make_window()
    window._replace_shell(shell)
    window.show_document(MapDocument.new("land", patches="1x1", persist_cache=False))
    indicator: AgentIndicator = (window.shell.agent_indicator if shell == "modern"
                                 else window.shell.status.agent_indicator)
    QTest.qWait(LAYOUT_SETTLE_MS)
    status: QWidget = window.shell.bottom if shell == "modern" else window.statusBar()
    window.view_host.show_workspace("3d")
    if shell == "modern":
        window.shell.browser.set_collapsed(browser_collapsed)
    app.processEvents()
    QTest.qWait(LAYOUT_SETTLE_MS)
    app.processEvents()
    status_geometry: QRect = status.geometry()
    central_geometry: QRect = window.centralWidget().geometry()
    view_geometry: QRect = window.terrain_view.geometry()
    for title in ("", "Render view", "Compare views", ""):
        window._agent_connected = True
        window._agent_tool_title = title
        indicator.refresh()
        QTest.qWait(LAYOUT_SETTLE_MS)
        assert indicator.isVisibleTo(window)
        assert status.geometry() == status_geometry
        assert window.centralWidget().geometry() == central_geometry
        assert window.terrain_view.geometry() == view_geometry
        assert indicator.height() <= (window.shell.status.height() if shell == "modern" else status.height())
        window._agent_connected = False
        indicator.refresh()
        QTest.qWait(LAYOUT_SETTLE_MS)
        assert status.geometry() == status_geometry
        assert window.centralWidget().geometry() == central_geometry
        assert window.terrain_view.geometry() == view_geometry


@pytest.mark.parametrize("tool_name,arguments", [("list_reference_maps", {}), ("reference_profile", {"planet": "Urban"}), ("map_census", {})])
def test_reference_queries_run_on_worker_and_stop_remains_responsive(
    app: QApplication, bridge_window: MainWindow, client: LiveSession,
    worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch,
    tool_name: str, arguments: dict[str, object],
) -> None:
    from tededit.agent import tools_reference

    started: Event = Event()
    released: Event = Event()
    threads: list[int] = []

    def query(*query_arguments: object, **query_options: object) -> tuple[object, ...]:
        threads.append(get_ident())
        started.set()
        assert released.wait(WAIT_TIMEOUT_SECONDS)
        return ()

    monkeypatch.setattr(tools_reference, "_configured_game", lambda context: type("Game", (), {"data": None})())
    monkeypatch.setattr(tools_reference.reference, "list_reference_maps", query)
    monkeypatch.setattr(tools_reference.reference, "profile_planet", query)
    from tededit.agent import census
    monkeypatch.setattr(census, "build_census", query)
    assert TOOLS[tool_name].compute is not None
    future: Future[ToolResult] = worker.submit(client.call, tool_name, arguments)
    try:
        spin_until(app, started.is_set)
        assert threads == [threads[0]] and threads[0] != get_ident()
        indicators: list[AgentIndicator] = bridge_window.findChildren(AgentIndicator)
        QTest.mouseClick(next(indicator for indicator in indicators if indicator.isVisible()).stop_button,
                         Qt.MouseButton.LeftButton)
        assert not bridge_window.agent_bridge.server.isListening()
    finally:
        released.set()
    spin_until(app, future.done)
    with pytest.raises(AgentToolError):
        future.result()


@pytest.mark.parametrize("shell", ["modern", "legacy"])
def test_live_texture_batch_undo_and_redo(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, shell: str) -> None:
    bridge_window._replace_shell(shell)
    document: MapDocument = bridge_window.document
    document.texture_catalog = frozenset({URBAN_TEXTURE_NAME})
    before: bytes = document.preview_bytes
    result: ToolResult = finish(app, worker.submit(client.call, "set_map_fields", {"fields": [
        {"name": "terrain.layer_color", "target": {"slot": 1}, "value": URBAN_TEXTURE_NAME},
        {"name": "map.num_players", "value": URBAN_PLAYER_COUNT}]}))
    assert result.data["changed"]
    assert document.num_players() == URBAN_PLAYER_COUNT
    assert URBAN_TEXTURE_NAME in document.layer_names[1].casefold()
    after: bytes = document.preview_bytes
    assert document.history.undo_label == "Agent: Set map fields"
    assert document.undo() and document.preview_bytes == before
    assert document.redo() and document.preview_bytes == after


def test_live_new_land_map_accepts_named_environment(app: QApplication, bridge_window: MainWindow,
    client: LiveSession, worker: ThreadPoolExecutor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.gamedata import GameData

    source: MapDocument = MapDocument.new("land", patches="1x1")
    source.set_field("env.sun_intensity", {"env": 0}, PRESET_SUN_INTENSITY_RATIO)
    preset: Path = tmp_path / "game" / "DATA/ART/ENVIRONMENT/TEST_SUNRISE.TEE"
    preset.parent.mkdir(parents=True)
    preset.write_bytes(source.export_environment_set())
    bridge_window.game_data = GameData(tmp_path / "game")
    monkeypatch.setattr(bridge_window, "_confirm_unsaved", lambda: True)
    finish(app, worker.submit(client._request, {"op": "new_land_map", "arguments": {
        "width_patches": 1, "height_patches": 1, "environment_preset": "Test_Sunrise"}}))
    assert bridge_window.document.export_environment_set() == source.export_environment_set()


def test_compare_to_census_measures_unsaved_snapshot_on_live_worker(
    app: QApplication, bridge_window: MainWindow, client: LiveSession,
    worker: ThreadPoolExecutor, monkeypatch: pytest.MonkeyPatch, reference_context: AgentContext,
) -> None:
    from tededit.agent import census, tools_reference

    threads: list[int] = []
    original_describe: Callable[..., census.CensusRow] = census.describe_document

    def describe_snapshot(document: MapDocument, provider: object,
                          path: str = "<open document>", source: str = "document",
                          texture_data: GameData | None = None) -> census.CensusRow:
        if source == "document":
            threads.append(get_ident())
            assert not document.heights.flags.writeable
        return original_describe(document, provider, path, source, texture_data)

    monkeypatch.setattr(census, "describe_document", describe_snapshot)
    monkeypatch.setattr(tools_reference, "_configured_game", lambda context: reference_context.game)
    document: MapDocument = bridge_window.document
    _write_plane(document, "heights", [[CENSUS_UNSAVED_HEIGHT_RAW]], slice(0, 1), slice(0, 1))
    before: bytes = document.preview_bytes
    history_labels: tuple[str, ...] = tuple(document.history.labels)
    result: ToolResult = finish(app, worker.submit(client.call, "compare_to_census", {}))
    assert threads and all(thread != get_ident() for thread in threads)
    assert result.data["comparison_count"] == CENSUS_LAND_COMPARISON_COUNT
    assert result.data["metrics"]["neighbour_rms_delta_world_units"]["value"] > 0
    assert document.preview_bytes == before and tuple(document.history.labels) == history_labels


@pytest.mark.parametrize("shell", ["modern", "legacy"])
def test_live_copy_environment_is_one_undo_step(
    app: QApplication, bridge_window: MainWindow, client: LiveSession,
    worker: ThreadPoolExecutor, tmp_path: Path, shell: str,
) -> None:
    bridge_window._replace_shell(shell)
    source: MapDocument = MapDocument.new("land")
    source.add_environment()
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(source.preview_bytes)
    document: MapDocument = bridge_window.document
    before: bytes = document.preview_bytes
    result: ToolResult = finish(app, worker.submit(client.call, "copy_environment", {"reference_map": str(reference)}))
    assert result.data["changed"]
    assert document.export_environment_set() == source.export_environment_set()
    assert document.history.undo_label == "Agent: Copy environment"
    assert document.undo() and document.preview_bytes == before
