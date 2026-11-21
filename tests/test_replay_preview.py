"""Recording command state and real transport/player controls in both shells.
The repository profile fixtures isolate all settings and user-data writes.
"""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QFileDialog, QPushButton, QSpinBox

from tededit.cinematic import CinematicDocument
from tededit.controllers.sequences import EventsController
from tededit.document import MapDocument
from tededit.replay import ReplayDocument, codec
from tededit.replay_preview import ReplayObjectState, ReplayPreview, evaluate_replay
from tededit.ui.classic.pane import ClassicPage
from tededit.ui.classic.template_tracks import CinematicTemplatePage
from tededit.ui.events_dock import PREVIEW_HEADERS, EventsEditor
from tededit.ui.main_window import MainWindow
from tededit.ui.viewport_input import ViewportInput
from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from test_parity_wave2_sequences_ai_tracks import show_events
from test_ui_tool_details import cinematics_page
from test_viewport_cinematics import CinematicSurface
from test_viewport_features import gesture

if TYPE_CHECKING:
    from eaw_formats.rec_format import EventsChunk

TOTAL_FRAMES = 300
FRAMES_PER_SECOND = 30
QUIET_TIMER_MS = 1_000_000
MOVE_FRAME = 5
ATTACK_FRAME = 10
ANIMATION_FRAME = 15
DEPLOY_FRAME = 20
UNDEPLOY_FRAME = 25
KILL_FRAME = 30
DEAD_ORDER_FRAME = 35
DESTINATION_WORLD = (100., 200., 30.)
HARD_POINT_CRC = 0x12345678
SHELLS = ("legacy", "modern")
POSITION_COLUMN = PREVIEW_HEADERS.index("Position")
STATE_COLUMN = PREVIEW_HEADERS.index("State")


def make_recording(map_path: str, *, is_space: bool = False) -> ReplayDocument:
    document: ReplayDocument = ReplayDocument.new(map_path, TOTAL_FRAMES, is_space=is_space)
    document.add_entry("Move", MOVE_FRAME, 0, [11, 13], position=DESTINATION_WORLD)
    document.add_entry("Attack", ATTACK_FRAME, 0, [11])
    document.set_entry_field(1, "target", 12)
    document.set_entry_field(1, "hard_point", HARD_POINT_CRC)
    document.add_entry("Animation", ANIMATION_FRAME, 0, [11])
    document.add_entry("Deploy", DEPLOY_FRAME, 0, [11])
    document.add_entry("UnDeploy", UNDEPLOY_FRAME, 0, [11])
    document.add_entry("Kill", KILL_FRAME, 0, [11])
    document.add_entry("Move", DEAD_ORDER_FRAME, 0, [11], position=(900., 900., 0.))
    # Always exercise decoded, quantized recording values rather than in-memory authored floats.
    return ReplayDocument.from_bytes(document.to_bytes(), is_space=is_space)


@pytest.mark.parametrize("is_space", (False, True))
def test_synthetic_command_states_and_seek_order(is_space: bool, tmp_path: Path) -> None:
    document: ReplayDocument = make_recording("map.ted", is_space=is_space)
    initial: tuple[ReplayObjectState, ...] = (ReplayObjectState(11, 0, (40., 60., 0.)),
        ReplayObjectState(12, 1, (60., 60., 0.)), ReplayObjectState(13, 0, (80., 60., 0.)))
    before: bytes = document.to_bytes()
    frames: tuple[int, ...] = (0, MOVE_FRAME, ATTACK_FRAME, ANIMATION_FRAME + 1,
        DEPLOY_FRAME, UNDEPLOY_FRAME, KILL_FRAME, DEAD_ORDER_FRAME, TOTAL_FRAMES)
    forward: dict[int, ReplayPreview] = {frame: evaluate_replay(document, frame, initial) for frame in frames}
    assert forward[0].get_object_state(11) == initial[0]
    assert forward[MOVE_FRAME].get_object_state(11).position == pytest.approx(DESTINATION_WORLD, abs=0.1)
    assert forward[MOVE_FRAME].get_object_state(13).position == forward[MOVE_FRAME].get_object_state(11).position
    attacker: ReplayObjectState = forward[ATTACK_FRAME].get_object_state(11)
    assert (attacker.command, attacker.target_id, attacker.hard_point) == ("Attack", 12, HARD_POINT_CRC)
    animated: ReplayObjectState = forward[ANIMATION_FRAME + 1].get_object_state(11)
    assert animated.animation_start_frame == ANIMATION_FRAME and animated.target_id is None
    assert forward[DEPLOY_FRAME].get_object_state(11).is_deployed
    assert forward[DEPLOY_FRAME].get_object_state(11).animation_start_frame == ANIMATION_FRAME
    assert not forward[UNDEPLOY_FRAME].get_object_state(11).is_deployed
    dead: ReplayObjectState = forward[KILL_FRAME].get_object_state(11)
    assert not dead.is_alive and not dead.is_deployed and dead.animation_start_frame is None
    assert forward[DEAD_ORDER_FRAME].get_object_state(11) == dead
    for frame in reversed(frames):
        assert evaluate_replay(document, frame, initial) == forward[frame]
    assert initial[0].position == (40., 60., 0.)
    assert document.to_bytes() == before and not document.can_undo and not document.dirty
    path: Path = tmp_path / "preview.rec"
    document.save(path)
    assert path.read_bytes() == before


def test_equal_frames_unknown_ids_opaque_and_revision() -> None:
    document: ReplayDocument = ReplayDocument.new("map.ted", TOTAL_FRAMES)
    document.add_entry("Move", MOVE_FRAME, 1, [99], position=DESTINATION_WORLD)
    document.add_entry("Attack", MOVE_FRAME, 1, [99])
    document.set_entry_field(1, "target", 100)
    replay_codec: ModuleType = codec()
    chunk: "EventsChunk" = next(chunk for chunk in document.rec.chunks if isinstance(chunk, replay_codec.EventsChunk))
    chunk.events.append((0x98, b"opaque"))
    chunk.event_containers.append(False)
    document = ReplayDocument.from_bytes(document.to_bytes())
    before: bytes = document.to_bytes()
    preview: ReplayPreview = evaluate_replay(document, MOVE_FRAME)
    assert preview.opaque_entry_count == 1
    assert preview.get_object_state(99).command == "Attack" and preview.get_object_state(99).target_id == 100
    assert preview.get_object_state(99).position == pytest.approx(DESTINATION_WORLD, abs=0.1)
    document.set_entry_field(0, "frame", ATTACK_FRAME)
    assert evaluate_replay(document, MOVE_FRAME).get_object_state(99).position is None
    assert document.undo()
    assert evaluate_replay(document, MOVE_FRAME) == preview and document.to_bytes() == before
    assert evaluate_replay(document, -1).objects == ()
    assert evaluate_replay(document, TOTAL_FRAMES + 1).frame == TOTAL_FRAMES


def seek(field: QSpinBox, frame: int, app: QApplication) -> None:
    field.lineEdit().selectAll()
    QTest.keyClicks(field.lineEdit(), str(frame))
    QTest.keyClick(field.lineEdit(), Qt.Key.Key_Return)
    app.processEvents()


@pytest.mark.parametrize("shell", SHELLS)
def test_recording_controls_seek_simulate_and_save(make_window: Callable[[], MainWindow], app: QApplication,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str) -> None:
    window: MainWindow = make_window()
    map_document: MapDocument = object_map()
    window.show_document(map_document)
    window.session.set_document("cinematic", CinematicDocument.new())
    document: ReplayDocument = make_recording(str(map_document.path.resolve()))
    path: Path = tmp_path / "controls.rec"
    path.write_bytes(document.to_bytes())
    editor: EventsEditor
    panel: EventsEditor | CinematicTemplatePage
    editor, panel = show_events(window, app, shell)
    controller: EventsController = window.controllers.events
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(path), ""))
    if shell == "legacy":
        page: ClassicPage = window.shell.tool_pane.pages["cinematics"]
        assert page.controls["replay.open"][0].isEnabled()
        page.controls["replay.open"][0].click()
        buttons: dict[str, QPushButton] = {name: page.controls["replay." + command][0] for name, command in
            (("play", "play"), ("pause", "pause"), ("stop", "stop"),
             ("previous", "previous_frame"), ("next", "next_frame"))}
    else:
        editor.open_button.click()
        buttons = {name: getattr(editor, name + "_button") for name in ("play", "pause", "stop", "previous", "next")}
    app.processEvents()
    before_map: bytes = map_document.preview_bytes
    assert controller.document is not None, window.statusBar().currentMessage()
    before_recording: bytes = controller.document.to_bytes()
    QTest.mouseClick(buttons["play"], Qt.MouseButton.LeftButton)
    controller.clock._timer.setInterval(QUIET_TIMER_MS)
    assert controller.clock.state == "playing"
    controller.clock.tick(DEPLOY_FRAME / FRAMES_PER_SECOND)
    QTest.mouseClick(buttons["pause"], Qt.MouseButton.LeftButton)
    assert controller.clock.state == "paused"
    expected: ReplayPreview = controller.preview_state()
    assert expected.frame == DEPLOY_FRAME and expected.get_object_state(11).is_deployed
    assert editor.preview_table.item(0, 3).text() == "Animation / Deployed"
    assert "11: Animation / Deployed" in [label.text() for label in window.view.replay_state_items]
    assert editor.preview_table.item(0, 5).text() == str(DEPLOY_FRAME - ANIMATION_FRAME)
    seek(editor.seek_frame, KILL_FRAME, app)
    assert not controller.preview_state().get_object_state(11).is_alive
    seek(editor.seek_frame, MOVE_FRAME, app)
    assert controller.preview_state().get_object_state(11).is_alive
    seek(editor.seek_frame, DEPLOY_FRAME, app)
    assert controller.preview_state() == expected
    QTest.mouseClick(buttons["previous"], Qt.MouseButton.LeftButton)
    assert controller.preview_state().frame == DEPLOY_FRAME - 1
    QTest.mouseClick(buttons["next"], Qt.MouseButton.LeftButton)
    assert controller.preview_state() == expected
    QTest.mouseClick(buttons["stop"], Qt.MouseButton.LeftButton)
    assert controller.preview_state().frame == 0 and controller.preview_state().get_object_state(11).command == "Idle"
    assert controller.document.to_bytes() == before_recording and not controller.document.can_undo
    assert map_document.preview_bytes == before_map and not map_document.dirty
    output: Path = tmp_path / "saved.rec"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(output), ""))
    if shell == "legacy":
        page.controls["replay.save"][0].click()
        assert path.read_bytes() == before_recording
        editor.save_as_button.click()
    else:
        editor.save_as_button.click()
    assert output.read_bytes() == before_recording
    seek(editor.seek_frame, TOTAL_FRAMES, app)
    assert not buttons["next"].isEnabled()
    assert buttons["stop"].isEnabled()
    QTest.mouseClick(buttons["stop"], Qt.MouseButton.LeftButton)
    assert controller.preview_state().frame == 0 and not buttons["previous"].isEnabled()
    controller.document.add_entry("Deploy", 0, 1, [12])
    app.processEvents()
    assert "12: Idle / Deployed" in [label.text() for label in window.view.replay_state_items]


@pytest.mark.parametrize("shell", SHELLS)
def test_player_id_filters_view_picking_and_authors_event(make_window: Callable[[], MainWindow], app: QApplication,
    tmp_path: Path, shell: str) -> None:
    window: MainWindow = make_window()
    map_document: MapDocument = object_map()
    window.show_document(map_document)
    window.session.set_document("cinematic", CinematicDocument.new())
    document: ReplayDocument = ReplayDocument.new(str(map_document.path.resolve()))
    window.session.set_document("replay", document)
    editor: EventsEditor
    panel: EventsEditor | CinematicTemplatePage
    editor, panel = show_events(window, app, shell)
    player: QComboBox = (window.shell.tool_pane.pages["cinematics"].controls["events.player_id"][0]
        if shell == "legacy" else editor.player_id)
    player.setFocus()
    QTest.keyClick(player, Qt.Key.Key_Home)
    QTest.keyClick(player, Qt.Key.Key_Down)
    app.processEvents()
    assert window.controllers.events.get("player_id") == 1
    surface: CinematicSurface = CinematicSurface(map_document)
    router: ViewportInput = ViewportInput(surface, window.controllers)
    router.set_effective_tool("Cinematics")
    assert window.controllers.events.selection_active
    gesture(router, Qt.MouseButton.LeftButton, [map_document.object(11).position[:2]])
    assert not map_document.selection
    gesture(router, Qt.MouseButton.LeftButton, [map_document.object(12).position[:2]])
    assert map_document.selection == {12}
    button: QPushButton = panel.controls[1225] if shell == "legacy" else editor.add_button
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert document.entry(0).player == 1 and document.entry(0).object_ids == [12]
    expected: ReplayDocument = ReplayDocument.new(str(map_document.path.resolve()))
    expected.add_entry("Move", 0, 1, [12], position=tuple(map_document.object(12).position))
    output: Path = tmp_path / "player.rec"
    assert window.controllers.events.save_as(output)
    assert output.read_bytes() == expected.to_bytes()
    if shell == "legacy":
        window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0].tabs.setCurrentIndex(0)
    else:
        cinematics_page(window)
    app.processEvents()
    assert not window.controllers.events.selection_active and not map_document.selection
    router.focus_out()


def hide_events(window: MainWindow, app: QApplication, shell: str) -> None:
    if shell == "legacy":
        window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0].tabs.setCurrentIndex(0)
    else:
        cinematics_page(window)
    app.processEvents()


def preview_column(editor: EventsEditor, column: int) -> dict[str, str]:
    return {editor.preview_table.item(row, 0).text(): editor.preview_table.item(row, column).text()
            for row in range(editor.preview_table.rowCount())}


@pytest.mark.parametrize("shell", SHELLS)
def test_preview_rebuilds_on_show_only_after_a_change(make_window: Callable[[], MainWindow], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, shell: str) -> None:
    window: MainWindow = make_window()
    map_document: MapDocument = object_map()
    window.show_document(map_document)
    window.session.set_document("cinematic", CinematicDocument.new())
    window.session.set_document("replay", make_recording(str(map_document.path.resolve())))
    controller: EventsController = window.controllers.events
    editor: EventsEditor
    editor, _panel = show_events(window, app, shell)
    rebuilds: list[int] = []
    rebuild_table: Callable[[], None] = editor._rebuild_preview_table
    monkeypatch.setattr(editor, "_rebuild_preview_table", lambda: rebuilds.append(1) or rebuild_table())
    hide_events(window, app, shell)
    show_events(window, app, shell)
    assert not rebuilds, "a show with nothing changed must reuse the shown preview"
    hide_events(window, app, shell)
    shown_position: str = preview_column(editor, POSITION_COLUMN)["12"]
    controller.set("frame", DEPLOY_FRAME)
    map_document.move_objects({12: (200., 100.)})
    app.processEvents()
    assert not rebuilds, "a hidden page defers the preview"
    show_events(window, app, shell)
    assert len(rebuilds) == 1
    assert preview_column(editor, STATE_COLUMN)["11"] == "Animation / Deployed"
    assert preview_column(editor, POSITION_COLUMN)["12"] == str(controller.preview_state().get_object_state(12).position) != shown_position
