"""Offscreen Events dock selection, file controls and map overlay checks."""

import os
from collections.abc import Callable
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from tededit.replay import OpaqueEntry, ReplayDocument, codec, hard_point_crc
from tededit.document import MapDocument
from tededit.ui.events_dock import EventsDock, EventsEditor
from tededit.ui.main_window import MainWindow
from test_ui_interface_switch import switch
from test_ui_shells import fake_3d, make_window  # noqa: F401
from test_ui_editor import app, window
from test_objects import object_map


DEPLOY_NOTE = "Petroglyph drops Deploy and UnDeploy when loading a replay."
KILL_NOTE = "The game has no Kill event: Kill plays only in Petroglyph's editor and game replays skip it."
GAME_NOTE = "Game recording: object IDs are the game's runtime IDs, not map objectids."


def test_modern_object_id_draft_follows_the_reordered_event(
    make_window: Callable[[], MainWindow], app: QApplication, object_map: tuple[MapDocument, bytes],
) -> None:
    window = make_window()
    window.show_document(object_map[0])
    assert switch(window, app, "modern")[0]
    panel = window.shell.right_panel
    panel.focus_details("events")
    editor = panel.findChild(EventsEditor)
    editor.new_replay()
    document = editor.document
    document.add_entry("Move", 1, 0, [11])
    document.add_entry("Move", 10, 0, [12])
    editor.table.selectRow(1)
    selected = document.entry(1)
    editor.object_ids.selectAll()
    QTest.keyClicks(editor.object_ids, "11, 12")
    pending, = editor.prepare_pending()
    document.set_entry_field(1, "frame", 0)
    assert document.entry(0) is selected
    pending.validate()
    pending.commit()
    assert selected.object_ids == [11, 12] and document.entry(1).object_ids == [11]


def load(window, object_map):
    doc, _ = object_map
    window.show_document(doc)
    dock = window.events_dock
    dock.show()
    QApplication.processEvents()
    dock.new_replay()
    return dock, doc


def test_frame_editor_tracks_undo_redo_before_stepping(app):
    dock = EventsDock()
    document = ReplayDocument.new("map.ted")
    document.add_entry("Move", 10, 0, [])
    dock.set_document(document)
    dock.table.selectRow(0)
    dock.current_frame.setValue(20)
    dock.current_frame.editingFinished.emit()
    assert document.entry(0).frame == 20
    dock.undo_button.click()
    assert document.entry(0).frame == 10
    assert dock.current_frame.value() == 10
    dock.redo_button.click()
    assert document.entry(0).frame == dock.current_frame.value() == 20
    dock.undo_button.click()
    dock.current_frame.stepUp()
    dock.current_frame.editingFinished.emit()
    assert document.entry(0).frame == 11
    dock.release()
    dock.deleteLater()


def test_dock_buttons_fields_history_and_overlay(window, app, object_map):
    dock, _ = load(window, object_map)
    assert isinstance(dock.ensure_built(), EventsDock)
    assert dock.objectName() == "eventsDock"
    window.cinematics_dock.show()
    app.processEvents()
    assert dock in window.tabifiedDockWidgets(window.cinematics_dock)
    assert dock.add_button.isEnabled() and not dock.delete_button.isEnabled()
    assert not dock.objects_button.isEnabled() and not dock.position_button.isEnabled()
    dock.current_frame.setValue(37)
    dock.player.setCurrentIndex(3)
    dock.add_event()
    assert dock.table.rowCount() == 1
    assert (dock.document.entry(0).frame, dock.document.entry(0).player) == (37, 3)
    assert dock.delete_button.isEnabled() and dock.undo_button.isEnabled()
    assert dock.x.isEnabled() and not dock.target.isEnabled()
    dock.x.setValue(40.5)
    dock.x.editingFinished.emit()
    assert dock.document.entry(0).position[0] == 40.5
    assert len(window.view.replay_markers) == 1
    assert len(window.view.replay_items) == 2
    assert window.view.replay_items[-1].text() == "37"
    dock.type_combo.setCurrentText("Attack")
    assert dock.target.isEnabled() and dock.hard_point.isEnabled() and not dock.x.isEnabled()
    assert not window.view.replay_markers
    dock.target.setValue(4294967295)
    dock.target.editingFinished.emit()
    dock.hard_point.setValue(4294967295)
    dock.hard_point.editingFinished.emit()
    assert dock.document.entry(0).target == dock.document.entry(0).hard_point == 4294967295
    dock.hard_point_name.setText("hp_turbolaser_01")
    dock.hard_point_name.returnPressed.emit()
    assert dock.document.entry(0).hard_point == hard_point_crc("hp_turbolaser_01")
    dock.undo()
    assert dock.redo_button.isEnabled()
    assert dock.document.entry(0).hard_point == 4294967295
    dock.redo()
    dock.delete_event()
    assert dock.table.rowCount() == 0 and not dock.delete_button.isEnabled()
    dock.undo()
    assert dock.table.rowCount() == 1
    dock.set_document(None)
    assert not dock.add_button.isEnabled() and not dock.save_button.isEnabled()
    assert not window.view.replay_items


def test_objects_target_and_position_from_selection(window, app, object_map):
    dock, doc = load(window, object_map)
    window._set_selection({11, 12})
    window.flush_chrome()
    dock.add_event()
    assert dock.document.entry(0).object_ids == [11, 12]
    assert dock.objects_button.isEnabled() and not dock.position_button.isEnabled()
    assert len(window.view.replay_items) == 4  # marker, label, two object lines
    window._set_selection({11})
    window.flush_chrome()
    assert dock.position_button.isEnabled()
    dock.position_from_selection()
    assert dock.document.entry(0).position == doc.object(11).position
    dock.objects_from_selection()
    assert dock.document.entry(0).object_ids == [11]
    assert len(window.view.replay_items) == 3
    dock.document.set_entry_field(0, "position", (100, 100, 0))
    previous_path = window.view.replay_items[0].path()
    assert previous_path.elementCount() >= 2
    previous = previous_path.elementAt(0)
    doc.move_object(11, 40, 60, keep_z=True)
    window.flush_chrome()
    current_path = window.view.replay_items[0].path()
    assert current_path.elementCount() >= 2
    current = current_path.elementAt(0)
    assert (current.x, current.y) != (previous.x, previous.y)
    dock.type_combo.setCurrentText("Attack")
    assert dock.target_button.isEnabled() and not dock.position_button.isEnabled()
    dock.target_from_selection()
    assert dock.document.entry(0).target == 11
    window._set_selection({11, 12})
    window.flush_chrome()
    assert not dock.target_button.isEnabled()
    window._set_selection(set())
    window.flush_chrome()
    assert not dock.objects_button.isEnabled()
    dock.set_document(None)


def test_edit_table_sort_and_invalid_value_notice(window, object_map):
    dock, _ = load(window, object_map)
    dock.add_event()
    dock.document.add_entry("Kill", 90, 0, [])
    dock.table.item(1, 0).setText("10")
    assert [e.frame for e in dock.document.entries] == [0, 10]
    dock.table.item(0, 3).setText("11, 12")
    assert dock.document.entry(0).object_ids == [11, 12]
    previous = dock.document.to_bytes()
    dock.table.item(0, 1).setText("12")
    assert dock.document.to_bytes() == previous
    assert "Player" in dock.notice.text() or "player" in dock.notice.text()
    dock.table.item(0, 2).setText("Deploy")
    assert "drops Deploy and UnDeploy" in dock.compatibility_note.text()
    dock.total_frames.setValue(3600)
    assert dock.document.frame_count == 3600
    dock.set_document(None)


def test_opaque_row_and_compatibility_note(window, object_map):
    dock, _ = load(window, object_map)
    k = codec()
    rec = ReplayDocument.new("map.ted").rec
    rec.chunks[1] = k.EventsChunk([(0x96, b"legacy")])
    document = ReplayDocument.from_bytes(rec.to_bytes())
    document.add_entry("Deploy", 1, 0, [])
    dock.set_document(document)
    dock.table.selectRow(0)
    assert isinstance(dock.document.entries[0], OpaqueEntry)
    assert dock.table.item(0, 2).text() == "Opaque"
    assert "0x96" in dock.table.item(0, 3).text()
    assert not dock.table.item(0, 3).flags() & Qt.ItemFlag.ItemIsEditable
    assert not dock.delete_button.isEnabled() and not dock.current_frame.isEnabled()
    assert not dock.type_combo.isEnabled() and not dock.objects_button.isEnabled()
    assert dock.add_button.isEnabled()
    assert "drops Deploy and UnDeploy" in dock.compatibility_note.text()
    dock.set_document(None)


def test_kill_compatibility_note_updates_with_edits_and_history(window, object_map):
    dock, _ = load(window, object_map)
    assert dock.compatibility_note.text() == ""
    dock.document.add_entry("Kill", 1, 0, [])
    assert dock.compatibility_note.text() == KILL_NOTE
    dock.type_combo.setCurrentText("Move")
    assert dock.compatibility_note.text() == ""
    dock.undo()
    assert dock.compatibility_note.text() == KILL_NOTE
    dock.redo()
    assert dock.compatibility_note.text() == ""
    dock.type_combo.setCurrentText("Kill")
    assert dock.compatibility_note.text() == KILL_NOTE
    dock.delete_event()
    assert dock.compatibility_note.text() == ""
    dock.undo()
    assert dock.compatibility_note.text() == KILL_NOTE
    dock.redo()
    assert dock.compatibility_note.text() == ""
    dock.set_document(None)
    assert dock.compatibility_note.text() == ""


@pytest.mark.parametrize("kind", ["Deploy", "UnDeploy"])
def test_deploy_and_kill_compatibility_notes_are_independent(window, object_map, kind):
    dock, _ = load(window, object_map)
    dock.document.add_entry("Kill", 1, 0, [])
    dock.document.add_entry(kind, 2, 0, [])
    assert dock.compatibility_note.text() == "\n".join([DEPLOY_NOTE, KILL_NOTE])
    dock.document.delete_entry(0)
    assert dock.compatibility_note.text() == DEPLOY_NOTE
    dock.document.delete_entry(0)
    assert dock.compatibility_note.text() == ""
    dock.set_document(None)


def test_game_recording_compatibility_note_on_open_and_new(window, object_map, tmp_path):
    dock, _ = load(window, object_map)
    rec = codec().parse(ReplayDocument.new("map.ted").to_bytes())
    rec.header_minis.append((0x66, b"\0"))
    path = tmp_path / "game.rec"
    path.write_bytes(rec.to_bytes())
    assert dock.open_replay(path)
    assert dock.compatibility_note.text() == GAME_NOTE
    dock.document.add_entry("Kill", 1, 0, [])
    dock.document.add_entry("Deploy", 2, 0, [])
    assert dock.compatibility_note.text() == "\n".join([DEPLOY_NOTE, KILL_NOTE, GAME_NOTE])
    dock.undo()
    dock.undo()
    assert dock.compatibility_note.text() == GAME_NOTE
    dock.new_replay()
    assert dock.compatibility_note.text() == ""
    dock.set_document(None)


def test_new_save_header_folder_and_space_map_context(window, object_map, tmp_path, monkeypatch):
    dock, doc = load(window, object_map)
    assert dock.document.map_path == str(doc.path.resolve())
    assert dock.map_path.text() == f"Map: {doc.path.resolve()}"
    dock.add_event()
    dock.document.set_map_path("other.ted")
    assert dock.save_path(tmp_path / "first.rec")
    assert ReplayDocument.open(tmp_path / "first.rec").map_path == str(doc.path.resolve())
    assert not dock.document.dirty
    assert dock.folder() == str(tmp_path)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path / "second"), ""))
    assert dock.save_as()
    assert (tmp_path / "second.rec").is_file()
    dock.set_document(None)
    dock.set_map_document(SimpleNamespace(path=tmp_path / "space.ted", kind="space", selection=set()))
    dock.new_replay()
    dock.add_event()
    assert isinstance(dock.document.entry(0).event, codec().MoveToRayEvent)
    assert dock.document.entry(0).event.first == (0, 0, 1000)
    dock.set_document(None)


def test_unsaved_open_replace_and_close(window, object_map, tmp_path, monkeypatch):
    dock, _ = load(window, object_map)
    path = tmp_path / "clean.rec"
    ReplayDocument.new("other.ted").save(path)
    dock.add_event()
    original = dock.document
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)
    assert not dock.open_replay(path) and dock.document is original
    dock.new_replay()
    assert dock.document is original
    event = SimpleNamespace(ignore=lambda: setattr(event, "ignored", True), accept=lambda: setattr(event, "accepted", True))
    window.closeEvent(event)
    assert event.ignored and not hasattr(event, "accepted")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path / "saved.rec"), ""))
    assert dock.open_replay(path)
    assert (tmp_path / "saved.rec").is_file()
    dock.add_event()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Discard)
    assert dock.open_replay(path) and not dock.document.dirty
    dock.set_document(None)


def test_missing_ids_keep_destination_and_remove_lines(window, object_map):
    dock, _ = load(window, object_map)
    dock.document.add_entry("Move", 0, 0, [999])
    assert len(window.view.replay_markers) == 1 and len(window.view.replay_items) == 2
    dock.set_document(None)
