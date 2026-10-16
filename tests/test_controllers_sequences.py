"""Cinematics and Events controllers: file flows, commands and preview state."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session


@pytest.fixture
def hub():
    QApplication.instance() or QApplication([])
    return Controllers(Session(), prompts=Prompts())


def test_cinematic_keys_rows_and_unsaved_prompt(hub, tmp_path):
    cinematics, registry = hub.cinematics, hub.registry
    updates = []
    cinematics.updated.connect(lambda: updates.append(True))
    assert not registry.state("cinematic.add_key").enabled
    cinematics.new()
    assert hub.session.cinematic_document is not None and updates
    cinematics.set("slot", 0)
    cinematics.set("frame", 12)
    assert hub.session.playback["cinematic"] == 12
    index = registry.run("cinematic.add_key")
    assert index == 0 and hub.session.record("cinematic.row") == 0
    assert registry.state("cinematic.delete_key").enabled and registry.state("cinematic.undo").enabled
    assert not registry.state("cinematic.link_key").enabled  # no sidecar selection
    assert not cinematics.confirm_unsaved()  # headless default answer: Cancel
    hub.prompts.answers.append("Save")
    hub.prompts.paths.append(str(tmp_path / "scene"))
    assert cinematics.confirm_unsaved() and (tmp_path / "scene.tec").is_file()
    assert cinematics.folder() == str(tmp_path)


def test_cinematic_failures_are_notices(hub, tmp_path):
    statuses = []
    hub.cinematics.status.connect(lambda level, text: statuses.append(level))
    assert not hub.cinematics.open(str(tmp_path / "missing.tec"))
    assert statuses == ["notice"] and hub.session.cinematic_document is None


def test_unchanged_cinematic_frame_does_not_reselect_an_old_row(hub):
    controller = hub.cinematics
    controller.new()
    controller.set("slot", 0)
    for frame in (1, 2):
        controller.set("frame", frame)
        controller.add_key()
    before = controller.document.tec.to_bytes(), len(controller.document._undo)
    assert hub.session.record("cinematic.row") == 1
    controller.edit_field(0, "frame", 1)
    assert hub.session.record("cinematic.row") == 1
    assert (controller.document.tec.to_bytes(), len(controller.document._undo)) == before


def test_events_commands_follow_entry_and_selection(hub, tmp_path):
    events, registry = hub.events, hub.registry
    sidecar = SimpleNamespace(path=tmp_path / "map.ted", kind="land", selection={11},
                              object=lambda oid: SimpleNamespace(position=(1.0, 2.0, 3.0)))
    events.set_sidecar(sidecar)
    assert not registry.state("replay.save").enabled
    events.new()
    replay = hub.session.replay_document
    assert replay is not None and registry.state("replay.save").enabled
    index = events.add_event()
    assert index == 0 and hub.session.record("replay.row") == 0
    assert events.selected_entry().type == "Move" and list(events.selected_entry().object_ids) == [11]
    assert registry.state("replay.position_from_selection").enabled
    assert not registry.state("replay.target_from_selection").enabled
    registry.run("replay.position_from_selection")
    assert tuple(replay.entry(0).position) == pytest.approx((1.0, 2.0, 3.0))
    assert events.set("total_frames", 900) and replay.frame_count == 900
    assert not events.set("total_frames", 50) and replay.frame_count == 900


def test_controller_playback_and_record_restoration_do_not_edit_events(hub):
    from tededit.ui.cinematics import CinematicsDock
    from tededit.ui.events_dock import EventsDock

    hub.cinematics.new()
    hub.events.new()
    doc = hub.events.document
    doc.add_entry("Move", 5, 0, [])
    doc.add_entry("Move", 9, 0, [])
    hub.session.set_record("replay.row", 0)
    hub.cinematics.set("frame", 13)
    hub.events.set("frame", 7)
    before = doc.to_bytes(), len(doc._undo)
    writes = []
    hub.session.playback_changed.connect(lambda kind, frame: writes.append((kind, frame)))
    cinematic = CinematicsDock(controllers=hub)
    events = EventsDock(controllers=hub)
    try:
        assert writes == [] and events.current_frame.value() == 7
        assert cinematic.current_frame.value() == cinematic.timeline.value() == 13
        hub.session.set_record("replay.row", 1)
        events.refresh()
        assert events.table.currentRow() == 1 and events.current_frame.value() == 7
        assert writes == [] and (doc.to_bytes(), len(doc._undo)) == before
        hub.events.set("frame", 11)
        hub.cinematics.set("frame", 17)
        assert events.current_frame.value() == 11
        assert cinematic.current_frame.value() == cinematic.timeline.value() == 17
        events.current_frame.editingFinished.emit()  # focus loss after display sync is not a record edit
        assert (doc.to_bytes(), len(doc._undo)) == before
        assert writes == [("replay", 11), ("cinematic", 17)]
    finally:
        for dock in (cinematic, events):
            dock.release()
            dock.deleteLater()


def test_explicit_event_edits_seek_the_edited_row_after_sorting(hub):
    from tededit.ui.events_dock import EventsDock

    hub.events.new()
    document = hub.events.document
    document.add_entry("Move", 5, 0, [])
    document.add_entry("Move", 9, 0, [])
    hub.session.set_record("replay.row", 0)
    dock = EventsDock(controllers=hub)
    try:
        dock.edit_field(0, "frame", 12)
        assert dock.table.currentRow() == hub.events.selected_row() == 1
        assert dock.current_frame.value() == hub.events.get("frame") == 12
        dock.table.selectRow(0)
        dock.table.item(0, 0).setText("20")
        assert document.entry(1).frame == 20
        assert dock.table.currentRow() == hub.events.selected_row() == 1
        assert dock.current_frame.value() == hub.events.get("frame") == 20
    finally:
        dock.set_document(None)
        dock.release()
        dock.deleteLater()


def test_record_docks_delegate_to_the_controllers(hub):
    from tededit.ui.cinematics import CinematicsDock
    from tededit.ui.events_dock import EventsDock
    dock = CinematicsDock(controllers=hub)
    events = EventsDock(controllers=hub)
    try:
        dock.new_cinematic()
        assert dock.document is hub.session.cinematic_document
        dock.look_through.setChecked(True)
        assert hub.cinematics.get("look_through")
        hub.cinematics.set("slot", 0)
        assert dock.tracks.currentData() == 0
        dock.add_key()
        assert dock.table.currentRow() == 0 and dock.delete_button.isEnabled()
        events.new_replay()
        assert events.save_button.isEnabled() and events.document is hub.session.replay_document
    finally:
        for widget in (dock, events):
            widget.set_document(None)
            widget.release()
            widget.deleteLater()
