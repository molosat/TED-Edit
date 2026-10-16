"""The window and the record docks read their documents from the session."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from tededit.ui.cinematics import CinematicsDock
from tededit.ui.events_dock import EventsDock
from test_document_save import make_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401


def test_window_documents_live_in_the_session(window, make_map):
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    session = window.session
    assert window.document is session.map_document
    window.cinematics_dock.new_cinematic()
    window.events_dock.new_replay()
    assert window.cinematics_dock.document is session.cinematic_document is not None
    assert window.events_dock.document is session.replay_document is not None
    window._set_selection([12, 11])
    assert window._selection_order == list(session.selection)
    window.cinematics_dock.set_document(None)
    window.events_dock.set_document(None)


def test_rebuilt_record_docks_keep_document_frame_slot_and_row(window, make_map, app):
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    old = window.cinematics_dock
    old.new_cinematic()
    old.tracks.setCurrentIndex(1)
    slot = old.tracks.currentData()
    old.current_frame.setValue(5)
    old.add_key()
    old.current_frame.setValue(9)
    old.add_key()
    old.table.selectRow(1)
    old.current_frame.setValue(37)
    cinematic, labels = old.document, len(old.document._undo)
    events = window.events_dock
    events.new_replay()
    events.add_event()
    events.add_event()
    events.table.selectRow(1)
    replay = events.document
    replay.set_entry_field(1, "frame", 5)
    window.session.set_playback("replay", 7)
    assert events.current_frame.value() == 7 and replay.entry(1).frame == 5
    playback_writes = []
    window.session.playback_changed.connect(lambda kind, frame: playback_writes.append((kind, frame)))
    old.release()
    events.release()
    rebuilt = CinematicsDock(window, window.settings, session=window.session)
    rebuilt_events = EventsDock(window, window.settings, session=window.session)
    try:
        assert rebuilt.document is cinematic and len(cinematic._undo) == labels
        assert rebuilt.frame == 37 and rebuilt.current_frame.value() == 37
        assert rebuilt.tracks.currentData() == slot and rebuilt.table.currentRow() == 1
        assert rebuilt_events.document is replay and rebuilt_events.table.currentRow() == 1
        assert rebuilt_events.frame == 7 and rebuilt_events.current_frame.value() == 7
        assert replay.entry(1).frame == 5 and playback_writes == []
        window.session.set_playback("cinematic", 41)
        window.session.set_playback("replay", 11)
        assert rebuilt.current_frame.value() == 41 and rebuilt.timeline.value() == 41
        assert rebuilt_events.current_frame.value() == 11 and replay.entry(1).frame == 5
        assert playback_writes == [("cinematic", 41), ("replay", 11)]
        cinematic.add_key(slot, 50)
        assert rebuilt.table.rowCount() == 3
    finally:
        rebuilt.set_document(None)
        rebuilt_events.set_document(None)
        for dock in (rebuilt, rebuilt_events):
            dock.release()
            dock.deleteLater()
        app.processEvents()
