"""Session ownership of the map, cinematic and replay documents."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from tededit import brushes
from tededit.brushes import Brush
from tededit.cinematic import CinematicDocument
from tededit.replay import ReplayDocument
from tededit.session import KINDS, Session

from test_document_save import make_map  # noqa: F401  (skips without the kernel)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def three_documents(session, make_map):
    doc, _ = make_map(14, 14, lighting=True)
    session.set_document("map", doc)
    session.set_document("cinematic", CinematicDocument.new())
    session.set_document("replay", ReplayDocument.new(str(doc.path)))
    return doc, session.cinematic_document, session.replay_document


def edit_all(map_doc, cinematic, replay):
    brushes.raise_height(map_doc, Brush(radius=55, strength=25), (60, 40))
    cinematic.add_key(0, 10)
    replay.add_entry("Move", 5, 0, [])


def test_session_owns_all_three_documents_and_reports_state(app, make_map):
    session = Session()
    map_doc, cinematic, replay = three_documents(session, make_map)
    assert session.dirty_kinds() == ()
    edit_all(map_doc, cinematic, replay)
    assert session.dirty_kinds() == KINDS
    snapshot = session.snapshot()
    assert snapshot.document("map").path == str(map_doc.path)
    assert snapshot.document("map").undo_depth == 1 and snapshot.document("map").undo_labels
    assert snapshot.document("cinematic").undo_depth == 1 and snapshot.document("cinematic").dirty
    assert snapshot.document("replay").undo_depth == 1 and snapshot.document("replay").path is None
    assert session.snapshot() == snapshot


def test_edits_are_announced_until_the_document_is_replaced(app, make_map):
    session = Session()
    map_doc, cinematic, replay = three_documents(session, make_map)
    edited, replaced = [], []
    session.document_edited.connect(lambda kind, doc: edited.append(kind))
    session.document_replaced.connect(lambda kind, doc: replaced.append((kind, doc)))
    edit_all(map_doc, cinematic, replay)
    assert edited.count("map") >= 1 and edited.count("cinematic") == 1 and edited.count("replay") == 1
    session.set_document("cinematic", None)
    assert replaced == [("cinematic", None)]
    edited.clear()
    cinematic.add_key(0, 20)
    assert "cinematic" not in edited
    assert all(callback.__name__ != "listener" for callback in cinematic.callbacks)


def test_undo_and_redo_touch_only_the_named_document(app, make_map):
    session = Session()
    map_doc, cinematic, replay = three_documents(session, make_map)
    edit_all(map_doc, cinematic, replay)
    labels = map_doc.history.labels
    assert session.undo("cinematic") and not cinematic.dirty
    assert map_doc.history.labels == labels and replay.dirty
    assert session.redo("cinematic") and cinematic.dirty
    assert session.undo("map") and map_doc.history.labels == labels[:-1]
    assert session.dirty("replay") and not session.undo("map")


def test_selection_records_playback_and_target(app):
    session = Session()
    seen = []
    session.selection_changed.connect(seen.append)
    session.set_selection([12, 11, 12])
    assert session.selection == (12, 11) and seen == [(12, 11)]
    session.set_selection((12, 11))
    assert seen == [(12, 11)]
    session.set_record("replay.row", 3)
    session.set_playback("cinematic", 42)
    session.set_target("cinematic")
    snapshot = session.snapshot()
    assert snapshot.records == (("replay.row", 3),)
    assert dict(snapshot.playback) == {"cinematic": 42, "replay": 0}
    assert snapshot.target == "cinematic" and session.record("missing", -1) == -1
    with pytest.raises(ValueError):
        session.set_document("scenario", None)
