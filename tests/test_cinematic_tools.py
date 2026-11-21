"""Cinematic marker editing in the controllers (Phase 5 M1 verification criteria: I3, I8, I17).

Seeding, marker drags, Auto Key Frame, Preserve Z, Shift z-only moves, linked
keys, the gesture link and the replay destination drag, each as one entry in
its own document while the map stays untouched.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from tededit.cinematic import rotate_z
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.controllers.cinematic_tools import DestinationDrag, Marker, MarkerDrag
from tededit.session import Session
from editing_helpers import object_map
from test_ui_editor import app  # noqa: F401


@pytest.fixture
def hub(app):
    doc = object_map()
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.cinematics.set_sidecar(doc)
    hub.events.set_sidecar(doc)
    hub.cinematics.new()
    return hub


def map_state(hub):
    doc = hub.session.map_document
    return doc.preview_bytes, doc.dirty, doc.history.labels


def notices(controller):
    entries = []
    controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def with_keys(hub):
    """Camera keys at 0 and 100, a target key at 0."""
    c, doc = hub.cinematics, hub.cinematics.document
    doc.add_key(0, 0); doc.set_key_field(0, 0, "position", (0., 0., 60.))
    doc.add_key(0, 100); doc.set_key_field(0, 1, "position", (100., 0., 60.))
    doc.add_key(1, 0); doc.set_key_field(1, 0, "position", (50., 50., 10.))
    doc._undo.clear()
    return c, doc


def marker(c, kind, slot=None, row=None):
    return next(m for m in c.markers() if m.kind == kind and (slot is None or m.slot == slot)
                and (row is None or m.row == row))


def test_seed_path_is_one_entry_at_original_seed_frames(hub):
    c, session = hub.cinematics, hub.session
    before = map_state(hub)
    c.set("frame", 40)
    assert c.seed_at(100., 200., 10.)
    doc = c.document
    camera, target = doc.key(0, 0), doc.key(1, 0)
    assert camera.frame == -1 and target.frame == 0
    assert camera.position == (100., 200., 60.) and target.position == (100., 250., 10.)
    assert session.history_entries("cinematic")[1] == 1 and len(doc._undo) == 1
    assert c.get("slot") == 0 and session.record("cinematic.row") == 0
    assert session.target == "cinematic" and map_state(hub) == before
    reports = notices(c)
    assert not c.seed_at(1., 2., 3.)
    assert reports[-1] == ("notice", "A path exists: drag its markers")
    assert doc.undo() and not doc.slot(0).records and not doc.slot(1).records


def test_markers_list_current_keys_and_event(hub):
    c, doc = with_keys(hub)
    c.set("frame", 50)
    kinds = [m.kind for m in c.markers()]
    assert kinds.count("camera") == 1 and kinds.count("target") == 1 and kinds.count("key") == 3
    camera = marker(c, "camera")
    assert isinstance(camera, Marker) and camera.slot == 0 and camera.row is None
    assert camera.position[0] == pytest.approx(50., abs=1e-6) and camera.position[2] == pytest.approx(60.)
    assert {(m.slot, m.row) for m in c.markers() if m.kind == "key"} == {(0, 0), (0, 1), (1, 0)}
    assert marker(c, "key", 0, 1).position == (100., 0., 60.)
    assert "event" not in kinds
    hub.events.new()
    hub.events.add_event()
    hub.events.document.set_entry_field(0, "position", (80., 90., 0.))
    assert marker(c, "event").position == (80., 90., 0.) and marker(c, "event").row == 0


def test_markers_memoised_until_something_moves_them(hub, monkeypatch):
    """Plan verification criteria: playback asks for the markers every tick, so an
    unchanged document, frame, selection and resolver reuse the last result."""
    from tededit.controllers import sequences
    c, doc = with_keys(hub)
    calls = []
    original = sequences.evaluate_position
    monkeypatch.setattr(sequences, "evaluate_position", lambda *a, **k: calls.append(a) or original(*a, **k))
    first = c.markers()
    assert first and c.markers() is first and len(calls) == 2         # one evaluation per position track
    c.set("frame", 50)
    second = c.markers()
    assert second is not first and len(calls) == 4
    assert c.markers() is second and len(calls) == 4
    doc.set_key_field(0, 1, "position", (120., 0., 60.))               # a document edit
    third = c.markers()
    assert third is not second and marker(c, "key", 0, 1).position == (120., 0., 60.)
    assert doc.undo() and c.markers() is not third                      # undo and redo count as changes
    fourth = c.markers()
    hub.session.map_document.move_object(11, 1., 2.)                    # a map edit may move a linked key
    assert c.markers() is not fourth
    hub.events.new()
    replay = hub.events.document
    replay.add_entry("Move", 5, 0, [11])
    replay.set_entry_field(0, "position", (9., 9., 0.))
    hub.session.set_record("replay.row", 0)
    assert any(m.kind == "event" for m in c.markers())
    cached = c.markers()
    assert c.markers() is cached
    hub.session.set_record("replay.row", -1)
    assert not any(m.kind == "event" for m in c.markers()) and c.markers() is not cached


def test_drag_key_marker_commits_one_entry_and_selects(hub):
    c, doc = with_keys(hub)
    session, before = hub.session, map_state(hub)
    c.set("frame", 7)
    assert c.begin_marker_drag(marker(c, "key", 0, 1))
    assert session.playback["cinematic"] == 100 and session.record("cinematic.row") == 1
    assert isinstance(c.drag, MarkerDrag) and c.drag.origin == (100., 0., 60.)
    c.drag_marker_to(130., 140., 5.)
    assert c.drag.position == (130., 140., 60.) and len(doc._undo) == 0   # nothing written before release
    assert c.end_marker_drag()
    assert c.drag is None and doc.key(0, 1).position == (130., 140., 60.)
    assert len(doc._undo) == 1 and doc.dirty and session.target == "cinematic"
    assert map_state(hub) == before
    assert doc.undo() and doc.key(0, 1).position == (100., 0., 60.)


def test_drag_current_marker_edits_key_at_frame(hub):
    c, doc = with_keys(hub)
    c.set("frame", 100)
    assert c.begin_marker_drag(marker(c, "camera"))
    assert c.drag.row == 1
    c.drag_marker_to(10., 20., 0.)
    assert c.end_marker_drag() and doc.key(0, 1).position == (10., 20., 60.)
    c.set("frame", 0)
    assert c.begin_marker_drag(marker(c, "target"))
    assert c.get("slot") == 1 and c.drag.row == 0
    c.drag_marker_to(1., 2., 3.)
    assert c.end_marker_drag() and doc.key(1, 0).position == (1., 2., 10.)


def test_drag_without_key_at_frame_follows_auto_key_frame(hub):
    c, doc = with_keys(hub)
    reports = notices(c)
    c.set("frame", 50)
    assert not c.get("auto_key")
    assert not c.begin_marker_drag(marker(c, "camera")) and c.drag is None
    assert reports[-1] == ("notice", "No key at frame 50: add one or turn on Auto Key Frame")
    assert c.set("auto_key", True)
    assert c.begin_marker_drag(marker(c, "camera")) and c.drag.row is None
    c.drag_marker_to(70., 80., 0.)
    assert c.end_marker_drag()
    assert [k.frame for k in doc.slot(0).records] == [0, 50, 100]
    assert doc.key(0, 1).position == (70., 80., 60.) and hub.session.record("cinematic.row") == 1
    assert len(doc._undo) == 1
    assert doc.undo() and [k.frame for k in doc.slot(0).records] == [0, 100]


def test_preserve_z_and_shift_z_only(hub):
    c, doc = with_keys(hub)
    assert c.get("preserve_z")
    c.set("frame", 100)
    assert c.begin_marker_drag(marker(c, "key", 0, 1))
    c.drag_marker_to(1., 2., 5.)
    assert c.drag.position[2] == 60.
    c.drag_marker_to(1., 2., 80.)
    assert c.drag.position[2] == 80.
    c.drag_marker_to(1., 2., 5.)          # back onto flat ground: the key's z, never the hill's (Decision 3)
    assert c.drag.position[2] == 60.
    c.drag_marker_to(3., 4., None, dz=15.)
    assert c.drag.position == (1., 2., 75.) and c.drag.base_z == 75.
    c.drag_marker_to(1., 2., 5.)          # Shift moved the key's z; the hill still does not ratchet it
    assert c.drag.position[2] == 75.
    c.drag_marker_to(1., 2., 90.)
    assert c.drag.position[2] == 90.
    c.drag_marker_to(6., 7., 5.)
    assert c.drag.position == (6., 7., 75.)
    c.drag_marker_to(8., 9., None)        # off the terrain: x, y follow, z holds
    assert c.drag.position == (8., 9., 75.)
    c.cancel_marker_drag()
    assert c.set("preserve_z", False)
    assert c.begin_marker_drag(marker(c, "key", 0, 1))
    c.drag_marker_to(1., 2., 5.)
    assert c.drag.position == (1., 2., 5.)
    c.cancel_marker_drag()


def test_linked_and_opaque_and_look_through_rules(hub):
    c, doc = with_keys(hub)
    sidecar = hub.session.map_document
    obj = sidecar.object(11)
    heading = obj.rotation[2]
    doc.link_key(0, 1, 11, obj.position, heading)
    c.set("frame", 100)
    assert c.begin_marker_drag(marker(c, "key", 0, 1)) and c.drag.linked == 11
    c.drag_marker_to(obj.position[0] + 10., obj.position[1], obj.position[2])
    assert c.end_marker_drag()
    key = doc.key(0, 1)
    drop = (obj.position[0] + 10., obj.position[1], 60.)   # Preserve Z keeps the key's z
    assert key.index == 11
    assert key.vector3 == pytest.approx(rotate_z(tuple(d - p for d, p in zip(drop, obj.position)), -heading))
    assert marker(c, "key", 0, 1).position == pytest.approx(drop)
    from tededit.cinematic import codec
    doc.slot(0).records.append(codec().RawRecord(9, b"opaque"))
    reports = notices(c)
    assert not c.begin_marker_drag(Marker("key", 0, len(doc.slot(0).records) - 1, (0., 0., 0.)))
    assert reports[-1] == ("notice", "Opaque or unexpected records are preservation-only")
    assert c.set("look_through", True)
    for kind in ("camera", "key"):
        assert not c.begin_marker_drag(marker(c, kind, 0))
        assert reports[-1] == ("notice", "Leave look-through to edit markers")
    assert not c.seed_at(0., 0., 0.) and reports[-1] == ("notice", "Leave look-through to edit markers")


def test_cancel_restores_without_entry(hub):
    c, doc = with_keys(hub)
    raw = doc.tec.to_bytes()
    c.set("frame", 100)
    assert c.begin_marker_drag(marker(c, "key", 0, 1))
    c.drag_marker_to(9., 9., 9.)
    c.cancel_marker_drag()
    assert c.drag is None and doc.tec.to_bytes() == raw and not doc._undo
    assert c.begin_marker_drag(marker(c, "key", 0, 1))
    c.drag_marker_to(100., 0., 60.)
    assert not c.end_marker_drag() and doc.tec.to_bytes() == raw and not doc._undo
    assert not c.end_marker_drag()   # no drag in progress


def test_link_object_through_gesture(hub):
    c, doc = with_keys(hub)
    reports = notices(c)
    hub.session.set_record("cinematic.row", 0)
    c.set("slot", 0)
    assert c.link_object(11) and doc.key(0, 0).index == 11 and len(doc._undo) == 1
    assert c.link_object(12) and doc.key(0, 0).index == 12 and len(doc._undo) == 2   # relink, never toggle off
    assert hub.session.target == "cinematic"
    doc.add_key(8, 0)
    c.set("slot", 8)
    hub.session.set_record("cinematic.row", 0)
    assert not c.link_object(11)
    assert reports[-1] == ("notice", "Select a camera or target key and one object")


def test_event_destination_drag_one_rec_entry(hub):
    c, doc = with_keys(hub)
    events = hub.events
    events.new()
    events.add_event()
    replay = events.document
    replay._undo.clear()
    before, tec = map_state(hub), doc.tec.to_bytes()
    assert events.begin_destination_drag(0)
    assert isinstance(events.destination_drag, DestinationDrag)
    events.drag_destination_to(50., 60., 0.)
    assert not replay._undo
    assert events.end_destination_drag()
    assert tuple(replay.entry(0).position) == (50., 60., 0.) and len(replay._undo) == 1
    assert hub.session.target == "replay" and events.destination_drag is None
    assert map_state(hub) == before and doc.tec.to_bytes() == tec
    assert events.begin_destination_drag(0)
    events.drag_destination_to(1., 1., 1.)
    events.cancel_destination_drag()
    assert tuple(replay.entry(0).position) == (50., 60., 0.) and len(replay._undo) == 1
    replay.set_entry_field(0, "type", "Attack")
    assert not events.begin_destination_drag(0)


def test_frame_settings_keep_span(hub):
    c = hub.cinematics
    reports = notices(c)
    assert (c.get("total_frames"), c.get("start_frame"), c.get("end_frame")) == (600, 0, 600)
    assert c.set("start_frame", 100)
    assert c.set("end_frame", 150)
    assert c.get("end_frame") == 200 and reports[-1][1] == "End frame keeps a 100-frame span"
    assert not c.set("total_frames", 50) and c.get("total_frames") == 600
    assert c.set("start_frame", 550)
    assert (c.get("start_frame"), c.get("end_frame")) == (500, 600)
    assert c.set("total_frames", 300)
    assert (c.get("start_frame"), c.get("end_frame")) == (200, 300)
    assert c.set("end_frame", 3600)
    assert c.get("end_frame") == 300   # never beyond Total Frames
    assert c.set("total_frames", 3600) and c.set("end_frame", 1000)
    assert c.get("end_frame") == 1000
