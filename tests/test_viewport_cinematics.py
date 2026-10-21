"""The router's cinematic-gesture path (Phase 5 M1 verification criteria: I3, I5, I8, §3.1)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import math

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent

from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session
from tededit.ui.viewport_input import CinematicOverlays, ViewportInput
from editing_helpers import object_map
from test_ui_editor import app  # noqa: F401
from test_viewport_features import FeatureSurface, gesture, mouse, move


class CinematicSurface(FeatureSurface):
    """The flat feature surface plus object picking and the cinematic overlay sink."""
    def __init__(self, doc):
        super().__init__()
        self.doc = doc
        self.cinematic = []

    def pick_object_at(self, pos):
        best = None
        for obj in self.doc.objects:
            distance = math.hypot(obj.position[0] - pos.x(), obj.position[1] - pos.y())
            if distance <= 12 and (best is None or distance < best[0]):
                best = (distance, obj.objectid)
        return None if best is None else best[1]

    def set_cinematic_overlays(self, state):
        self.cinematic.append(state)


def make(doc):
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.cinematics.set_sidecar(doc)
    hub.events.set_sidecar(doc)
    hub.cinematics.new()
    surface = CinematicSurface(doc)
    router = ViewportInput(surface, hub)
    hub.session_controller.set("tool", "Cinematics", force=True)
    router.set_effective_tool("Cinematics")
    return hub, surface, router


@pytest.fixture
def rig(app):
    doc = object_map()
    hub, surface, router = make(doc)
    yield hub, surface, router, doc
    router.focus_out()


def tec_state(hub):
    doc = hub.session.cinematic_document
    return doc.tec.to_bytes(), len(doc._undo)


def test_cinematic_rows_never_overlap(rig):
    hub, _, router, _ = rig
    assert hub.registry.gesture_conflicts() == []
    rows = {g.id: g for g in hub.registry.gestures()}
    assert rows["cinematics.pick"].tools == rows["cinematics.link"].tools == frozenset({"Cinematics"})


def test_press_on_empty_ground_seeds_then_drags_the_key_marker(rig):
    hub, surface, router, doc = rig
    c, tec = hub.cinematics, hub.session.cinematic_document
    map_before = (doc.preview_bytes, doc.history.labels)
    c.set("frame", 40)
    gesture(router, Qt.LeftButton, [(100., 200.)])
    assert tec.key(0, 0).position == (100., 200., 50.) and tec.key(1, 0).position == (100., 250., 0.)
    assert len(tec._undo) == 1 and c.get("slot") == 0
    # The camera key marker is at (100, 200); the target key at (100, 250).
    router.press(mouse(Qt.LeftButton, Qt.NoModifier, 100., 200.))
    assert router._cinematic_action == "marker_drag" and c.drag is not None and router._captured is False
    router.move(move(120., 210.))
    router.move(move(130., 220.))
    assert surface.cinematic[-1].drag == (130., 220., 50.) and len(tec._undo) == 1
    router.release(mouse(Qt.LeftButton, Qt.NoModifier, 130., 220., QMouseEvent.Type.MouseButtonRelease))
    assert tec.key(0, 0).position == (130., 220., 50.) and len(tec._undo) == 2
    assert surface.cinematic[-1].drag is None and router._cinematic_action is None
    assert (doc.preview_bytes, doc.history.labels) == map_before
    # A press on empty ground with a path writes nothing.
    gesture(router, Qt.LeftButton, [(300., 300.)])
    assert len(tec._undo) == 2 and len(tec.slot(0).records) == 1


def test_shift_drag_moves_only_z(rig):
    hub, surface, router, _ = rig
    c, tec = hub.cinematics, hub.session.cinematic_document
    gesture(router, Qt.LeftButton, [(100., 200.)])
    shift = Qt.ShiftModifier
    router.press(mouse(Qt.LeftButton, shift, 100., 250.))        # the target key marker
    assert c.drag is not None and c.drag.slot == 1
    router.move(move(100., 230., Qt.LeftButton, shift))
    assert c.drag.position == (100., 250., 20.)                   # 20 px up: +20 z on the flat surface
    router.move(move(100., 235., Qt.LeftButton, shift))
    assert c.drag.position == (100., 250., 15.)
    router.release(mouse(Qt.LeftButton, shift, 100., 235., QMouseEvent.Type.MouseButtonRelease))
    assert tec.key(1, 0).position == (100., 250., 15.)


def test_ctrl_click_links_hovered_object(rig):
    hub, surface, router, doc = rig
    c, tec = hub.cinematics, hub.session.cinematic_document
    obj = doc.object(11)
    gesture(router, Qt.LeftButton, [(100., 200.)])
    assert hub.session.record("cinematic.row") == 0 and c.get("slot") == 0
    gesture(router, Qt.LeftButton, [(obj.position[0], obj.position[1])], Qt.ControlModifier)
    assert tec.key(0, 0).index == 11 and len(tec._undo) == 2
    gesture(router, Qt.LeftButton, [(500., 500.)], Qt.ControlModifier)   # no object: nothing
    assert len(tec._undo) == 2


@pytest.mark.parametrize("interrupt", ["focus", "tool", "cancel", "frame", "save", "escape"])
def test_marker_drag_cancels_without_entry(rig, interrupt, tmp_path):
    hub, surface, router, _ = rig
    c, tec = hub.cinematics, hub.session.cinematic_document
    gesture(router, Qt.LeftButton, [(100., 200.)])
    before = tec_state(hub)
    router.press(mouse(Qt.LeftButton, Qt.NoModifier, 100., 200.))
    router.move(move(140., 240.))
    assert c.drag is not None and surface.cinematic[-1].drag == (140., 240., 50.)
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    assert router.key_press(QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Shift, Qt.ShiftModifier)) and router._shift
    if interrupt == "focus":
        router.focus_out()
    elif interrupt == "tool":
        hub.session_controller.set("tool", "Raise")
    elif interrupt == "cancel":
        router.cancel()
    elif interrupt == "frame":
        c.set("frame", 9)
    elif interrupt == "save":
        assert c.save_as(tmp_path / "drag.tec")
    else:
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtCore import QEvent
        assert router.key_press(QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    assert c.drag is None and router._cinematic_action is None and not router._captured
    assert not router._shift                     # a cancel clears temporary Shift state (§3.1)
    assert surface.cinematic[-1].drag is None
    router.release(mouse(Qt.LeftButton, Qt.NoModifier, 140., 240., QMouseEvent.Type.MouseButtonRelease))
    after = tec_state(hub)
    assert tec.key(0, 0).position == (100., 200., 50.)
    assert after[1] == before[1] and (after[0] == before[0] or interrupt == "save")


def test_overlay_follows_document_state(rig):
    hub, surface, router, _ = rig
    c, tec = hub.cinematics, hub.session.cinematic_document
    gesture(router, Qt.LeftButton, [(100., 200.)])
    state = c.overlay_state()
    assert isinstance(state, CinematicOverlays)
    assert (0, 0, (100., 200., 50.)) in state.keys and (1, 0, (100., 250., 0.)) in state.keys
    assert state.camera == (100., 200., 50.) and state.target == (100., 250., 0.)
    assert state.selected == (0, 0) and state.drag is None and state.event is None
    assert state.camera_path and state.camera_path[0][0] == (100., 200., 50.)
    c.edit_field(0, "position", (10., 20., 30.))
    assert c.overlay_state().keys[0] == (0, 0, (10., 20., 30.))
    assert tec.undo() and c.overlay_state().keys[0] == (0, 0, (100., 200., 50.))
    assert tec.redo() and c.overlay_state().keys[0] == (0, 0, (10., 20., 30.))
    c.set("slot", 1)
    hub.session.set_record("cinematic.row", 0)
    assert c.overlay_state().selected == (1, 0)
    hub.session.set_record("cinematic.row", -1)
    assert c.overlay_state().selected is None
    hub.events.new()
    hub.events.add_event()
    hub.events.document.set_entry_field(0, "position", (80., 90., 0.))
    assert c.overlay_state().event == (80., 90., 0.)


def test_paths_are_resampled_only_when_a_document_changes(rig, monkeypatch):
    """Decision 5: playback moves the markers, never the paths."""
    from tededit.controllers import sequences
    hub, surface, router, doc = rig
    c, tec = hub.cinematics, hub.session.cinematic_document
    gesture(router, Qt.LeftButton, [(100., 200.)])
    tec.add_key(0, 300)
    samples = []
    original = sequences.path_polylines
    monkeypatch.setattr(sequences, "path_polylines", lambda *a, **k: samples.append(a[1]) or original(*a, **k))
    first = c.overlay_state()
    assert samples == [0, 1]
    for frame in (10, 20, 30, 400):
        c.set("frame", frame)
        state = c.overlay_state()
        assert state.camera_path is first.camera_path and state.target_path is first.target_path
        assert state.camera != first.camera or frame == 400   # the held end key adds no flight
    assert samples == [0, 1]
    c.edit_field(1, "position", (5., 5., 5.))
    c.overlay_state()
    assert samples == [0, 1, 0, 1]
    doc.move_object(11, 40., 20., keep_z=True)   # a map edit can move a linked key
    c.overlay_state()
    assert samples == [0, 1, 0, 1, 0, 1]


def test_look_through_refuses_marker_press(rig):
    hub, surface, router, _ = rig
    c, tec = hub.cinematics, hub.session.cinematic_document
    reports = []
    c.status.connect(lambda level, text: reports.append((level, text)))
    gesture(router, Qt.LeftButton, [(100., 200.)])
    before = tec_state(hub)
    assert c.set("look_through", True)
    gesture(router, Qt.LeftButton, [(100., 200.), (150., 250.)])
    assert tec_state(hub) == before and router._cinematic_action is None
    assert reports[-1] == ("notice", "Leave look-through to edit markers")


def test_event_marker_drag_targets_rec(rig):
    hub, surface, router, doc = rig
    c = hub.cinematics
    events = hub.events
    events.new()
    events.add_event()
    replay = events.document
    replay.set_entry_field(0, "position", (300., 300., 0.))
    replay._undo.clear()
    tec_before, map_before = tec_state(hub), (doc.preview_bytes, doc.history.labels)
    router.press(mouse(Qt.LeftButton, Qt.NoModifier, 300., 300.))
    assert router._cinematic_action == "event_drag" and events.destination_drag is not None
    router.move(move(320., 330.))
    assert surface.cinematic[-1].drag == (320., 330., 0.)
    router.release(mouse(Qt.LeftButton, Qt.NoModifier, 320., 330., QMouseEvent.Type.MouseButtonRelease))
    assert tuple(replay.entry(0).position) == (320., 330., 0.) and len(replay._undo) == 1
    assert hub.session.target == "replay" and tec_state(hub) == tec_before
    assert (doc.preview_bytes, doc.history.labels) == map_before
    assert c.overlay_state().event == (320., 330., 0.)
