"""Tracks controller: start, extend, point drag and cancel (Phase 4 verification criteria, H8-H9)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.controllers.features import NO_TRACK, PENDING_OPEN
from tededit.session import Session
from test_features import feature_map, settings_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401


@pytest.fixture
def track_hub(app, feature_map):
    doc, raw = feature_map
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    for family in ("decals", "tracks", "zones"):
        hub.by_id(family).configure_model(doc.to_model(), editable_land=doc.editable)
    reports = []
    hub.tracks.status.connect(lambda level, text: reports.append((level, text)))
    return hub, doc, raw, reports


def test_start_extend_finish_one_entry(track_hub):
    hub, doc, raw, _ = track_hub
    tracks = hub.tracks
    count = len(doc.tracks)
    changes = []
    tracks.pending_changed.connect(lambda: changes.append(len(tracks.pending.points)))
    assert tracks.start_at(0., 0.) and tracks.extend_at(40., 0.) and tracks.extend_at(80., 20.)
    assert tracks.pending.active and len(tracks.pending.points) == 3 and changes == [1, 2, 3]
    assert doc.preview_bytes == raw and not doc.history.labels
    assert hub.registry.run("tracks.finish_track")
    assert len(doc.tracks) == count + 1 and len(doc.history.labels) == 1
    assert not tracks.pending.active and not tracks.pending.points


def test_start_refused_while_pending_has_points(track_hub):
    hub, doc, raw, reports = track_hub
    tracks = hub.tracks
    assert tracks.start_at(0., 0.) and tracks.extend_at(40., 0.)
    assert not tracks.start_at(100., 100.)
    assert reports[-1] == ("warning", PENDING_OPEN)
    assert tracks.pending.points == [(0., 0.), (40., 0.)]


def test_extend_without_pending_appends_to_current_track(track_hub):
    hub, doc, raw, reports = track_hub
    tracks = hub.tracks
    tracks.select_record(0)
    points = len(doc.tracks[0].points)
    assert tracks.extend_at(300., 300.)
    assert len(doc.tracks[0].points) == points + 1
    assert tuple(doc.tracks[0].points[-1][:2]) == pytest.approx((300., 300.))
    assert doc.history.labels == ("Add track point",)
    tracks.select_record(-1)
    assert not tracks.extend_at(10., 10.)
    assert reports[-1] == ("warning", NO_TRACK) and len(doc.history.labels) == 1


def test_point_drag_one_entry_and_cancel(track_hub):
    hub, doc, raw, _ = track_hub
    tracks = hub.tracks
    origin = tuple(doc.tracks[0].points[1])
    assert tracks.point_at(origin[0] + 1., origin[1], 5.) == (0, 1)
    assert tracks.point_at(origin[0] + 50., origin[1] + 50., 5.) is None
    assert tracks.begin_point_drag(0, 1)
    tracks.drag_point_to(origin[0] + 10., origin[1] + 5.)
    tracks.cancel_point_drag()
    assert not tracks.end_point_drag() and doc.preview_bytes == raw
    assert tracks.begin_point_drag(0, 1)
    tracks.drag_point_to(origin[0] + 10., origin[1] + 5.)
    assert tracks.end_point_drag()
    assert tuple(doc.tracks[0].points[1][:2]) == pytest.approx((origin[0] + 10., origin[1] + 5.))
    assert doc.history.labels == ("Move track point",)
    assert doc.undo() and doc.preview_bytes == raw


def test_cancel_command_discards_pending(track_hub):
    hub, doc, raw, _ = track_hub
    tracks = hub.tracks
    tracks.start_at(0., 0.)
    tracks.extend_at(40., 0.)
    hub.registry.run("tracks.cancel_track")
    assert not tracks.pending.active and not tracks.pending.points and doc.preview_bytes == raw


def test_delete_key_never_removes_point(window, app, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    window.tools_dock.set_tool("Tracks")
    app.processEvents()
    window.view.setFocus()
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    app.processEvents()
    assert doc.preview_bytes == raw and not doc.history.labels


def test_legacy_2d_ctrl_shift_start_and_shift_extend(window, app, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    window.tools_dock.set_tool("Tracks")
    app.processEvents()
    view, tracks = window.view, window.controllers.tracks

    def click(gx, gy, modifiers):
        scene = view.grid_to_scene(gx, gy)
        view.centerOn(scene)
        app.processEvents()
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, modifiers, view.mapFromScene(scene))
        app.processEvents()

    ctrl_shift = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    click(20, 20, ctrl_shift)
    click(22, 20, Qt.KeyboardModifier.ShiftModifier)
    click(24, 22, Qt.KeyboardModifier.ShiftModifier)
    assert tracks.pending.active and len(tracks.pending.points) == 3
    assert view._pending_track_item is not None
    assert window.features_dock.commands["tracks"]["Finish track"].isEnabled()
    window.features_dock.commands["tracks"]["Finish track"].click()
    app.processEvents()
    assert not tracks.pending.active and view._pending_track_item is None
    assert len(doc.history.labels) == 1


def test_point_drag_refusal_reports(track_hub, monkeypatch):
    from tededit import kernel
    hub, doc, raw, reports = track_hub
    gate = hub.tracks._gesture_gate("move_point")
    monkeypatch.setattr(type(hub.tracks), "_gesture_gate",
                        lambda self, command: type(gate).when(False, "closed", "closed"))
    assert not hub.tracks.begin_point_drag(0, 0)
    assert reports[-1] == ("warning", "closed") and hub.tracks.point_drag is None


def test_legacy_2d_clear_tells_every_view(window, app, feature_map):
    # the 2D view's tool switch clears the shared pending track
    # through the controller, so the 3D overlays hear about it.
    doc, _ = feature_map
    window.show_document(doc)
    tracks = window.controllers.tracks
    tracks.arm_pending()
    tracks.extend_at(300., 300.)
    heard = []
    tracks.pending_changed.connect(lambda: heard.append(len(tracks.pending.points)))
    window.view.clear_track_placement()
    assert heard == [0] and not tracks.pending.active
    window.view.start_track_placement()
    assert heard == [0, 0, 0] and tracks.pending.active

