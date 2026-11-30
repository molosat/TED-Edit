"""The router's feature-gesture path: decals, tracks and AI zones (Phase 4 verification criteria, §3.1)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QObject, QPointF, Qt, Signal
from PySide6.QtGui import QMouseEvent

from tededit import kernel
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.d3d.camera import EditorCamera
from tededit.overlay_style import OverlayStyleName
from tededit.session import Session
from tededit.ui.viewport_input import FeatureOverlays, ViewportInput
from test_features import feature_map, settings_map, zone_geometry_map  # noqa: F401
from test_ui_editor import app  # noqa: F401


class FeatureSurface(QObject):
    """A flat substitute view: widget pixel (px, py) is world (px, py, 0)."""
    stroke_started = Signal(float, float, str)
    stroke_moved = Signal(float, float)
    stroke_finished = Signal()
    cursor_moved = Signal(float, float)
    cycle_placement = Signal(int)
    feature_picked = Signal(str, int, int)

    def __init__(self):
        super().__init__()
        self.camera = EditorCamera((0, 0, 0), 40, 0, 900)
        self.overlays = []
        self.hover = None

    effective_camera = property(lambda self: self.camera)

    @property
    def overlay_style(self) -> OverlayStyleName:
        return "legacy"

    def view_size(self): return (800, 600)
    def pick_terrain(self, pos): return (pos.x() / 20, pos.y() / 20)
    def pick_ground(self, pos): return (pos.x(), pos.y(), 0.)
    def ground_height_at(self, x, y): return 0.
    def project(self, points): return np.asarray(points, dtype=float).reshape(-1, 3)[:, :2]
    def set_hover(self, point): self.hover = point
    def request_frame(self): pass
    def set_feature_overlays(self, state): self.overlays.append(state)
    def set_object_overlays(self, state): pass


def mouse(button, mods=Qt.NoModifier, x=0., y=0., kind=QMouseEvent.Type.MouseButtonPress):
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button,
                       Qt.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else button, mods)


def move(x, y, buttons=Qt.LeftButton, mods=Qt.NoModifier):
    return QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y), Qt.NoButton, buttons, mods)


def gesture(router, button, points, mods=Qt.NoModifier):
    (x, y), *rest = points
    router.press(mouse(button, mods, x, y))
    for px, py in rest:
        router.move(move(px, py, button, mods))
    end = points[-1]
    router.release(mouse(button, mods, *end, QMouseEvent.Type.MouseButtonRelease))


def make(doc, tool):
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    for family in ("decals", "tracks", "zones"):
        hub.by_id(family).configure_model(doc.to_model(), editable_land=doc.editable)
    surface = FeatureSurface()
    router = ViewportInput(surface, hub)
    hub.session_controller.set("tool", tool, force=True)
    router.set_effective_tool(tool)
    return hub, surface, router


@pytest.fixture
def zone_router(app, zone_geometry_map):
    doc, raw = zone_geometry_map
    hub, surface, router = make(doc, "AI Zones")
    hub.zones.select_record(0)
    yield hub, surface, router, doc, raw
    router.focus_out()


def test_feature_rows_never_overlap(app, feature_map):
    doc, _ = feature_map
    hub, _, router = make(doc, "Decals")
    assert hub.registry.gesture_conflicts() == []
    assert not [g for g in hub.registry.gestures() if not g.enabled and g.id.split(".")[0] in ("zones", "tracks")]
    router.focus_out()


def test_zone_shift_drag_one_entry(zone_router, monkeypatch):
    hub, surface, router, doc, raw = zone_router
    calls = []
    stage = kernel.stage_operations
    monkeypatch.setattr(kernel, "stage_operations", lambda *a, **k: calls.append(1) or stage(*a, **k))
    shift = Qt.ShiftModifier
    router.press(mouse(Qt.LeftButton, shift, 50., 10.))
    router.move(move(70., 10., Qt.LeftButton, shift))
    router.move(move(70., 30., Qt.LeftButton, shift))
    assert not calls and doc.preview_bytes == raw
    assert surface.overlays[-1].zone_preview >= {(2, 0), (3, 0), (3, 1)}
    router.release(mouse(Qt.LeftButton, shift, 70., 30., QMouseEvent.Type.MouseButtonRelease))
    assert doc.history.labels == ("Paint zone cells",)
    assert {(2, 0), (3, 0), (3, 1)} <= {tuple(c[:2]) for c in doc.zones[0].cells}
    assert surface.overlays[-1].zone_preview == frozenset()


@pytest.mark.parametrize("style", ["legacy", "modern"])
def test_zone_footprint_off_terrain_follows_shell_style(
    zone_router: tuple, monkeypatch: pytest.MonkeyPatch, style: OverlayStyleName,
) -> None:
    _hub, surface, router, _document, _raw = zone_router
    monkeypatch.setattr(FeatureSurface, "overlay_style", property(lambda _surface: style))
    router.move(move(10, 10, Qt.NoButton, Qt.ShiftModifier))
    footprint = surface.overlays[-1].zone_footprint
    assert footprint
    monkeypatch.setattr(surface, "pick_ground", lambda _position: None)
    router.move(move(20, 20, Qt.NoButton, Qt.ShiftModifier))
    assert surface.overlays[-1].zone_footprint == (footprint if style == "legacy" else frozenset())


def test_zone_mode_rows(zone_router):
    hub, surface, router, doc, raw = zone_router
    zones = hub.zones
    zones.set("zone_mode", "paint_cells")
    gesture(router, Qt.LeftButton, [(50., 10.)])
    assert (2, 0) in {tuple(c[:2]) for c in doc.zones[0].cells}
    gesture(router, Qt.MiddleButton, [(50., 10.)])
    assert (2, 0) not in {tuple(c[:2]) for c in doc.zones[0].cells}
    assert doc.history.labels == ("Paint zone cells", "Erase zone cells")
    zones.set("zone_mode", "erase_cells")
    gesture(router, Qt.LeftButton, [(30., 50.)])
    assert (1, 2) not in {tuple(c[:2]) for c in doc.zones[0].cells}
    zones.set("zone_mode", "")
    before = surface.camera
    gesture(router, Qt.MiddleButton, [(0., 0.), (40., 0.)])
    assert repr(surface.camera) != repr(before) and len(doc.history.labels) == 3  # plain MMB orbits


def test_zone_ctrl_click_centre_create_and_shift_middle_erase(zone_router):
    hub, surface, router, doc, raw = zone_router
    zones = hub.zones
    assert (1, 2) in {tuple(c[:2]) for c in doc.zones[0].cells}
    gesture(router, Qt.LeftButton, [(30., 50.)], Qt.ControlModifier)   # inside the selected zone
    assert tuple(doc.zones[0].centre[:2]) == pytest.approx((30., 50.))
    gesture(router, Qt.MiddleButton, [(30., 50.)], Qt.ShiftModifier)
    assert (1, 2) not in {tuple(c[:2]) for c in doc.zones[0].cells}
    count = len(doc.zones)
    gesture(router, Qt.LeftButton, [(55., 15.)], Qt.ControlModifier)   # outside every zone
    assert len(doc.zones) == count + 1 and doc.zones[-1].cells == () and zones.record == count
    assert len(doc.history.labels) == 3


def test_decal_click_ctrl_drag_and_shift_place(app, feature_map):
    doc, raw = feature_map
    hub, surface, router = make(doc, "Decals")
    decals = hub.decals
    count = len(doc.decals)
    gesture(router, Qt.LeftButton, [(200., 200.)], Qt.ShiftModifier)
    assert len(doc.decals) == count + 1 and decals.selection == (count,)
    gesture(router, Qt.LeftButton, [(20., 40.)], Qt.ControlModifier)
    assert set(decals.selection) == {0, count}
    gesture(router, Qt.LeftButton, [(20., 40.), (30., 40.), (40., 50.)])
    assert doc.history.labels[-1] == "Move decals"
    assert tuple(doc.decals[0].position[:2]) == pytest.approx((40., 50.))
    assert tuple(doc.decals[count].position[:2]) == pytest.approx((220., 210.))
    gesture(router, Qt.LeftButton, [(500., 500.)])
    assert decals.selection == ()
    router.focus_out()


def test_decal_rings_follow_the_selection_however_it_changes(app, feature_map):
    doc, raw = feature_map
    hub, surface, router = make(doc, "Decals")
    decals = hub.decals
    rings = lambda: surface.overlays[-1].decal_selection if surface.overlays else ()   # noqa: E731
    count = len(doc.decals)
    gesture(router, Qt.LeftButton, [(200., 200.)], Qt.ShiftModifier)   # Shift-place selects the new decal
    assert decals.selection == (count,) and len(rings()) == 1
    placed = rings()
    decals.select_record(0)   # the record list
    assert len(rings()) == 1 and rings() != placed
    router.focus_out()   # focus moving to Tool Details keeps the ring
    assert len(rings()) == 1
    decals.select_record(count)
    assert hub.registry.run("decals.delete") and decals.selection == () and rings() == ()
    assert doc.undo() and decals.selection == (count,) and rings() == placed
    router.set_effective_tool("Tracks")
    assert rings() == ()
    router.set_effective_tool("Decals")
    assert rings() == placed
    router.focus_out()


def test_track_ctrl_shift_start_shift_extend_and_point_drag(app, feature_map):
    doc, raw = feature_map
    hub, surface, router = make(doc, "Tracks")
    tracks = hub.tracks
    ctrl_shift = Qt.ControlModifier | Qt.ShiftModifier
    gesture(router, Qt.LeftButton, [(300., 300.)], ctrl_shift)
    gesture(router, Qt.LeftButton, [(340., 300.)], Qt.ShiftModifier)
    gesture(router, Qt.LeftButton, [(380., 320.)], Qt.ShiftModifier)
    assert len(tracks.pending.points) == 3 and surface.overlays[-1].pending_track[-1] == (380., 320., 0.)
    assert doc.preview_bytes == raw
    x, y = doc.tracks[0].points[1][:2]
    gesture(router, Qt.LeftButton, [(x, y), (x + 5, y), (x + 10, y + 4)])
    assert doc.history.labels == ("Move track point",)
    assert tuple(doc.tracks[0].points[1][:2]) == pytest.approx((x + 10, y + 4))
    assert len(tracks.pending.points) == 3   # the pending track is untouched
    router.focus_out()


@pytest.mark.parametrize("interrupt", ["focus", "tool", "mode", "cancel"])
def test_feature_gestures_cancel_without_partial_edits(app, zone_geometry_map, interrupt):
    doc, raw = zone_geometry_map

    def interrupted(hub, router):
        if interrupt == "focus":
            router.focus_out()
        elif interrupt == "tool":
            hub.session_controller.set("tool", "Raise")
        elif interrupt == "mode":
            hub.zones.set("zone_mode", "connect")
        else:
            router.cancel()

    for tool, start in (("AI Zones", (50., 10., Qt.ShiftModifier)), ("Decals", (20., 40., Qt.NoModifier)),
                        ("Tracks", None)):
        hub, surface, router = make(doc, tool)
        hub.zones.select_record(0)
        hub.tracks.start_at(400., 400.)
        if start is None:
            x, y = doc.tracks[0].points[1][:2]
            start = (x, y, Qt.NoModifier)
        router.press(mouse(Qt.LeftButton, start[2], start[0], start[1]))
        router.move(move(start[0] + 30., start[1] + 30., Qt.LeftButton, start[2]))
        interrupted(hub, router)
        router.release(mouse(Qt.LeftButton, start[2], start[0] + 30., start[1] + 30.,
                             QMouseEvent.Type.MouseButtonRelease))
        assert doc.preview_bytes == raw and not doc.history.labels, (tool, interrupt)
        assert router._feature_action is None and not router._captured and not router._shift
        last = surface.overlays[-1] if surface.overlays else FeatureOverlays()
        assert last.zone_preview == frozenset() and last.track_drag is None and last.decal_footprint == ()
        assert hub.tracks.pending.points == [(400., 400.)]
        hub.tracks.clear_pending()
        router.focus_out()
