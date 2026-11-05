"""Ten round trips, injected failures, 2D readiness and edge maps (§8.3, offscreen)."""

from PySide6.QtWidgets import QWidget
import pytest

from tededit import brushes
from tededit.brushes import Brush
from tededit.cinematic import CinematicDocument
from tededit.replay import ReplayDocument
from tededit.ui import main_window
from test_document_save import fx
from test_ui_shells import (FakeTerrainView, app, fake_3d, make_map, make_window,  # noqa: F401
                            map_window, run_until)


def settle(window, app):
    run_until(app, lambda: window.interface_switcher.pending is None)
    for _ in range(3):
        app.processEvents()


def switch(window, app, name, **options):
    started = window.interface_switcher.request(name, **options)
    settle(window, app)
    return started and window.shell.name == name


def three_document_session(window):
    """Unsaved edits in all three documents, records, playback, tool and view state."""
    session, hub = window.session, window.controllers
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    window._document_changed(window.document)
    session.set_document("cinematic", CinematicDocument.new())
    session.cinematic_document.add_key(0, 10)
    session.set_document("replay", ReplayDocument.new(str(window.document.path)))
    session.replay_document.add_entry("Move", 5, 0, [])
    session.set_playback("cinematic", 42)
    session.set_playback("replay", 7)
    session.set_record("replay.row", 0)
    window._set_selection([obj.objectid for obj in window.model.objects][:2])
    hub.session_controller.set("tool", "Raise", force=True)
    hub.height.set("radius", 222.0)
    hub.view.set("water_visible", False)
    hub.decals.set("intensity", 0.5)
    window.view_host.show_workspace("3d")                    # create the 3D view
    window.view_host.show_workspace("2d")
    view = window.terrain_view
    pose = view.camera
    pose.yaw_deg, pose.distance = 77.0, 640.0
    view.camera = pose
    assert view.camera.distance == pose.distance and view.camera.yaw_deg == pose.yaw_deg


def state(window):
    hub, view = window.controllers, window.terrain_view
    return (window.session.snapshot(), hub.tool(), hub.height.get("radius"), hub.view.get("water_visible"),
            hub.decals.get("intensity"), view, view.camera.yaw_deg, view.camera.distance)


def test_ten_round_trips_preserve_the_whole_session(map_window, app):
    # Owners: Session (verification criteria), shells' view-only sync (verification criteria), switcher (verification criteria).
    window = map_window
    three_document_session(window)
    before = state(window)
    snapshot = before[0]
    assert {kind for kind in ("map", "cinematic", "replay") if snapshot.document(kind).dirty} == \
        {"map", "cinematic", "replay"}
    bindings = len(window.shell.binder._bindings)
    for round_trip in range(10):
        assert switch(window, app, "modern"), round_trip
        assert state(window) == before, round_trip
        assert switch(window, app, "legacy"), round_trip
        assert state(window) == before, round_trip
        assert len(window.shell.binder._bindings) == bindings, round_trip
    assert len(window.interface_switcher.timings) == 20


def test_controller_signals_reach_the_window_once_after_round_trips(map_window, app, monkeypatch):
    # Owner: verification criteria (window-level connections replace dock connections).
    window = map_window
    for _ in range(3):
        assert switch(window, app, "modern") and switch(window, app, "legacy")
    calls = []
    original = window._tool_changed
    monkeypatch.setattr(window, "_tool_changed", lambda: calls.append(1) or original())
    window.controllers.session_controller.set("tool", "Lower", force=True)
    assert calls == [1]


def test_pointer_capture_is_released(map_window, app):
    # Owner: MapView.cancel_gestures (verification criteria), switcher step 2 (verification criteria).
    window = map_window
    viewport = window.view.viewport()
    viewport.grabMouse()
    try:
        assert switch(window, app, "modern")
        assert QWidget.mouseGrabber() is None
    finally:
        if QWidget.mouseGrabber() is viewport:
            viewport.releaseMouse()


def test_every_injected_failure_preserves_session_rendering_and_preference(map_window, app, fake_3d):
    # Owners: InterfaceSwitcher._rollback/_finish (verification criteria), RendererRecovery (verification criteria).
    window = map_window
    three_document_session(window)
    window.view_host.show_workspace("3d")                    # a visible, rendering 3D view
    view = window.terrain_view
    before = window.session.snapshot()
    for stage in ("construction", "binding", "layout", "initialization"):
        window.interface_switcher.faults[stage] = f"injected {stage}"
        assert not window.interface_switcher.request("modern"), stage
        settle(window, app)
        assert window.shell.name == "legacy" and window.session.snapshot() == before, stage
        assert window.terrain_view is view and not view.suspended, stage
        assert not window.interface_switcher.blocker.active, stage
        assert window.settings.value("interface") is None, stage
    fake_3d.present_after_ms = None
    window.interface_switcher.timeout_ms = 50
    assert window.interface_switcher.request("modern")
    settle(window, app)
    assert window.shell.name == "legacy" and window.session.snapshot() == before
    assert window.settings.value("interface") is None and not window.interface_switcher.blocker.active


def test_modern_to_legacy_2d_does_not_initialize_3d(map_window, app, fake_3d):
    # Owner: switcher readiness (verification criteria). With a renderer that never presents again.
    window = map_window
    assert switch(window, app, "modern")
    view = window.terrain_view
    armed, created = view.armed, len(fake_3d.instances)
    fake_3d.present_after_ms = None
    assert window.interface_switcher.request("legacy", workspace="2d")
    assert window.interface_switcher.pending is None and window.view_host.current_workspace() == "2d"
    assert view.armed == armed and len(fake_3d.instances) == created


def test_modern_to_legacy_2d_without_a_renderer(make_window, app, monkeypatch):
    # Owner: switcher readiness (verification criteria) and recovery (verification criteria). No renderer at all.
    window = make_window()
    calls = []

    def no_gpu(parent):
        calls.append(1)
        raise RuntimeError("no renderer")
    monkeypatch.setattr(main_window, "create_terrain_view", no_gpu)
    window._replace_shell("modern")                   # 3D fails inside; Modern shows the failure page
    assert window.terrain_view is None and calls == [1]
    assert window.interface_switcher.request("legacy", workspace="2d")
    assert window.interface_switcher.pending is None and window.shell.name == "legacy"
    settle(window, app)
    assert window.view_host.current_workspace() == "2d" and calls == [1]


def test_round_trip_without_map_and_with_space_map(make_window, make_map, app, tmp_path):
    # Review Focus 4. Owners: shells (verification criteria), switcher (verification criteria).
    window = make_window()
    assert switch(window, app, "modern") and switch(window, app, "legacy")
    assert window.document is None
    doc, _ = make_map(kind=2)
    assert window.open_map(doc.path)
    space = window.document
    assert switch(window, app, "modern") and switch(window, app, "legacy")
    assert window.document is space and not window.document.editable
    path = tmp_path / "space-no-grid.ted"
    path.write_bytes(fx.land_map(kind=2, grid=b""))
    assert window.open_map(path)
    partial = window.document
    assert partial.heights is None
    assert switch(window, app, "modern") and switch(window, app, "legacy")
    assert window.document is partial and "Space map" in window.layers_dock.notice.text()


@pytest.mark.parametrize("kind", ["cinematic", "replay"])
def test_pending_frame_sort_keeps_the_edited_record_selected(map_window, app, kind):
    # Owner: captured sequence edits in verification criteria, consumed by the verification criteria switch.
    from test_ui_shells import type_pending

    window = map_window
    if kind == "cinematic":
        controller = window.controllers.cinematics
        controller.new()
        controller.set("slot", 0)
        for frame in (10, 20):
            controller.set("frame", frame)
            controller.add_key()
        document = controller.document
        edited = document.key(0, 0)
        dock = window.cinematics_dock
        field = dock.table.cellWidget(0, dock.columns.index(("frame", None)))
        records = lambda: document.slot(0).records
        record_key, playback = "cinematic.row", 7
    else:
        controller = window.controllers.events
        controller.new()
        document = controller.document
        for frame in (10, 20):
            document.add_entry("Move", frame, 0, [])
        edited = document.entry(0)
        field = window.events_dock.current_frame
        records = lambda: document.entries
        record_key, playback = "replay.row", 30
    window.session.set_record(record_key, 0)
    controller.set("frame", 7)
    type_pending(field, "30")
    assert switch(window, app, "modern")
    assert records()[1] is edited and edited.frame == 30
    assert window.session.record(record_key) == 1
    assert window.session.playback[kind] == playback
    assert switch(window, app, "legacy", workspace="2d")
    assert window.session.record(record_key) == 1
