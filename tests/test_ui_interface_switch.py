"""The interface switch transaction (§2.4) with a substitute 3D view (offscreen)."""

import numpy as np
import pytest

from PySide6.QtCore import QByteArray, QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from tededit import brushes
from tededit.brushes import Brush
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.legacy import LegacyShell
from test_ui_shells import (DOCK_NAMES, FakeTerrainView, app, fake_3d, make_map, make_window,  # noqa: F401
                            map_window, run_until, object_map, settings_map, legacy_editor_case,
                            document_bytes, type_pending, set_nondefault_panel_state, panel_state)


def switch(window, app, name, **options):
    """Request a switch and spin until the transaction ends; returns (ok, message)."""
    results = []
    slot = lambda destination, ok, message: results.append((ok, message))  # noqa: E731
    window.interface_switcher.finished.connect(slot)
    try:
        started = window.interface_switcher.request(name, **options)
        if started and window.interface_switcher.pending is not None:
            run_until(app, lambda: window.interface_switcher.pending is None, timeout=5000)
    finally:
        window.interface_switcher.finished.disconnect(slot)
    return (results[-1] if results else (started, ""))


@pytest.mark.parametrize("typed, expected", [(None, 1.25), ("1.2", 1.2), ("8.4", 8.4)])
def test_switch_replay_position_uses_qt_baselines_and_preserves_untouched_axes(make_window, app, typed, expected):
    window = make_window()
    controller = window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Move", 10, 0, [])
    doc.set_entry_field(0, "position", (1.25, 2.125, 3.125))
    # Mark the model saved without disk writes or the replay codec's position
    # quantization on decode, retaining the exact values under review.
    doc._saved = doc.to_bytes()
    doc._undo.clear()
    dock = window.events_dock
    assert dock.x.value() == 1.3 and doc.entry(0).position == (1.25, 2.125, 3.125)
    changed = typed is not None and float(typed) != dock.x.value()
    expected = expected if changed else 1.25
    before = doc.to_bytes(), len(doc._undo)
    if typed is not None:
        type_pending(dock.x, typed)
    assert window.shell.validate_pending() is None
    assert any(edit.key == "events.entries" for edit in window.shell.binder._prepared) == changed
    assert switch(window, app, "modern") == (True, "")
    assert doc.entry(0).position == pytest.approx((expected, 2.125, 3.125))
    # Some kernels quantize replay coordinates: a captured edit can change the
    # live model while still encoding to the same position bin.
    bytes_changed = doc.to_bytes() != before[0]
    assert len(doc._undo) == before[1] + bytes_changed
    assert doc.dirty == bytes_changed
    if not changed:
        assert doc.to_bytes() == before[0]
    elif bytes_changed:
        assert doc.undo() and doc.to_bytes() == before[0] and not doc.dirty


@pytest.mark.parametrize("typed", [None, "1.2"])
@pytest.mark.parametrize("finish", [False, True])
def test_switch_features_float_uses_qt_baseline(map_window, app, typed, finish):
    window = map_window
    controller = window.controllers.decals
    assert controller.set("scale_x", 1.25)
    spin = window.features_dock.controls["decals"]["scale_x"]
    # Exercise an actual half-decimal Qt display on a generated Features field.
    blocked = spin.blockSignals(True)
    spin.setDecimals(1)
    spin.blockSignals(blocked)
    controller.changed.emit("scale_x")  # repopulate and capture the new display's baseline
    assert spin.value() == 1.3
    if typed is not None:
        type_pending(spin, typed)
    if finish:
        spin.interpretText()
        spin.editingFinished.emit()
    assert switch(window, app, "modern") == (True, "")
    assert controller.get("scale_x") == (1.25 if typed is None else 1.2)


@pytest.mark.parametrize("finish", [False, True])
def test_properties_float_edit_preserves_exact_untouched_axes(make_window, object_map, app, finish):
    window = make_window()
    window.show_document(object_map[0])
    doc = window.document
    doc.move_object(11, 1.25, 2.1251234)
    window._set_selection([11])
    original = doc.object(11).position
    spin = window.properties_dock.x
    type_pending(spin, "35")
    if finish:
        spin.interpretText()
        spin.editingFinished.emit()
    assert switch(window, app, "modern") == (True, "")
    assert doc.object(11).position[:2] == (35.0, original[1])  # land Z follows the terrain at the new X


@pytest.mark.parametrize("name, phase", [(name, phase) for phase in ("early", "body", "complete")
                                       for name, _ in LegacyShell.DOCKS]
                         + [(name, phase) for phase in ("attachment", "factory")
                            for name in ("cinematics", "events")])
def test_failed_legacy_dock_constructor_releases_allocations_and_callbacks(make_window, app, monkeypatch,
                                                                         name, phase):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QDockWidget
    import shiboken6
    from tededit.ui.shells import legacy

    window = make_window()
    controller = window.controllers.events
    controller.new()
    controller.document.add_entry("Move", 10, 0, [])
    window.controllers.cinematics.new()
    controller.set("frame", 7)
    assert switch(window, app, "modern") == (True, "")
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    doc = controller.document
    documents = (doc, window.session.cinematic_document)
    callbacks = [tuple(d.callbacks) for d in documents]
    cls = getattr(legacy, {"layers": "LayersDock", "tools": "ToolsDock", "objects": "ObjectsDock",
                          "properties": "PropertiesDock", "placement": "PlacementDock",
                          "cinematics": "CinematicsDock", "events": "EventsDock",
                          "settings": "SettingsDock", "features": "FeaturesDock"}[name])
    allocated = []
    original = cls.__init__

    def initialize(dock, *args, **kwargs):
        allocated.append(dock)
        original(dock, *args, **kwargs)
        if phase == "complete":
            raise RuntimeError("constructor failure")

    method = {"early": "setObjectName", "attachment": "_attach"}.get(phase, "setWidget")
    original_method = getattr(cls, method)

    def fail_inside(dock, *args, **kwargs):
        original_method(dock, *args, **kwargs)
        raise RuntimeError("constructor failure")

    def fail_factory(*args, **kwargs):
        cls(*args, **kwargs)
        raise RuntimeError("constructor failure")

    with monkeypatch.context() as patch:
        patch.setattr(cls, "__init__", initialize)
        if phase == "factory":
            patch.setattr(legacy, cls.__name__, fail_factory)
        elif phase != "complete":
            patch.setattr(cls, method, fail_inside)
        ok, message = switch(window, app, "legacy", workspace=0)
        assert not ok and "constructor failure" in message
        assert window.shell.name == "modern" and window.session.playback["replay"] == 7
        assert [tuple(d.callbacks) for d in documents] == callbacks
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert allocated and all(not shiboken6.isValid(dock) for dock in allocated)
        assert window.findChildren(QDockWidget) == []
    assert switch(window, app, "legacy", workspace=0) == (True, "")
    live = window.events_dock
    assert sum(callback == live._document_changed for callback in doc.callbacks) == 1
    assert len(doc.callbacks) == len(callbacks[0]) + 1
    live.show()
    live.raise_()
    app.processEvents()
    live.table.editItem(live.table.item(0, 0))
    app.processEvents()
    assert live.pending_delegate.active is not None
    type_pending(live.pending_delegate.active[0], "30")
    assert switch(window, app, "modern") == (True, "")
    assert doc.entry(0).frame == 30 and window.session.playback["replay"] == 7
    assert [tuple(d.callbacks) for d in documents] == callbacks


@pytest.mark.parametrize("part", ["root", "context", "rail", "viewport", "status"])
def test_failed_modern_widget_constructor_deletes_partial_shell(make_window, app, monkeypatch, part):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QFrame
    import shiboken6
    from tededit.ui.shells.modern import StatusStrip

    window = make_window()
    cls = StatusStrip if part == "status" else QFrame
    nth = 0 if part == "status" else ["root", "context", "rail", "viewport"].index(part)
    original, allocated = cls.__init__, []

    def initialize(widget, *args, **kwargs):
        original(widget, *args, **kwargs)
        allocated.append(widget)
        if len(allocated) == nth + 1:
            raise RuntimeError("modern constructor failure")

    with monkeypatch.context() as patch:
        patch.setattr(cls, "__init__", initialize)
        ok, message = switch(window, app, "modern")
        assert not ok and "modern constructor failure" in message and window.shell.name == "legacy"
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert allocated and all(not shiboken6.isValid(widget) for widget in allocated)
    assert switch(window, app, "modern") == (True, "")


@pytest.mark.parametrize("start_in_3d", [False, True])
def test_d3d_shell_switch_resizes_renderer_at_most_once_per_direction(make_window, app, monkeypatch, start_in_3d):
    from tededit.ui import d3d_view
    from test_d3d_view_lifecycle import FakeRenderer

    class ShellD3DView(d3d_view.D3DView):
        def __getattr__(self, name):
            if name.startswith("set_"):
                return lambda *args, **kwargs: None
            raise AttributeError(name)

    window = make_window()
    calls = []
    monkeypatch.setattr(FakeRenderer, "resize", lambda self, *size: calls.append(size))
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", ShellD3DView)
    if start_in_3d:
        window.tabs.setCurrentIndex(1)
        app.processEvents()
    view = None
    try:
        for name in ("modern", "legacy"):
            calls.clear()
            assert switch(window, app, name, workspace=1) == (True, "")
            app.processEvents()
            view = window.terrain_view
            assert isinstance(view, ShellD3DView) and view.renderer is not None
            assert len(calls) <= 1, (name, calls)
            assert not calls or calls == [view._pixel_size()]
            assert not view.rendering_suspended and not view._failed
    finally:
        if view is not None:
            view.cleanup()


def test_switch_to_modern_and_back_commits_and_persists(map_window, app):
    window = map_window
    hub = window.controllers
    hub.session_controller.set("tool", "Raise", force=True)
    ids = [obj.objectid for obj in window.model.objects][:2]
    window._set_selection(ids)
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    window._document_changed(window.document)
    labels = list(window.document.history.labels)
    assert switch(window, app, "modern") == (True, "")
    assert window.shell.name == "modern" and window.settings.value("interface") == "modern"
    view = window.terrain_view
    camera = (view.camera.yaw_deg, view.camera.distance)
    assert switch(window, app, "legacy") == (True, "")
    assert window.shell.name == "legacy" and window.settings.value("interface") == "legacy"
    assert hub.tool() == "Raise" and tuple(window.session.selection) == tuple(ids)
    assert list(window.document.history.labels) == labels and window.document.dirty
    assert window.terrain_view is view and (view.camera.yaw_deg, view.camera.distance) == camera
    assert [t["destination"] for t in window.interface_switcher.timings] == ["modern", "legacy"]
    assert not window.interface_switcher.blocker.active and not view.suspended
    assert all(getattr(window, f"{name}_dock") is not None for name in DOCK_NAMES)


def test_switch_refused_while_modal_dialog_open(map_window, app):
    window = map_window
    box = QMessageBox(QMessageBox.Icon.Information, "Busy", "A dialog", parent=window)
    box.setWindowModality(Qt.WindowModality.ApplicationModal)
    box.show()
    app.processEvents()
    try:
        ok, message = switch(window, app, "modern")
        assert not ok and "dialog" in message
        assert window.shell.name == "legacy" and window.settings.value("interface") is None
    finally:
        box.close()
        box.deleteLater()


def test_a_second_request_while_pending_is_refused(map_window, app, fake_3d):
    window = map_window
    fake_3d.present_after_ms = 200
    switcher = window.interface_switcher
    assert switcher.request("modern")
    assert switcher.pending is not None
    assert not switcher.request("legacy")
    run_until(app, lambda: switcher.pending is None)
    assert window.shell.name == "modern"


def test_input_is_blocked_while_pending(map_window, app, fake_3d):
    window = map_window
    fake_3d.present_after_ms = 200
    switcher = window.interface_switcher
    assert switcher.request("modern")
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    QApplication.sendEvent(window.view, event)
    assert switcher.blocker.blocked >= 1
    run_until(app, lambda: switcher.pending is None)
    assert not switcher.blocker.active


def test_invalid_field_aborts_and_focuses_it(map_window, app):
    window = map_window
    window.controllers.session_controller.set("tool", "Raise", force=True)   # brush fields enabled
    radius = window.tools_dock.radius
    radius.lineEdit().setText("")
    ok, message = switch(window, app, "modern")
    assert not ok and "Radius" in message
    assert window.shell.name == "legacy" and window.focusWidget() is radius
    radius.setValue(radius.value())


@pytest.mark.parametrize("stage", [None, "binding", "layout", "initialization"])
def test_pending_input_stroke_gestures_and_track_are_handled(map_window, app, stage):
    window = map_window
    hub = window.controllers
    hub.session_controller.set("tool", "Raise", force=True)
    assert hub.height.set("radius", 45.0) and hub.height.set("strength", 25.0)
    labels = list(window.document.history.labels)
    before = window.document.heights.copy()
    window._begin_stroke(3, 3)
    window._move_stroke(4, 4)
    assert window.document.history.stroke is not None
    assert np.any(window.document.heights != before)  # prove this is a real, interior stroke
    window.tools_dock.radius.lineEdit().setText("60")  # valid unfinished input, no mocked commit contract
    window.view._placement_drag = (1.0, 1.0, False)
    pending = hub.tracks.pending
    pending.active = True
    pending.points.extend([(40.0, 60.0), (60.0, 80.0)])
    points = tuple(pending.points)
    if stage is not None:
        window.interface_switcher.faults[stage] = f"{stage} boom"
    ok, message = switch(window, app, "modern")
    assert ok == (stage is None)
    assert message == "" if stage is None else f"{stage} boom" in message
    assert window.shell.name == ("modern" if stage is None else "legacy")
    assert hub.height.get("radius") == 60.0
    assert window.document.history.stroke is None and len(window.document.history.labels) == len(labels) + 1
    assert window.view._placement_drag is None
    assert hub.tracks.pending is pending and pending.active and tuple(pending.points) == points
    assert window.view.pending_track is pending
    assert window.document.history.labels[-1] == "Raise"
    assert window.document.undo()
    np.testing.assert_array_equal(window.document.heights, before)


@pytest.mark.parametrize("kind", ["properties", "settings", "cinematic", "replay", "delegate"])
def test_switch_validates_and_commits_actual_legacy_fields(map_window, app, object_map, settings_map, kind):
    window = map_window
    widget, doc, text, read = legacy_editor_case(window, kind, app, object_map, settings_map)
    before = document_bytes(doc)
    source = window.shell
    type_pending(widget, "99" if kind == "delegate" else "")
    ok, message = switch(window, app, "modern")
    assert not ok and message and window.shell is source
    assert document_bytes(doc) == before and window.settings.value("interface") is None
    type_pending(widget, text)
    assert switch(window, app, "modern") == (True, "")
    assert read() == float(text) and document_bytes(doc) != before
    assert doc.undo() and document_bytes(doc) == before


def test_total_frames_set_value_and_steps_update_controller_immediately(map_window):
    controller = map_window.controllers.events
    controller.new()
    doc = controller.document
    spin = map_window.events_dock.total_frames
    assert spin.isEnabled() and not spin.keyboardTracking()
    finished = []
    spin.editingFinished.connect(lambda: finished.append(True))
    spin.setValue(900)
    assert controller.get("total_frames") == doc.frame_count == 900
    spin.stepUp()
    assert controller.get("total_frames") == doc.frame_count == 901
    spin.stepDown()
    assert controller.get("total_frames") == doc.frame_count == 900
    assert finished == []  # no focus change, Enter or switch needed for these updates


def test_switch_preserves_pending_hard_point_name_and_typed_total_frames(map_window, app):
    from tededit.replay import hard_point_crc

    window = map_window
    controller = window.controllers.events
    controller.new()
    doc = controller.document
    doc.add_entry("Attack", 10, 0, [11])
    window.session.set_record("replay.row", 0)
    dock = window.events_dock
    dock.show()
    dock.raise_()
    app.processEvents()
    assert dock.hard_point_name.isEnabled() and not dock.total_frames.keyboardTracking()
    before = doc.frame_count, doc.entry(0).hard_point
    name = "HP_TURBOLASER_01"
    dock.hard_point_name.setText(name)  # leave the name pending; do not press Enter
    type_pending(dock.total_frames, "900")  # real QSpinBox text, no editingFinished
    assert (doc.frame_count, doc.entry(0).hard_point) == before
    assert dock.total_frames.lineEdit().text() == "900"
    assert switch(window, app, "modern") == (True, "")
    assert window.session.replay_document is doc
    assert doc.frame_count == 900 and doc.entry(0).hard_point == hard_point_crc(name)
    assert switch(window, app, "legacy", workspace=0) == (True, "")
    assert window.session.replay_document is doc
    assert doc.frame_count == 900 and doc.entry(0).hard_point == hard_point_crc(name)
    assert window.events_dock.total_frames.value() == 900
    assert window.events_dock.hard_point.value() == hard_point_crc(name)


def test_playback_survives_real_destination_construction_and_failure(map_window, app, monkeypatch):
    window = map_window
    c, e = window.controllers.cinematics, window.controllers.events
    c.new()
    e.new()
    e.document.add_entry("Move", 5, 0, [])
    window.session.set_record("replay.row", 0)
    c.set("frame", 13)
    e.set("frame", 7)
    assert switch(window, app, "modern") == (True, "")
    before = window.session.snapshot()
    writes = []
    window.session.playback_changed.connect(lambda kind, frame: writes.append((kind, frame)))
    build = LegacyShell.build

    def build_then_fail(shell):
        build(shell)  # actually construct Events with selected event 5 and playback 7
        assert window.session.playback == {"cinematic": 13, "replay": 7}
        raise RuntimeError("after real record dock construction")

    with monkeypatch.context() as patch:
        patch.setattr(LegacyShell, "build", build_then_fail)
        ok, message = switch(window, app, "legacy", workspace=0)
        assert not ok and "after real record dock construction" in message
        assert window.shell.name == "modern" and window.session.snapshot() == before and writes == []
    assert switch(window, app, "legacy", workspace=0) == (True, "")
    assert window.session.snapshot() == before and writes == []
    assert window.events_dock.current_frame.value() == 7 and e.document.entry(0).frame == 5
    assert window.cinematics_dock.current_frame.value() == 13


@pytest.mark.parametrize("text, valid", [("23", True), ("", False), ("999999999", False)])
def test_switch_handles_empty_replay_frame_pending_text(map_window, app, text, valid):
    window = map_window
    window.controllers.events.new()
    dock, doc = window.events_dock, window.session.replay_document
    before = doc.to_bytes(), len(doc._undo)
    assert dock.current_frame.isEnabled() and dock.selected_entry() is None
    type_pending(dock.current_frame, text)
    source = window.shell
    ok, message = switch(window, app, "modern")
    assert ok == valid and (doc.to_bytes(), len(doc._undo)) == before
    if valid:
        assert window.session.playback["replay"] == 23 and not doc.entries
        assert switch(window, app, "legacy", workspace=0) == (True, "")
        assert window.events_dock.current_frame.value() == 23
    else:
        assert message and window.shell is source and window.focusWidget() is dock.current_frame
        assert window.session.playback["replay"] == 0 and window.settings.value("interface") is None


def test_nondefault_panel_state_survives_success_and_rollback(make_window, app, settings_map, monkeypatch):
    window = make_window()
    window.show_document(settings_map[0])
    expected = set_nondefault_panel_state(window)
    assert switch(window, app, "modern") == (True, "")
    original_build = LegacyShell.build

    def build_then_fail(self):
        original_build(self)
        raise RuntimeError("after destination construction")

    with monkeypatch.context() as patch:
        patch.setattr(LegacyShell, "build", build_then_fail)
        assert not switch(window, app, "legacy")[0]
        assert panel_state(window) == expected and window.shell.name == "modern"
    for stage in ("binding", "layout", "initialization"):
        window.interface_switcher.faults[stage] = f"{stage} boom"
        assert not switch(window, app, "legacy", workspace=1)[0]
        assert panel_state(window) == expected and window.shell.name == "modern"
        assert window.settings.value("interface") == "modern"
    assert switch(window, app, "legacy", workspace=0) == (True, "")
    assert panel_state(window) == expected
    assert (window.tools_dock.height_map.minimum.value(), window.tools_dock.height_map.maximum.value()) == expected["height"]
    assert {g: s.currentData() for g, s in window.settings_dock.selectors.items()} == expected["targets"]


def test_injected_failures_roll_back(map_window, app):
    window = map_window
    for stage in ("construction", "binding", "layout", "initialization"):
        window.interface_switcher.faults[stage] = f"{stage} boom"
        ok, message = switch(window, app, "modern")
        assert not ok and f"{stage} boom" in message, stage
        assert window.shell.name == "legacy", stage
        assert all(getattr(window, f"{name}_dock").isVisible() for name in ("layers", "tools")), stage
        assert window.settings.value("interface") is None, stage
        assert f"{stage} boom" in window.statusBar().currentMessage(), stage
        assert not window.interface_switcher.blocker.active, stage


def test_deferred_rendering_failure_does_not_recreate_renderer(map_window, app, fake_3d):
    window = map_window
    fake_3d.fail_on_present = "device lost"
    ok, message = switch(window, app, "modern")
    assert not ok and "device lost" in message and window.shell.name == "legacy"
    # Rollback finishes before the queued renderer recovery. Wait for the
    # failed view to be released before asserting the Retry 3D contract.
    run_until(app, lambda: window.terrain_view is None and not window.renderer_recovery.recovery_pending)
    instances = tuple(fake_3d.instances)
    assert instances and window.terrain_view is None and window.renderer_failure == "device lost"
    fake_3d.fail_on_present = None
    ok, message = switch(window, app, "modern")
    assert not ok and "device lost" in message and window.shell.name == "legacy"
    assert tuple(fake_3d.instances) == instances and window.terrain_view is None
    assert window.interface_switcher.last_failure_stage == "initialization"
    assert window.settings.value("interface") is None
    window.retry_3d()
    app.processEvents()
    assert len(fake_3d.instances) == len(instances) + 1 and window.terrain_view is not None
    assert switch(window, app, "modern") == (True, "")


def test_deferred_presentation_timeout_rolls_back(map_window, app, fake_3d):
    window = map_window
    fake_3d.fail_on_present, fake_3d.present_after_ms = None, None
    window.interface_switcher.timeout_ms = 50
    ok, message = switch(window, app, "modern")
    assert not ok and "did not present" in message and window.shell.name == "legacy"
    assert window.settings.value("interface") is None


def test_modern_to_legacy_2d_commits_without_waiting_for_3d(map_window, app, fake_3d):
    window = map_window
    assert switch(window, app, "modern") == (True, "")
    fake_3d.present_after_ms = None          # the 3D view never presents again
    switcher = window.interface_switcher
    assert switcher.request("legacy", workspace=0)
    assert switcher.pending is None and window.shell.name == "legacy"
    assert window.view_host.current_workspace() == 0 and window.view.isVisible()


def test_background_result_during_pending_switch_is_applied(map_window, app, fake_3d):
    window = map_window
    window.tabs.setCurrentIndex(1)                 # create the 3D view first
    view = window.terrain_view
    fake_3d.present_after_ms = 200
    key = ("textures", window._game_generation, window._map_generation, (), False, (), None)
    window._textures_requested = key
    images = {0: object()}
    seen = []
    view.set_textures = seen.append
    assert window.interface_switcher.request("modern")
    window._task_finished(key, (images, []))       # a worker result arrives mid-transaction
    run_until(app, lambda: window.interface_switcher.pending is None)
    assert seen == [images] and window.shell.name == "modern" and window.terrain_view is view


def test_close_during_pending_switch_rolls_back_then_prompts(map_window, app, fake_3d, monkeypatch):
    window = map_window
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *args: asked.append(args[1]) or QMessageBox.StandardButton.Cancel)
    fake_3d.present_after_ms = None
    assert window.interface_switcher.request("modern")
    window.close()
    assert window.interface_switcher.pending is None and window.shell.name == "legacy"
    assert asked == ["Unsaved map changes"] and window.isVisible()


def test_corrupt_saved_interface_and_layout_fall_back_to_legacy_defaults(app, fake_3d, monkeypatch):
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    settings = main_window.QSettings("tededit", "tededit")
    settings.setValue("interface", "foo")
    settings.setValue("windowState", QByteArray(b"garbage"))
    settings.setValue("modernLayout", QByteArray(b"\xff not json"))
    settings.sync()
    window = MainWindow()
    window.show()
    try:
        assert window.layout_restored[1] is False and window.shell.name == "legacy"
        assert window.apply_saved_interface() and window.shell.name == "legacy"
        window.settings.setValue("interface", "modern")
        window.apply_saved_interface()
        run_until(app, lambda: window.interface_switcher.pending is None)
        assert window.shell.name == "modern" and window.shell.entry == ""
        assert window.settings.value("interface") == "modern"
    finally:
        window.autosave.close()
        window.deleteLater()
        app.processEvents()
