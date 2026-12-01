"""The interface switch transaction (§2.4) with a substitute 3D view (offscreen)."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from PySide6.QtCore import QByteArray, QEvent, QPoint, QPointF, QRect, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QMessageBox, QWidget

from tededit import brushes
from tededit.brushes import Brush
from tededit.document import MapDocument
from tededit.cinematic import CinematicDocument
from tededit.controllers.sequences import EventsController
from tededit.replay import ReplayDocument
from tededit.session import SessionSnapshot
from tededit.ui import main_window
from tededit.ui.main_window import MainWindow
from tededit.ui.d3d_view import D3DView
from tededit.ui.interface_toggle import ACCESSIBLE_NAME, TOOLTIP, InterfaceToggle
from tededit.ui.shells.context_bar import ContextBar
from tededit.ui.shells.legacy import LegacyShell
from tededit.ui.shells.modern import ModernShell
from test_ui_shells import (DOCK_NAMES, FakeTerrainView, app, fake_3d, make_map, make_window,  # noqa: F401
                            map_window, run_until, object_map, settings_map, legacy_editor_case,
                            document_bytes, type_pending, set_nondefault_panel_state, panel_state)


ROLLBACK_ENTRY_FRAME = 5
ROLLBACK_CINEMATIC_FRAME = 13
ROLLBACK_REPLAY_FRAME = 7

class ShellD3DView(D3DView):
    def editing_capabilities(self):
        from tededit.ui.recovery import DELIVERED_EDITING
        return DELIVERED_EDITING

    def __getattr__(self, name):
        if name.startswith("set_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)


def switch(window, app, name, **options):
    """Request a switch and spin until the transaction ends; returns (ok, message).

    The first finished result is the requested transaction's: automatic
    recovery may start and finish a follow-up switch inside the same wait."""
    results = []
    slot = lambda destination, ok, message: results.append((ok, message))  # noqa: E731
    window.interface_switcher.finished.connect(slot)
    try:
        started = window.interface_switcher.request(name, **options)
        if started and window.interface_switcher.pending is not None:
            run_until(app, lambda: window.interface_switcher.pending is None, timeout=5000)
    finally:
        window.interface_switcher.finished.disconnect(slot)
    return (results[0] if results else (started, ""))


@pytest.mark.parametrize("typed, expected", [(None, 1.25), ("1.2", 1.2), ("8.4", 8.4)])
def test_switch_replay_position_uses_qt_baselines_and_preserves_untouched_axes(
    make_window: Callable[[], MainWindow], app: QApplication, typed: str | None, expected: float,
) -> None:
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
    window.events_dock.show()
    window.events_dock.raise_()
    app.processEvents()
    dock: QDockWidget = window.events_dock.ensure_built()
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
def test_switch_features_float_uses_qt_baseline(
    map_window: MainWindow, app: QApplication, typed: str | None, finish: bool,
) -> None:
    window = map_window
    controller = window.controllers.decals
    assert controller.set("scale_x", 1.25)
    window.features_dock.show()
    window.features_dock.tabs.setCurrentIndex(0)
    app.processEvents()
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
def test_properties_float_edit_preserves_exact_untouched_axes(
    make_window: Callable[[], MainWindow], object_map: tuple[MapDocument, bytes], app: QApplication, finish: bool,
) -> None:
    window = make_window()
    window.show_document(object_map[0])
    doc = window.document
    doc.move_object(11, 1.25, 2.1251234)
    window._set_selection([11])
    window.flush_chrome()
    original = doc.object(11).position
    window.properties_dock.show()
    window.properties_dock.raise_()
    app.processEvents()
    spin = window.properties_dock.x
    type_pending(spin, "35")
    if finish:
        spin.interpretText()
        spin.editingFinished.emit()
    assert switch(window, app, "modern") == (True, "")
    assert doc.object(11).position[:2] == (35.0, original[1])  # land Z follows the terrain at the new X


@pytest.mark.parametrize("name, phase", [(name, phase) for phase in ("early", "body", "complete")
                                       for name, _ in LegacyShell.DOCKS if name != "tool_pane"]
                         + [(name, phase) for phase in ("attachment", "factory")
                            for name in ("cinematics", "events")])
def test_failed_legacy_dock_constructor_releases_allocations_and_callbacks(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
    name: str, phase: str,
) -> None:
    from PySide6.QtCore import QCoreApplication
    import shiboken6
    from tededit.ui.shells import legacy
    from tededit.ui.classic.lazy_dock import LazyDock

    window: MainWindow = make_window()
    controller: EventsController = window.controllers.events
    controller.new()
    controller.document.add_entry("Move", 10, 0, [])
    window.controllers.cinematics.new()
    controller.set("frame", 7)
    assert switch(window, app, "modern") == (True, "")
    # A fresh shell creates envelopes during the swap, never their editor bodies.
    window.interface_switcher.release_parked()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    doc: ReplayDocument = controller.document
    documents: tuple[ReplayDocument, CinematicDocument] = (doc, window.session.cinematic_document)
    callbacks: list[tuple[Callable[..., object], ...]] = [tuple(document.callbacks) for document in documents]
    session_before: SessionSnapshot = window.session.snapshot()
    cls: type[QDockWidget] = getattr(legacy, {
        "layers": "LayersDock", "tools": "ToolsDock", "objects": "ObjectsDock",
        "properties": "PropertiesDock", "placement": "PlacementDock",
        "cinematics": "CinematicsDock", "events": "EventsDock",
        "settings": "SettingsDock", "features": "FeaturesDock", "gameplay": "GameplayDock",
        "check": "CheckDock", "game_log": "GameLogDock", "prefabs": "PrefabsDock", "console": "ConsoleDock",
    }[name])
    allocated: list[QDockWidget] = []
    original: Callable[..., None] = cls.__init__

    def initialize(dock: QDockWidget, *args: Any, **kwargs: Any) -> None:
        allocated.append(dock)
        original(dock, *args, **kwargs)
        if phase == "complete":
            raise RuntimeError("constructor failure")

    method: str = {"early": "setObjectName", "attachment": "_attach"}.get(phase, "setWidget")
    owner: type[Any] = cls
    if phase == "attachment":
        owner = cls.__init__.__globals__[cls.__name__.replace("Dock", "Editor")]
    original_method: Callable[..., None] = getattr(owner, method)

    def fail_inside(dock: QDockWidget, *args: Any, **kwargs: Any) -> None:
        original_method(dock, *args, **kwargs)
        raise RuntimeError("constructor failure")

    def fail_factory(*args: Any, **kwargs: Any) -> None:
        cls(*args, **kwargs)
        raise RuntimeError("constructor failure")

    with monkeypatch.context() as patch:
        patch.setattr(cls, "__init__", initialize)
        if phase == "factory":
            patch.setattr(legacy, cls.__name__, fail_factory)
        elif phase != "complete":
            patch.setattr(owner, method, fail_inside)
        assert switch(window, app, "legacy", workspace="2d") == (True, "")
        shell: LegacyShell = window.shell
        envelope: LazyDock = shell.docks[name]
        assert allocated == [] and not envelope.is_built
        assert [tuple(document.callbacks) for document in documents] == callbacks
        allocations_before: tuple[QWidget, ...] = tuple(shell._allocations)
        with pytest.raises(RuntimeError, match="constructor failure"):
            envelope.ensure_built()
        assert window.shell is shell and window.session.snapshot() == session_before
        assert window.session.playback["replay"] == 7 and not envelope.is_built
        assert [tuple(document.callbacks) for document in documents] == callbacks
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert allocated and all(not shiboken6.isValid(dock) for dock in allocated)
        assert tuple(shell._allocations) == allocations_before
        assert set(window.findChildren(QDockWidget)) == set(shell.docks.values())
    # A patched factory is captured by its envelope; a new shell retries the normal factory.
    assert switch(window, app, "modern") == (True, "")
    window.interface_switcher.release_parked()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    live: LazyDock = window.events_dock
    live.ensure_built()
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
    assert [tuple(document.callbacks) for document in documents] == callbacks


@pytest.mark.parametrize("phase", ["early", "complete"])
def test_failed_legacy_dock_envelope_constructor_deletes_partial_shell(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    from PySide6.QtCore import QCoreApplication
    import shiboken6
    from tededit.ui.classic.lazy_dock import LazyDock

    window: MainWindow = make_window()
    assert switch(window, app, "modern") == (True, "")
    window.interface_switcher.release_parked()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    before: SessionSnapshot = window.session.snapshot()
    allocated: list[LazyDock] = []
    original: Callable[..., None] = LazyDock.__init__
    original_name: Callable[..., None] = LazyDock.setObjectName

    def initialize(envelope: LazyDock, *args: Any, **kwargs: Any) -> None:
        allocated.append(envelope)
        original(envelope, *args, **kwargs)
        raise RuntimeError("envelope constructor failure")

    def fail_name(envelope: LazyDock, name: str) -> None:
        original_name(envelope, name)
        raise RuntimeError("envelope constructor failure")

    with monkeypatch.context() as patch:
        patch.setattr(LazyDock, "__init__", initialize)
        if phase == "early":
            patch.setattr(LazyDock, "setObjectName", fail_name)
        ok, message = switch(window, app, "legacy", workspace="2d")
        assert not ok and "envelope constructor failure" in message
        assert window.shell.name == "modern" and window.session.snapshot() == before
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert allocated and all(not shiboken6.isValid(envelope) for envelope in allocated)
        assert window.findChildren(QDockWidget) == []
    assert switch(window, app, "legacy", workspace="2d") == (True, "")


@pytest.mark.parametrize("part", ["root", "context", "rail", "viewport", "status"])
def test_failed_modern_widget_constructor_deletes_partial_shell(make_window, app, monkeypatch, part):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QFrame
    import shiboken6
    from tededit.ui.shells.modern import StatusStrip

    window = make_window()
    window.interface_switcher.release_parked()   # build inside the switch, not the idle prebuild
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

    window = make_window()
    calls = []
    monkeypatch.setattr(FakeRenderer, "resize", lambda self, *size: calls.append(size))
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", ShellD3DView)
    if start_in_3d:
        window.view_host.show_workspace("3d")
        app.processEvents()
        # The new 3D view's minimum frees central width, and the Legacy dock
        # columns regrow toward their size hints. Settle that before switching.
        QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
    view = None
    try:
        for name in ("modern", "legacy"):
            calls.clear()
            assert switch(window, app, name, workspace="3d") == (True, "")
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


def test_invalid_field_aborts_and_focuses_it(map_window: MainWindow, app: QApplication) -> None:
    window = map_window
    window.controllers.session_controller.set("tool", "Raise", force=True)   # brush fields enabled
    window.tools_dock.show()
    app.processEvents()
    radius = window.tools_dock.radius
    radius.lineEdit().setText("")
    ok, message = switch(window, app, "modern")
    assert not ok and "Radius" in message
    assert window.shell.name == "legacy" and window.focusWidget() is radius
    radius.setValue(radius.value())


@pytest.mark.parametrize("stage", [None, "binding", "layout", "initialization"])
def test_pending_input_stroke_gestures_and_track_are_handled(
    map_window: MainWindow, app: QApplication, stage: str | None,
) -> None:
    window = map_window
    hub = window.controllers
    hub.session_controller.set("tool", "Raise", force=True)
    assert hub.height.set("radius", 45.0) and hub.height.set("strength", 25.0)
    window.tools_dock.show()
    app.processEvents()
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
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.session.replay_document is doc
    assert doc.frame_count == 900 and doc.entry(0).hard_point == hard_point_crc(name)
    assert window.events_dock.total_frames.value() == 900
    assert window.events_dock.hard_point.value() == hard_point_crc(name)


def test_playback_survives_real_shell_construction_rollback(
    map_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = map_window
    window.controllers.cinematics.new()
    window.controllers.events.new()
    window.controllers.events.document.add_entry("Move", ROLLBACK_ENTRY_FRAME, 0, [])
    window.session.set_record("replay.row", 0)
    window.controllers.cinematics.set("frame", ROLLBACK_CINEMATIC_FRAME)
    window.controllers.events.set("frame", ROLLBACK_REPLAY_FRAME)
    assert switch(window, app, "modern") == (True, "")
    before: SessionSnapshot = window.session.snapshot()
    writes: list[tuple[str, int]] = []
    build: Callable[[LegacyShell], None] = LegacyShell.build

    def _on_session_playback_changed(kind: str, frame: int) -> None:
        writes.append((kind, frame))

    def build_then_fail(shell: LegacyShell) -> None:
        build(shell)
        assert not shell.docks["events"].is_built and not shell.docks["cinematics"].is_built
        assert window.session.playback == {"cinematic": ROLLBACK_CINEMATIC_FRAME, "replay": ROLLBACK_REPLAY_FRAME}
        raise RuntimeError("after real shell construction")

    window.session.playback_changed.connect(_on_session_playback_changed)
    window.interface_switcher.release_parked()
    with monkeypatch.context() as patch:
        patch.setattr(LegacyShell, "build", build_then_fail)
        result: tuple[bool, str] = switch(window, app, "legacy", workspace="2d")
        assert not result[0] and "after real shell construction" in result[1]
        assert window.shell.name == "modern"
        assert window.session.snapshot() == before and writes == []
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.session.snapshot() == before and writes == []
    assert window.events_dock.current_frame.value() == ROLLBACK_REPLAY_FRAME
    assert window.controllers.events.document.entry(0).frame == ROLLBACK_ENTRY_FRAME
    assert window.cinematics_dock.current_frame.value() == ROLLBACK_CINEMATIC_FRAME


@pytest.mark.parametrize("dock_name", ["events", "cinematics"])
def test_playback_survives_real_destination_construction_and_failure(
    map_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch, dock_name: str,
) -> None:
    window: MainWindow = map_window
    window.controllers.cinematics.new()
    window.controllers.events.new()
    window.controllers.events.document.add_entry("Move", 5, 0, [])
    window.session.set_record("replay.row", 0)
    window.session.set_record("cinematic.slot", 0)
    window.session.set_record("cinematic.row", -1)
    window.controllers.cinematics.set("frame", 13)
    window.controllers.events.set("frame", 7)
    assert switch(window, app, "modern") == (True, "")
    before: SessionSnapshot = window.session.snapshot()
    writes: list[tuple[str, int]] = []

    def _on_session_playback_changed(kind: str, frame: int) -> None:
        writes.append((kind, frame))

    window.session.playback_changed.connect(_on_session_playback_changed)
    window.interface_switcher.release_parked()
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    shell: LegacyShell = window.shell
    assert not shell.docks["events"].is_built and not shell.docks["cinematics"].is_built
    from tededit.ui.events_dock import EventsDock
    from tededit.ui.cinematics import CinematicsDock

    editor_class: type[QDockWidget] = EventsDock if dock_name == "events" else CinematicsDock
    initialize: Callable[..., None] = editor_class.__init__

    def construct_then_fail(editor: QDockWidget, *args: Any, **kwargs: Any) -> None:
        initialize(editor, *args, **kwargs)
        raise RuntimeError("after real editor construction")

    with monkeypatch.context() as patch:
        patch.setattr(editor_class, "__init__", construct_then_fail)
        with pytest.raises(RuntimeError, match="after real editor construction"):
            shell.docks[dock_name].ensure_built()
        assert not shell.docks[dock_name].is_built
        assert window.session.snapshot() == before and writes == []
    shell.docks["events"].ensure_built()
    shell.docks["cinematics"].ensure_built()
    assert window.events_dock.current_frame.value() == 7
    assert window.controllers.events.document.entry(0).frame == 5
    assert window.cinematics_dock.current_frame.value() == 13
    assert window.session.snapshot() == before and writes == []


@pytest.mark.parametrize("text, valid", [("23", True), ("", False), ("999999999", False)])
def test_switch_handles_empty_replay_frame_pending_text(
    map_window: MainWindow, app: QApplication, text: str, valid: bool,
) -> None:
    window = map_window
    window.controllers.events.new()
    dock, doc = window.events_dock, window.session.replay_document
    dock.show()
    dock.raise_()
    app.processEvents()
    before = doc.to_bytes(), len(doc._undo)
    assert dock.current_frame.isEnabled() and dock.selected_entry() is None
    type_pending(dock.current_frame, text)
    source = window.shell
    ok, message = switch(window, app, "modern")
    assert ok == valid and (doc.to_bytes(), len(doc._undo)) == before
    if valid:
        assert window.session.playback["replay"] == 23 and not doc.entries
        assert switch(window, app, "legacy", workspace="2d") == (True, "")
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

    window.interface_switcher.release_parked()
    with monkeypatch.context() as patch:
        patch.setattr(LegacyShell, "build", build_then_fail)
        assert not switch(window, app, "legacy")[0]
        assert panel_state(window) == expected and window.shell.name == "modern"
    for stage in ("binding", "layout", "initialization"):
        window.interface_switcher.faults[stage] = f"{stage} boom"
        assert not switch(window, app, "legacy", workspace="3d")[0]
        assert panel_state(window) == expected and window.shell.name == "modern"
        assert window.settings.value("interface") == "modern"
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert panel_state(window) == expected
    assert (window.tools_dock.height_map.minimum.value(), window.tools_dock.height_map.maximum.value()) == expected["height"]
    assert {g: s.currentData() for g, s in window.settings_dock.selectors.items()} == expected["targets"]


def test_injected_failures_roll_back(map_window: MainWindow, app: QApplication) -> None:
    window = map_window
    window.layers_dock.show()
    window.tools_dock.show()
    app.processEvents()
    for stage in ("construction", "binding", "layout", "initialization"):
        window.interface_switcher.faults[stage] = f"{stage} boom"
        ok, message = switch(window, app, "modern")
        assert not ok and f"{stage} boom" in message, stage
        assert window.shell.name == "legacy", stage
        assert all(getattr(window, f"{name}_dock").isVisible() for name in ("layers", "tools")), stage
        assert window.settings.value("interface") is None, stage
        assert f"{stage} boom" in window.statusBar().currentMessage(), stage
        assert not window.interface_switcher.blocker.active, stage


@pytest.mark.parametrize("source_name", ["legacy", "modern"])
@pytest.mark.parametrize("present_keys", range(8))
@pytest.mark.parametrize("step", ["park", "serialize", "release", "windowState", "modernLayout", "interface"])
def test_commit_failure_restores_settings_and_can_retry(make_window, app, monkeypatch,
                                                      source_name, present_keys, step):
    window = make_window()
    if source_name == "modern":
        assert switch(window, app, "modern") == (True, "")
    source, switcher = window.shell, window.interface_switcher
    destination = "modern" if source_name == "legacy" else "legacy"
    from tededit.ui.shells import shell_class

    keys = ("interface", "windowState", "modernLayout")
    for index, key in enumerate(keys):
        if present_keys & (1 << index):
            window.settings.setValue(key, source_name if key == "interface" else QByteArray(b"old layout"))
        else:
            window.settings.remove(key)
    before = [(window.settings.contains(key), window.settings.value(key)) for key in keys]
    writes, failed = [], []
    original_write = window.settings.setValue

    def write(key, value):
        writes.append(key)
        original_write(key, value)
        if key == step and not failed:
            failed.append(step)
            raise RuntimeError("commit boom")  # include writes which mutate before raising

    def fail_once(original):
        def call(*args, **kwargs):
            result = original(*args, **kwargs)
            if not failed:
                failed.append(step)
                raise RuntimeError("commit boom")
            return result
        return call

    with monkeypatch.context() as patch:
        patch.setattr(window.settings, "setValue", write)
        if step in ("park", "release"):
            method = "_park" if step == "park" else "_release_view"
            patch.setattr(switcher, method, fail_once(getattr(switcher, method)))
        elif step == "serialize":
            cls = shell_class(destination)
            patch.setattr(cls, "save_layout", fail_once(cls.save_layout))
        ok, message = switch(window, app, destination)
    assert failed == [step] and not ok and "commit boom" in message
    assert switcher.last_failure_stage == "commit" and "during commit" in message
    assert [(window.settings.contains(key), window.settings.value(key)) for key in keys] == before
    if step in ("park", "serialize", "release"):
        assert writes == []
    assert window.shell is source and not source._parked and source.name not in switcher.parked
    assert switcher.pending is None and not switcher.blocker.active and window.updatesEnabled()
    assert window.layout().isEnabled() and window.view_host._held_layout is None
    assert window._shell_refresh_depth == 0 and not window.controllers.defer_refresh and not window.binder.deferred
    assert window.terrain_view is None or not window.terrain_view.rendering_suspended
    window.controllers.events.new()
    window.controllers.events.document.add_entry("Move", 10, 0, [])
    assert window.controllers.events.document.undo()  # the restored editor remains usable
    assert switch(window, app, destination) == (True, "")
    assert window.settings.value("interface") == destination
    assert all(window.settings.contains(key) for key in keys)
    assert window.settings.value("windowState") != QByteArray(b"old layout")
    assert window.settings.value("modernLayout") != QByteArray(b"old layout")


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("stage", ["construction", "binding", "layout", "initialization", "rendering", "timeout", "commit"])
def test_rollback_preserves_outer_refresh(make_window, app, fake_3d, monkeypatch, depth, stage):
    window = make_window()
    switcher, source = window.interface_switcher, window.shell
    # Observe rollback itself, before any renderer recovery can start a separate switch.
    window.renderer_recovery.cancel_recovery()
    switcher.finished.disconnect(window.renderer_recovery._switch_finished)
    for _ in range(depth):
        window._begin_shell_refresh()
    before = (window._shell_refresh_depth, window.controllers.defer_refresh, window.binder.deferred)
    refreshed = []
    original_refresh = window.binder.refresh
    monkeypatch.setattr(window.binder, "refresh", lambda: refreshed.append(True) or original_refresh())
    if stage in ("rendering", "timeout"):
        fake_3d.present_after_ms = None
        assert switcher.request("modern") and switcher.pending.stage == "rendering"
        if stage == "rendering":
            window.terrain_view.failed.emit("rendering boom")
        else:
            switcher._timed_out()
    else:
        if stage == "commit":
            original_release = switcher._release_view
            failed = []

            def fail_release(p):
                original_release(p)
                if not failed:
                    failed.append(True)
                    raise RuntimeError("commit boom")
            monkeypatch.setattr(switcher, "_release_view", fail_release)
        else:
            switcher.faults[stage] = f"{stage} boom"
        assert not switch(window, app, "modern")[0]
    assert switcher.pending is None and window.shell is source and not source._parked
    assert switcher.last_failure_stage == stage
    assert (window._shell_refresh_depth, window.controllers.defer_refresh, window.binder.deferred) == before
    assert refreshed == []
    window._request_actions()
    for remaining in reversed(range(depth)):
        window._end_shell_refresh()
        assert window._shell_refresh_depth == remaining
        assert window.controllers.defer_refresh == window.binder.deferred == bool(remaining)
    assert refreshed == [True] and not window._actions_requested
    assert not switcher.blocker.active and window.updatesEnabled()


@pytest.mark.parametrize("kind", ["terrain", "objects"])
def test_switch_drains_requests_from_availability_notifications(make_window, object_map, fake_3d,
                                                               monkeypatch, kind):
    from tededit.ui.bindings import Binder

    window = make_window()
    window.show_document(object_map[0])
    delivered, refreshed = [], []
    original = Binder.refresh

    def refresh(binder, *args):
        if binder is window.binder and window.shell.name == "modern" and not binder.deferred:
            refreshed.append(True)
        return original(binder, *args)

    monkeypatch.setattr(Binder, "refresh", refresh)

    def notify():
        if window.shell.name != "modern" or not window._shell_refresh_notifications or delivered:
            return
        delivered.append(True)
        if kind == "terrain":
            brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
        else:
            window._set_selection([11])

    window.controllers.session_controller.availability_changed.connect(notify)
    fake_3d.present_after_ms = None
    assert window.interface_switcher.request("modern")
    # No event-loop spin: the release must have applied requests on return.
    assert delivered == [True]
    if kind == "terrain":
        assert window.document.dirty and " *" in window.windowTitle()
        assert window.undo_action.text() == "Undo Raise"
    else:
        assert window.document.selection == {11} and window.delete_action.isEnabled()
    assert not window._actions_requested and not window._object_actions_requested
    assert window._shell_refresh_depth == window._shell_refresh_notifications == 0
    assert not window.controllers.defer_refresh and not window.binder.deferred
    assert refreshed == [True]
    window.terrain_view.first_presented.emit(0.0)
    assert window.interface_switcher.pending is None


def test_refresh_drains_requests_raised_while_draining(map_window, monkeypatch):
    window = map_window
    delivered, drained, titles = [], [], []
    original_actions, original_objects = window._update_actions, window._update_object_actions

    def notify():
        if not delivered:
            delivered.append(True)
            window._request_object_actions()

    def actions():
        original_actions()
        titles.append(window.windowTitle())

    def objects():
        original_objects()
        if delivered and not drained:
            drained.append(True)
            brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
            window._request_object_actions()

    window.controllers.session_controller.availability_changed.connect(notify)
    monkeypatch.setattr(window, "_update_actions", actions)
    monkeypatch.setattr(window, "_update_object_actions", objects)
    token = window._begin_shell_refresh()
    window._end_shell_refresh(token)
    assert drained == [True] and titles == [window.windowTitle()]
    assert " *" in window.windowTitle() and window.undo_action.text() == "Undo Raise"
    assert not window._actions_requested and not window._object_actions_requested
    assert window._shell_refresh_depth == window._shell_refresh_notifications == 0


@pytest.mark.parametrize("hold_scope", [False, True])
def test_reentrant_release_leaves_drain_to_outermost_release(map_window, monkeypatch, hold_scope):
    window = map_window
    opened, updates, refreshed, nested_states = [], [], [], []
    original_actions, original_refresh = window._update_actions, window.binder.refresh

    def actions():
        updates.append(True)
        original_actions()

    def notify():
        if opened:
            return
        token = window._begin_shell_refresh()
        opened.append(token)
        window._request_actions()
        window._request_object_actions()
        if not hold_scope:
            window._end_shell_refresh(token)
        # A nested release must not deliver notifications or drain recursively.
        nested_states.append((len(updates), len(refreshed)))

    monkeypatch.setattr(window, "_update_actions", actions)
    monkeypatch.setattr(window.binder, "refresh", lambda: refreshed.append(True) or original_refresh())
    window.controllers.session_controller.availability_changed.connect(notify)
    token = window._begin_shell_refresh()
    window._end_shell_refresh(token)
    if hold_scope:
        assert window._actions_requested and window._object_actions_requested
        assert not updates and not refreshed and window._shell_refresh_depth == 1
        window._end_shell_refresh(opened[0])
    assert nested_states == [(0, 0)]
    assert updates == refreshed == [True]
    assert not window._actions_requested and not window._object_actions_requested
    assert window._shell_refresh_depth == window._shell_refresh_notifications == 0


@pytest.mark.parametrize("kind", ["actions", "object_actions"])
def test_plain_action_requests_update_once(make_window, monkeypatch, kind):
    # RT2: a plain request waits for the next event-loop turn, and the
    # requests of one turn share one chrome refresh.
    window = make_window()
    calls = []
    original = window._refresh_chrome
    monkeypatch.setattr(window, "_refresh_chrome", lambda parts: calls.append(set(parts)) or original(parts))
    getattr(window, f"_request_{kind}")()
    getattr(window, f"_request_{kind}")()
    assert calls == [] and window._chrome_timer.isActive()
    window.flush_chrome()
    assert calls == [{"actions" if kind == "actions" else "objects"}]
    window.flush_chrome()
    assert len(calls) == 1
    assert not window._actions_requested and not window._object_actions_requested
    assert window._shell_refresh_depth == window._shell_refresh_notifications == 0


def test_endless_notification_requests_drain_in_bounded_passes(make_window, monkeypatch):
    from tededit.ui import main_window as main_window_module
    window = make_window()
    rounds, updates = [], []
    original = window._update_actions

    def refresh():
        if window.controllers.defer_refresh:
            return  # as Controllers.refresh: _update_actions refreshes while deferred
        rounds.append(True)
        window._request_actions()  # every notification round asks again

    monkeypatch.setattr(window.controllers, "refresh", refresh)
    monkeypatch.setattr(window, "_update_actions", lambda: updates.append(True) or original())
    window._begin_shell_refresh()
    window._request_actions()
    window._end_shell_refresh()
    assert len(rounds) == main_window_module._SHELL_REFRESH_PASSES
    assert len(updates) == main_window_module._SHELL_REFRESH_PASSES + 1
    assert not window._actions_requested
    assert window._shell_refresh_depth == window._shell_refresh_notifications == 0


def test_final_action_pass_requests_drain_on_event_loop(map_window, app, fake_3d):
    window = map_window
    rounds, undone = [], []

    def notify():
        if window.shell.name != "modern" or not window._shell_refresh_notifications:
            return
        rounds.append(True)
        if len(rounds) < main_window._SHELL_REFRESH_PASSES:
            window._request_actions()
        elif len(rounds) == main_window._SHELL_REFRESH_PASSES:
            brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))

    def undo_on_title(title):
        if " *" in title:
            window.windowTitleChanged.disconnect(undo_on_title)
            undone.append(window.document.undo())

    window.controllers.session_controller.availability_changed.connect(notify)
    window.windowTitleChanged.connect(undo_on_title)
    fake_3d.present_after_ms = None
    assert window.interface_switcher.request("modern")
    window.terrain_view.first_presented.emit(0.0)
    assert window.interface_switcher.pending is None and window.shell.name == "modern"
    assert undone == [True] and not window.document.dirty
    assert " *" in window.windowTitle() and window._actions_requested
    assert window._shell_refresh_depth == 0

    app.processEvents()
    assert " *" not in window.windowTitle()
    assert not window._actions_requested and not window._object_actions_requested
    assert window._shell_refresh_depth == window._shell_refresh_notifications == 0
    assert not window._shell_refresh_timer.isActive()


@pytest.mark.parametrize("kind", ["actions", "object_actions"])
def test_endless_action_requests_follow_up_once_per_event_turn(make_window, app, monkeypatch, kind):
    window = make_window()
    updates, follow_ups = [], []
    original = getattr(window, f"_update_{kind}")

    def update():
        updates.append(True)
        original()
        getattr(window, f"_request_{kind}")()

    monkeypatch.setattr(window, f"_update_{kind}", update)
    window._shell_refresh_timer.timeout.connect(lambda: follow_ups.append(True))
    token = window._begin_shell_refresh()
    getattr(window, f"_request_{kind}")()
    window._end_shell_refresh(token)
    cap = main_window._SHELL_REFRESH_PASSES + 1
    assert len(updates) == cap and not follow_ups
    assert window._shell_refresh_timer.isActive()
    timer_id = window._shell_refresh_timer.timerId()
    # Another synchronous release must coalesce with the already queued timer.
    window._end_shell_refresh(window._begin_shell_refresh())
    assert window._shell_refresh_timer.timerId() == timer_id
    assert len(updates) == 2 * cap and not follow_ups

    for turn in range(1, 4):
        app.processEvents()
        assert len(follow_ups) == turn
        assert len(updates) == (turn + 2) * cap
        assert window._shell_refresh_depth == window._shell_refresh_notifications == 0
        assert window._shell_refresh_timer.isActive()

    monkeypatch.setattr(window, f"_update_{kind}", original)
    app.processEvents()
    assert len(follow_ups) == 4
    assert not window._actions_requested and not window._object_actions_requested
    assert not window._shell_refresh_timer.isActive()


def test_settled_refresh_does_not_schedule_follow_up(make_window, app):
    window = make_window()
    follow_ups = []
    window._shell_refresh_timer.timeout.connect(lambda: follow_ups.append(True))
    token = window._begin_shell_refresh()
    window._request_actions()
    window._request_object_actions()
    window._end_shell_refresh(token)
    assert not window._actions_requested and not window._object_actions_requested
    assert not window._shell_refresh_timer.isActive()
    app.processEvents()
    assert not follow_ups


def test_close_cancels_pending_refresh_follow_up(make_window, app, monkeypatch):
    window = make_window()
    original = window._update_actions
    follow_ups = []

    def update():
        original()
        window._request_actions()

    monkeypatch.setattr(window, "_update_actions", update)
    token = window._begin_shell_refresh()
    window._request_actions()
    window._end_shell_refresh(token)
    assert window._shell_refresh_timer.isActive()
    monkeypatch.setattr(window, "_update_actions", original)
    window._shell_refresh_timer.timeout.connect(lambda: follow_ups.append(True))
    assert window.close() and window._closed
    app.processEvents()
    assert not follow_ups and not window._shell_refresh_timer.isActive()


def test_destroying_window_cancels_pending_refresh_follow_up(make_window, app, monkeypatch):
    import shiboken6

    # Manage this window separately: make_window's teardown needs live widgets.
    window = MainWindow()
    follow_ups, destroyed = [], []
    original = window._update_actions

    def update():
        original()
        window._request_actions()

    monkeypatch.setattr(window, "_update_actions", update)
    token = window._begin_shell_refresh()
    window._request_actions()
    window._end_shell_refresh(token)
    assert window._shell_refresh_timer.isActive()
    window._shell_refresh_timer.timeout.connect(lambda: follow_ups.append(True))
    window._shell_refresh_timer.destroyed.connect(lambda: destroyed.append(True))
    window._detach_document()
    window.autosave.close()
    window.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    assert destroyed == [True] and not follow_ups and not shiboken6.isValid(window)


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("operation", ["forward_end", "rollback_begin", "rollback_end"])
@pytest.mark.parametrize("after", [False, True])
def test_partial_refresh_failure_restores_caller_state(make_window, app, monkeypatch, depth, operation, after):
    window = make_window()
    switcher, source = window.interface_switcher, window.shell
    switcher.finished.disconnect(window.renderer_recovery._switch_finished)
    for _ in range(depth):
        window._begin_shell_refresh()
    before = (depth, bool(depth), bool(depth))
    method = "_begin_shell_refresh" if operation == "rollback_begin" else "_end_shell_refresh"
    original = getattr(window, method)
    calls = []

    def fail(*args):
        calls.append(True)
        target = 2 if operation == "rollback_begin" else 1
        if len(calls) != target:
            return original(*args)
        if after:
            original(*args)
        raise RuntimeError("partial refresh boom")

    with monkeypatch.context() as patch:
        patch.setattr(window, method, fail)
        if operation != "forward_end":
            switcher.faults["initialization" if operation == "rollback_begin" else "layout"] = "forward boom"
        ok, message = switch(window, app, "modern")
    assert not ok and "partial refresh boom" in message
    assert window.shell is source and not source._parked and switcher.pending is None
    assert (window._shell_refresh_depth, window.controllers.defer_refresh, window.binder.deferred) == before
    for _ in range(depth):
        window._end_shell_refresh()
    assert window._shell_refresh_depth == 0


@pytest.mark.parametrize("change", ["close_outer", "open_outer", "binder_callback"])
def test_refresh_ownership_survives_callbacks_and_pending_presentation(make_window, fake_3d,
                                                                    monkeypatch, change):
    from tededit.ui.bindings import Binder

    window = make_window()
    switcher = window.interface_switcher
    switcher.finished.disconnect(window.renderer_recovery._switch_finished)
    fake_3d.present_after_ms = None
    opened = []
    if change == "close_outer":
        window._begin_shell_refresh()
    if change == "binder_callback":
        original = Binder.refresh

        def refresh(binder, *args):
            if binder is window.binder and window.shell.name == "modern" and not opened:
                opened.append(window._begin_shell_refresh())
            return original(binder, *args)

        monkeypatch.setattr(Binder, "refresh", refresh)
    assert switcher.request("modern") and switcher.pending.stage == "rendering"
    if change == "close_outer":
        window._end_shell_refresh()
    elif change == "open_outer":
        opened.append(window._begin_shell_refresh())
    original_park = switcher._park

    def fail_commit(shell):
        original_park(shell)
        raise RuntimeError("commit after presentation boom")

    monkeypatch.setattr(switcher, "_park", fail_commit)
    assert not switcher._commit()
    assert switcher.pending is None and window.shell.name == "legacy"
    assert switcher.last_failure_stage == "commit"
    expected = int(change != "close_outer")
    assert window._shell_refresh_depth == expected
    assert window.controllers.defer_refresh == window.binder.deferred == bool(expected)
    for token in opened:
        window._end_shell_refresh(token)
    assert window._shell_refresh_depth == 0
    assert not window.controllers.defer_refresh and not window.binder.deferred


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_close_from_final_refresh_stops_transaction(make_window, fake_3d, monkeypatch, accepted, raises):
    from tededit.ui.bindings import Binder

    window = make_window()
    switcher = window.interface_switcher
    fake_3d.present_after_ms = None
    monkeypatch.setattr(window, "_confirm_unsaved", lambda: accepted)
    original, closed, results = Binder.refresh, [], []
    switcher.finished.connect(lambda destination, ok, message: results.append((ok, message)))

    def refresh(binder, *args):
        if binder is window.binder and window.shell.name == "modern" and not closed:
            closed.append(switcher.pending)
            window.close()
            if raises:
                raise RuntimeError("refresh callback's own error")
        return original(binder, *args)

    monkeypatch.setattr(Binder, "refresh", refresh)
    assert not switcher.request("modern")
    p = closed[0]
    assert switcher.pending is None and p.state == "ended"
    assert p.view is None and p.view_released
    assert window.terrain_view.armed == 0
    assert window.terrain_view.receivers("2first_presented(double)") == 0
    assert not switcher._timer.isActive() and not switcher.blocker.active
    assert not switcher._commit(p=p) and not switcher._rollback(RuntimeError("duplicate"), p)
    assert not switcher._commit() and not switcher._rollback(RuntimeError("duplicate"))
    assert window.isVisible() != accepted
    assert not results[-1][0]
    if raises:
        assert "refresh callback's own error" in results[-1][1]
        assert "AttributeError" not in results[-1][1]
    assert window._shell_refresh_depth == 0
    assert not window.controllers.defer_refresh and not window.binder.deferred


@pytest.mark.parametrize("boundary", ["sync", "activation", "restore_layout", "posted_events", "layout_ready",
                                      "resume_layout", "commit_park", "commit_serialize"])
def test_callback_boundaries_stop_forward_work(make_window, fake_3d, monkeypatch, boundary):
    from tededit.ui.shells.modern import ModernShell

    window = make_window()
    switcher = window.interface_switcher
    fake_3d.present_after_ms = None
    window.settings.setValue("modernLayout", QByteArray(b"{}"))
    owner, method = {
        "sync": (window, "_sync_shell_panels"),
        "activation": (window.layout(), "activate"),
        "restore_layout": (ModernShell, "restore_layout"),
        "posted_events": (QApplication, "sendPostedEvents"),
        "layout_ready": (ModernShell, "layout_ready"),
        "resume_layout": (window.view_host, "resume_layout"),
        "commit_park": (switcher, "_park"),
        "commit_serialize": (ModernShell, "save_layout"),
    }[boundary]
    original, stopped = getattr(owner, method), []

    def callback(*args, **kwargs):
        result = original(*args, **kwargs)
        p = switcher.pending
        if p is not None and p.state == "active" and not stopped:
            stopped.append(p)
            switcher.abort("callback aborted")
        return result

    monkeypatch.setattr(owner, method, callback)
    if boundary.startswith("commit"):
        assert switcher.request("modern")
        assert not switcher._commit()
    else:
        assert not switcher.request("modern")
    assert stopped and switcher.pending is None and window.shell.name == "legacy"
    p = stopped[0]
    assert p.state == "ended" and p.view_released
    assert not switcher._timer.isActive() and not switcher.blocker.active
    if not boundary.startswith("commit"):
        assert p.view is None
        assert window.terrain_view is None or window.terrain_view.armed == 0
    if window.terrain_view is not None:
        assert window.terrain_view.receivers("2first_presented(double)") == 0
    assert window._shell_refresh_depth == 0


def test_presentation_callbacks_belong_to_one_transaction(make_window, fake_3d):
    window = make_window()
    fake_3d.present_after_ms = None
    switcher = window.interface_switcher
    assert switcher.request("modern")
    old = switcher.pending
    switcher.abort("first attempt aborted")
    assert switcher.request("modern")
    current = switcher.pending
    assert old.view is current.view
    old.presented_slot(1.0)
    old.failed_slot("stale failure")
    assert switcher.pending is current and current.state == "active"
    assert switcher._commit(p=current)
    assert switcher.pending is None and window.shell.name == "modern"


@pytest.mark.parametrize("operation", ["initial_begin", "forward_end", "rollback_begin", "rollback_end",
                                       "construction_end", "refusal_end", "finalizer_end",
                                       "finalizer_construction", "finalizer_refusal"])
@pytest.mark.parametrize("after", [False, True])
def test_refresh_exceptions_are_structured_and_counted(make_window, fake_3d, monkeypatch, operation, after):
    from tededit.ui.interface_switch import _RefreshScope

    window = make_window()
    switcher = window.interface_switcher
    switcher.finished.disconnect(window.renderer_recovery._switch_finished)
    fake_3d.present_after_ms = None
    outer = window._begin_shell_refresh()
    results, calls = [], []
    switcher.finished.connect(lambda destination, ok, message:
                              results.append((ok, message, switcher.last_failure_stage)))
    method = "_begin_shell_refresh" if operation.endswith("begin") else "_end_shell_refresh"
    owner = window
    if operation.startswith("finalizer"):
        owner, method = _RefreshScope, "end"
    original = getattr(owner, method)

    def fail(*args):
        calls.append(True)
        target = 2 if operation in ("rollback_begin", "finalizer_end") else 1
        if len(calls) != target:
            return original(*args)
        if after:
            original(*args)
        raise RuntimeError(f"{operation} boom")

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, fail)
        if operation in ("construction_end", "finalizer_construction"):
            switcher.faults["construction"] = "construction boom"
        elif operation in ("refusal_end", "finalizer_refusal"):
            patch.setattr(window.shell, "validate_pending", lambda: (window.view, "invalid field"))
        elif operation in ("rollback_begin", "rollback_end"):
            switcher.faults["initialization" if operation == "rollback_begin" else "layout"] = "original boom"
        assert not switcher.request("modern")
    assert results and not results[-1][0] and results[-1][2]
    assert f"{operation} boom" in results[-1][1]
    assert "failed during" in results[-1][1]
    if operation in ("construction_end", "finalizer_construction"):
        assert "construction boom" in results[-1][1] and "; cleanup:" in results[-1][1]
    if operation in ("rollback_begin", "rollback_end"):
        assert "original boom" in results[-1][1] and "; cleanup:" in results[-1][1]
    assert switcher.pending is None and not switcher.blocker.active
    assert window._shell_refresh_depth == 1
    assert window.controllers.defer_refresh and window.binder.deferred
    window._end_shell_refresh(outer)
    assert window._shell_refresh_depth == 0
    assert not window.controllers.defer_refresh and not window.binder.deferred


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
    assert switcher.request("legacy", workspace="2d")
    assert switcher.pending is None and window.shell.name == "legacy"
    assert window.view_host.current_workspace() == "2d" and window.view.isVisible()


def test_background_result_during_pending_switch_is_deferred_then_applied(map_window, app, fake_3d):
    window = map_window
    window.view_host.show_workspace("3d")                 # create the 3D view first
    view = window.terrain_view
    fake_3d.present_after_ms = 200
    key = ("textures", window._game_generation, window._map_generation, (), False, (), None)
    window._textures_requested = key
    images = {0: object()}
    seen = []
    view.set_textures = seen.append
    assert window.interface_switcher.request("modern")
    window._task_finished(key, (images, []))       # a worker result arrives mid-transaction
    assert not seen
    run_until(app, lambda: window.interface_switcher.pending is None)
    run_until(app, lambda: bool(seen))            # delivery runs outside the transaction
    assert seen == [images] and window.shell.name == "modern" and window.terrain_view is view


@pytest.mark.parametrize("outcome", ["commit", "rollback", "timeout"])
def test_a_pending_switch_blocks_a_sweep_until_its_outcome(map_window, app, fake_3d, outcome):
    """A settle's sweep or an overdue sweep (0.3-1 s on the GUI thread on a
    real map) never runs between a switch's request and its first frame,
    where the window's timers still fire; it may run again once the
    transaction ends, whichever way."""
    window = map_window
    fake_3d.present_after_ms = 30
    if outcome == "rollback":
        fake_3d.fail_on_present = "injected presentation failure"
    elif outcome == "timeout":
        fake_3d.present_after_ms = None
        window.interface_switcher.timeout_ms = 50
    assert not window._sweep_blocked()
    seen = []

    def during():
        seen.append((window.interface_switcher.pending is not None, window._sweep_blocked()))

    QTimer.singleShot(0, during)       # an event-loop turn between the request and the first frame
    ok, _message = switch(window, app, "modern")
    assert ok == (outcome == "commit")
    assert seen == [(True, True)]
    assert not window._sweep_blocked()


def test_legacy_mount_after_edits_rewrites_only_changed_roster_rows_and_legend(make_window, object_map, app, fake_3d):
    """Every edit makes a new model. Mounting Legacy after a height stroke
    keeps the roster's rows and the legend's widgets (no rebuild in the
    switch); an object move made under Modern rewrites only that row; a
    changed set of texture slots rebuilds the legend."""
    window = make_window()
    window.show_document(object_map[0])
    doc, dock, layers = window.document, window.objects_dock, window.layers_dock
    window.view_host.show_workspace("3d")
    items = [dock.table.item(row, 0) for row in range(dock.table.rowCount())]
    legend = [layers.legend.itemAt(i).widget() for i in range(layers.legend.count())]
    assert items and legend
    brushes.raise_height(doc, Brush(radius=6, strength=25), (8, 8))
    assert switch(window, app, "modern") == (True, "")
    moved = doc.objects[1].objectid
    doc.move_object(moved, 31.5, 47.25)
    brushes.raise_height(doc, Brush(radius=6, strength=25), (9, 9))
    assert switch(window, app, "legacy") == (True, "")
    assert dock.model is window.model and layers._legend_model is window.model
    assert [dock.table.item(row, 0) for row in range(dock.table.rowCount())] == items
    assert [layers.legend.itemAt(i).widget() for i in range(layers.legend.count())] == legend
    row = next(r for r in range(dock.table.rowCount()) if dock.table.item(r, 0).data(Qt.UserRole) == moved)
    assert (dock.table.item(row, 2).text(), dock.table.item(row, 3).text()) == ("31.500", "47.250")
    # The rows equal a fresh build of the same model.
    shown = [[dock.table.item(r, c).text() for c in range(dock.table.columnCount())]
             for r in range(dock.table.rowCount())]
    assert shown == [dock._row_values(obj) for obj in window.model.objects]
    # Other texture slots: the legend is built again for them.
    from dataclasses import replace
    names = list(window.model.layer_names)
    names[5] = "w_other_slot"
    layers.configure(replace(window.model, layer_names=tuple(names)), configure_controller=False)
    rebuilt = [layers.legend.itemAt(i).widget() for i in range(layers.legend.count())]
    assert not set(rebuilt) & set(legend)
    assert "5: w_other_slot" in [widget.text() for widget in rebuilt]


def test_a_catalogue_arriving_while_the_roster_is_parked_rewrites_its_categories(
        make_window, object_map, app, fake_3d, monkeypatch):
    """The Category column follows the XML catalogue whenever it arrives:
    with the roster mounted at once, else at the roster's next mount; only
    that column's cells change."""
    from tededit.templates import XmlCatalogue
    window = make_window()
    window.show_document(object_map[0])
    dock, provider = window.objects_dock, window.template_provider
    column = dock.COLUMNS.index("Category")
    monkeypatch.setattr(type(provider), "category",
                        lambda self, choice: "Unknown" if not self.xml else f"cat-{choice.name}")
    monkeypatch.setattr(window, "_start_task", lambda *args: None)
    monkeypatch.setattr(window, "_start_thumbnails", lambda catalogue: None)
    items = [dock.table.item(row, 0) for row in range(dock.table.rowCount())]
    assert {dock.table.item(row, column).text() for row in range(len(items))} == {"Unknown"}
    assert switch(window, app, "modern") == (True, "")
    window._task_finished(("xml", window._game_generation), XmlCatalogue({}, [], (), {"land": (), "space": ()}))
    window._deliver_task_results()
    assert dock.table.item(0, column).text() == "Unknown"        # parked: read at the next mount
    assert switch(window, app, "legacy") == (True, "")
    assert [dock.table.item(row, 0) for row in range(dock.table.rowCount())] == items
    assert [dock.table.item(row, column).text() for row in range(len(items))] == [
        f"cat-{dock.table.item(row, 1).text()}" for row in range(len(items))]
    # Mounted when a newer catalogue arrives: rewritten at once.
    monkeypatch.setattr(type(provider), "category",
                        lambda self, choice: "Unknown" if not self.xml else f"new-{choice.name}")
    window._task_finished(("xml", window._game_generation), XmlCatalogue({}, [], (), {"land": (), "space": ()}))
    window._deliver_task_results()
    assert dock.table.item(0, column).text() == f"new-{dock.table.item(0, 1).text()}"


def test_a_type_index_loaded_while_the_roster_is_parked_renames_its_rows_at_the_mount(
        make_window, object_map, app, fake_3d, tmp_path):
    """No map edit, only new type names (a template index loaded under
    Modern): the remounted roster shows the indexed name instead of the CRC,
    and the name filter is applied to the new names."""
    from tededit import kernel
    from editing_helpers import fx
    crc = kernel.import_kernel_module("crc").eaw_crc32
    module = kernel.import_kernel_module("ted_templates")
    index_path = tmp_path / "index.json"
    module.write_index(index_path, editor_build=module.E2_PROVEN_EDITOR_BUILD, session_id="synthetic",
                       kind="land", records={"PROP_A": module.normalize_record(
                           fx.modern_object_record(1, crc("PROP_A"), (0, 0, 0), (0, 0, 0)))},
                       team_entries={"PROP_A": False})
    window = make_window()
    window.show_document(object_map[0])
    window.set_type_names({})
    dock = window.objects_dock
    dock.filter.setText("prop_a")
    unnamed = f"0x{crc('PROP_A'):08X}"
    assert {dock.table.item(row, 1).text() for row in range(dock.table.rowCount())} >= {unnamed}
    assert all(dock.table.isRowHidden(row) for row in range(dock.table.rowCount()))
    model = window.model
    assert switch(window, app, "modern") == (True, "")
    assert window.load_template_index(index_path)
    assert switch(window, app, "legacy") == (True, "")
    assert window.model is model                                   # the map itself did not change
    named = [row for row in range(dock.table.rowCount()) if dock.table.item(row, 1).text() == "PROP_A"]
    texts = [dock.table.item(row, 1).text() for row in range(dock.table.rowCount())]
    assert named == [row for row, obj in enumerate(model.objects) if obj.type_crc == crc("PROP_A")] == [0], texts
    assert unnamed not in {dock.table.item(row, 1).text() for row in range(dock.table.rowCount())}
    assert [row for row in range(dock.table.rowCount()) if not dock.table.isRowHidden(row)] == named


def roster_state(dock):
    """Every row's texts and filter state in table order, and the selected ids."""
    table = dock.table
    rows = [(tuple(table.item(row, col).text() for col in range(table.columnCount())),
             table.item(row, 0).data(Qt.UserRole), table.isRowHidden(row)) for row in range(table.rowCount())]
    selected = sorted(table.item(index.row(), 0).data(Qt.UserRole) for index in table.selectionModel().selectedRows())
    return rows, selected


def test_an_undone_delete_returns_to_its_row_and_a_remount_keeps_model_order(make_window, app, fake_3d):
    """Legacy active: deleting object 12 of 11, 12, 13 and undoing puts its
    row back between 11 and 13, as the model has it. A table whose rows
    drifted from the model's order (as an appended row once did) is built
    again at the next remount, with nothing changed while parked (so no
    selection refresh is pending), and keeps the selection."""
    from dataclasses import replace
    from editing_helpers import object_map as dense_map
    window = make_window()
    window.show_document(dense_map(count=3))
    doc, dock = window.document, window.objects_dock
    assert dock.shown_ids() == [11, 12, 13]
    doc.delete_objects([12])
    app.processEvents()
    assert dock.shown_ids() == [11, 13]
    assert doc.undo()
    app.processEvents()
    assert dock.shown_ids() == [11, 12, 13] == [obj.objectid for obj in window.model.objects]
    assert roster_state(dock)[0] == [(tuple(dock._row_values(obj)), obj.objectid, False)
                                     for obj in window.model.objects]
    # A drifted table: the rows in another order than the model's.
    window._set_selection((13,))
    model = window.model
    dock.configure(replace(model, objects=(model.objects[0], model.objects[2], model.objects[1])))
    dock.model = model
    assert dock.shown_ids() == [11, 13, 12]
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    assert window.model is model and dock.shown_ids() == [11, 12, 13]
    assert roster_state(dock) == ([(tuple(dock._row_values(obj)), obj.objectid, False)
                                   for obj in window.model.objects], [13])


def duplicate_id_map(path, positions=None):
    """editing_helpers.object_map(count=4) whose fourth record (a PROP_B)
    reuses the second's id: ids 11, 12, 13, 12 (as test_ui_objects opens).
    ``positions`` places records by index."""
    import struct
    from editing_helpers import object_map as dense_map
    from tededit import kernel
    from tededit.document import MapDocument
    m = kernel._modules()
    tree = m.format.parse(dense_map(count=4).preview_bytes)
    records = m.objects._object_records(tree)
    next(mini for mini in m.objects._transform_minis(records[3]) if mini.mini_id == 0).payload = struct.pack("<I", 12)
    for index, xyz in (positions or {}).items():
        for mini in m.objects._transform_minis(records[index]):
            if mini.mini_id in (4, 21):                     # position, and its saved copy
                mini.payload = struct.pack("<3f", *xyz)
    path.write_bytes(tree.to_bytes())
    doc = MapDocument(path)
    assert [obj.objectid for obj in doc.objects] == [11, 12, 13, 12]
    return doc


def test_a_parked_roster_of_shared_ids_remounts_each_occurrence(make_window, app, fake_3d, tmp_path):
    """While Legacy is parked the shown model becomes one with the same
    shared-id sequence whose first id-12 record moved (no user route edits
    an ambiguous record; a model rebuilt from the document can): that row
    shows the new position. An id names two rows here, so the remount
    builds the roster again rather than rewriting rows by id."""
    from tededit.ui.docks import ObjectsDock
    window = make_window()
    window.show_document(duplicate_id_map(tmp_path / "a.ted"))
    assert switch(window, app, "modern") == (True, "")
    window.model = duplicate_id_map(tmp_path / "b.ted", {1: (90., 95., 5.)}).to_model()
    assert switch(window, app, "legacy") == (True, "")
    dock = window.objects_dock
    assert (dock.table.item(1, 2).text(), dock.table.item(1, 3).text()) == ("90.000", "95.000")
    fresh = ObjectsDock(controllers=window.controllers)
    try:
        fresh.names = dict(window.type_names)
        fresh.configure(window.model)
        assert roster_state(dock)[0] == roster_state(fresh)[0]
    finally:
        fresh.deleteLater()


def test_a_catalogue_categorizes_each_occurrence_of_a_shared_id(
        make_window, app, fake_3d, tmp_path, monkeypatch):
    """Records sharing id 12 have different types: a catalogue arriving with
    the roster mounted gives each row its own type's category, and the
    category filter shows exactly its rows. (Parked, the remount rebuilds a
    shared-id roster whole.)"""
    from tededit import kernel
    from tededit.templates import XmlCatalogue
    crc = kernel.import_kernel_module("crc").eaw_crc32
    window = make_window()
    window.show_document(duplicate_id_map(tmp_path / "a.ted"))
    window.set_type_names({crc(n): n for n in ("PROP_A", "PROP_B")})
    dock, provider = window.objects_dock, window.template_provider
    column = dock.COLUMNS.index("Category")
    monkeypatch.setattr(type(provider), "category",
                        lambda self, choice: "Unknown" if not self.xml else f"cat-{choice.name}")
    monkeypatch.setattr(window, "_start_task", lambda *args: None)
    monkeypatch.setattr(window, "_start_thumbnails", lambda catalogue: None)
    dock.filter.setText("cat-prop_a")
    items = [dock.table.item(row, 0) for row in range(4)]
    window._task_finished(("xml", window._game_generation), XmlCatalogue({}, [], (), {"land": (), "space": ()}))
    window._deliver_task_results()
    assert [dock.table.item(row, 0) for row in range(4)] == items         # rewritten in place
    assert [dock.table.item(row, column).text() for row in range(4)] == ["cat-PROP_A"] * 3 + ["cat-PROP_B"]
    assert [dock.table.isRowHidden(row) for row in range(4)] == [False, False, False, True]


@pytest.mark.parametrize("seed", range(8))
def test_a_legacy_roster_remounted_after_parked_edits_equals_a_fresh_build(
        make_window: Callable[[], MainWindow], app: QApplication, fake_3d: type[FakeTerrainView],
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int) -> None:
    """Edits, deletes, deletes undone, places, duplicates (some reusing a
    live id), undos, redos, team changes, a late catalogue, type-name loads
    and maps whose records share ids (of different types), made while
    Legacy is active and then while it is parked: live, and at each
    remount, the roster (row order, every cell, filter state,
    selection) is exactly a fresh full build of the same model. Edits the
    document refuses (an ambiguous id) are part of the sequence."""
    import random
    from editing_helpers import fx, object_map as dense_map, fake_provider
    from tededit import kernel, templates
    from tededit.templates import XmlCatalogue
    from tededit.ui.docks import ObjectsDock
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    crc = kernel.import_kernel_module("crc").eaw_crc32
    rng = random.Random(seed)
    window = make_window()
    window.show_document(dense_map(count=12) if seed % 2 == 0 else duplicate_id_map(tmp_path / "start.ted"))
    window.set_type_names({crc(n): n for n in ("PROP_A", "PROP_B")})
    window.objects_dock.show()
    app.processEvents()
    window.objects_dock.filter.setText("prop_a")
    monkeypatch.setattr(window, "_start_task", lambda *args: None)
    monkeypatch.setattr(window, "_start_thumbnails", lambda catalogue: None)
    provider_type = type(window.template_provider)
    monkeypatch.setattr(provider_type, "category",
                        lambda self, choice: "Unknown" if not self.xml else f"{id(self.xml) % 97}-{choice.name}")
    populate = kernel.import_kernel_module("ted_populate")
    allocate = populate.allocate_ids
    monkeypatch.setattr(populate, "allocate_ids", lambda existing, count, **options: (
        rng.sample(list(existing), count) if existing and rng.random() < .5
        else allocate(existing, count, **options)))
    refused = (kernel.WriteRefusal, kernel.import_kernel_module("ted_edit").TedEditError, populate.PopulateRefusal)
    module = kernel.import_kernel_module("ted_templates")
    index_path = tmp_path / "index.json"           # as test_objects.template_index_path
    module.write_index(index_path, editor_build=module.E2_PROVEN_EDITOR_BUILD, session_id="synthetic",
                       kind="land", records={"PROP_A": module.normalize_record(
                           fx.modern_object_record(1, crc("PROP_A"), (0, 0, 0), (0, 0, 0)))},
                       team_entries={"PROP_A": False})
    opened, done = [], []

    def doc():
        return window.document

    def ids():
        return [obj.objectid for obj in doc().objects]

    def catalogue():
        window._task_finished(("xml", window._game_generation), XmlCatalogue({}, [], (), {"land": (), "space": ()}))
        window._deliver_task_results()

    def rename():
        window.set_type_names({crc("PROP_A"): rng.choice(("PROP_A", "PACK_PROP", "prop_a_renamed")),
                               crc("PROP_B"): rng.choice(("PROP_B", "OTHER_B"))})

    def index():
        assert window.load_template_index(index_path)

    def place():
        provider = fake_provider(doc())
        doc().place_objects(provider, provider.choices()[0], [(rng.uniform(20, 200), 150)])

    def duplicate():
        doc().duplicate_objects(fake_provider(doc()), [rng.choice(ids())])

    def reopen():
        # The same shared-id sequence, records placed elsewhere.
        moved = {index: (rng.uniform(20, 200), rng.uniform(20, 200), 0.) for index in rng.sample(range(4), 2)}
        opened.append(tmp_path / f"open{len(opened)}.ted")
        window.show_document(duplicate_id_map(opened[-1], moved))

    def delete_and_undo():
        if len(ids()) > 3:
            doc().delete_objects([rng.choice(ids())])
            app.processEvents()
            doc().undo()

    operations = [
        lambda: doc().move_objects({rng.choice(ids()): (rng.uniform(20, 200), rng.uniform(20, 200))}),
        delete_and_undo, delete_and_undo,
        lambda: doc().set_object_fields([rng.choice(ids())], "owner", rng.randrange(4)),
        lambda: len(ids()) > 3 and doc().delete_objects([rng.choice(ids())]),
        place, duplicate, duplicate, reopen,
        lambda: doc().undo(), lambda: doc().undo(), lambda: doc().redo(), catalogue, rename, index,
    ]
    def run_operations():
        for _ in range(rng.randint(1, 4)):
            operation = rng.choice(operations)
            try:
                operation()
                done.append(getattr(operation, "__name__", "?"))
            except refused:
                done.append("refused")              # an ambiguous id: the map is unchanged
            app.processEvents()

    def select():
        unique = [oid for oid in dict.fromkeys(ids()) if ids().count(oid) == 1]
        window._set_selection(tuple(rng.sample(unique, min(2, len(unique)))))

    def matches_a_fresh_build(where):
        dock = window.objects_dock
        fresh = ObjectsDock(controllers=window.controllers)
        try:
            fresh.names = dict(window.type_names)
            fresh.filter.setText(dock.filter.text())
            fresh.configure(window.model)
            fresh.select_objectids(list(window.session.selection))
            assert roster_state(dock) == roster_state(fresh), (where, done)
            assert [row[1] for row in roster_state(dock)[0]] == ids(), (where, done)
        finally:
            fresh.deleteLater()

    for _round in range(6):
        run_operations()                            # Legacy active: the roster follows live
        select()
        matches_a_fresh_build("live")
        assert switch(window, app, "modern") == (True, "")
        run_operations()                            # Legacy parked
        select()
        assert switch(window, app, "legacy") == (True, "")
        app.processEvents()
        matches_a_fresh_build("remount")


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


def test_default_interface_is_modern(app, fake_3d, monkeypatch):
    """D6 flipped (Phase 5 Decision 16): a fresh settings scope starts in
    Modern, the preference stays unset (startup never writes it); "legacy"
    saved starts in Legacy; "modern" saved starts in Modern."""
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    settings = main_window.QSettings("tededit", "tededit")
    assert not settings.contains("interface")
    for saved, expected in ((None, "modern"), ("legacy", "legacy"), ("modern", "modern")):
        if saved is None:
            settings.remove("interface")
        else:
            settings.setValue("interface", saved)
        settings.sync()
        window = MainWindow()
        window.show()
        try:
            assert window.shell.name == "legacy"                    # Legacy is built first (§2.4)
            assert window.apply_saved_interface()
            run_until(app, lambda: window.interface_switcher.pending is None)
            assert window.shell.name == expected, saved
            assert window.settings.value("interface") == saved      # startup never writes the choice
        finally:
            window.autosave.close()
            window.close()
            window.deleteLater()
            app.processEvents()


def test_recovery_never_writes_the_default_interface(map_window, app, monkeypatch):
    """A startup renderer failure on a fresh scope lands in Legacy 2D with the
    map and its history intact, and `interface` stays unset: the next launch
    tries Modern again rather than remembering the failure."""
    window = map_window
    assert window.settings.value("interface") is None
    labels = list(window.document.history.labels)

    def no_gpu(parent):
        raise RuntimeError("no GPU here")
    monkeypatch.setattr(main_window, "create_terrain_view", no_gpu)
    window.apply_saved_interface()                                  # requests Modern (the default); the request fails at once
    run_until(app, lambda: window.interface_switcher.pending is None)
    for _ in range(3):
        app.processEvents()
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert "no GPU here" in window.renderer_failure
    assert window.settings.value("interface") is None
    assert list(window.document.history.labels) == labels
    assert window.command_actions["renderer.retry_3d"].isEnabled()


def test_corrupt_saved_interface_and_layout_fall_back_to_legacy_defaults(app, fake_3d, monkeypatch):
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    settings = main_window.QSettings("tededit", "tededit")
    settings.setValue("interface", "foo")
    from test_ui_prefabs import layout_envelope
    settings.setValue("windowState", layout_envelope(1, b"garbage"))   # a valid envelope, placed, unreadable
    settings.setValue("modernLayout", QByteArray(b"\xff not json"))
    settings.sync()
    window = MainWindow()
    window.show()
    try:
        assert window.layout_restored[1] is False and window.shell.name == "legacy"
        assert window.prefabs_placed is False       # a layout that did not restore places nothing
        assert window.apply_saved_interface() and window.shell.name == "legacy"
        window.settings.setValue("interface", "modern")
        window.apply_saved_interface()
        run_until(app, lambda: window.interface_switcher.pending is None)
        assert window.shell.name == "modern" and window.shell.entry == "Objects"
        assert window.settings.value("interface") == "modern"
    finally:
        window.autosave.close()
        window.deleteLater()
        app.processEvents()


def test_a_commit_failure_rolls_back_the_prefabs_placed_flag(make_window, app, monkeypatch):
    """the placed flag is part of the stored layout, so the
    commit's settings rollback restores it with the layout, and a retry
    writes it."""
    window = make_window()
    unplaced = window.shell.save_layout()
    window.settings.setValue("windowState", unplaced)
    window.shell.docks["prefabs"].show(); app.processEvents()
    assert window.prefabs_placed
    original_write, failed = window.settings.setValue, []

    def write(key, value):
        original_write(key, value)
        if key == "interface" and not failed:
            failed.append(key)
            raise RuntimeError("commit boom")
    with monkeypatch.context() as patch:
        patch.setattr(window.settings, "setValue", write)
        ok, message = switch(window, app, "modern")
    assert failed and not ok and "commit boom" in message
    stored = window.settings.value("windowState")
    assert stored == unplaced and window.split_layout(stored)[0] is False
    assert window.shell.name == "legacy" and window.prefabs_placed
    assert switch(window, app, "modern") == (True, "")
    assert window.split_layout(window.settings.value("windowState"))[0] is True


# The one-click interface toggle (2026-11-22 design, revised): Modern shows it
# on every context bar page, Legacy at the menu bar's right end.
# The narrowest window the Modern bars are held to (test_feature_bars_fit_at_1024).
NARROW_WINDOW_WIDTH_PX = 1024
NARROW_WINDOW_HEIGHT_PX = 768
# The one raise make_one_raise_edit applies (the brush of test_switch_to_modern_and_back_commits_and_persists).
EDIT_BRUSH: Brush = Brush(radius=55, strength=25)
EDIT_POINT: tuple[int, int] = (60, 40)


def make_one_raise_edit(window: MainWindow) -> list[str]:
    """Raises the map once; returns the undo labels the swap must keep."""
    brushes.raise_height(window.document, EDIT_BRUSH, EDIT_POINT)
    window._document_changed(window.document)
    return list(window.document.history.labels)


def wait_for_shell(window: MainWindow, app: QApplication, name: str) -> None:
    run_until(app, lambda: window.shell.name == name and window.interface_switcher.pending is None)


def test_interface_toggle_visible_on_every_modern_page(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    assert switch(window, app, "modern") == (True, "")
    shell: ModernShell = window.shell
    toggle: InterfaceToggle = shell.interface_toggle
    assert toggle.accessibleName() == ACCESSIBLE_NAME and toggle.toolTip() == TOOLTIP
    assert toggle.focusPolicy() == Qt.FocusPolicy.StrongFocus
    shell.show_entry("")
    assert toggle.isVisibleTo(shell.context_bar) and toggle.is_checked()
    for name in (*shell.RAIL_TOOLS, "Settings"):
        shell.activate_entry(name)      # a refused entry shows its reason page: the toggle stays there too
        app.processEvents()
        assert toggle.isVisibleTo(shell.context_bar) and toggle.is_checked(), name


def test_interface_toggle_visible_on_space_map(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    from editing_helpers import fx
    window: MainWindow = make_window()
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert switch(window, app, "modern") == (True, "")
    shell: ModernShell = window.shell
    assert not shell.activate_entry("Decals")      # land only: the bar shows the reason
    assert shell.interface_toggle.isVisibleTo(shell.context_bar)
    shell.interface_toggle.request_interface_swap()
    wait_for_shell(window, app, "legacy")


def test_interface_toggle_click_keeps_map_and_edits(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    document: MapDocument = window.document
    labels: list[str] = make_one_raise_edit(window)
    assert switch(window, app, "modern") == (True, "")
    shell: ModernShell = window.shell
    assert shell.activate_entry("Height")
    app.processEvents()
    caption_point: QPoint = QPoint(1, shell.interface_toggle.height() // 2)     # the caption, not the track
    QTest.mouseClick(shell.interface_toggle, Qt.MouseButton.LeftButton, pos=caption_point)
    wait_for_shell(window, app, "legacy")
    assert window.document is document and document.dirty
    assert list(document.history.labels) == labels


def test_legacy_corner_toggle_space_swaps_to_modern(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    document: MapDocument = window.document
    labels: list[str] = make_one_raise_edit(window)
    window.show()
    app.processEvents()
    toggle: InterfaceToggle = window.shell.interface_toggle
    assert window.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is toggle
    assert toggle.isVisible() and not toggle.is_checked()
    assert toggle.height() <= window.menuBar().height()
    toggle.setFocus()
    QTest.keyClick(toggle, Qt.Key.Key_Space)
    wait_for_shell(window, app, "modern")
    assert window.document is document and document.dirty
    assert list(document.history.labels) == labels
    assert window.shell.interface_toggle.is_checked()


def test_interface_toggle_follows_ctrl_shift_l(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    legacy_toggle: InterfaceToggle = window.shell.interface_toggle
    window.command_actions["interface.toggle"].trigger()       # Ctrl+Shift+L
    wait_for_shell(window, app, "modern")
    assert window.shell.interface_toggle.is_checked()
    assert window.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is not legacy_toggle
    window.command_actions["interface.toggle"].trigger()
    wait_for_shell(window, app, "legacy")
    assert window.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is legacy_toggle
    assert not legacy_toggle.is_checked()


def test_refused_toggle_shows_the_current_interface_again(map_window: MainWindow, app: QApplication,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    window: MainWindow = map_window
    monkeypatch.setattr(window.interface_switcher, "request", lambda *_args, **_kwargs: False)
    window.shell.interface_toggle.request_interface_swap()
    assert window.shell.name == "legacy" and not window.shell.interface_toggle.is_checked()


def test_interface_toggle_fits_beside_more_in_narrow_window(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    assert switch(window, app, "modern") == (True, "")
    window.resize(NARROW_WINDOW_WIDTH_PX, NARROW_WINDOW_HEIGHT_PX)
    shell: ModernShell = window.shell
    bar: ContextBar = shell.context_bar
    for name in shell.RAIL_TOOLS:
        if not shell.activate_entry(name):      # a refused entry shows its reason, not a settings bar
            continue
        app.processEvents()
        bar._fit_to_width()
        app.processEvents()
        page: QWidget = bar.pages[bar.controller_id][0]
        toggle_geometry: QRect = shell.interface_toggle.geometry()
        assert toggle_geometry.right() < bar.more.geometry().left(), name
        assert bar.more.geometry().right() < bar.width(), name
        assert page.geometry().left() + page.sizeHint().width() <= toggle_geometry.left(), name
