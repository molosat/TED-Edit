"""Deterministic hot-switch work budgets; native latency is measured separately."""

from collections import Counter
from collections.abc import Callable
from typing import Any
import importlib
from time import perf_counter

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QSize, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QDockWidget, QWidget

from tededit.ui.bindings import Binder
from tededit.ui.classic.lazy_dock import LazyDock
from tededit.ui.classic.pane import PANE_WIDTH_PX
from tededit.ui.main_window import MainWindow
from tededit.ui.shells import legacy
from tededit.ui.shells.modern import ModernShell
from tededit.ui.shells.right_panel import PREBUILT
from tededit.ui.terrain3d import Terrain3DView
from tededit import brushes
from tededit.brushes import Brush
from test_ui_interface_switch import switch
from test_ui_shells import (app, fake_3d, make_window, make_map, map_window, object_map)  # noqa: F401
from test_ui_shells import run_until, type_pending

# Each widget a shell owns flips its enabled state once when it parks or mounts;
# Legacy's menu-bar interface toggle brought the round trip to 50, and the
# prebuilt Texture and Passability pages' widgets to 54, and the leave-tool chrome
# (the Select rail button and the hint pill) to 55.
MAX_ENABLE_CHANGES_PER_ROUND_TRIP = 55


def test_round_trip_work_budgets(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any],
    app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructions: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    applies: Counter[int] = Counter()

    def count(owner, name, key, *, static=False):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            calls[key] += 1
            if key == "binding_apply":
                applies[id(args[0])] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, staticmethod(counted) if static else counted)

    for name in ("LayersDock", "ToolsDock", "ObjectsDock", "PropertiesDock", "PlacementDock",
                 "CinematicsDock", "EventsDock", "SettingsDock", "FeaturesDock"):
        cls = getattr(legacy, name)
        original = cls.__init__

        def initialize(self, *args, _original=original, _name=name, **kwargs):
            constructions[_name] += 1
            _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "__init__", initialize)
    count(ModernShell, "build", "modern_build")
    count(Binder, "refresh", "binder_refresh")
    count(Binder, "_apply", "binding_apply", static=True)
    count(importlib, "import_module", "module_import")
    window = make_window()
    assert calls["modern_build"] == 1   # the idle prebuild, outside every switch
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    for controller in window.controllers.all():
        count(type(controller), "refresh", controller.id + ".refresh")
    count(type(window), "_update_actions", "actions")
    count(type(window), "_update_object_actions", "object_actions")
    initial_constructions: Counter[str] = constructions.copy()
    auxiliary_docks: tuple[LazyDock, ...] = tuple(
        dock for dock in window.shell.docks.values() if isinstance(dock, LazyDock)
    )
    assert all(not dock.is_built for dock in auxiliary_docks)
    samples: list[dict[str, int]] = []
    for destination in ("modern", "legacy", "modern"):
        calls.clear()
        applies.clear()
        assert switch(window, app, destination) == (True, "")
        assert all(value == 1 for value in applies.values())
        samples.append(dict(calls))
        assert constructions == initial_constructions
        assert all(not dock.is_built for dock in auxiliary_docks)
    print("SWITCH_WORK", samples, "DOCK_CONSTRUCTIONS", dict(constructions))
    assert constructions == initial_constructions
    assert not samples[0].get("modern_build") and not samples[2].get("modern_build")
    for sample in samples:
        assert sample.get("actions", 0) <= 1
        assert sample.get("object_actions", 0) <= 1
        assert all(value <= 1 for key, value in sample.items() if key.endswith(".refresh"))
        assert sample.get("binder_refresh", 0) <= 1
    assert samples[1].get("binding_apply", 0) <= len(window.interface_switcher.parked["legacy"].binder._bindings)
    assert samples[2].get("module_import", 0) == 0


def test_unchanged_modern_chrome_switch_work(map_window, app, monkeypatch):
    window = map_window
    window.controllers.session_controller.set("tool", "Raise")
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    # Modern builds its hidden pages PREBUILD_DELAY_MS after a switch. On a loaded
    # worker the switch helper's poll came later and counted that build as switch work.
    run_until(app, lambda: all(controller_id in shell.right_panel.pages for controller_id in PREBUILT))
    groups = set(shell.overlay_groups)
    raises, enabled, pages_hidden = Counter(), Counter(), Counter()
    raise_widget, enable_widget, hide_widget = QWidget.raise_, QWidget.setEnabled, QWidget.hide
    pages = {page for page, *_ in shell.context_bar.pages.values()}
    pages.update(page for page, *_ in shell.right_panel.pages.values())

    def raised(widget):
        if widget in groups:
            raises[widget] += 1
        return raise_widget(widget)

    def changed_enabled(widget, value):
        enabled[widget] += 1
        return enable_widget(widget, value)

    def hidden(widget):
        if widget in pages:
            pages_hidden[widget] += 1
        return hide_widget(widget)

    monkeypatch.setattr(QWidget, "raise_", raised)
    monkeypatch.setattr(QWidget, "setEnabled", changed_enabled)
    monkeypatch.setattr(QWidget, "hide", hidden)
    assert switch(window, app, "legacy", workspace="3d") == (True, "")
    enabled.clear()
    assert switch(window, app, "modern") == (True, "")
    assert window.shell is shell
    assert max(raises.values(), default=0) <= 2
    assert sum(enabled.values()) <= MAX_ENABLE_CHANGES_PER_ROUND_TRIP
    assert not pages_hidden
    raises.clear()
    for _ in range(5):
        shell.overlays.layout()
        window.view_host.viewport_presented.emit()
    assert not raises
    # Showing a native page can change its stack; the next present repairs it once.
    shell.overlays.eventFilter(window.view_host.shortcut_owner(), QEvent(QEvent.Type.ZOrderChange))
    window.view_host.viewport_presented.emit()
    assert raises and max(raises.values()) == 1


def test_selected_ids_reads_only_the_scene_selection(make_window, object_map, monkeypatch):
    window = make_window()
    document, _ = object_map
    window.show_document(document)
    view = window.view
    view.select_objects([0])
    expected = {document.objects[0].objectid}

    def unexpected_scan(*_):
        pytest.fail("selected_ids scanned marker selection flags")

    for marker in view.markers:
        monkeypatch.setattr(marker, "isSelected", unexpected_scan)
    assert view.selected_ids() == expected


def test_frame_waits_for_the_switch_outer_layout(map_window, app, monkeypatch):
    window = map_window
    frame = window.view_host.frame
    layout = frame.layout()
    activated = []
    original = layout.activate

    def activate():
        activated.append(window.layout().isEnabled())
        return original()

    monkeypatch.setattr(layout, "activate", activate)
    assert switch(window, app, "modern") == (True, "")
    assert not activated  # the transaction activates the final outer geometry
    frame.place(window.shell.chrome())
    assert activated == [True]  # standalone placement still lays out immediately


@pytest.mark.parametrize("stage", ["construction", "binding", "layout", "initialization", "rendering", "timeout"])
@pytest.mark.parametrize("destination", ["legacy", "modern"])
def test_parked_destination_rollback(map_window, app, fake_3d, destination, stage):
    window = map_window
    switcher = window.interface_switcher
    legacy_shell = window.shell
    assert switch(window, app, "modern") == (True, "")
    modern_shell = window.shell
    if destination == "modern":
        assert switch(window, app, "legacy", workspace="3d") == (True, "")
    source = window.shell
    candidate = switcher.parked[destination]
    snapshot = window.session.snapshot()
    preference = window.settings.value("interface")
    if stage == "rendering":
        fake_3d.fail_on_present = "parked rendering failure"
    elif stage == "timeout":
        fake_3d.present_after_ms = None
        switcher.timeout_ms = 10
    else:
        switcher.faults[stage] = "parked failure"
    # Observe rollback before asynchronous automatic recovery starts.
    seen = []
    switcher.finished.connect(lambda _destination, ok, _message: seen.append((
        (ok, window.shell, window.session.snapshot(), switcher.blocker.active),
        (window.settings.value("interface"), window.updatesEnabled() and window.layout().isEnabled(),
         window.view_host._held_layout, window.view_host._viewport_stack.layout().isEnabled(),
         source._parked, bool(source.binder._links._items)))))
    ok, _ = switch(window, app, destination, workspace="3d")
    assert not ok
    assert seen[0] == ((False, source, snapshot, False), (preference, True, None, True, False, True))
    if stage == "construction":
        assert switcher.parked[destination] is candidate
    if stage in ("rendering", "timeout", "initialization"):
        run_until(app, lambda: not window.renderer_recovery.recovery_pending
                  and window.shell.name == "legacy")
    assert legacy_shell is not modern_shell


@pytest.mark.parametrize("cleanup", ["sync", "end_refresh"])
def test_rollback_cleanup_failure_releases_transaction(make_window, app, monkeypatch, cleanup):
    window = make_window()
    window.view_host.show_workspace("3d")
    window.view_host.show_workspace("2d")
    app.processEvents()
    source, switcher = window.shell, window.interface_switcher
    resumed = []
    original_resume = window.terrain_view.resume_rendering

    def resume():
        assert window.view_host._held_layout is None
        assert window.layout().isEnabled() and window.updatesEnabled()
        resumed.append(assert_view_geometry(window))
        original_resume()

    def fail():
        raise RuntimeError("rollback cleanup failed")

    original_end = window._end_shell_refresh

    def end_refresh(token=None):
        if window.shell is source:
            fail()
        original_end(token)

    with monkeypatch.context() as patch:
        patch.setattr(window.terrain_view, "resume_rendering", resume)
        if cleanup == "sync":
            patch.setattr(source, "sync", fail)
        else:
            patch.setattr(window, "_end_shell_refresh", end_refresh)
        switcher.faults["initialization"] = "destination initialization failed"
        ok, message = switch(window, app, "modern")
        assert not ok and "destination initialization failed" in message
        assert "; cleanup: " in message and "rollback cleanup failed" in message
        assert "rollback cleanup failed" in window.statusBar().currentMessage()
        assert window.shell is source and not source._parked
        assert window.view_host._held_layout is None
        assert window.view_host._viewport_stack.layout().isEnabled()
        assert window.layout().isEnabled() and window.updatesEnabled()
        assert not window.terrain_view.rendering_suspended and resumed
        assert not switcher.blocker.active and switcher.pending is None
        assert window._shell_refresh_depth == 0 and not window.controllers.defer_refresh
        assert not window.binder.deferred
    window.renderer_recovery.cancel_recovery()
    assert switch(window, app, "modern") == (True, "")


@pytest.mark.parametrize("operation", ["block", "suspend", "paints", "hold", "layout", "show", "readiness", "commit"])
def test_forward_failure_releases_transaction(make_window, app, monkeypatch, operation):
    window = make_window()
    window.view_host.show_workspace("3d")
    window.view_host.show_workspace("2d")
    source, switcher = window.shell, window.interface_switcher
    owner, name = {
        "block": (switcher.blocker, "start"),
        "suspend": (switcher, "_suspend"),
        "paints": (window, "setUpdatesEnabled"),
        "hold": (window.view_host, "suspend_layout"),
        "layout": (window.layout(), "setEnabled"),
        "show": (window, "setUpdatesEnabled"),
        "readiness": (ModernShell, "wants_3d"),
        "commit": (ModernShell, "save_layout"),
    }[operation]
    original = getattr(owner, name)
    calls = []

    def fail_once(*args, **kwargs):
        result = original(*args, **kwargs)
        eligible = operation != "show" or args[0] is True
        if eligible and not calls:
            calls.append(True)
            raise RuntimeError("forward side effect failed")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, fail_once)
        ok, message = switch(window, app, "modern")
        assert calls and not ok and "forward side effect failed" in message
        assert window.shell is source and not source._parked
        assert switcher.parked.get(source.name) is not source
        assert window.view_host._held_layout is None
        assert window.view_host._viewport_stack.layout().isEnabled()
        assert window.layout().isEnabled() and window.updatesEnabled()
        assert not window.terrain_view.rendering_suspended
        assert not switcher.blocker.active and switcher.pending is None
    window.renderer_recovery.cancel_recovery()
    assert switch(window, app, "modern") == (True, "")


@pytest.mark.parametrize("rollback", [False, True])
def test_finish_attempts_all_cleanup_after_errors(make_window, app, monkeypatch, rollback):
    window = make_window()
    switcher = window.interface_switcher
    assert switch(window, app, "modern") == (True, "")
    window.session.set_playback("cinematic", 10)
    source = window.shell
    calls = []

    def fail_after(owner, name):
        original = getattr(owner, name)

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            calls.append(name)
            raise RuntimeError(name + " cleanup failed")

        patch.setattr(owner, name, fail)

    def layout_ready(_shell):
        window.session.playback["cinematic"] = 20

    with monkeypatch.context() as patch:
        patch.setattr(legacy.LegacyShell, "layout_ready", layout_ready)
        if rollback:
            switcher.faults["initialization"] = "finish rollback"
        fail_after(window.session, "set_playback")
        fail_after(window.terrain_view, "resume_rendering")
        fail_after(switcher.blocker, "stop")
        # Switching to Legacy 2D commits synchronously; rollback instead waits
        # for Legacy 3D initialization, after all layout side effects.
        ok, message = switch(window, app, "legacy", workspace="3d" if rollback else "2d")
        assert ok is (not rollback)
        assert "; cleanup: " in message
        assert "set_playback cleanup failed" in message
        assert "resume_rendering cleanup failed" in message and "stop cleanup failed" in message
        assert calls == ["set_playback", "resume_rendering", "stop"]
        assert window.session.playback["cinematic"] == 10
        if rollback:
            assert window.shell is source
        else:
            assert window.shell.name == "legacy"
        assert not window.terrain_view.rendering_suspended
        assert not switcher.blocker.active and switcher.pending is None
        assert window.layout().isEnabled() and window.updatesEnabled()
    window.renderer_recovery.cancel_recovery()
    assert switch(window, app, "legacy" if rollback else "modern") == (True, "")


def test_recovery_switch_cleanup_failure_can_be_retried(make_window, app, monkeypatch):
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    source = window.shell
    original_end = window._end_shell_refresh

    def sync():
        raise RuntimeError("recovery destination failed")

    def end_refresh(token=None):
        if window.shell is source:
            raise RuntimeError("recovery cleanup failed")
        original_end(token)

    messages = []
    window.interface_switcher.finished.connect(lambda _destination, _ok, message: messages.append(message))
    with monkeypatch.context() as patch:
        patch.setattr(window, "_sync_shell_panels", sync)
        patch.setattr(window, "_end_shell_refresh", end_refresh)
        window.renderer_recovery.recover("device unavailable")
        assert "recovery cleanup failed" in messages[-1]
        assert window.shell is source and window.renderer_recovery.recovery_pending
        assert window.view_host._held_layout is None
        assert window.view_host._viewport_stack.layout().isEnabled()
        assert window.layout().isEnabled() and window.updatesEnabled()
        assert not window.terrain_view.rendering_suspended
        assert not window.interface_switcher.blocker.active and window.interface_switcher.pending is None
    window.renderer_recovery.recover("device unavailable")
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert not window.renderer_recovery.recovery_pending


def test_layout_release_survives_posted_event_error(make_window, monkeypatch):
    window = make_window()
    host = window.view_host
    host.suspend_layout()

    def fail(*args):
        raise RuntimeError("posted layout failed")

    with monkeypatch.context() as patch:
        patch.setattr(QCoreApplication, "sendPostedEvents", fail)
        with pytest.raises(RuntimeError, match="posted layout failed"):
            host.resume_layout()
        assert host._held_layout is None
        assert host._viewport_stack.layout().isEnabled()
        assert_view_geometry(window)


def test_recovery_reuses_parked_legacy_and_releases_other_shells(map_window, app, fake_3d):
    window = map_window
    legacy_shell = window.shell
    assert switch(window, app, "modern") == (True, "")
    modern_shell = window.shell
    window.terrain_view.failed.emit("parked recovery")
    run_until(app, lambda: bool(window.renderer_recovery.recoveries))
    assert window.shell is legacy_shell
    assert window.view_host.current_workspace() == "2d" and window.view.isVisible()
    assert window.settings.value("interface") == "modern"
    assert window.interface_switcher.parked == {}
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(modern_shell)
    assert window.retry_3d()
    run_until(app, lambda: not window.renderer_recovery.retry_pending)
    assert not window.renderer_failure and window.view_host.current_workspace() == "3d"


@pytest.mark.parametrize("change", ["map", "game", "widget"])
def test_invalid_parked_shell_is_rebuilt(map_window, make_map, app, change):
    window = map_window
    retired = window.shell
    assert switch(window, app, "modern") == (True, "")
    if change == "map":
        doc, _ = make_map(16, 16, lighting=True)
        window.show_document(doc)
    elif change == "game":
        window.set_game_folder(None)
    else:
        retired.docks["objects"].deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.shell is not retired
    assert window.objects_dock.model is window.model
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(retired)


def test_parked_callbacks_are_detached_and_resync_current_values(
    map_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = map_window
    window.controllers.cinematics.new()
    window.controllers.events.new()
    legacy_shell = window.shell
    docks = legacy_shell.docks
    for name in ("settings", "cinematics", "events", "tools"):
        docks[name].ensure_built()
    assert switch(window, app, "modern") == (True, "")
    assert docks["settings"].refresh not in window.document.callbacks
    for name in ("cinematics", "events"):
        assert docks[name]._document_changed not in docks[name].document.callbacks
    calls = []
    original = legacy_shell.binder._controller_changed
    monkeypatch.setattr(legacy_shell.binder, "_controller_changed", lambda *args: calls.append(args))
    for controller in window.controllers.all():
        for setting in controller.SETTINGS:
            controller.changed.emit(setting.name)
        controller.availability_changed.emit()
    window.controllers.height.set("radius", 67)
    window.controllers.events.document.add_entry("Move", 10, 0, [])
    window.controllers.events.set("frame", 17)
    window.controllers.cinematics.set("frame", 19)
    assert calls == []
    monkeypatch.setattr(legacy_shell.binder, "_controller_changed", original)
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.shell is legacy_shell
    assert window.tools_dock.radius.value() == 67
    # M5 leaves hidden editor homes stale; their first reveal performs the resync.
    window.shell.show_tool_page("events")
    assert window.events_dock.table.rowCount() == 1
    assert window.events_dock.current_frame.value() == 17
    window.shell.tool_pane.pages["cinematics"].controls["cinematics.slot"][0].tabs.setCurrentIndex(0)
    assert window.cinematics_dock.current_frame.value() == 19
    for name in ("cinematics", "events"):
        dock = docks[name]
        assert dock.document.callbacks.count(dock._document_changed) == 1


def test_repeated_parking_has_bounded_widgets_and_callbacks(map_window: MainWindow, app: QApplication) -> None:
    window = map_window
    window.controllers.events.new()
    doc = window.session.replay_document
    legacy_shell = window.shell
    legacy_shell.docks["events"].ensure_built()
    owned_docks: set[QDockWidget] = set(window.findChildren(QDockWidget))
    built_docks: set[str] = {name for name, dock in legacy_shell.docks.items()
                             if isinstance(dock, LazyDock) and dock.is_built}
    for _ in range(8):
        assert switch(window, app, "modern") == (True, "")
        assert len(window.interface_switcher.parked) == 1
        assert set(window.findChildren(QDockWidget)) == owned_docks
        assert {name for name, dock in legacy_shell.docks.items()
                if isinstance(dock, LazyDock) and dock.is_built} == built_docks
        assert not any(dock.isVisible() for dock in legacy_shell.docks.values())
        assert legacy_shell.docks["events"]._document_changed not in doc.callbacks
        assert switch(window, app, "legacy", workspace="2d") == (True, "")
        assert window.shell is legacy_shell
        assert doc.callbacks.count(window.events_dock._document_changed) == 1
        assert set(window.findChildren(QDockWidget)) == owned_docks


def test_close_releases_parked_shell(map_window, app):
    window = map_window
    legacy_shell = window.shell
    assert switch(window, app, "modern") == (True, "")
    assert window.close()
    assert not window.interface_switcher.parked
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(legacy_shell)


def test_pending_edit_on_reused_shell_commits_once(map_window, app):
    window = map_window
    controller = window.controllers.height
    window.controllers.session_controller.set("tool", "Raise")
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    changes = []
    controller.changed.connect(lambda key: changes.append(key))
    type_pending(window.tools_dock.radius, "73")
    assert switch(window, app, "modern") == (True, "")
    assert controller.get("radius") == 73 and changes.count("radius") == 1
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.tools_dock.radius.value() == 73 and changes.count("radius") == 1


@pytest.mark.parametrize("changed", [False, True])
def test_parked_layout_restores_saved_bytes_after_activation(
    map_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch, changed: bool,
) -> None:
    window = map_window
    shell = window.shell
    for name in ("cinematics", "events"):
        shell.docks[name].show()
    dock = shell.docks["properties"]
    dock.hide()
    window.cinematics_dock.raise_()
    app.processEvents()
    alternate = shell.save_layout()
    dock.show()
    window.events_dock.raise_()
    app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    saved = window.settings.value("windowState")
    assert saved != alternate
    if changed:
        window.settings.setValue("windowState", alternate)
    calls = []
    original = window.restoreState

    def restore(*args):
        assert not window.updatesEnabled() and window.layout().isEnabled()
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(window, "restoreState", restore)
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.shell is shell
    # Qt retains the unchanged parked geometry; only a changed saved layout
    # needs restoration after the destination layout has activated.
    assert len(calls) == int(changed)
    assert dock.isHidden() == changed
    app.processEvents()
    assert window.cinematics_dock.visibleRegion().isEmpty() != changed
    assert window.events_dock.visibleRegion().isEmpty() == changed
    # The persisted key remains Legacy's windowState, including hidden docks.
    assert window.settings.value("windowState") == shell.save_layout()


def test_parked_hidden_and_floating_docks_keep_layout(map_window: MainWindow, app: QApplication) -> None:
    window = map_window
    shell = window.shell
    hidden = shell.docks["properties"]
    floating = shell.docks["settings"]
    hidden.hide()
    floating.setFloating(True)
    floating.show()
    app.processEvents()
    # At least the dock's minimum: the Classic style's controls are wider than
    # Fusion's, and a later layout pass would widen a narrower window anyway.
    floating.resize(max(320, floating.minimumSizeHint().width()), 420)
    app.processEvents()
    geometry = floating.geometry()
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert hidden.isHidden() and floating.isFloating()
    assert floating.geometry() == geometry


def test_rebuilt_shell_restores_saved_layout(map_window, app, monkeypatch):
    window = map_window
    retired = window.shell
    retired.docks["properties"].hide()
    assert switch(window, app, "modern") == (True, "")
    window.interface_switcher.release_parked()
    calls = []
    original = window.restoreState
    monkeypatch.setattr(window, "restoreState", lambda *args: calls.append(args) or original(*args))
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.shell is not retired and len(calls) == 1
    assert window.properties_dock.isHidden()


def test_dock_mount_batches_layout_and_enables_before_present(map_window, app, monkeypatch):
    window = map_window
    assert switch(window, app, "modern") == (True, "")
    calls = []
    for dock in window.interface_switcher.parked["legacy"].docks.values():
        original = dock.setVisible

        def visible(value, _original=original):
            if value:
                calls.append((window.updatesEnabled(), window.layout().isEnabled()))
            return _original(value)

        monkeypatch.setattr(dock, "setVisible", visible)
    view = window.terrain_view
    original = view.expect_first_present

    def present():
        assert window.updatesEnabled() and window.layout().isEnabled()
        original()

    monkeypatch.setattr(view, "expect_first_present", present)
    assert switch(window, app, "legacy", workspace="3d") == (True, "")
    # Initial placement is batched; final restore may show docks only after
    # layout activation, still before paints and presentation are enabled.
    assert calls and all(not paints for paints, _layout in calls)
    assert (False, False) in calls


@pytest.mark.parametrize("change", ["none", "edit", "undo", "edit_undo", "selection", "tool", "settings"])
def test_parked_refresh_generations(
    map_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    window = map_window
    doc = window.document
    if change == "undo":
        brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    shell = window.shell
    for name in ("settings", "features", "tools"):
        shell.docks[name].ensure_built()
    assert switch(window, app, "modern") == (True, "")
    calls: Counter[str] = Counter()
    for name, method in (("settings", "refresh"), ("features", "sync"), ("tools", "sync")):
        dock = shell.docks[name]
        original = getattr(dock, method)

        def refresh(*args, _original=original, _name=name, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(dock, method, refresh)
    if change in ("edit", "edit_undo"):
        brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    if change in ("undo", "edit_undo"):
        assert doc.undo()
    elif change == "selection":
        window.session.set_selection((987654,))
    elif change == "tool":
        window.controllers.session_controller.set("tool", "Raise")
    elif change == "settings":
        targets = dict(window.controllers.environment.get("targets"))
        targets["Layer materials"] = {"slot": 7}
        window.controllers.environment.set("targets", targets)
    calls.clear()
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    expected = ({"settings": 1, "features": 1, "tools": 1} if change in ("edit", "undo", "edit_undo") else
                {"features": 1} if change == "selection" else
                {"tools": 1} if change == "tool" else {"settings": 1} if change == "settings" else {})
    assert dict(calls) == expected
    if change == "tool":
        assert window.tools_dock.buttons["Raise"].isChecked()
    if change == "settings":
        assert window.settings_dock.selectors["Layer materials"].currentData() == {"slot": 7}


def test_features_unchanged_combos_are_not_rebuilt(map_window, monkeypatch):
    dock = map_window.features_dock
    dock.set_track_textures(["a.tga", "b.tga"])
    texture = dock.controls["tracks"]["texture"]
    texture.setEditText("custom.tga")
    combos = [*dock.selectors.values(), dock.point_selector, texture]
    for combo in combos:
        monkeypatch.setattr(combo, "clear", lambda: pytest.fail("unchanged combo cleared"))
        monkeypatch.setattr(combo, "addItems", lambda *_: pytest.fail("unchanged combo rebuilt"))
    dock.sync()
    assert texture.currentText() == "custom.tga"


def test_selection_changed_while_parked_updates_legacy_panels(make_window, object_map, app):
    window = make_window()
    doc, _ = object_map
    assert window.open_map(doc.path)
    window.controllers.objects.select([11])
    window.flush_chrome()
    assert window.properties_dock.objectid == 11
    assert switch(window, app, "modern") == (True, "")
    window.controllers.objects.select([12])
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert window.properties_dock.objectid == 12
    assert [index.row() for index in window.objects_dock.table.selectionModel().selectedRows()] == [1]


def test_synchronous_resume_present_does_not_arm_finished_transaction(map_window, app, monkeypatch):
    window = map_window
    assert switch(window, app, "modern") == (True, "")
    view = window.terrain_view
    original = view.resume_rendering
    resumes = []

    def resume():
        resumes.append(view.size())
        original()
        view.first_presented.emit(perf_counter())

    monkeypatch.setattr(view, "resume_rendering", resume)
    # The transaction commits inside resume; the request still succeeded.
    assert window.interface_switcher.request("legacy", workspace="3d") is True
    assert window.shell.name == "legacy"
    assert window.interface_switcher.pending is None
    assert not window.interface_switcher._timer.isActive()
    assert resumes == [view.size()]


def test_features_changed_combo_contents_still_refresh(map_window):
    dock = map_window.features_dock
    dock.set_track_textures(["a.tga", "b.tga"])
    combo = dock.controls["tracks"]["texture"]
    combo.setEditText("custom.tga")
    dock.set_track_textures(["c.tga", "a.tga"])
    assert [combo.itemText(i) for i in range(combo.count())] == ["a.tga", "c.tga"]
    assert combo.currentText() == "custom.tga"


@pytest.mark.parametrize("same_size", [False, True])
def test_opengl_resume_coalesces_resize_without_synchronous_repaint(app, monkeypatch, same_size):
    # Never show or initialize OpenGL: exercise the real lifecycle with a fake
    # Qt resize handler and repaint, so no native surface/context is required.
    view = Terrain3DView()
    calls, painted = [], []

    def qt_resize(widget, event):
        calls.append(("resize", event.size()))
        # QOpenGLWidget.resizeEvent sends a paint event after recreating its
        # FBO; its paintEvent draws only when updates are enabled.
        if widget.updatesEnabled():
            widget.paintGL()

    monkeypatch.setattr(QOpenGLWidget, "resizeEvent", qt_resize)
    monkeypatch.setattr(view, "_paint_gl", lambda: painted.append(view.size()))
    monkeypatch.setattr(view, "isValid", lambda: True)
    monkeypatch.setattr(view, "isVisible", lambda: True)
    monkeypatch.setattr(view, "update", lambda: calls.append(("update", view.rendering_suspended)))
    monkeypatch.setattr(view, "repaint", lambda: calls.append(("repaint", view.rendering_suspended)))
    view.resize(640, 480)
    view._framebuffer_geometry = (view.size(), view.devicePixelRatioF())
    view.suspend_rendering()
    view.resize(800, 600)
    view.resizeEvent(QResizeEvent(view.size(), QSize(640, 480)))
    final = QSize(640, 480) if same_size else QSize(900, 700)
    view.resize(final)
    view.resizeEvent(QResizeEvent(final, QSize(800, 600)))
    assert not calls
    view.expect_first_present()
    presented = []
    view.first_presented.connect(presented.append)
    view._frame_swapped()
    assert not presented  # suspended frames cannot finish the switch
    view.resume_rendering()
    assert [size for kind, size in calls if kind == "resize"] == ([] if same_size else [final])
    assert ("update", False) in calls
    assert not any(kind == "repaint" for kind, _ in calls)
    assert painted == []
    assert not view._pending_resize
    view._frame_swapped()
    assert presented == []  # composing the retained FBO is not a new frame
    view.paintGL()
    view._frame_swapped()
    assert len(presented) == 1
    assert painted == [final]
    view.close()


@pytest.mark.parametrize("rearranged", [False, True])
def test_switch_resizes_view_once_at_final_geometry(
    make_window: Callable[[], MainWindow], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, rearranged: bool,
) -> None:
    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy", workspace="3d") == (True, "")
    for name in ("layers", "objects", "properties"):
        window.shell.docks[name].show()
    app.processEvents()
    # Renderer initialization expands the fixture's original left column.
    # Its natural width is retained across an unchanged round trip.
    if not rearranged:
        window.resizeDocks([window.layers_dock], [window.layers_dock.minimumSizeHint().width()],
                           Qt.Orientation.Horizontal)
    if rearranged:
        window.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, window.properties_dock)
        app.processEvents()
        window.resizeDocks([window.objects_dock], [310], Qt.Orientation.Horizontal)
    for _ in range(3):
        app.processEvents()
    if rearranged:
        assert window.objects_dock.width() == 310
    captured = window.shell.save_layout()
    view = window.terrain_view
    resizes, resumes, restores = [], [], []

    class ResizeObserver(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Resize:
                resizes.append((event.size(), view.rendering_suspended))
            return False

    observer = ResizeObserver(view)
    view.installEventFilter(observer)
    original_resume = view.resume_rendering
    original_restore = window.restoreState

    def resume():
        resumes.append(view.size())
        original_resume()

    def restore(*args):
        assert view.rendering_suspended
        restores.append(args)
        return original_restore(*args)

    monkeypatch.setattr(view, "resume_rendering", resume)
    monkeypatch.setattr(window, "restoreState", restore)
    for _ in range(3):
        for destination in ("modern", "legacy"):
            resizes.clear()
            resumes.clear()
            restores.clear()
            assert switch(window, app, destination, workspace="3d") == (True, "")
            for _ in range(3):
                app.processEvents()
            assert len(resizes) <= 1, resizes
            assert all(size == view.size() and suspended for size, suspended in resizes)
            assert resumes == [view.size()]
            if destination == "legacy":
                # Settling the stripped frame first keeps Qt from redistributing
                # docks, so even a rearranged layout usually needs no restore.
                assert len(restores) <= int(rearranged)
                assert window.shell.save_layout() == captured
                assert window.settings.value("windowState") == captured
                if rearranged:
                    assert window.objects_dock.width() == 310


def test_d3d_resume_resizes_once_before_its_only_frame(app, monkeypatch):
    from tededit.ui import d3d_view
    from test_d3d_view_lifecycle import FakeRenderer

    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    view = d3d_view.D3DView()
    calls = []
    try:
        view.resize(640, 480)
        view.show()
        app.processEvents()
        monkeypatch.setattr(view.renderer, "resize", lambda *size: calls.append(("resize", size)))
        monkeypatch.setattr(view.renderer, "render", lambda *_: calls.append(("render", view._pixel_size())) or True)
        view.suspend_rendering()
        view.resize(800, 600)
        view.resize(900, 700)
        assert calls == []
        view.expect_first_present()
        presented = []
        view.first_presented.connect(presented.append)
        view.resume_rendering()
        final = view._pixel_size()
        assert calls == [("resize", final), ("render", final)]
        assert len(presented) == 1
    finally:
        view.close()
        view.deleteLater()
        app.processEvents()


@pytest.fixture(params=["d3d", "opengl"])
def geometry_window(
    request: pytest.FixtureRequest, make_window: Callable[[], MainWindow],
    make_map: Callable[..., Any], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    from tededit.ui import main_window, d3d_view
    from test_d3d_view_lifecycle import FakeRenderer

    if request.param == "d3d":
        monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
        factory = d3d_view.D3DTerrainView
    else:
        from PySide6.QtGui import QOpenGLContext

        probe_view = Terrain3DView()
        try:
            probe = QOpenGLContext()
            probe.setFormat(probe_view.format())
            if not probe.create():
                pytest.skip("Qt offscreen platform cannot create an OpenGL context")
            fmt = probe.format()
            if probe.isOpenGLES() or (fmt.majorVersion(), fmt.minorVersion()) < (3, 3):
                pytest.skip("Offscreen context does not support desktop OpenGL 3.3")
            probe_view.show()
            app.processEvents()
            if probe_view.context() is None or not probe_view.context().isValid():
                pytest.skip("Qt offscreen platform cannot create a QOpenGLWidget context")
        finally:
            probe_view.close()
            probe_view.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            app.processEvents()
        factory = Terrain3DView
    monkeypatch.setattr(main_window, "create_terrain_view", factory)
    window = make_window()
    window.resize(1400, 900)
    doc, _ = make_map(14, 14, lighting=True)
    window.show_document(doc)
    window.view_host.show_workspace("3d")
    window.view_host.show_workspace("2d")
    window.resizeDocks([window.shell.tool_pane], [PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    for _ in range(3):
        app.processEvents()
    return window


def assert_view_geometry(window):
    host = window.view_host
    expected = host._viewport_stack.contentsRect()
    assert not expected.isEmpty()
    for index in range(window.tabs.count()):
        assert window.tabs.widget(index).geometry() == expected, (index, expected,
                                                                window.tabs.widget(index).geometry())
    return expected.size()


@pytest.mark.parametrize("workspace", ["2d", "3d"])
@pytest.mark.parametrize("arrangement", ["unchanged", "moved", "resized"])
def test_switch_applies_container_geometry_before_present(
    geometry_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
    workspace: str, arrangement: str,
) -> None:
    window = geometry_window
    if arrangement == "moved":
        window.properties_dock.show()
        window.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, window.properties_dock)
    elif arrangement == "resized":
        window.objects_dock.show()
        window.resizeDocks([window.objects_dock], [310], Qt.Orientation.Horizontal)
    window.view_host.show_workspace(workspace)
    for _ in range(3):
        app.processEvents()
    legacy_size = window.tabs.currentWidget().size()
    modern_size: QSize | None = None
    saved = window.shell.save_layout()
    view = window.terrain_view
    resizes, device_resizes, resumed, presented = [], [], [], []
    original_resume = view.resume_rendering

    if isinstance(view, Terrain3DView):
        qt_resize = QOpenGLWidget.resizeEvent

        def resize(widget, event):
            device_resizes.append(event.size())
            qt_resize(widget, event)

        monkeypatch.setattr(QOpenGLWidget, "resizeEvent", resize)
    else:
        renderer_resize = view.renderer.resize

        def resize(*size):
            device_resizes.append(QSize(*size))
            return renderer_resize(*size)

        monkeypatch.setattr(view.renderer, "resize", resize)

    class ResizeObserver(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Resize:
                resizes.append((event.size(), view.rendering_suspended))
            return False

    observer = ResizeObserver(view)
    view.installEventFilter(observer)

    def resume():
        resumed.append(assert_view_geometry(window))
        original_resume()

    monkeypatch.setattr(view, "resume_rendering", resume)
    view.first_presented.connect(lambda _moment: presented.append(assert_view_geometry(window)))
    for _ in range(2):
        for destination in ("modern", "legacy"):
            resizes.clear()
            device_resizes.clear()
            resumed.clear()
            presented.clear()
            assert switch(window, app, destination, workspace=workspace) == (True, "")
            final = assert_view_geometry(window)
            assert resumed == [final]
            # A hidden page may deliver its previous deferred resize on show;
            # rendering stays suspended and only the final size reaches the GPU.
            assert all(suspended for _size, suspended in resizes)
            if workspace == "3d":
                assert len(resizes) <= 1, resizes
                assert all(size == final for size, _suspended in resizes)
            assert len(device_resizes) <= 1, device_resizes
            pixel_size = (final if isinstance(view, Terrain3DView)
                          else QSize(*view._pixel_size()))
            assert all(size == pixel_size for size in device_resizes)
            if destination == "modern":
                assert final != legacy_size
                if modern_size is None:
                    modern_size = final
                assert final == modern_size
                assert presented and presented[0] == final
                # The hidden page must already fit before it is shown later.
                window.view_host.show_workspace(workspace)
                assert assert_view_geometry(window) == final
            else:
                assert final == legacy_size
                assert window.shell.save_layout() == saved
            for _ in range(3):
                app.processEvents()
            assert assert_view_geometry(window) == final


@pytest.mark.parametrize("workspace", ["2d", "3d"])
@pytest.mark.parametrize("destination,stage", [(destination, stage)
                         for destination in ("modern", "legacy")
                         for stage in ("binding", "layout", "initialization", "rendering")])
def test_rollback_applies_container_geometry(geometry_window, app, monkeypatch,
                                           workspace, destination, stage):
    window = geometry_window
    if destination == "legacy":
        assert switch(window, app, "modern") == (True, "")
    window.view_host.show_workspace(workspace)
    app.processEvents()
    source = window.shell
    expected = window.tabs.currentWidget().size()
    resumed = []
    original_resume = window.terrain_view.resume_rendering

    def resume():
        resumed.append(assert_view_geometry(window))
        original_resume()

    monkeypatch.setattr(window.terrain_view, "resume_rendering", resume)
    if stage == "rendering":
        # Fail after destination layout and release, before its first frame.
        monkeypatch.setattr(window.terrain_view, "expect_first_present",
                            lambda: (_ for _ in ()).throw(RuntimeError("geometry rollback")))
    else:
        window.interface_switcher.faults[stage] = "geometry rollback"
    ok, message = switch(window, app, destination, workspace="3d")
    assert not ok and "geometry rollback" in message
    assert window.shell is source
    assert assert_view_geometry(window) == expected
    if source.name == "modern":
        assert source.browser.isVisible() and source.status.isVisible()
    else:
        assert not window.view_host.frame.regions["bottom"].isVisible()
    assert resumed and resumed[-1] == expected
    window.renderer_recovery.cancel_recovery()
    for other in ("3d" if workspace == "2d" else "2d", workspace):
        window.view_host.show_workspace(other)
        app.processEvents()
        assert assert_view_geometry(window) == expected


def test_recovery_applies_container_geometry_and_retry_fits(geometry_window: MainWindow, app: QApplication) -> None:
    window = geometry_window
    legacy_size = window.view.size()
    assert switch(window, app, "modern") == (True, "")
    modern_size: QSize = assert_view_geometry(window)
    assert modern_size != legacy_size
    window.terrain_view.failed.emit("geometry recovery")
    run_until(app, lambda: bool(window.renderer_recovery.recoveries))
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert assert_view_geometry(window) == legacy_size
    # Recovery replaces the failed page, which must fit even while hidden.
    window.view_host.show_workspace("3d")
    app.processEvents()
    assert assert_view_geometry(window) == legacy_size
    window.view_host.show_workspace("2d")
    assert window.retry_3d()
    run_until(app, lambda: not window.renderer_recovery.retry_pending)
    assert not window.renderer_failure
    assert assert_view_geometry(window) == legacy_size


def test_first_modern_switch_binds_the_idle_prebuilt_shell(make_window, make_map, app, monkeypatch):
    builds = []
    original = ModernShell.build

    def build(self):
        builds.append(self)
        return original(self)

    monkeypatch.setattr(ModernShell, "build", build)
    window = make_window()
    switcher = window.interface_switcher
    prebuilt = switcher.parked["modern"]
    assert builds == [prebuilt] and prebuilt._parked and not prebuilt.ever_bound
    assert window.shell.name == "legacy" and not any(w.isVisible() for w in prebuilt._owned_widgets())
    assert all(root.testAttribute(Qt.WidgetAttribute.WA_WState_Polished) for root in prebuilt.theme_roots())
    # A map and a game-folder change alter the configuration; an unbound shell holds none of it.
    window.set_game_folder(None)
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    assert switch(window, app, "modern") == (True, "")
    assert window.shell is prebuilt and builds == [prebuilt]
    assert prebuilt.ever_bound and not prebuilt._parked and prebuilt.minimap._bound
    assert "renderer.retry_3d" in prebuilt.binder.triggers and prebuilt.overlays.active
    assert prebuilt.status.segment("objects") == ""
    assert prebuilt.status.segment("budget") == window.budget().text
    window.statusBar().showMessage("prebuilt links are live")
    assert prebuilt.status.segments["message"] == "prebuilt links are live"
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert switch(window, app, "modern") == (True, "")
    assert window.shell is prebuilt and builds == [prebuilt]


@pytest.mark.parametrize("stage", ["construction", "binding", "layout"])
def test_prebuilt_shell_rollback(map_window, app, stage):
    window = map_window
    switcher = window.interface_switcher
    prebuilt = switcher.parked["modern"]
    source = window.shell
    switcher.faults[stage] = "prebuilt failure"
    ok, message = switch(window, app, "modern")
    assert not ok and "prebuilt failure" in message
    assert window.shell is source and not source._parked and switcher.pending is None
    if stage == "construction":   # refused before the parked shell was taken
        assert switcher.parked["modern"] is prebuilt
    else:
        assert "modern" not in switcher.parked
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not shiboken6.isValid(prebuilt)
    assert switch(window, app, "modern") == (True, "")
    assert window.shell.ever_bound and window.shell.minimap._bound


def test_close_retires_the_prebuilt_shell(make_window, app):
    window = make_window()
    prebuilt = window.interface_switcher.parked["modern"]
    assert window.close()
    assert not window.interface_switcher.parked
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(prebuilt)


def test_prebuild_only_from_an_idle_legacy_shell(make_window, app, fake_3d):
    window = make_window()
    switcher = window.interface_switcher
    prebuilt = switcher.parked["modern"]
    window._prebuild_modern()
    assert switcher.parked == {"modern": prebuilt}
    assert switch(window, app, "modern") == (True, "")
    window._prebuild_modern()
    assert set(switcher.parked) == {"legacy"}
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    window._prebuild_modern()   # the bound shell parked by the switch stays
    assert switcher.parked["modern"] is prebuilt
    switcher.release_parked()
    fake_3d.present_after_ms = None
    assert switcher.request("modern") and switcher.pending is not None
    window._prebuild_modern()
    assert "modern" not in switcher.parked
    switcher.abort("test")
    run_until(app, lambda: not window.renderer_recovery.recovery_pending and window.shell.name == "legacy")
    assert "modern" not in switcher.parked


def test_parked_history_follows_a_target_change(make_window, make_map, app):
    window = make_window()
    prebuilt = window.interface_switcher.parked["modern"]
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    window.controllers.events.new()
    window.session.set_target("replay")   # while Modern is parked: its selector's signals are blocked
    assert switch(window, app, "modern") == (True, "")
    history = prebuilt.right_panel.history
    assert history.kind == "replay" and history.document_selector.currentData() == "replay"
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    window.session.set_target("map")
    assert switch(window, app, "modern") == (True, "")
    assert window.shell is prebuilt
    assert history.kind == "map" and history.document_selector.currentData() == "map"


def test_failed_idle_parking_retires_the_prebuilt_shell(make_window, app, monkeypatch):
    original, parked = ModernShell.park, []

    def park(self):
        parked.append(self)
        original(self)
        raise RuntimeError("idle park failure")

    with monkeypatch.context() as patch:
        patch.setattr(ModernShell, "park", park)
        window = make_window()
    assert parked and "modern" not in window.interface_switcher.parked
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(parked[0])
    assert not window.findChildren(QWidget, "modernContextBar")
    assert switch(window, app, "modern") == (True, "")


def test_idle_prebuild_stages_hidden_chrome_without_disturbing_legacy(make_window, app, monkeypatch):
    rendered = []
    original = QWidget.render
    monkeypatch.setattr(QWidget, "render", lambda widget, *args, **kwargs: (rendered.append(widget),
                                                                             original(widget, *args, **kwargs)))
    window = make_window()
    prebuilt = window.interface_switcher.parked["modern"]
    frame = window.view_host.frame
    assert set(rendered) >= {*prebuilt.chrome().values(), *prebuilt.overlay_groups}
    for name, widget in prebuilt.chrome().items():
        region = frame.regions[name]
        assert region.layout().indexOf(widget) >= 0
        assert region.isHidden() and not widget.isVisible()
    assert frame.panel_splitter.handle(1).property("tedTheme") == "modern"
    assert window.shell.name == "legacy" and not window.tabs.tabBar().isVisible()
    assert switch(window, app, "modern") == (True, "")
    assert all(widget.isVisible() for widget in prebuilt.chrome().values())


def test_first_switch_preparation_runs_at_startup_and_after_a_map_opens(make_window, make_map, app, monkeypatch):
    from tededit.ui.shells import Shell
    prepared = []
    original = Shell.prepare_park
    monkeypatch.setattr(Shell, "prepare_park", lambda shell: (prepared.append(shell.name), original(shell)))
    window = make_window()
    assert prepared == ["legacy"]
    doc, _ = make_map(14, 14, lighting=True)
    assert window.open_map(doc.path)
    app.processEvents()
    assert prepared == ["legacy", "legacy"]
    assert switch(window, app, "modern") == (True, "")
    window.show_document(window.document)
    app.processEvents()
    assert prepared[-1] == "modern" and "modern" not in window.interface_switcher.parked


def test_idle_preparation_leaves_the_legacy_layout_unchanged(make_window, app, monkeypatch):
    from tededit.ui import main_window
    with monkeypatch.context() as patch:
        patch.setattr(main_window.MainWindow, "_prepare_first_switch", lambda window: None)
        window = make_window()

    def layout():
        frame = window.view_host.frame
        return (window.size(), window.minimumSize(), window.minimumSizeHint(), bytes(window.saveState()),
                frame.panel_splitter.sizes(), [region.isHidden() for region in frame.regions.values()],
                {name: (dock.geometry(), dock.isVisible()) for name, dock in window.shell.docks.items()},
                window.view_host.tabs.currentIndex(), window.view_host.tabs.tabBar().isVisible())
    app.processEvents()
    before = layout()
    window._prepare_first_switch()
    app.processEvents()
    assert "modern" in window.interface_switcher.parked
    assert layout() == before
