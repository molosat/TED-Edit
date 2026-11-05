"""Recovery to Legacy 2D and Retry 3D (§2.5, §6) with substitute views (offscreen)."""

import shiboken6
import pytest

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QDialog

from tededit import brushes
from tededit.brushes import Brush
from tededit.ui import main_window
from test_ui_shells import (FakeTerrainView, app, fake_3d, make_map, make_window,  # noqa: F401
                            map_window, run_until)


def settle(window, app):
    run_until(app, lambda: window.interface_switcher.pending is None)
    for _ in range(3):
        app.processEvents()


def no_gpu(parent):
    raise RuntimeError("no GPU here")


def edited(window):
    brushes.raise_height(window.document, Brush(radius=55, strength=25), (60, 40))
    window._document_changed(window.document)
    return list(window.document.history.labels)


def test_startup_recovery_keeps_session_and_preference(map_window, app, monkeypatch):
    window = map_window
    labels = edited(window)
    monkeypatch.setattr(main_window, "create_terrain_view", no_gpu)
    window.settings.setValue("interface", "modern")
    window.apply_saved_interface()
    settle(window, app)
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert "no GPU here" in window.renderer_failure
    assert window.settings.value("interface") == "modern"
    assert window.document.dirty and list(window.document.history.labels) == labels
    assert window.command_actions["renderer.retry_3d"].isEnabled()
    assert "Retry 3D" in window.view_host.page("3d").text() and "no GPU here" in window.view_host.page("3d").text()


def test_swap_failure_recovers_to_legacy_2d(map_window, app, fake_3d):
    window = map_window
    fake_3d.fail_on_present = "device lost"
    assert window.interface_switcher.request("modern")
    settle(window, app)
    assert window.interface_switcher.last_failure_stage == "rendering"
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert window.renderer_failure == "device lost" and window.settings.value("interface") is None
    assert window.renderer_recovery.recoveries


def test_layout_failure_rolls_back_without_recovery(map_window, app):
    window = map_window
    window.interface_switcher.faults["layout"] = "layout boom"
    assert not window.interface_switcher.request("modern")
    settle(window, app)
    assert window.interface_switcher.last_failure_stage == "layout"
    assert window.renderer_failure == "" and not window.renderer_recovery.recoveries


def test_refused_request_during_timeout_rollback_preserves_recovery(make_window, app, fake_3d, monkeypatch):
    from test_ui_interface_switch import switch

    window = make_window()
    assert switch(window, app, "modern") == (True, "")
    switcher = window.interface_switcher
    fake_3d.present_after_ms = None
    assert switcher.request("legacy", workspace="3d")
    p, refused, outcomes = switcher.pending, [], []
    original = window._sync_shell_panels

    def sync():
        if switcher.pending is p and p.state == "rollback" and not refused:
            before = switcher.last_failure_stage
            assert not switcher.request("modern")
            assert switcher.pending is p and switcher.last_failure_stage == before
            assert not window.renderer_recovery.recovery_pending
            refused.append(True)
        original()

    monkeypatch.setattr(window, "_sync_shell_panels", sync)
    switcher.finished.connect(lambda destination, ok, message:
                              outcomes.append((ok, switcher.last_failure_stage)))
    switcher._timed_out()
    assert refused and outcomes[-1] == (False, "timeout")
    assert window.renderer_recovery.recovery_pending
    settle(window, app)
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert window.renderer_recovery.recoveries and not window.renderer_recovery.recovery_pending
    assert window.settings.value("interface") == "modern"


@pytest.mark.parametrize("source_name", ["legacy", "modern"])
@pytest.mark.parametrize("step", ["serialize", "persist"])
def test_commit_failure_keeps_healthy_3d_workspace(make_window, app, monkeypatch, source_name, step):
    from test_ui_interface_switch import switch
    from tededit.ui.shells import shell_class

    window = make_window()
    if source_name == "modern":
        assert switch(window, app, "modern") == (True, "")
    else:
        window.view_host.show_workspace("3d")
        app.processEvents()
    source, view = window.shell, window.terrain_view
    destination = "modern" if source_name == "legacy" else "legacy"
    failures = []

    def fail_once(original):
        def call(*args, **kwargs):
            value = original(*args, **kwargs)
            if not failures:
                failures.append(True)
                raise RuntimeError("commit failure")
            return value
        return call

    with monkeypatch.context() as patch:
        if step == "serialize":
            cls = shell_class(destination)
            patch.setattr(cls, "save_layout", fail_once(cls.save_layout))
        else:
            patch.setattr(window.settings, "setValue", fail_once(window.settings.setValue))
        ok, message = switch(window, app, destination, workspace="3d")
    settle(window, app)
    recovery = window.renderer_recovery
    assert not ok and "during commit: commit failure" in message
    assert window.interface_switcher.last_failure_stage == "commit"
    assert not recovery.recovery_pending and not recovery._recovery_timer.isActive() and recovery.recoveries == []
    assert window.shell is source and not source._parked and window.view_host.current_workspace() == "3d"
    assert window.terrain_view is view and view.isVisible() and not view.rendering_suspended
    assert window.renderer_failure == "" and "3D view unavailable" not in window.statusBar().currentMessage()
    assert "during commit" in window.statusBar().currentMessage()


def test_later_failure_in_modern_recovers_and_keeps_the_session(map_window, app, fake_3d):
    window = map_window
    hub = window.controllers
    hub.session_controller.set("tool", "Raise", force=True)
    ids = [obj.objectid for obj in window.model.objects][:1]
    window._set_selection(ids)
    labels = edited(window)
    assert window.interface_switcher.request("modern")
    settle(window, app)
    assert window.shell.name == "modern" and window.settings.value("interface") == "modern"
    window.terrain_view.failed.emit("device removed")
    settle(window, app)
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert window.settings.value("interface") == "modern"          # preference unchanged
    assert hub.tool() == "Raise" and tuple(window.session.selection) == tuple(ids)
    assert list(window.document.history.labels) == labels and window.document.dirty
    assert "device removed" in window.view_host.page("3d").text()


def test_failure_during_modal_defers_recovery_until_legacy_2d_is_active(map_window, app):
    window = map_window
    edited(window)
    window.controllers.cinematics.new()
    window.controllers.events.new()
    window.session.set_playback("cinematic", 13)
    window.session.set_playback("replay", 7)
    pending = window.controllers.tracks.pending
    pending.active = True
    pending.points.extend([(40.0, 60.0), (60.0, 80.0)])
    assert window.interface_switcher.request("modern")
    settle(window, app)
    assert window.shell.name == "modern"
    snapshot, points = window.session.snapshot(), tuple(pending.points)
    preference = window.settings.value("interface")
    recovery, seen = window.renderer_recovery, []
    recovery.recovered.connect(lambda message: seen.append(
        (message, window.shell.name, window.view_host.current_workspace(), window.view.isVisible(),
         window.interface_switcher.pending)))
    box = QDialog(window)
    box.setWindowTitle("Renderer settings")
    box.setWindowModality(Qt.WindowModality.ApplicationModal)
    box.open()
    app.processEvents()
    assert QApplication.activeModalWidget() is box
    try:
        window.terrain_view.failed.emit("device removed during modal")
        run_until(app, lambda: recovery.recovery_pending)
        elapsed = []
        QTimer.singleShot(120, lambda: elapsed.append(True))
        run_until(app, lambda: bool(elapsed))  # cross multiple deferred recovery checks
        assert window.shell.name == "modern" and not seen and recovery.recoveries == []
        assert "Switched to Legacy" not in window.statusBar().currentMessage()
        assert recovery.recovery_pending and window.renderer_failure == "device removed during modal"
        assert window.session.snapshot() == snapshot and tuple(pending.points) == points
        box.close()
        run_until(app, lambda: len(seen) == 1)
        assert seen == [("device removed during modal", "legacy", "2d", True, None)]
        assert recovery.recoveries == ["device removed during modal"] and not recovery.recovery_pending
        assert window.session.snapshot() == snapshot and pending.active and tuple(pending.points) == points
        assert window.settings.value("interface") == preference == "modern"
        assert "Switched to Legacy" in window.statusBar().currentMessage()
    finally:
        box.close()
        box.deleteLater()


def test_later_failure_in_legacy_shows_2d_and_waits_for_retry(map_window, app, fake_3d):
    window = map_window
    window.view_host.show_workspace("3d")
    window.terrain_view.failed.emit("device hung")
    settle(window, app)
    assert window.view_host.current_workspace() == "2d" and window.terrain_view is None
    window.view_host.show_workspace("3d")                  # no silent recreation while failed
    assert window.terrain_view is None and "device hung" in window.view_host.page("3d").text()


def test_retry_3d_success_restores_3d_without_changing_preference(map_window, app, fake_3d):
    window = map_window
    window.settings.setValue("interface", "modern")
    window.view_host.show_workspace("3d")
    window.terrain_view.failed.emit("device hung")
    settle(window, app)
    assert window.controllers.registry.state("renderer.retry_3d").enabled
    window.controllers.registry.run("renderer.retry_3d")
    run_until(app, lambda: "3D view restored" in window.statusBar().currentMessage())
    assert window.renderer_failure == "" and isinstance(window.terrain_view, fake_3d)
    assert window.view_host.current_workspace() == "3d" and window.shell.name == "legacy"
    assert window.settings.value("interface") == "modern"
    assert not window.controllers.registry.state("renderer.retry_3d").enabled


def test_retry_3d_failure_stays_in_legacy_2d(map_window, app, fake_3d, monkeypatch):
    window = map_window
    window.view_host.show_workspace("3d")
    window.terrain_view.failed.emit("device hung")
    settle(window, app)
    monkeypatch.setattr(main_window, "create_terrain_view", no_gpu)
    assert not window.retry_3d()
    settle(window, app)
    assert window.view_host.current_workspace() == "2d" and "no GPU here" in window.renderer_failure


def test_choosing_a_renderer_retries_until_presentation(map_window, app, fake_3d):
    window = map_window
    window.view_host.show_workspace("3d")
    window.terrain_view.failed.emit("device hung")
    settle(window, app)
    fake_3d.present_after_ms = None
    window.set_terrain_renderer("OpenGL")
    assert window.renderer_failure == "device hung" and window.renderer_recovery.retry_pending
    window.terrain_view.first_presented.emit(1.0)
    assert window.renderer_failure == "" and isinstance(window.terrain_view, fake_3d)


def test_retry_that_never_presents_times_out_and_ignores_stale_callbacks(map_window, app, fake_3d):
    window = map_window
    labels = edited(window)
    window.settings.setValue("interface", "modern")
    window.view_host.show_workspace("3d")
    window.terrain_view.failed.emit("device hung")
    settle(window, app)
    fake_3d.present_after_ms = None
    recovery = window.renderer_recovery
    recovery.timeout_ms = 50
    assert window.retry_3d()
    attempt, old = recovery._retry, window.terrain_view
    assert window.renderer_failure == "device hung" and recovery.retry_pending
    assert not window.retry_3d()  # no overlapping attempts
    run_until(app, lambda: not recovery.retry_pending and window.terrain_view is None)
    assert window.shell.name == "legacy" and window.view_host.current_workspace() == "2d"
    assert "did not present" in window.renderer_failure
    assert window.document.dirty and list(window.document.history.labels) == labels
    assert window.settings.value("interface") == "modern"
    assert not attempt.links._items and (not shiboken6.isValid(attempt.timer) or not attempt.timer.isActive())
    assert window.retry_3d()
    replacement = window.terrain_view
    recovery._retry_presented(attempt, old, 2.0)  # queued stale success, even after disconnection
    recovery._retry_failed(attempt, old, "stale failure")
    assert recovery.retry_pending and window.renderer_failure
    replacement.first_presented.emit(3.0)
    assert not recovery.retry_pending and window.renderer_failure == ""


def test_retry_failure_and_cancellation_release_callbacks(map_window, app, fake_3d):
    window = map_window
    window.view_host.show_workspace("3d")
    window.terrain_view.failed.emit("device hung")
    settle(window, app)
    fake_3d.present_after_ms = None
    recovery = window.renderer_recovery
    assert window.retry_3d()
    failed_attempt = recovery._retry
    window.terrain_view.failed.emit("retry failed")
    run_until(app, lambda: not recovery.retry_pending and window.terrain_view is None)
    assert not failed_attempt.links._items and (not shiboken6.isValid(failed_attempt.timer) or not failed_attempt.timer.isActive())
    assert window.view_host.current_workspace() == "2d"
    assert window.retry_3d()
    cancelled, view = recovery._retry, window.terrain_view
    recovery.cancel_retry()
    settle(window, app)
    assert not recovery.retry_pending and window.terrain_view is None
    assert window.view_host.current_workspace() == "2d"
    assert not cancelled.links._items and (not shiboken6.isValid(cancelled.timer) or not cancelled.timer.isActive())
    recovery._retry_presented(cancelled, view, 4.0)
    assert window.renderer_failure and "3D view restored" not in window.statusBar().currentMessage()
