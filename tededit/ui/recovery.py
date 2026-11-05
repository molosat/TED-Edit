"""Session-preserving recovery to Legacy's 2D workspace, and Retry 3D (§2.5, §6)."""

import shiboken6
from types import SimpleNamespace
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication

from .bindings import Links
from .view_host import WORKSPACE_2D, WORKSPACE_3D

RENDERER_STAGES = ("initialization", "rendering", "timeout")
RETRY_TIMEOUT_MS = 5000
DELIVERED_EDITING = frozenset({"pick_terrain", "stroke", "brush_ring", "pick_objects", "drag_objects",
                               "place_objects", "marquee", "object_overlays", "pick_tracks", "pick_decals",
                               "decal_overlays", "track_overlays", "pick_zones", "zone_overlays",
                               "pick_cinematics", "cinematic_overlays"})


class RendererRecovery(QObject):
    recovered = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.recoveries = []
        self._retry = None
        self.timeout_ms = RETRY_TIMEOUT_MS
        self._recovery_message = None
        self._recovering = False
        self._recovery_timer = QTimer(self)
        self._recovery_timer.setSingleShot(True)
        self._recovery_timer.timeout.connect(self._resume_recovery)
        window.interface_switcher.finished.connect(self._switch_finished)

    @staticmethod
    def check_editing(view):
        capabilities = getattr(view, "editing_capabilities", None)
        try:
            supported = frozenset(capabilities()) if callable(capabilities) else frozenset()
        except Exception as exc:
            return f"The 3D view cannot edit: {exc}"
        missing = DELIVERED_EDITING-supported
        return "The 3D view cannot edit: missing " + ", ".join(sorted(missing)) if missing else None

    def renderer_failed(self, message):
        """The window's failure path: the 3D view could not start or stopped."""
        self._release_retry()
        self.window.renderer_failure = message
        self.window._update_actions()
        # A pending switch rolls back first; its finished signal recovers.
        if self.window.interface_switcher.pending is None:
            self._queue_recovery(message)

    def _switch_finished(self, destination, ok, message):
        if self.window.interface_switcher.pending is not None:
            return  # a refused re-entrant request is not the active switch's outcome
        if self.recovery_pending:
            if not self._recovering:
                self._recovery_timer.start(0)  # finish the accepted recovery or resume after another switch
            return
        if ok or self.window.interface_switcher.last_failure_stage not in RENDERER_STAGES:
            return
        # Prefer the view's precise failure report when it has already arrived.
        self._queue_recovery(self.window.renderer_failure or message)

    def _queue_recovery(self, message):
        self._recovery_message = message
        self.window._update_actions()
        self._recovery_timer.start(0)

    def recover(self, message):
        self._recovery_message = message
        self.window._update_actions()
        self._resume_recovery()

    @property
    def recovery_pending(self):
        return self._recovery_message is not None

    def cancel_recovery(self):
        self._recovery_timer.stop()
        self._recovery_message = None

    def _legacy_2d_active(self):
        window = self.window
        return (window.shell.name == "legacy" and window.view_host.current_workspace() == WORKSPACE_2D
                and window.view.isVisible() and window.interface_switcher.pending is None)

    def _resume_recovery(self):
        window = self.window
        if not shiboken6.isValid(window):
            self.cancel_recovery()
            return
        if not self.recovery_pending or self._recovering:
            return
        if QApplication.activeModalWidget() is not None or window.interface_switcher.pending is not None:
            self._recovery_timer.start(50)
            return
        message = self._recovery_message
        window.renderer_failure = message
        if window.shell.name != "legacy":
            # Automatic recovery never persists the interface choice.
            self._recovering = True
            try:
                accepted = window.interface_switcher.request("legacy", persist=False, workspace=WORKSPACE_2D)
            finally:
                self._recovering = False
            if not accepted:
                if QApplication.activeModalWidget() is not None:
                    self._recovery_timer.start(50)
                else:
                    window.controllers.session_controller.report(
                        "error", f"3D view unavailable: {message}. Legacy 2D recovery is still pending; "
                                 "the interface switch failed. Try recovery again after resolving the switch error.")
                return
        elif window.view_host.current_workspace() != WORKSPACE_2D:
            window.view_host.show_workspace(WORKSPACE_2D)
        if not self._legacy_2d_active():
            self._recovery_timer.start(50)
            return
        self.cancel_recovery()
        window.interface_switcher.release_parked()
        window._update_actions()
        window.controllers.session_controller.report(
            "error", f"3D view unavailable: {message}. Switched to Legacy's 2D map; "
                     "use Retry 3D or choose another 3D renderer (Settings).")
        self.recoveries.append(message)
        self.recovered.emit(message)

    def retry(self):
        window = self.window
        if self.retry_pending or window.interface_switcher.pending is not None \
                or QApplication.activeModalWidget() is not None:
            return False
        if self.recovery_pending or window.shell.name != "legacy":
            self.recover(window.renderer_failure or "Retrying the 3D view")
            if self.recovery_pending or not self._legacy_2d_active():
                return False
        self.cancel_recovery()  # stop queued recovery from the previous attempt
        # Retain the reason throughout initialization; only matching presentation clears it.
        if not window.renderer_failure:
            window.renderer_failure = "Waiting for the 3D view to present"
        attempt = self._retry = SimpleNamespace(view=None, links=Links(), timer=QTimer(self))
        attempt.timer.setSingleShot(True)
        attempt.links.connect(attempt.timer.timeout,
                              lambda a=attempt: self._retry_failed(a, a.view,
                                  f"The 3D retry did not present within {self.timeout_ms} ms"))
        window._terrain_failure_timer.stop()
        old = window.terrain_view
        if old is not None:
            if hasattr(old, "cleanup"):
                old.cleanup()
            window.terrain_view = None
        window._textures_requested = None
        window._object_assets_requested = None
        window._particle_assets_requested = None
        window._terrain_dirty = True
        window._update_actions()
        window._activate_3d(retry=True)  # a creation failure goes through renderer_failed → Legacy 2D
        view = window.terrain_view
        if view is None or self._retry is not attempt:
            self._release_retry()
            return False
        if not hasattr(view, "expect_first_present"):
            self._retry_failed(attempt, None, "The replacement has no presentation readiness signal")
            return False
        attempt.view = view
        try:
            attempt.links.connect(view.first_presented,
                                  lambda moment, a=attempt, v=view: self._retry_presented(a, v, moment))
            attempt.links.connect(view.failed,
                                  lambda message, a=attempt, v=view: QTimer.singleShot(0,
                                      lambda: self._retry_failed(a, v, message)))
            attempt.timer.start(self.timeout_ms)
            window.view_host.show_workspace(WORKSPACE_3D)
            view.expect_first_present()
        except Exception as exc:
            self._retry_failed(attempt, view, str(exc))
            return False
        return True

    @property
    def retry_pending(self):
        return self._retry is not None

    def _matches(self, attempt, view):
        return (self._retry is attempt and attempt.view is view
                and (view is None or shiboken6.isValid(view) and view is self.window.terrain_view))

    def _release_retry(self):
        attempt, self._retry = self._retry, None
        if attempt is not None:
            attempt.timer.stop()
            attempt.links.release()
            attempt.timer.deleteLater()

    def cancel_retry(self):
        if self._retry is not None:
            self._release_retry()
            self.window._terrain_failed("3D retry cancelled")

    def _retry_failed(self, attempt, view, message):
        if not self._matches(attempt, view):
            return
        self._release_retry()
        self.window._terrain_failed(message)  # cleanup, disconnect, failure page, deferred Legacy 2D recovery

    def _retry_presented(self, attempt, view, _moment):
        if not self._matches(attempt, view) or self.window._terrain_failure_timer.isActive():
            return
        reason = self.check_editing(view)
        if reason:
            self._retry_failed(attempt, view, reason)
            return
        self._release_retry()
        self.window.renderer_failure = ""
        self.window._update_actions()
        self.window.controllers.session_controller.report("info", "3D view restored")
