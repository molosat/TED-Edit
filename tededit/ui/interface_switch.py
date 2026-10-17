"""The live interface swap as a transaction with rollback (§2.4)."""

from dataclasses import dataclass
from time import perf_counter

import shiboken6
from PySide6.QtCore import QEvent, QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication

from .shells import shell_class
from .bindings import PendingInputError

INTERFACES = ("legacy", "modern")
DEFAULT_TIMEOUT_MS = 5000
BLOCKED_EVENTS = frozenset({
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
    QEvent.Type.MouseMove, QEvent.Type.Wheel, QEvent.Type.KeyPress, QEvent.Type.KeyRelease,
    QEvent.Type.Shortcut, QEvent.Type.ShortcutOverride, QEvent.Type.ContextMenu,
    QEvent.Type.TouchBegin, QEvent.Type.TabletPress})


class SwitchError(RuntimeError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


class InputBlocker(QObject):
    """Swallows user input to the main window while views move (§2.4 step 3)."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.active = False
        self.blocked = 0

    def start(self):
        if not self.active:
            QApplication.instance().installEventFilter(self)
            self.active = True

    def stop(self):
        if self.active:
            QApplication.instance().removeEventFilter(self)
            self.active = False

    def eventFilter(self, obj, event):
        if event.type() not in BLOCKED_EVENTS:
            return False
        owner = obj
        while owner is not None and owner is not self.window:
            owner = owner.parent()
        if owner is None:
            return False
        self.blocked += 1
        return True


@dataclass
class _Pending:
    destination: str
    shell: object
    source: object
    persist: bool
    workspace: object
    layout: object
    focus: object
    playback: dict
    workspace_before: int
    start: float
    minimum: object
    status_hidden: bool
    stage: str = "binding"
    source_unmounted: bool = False
    mounted: bool = False
    view: object = None
    shown: float = 0.0


class InterfaceSwitcher(QObject):
    finished = Signal(str, bool, str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.pending = None
        self.last_failure_stage = None
        self.timeout_ms = DEFAULT_TIMEOUT_MS
        self.faults = {}
        self.timings = []
        self.blocker = InputBlocker(window)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._timed_out)

    # Requests.
    def request(self, destination, *, persist=True, workspace=None):
        self.last_failure_stage = None
        window = self.window
        if destination not in INTERFACES:
            return self._refuse(str(destination), f"unknown interface {destination!r}")
        if self.pending is not None:
            return self._refuse(destination, "another switch is in progress")
        source = window.shell
        if source.name == destination:
            if workspace is not None:
                window.view_host.show_workspace(workspace)
            return True
        modal = QApplication.activeModalWidget()
        if modal is not None:
            return self._refuse(destination, f"close the {modal.windowTitle() or 'open'} dialog first")
        start = perf_counter()
        # 1. Construct the destination without disturbing the current shell.
        shell = None
        try:
            self._raise_fault("construction")
            shell = shell_class(destination)(window)
            shell.build()
        except Exception as exc:
            if shell is not None:
                shell.retire()
            return self._failed_early(destination, "construction", exc)
        # 2. Pending input, strokes, gestures, playback.
        invalid = source.validate_pending()
        if invalid is not None:
            widget, reason = invalid
            shell.retire()
            widget.setFocus()
            return self._refuse(destination, reason)
        try:
            source.commit_pending()
        except PendingInputError as exc:
            shell.retire()
            if shiboken6.isValid(exc.widget):
                exc.widget.setFocus()
            return self._refuse(destination, str(exc))
        window.controllers.end_stroke()           # one undo operation; stays undoable on rollback
        window.controllers.close_transients()     # previews; pending tracks stay in the controller
        for view in window.views():
            cancel = getattr(view, "cancel_gestures", None)
            if callable(cancel):
                cancel()
        pending = self.pending = _Pending(
            destination, shell, source, persist, workspace, source.save_layout(), QApplication.focusWidget(),
            dict(window.session.playback), window.view_host.current_workspace(), start,
            window.minimumSize(), window.statusBar().isHidden())
        # 3. Suspend input and rendering; bind; move the views; lay out.
        self.blocker.start()
        self._suspend()
        window.setUpdatesEnabled(False)
        try:
            self._raise_fault("binding")
            shell.bind()
            pending.stage = "layout"
            self._raise_fault("layout")
            pending.source_unmounted = True  # rollback also repairs partial unmounts
            source.unmount()
            window.view_host.unmount(source)
            pending.mounted = True  # either host or shell mounting may fail after side effects
            window.view_host.mount(shell, workspace)
            shell.mount()
            saved = window.settings.value(shell.LAYOUT_KEY)
            if saved is not None:
                shell.restore_layout(saved)  # an unreadable layout keeps the default
        except Exception as exc:
            window.setUpdatesEnabled(True)
            self._rollback(exc)
            return False
        pending.shown = perf_counter()   # before enabling paints or processing destination events
        window.setUpdatesEnabled(True)
        if not shell.wants_3d():
            self._commit()   # Legacy with 2D Map: ready once bound and laid out
            return True
        # Readiness of a visible 3D destination: its first successful present.
        pending.stage = "initialization"
        try:
            self._raise_fault("initialization")
            view = window.terrain_view
            if view is None or not hasattr(view, "expect_first_present"):
                raise SwitchError("initialization",
                                  getattr(window, "renderer_failure", "") or "The 3D view did not initialize")
            pending.view = view
            view.first_presented.connect(self._presented)
            view.failed.connect(self._view_failed)
            pending.stage = "rendering"
            view.expect_first_present()
            resume = getattr(view, "resume_rendering", None)
            if callable(resume):
                resume()
            self._timer.start(self.timeout_ms)
        except Exception as exc:
            self._rollback(exc)
            return False
        return True

    def abort(self, reason):
        if self.pending is not None:
            self._rollback(SwitchError(self.pending.stage, reason))

    # Outcomes.
    def _presented(self, moment):
        if self.pending is not None and self.sender() is self.pending.view:
            self._commit(moment)

    def _view_failed(self, message):
        if self.pending is not None and self.sender() is self.pending.view:
            self._rollback(SwitchError("rendering", message))

    def _timed_out(self):
        if self.pending is not None:
            self._rollback(SwitchError("timeout", f"The 3D view did not present within {self.timeout_ms} ms"))

    def _commit(self, presented=None):
        p, window = self.pending, self.window
        self._release_view(p)
        window.shell = p.shell
        p.source.retire()
        window.settings.setValue(p.source.LAYOUT_KEY, p.layout)
        window.settings.setValue(p.shell.LAYOUT_KEY, p.shell.save_layout())
        if p.persist:
            window.settings.setValue("interface", p.destination)
        window._sync_shell_panels()
        end = presented if presented is not None else perf_counter()
        ms = (end - p.start) * 1000  # preserve precision for the shared native timing gate
        self.timings.append({"destination": p.destination, "ms": ms, "three_d": p.view is not None,
                             "shown_to_present_ms": (end - p.shown) * 1000})
        self._finish(p)
        window.controllers.session_controller.report("info", f"{p.destination.title()} interface ({ms:.0f} ms)")
        self.finished.emit(p.destination, True, "")

    def _rollback(self, exc):
        p, window = self.pending, self.window
        stage = getattr(exc, "stage", p.stage)
        self.last_failure_stage = stage
        self._release_view(p)
        window.setUpdatesEnabled(False)
        cleanup_errors = []

        def restore(operation):
            try:
                operation()
            except Exception as cleanup_exc:
                cleanup_errors.append(str(cleanup_exc))

        try:
            if p.mounted:
                restore(p.shell.unmount)
                restore(lambda: window.view_host.unmount(p.shell))
            if p.source_unmounted:
                restore(lambda: window.view_host.mount(p.source, p.workspace_before))
                restore(p.source.mount)
                restore(lambda: p.source.restore_layout(p.layout))
            # These window properties also need restoration when mounting or
            # its cleanup raises between individual side effects.
            window.setMinimumSize(p.minimum)
            window.statusBar().setVisible(not p.status_hidden)
        finally:
            window.setUpdatesEnabled(True)
            p.shell.retire()
            window.shell = p.source
            window._sync_shell_panels()
            self._finish(p)
            message = f"Switching to {p.destination.title()} failed during {stage}: {exc}"
            if cleanup_errors:
                message += "; cleanup: " + "; ".join(cleanup_errors)
            window.controllers.session_controller.report("error", message)
            self.finished.emit(p.destination, False, message)

    # Helpers.
    def _raise_fault(self, stage):
        message = self.faults.pop(stage, None)
        if message is not None:
            raise SwitchError(stage, message)

    def _refuse(self, destination, reason):
        self.window.controllers.session_controller.report("warning", f"Interface switch refused: {reason}")
        self.finished.emit(destination, False, reason)
        return False

    def _failed_early(self, destination, stage, exc):
        self.last_failure_stage = stage
        message = f"Switching to {destination.title()} failed during {stage}: {exc}"
        self.window.controllers.session_controller.report("error", message)
        self.finished.emit(destination, False, message)
        return False

    def _suspend(self):
        view = self.window.terrain_view
        suspend = getattr(view, "suspend_rendering", None)
        if callable(suspend):
            suspend()

    def _resume(self):
        # Always clear the suspension: a hidden view restarts its frames on show.
        resume = getattr(self.window.terrain_view, "resume_rendering", None)
        if callable(resume):
            resume()

    def _release_view(self, p):
        self._timer.stop()
        view = p.view
        if view is not None and shiboken6.isValid(view):
            for signal, slot in ((view.first_presented, self._presented), (view.failed, self._view_failed)):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass

    def _finish(self, p):
        window = self.window
        for kind, frame in p.playback.items():
            if window.session.playback.get(kind) != frame:
                window.session.set_playback(kind, frame)
        self._resume()
        self.blocker.stop()
        focus = p.focus
        if focus is not None and shiboken6.isValid(focus) and focus.window() is window and focus.isVisible():
            focus.setFocus()
        self.pending = None
