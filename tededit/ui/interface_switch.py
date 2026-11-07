"""The live interface swap as a transaction with rollback (§2.4)."""

from dataclasses import dataclass
import logging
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


class _TransactionEnded(Exception):
    """Unwind forward work after a callback has completed/aborted its owner."""


class _Refused(Exception):
    pass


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


class _RefreshScope:
    """Own one opening at a time, never a snapshot of someone else's scopes."""

    def __init__(self, window):
        self.window = window
        self.token = None
        self.transaction = None
        self.stage = "construction"

    def begin(self):
        if self.token is None:
            self.token = object()  # retain ownership even if begin mutates then raises
            self.window._begin_shell_refresh(self.token)

    def end(self):
        if self.token is None:
            return
        token, self.token = self.token, None  # callbacks may re-enter and open a new token
        errors = []
        try:
            self.window._end_shell_refresh(token)
        except Exception as exc:
            errors.append(str(exc))
        # An injected/partial end may fail before consuming the token. The
        # counted helper is idempotent, including after a callback raises.
        try:
            self.window._release_shell_refresh(token)
        except Exception as exc:
            errors.append(str(exc))
        if errors:
            raise RuntimeError("; ".join(errors))

    def close(self, errors):
        """Best-effort finalization, even if end itself was replaced or failed."""
        try:
            self.end()
        except Exception as exc:
            errors.append(str(exc))
        token, self.token = self.token, None
        if token is not None:
            try:
                self.window._release_shell_refresh(token)
            except Exception as exc:
                errors.append(str(exc))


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
    workspace_before: str      # view_host.WORKSPACE_3D or WORKSPACE_2D
    start: float
    minimum: object
    status_hidden: bool
    refresh: _RefreshScope
    stage: str = "binding"
    source_unmounted: bool = False
    mounted: bool = False
    view: object = None
    shown: float = 0.0
    settings_before: object = None
    view_released: bool = False
    state: str = "active"
    committed: bool = False  # the outcome once state leaves "active"
    clocks: dict = None      # kind -> playback clock state before the swap (§2.4); resumed on finish
    outcome: object = None
    cleanup_errors: object = None
    presented_slot: object = None
    failed_slot: object = None


class InterfaceSwitcher(QObject):
    finished = Signal(str, bool, str)
    # A transaction begins (destination). The mounted Legacy shell stops its
    # per-event widget watch until finished; MainWindow does not listen.
    started = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.pending = None
        self.is_cursor_rasterisation_blocked = False
        self.last_failure_stage = None
        self.timeout_ms = DEFAULT_TIMEOUT_MS
        self.faults = {}
        self.timings = []
        self.parked = {}
        self.blocker = InputBlocker(window)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._timed_out)

    # Requests.
    def request(self, destination, *, persist=True, workspace=None):
        # A refusal belongs to the caller, never to the active transaction.
        if self.pending is not None:
            return self._refuse(destination, "another switch is in progress")
        # Workers yield at game-data I/O boundaries; they must not contend for
        # the interpreter while native chrome is waiting for its first frame.
        self.window._background_ready.clear()
        self.last_failure_stage = None
        refresh = _RefreshScope(self.window)
        failure, refusal, result = None, None, False
        try:
            result = self._request(destination, persist=persist, workspace=workspace, refresh=refresh)
        except _TransactionEnded:
            # A renderer may present synchronously and commit inside a step.
            result = bool(refresh.transaction is not None and refresh.transaction.committed)
        except _Refused as exc:
            refusal = str(exc)
        except Exception as exc:
            failure = exc
        finally:
            cleanup_errors = []
            refresh.close(cleanup_errors)
            if self.pending is None:
                self.window._background_ready.set()
        p = refresh.transaction
        if failure is not None:
            if self._active(p):
                self._rollback(failure, p, cleanup_errors)
            else:
                self._failed_early(str(destination), getattr(failure, "stage", refresh.stage),
                                   failure, cleanup_errors)
            return False
        if cleanup_errors:
            exc = SwitchError("refresh", "; ".join(cleanup_errors))
            if self._active(p):
                self._rollback(exc, p)
            else:
                self._failed_early(str(destination), "refresh", exc)
            return False
        if refusal is not None:
            return self._refuse(str(destination), refusal)
        return result

    def release_parked(self):
        shells, self.parked = self.parked, {}
        for shell in shells.values():
            shell.retire()

    def _park(self, shell):
        previous = self.parked.pop(shell.name, None)
        if previous is not None and previous is not shell:
            previous.retire()
        shell.park()
        self.parked[shell.name] = shell

    def _request(self, destination, *, persist=True, workspace=None, refresh):
        window = self.window
        if destination not in INTERFACES:
            raise _Refused(f"unknown interface {destination!r}")
        source = window.shell
        if source.name == destination:
            if workspace is not None:
                window.view_host.show_workspace(workspace)
            return True
        modal = QApplication.activeModalWidget()
        if modal is not None:
            raise _Refused(f"close the {modal.windowTitle() or 'open'} dialog first")
        self.is_cursor_rasterisation_blocked = True
        start = perf_counter()
        self.started.emit(destination)
        refresh.begin()
        # 1. Construct the destination without disturbing the current shell.
        shell = None
        try:
            self._raise_fault("construction")
            shell = self.parked.pop(destination, None)
            if shell is not None and not shell.reusable():
                shell.retire()
                shell = None
            if shell is None:
                shell = shell_class(destination)(window)
                shell.binder.deferred = True
                shell.build()
            else:
                shell.binder.deferred = True
        except Exception as exc:
            cleanup_errors = []
            if shell is not None:
                self._restore(shell.retire, cleanup_errors)
            message = str(exc)
            if cleanup_errors:
                message += "; cleanup: " + "; ".join(cleanup_errors)
            raise SwitchError("construction", message) from exc
        # 2. Pending input, strokes, gestures, playback.
        invalid = source.validate_pending()
        if invalid is not None:
            widget, reason = invalid
            if shell._parked:
                self._park(shell)
            else:
                shell.retire()
            source.focus_pending(widget)
            raise _Refused(reason)
        try:
            source.commit_pending()
        except PendingInputError as exc:
            if shell._parked:
                self._park(shell)
            else:
                shell.retire()
            if shiboken6.isValid(exc.widget):
                source.focus_pending(exc.widget)
            raise _Refused(str(exc))
        window.controllers.end_stroke()           # one undo operation; stays undoable on rollback
        window.controllers.close_transients()     # previews; pending tracks stay in the controller
        for view in window.views():
            cancel = getattr(view, "cancel_gestures", None)
            if callable(cancel):
                cancel()
        # Playback clocks pause for the transaction (§2.4); _finish resumes the
        # ones that were playing, on success and on rollback (Decision 7).
        clocks = {controller.kind: controller.clock.state for controller in self._sequence_controllers()}
        for controller in self._sequence_controllers():
            controller.clock.pause()
            cancel_capture = getattr(controller, "cancel_capture", None)
            if callable(cancel_capture):
                cancel_capture()   # the swap suspends the view the run renders through (Decision 8)
        pending = self.pending = _Pending(
            destination, shell, source, persist, workspace, source.save_layout(), QApplication.focusWidget(),
            dict(window.session.playback), window.view_host.current_workspace(), start,
            window.minimumSize(), window.statusBar().isHidden(), refresh)
        pending.clocks = clocks
        refresh.transaction = pending
        # 3. Suspend input and rendering; bind; move the views; lay out.
        try:
            self._step(pending, self.blocker.start)
            self._step(pending, self._suspend)
            self._step(pending, window.setUpdatesEnabled, False)
            self._step(pending, window.view_host.suspend_layout)
            layout = window.layout()
            self._step(pending, layout.setEnabled, False)  # QWidget.show() may activate layout even with paints disabled.
            self._raise_fault("binding")
            self._step(pending, shell.bind)
            pending.stage = "layout"
            self._raise_fault("layout")
            pending.source_unmounted = True  # rollback also repairs partial unmounts
            self._step(pending, source.unmount)
            self._step(pending, window.view_host.unmount, source)
            self._step(pending, source.park)
            pending.mounted = True  # either host or shell mounting may fail after side effects
            self._step(pending, window.view_host.mount, shell, workspace)
            self._step(pending, shell.mount)
            saved = window.settings.value(shell.LAYOUT_KEY)
            window.shell = shell
            self._step(pending, window._sync_shell_panels)
            self._step(pending, refresh.end)
            self._step(pending, layout.setEnabled, True)
            self._step(pending, layout.activate)  # one final geometry before enabling paints and arming presentation
            self._step(pending, QApplication.sendPostedEvents, None, QEvent.Type.LayoutRequest)
            # Qt may redistribute retained dock sizes when chrome is removed.
            # Restore only after that activation, before persisting or painting.
            if saved is not None:
                self._step(pending, shell.restore_layout, saved)  # an unreadable layout keeps the default
            self._step(pending, shell.layout_ready)
            self._step(pending, window.view_host.resume_layout)
            pending.shown = perf_counter()   # before enabling paints or processing destination events
            self._step(pending, window.setUpdatesEnabled, True)
            if not self._step(pending, shell.wants_3d):
                return self._commit(p=pending)   # Legacy with 2D Map: ready once bound and laid out
            # Readiness of a visible 3D destination: its first successful present.
            pending.stage = "initialization"
            self._raise_fault("initialization")
            view = window.terrain_view
            if view is None or not hasattr(view, "expect_first_present"):
                raise SwitchError("initialization",
                                  getattr(window, "renderer_failure", "") or "The 3D view did not initialize")
            pending.view = view
            pending.presented_slot = lambda moment, p=pending: self._presented(moment, p)
            pending.failed_slot = lambda message, p=pending: self._view_failed(message, p)
            self._step(pending, view.first_presented.connect, pending.presented_slot)
            self._step(pending, view.failed.connect, pending.failed_slot)
            pending.stage = "rendering"
            self._step(pending, view.expect_first_present)
            resume = getattr(view, "resume_rendering", None)
            if callable(resume):
                self._step(pending, resume)
            if self.pending is pending:  # a renderer may present synchronously on resume
                self._timer.start(self.timeout_ms)
        except _TransactionEnded:
            return pending.committed  # a synchronous present may already have committed
        except Exception as exc:
            if self._active(pending):
                self._rollback(exc, pending)
            else:
                self._failed_early(destination, pending.stage, exc)
            return False
        return True

    def abort(self, reason):
        if self.pending is not None:
            self._rollback(SwitchError(self.pending.stage, reason))

    # Outcomes.
    def _presented(self, moment, p):
        if self._active(p) and p.view is self.window.terrain_view:
            self._commit(moment, p=p)

    def _view_failed(self, message, p):
        if self._active(p):
            self._rollback(SwitchError("rendering", message), p)

    def _timed_out(self):
        if self.pending is not None:
            self._rollback(SwitchError("timeout", f"The 3D view did not present within {self.timeout_ms} ms"))

    def _commit(self, presented=None, *, p=None):
        p, window = self.pending if p is None else p, self.window
        if not self._active(p):
            return False
        if p.view is not None:
            reason = window.renderer_recovery.check_editing(p.view)
            if reason:
                self._rollback(SwitchError("rendering", reason), p)
                return False
        p.stage = "commit"
        try:
            window.shell = p.shell
            self._step(p, self._park, p.source)
            values = [(p.source.LAYOUT_KEY, p.layout),
                      (p.shell.LAYOUT_KEY, self._step(p, p.shell.save_layout))]
            if p.persist:
                values.append(("interface", p.destination))
            self._step(p, self._release_view, p)
            # Persist only after the fallible shell/view work. A settings write
            # may itself mutate then raise, so retain key presence as well.
            p.settings_before = [(key, window.settings.contains(key), window.settings.value(key))
                                 for key, _ in values]
            for key, value in values:
                self._step(p, window.settings.setValue, key, value)
        except _TransactionEnded:
            return False
        except Exception as exc:
            if self._active(p):
                self._rollback(exc, p)
            else:
                self._failed_early(p.destination, p.stage, exc)
            return False
        end = presented if presented is not None else perf_counter()
        ms = (end - p.start) * 1000  # preserve precision for the shared native timing gate
        self.timings.append({"destination": p.destination, "ms": ms, "three_d": p.view is not None,
                             "shown_to_present_ms": (end - p.shown) * 1000})
        cleanup_errors = []
        p.committed = True
        p.state = "finishing"
        self._finish(p, cleanup_errors)
        message = f"{p.destination.title()} interface ({ms:.0f} ms)"
        if cleanup_errors:
            message += "; cleanup: " + "; ".join(cleanup_errors)
        # Modern's status strip hides swap timing (it reads as debug output);
        # Legacy's classic status bar keeps showing it.
        if p.destination == "modern" and not cleanup_errors:
            logging.getLogger(__name__).info(message)
        else:
            window.controllers.session_controller.report("error" if cleanup_errors else "info", message)
        self.last_failure_stage = None
        self.is_cursor_rasterisation_blocked = False
        self.finished.emit(p.destination, True, message if cleanup_errors else "")
        return True

    def _rollback(self, exc, p=None, cleanup_errors=None):
        p, window = self.pending if p is None else p, self.window
        if not self._active(p):
            return False
        p.state = "rollback"  # recursive abort/commit cannot start another outcome
        stage = getattr(exc, "stage", p.stage)
        p.outcome = stage
        cleanup_errors = [] if cleanup_errors is None else cleanup_errors
        p.cleanup_errors = cleanup_errors

        def restore(operation):
            if self.pending is p and p.state == "rollback":
                self._restore(operation, cleanup_errors)

        restore(lambda: self._release_view(p))
        restore(self._suspend)
        restore(window.view_host.suspend_layout)
        restore(p.refresh.begin)
        restore(lambda: window.setUpdatesEnabled(False))
        try:
            if p.mounted:
                restore(p.shell.unmount)
                restore(lambda: window.view_host.unmount(p.shell))
            if p.source_unmounted:
                restore(p.source.resume)
                restore(lambda: window.view_host.mount(p.source, p.workspace_before))
                restore(p.source.mount)
                restore(lambda: window.layout().setEnabled(True))
                restore(window.layout().activate)
                restore(lambda: p.source.restore_layout(p.layout))
                restore(p.source.layout_ready)
            # These window properties also need restoration when mounting or
            # its cleanup raises between individual side effects.
            restore(lambda: window.setMinimumSize(p.minimum))
            restore(lambda: window.statusBar().setVisible(not p.status_hidden))
        finally:
            restore(p.shell.retire)
            restore(p.source.reclaim_chrome)
            if self.parked.get(p.source.name) is p.source:
                self.parked.pop(p.source.name)
            window.shell = p.source
            restore(window._sync_refresh_deferral)
            restore(window._sync_shell_panels)
            restore(lambda: p.refresh.close(cleanup_errors))
            restore(lambda: window.layout().setEnabled(True))
            restore(window.layout().activate)
            restore(window.view_host.resume_layout)
            restore(lambda: window.setUpdatesEnabled(True))
            for key, existed, value in p.settings_before or ():
                if existed:
                    restore(lambda k=key, v=value: window.settings.setValue(k, v))
                else:
                    restore(lambda k=key: window.settings.remove(k))
            self._finish(p, cleanup_errors)
            message = f"Switching to {p.destination.title()} failed during {stage}: {exc}"
            if cleanup_errors:
                message += "; cleanup: " + "; ".join(cleanup_errors)
            window.controllers.session_controller.report("error", message)
            self.last_failure_stage = stage
            self.is_cursor_rasterisation_blocked = False
            self.finished.emit(p.destination, False, message)

    # Helpers.
    def _active(self, p):
        return p is not None and self.pending is p and p.state == "active"

    def _step(self, p, operation, *args):
        if not self._active(p):
            raise _TransactionEnded()
        result = operation(*args)
        if not self._active(p):
            raise _TransactionEnded()
        return result

    def _raise_fault(self, stage):
        message = self.faults.pop(stage, None)
        if message is not None:
            raise SwitchError(stage, message)

    def _refuse(self, destination, reason):
        self.window.controllers.session_controller.report("warning", f"Interface switch refused: {reason}")
        if self.pending is None:
            self.is_cursor_rasterisation_blocked = False
        self.finished.emit(destination, False, reason)
        return False

    def _failed_early(self, destination, stage, exc, cleanup_errors=()):
        message = f"Switching to {destination.title()} failed during {stage}: {exc}"
        if cleanup_errors:
            message += "; cleanup: " + "; ".join(cleanup_errors)
        self.window.controllers.session_controller.report("error", message)
        self.last_failure_stage = stage
        self.is_cursor_rasterisation_blocked = False
        self.finished.emit(destination, False, message)
        return False

    def _suspend(self):
        view = self.window.terrain_view
        suspend = getattr(view, "suspend_rendering", None)
        if callable(suspend):
            suspend()

    def _resume(self):
        # Always clear the suspension: a hidden view restarts its frames on show.
        view = self.window.terrain_view
        resume = getattr(view, "resume_rendering", None)
        if callable(resume) and getattr(view, "rendering_suspended", True):
            resume()

    def _release_view(self, p):
        self._timer.stop()
        if p.view_released:
            return
        view = p.view
        if view is not None and shiboken6.isValid(view):
            for signal, slot in ((view.first_presented, p.presented_slot), (view.failed, p.failed_slot)):
                if slot is None:
                    continue
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        p.view_released = True

    @staticmethod
    def _restore(operation, cleanup_errors):
        try:
            operation()
        except Exception as exc:
            cleanup_errors.append(str(exc))

    def _sequence_controllers(self):
        hub = self.window.controllers
        return tuple(controller for controller in (getattr(hub, "cinematics", None), getattr(hub, "events", None))
                     if controller is not None and hasattr(controller, "clock"))

    def _finish(self, p, cleanup_errors):
        if self.pending is not p or p.state == "ended":
            return
        window = self.window

        def restore(operation):
            if self.pending is p and p.state != "ended":
                self._restore(operation, cleanup_errors)

        def playback(kind, frame):
            if window.session.playback.get(kind) != frame:
                window.session.set_playback(kind, frame)

        def focus():
            widget = p.focus
            if widget is not None and shiboken6.isValid(widget) and widget.window() is window and widget.isVisible():
                widget.setFocus()

        for kind, frame in p.playback.items():
            restore(lambda k=kind, f=frame: playback(k, f))

        def resume_clocks():
            for controller in self._sequence_controllers():
                if (p.clocks or {}).get(controller.kind) == "playing":
                    controller.clock.play()   # from paused: resumes at the restored frame
        restore(resume_clocks)
        restore(self._resume)
        restore(self.blocker.stop)
        restore(focus)
        if self.pending is p:
            p.state = "ended"
            self.pending = None
            window._background_ready.set()
