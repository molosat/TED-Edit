"""The one-key test loop's running state and the Game Log panel (Phase 7 W7).

``TestLoop`` carries Test again (F5) past its synchronous part: it closes a
running game (``testgame.GameCloser``, asking its windows to close, then
terminating it after the timeout), waits for the exit and then
``RELAUNCH_DELAY_MS`` more (an immediate relaunch can fail), snapshots the
game's log folder, launches, and follows the game (``testgame.GameWatch``)
until it exits, when the log files that are new or changed since the launch
are listed. Every step is a ``timers.call_later`` callback on the GUI thread,
so nothing waits there; each state ends within its bound or on the game's
exit, and a callback from a superseded run does nothing.

One decision allows a launch: ``may_launch``, the launch gate, made
immediately before the launch. It steps every game this loop launched that
is still followed (a superseded run's included), refuses while one is
starting, in its launcher hand-over or running, or while any game runs under
the game folder, and refuses on any error while it checks. Nothing decided
earlier (``busy``, the running-game check, the Ask) lets a launch through.

``GameLogPanel`` shows the loop's state and the changed files with their
text, shared by the Legacy "Game Log" dock and the Modern right tab. While
hidden it only records that it is stale and catches up when shown.
"""

import subprocess
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QDockWidget, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit,
                               QPushButton, QSplitter, QVBoxLayout, QWidget)

from .. import testgame
from ..kernel import error_message
from .bindings import dock_context
from .timers import call_later

RETAIL_NOTE = ("The retail game writes only crash and collector logs (CrashLog.txt, PGCrashCollector.txt) "
               "to its log folder; a run without a crash may change nothing.")
NO_RUN = "No test run yet. Test again (F5) lists the log files the game writes during a run."
CLOSE_CHOICES = ("Ask", "Always", "Never")


class _Run:
    """One Test again run: the inputs it captured when it started and the
    handles it holds. Timer callbacks hold it weakly and do nothing once a
    newer run replaced it; ``cancel`` releases its handles without closing,
    terminating or launching anything."""

    def __init__(self, root, mod, windowed, notes):
        self.root, self.mod, self.windowed, self.notes = root, mod, windowed, tuple(notes)
        self.closers = ()
        self.watch = None

    def cancel_closing(self):
        for closer in self.closers:
            closer.cancel()

    def cancel(self):
        self.cancel_closing()
        if self.watch is not None:
            self.watch.cancel()


class TestLoop(QObject):
    """States: ``idle``, ``closing`` (a running game is being closed),
    ``waiting`` (it exited; the relaunch delay runs), ``running`` (launched
    and followed), ``exited`` (the game ended; its log changes are listed),
    ``left`` (a running game was left open, nothing launched) and ``failed``
    (with the reason). ``closing``, ``waiting`` and a launch whose game has
    not appeared after its launcher exited are busy: Test again is refused
    then, with the reason. A superseded run's launched game is still
    followed (wait-only handles, nothing reported) until it ends, so the
    launch gate can see it; the window's close stops every run."""

    __test__ = False                    # not a pytest class

    changed = Signal()          # anything the panel shows
    reported = Signal()         # a new state or message (the window's status bar)

    CLOSE_TICK_MS = 250
    RELAUNCH_DELAY_MS = 5000            # W7: the relaunch waits for the exit and then 5 s more
    POLL_MS = 2000                      # W7: the launched game is polled every 2 s
    close_timeout = testgame.CLOSE_TIMEOUT
    terminate_grace = testgame.TERMINATE_GRACE
    handover = testgame.HANDOVER_SECONDS

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state, self.message, self.notes = "idle", "", ()
        self.changes, self.snapshot, self.log_folder, self.pids = [], None, None, []
        self.log_error = ""
        self._run = None
        self._followed = []      # runs whose launched game is still followed, superseded ones included
        self.clock = time.monotonic

    def _live(self):
        """The followed runs: launched games not yet ended, and failed ones
        that may still own a running process (``GameWatch.unresolved``),
        kept until their launcher reports its exit or the window closes."""
        self._followed = [run for run in self._followed
                          if run.watch is not None and (not run.watch.done or run.watch.unresolved())]
        return list(self._followed)

    def _handing_over(self):
        return any(run.watch.phase == "handover" for run in self._live())

    @property
    def busy(self):
        return self.state in ("closing", "waiting") or self._handing_over()

    def busy_reason(self):
        if self._handing_over():
            what = "the launched game is still starting: its launcher exited and the game has not appeared yet"
        elif self.state == "closing":
            what = "closing the running game"
        else:
            what = "waiting to relaunch the game"
        return f"Test again is already running ({what})"

    # -- the sequence ---------------------------------------------------------

    def detect(self, root, *, opener=None):
        """The games a new run would close, as held handles the caller owns:
        every game process under ``root`` (``testgame.open_games``), and every
        launcher this loop started that still runs, which a listing may not
        show yet (a run left or superseded meanwhile included). Each one is
        opened and its path checked through its own handle (P7-K4). The
        followed runs are stepped first: a launcher exit seen here moves its
        run into the hand-over, which the launch gate then honours."""
        opener = testgame.GameProcess.open if opener is None else opener
        self.advance()
        held = testgame.open_games(root, opener=opener)
        try:
            for run in self._live():
                launcher = run.watch.launcher
                if launcher is None:
                    continue                # it exited: its run is in the hand-over, or done
                pid = getattr(launcher, "pid", None)
                if not isinstance(pid, int) or pid in {process.pid for process in held}:
                    continue
                process = opener(pid)
                if process is None:
                    continue
                if testgame.is_game_under(root, testgame.image_of(process)):
                    held.append(process)
                else:
                    process.release()
        except BaseException:
            for process in held:
                process.release()
            raise
        return held

    def start(self, root, mod, windowed, running, close, notes=()):
        """Carry on after the synchronous part with ``running``, the held
        game handles from ``detect`` (this takes them over): close them and
        launch (``close``), leave them running and launch nothing, or launch.
        A run already in progress is cancelled first, its handles released."""
        if self._run is not None:
            self._run.cancel_closing()      # its launched game, if any, is still followed
        run = self._run = _Run(root, mod, windowed, notes)
        self.notes = run.notes
        if running and not close:
            pids = ", ".join(str(process.pid) for process in running)
            for process in running:
                process.release()
            return self._set("left", f"The running game (process {pids}) was left open, so nothing was launched")
        if not running:
            return self._launch(run)
        run.closers = tuple(testgame.GameCloser(process, root, self.close_timeout, clock=self.clock,
                                                grace=self.terminate_grace) for process in running)
        self.pids = [process.pid for process in running]
        self._close_step(run)

    def _close_step(self, run):
        if run is not self._run:
            return
        for closer in run.closers:
            closer.step()             # never raises: an error ends that close as failed
        if not all(closer.done for closer in run.closers):
            if self.state != "closing":
                self._set("closing", "Closing the running game (it is terminated after "
                                     f"{self.close_timeout:g} s if it does not close)")
            call_later(self.CLOSE_TICK_MS, self, self._close_step, run)
            return
        failed = [closer.message for closer in run.closers if closer.state in ("refused", "failed")]
        if failed:
            return self._set("failed", "; ".join(failed) + "; nothing was launched")
        closed = {closer.pid for closer in run.closers if closer.acted and closer.state in ("closed", "terminated")}
        for followed in self._live():
            if followed.watch.launcher_pid in closed:
                followed.watch.launcher_was_closed()    # closed on purpose: no hand-over follows
        how = "terminated" if any(closer.state == "terminated" for closer in run.closers) else "closed"
        self._set("waiting", f"The running game {how}; launching in {self.RELAUNCH_DELAY_MS / 1000:g} s")
        call_later(self.RELAUNCH_DELAY_MS, self, self._launch, run)

    def may_launch(self, root, *, opener=None):
        """The launch gate: "" when the game may be launched now, else the
        reason. Every followed run is stepped here, synchronously. A run
        still starting, in its launcher hand-over (at most ``handover``
        seconds after its launcher exited by itself) or playing refuses; so
        does any game under ``root`` in a fresh, strict listing, and a failed
        run that may still own a process. Any error while it checks refuses
        too, a game-named process it cannot open or read included: a failure
        never reads as no game."""
        for run in self._live():
            watch, failures = run.watch, run.watch.failures
            try:
                if run is self._run:
                    self._advance(run)
                else:
                    watch.step()
            except Exception as exc:
                return f"following the game launched earlier failed ({error_message(exc)})"
            if watch.state == "failed" or watch.failures > failures:
                return f"the previous launch could not be tracked ({watch.error or watch.message})"
            if watch.done:
                continue
            if watch.phase == "handover":
                return ("the game launched earlier is still starting: its launcher exited and the game "
                        "has not appeared yet")
            if watch.phase == "starting":
                return "the game launched earlier is still starting: its launcher runs"
            return f"the game launched earlier is still running (process {', '.join(map(str, watch.pids))})"
        try:
            held = testgame.open_games(root, opener=testgame.GameProcess.watch if opener is None else opener,
                                       strict=True)     # a game process it cannot classify refuses
        except Exception as exc:
            return f"the running processes could not be read ({error_message(exc)})"
        if held:
            pids = ", ".join(str(process.pid) for process in held)
            for process in held:
                process.release()
            return f"a game is running under the game folder (process {pids})"
        return ""

    def _launch(self, run):
        if run is not self._run:
            return
        # The snapshot is taken into locals first and published only once the
        # launch is made, so the gate is the very last step before it and a
        # refused launch leaves the Game Log as it was.
        folder = testgame.log_dir(run.root)
        try:
            snapshot, log_error = testgame.log_snapshot(folder), ""
        except OSError as exc:
            snapshot = None
            log_error = (f"The log folder {folder} could not be read ({exc}); "
                         f"the Game Log cannot list this run's changes")
        try:
            executable = testgame.game_executable(run.root)
        except Exception as exc:
            return self._set("failed", f"The game did not launch: {error_message(exc)}")
        refused = self.may_launch(run.root)      # the one decision: nothing earlier lets a launch through
        if refused:
            return self._set("failed", f"Test again did not launch: {refused}; nothing was launched")
        try:
            process = testgame.launch(run.root, run.mod, run.windowed, popen=subprocess.Popen)
        except Exception as exc:
            return self._set("failed", f"The game did not launch: {error_message(exc)}")
        name = executable.name
        self.log_folder, self.snapshot, self.log_error, self.changes = folder, snapshot, log_error, []
        run.watch = testgame.GameWatch(run.root, process, clock=self.clock, handover=self.handover,
                                       executable=executable)
        self._followed.append(run)
        self.pids = [process.pid] if isinstance(getattr(process, "pid", None), int) else []
        message = f"Launched {name}; the Game Log lists the log files it changes when it exits"
        self._set("running", message + (f". {self.log_error}" if self.log_error else ""))
        call_later(self.POLL_MS, self, self._poll, run)

    def _poll(self, run):
        if not any(run is followed for followed in self._followed):
            return                        # stopped, or its end was seen
        if run is self._run:
            following = self._advance(run)
        else:
            run.watch.step()              # superseded: followed until it ends, never reported
            following = not run.watch.done
        if following:
            call_later(self.POLL_MS, self, self._poll, run)
        else:
            self._live()

    def advance(self):
        """Step every followed game now. Test again calls this before it
        decides ``busy``, so a launcher that exited since the last poll is
        already in the hand-over (and F5 is refused) rather than taken for a
        game that ended. The scheduled polls carry on as before."""
        for run in self._live():
            if run is self._run:
                self._advance(run)
            else:
                run.watch.step()
        self._live()

    def _advance(self, run):
        """One step of ``run``'s watch; True while the game is followed."""
        watch = run.watch
        if self.state != "running" or watch is None:
            return False                  # not launched yet, or its end was already reported
        try:
            state = watch.step()
        except Exception as exc:          # step reports its own errors; this is the backstop
            watch.cancel()
            self._set("failed", f"Following the game failed: {exc}")
            return False
        if state == "running":
            if watch.pids and watch.pids != self.pids:
                self.pids = watch.pids
                self.changed.emit()
            return True
        self._report_end(watch)
        return False

    def _report_end(self, watch):
        state = watch.state
        if state != "exited":
            return self._set("failed", f"{watch.message}; the game is no longer followed")
        self._read_changes()
        if self.log_error:
            return self._set("exited", f"{watch.message}; {self.log_error}")
        count = len(self.changes)
        files = f"{count} log file{'s' if count != 1 else ''} changed" if count else "no log file changed"
        self._set("exited", f"{watch.message}: {files} (Game Log)")

    def _read_changes(self):
        if self.snapshot is None:
            return
        try:
            self.changes, self.log_error = testgame.log_changes(self.snapshot, self.log_folder), ""
        except OSError as exc:
            self.log_error = f"The log folder {self.log_folder} could not be read: {exc}"

    def _set(self, state, message):
        self.state, self.message = state, message
        if state not in ("running", "closing"):
            self.pids = []
        self.changed.emit()
        self.reported.emit()

    # -- outside the sequence -------------------------------------------------

    def refresh(self):
        """List the log files changed since the launch, now (the panel's
        Refresh, and window activation after a run). False without a
        launch snapshot; a folder that cannot be read sets ``log_error``."""
        if self.snapshot is None:
            return False
        before = (list(self.changes), self.log_error)
        self._read_changes()
        if (self.changes, self.log_error) != before:
            self.changed.emit()
        return True

    def recheck(self):
        """Window activation: the log folder may have changed outside the
        editor (no file watcher). Running games are followed by the poll."""
        if self.state in ("exited", "left", "failed", "idle"):
            self.refresh()

    def map_replaced(self):
        """The map was replaced: a run still closing a game or waiting to
        relaunch is cancelled (its handles released, nothing closed,
        terminated or launched). A launched game is still followed: that only
        reads, and its log changes are listed when it exits."""
        run = self._run
        if run is not None and self.state in ("closing", "waiting"):
            run.cancel()
            self._run = None
            self._set("idle", "Test again stopped: the map was replaced before the game was relaunched; "
                              "the running game was left as it was")

    def stop(self):
        """Stop (the window closes): the run and every followed run are
        cancelled and their handles released; nothing is closed, terminated
        or launched after this."""
        run, self._run = self._run, None
        followed, self._followed = self._followed, []
        if run is not None:
            run.cancel()
        for other in followed:
            other.cancel()
        if self.state in ("closing", "waiting", "running"):
            self._set("idle", "Test again stopped")


class GameLogPanel(QWidget):
    def __init__(self, window, binder, parent=None):
        super().__init__(parent)
        self.setObjectName("gameLogPanel")
        self.window = window
        self.loop = window.test_loop
        self.scope = binder.scope(self)
        self.rebuilds = 0
        self.shown_changes = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh", self)
        self.refresh_button.setObjectName("gameLogRefresh")
        self.refresh_button.setToolTip("List the log files changed since Test again launched the game")
        self.refresh_button.clicked.connect(self._refresh)
        row.addWidget(self.refresh_button)
        row.addStretch(1)
        layout.addLayout(row)
        self.status = QLabel(self)
        self.status.setObjectName("gameLogStatus")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.note = QLabel(RETAIL_NOTE, self)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        split = QSplitter(Qt.Orientation.Vertical, self)
        self.files = QListWidget(split)
        self.files.setObjectName("gameLogFiles")
        self.files.currentItemChanged.connect(self._show_text)
        self.text = QPlainTextEdit(split)
        self.text.setObjectName("gameLogText")
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        split.addWidget(self.files)
        split.addWidget(self.text)
        layout.addWidget(split, 1)
        self._stale = True
        self.scope._links.connect(self.loop.changed, self.loop_changed)

    def loop_changed(self):
        self._stale = True
        if self.isVisible():
            self.show_state()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.show_state()

    def _refresh(self):
        if not self.loop.refresh():
            self.status.setText(self.loop.log_error or NO_RUN)
            return
        self.shown_changes = None          # Refresh re-reads the shown file's text too
        self.show_state()

    def show_state(self):
        self._stale = False
        loop = self.loop
        lines = [loop.message or NO_RUN]
        if loop.log_folder is not None:
            lines.append(f"Log folder: {loop.log_folder}")
        if loop.log_error and loop.log_error not in loop.message:
            lines.append(loop.log_error)
        self.status.setText("\n".join(lines))
        changes = list(loop.changes)
        if changes == self.shown_changes:
            return
        self.shown_changes = changes
        self.rebuilds += 1
        current = self.files.currentItem()
        keep = None if current is None else current.text()
        blocked = self.files.blockSignals(True)
        self.files.clear()
        for path in changes:
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self.files.addItem(item)
        self.files.blockSignals(blocked)
        names = [path.name for path in changes]
        if keep in names:
            self.files.setCurrentRow(names.index(keep))
        else:
            self.text.clear()

    def _show_text(self, item, _previous=None):
        if item is None:
            self.text.clear()
            return
        self.text.setPlainText(testgame.read_log(item.data(Qt.ItemDataRole.UserRole)))

    def release(self):
        self.scope.release()


class GameLogDock(QDockWidget):
    """The Legacy dock around the shared panel."""

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Game Log", parent)
        self.setObjectName("gameLogDock")
        _controllers, binder = dock_context(parent, controllers, binder)
        self.panel = GameLogPanel(parent, binder, self)
        self.setWidget(self.panel)

    def release(self):
        panel = getattr(self, "panel", None)
        if panel is not None:
            panel.release()
