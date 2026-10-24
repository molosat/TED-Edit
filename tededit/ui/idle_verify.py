"""The idle verifier: a map's deferred whole-file checks (verify.PreviewCheck)
run off the GUI thread while the user is idle (real-time editing RT3).

Scheduling:
- It waits for the window's settle (``collector.SETTLE_MS`` after the last
  document change), then for ``IDLE_MS`` more with no pointer, wheel or key
  input anywhere in the application (``activity.InputWatch``, installed only
  during the wait), and never starts inside a gesture or with a modal
  dialog or popup open (the window's ``_sweep_blocked``, the rule the
  collector's idle sweep follows). Input or a gesture restarts the wait.
- It then runs ``check.ensure`` for the pair the document shows on the
  shared task pool. ``verify_full`` is pure Python for about 140 ms on a
  5 MB map and shares the GIL with the GUI thread, so work that starts
  meanwhile is slowed, not blocked, but more than CPU sharing alone would
  suggest: every call Qt makes into Python (an event filter, an overridden
  virtual, a slot, a wrapper's destruction) must take the GIL again, and
  each one can wait up to the interpreter's switch interval (5 ms) for the
  worker to drop it. On the real map (2026-10-24), input during a check
  took: hover 23 -> 120 ms, a field edit 118 -> 236 ms, a 77-object move
  170 -> 274 ms. An idle GUI keeps beating (2 ms heartbeat, max gap
  15-26 ms). A burst of hundreds of such calls, such as a rebuilt panel's
  deferred deletion, waits for the whole check; the event loop runs those
  right after the edit or save, well before IDLE_MS passes. Neither a
  sub-millisecond switch interval (edits during the check 2.3x slower:
  the GIL changes hands at every bytecode-boundary check) nor
  ``time.sleep(0)`` in the kernel (slower throughout) fixes it; a kernel
  yield hook that lets the check wait while the GUI thread processes
  events does (input as fast as with no check, in a prototype).
- An edit while it runs does not cancel it: the outcome belongs to the pair
  it checked (undo can return to it). The newer pair is checked at the next
  idle; only the pair shown matters, since each check covers its whole file.
- One run at a time. A save, autosave or quit that needs the outcome sooner
  runs the same check synchronously (the check's lock makes the two share
  one run).
"""
import shiboken6
from PySide6.QtCore import QObject, QThreadPool, QTimer, Signal

from .activity import InputWatch
from .background import Task


# The persistent indicator of a failed map (Legacy: the status bar; Modern:
# the context bar, since Modern hides the status bar). Clicking offers the
# replay from the last verified state.
VERIFICATION_INDICATOR = "Unverified: replay edits"
VERIFICATION_TOOLTIP = ("The edited map failed the kernel's whole-file check; saving is blocked "
                        "until the edits are replayed from the last verified state. Click to replay.")


class IdleVerifier(QObject):
    """Owned by the window (its parent), which provides ``document`` and
    ``_sweep_blocked()``."""

    finished = Signal()      # a check ran on the worker; its state is final
    IDLE_MS = 500

    def __init__(self, window):
        super().__init__(window)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._idle)
        self._watch = InputWatch(self)
        self._task = self._task_check = None
        self._serial = 0
        self.runs = 0        # checks run to completion on the worker

    @property
    def waiting(self):
        return self._timer.isActive()

    @property
    def running(self):
        return self._task is not None

    def _pending(self):
        document = getattr(self.parent(), "document", None)
        check = getattr(document, "verification_check", None)
        return check if check is not None and check.pending else None

    def settled(self):
        """The window settled after a change: wait for idle if a check is owed."""
        if self._task is None and self._pending() is not None:
            self._arm()

    def _arm(self):
        self._watch.watch()
        self._timer.start(self.IDLE_MS)

    def stop_wait(self):
        """A change or a gesture: the wait starts again after the next settle."""
        self._timer.stop()
        self._watch.stop()

    def _idle(self):
        check = self._pending()
        if check is None or self._task is not None:
            self._watch.stop()
            return
        if self._watch.seen or self.parent()._sweep_blocked():
            self._arm()
            return
        self._watch.stop()
        self._serial += 1
        task = Task(("verify", self._serial), check.ensure)
        task.signals.finished.connect(self._finished)
        self._task, self._task_check = task, check
        QThreadPool.globalInstance().start(task)

    def _finished(self, key, result):
        task = self._task
        if task is None or task.key != key:
            return
        check, self._task, self._task_check = self._task_check, None, None
        if isinstance(result, Exception):
            # ensure fails a check rather than raise; anything that escapes
            # it still fails closed, shown like any failure, never re-armed.
            check.fail(f"the check could not run: {result}")
        self.runs += 1
        self.finished.emit()
        if self._pending() is not None:
            self._arm()      # edited meanwhile: the shown pair still owes its check

    def detach(self):
        """The window is closing: stop waiting and drop a running check's result."""
        self.stop_wait()
        task, self._task, self._task_check = self._task, None, None
        if task is None:
            return
        if shiboken6.isValid(task):
            try:
                QThreadPool.globalInstance().tryTake(task)
            except RuntimeError:
                pass
        try:
            task.signals.finished.disconnect()
        except (RuntimeError, TypeError):
            pass
