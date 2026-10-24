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
  ``time.sleep(0)`` in the kernel (slower throughout) fixes it.
- So the run yields (RT4): it passes the kernel a checkpoint (``GuiYield``),
  called about every 0.3 ms of the check, that waits with the GIL released
  while the GUI thread is processing events (between the event
  dispatcher's ``awake`` and ``aboutToBlock``), at most ``WAIT_S`` at a
  time and then runs ``SLICE_S`` before it waits again, so a GUI thread
  that never blocks (a ``processEvents()`` loop) still lets it finish. A
  synchronous check (save, autosave, quit) stops the yielding while it
  waits (verify.ensure without a checkpoint). While a run is watched the
  interpreter's switch interval is ``SWITCH_S`` (1 ms, from 5): the GUI
  thread's first call into Python after it wakes, the one that tells the
  run to wait, then waits at most that long for the GIL. Since the run waits
  whenever the GUI thread is busy, the short interval costs no ping-pong
  during GUI work (0.5 ms did: GUI CPU 3 -> 19 ms per check).
  On the real map (2026-10-24, median of 7, wall ms, no check / check):
  hover 2.1 / 2.0, a field edit 45 / 43, a 77-object move 82 / 84, idle
  heartbeat max gap 2.2 / 9.9; with a check before RT4: 3.6, 230, 280, 17.
- An edit while it runs does not cancel it: the outcome belongs to the pair
  it checked (undo can return to it). The newer pair is checked at the next
  idle; only the pair shown matters, since each check covers its whole file.
- One run at a time. A save, autosave or quit that needs the outcome sooner
  runs the same check synchronously (the check's lock makes the two share
  one run).
"""
import functools
import threading
import time

import sys

import shiboken6
from PySide6.QtCore import QAbstractEventDispatcher, QObject, QThreadPool, QTimer, Signal

from .activity import InputWatch
from .background import Task


# The persistent indicator of a failed map (Legacy: the status bar; Modern:
# the context bar, since Modern hides the status bar). Clicking offers the
# replay from the last verified state.
VERIFICATION_INDICATOR = "Unverified: replay edits"
VERIFICATION_TOOLTIP = ("The edited map failed the kernel's whole-file check; saving is blocked "
                        "until the edits are replayed from the last verified state. Click to replay.")


# The switch interval lowered for the watched runs of every window's
# verifier: (runs watching, the interval before the first), under its lock.
_switch_lock = threading.Lock()
_switch = [0, None]


def _lower_switch_interval(seconds):
    with _switch_lock:
        if _switch[0] == 0:
            previous = sys.getswitchinterval()
            _switch[1] = previous
            if seconds < previous:
                sys.setswitchinterval(seconds)
        _switch[0] += 1


def _restore_switch_interval():
    with _switch_lock:
        if _switch[0] == 0:
            return
        _switch[0] -= 1
        if _switch[0] == 0:
            sys.setswitchinterval(_switch[1])
            _switch[1] = None


class GuiYield(QObject):
    """The checkpoint an idle check passes to the kernel: called on the
    worker, it waits (GIL released) while the GUI thread has events to
    process, so input during a check runs as it would without one.

    The GUI thread is busy from its event dispatcher's ``awake`` to its
    ``aboutToBlock``: input, a posted event or a timer wakes it. Watching
    runs only between ``watch()`` and ``stop()`` (a run): two short slots
    per event-loop turn. A wait lasts at most ``WAIT_S``; after one that
    timed out the check runs ``SLICE_S`` before it waits again."""

    WAIT_S = 0.05
    SLICE_S = 0.002
    SWITCH_S = 0.001

    def __init__(self, parent=None):
        super().__init__(parent)
        self._calm = threading.Event()
        self._calm.set()
        self._dispatcher = None
        self._free_until = 0.
        self.waits = 0           # waits that blocked (diagnostic)

    def watch(self):
        """Follow this (the GUI) thread's dispatcher until ``stop``."""
        if self._dispatcher is not None:
            return
        dispatcher = QAbstractEventDispatcher.instance()
        if dispatcher is None:
            return
        dispatcher.awake.connect(self._awake)
        dispatcher.aboutToBlock.connect(self._blocking)
        self._dispatcher = dispatcher
        self._calm.set()
        _lower_switch_interval(self.SWITCH_S)

    def stop(self):
        dispatcher, self._dispatcher = self._dispatcher, None
        if dispatcher is not None:
            _restore_switch_interval()
        if dispatcher is not None and shiboken6.isValid(dispatcher):
            for signal, slot in ((dispatcher.awake, self._awake),
                                 (dispatcher.aboutToBlock, self._blocking)):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._calm.set()

    def _awake(self):
        self._calm.clear()

    def _blocking(self):
        self._calm.set()

    def hurry(self):
        """Wake a wait in progress (verify: a caller needs the outcome now)."""
        self._calm.set()

    def __call__(self):
        if self._calm.is_set():
            return
        now = time.perf_counter()
        if now < self._free_until:
            return
        self.waits += 1
        if not self._calm.wait(self.WAIT_S):
            self._free_until = time.perf_counter() + self.SLICE_S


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
        self._yield = GuiYield(self)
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
        self._yield.watch()
        task = Task(("verify", self._serial), functools.partial(check.ensure, checkpoint=self._yield))
        task.signals.finished.connect(self._finished)
        self._task, self._task_check = task, check
        QThreadPool.globalInstance().start(task)

    def _finished(self, key, result):
        task = self._task
        if task is None or task.key != key:
            return
        check, self._task, self._task_check = self._task_check, None, None
        self._yield.stop()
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
        # A run in progress finishes at full speed; its result is dropped.
        self._yield.stop()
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
