"""RT4: the idle check yields to the GUI thread.

The kernel's verify_full calls a checkpoint about every 0.3 ms of the check
(an earlier kernel change). The idle verifier passes ``GuiYield``: while the GUI
thread is processing events (its dispatcher between ``awake`` and
``aboutToBlock``) the checkpoint waits with the GIL released, at most
``WAIT_S`` at a time, then runs ``SLICE_S`` before waiting again. A check a
caller needs now (save, autosave, quit) passes none and stops the yielding
of a run in progress, so it never waits on a run that waits on it."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import threading
import time

import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
from PySide6.QtCore import QEventLoop, QTimer

from editing_helpers import object_map as object_doc
from tededit import kernel, verify
from tededit.ui import idle_verify
from test_ui_realtime_verify import checks, edited_window, run_until  # noqa: F401
from test_ui_shells import app, fake_3d, make_window, object_map  # noqa: F401


def _run_loop_for(ms):
    loop, timer = QEventLoop(), QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(ms)
    loop.exec()


class _Worker(threading.Thread):
    """Calls ``checkpoint`` in a loop, recording the time spent inside it."""

    def __init__(self, checkpoint):
        super().__init__(daemon=True)
        self.checkpoint, self.stop, self.inside = checkpoint, threading.Event(), []

    def run(self):
        while not self.stop.is_set():
            start = time.perf_counter()
            self.checkpoint()
            end = time.perf_counter()
            self.inside.append((start, end))
            time.sleep(0.0002)

    def blocked_between(self, start, end):
        return sum(max(0., min(b, end) - max(a, start)) for a, b in self.inside)


def test_the_checkpoint_waits_while_the_gui_thread_processes_an_event(app):
    gate = idle_verify.GuiYield()
    gate.watch()
    worker = _Worker(gate)
    busy = {}

    def handle():
        # A long event: the GUI thread is between awake and aboutToBlock
        # (sleeping releases the GIL, so only the gate holds the worker).
        busy["start"] = time.perf_counter()
        time.sleep(0.2)
        busy["end"] = time.perf_counter()
    try:
        worker.start()
        _run_loop_for(30)                            # idle: the checkpoint returns at once
        idle_waits = gate.waits
        QTimer.singleShot(0, handle)
        _run_loop_for(300)
    finally:
        worker.stop.set()
        gate.stop()
        worker.join(5)
    held = worker.blocked_between(busy["start"], busy["end"])
    assert held >= 0.8 * (busy["end"] - busy["start"])   # waits, and the 2 ms slices only
    assert gate.waits > idle_waits
    # Stopped: the checkpoint never waits again.
    before = gate.waits
    gate()
    assert gate.waits == before


def test_a_wait_is_capped_so_a_gui_thread_that_never_blocks_still_lets_the_check_run(app, monkeypatch):
    gate = idle_verify.GuiYield()
    gate._awake()                                    # busy, and no aboutToBlock will come
    calls, start = 0, time.perf_counter()
    while time.perf_counter() - start < 0.3:
        gate()
        calls += 1
    # Each capped wait is followed by a free slice of many calls.
    assert gate.waits >= 3 and calls > 3 * gate.waits


def test_the_idle_check_passes_its_checkpoint_and_a_save_passes_none(make_window, app, object_map,
                                                                     checks):
    window, doc = edited_window(make_window, app, object_map)
    assert run_until(lambda: window.idle_verifier.runs == 1)
    assert callable(checks.checkpoints[0])
    assert not window.idle_verifier._yield._dispatcher            # watching only during a run
    doc.move_object(11, 40, 20)
    assert doc.verify_now() == verify.VERIFIED
    assert checks.checkpoints[1] is None


class _Blocking:
    """A checkpoint that blocks until hurried (a GUI thread that stays busy)."""

    def __init__(self):
        self.entered, self.released, self.calls = threading.Event(), threading.Event(), 0

    def __call__(self):
        self.calls += 1
        self.entered.set()
        self.released.wait(30)

    def hurry(self):
        self.released.set()


def test_a_caller_that_needs_the_outcome_stops_a_yielding_run():
    doc = object_doc()
    doc.move_object(11, 30, 20)
    check = doc.verification_check
    blocking = _Blocking()
    worker = threading.Thread(target=check.ensure, kwargs={"checkpoint": blocking}, daemon=True)
    worker.start()
    assert blocking.entered.wait(10)                 # the run is waiting on the busy GUI
    start = time.perf_counter()
    assert check.ensure() == verify.VERIFIED         # save: no checkpoint
    assert time.perf_counter() - start < 5
    assert blocking.released.is_set()
    worker.join(10)
    assert not worker.is_alive() and not verify._yielding and verify._urgent == 0


def test_no_run_yields_while_a_caller_that_needs_the_outcome_waits(monkeypatch):
    doc = object_doc()
    doc.move_object(11, 30, 20)
    check = doc.verification_check
    blocking = _Blocking()
    monkeypatch.setattr(verify, "_urgent", 1)        # a save is waiting
    assert check.ensure(checkpoint=blocking) == verify.VERIFIED
    assert blocking.calls == 0


def test_the_kernel_calls_the_checkpoint_during_a_real_check():
    if not kernel._takes_keywords(kernel.import_kernel_module("ted_edit").verify_full, "checkpoint"):
        pytest.skip("the kernel's verify_full takes no checkpoint")
    doc = object_doc()
    doc.move_object(11, 30, 20)
    calls = []
    assert doc.verification_check.ensure(checkpoint=lambda: calls.append(1)) == verify.VERIFIED
    assert calls


def test_a_watched_run_lowers_the_switch_interval_and_restores_it(app):
    import sys
    assert idle_verify._switch == [0, None]          # no run left the interval lowered
    previous = sys.getswitchinterval()
    sys.setswitchinterval(0.005)                     # the interpreter's default
    try:
        first, second = idle_verify.GuiYield(), idle_verify.GuiYield()
        first.watch()
        second.watch()                               # two windows' runs overlap
        assert sys.getswitchinterval() == pytest.approx(idle_verify.GuiYield.SWITCH_S)
        first.stop()
        assert sys.getswitchinterval() == pytest.approx(idle_verify.GuiYield.SWITCH_S)
        second.stop()
        second.stop()                                # stopping twice changes nothing
        assert sys.getswitchinterval() == pytest.approx(0.005)
        assert idle_verify._switch == [0, None]
    finally:
        sys.setswitchinterval(previous)
