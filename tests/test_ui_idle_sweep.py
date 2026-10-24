"""RT1: when the window runs the collector's sweeps (tededit.collector).

Real timers drive these (a QEventLoop, not QTest.qWait polling): an overdue
sweep that rapid edits cannot postpone, never inside a gesture; the sweep
after an open, held off by a gesture; no sweep on any path inside a modal
dialog's exec; and the idle wait's input filter
(tededit.ui.activity), which must pass every event on unchanged and leave
with its window, across two windows, a shell switch and a modal dialog."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import gc
import time
import weakref

import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
import shiboken6
from PySide6.QtCore import QEvent, QEventLoop, QObject, QPointF, Qt, QTimer
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from tededit import collector
from tededit.ui.main_window import MainWindow
from test_objects import NAMES
from test_ui_editor import sweeps  # noqa: F401  (fixture)
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window, object_map  # noqa: F401


def run_for(ms):
    """Spin a real event loop for ``ms``: every timer fires as in the editor."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def open_objects(window, app, object_map):
    doc, _ = object_map
    assert window.open_map(doc.path)
    window.set_type_names(NAMES)
    window.tools_dock.set_tool("Select")
    app.processEvents()
    window.view.fit()
    return window.document


@pytest.fixture
def slow_idle(monkeypatch, sweeps):
    """An idle wait long enough that a check IDLE + 100 ms after an input
    falls between its re-armed wait and the next one."""
    monkeypatch.setattr(collector, "IDLE_SWEEP_MS", 400)
    return sweeps


def make_due(window):
    """SWEEP_EVERY (2) retained edits and their settle: the sweep is due and
    the idle wait armed."""
    run_for(collector.SWEEP_MS + 100)                # the opening sweep
    window.document.move_object(11, 30, 20)
    window.document.move_object(11, 20, 20)
    run_for(collector.SETTLE_MS + 100)
    assert collector.sweep_due() and window._input_watch.installed
    assert window._idle_sweep_timer.isActive()


def mouse(kind, target, point, buttons=Qt.MouseButton.LeftButton):
    point = QPointF(point)
    return QMouseEvent(kind, point, QPointF(target.mapToGlobal(point.toPoint())),
                       Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)


def key(code, text=""):
    return QKeyEvent(QEvent.Type.KeyPress, code, Qt.KeyboardModifier.NoModifier, text)


class Delivered(QObject):
    """An object filter on the receiver: it runs after the application's
    filters, so an event it records got past them."""

    def __init__(self, target):
        super().__init__(target)
        self.types = []
        target.installEventFilter(self)

    def eventFilter(self, watched, event):
        self.types.append(event.type())
        return False


def test_rapid_edits_cannot_postpone_an_overdue_sweep_and_a_gesture_defers_it(
        make_window, app, object_map, monkeypatch, sweeps):
    """edits less than SETTLE_MS apart restart the
    settle timer and cancel the idle wait, while each one retains a
    published parse into the frozen heap. The sweep still runs once it has
    been due for SWEEP_CAP_MS, between two edits; when a stroke is open at
    that moment, at the first moment after it ends, with no edit or settle
    to bring it (GESTURE_POLL_MS)."""
    monkeypatch.setattr(collector, "IDLE_SWEEP_MS", 3_600_000)    # never idle
    monkeypatch.setattr(collector, "SWEEP_CAP_MS", 600)
    monkeypatch.setattr(collector, "SWEEP_GROWTH", 1 << 60)       # the time cap alone
    window = make_window()
    doc = open_objects(window, app, object_map)
    run_for(collector.SWEEP_MS + 150)
    assert len(sweeps) == 1                          # the opening sweep
    log, sweep = [], collector._sweep
    monkeypatch.setattr(collector, "_sweep",
                        lambda: (log.append((time.monotonic(), window._user_gesture())), sweep())[1])
    cap = collector.SWEEP_CAP_MS / 1000
    dues, edits, stroke = [], [], {}
    loop = QEventLoop()

    def tick():
        now = time.monotonic()
        if len(log) >= 2 and now - log[1][0] > 0.2:
            loop.quit()
            return
        if len(log) == 1 and len(dues) == 2 and "start" not in stroke and now >= dues[1] + cap - 0.25:
            doc.begin_stroke("Held")                 # held across the overdue moment
            stroke["start"] = now
        if "start" in stroke and "end" not in stroke:
            if now >= stroke["start"] + 0.6:
                doc.end_stroke()
                stroke["end"] = time.monotonic()
            return                                   # no edit inside the stroke
        if "end" in stroke and now < stroke["end"] + 0.4:
            return                                   # nor just after it
        doc.move_object(11, 20 + len(edits) % 4 * 5, 20)
        edits.append(time.monotonic())
        if collector._due_since is not None and collector._due_since not in dues:
            dues.append(collector._due_since)
    driver = QTimer()
    driver.timeout.connect(tick)
    driver.start(100)
    QTimer.singleShot(8000, loop.quit)
    try:
        loop.exec()
    finally:
        driver.stop()
    assert len(log) >= 2, (dues, log)
    assert not any(gesture for _, gesture in log)    # never inside a gesture
    first = log[0][0] - dues[0]
    assert cap - 0.001 <= first <= cap + 0.4         # within the cap, between rapid edits
    before = [b - a for a, b in zip(edits, edits[1:]) if b < log[0][0]]
    assert before and max(before) < collector.SETTLE_MS / 1000   # no settle ever ran
    assert stroke["start"] < dues[1] + cap < stroke["end"]
    assert stroke["end"] <= log[1][0] <= stroke["end"] + 0.25    # just after the stroke
    assert not [edit for edit in edits if stroke["end"] < edit < log[1][0]]   # no edit brought it


def test_the_sweep_after_an_open_waits_for_a_gesture_to_end(make_window, app, object_map, monkeypatch, sweeps):
    """The opening settle's sweep goes through the same guard: not while a
    stroke is open or a button is held."""
    monkeypatch.setattr(collector, "SWEEP_MS", 300)
    window = make_window()
    doc, _ = object_map
    assert window.open_map(doc.path)
    window.document.begin_stroke("Held")
    run_for(500)
    assert not sweeps and window._settle_timer.isActive()        # it waits again
    with monkeypatch.context() as held:
        held.setattr(QApplication, "mouseButtons", staticmethod(lambda: Qt.MouseButton.LeftButton))
        window.document.end_stroke()
        run_for(500)
        assert not sweeps
    run_for(500)
    assert len(sweeps) == 1 and collector.delay_ms() == collector.SETTLE_MS


def test_the_input_filter_passes_real_events_on_unchanged(make_window, app, object_map, sweeps):
    """Events sent through QApplication.sendEvent while the wait is watched
    still reach their receiver: a click still selects, a key still runs its
    binding, the status bar still gets its events, and each counts as input."""
    window = make_window()
    doc = open_objects(window, app, object_map)
    watch, view = window._input_watch, window.view
    viewport = view.viewport()
    point = view.mapFromScene(view.grid_to_scene(1, 1))
    watch.watch()
    assert watch.eventFilter(viewport, mouse(QEvent.Type.MouseMove, viewport, point)) is False
    assert watch.seen and not watch.installed
    watch.watch()
    delivered = Delivered(viewport)
    QApplication.sendEvent(viewport, mouse(QEvent.Type.MouseButtonPress, viewport, point))
    assert watch.seen and not watch.installed        # the first input ends the watch
    QApplication.sendEvent(viewport, mouse(QEvent.Type.MouseButtonRelease, viewport, point,
                                           Qt.MouseButton.NoButton))
    assert doc.selection == {11}
    assert [kind for kind in delivered.types if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease)]         == [QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease]
    resized = []
    view.brush_resize_requested.connect(resized.append)
    watch.watch()
    assert view.scene().focusItem() is None
    QApplication.sendEvent(view, key(Qt.Key.Key_BracketRight, "]"))
    assert resized == [1] and watch.seen and not watch.installed
    bar = window.statusBar()
    on_bar = Delivered(bar)
    for event in (mouse(QEvent.Type.MouseButtonPress, bar, bar.rect().center()), key(Qt.Key.Key_Shift)):
        watch.watch()
        QApplication.sendEvent(bar, event)
        assert watch.seen and not watch.installed and on_bar.types[-1] == event.type()


def test_closing_an_armed_window_removes_its_filter(make_window, app, object_map, monkeypatch, sweeps):
    """Closing while the idle wait is watched removes the application filter
    and stops both sweep timers; once the window is deleted nothing of its
    watch is left for later input to reach."""
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Discard)
    make_window()                                    # its patches; this window is not its to delete
    window = MainWindow()
    window.show()
    open_objects(window, app, object_map)
    make_due(window)
    assert window._overdue_sweep_timer.isActive()
    watch = window._input_watch
    window.close()
    window.autosave.close()
    assert not watch.installed
    assert not window._idle_sweep_timer.isActive() and not window._overdue_sweep_timer.isActive()
    window.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(watch)              # the watch went with its window
    closed = weakref.ref(window)
    del window, watch
    gc.collect()
    assert closed() is None                          # and nothing kept the window alive
    other = make_window()
    QApplication.sendEvent(other.statusBar(), key(Qt.Key.Key_Shift))   # no filter left to call
    run_for(collector.IDLE_SWEEP_MS + 100)
    assert len(sweeps) == 1                          # released: no sweep from the closed window


def test_input_in_another_window_counts_and_a_dialog_does_not_end_the_wait(
        make_window, app, object_map, slow_idle):
    """Input anywhere in the application holds the sweep off, in a second
    window or in a modal dialog (exec replaced by show and close); a dialog
    that opens and closes without input does not."""
    window, other = make_window(), make_window()
    open_objects(window, app, object_map)
    make_due(window)
    sweeps = slow_idle
    window._arm_idle_sweep()                         # the wait starts now
    QApplication.sendEvent(other.statusBar(), mouse(QEvent.Type.MouseMove, other.statusBar(),
                                                    other.statusBar().rect().center(), Qt.MouseButton.NoButton))
    assert window._input_watch.seen and not window._input_watch.installed
    assert not other._input_watch.installed          # the other window never armed
    run_for(collector.IDLE_SWEEP_MS + 100)
    assert len(sweeps) == 1 and window._input_watch.installed    # waits again
    window._arm_idle_sweep()
    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.show()
    app.processEvents()
    assert len(sweeps) == 1                          # the window lost activation to its own dialog
    QApplication.sendEvent(dialog, key(Qt.Key.Key_A, "a"))
    assert window._input_watch.seen
    dialog.close()
    run_for(collector.IDLE_SWEEP_MS + 100)
    assert len(sweeps) == 1 and window._input_watch.installed
    dialog.show()
    app.processEvents()
    dialog.close()
    dialog.deleteLater()
    run_for(collector.IDLE_SWEEP_MS + 150)
    assert len(sweeps) == 2 and not collector.sweep_due() and not window._input_watch.installed


def test_a_shell_switch_while_armed_keeps_the_wait(make_window, app, object_map, slow_idle):
    """A Legacy -> Modern switch rebuilds the window's docks and view host
    while the wait is watched: the filter stays installed, input in the new
    shell still counts, and the sweep runs at the next quiet spell."""
    window = make_window()
    open_objects(window, app, object_map)
    make_due(window)
    ok, message = switch(window, app, "modern")
    assert ok, message
    sweeps = slow_idle
    assert len(sweeps) == 1 and collector.sweep_due()
    assert window._input_watch.installed and not window._input_watch.seen
    window._arm_idle_sweep()
    target = window.centralWidget()
    QApplication.sendEvent(target, mouse(QEvent.Type.MouseMove, target, target.rect().center(),
                                         Qt.MouseButton.NoButton))
    assert window._input_watch.seen and not window._input_watch.installed
    run_for(collector.IDLE_SWEEP_MS + 100)
    assert len(sweeps) == 1 and window._input_watch.installed
    run_for(collector.IDLE_SWEEP_MS + 150)
    assert len(sweeps) == 2 and not collector.sweep_due()
    ok, message = switch(window, app, "legacy")
    assert ok, message


@pytest.mark.parametrize("deadline", ["overdue", "opening", "idle"])
def test_no_sweep_runs_inside_a_modal_dialog(make_window, app, object_map, monkeypatch, sweeps, deadline):
    """QDialog.exec runs a nested event loop, so
    the sweep timers fire inside it. A modal dialog held open across each
    deadline (the overdue cap, the opening settle, the idle wait) holds the
    sweep off until it closes; the sweep then follows within that path's own
    wait (the overdue poll, SWEEP_MS, IDLE_SWEEP_MS)."""
    monkeypatch.setattr(collector, "SWEEP_MS", 300)
    monkeypatch.setattr(collector, "IDLE_SWEEP_MS", 300 if deadline == "idle" else 3_600_000)
    monkeypatch.setattr(collector, "SWEEP_CAP_MS", 300 if deadline == "overdue" else 3_600_000)
    monkeypatch.setattr(collector, "SWEEP_GROWTH", 1 << 60)
    window = make_window()
    doc, _ = object_map
    assert window.open_map(doc.path)
    if deadline != "opening":
        window.set_type_names(NAMES)
        run_for(collector.SWEEP_MS + 150)
        assert len(sweeps) == 1                      # the opening sweep
        window.document.move_object(11, 30, 20)
        window.document.move_object(11, 20, 20)
        assert collector.sweep_due()
    log, sweep = [], collector._sweep
    monkeypatch.setattr(collector, "_sweep", lambda: (
        log.append((time.monotonic(), QApplication.activeModalWidget() is not None)), sweep())[1])
    dialog = QDialog(window)
    closed = []

    def dismiss():
        closed.append(time.monotonic())
        dialog.accept()
    QTimer.singleShot(1000, dismiss)                 # past every deadline above
    dialog.exec()
    assert closed and not log                        # nothing swept inside the dialog
    wait = {"overdue": 0.05, "opening": collector.SWEEP_MS / 1000,
            "idle": collector.IDLE_SWEEP_MS / 1000}[deadline]
    run_for(int(wait * 1000) + 400)
    assert len(log) == 1 and not log[0][1], log
    assert closed[0] <= log[0][0] <= closed[0] + wait + 0.3
    dialog.deleteLater()
