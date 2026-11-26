"""An open editor window keeps Python's cyclic collector on the GUI thread.

A worker's allocations once triggered a collection that destroyed a dropped
Qt object cycle on that worker: its destructor held Qt's signal-slot lock and
waited for the GIL, while the GUI thread held the GIL and waited for that lock
in a QObject::connect (the 2026-11-25 startup hang in RightPanel.prebuild)."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import gc
from collections.abc import Callable
import importlib
import threading
import weakref
from time import monotonic

import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject
from PySide6.QtWidgets import QApplication, QWidget

from tededit import collector
from tededit.session import Session
from tededit.ui.main_window import MainWindow
from test_ui_shells import app, fake_3d, make_window  # noqa: F401

# Enough tracked allocations for a hundred young collections.
WORKER_ALLOCATIONS_PER_THRESHOLD = 100
# How long the GUI thread's own collection may take to reach the dropped cycle.
GUI_COLLECTION_WAIT_SECONDS = 5.0


def drop_qt_cycle(finalized_on: list[str]) -> weakref.ref:
    """A parentless QObject with a child, reachable only through a reference
    cycle, as a widget built without a parent and dropped while its Python
    object refers to itself. Records the thread that finalizes it."""
    owner = QObject()
    owner.child = QObject(owner)
    owner.itself = owner
    return weakref.ref(owner, lambda _: finalized_on.append(threading.current_thread().name))


def allocate_on_a_worker() -> list[list[int]]:
    """Objects a worker allocated, returned alive: they still count toward a
    young collection when the GUI thread looks."""
    allocations: list[list[int]] = []

    def allocate() -> None:
        count: int = WORKER_ALLOCATIONS_PER_THRESHOLD * gc.get_threshold()[0]
        allocations.extend([] for _ in range(count))

    worker = threading.Thread(target=allocate, name="allocating worker")
    worker.start()
    worker.join()
    return allocations


def test_a_workers_allocations_never_finalize_a_dropped_qt_cycle(app: QApplication, make_window: Callable[[], MainWindow]) -> None:
    make_window()
    finalized_on: list[str] = []
    dropped: weakref.ref = drop_qt_cycle(finalized_on)
    allocations: list[list[int]] = allocate_on_a_worker()
    assert finalized_on == [], "a worker's collection finalized a Qt object"
    deadline: float = monotonic() + GUI_COLLECTION_WAIT_SECONDS
    while dropped() is not None and monotonic() < deadline:
        app.processEvents()
    assert finalized_on == ["MainThread"] and allocations


def test_closing_the_last_window_hands_collection_back(app: QApplication, make_window: Callable[[], MainWindow]) -> None:
    enabled_before: bool = gc.isenabled()
    window: MainWindow = make_window()
    assert not gc.isenabled()
    window.close()
    assert gc.isenabled() == enabled_before
    assert collector.collect_due_generation() is None


@pytest.mark.parametrize("view_module, view_class", [("tededit.ui.d3d_view", "D3DTerrainView"),
                                                      ("tededit.ui.terrain3d", "Terrain3DView")])
def test_a_viewports_own_input_session_goes_with_the_viewport(app: QApplication, view_module: str, view_class: str) -> None:
    """The placeholder Session a viewport builds before the window gives it
    its controllers was the live Qt object (with 33 Qt children) in the
    dropped cycles the probe found: Qt deletes it with its viewport now."""
    view: QWidget = getattr(importlib.import_module(view_module), view_class)()
    sessions: list[Session] = view.findChildren(Session)
    assert len(sessions) == 1
    view.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(sessions[0])
