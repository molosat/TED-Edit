"""Workers that outlive the object or window that receives their result."""

import os
import threading
from time import monotonic
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QSettings, QThreadPool
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit.ui import main_window
from tededit.ui.background import Task
from tededit.gamedata import background_ready, _wait_for_background
from tededit.ui.main_window import MainWindow
from test_ui_smoke import synthetic_model


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def settings(monkeypatch, tmp_path):
    result = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: result)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [tmp_path])
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    return result


def delete_owner(owner):
    owner.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_finished_task_with_deleted_signals_does_not_raise(app):
    # PySide deletes the parentless signals object while tearing the
    # application down at exit; a parent deleted first stands in for that.
    owner = QObject()
    task = Task(("names", 1), lambda: 42)
    task.signals.setParent(owner)
    delete_owner(owner)
    assert not shiboken6.isValid(task.signals)
    task.run()


def test_pooled_task_outliving_its_signals_reports_nothing(app, capfd):
    release, received = threading.Event(), []
    owner = QObject()
    task = Task(("templates", 1), lambda: release.wait(60) and "built")
    task.setAutoDelete(False)
    task.signals.setParent(owner)
    task.signals.finished.connect(lambda key, result: received.append(result))
    pool = QThreadPool()
    pool.start(task)
    delete_owner(owner)
    release.set()
    assert pool.waitForDone(5000)
    QTest.qWait(20)
    assert received == []
    assert "Signal source has been deleted" not in capfd.readouterr().err


def test_task_errors_still_reach_a_live_receiver(app):
    received = []
    task = Task(("xml", 1), lambda: 1 / 0)
    task.signals.finished.connect(lambda key, result: received.append((key, result)))
    task.run()
    assert received[0][0] == ("xml", 1) and isinstance(received[0][1], ZeroDivisionError)


def test_running_game_worker_yields_at_io_boundary_and_resets_context(app):
    ready, entered, at_io, finished = (threading.Event() for _ in range(4))
    ready.set()
    received = []

    def operation():
        entered.set()
        assert at_io.wait(5)
        _wait_for_background()
        finished.set()
        return 42

    task = Task(("names", 1), operation, ready)
    task.signals.finished.connect(lambda key, value: received.append(value))
    thread = threading.Thread(target=task.run)
    thread.start()
    try:
        assert entered.wait(5)
        ready.clear()
        at_io.set()
        assert not finished.wait(.05)
        # The worker's ContextVar must never make a GUI-thread read wait.
        assert background_ready.get() is None
        _wait_for_background()
    finally:
        ready.set()
        thread.join(5)
    assert not thread.is_alive() and finished.is_set()
    QTest.qWait(10)
    assert received == [42]


def test_destroyed_window_releases_paused_workers(app, settings, monkeypatch):
    monkeypatch.setattr(MainWindow, "_start_task", lambda *args: None)
    window = MainWindow()
    gate = window._background_ready
    gate.clear()
    window.autosave.close()
    delete_owner(window)
    assert gate.is_set()


def test_close_detaches_running_and_queued_workers(app, settings, monkeypatch, capfd):
    pool = QThreadPool.globalInstance()
    # Earlier tests may leave workers on the global pool; this one needs it idle.
    assert pool.waitForDone(30000)
    previous = pool.maxThreadCount()
    pool.setMaxThreadCount(1)
    release, started, ran = threading.Event(), threading.Event(), []

    def index(root, **options):
        started.set()
        release.wait(60)
        ran.append("names")
        return SimpleNamespace(root=root, list=lambda pattern: []), {0xABCD: "Stormtrooper"}
    monkeypatch.setattr(main_window, "index_install", index)
    monkeypatch.setattr(main_window, "build_object_templates",
                        lambda *args, **kwargs: ran.append("templates") or {})
    try:
        window = MainWindow()
        window.show_model(synthetic_model())
        deadline = monotonic() + 5
        while not started.is_set() and monotonic() < deadline:
            QTest.qWait(10)
        assert started.is_set()
        # The single pool thread is busy indexing, so this one waits in the queue.
        window._start_task(("probe", window._game_generation, window._map_generation), lambda: ran.append("probe"))
        window.close()
        assert window._tasks == {}
        release.set()
        assert pool.waitForDone(5000)
        QTest.qWait(50)
        # The queued worker never ran; the running one finished, but its
        # result chained nothing (no templates load) into the closed window.
        assert ran == ["names"]
        window._start_task(("late", window._game_generation, window._map_generation), lambda: ran.append("late"))
        assert pool.waitForDone(5000)
        assert ran == ["names"]
    finally:
        release.set()
        pool.waitForDone(5000)
        pool.setMaxThreadCount(previous)
    assert "Signal source has been deleted" not in capfd.readouterr().err
