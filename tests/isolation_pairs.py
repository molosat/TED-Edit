"""Pairs for tests/test_ui_test_isolation.py, run there in one serial pytest
process (pytest -p no:xdist tests/isolation_pairs.py): the first test of a
pair leaves state behind and the second checks that the conftest's per-test
resets removed it. Not collected by the suite itself (no test_ prefix)."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QProcess, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from tededit.ui import main_window
from tededit.ui.main_window import MainWindow
from test_thumbnail_identity import Install
from test_thumbnail_worker import _pid_running, wait_until

LEFT = {}          # what a first test left, for its pair's second test


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def test_a_shift_click_and_a_double_click_leave_input_held(app):
    button = QPushButton("probe")
    button.show()
    app.processEvents()
    QTest.mouseDClick(button, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(4, 4))
    QTest.mouseClick(button, Qt.MouseButton.RightButton, Qt.KeyboardModifier.ShiftModifier, QPoint(4, 4))
    assert QApplication.keyboardModifiers() == Qt.KeyboardModifier.ShiftModifier
    button.deleteLater()


def test_the_next_test_starts_with_nothing_held(app):
    assert QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier
    assert QApplication.mouseButtons() == Qt.MouseButton.NoButton


def test_a_window_built_and_never_closed(app, monkeypatch):
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    window = MainWindow()
    window.show()
    app.processEvents()
    assert not window._closed


def test_the_next_test_sees_no_window_left_open(app):
    assert not [w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow)]


def test_a_window_left_with_a_running_thumbnail_worker(app, monkeypatch, tmp_path):
    """The fake backend's worker hangs on its card, so it still runs when
    the test ends, a child of the window's thumbnail manager. It uses the
    file transport (the manager's fallback where pipes fail), whose staging
    folder holds its redirected channels until the process is disposed."""
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_FAULT", "hang:A")
    window = MainWindow()
    manager = window.thumbnail_manager
    assert manager.backend == "fake"
    manager.task_starter = None        # fingerprint on the pool, not the window's task lifecycle
    manager._file_transport = True
    manager.start(*Install(tmp_path / "game").sources(), [("A", "land")])
    wait_until(lambda: manager.process is not None and manager.process.state() == QProcess.ProcessState.Running)
    LEFT["worker"] = (manager.process.processId(), manager.process.property("staging"))
    assert os.path.isdir(LEFT["worker"][1])


def test_the_worker_went_through_the_bounded_shutdown(app):
    """Released as a close releases it (ThumbnailManager.shutdown), not by
    QProcess's destructor: the worker is gone and so is its staging folder,
    which only the shutdown's disposal of the retired process removes (the
    destructor kills and waits, and leaves the folder)."""
    pid, staging = LEFT.pop("worker")
    assert not _pid_running(pid)
    assert staging and not os.path.exists(staging)
    assert not [w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow)]
