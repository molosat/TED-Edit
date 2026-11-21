"""The conftest's per-test resets (neutral_input_state,
no_window_outlives_its_test). The pairs in tests/isolation_pairs.py leave
state behind in one test and check it in the next, so they run here in one
serial pytest process: under xdist the two halves of a pair could land in
different workers and pass without the reset. dispose_windows' own cases
are checked directly."""
import os
import subprocess
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
import shiboken6
from PySide6.QtWidgets import QApplication

from tededit.ui import main_window
from tededit.ui.main_window import MainWindow

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def quiet_window(app, monkeypatch):
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    return MainWindow


def test_each_reset_holds_for_the_next_test_in_one_process(tmp_path, monkeypatch):
    # An outer run's PYTEST_ADDOPTS (-n, -k) must not reach the serial child;
    # set one here so the test shows it is dropped.
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k no_such_isolation_pair")
    environment = dict(os.environ, QT_QPA_PLATFORM="offscreen", TEDEDIT_THUMBNAIL_BACKEND="fake",
                       PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))))
    environment.pop("PYTEST_XDIST_WORKER", None)
    environment.pop("PYTEST_XDIST_WORKER_COUNT", None)
    environment.pop("PYTEST_ADDOPTS", None)
    child = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:xdist", "-p", "no:cacheprovider",
         "--basetemp", str(tmp_path / "pairs"), "tests/isolation_pairs.py"],
        cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=300)
    assert child.returncode == 0 and "6 passed" in child.stdout, child.stdout + child.stderr


def test_a_window_whose_build_failed_part_way_is_deleted(quiet_window, monkeypatch, tests_conftest):
    """The build raised after _closed was set and before _autosave_running
    (which _detach_tasks reads): disposal skips the detach steps it never
    reached and still deletes it, and the next window too."""
    def no_autosave():
        raise OSError("synthetic autosave failure")
    monkeypatch.setattr(main_window, "AutosaveStore", no_autosave)
    with pytest.raises(OSError, match="synthetic autosave failure") as raised:
        quiet_window()
    partial = next(frame.f_locals["self"] for frame, _line in _frames(raised.value.__traceback__)
                   if frame.f_code.co_name == "__init__" and isinstance(frame.f_locals.get("self"), MainWindow))
    raised = None
    monkeypatch.undo()
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    assert partial._closed is False and not hasattr(partial, "_autosave_running")
    other = quiet_window()
    tests_conftest.dispose_windows([partial, other])
    assert not shiboken6.isValid(partial) and not shiboken6.isValid(other)


def test_a_failing_release_still_deletes_every_window_and_is_raised(quiet_window, monkeypatch, tests_conftest):
    first, second = quiet_window(), quiet_window()

    def broken():
        raise ValueError("synthetic detach failure")
    monkeypatch.setattr(first, "_detach_document", broken)
    with pytest.raises(RuntimeError, match="synthetic detach failure"):
        tests_conftest.dispose_windows([first, second])
    assert not shiboken6.isValid(first) and not shiboken6.isValid(second)


def _frames(traceback):
    while traceback is not None:
        yield traceback.tb_frame, traceback.tb_lineno
        traceback = traceback.tb_next
