"""The per-test hang guard (tests/hang_guard.py): a test that never returns is
killed after its limit, with every thread's stack in the hang log, instead of
holding its worker until someone notices."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

TESTS = Path(__file__).resolve().parent

HANGING = textwrap.dedent("""
    import threading
    import time
    import pytest

    def test_quick():
        pass

    def test_hangs_forever():
        threading.Event().wait()

    @pytest.mark.hang_timeout(30)
    def test_slow_but_allowed_by_its_marker():
        time.sleep(3)
    """)


def _run(tmp_path, *extra, limit="2"):
    (tmp_path / "test_victim.py").write_text(HANGING, encoding="utf-8")
    hangs = tmp_path / "hangs"
    env = dict(os.environ, PYTHONPATH=str(TESTS), TEDEDIT_TEST_TIMEOUT=limit,
               TEDEDIT_TEST_HANG_DIR=str(hangs))
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "hang_guard",
         "--rootdir", str(tmp_path), *extra, str(tmp_path / "test_victim.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    return done, hangs


def _left(hangs):
    return [path.read_text(encoding="utf-8", errors="replace") for path in hangs.glob("*.log")]


def test_a_hanging_test_is_killed_and_its_stack_kept(tmp_path):
    done, hangs = _run(tmp_path)
    assert done.returncode != 0
    (record,) = _left(hangs)
    assert record.startswith("hang guard: killed after 2 s: test_victim.py::test_hangs_forever")
    assert "Timeout (" in record
    assert "test_hangs_forever" in record.split("Timeout (", 1)[1]


def test_an_editor_test_killed_in_an_xdist_worker_ends_its_worker(tmp_path):
    # faulthandler's own exit deadlocked in DLL teardown in exactly this case
    # (an xdist worker that had built an editor window), leaving the worker
    # alive and the run waiting on it forever.
    repo = TESTS.parent
    hangs = tmp_path / "hangs"
    env = dict(os.environ, TEDEDIT_TEST_TIMEOUT="0.05", TEDEDIT_TEST_HANG_DIR=str(hangs),
               PYTHONPATH=str(repo), TEDEDIT_THUMBNAIL_BACKEND="fake")
    log = tmp_path / "out.txt"
    with open(log, "w", encoding="utf-8") as sink:
        # Output to a file, not a pipe: a worker stuck in teardown holds an
        # inherited pipe open, and reading it would hang this test too.
        run = subprocess.Popen(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "1",
             "tests/test_ui_transfer.py::test_height_commands_in_both_shells[legacy]"],
            cwd=repo, env=env, stdout=sink, stderr=subprocess.STDOUT)
        try:
            run.wait(timeout=90)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(run.pid)], capture_output=True)
            raise AssertionError("the killed worker never exited") from None
    out = log.read_text(encoding="utf-8", errors="replace")
    assert run.returncode == 1, out[-3000:]
    assert "hang guard: 1 test killed" in out
    (record,) = _left(hangs)
    assert "test_height_commands_in_both_shells[legacy]" in record


def test_under_xdist_only_the_hanging_test_fails(tmp_path):
    done, hangs = _run(tmp_path, "-n", "1")
    out = done.stdout + done.stderr
    assert done.returncode == 1
    assert "2 passed" in out
    assert "hang guard: 1 test killed" in out
    assert "test_victim.py::test_hangs_forever  ->" in out
    (record,) = _left(hangs)
    assert "test_hangs_forever" in record


def test_a_zero_limit_disables_the_guard(tmp_path):
    done, hangs = _run(tmp_path, "-k", "not hangs_forever", limit="0")
    assert done.returncode == 0
    assert _left(hangs) == []


def test_a_clean_run_leaves_no_hang_file(tmp_path):
    done, hangs = _run(tmp_path, "-k", "not hangs_forever")
    assert done.returncode == 0
    assert _left(hangs) == []
