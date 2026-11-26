"""Per-test hang guard, registered by tests/conftest.py.

A test that never returns (an unattended modal dialog.exec(), a wait on a
signal that never comes, a mutation that breaks a loop's exit) would otherwise
hold its process until someone notices. Each test's setup, call and teardown
run under faulthandler.dump_traceback_later: past the limit every thread's
stack goes to this process's hang file, and a watchdog thread then ends the
process with os.kill (TerminateProcess on Windows). faulthandler's own
exit=True is not used: its _exit runs DLL teardown, which deadlocks in an
xdist worker that has built an editor window, leaving it alive. Under
xdist only that worker dies; xdist names the test, fails it and starts a fresh
worker, and the summary lists every killed test with its hang file.

Each process keeps one file, <dir>/<session>-<pid>.log, rewritten with the
running test's id before each test and deleted when the process ends
normally, so only killed processes leave a file behind.

TEDEDIT_TEST_TIMEOUT sets the limit in seconds (default 600; 0 turns the
guard off), @pytest.mark.hang_timeout(seconds) overrides it for one test, and
TEDEDIT_TEST_HANG_DIR names the folder (default tededit-test-hangs in the
system temp folder). Runs that set faulthandler_timeout keep their own
guard. tools/run_natives.py sets the limit, the folder and a longer kill
grace (TEDEDIT_TEST_KILL_GRACE_SECONDS) for every native process: it
watches for the stacks, takes a native dump and kills the process itself,
then reads the hang file's first line to resume the file without the hung
test. The guard's own kill stays the fallback."""

import faulthandler
import os
import signal
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

DEFAULT_LIMIT = 600.0
SESSION_ENV = "TEDEDIT_HANG_SESSION"
GRACE = 0.25  # seconds between the stack dump and the kill; the dump takes milliseconds
_file = None


def hang_dir():
    return Path(os.environ.get("TEDEDIT_TEST_HANG_DIR")
                or Path(tempfile.gettempdir()) / "tededit-test-hangs")


def _limit(item):
    if float(item.config.getini("faulthandler_timeout") or 0) > 0:
        return 0.0
    marker = item.get_closest_marker("hang_timeout")
    if marker is not None:
        return float(marker.args[0])
    return float(os.environ.get("TEDEDIT_TEST_TIMEOUT", DEFAULT_LIMIT))


def _kill_grace_seconds() -> float:
    """GRACE, or TEDEDIT_TEST_KILL_GRACE_SECONDS: tools/run_natives.py sets a
    longer one so it can take a native dump of the process and kill it first."""
    return float(os.environ.get("TEDEDIT_TEST_KILL_GRACE_SECONDS", GRACE))


def _hang_file():
    global _file
    if _file is None:
        folder = hang_dir()
        folder.mkdir(parents=True, exist_ok=True)
        _file = open(folder / f"{os.environ[SESSION_ENV]}-{os.getpid()}.log", "w", encoding="utf-8")
    return _file


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "hang_timeout(seconds): this test's hang guard limit; 0 turns the guard off")
    # A fresh session for every top-level run, set before xdist starts its
    # workers; only they inherit it (a nested pytest gets its own).
    if not hasattr(config, "workerinput"):
        os.environ[SESSION_ENV] = uuid.uuid4().hex[:12]


class _Watchdog:
    """Kills this process when an armed deadline passes. The deadline sits
    the kill grace after faulthandler's dump, so the stacks are written first."""

    def __init__(self):
        self._condition = threading.Condition()
        self._deadline = None
        threading.Thread(target=self._run, name="hang-guard", daemon=True).start()

    def arm(self, limit):
        with self._condition:
            self._deadline = time.monotonic() + limit + _kill_grace_seconds()
            self._condition.notify()

    def disarm(self):
        with self._condition:
            self._deadline = None
            self._condition.notify()

    def _run(self):
        with self._condition:
            while True:
                if self._deadline is None:
                    self._condition.wait()
                    continue
                remaining = self._deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
        os.kill(os.getpid(), signal.SIGTERM)


_watchdog = None


def pytest_unconfigure(config):
    global _file
    if _file is not None:
        path = Path(_file.name)
        _file.close()
        _file = None
        path.unlink(missing_ok=True)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    limit = _limit(item)
    if limit <= 0:
        return (yield)
    record = _hang_file()
    record.seek(0)
    record.truncate()
    record.write(f"hang guard: killed after {limit:g} s: {item.nodeid}\n")
    record.flush()
    global _watchdog
    if _watchdog is None:
        _watchdog = _Watchdog()
    faulthandler.dump_traceback_later(limit, file=record)
    _watchdog.arm(limit)
    try:
        return (yield)
    finally:
        _watchdog.disarm()
        faulthandler.cancel_dump_traceback_later()


def killed(session):
    """(nodeid, path) for every process of this session the guard killed."""
    found = []
    for path in sorted(hang_dir().glob(f"{session}-*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "Timeout (" in text:
            found.append((text.split(": ", 1)[1].splitlines()[0], path))
    return found


def pytest_terminal_summary(terminalreporter, config):
    session = os.environ.get(SESSION_ENV)
    found = killed(session) if session else []
    if found:
        count = len(found)
        terminalreporter.write_line(
            f"hang guard: {count} test{'s' if count != 1 else ''} killed; stacks in:", red=True)
        for nodeid, path in found:
            terminalreporter.write_line(f"  {nodeid}  ->  {path}", red=True)
