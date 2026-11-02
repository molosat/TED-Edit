"""xdist worker deaths leave evidence (tests/worker_deaths.py): a worker that
dies mid-test (a native exit, a crash, an allocation failure) is named with
its test, exit code, free memory and the output that test had written,
instead of only "node down: Not properly terminated"."""

import ctypes
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from _pytest import capture

import worker_deaths

TESTS = Path(__file__).resolve().parent

VICTIMS = textwrap.dedent("""
    import faulthandler
    import os
    import sys

    def test_quick():
        pass

    def test_exits_from_native_code():
        print("STDOUT-BEFORE-DEATH")
        sys.stdout.flush()
        os.write(2, b"STDERR-BEFORE-DEATH\\n")      # as OpenBLAS reports its allocation failure
        os._exit(7)

    def test_crashes():
        os.write(2, b"STDERR-BEFORE-CRASH\\n")
        faulthandler._read_null()                    # a real access violation (_sigsegv only raises SIGSEGV)

    def test_quick_too():
        pass
    """)


def _run(tmp_path, *extra, hangs=None, plugins=("hang_guard", "worker_deaths"), **env):
    (tmp_path / "test_victim.py").write_text(VICTIMS, encoding="utf-8")
    hangs = hangs or tmp_path / "hangs"
    env = dict(os.environ, PYTHONPATH=str(TESTS), TEDEDIT_TEST_HANG_DIR=str(hangs), **env)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *(arg for name in plugins for arg in ("-p", name)),
         "--rootdir", str(tmp_path), *extra, str(tmp_path / "test_victim.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    return done, hangs


def test_a_dead_worker_is_named_with_its_test_exit_code_memory_and_output(tmp_path):
    done, hangs = _run(tmp_path, "-n", "2")
    out = done.stdout + done.stderr
    assert done.returncode == 1, out
    assert "2 passed" in out and "2 failed" in out
    assert "worker deaths: 2" in out, out
    exits = next(line for line in out.splitlines() if "test_victim.py::test_exits_from_native_code" in line
                 and "exit code" in line)
    crash = next(line for line in out.splitlines() if "test_victim.py::test_crashes" in line and "exit code" in line)
    if sys.platform == "win32":
        assert "exit code 7" in exits
        assert "0xC0000005 (access violation)" in crash
    else:
        assert "exit code not read on this platform" in exits
    (log,) = hangs.glob("*-deaths.txt")
    assert str(log) in out
    text = log.read_text(encoding="utf-8")
    # The output each test wrote before its worker died, which pytest's
    # capture file used to take with it.
    entries = text.split("=== ")[1:]
    death, crashed = (next(entry for entry in entries if f"running test_victim.py::{name}\n" in entry)
                      for name in ("test_exits_from_native_code", "test_crashes"))
    assert "STDOUT-BEFORE-DEATH" in death and "STDERR-BEFORE-DEATH" in death
    assert "STDERR-BEFORE-CRASH" in crashed
    assert "free memory" in text
    # Only the deaths log stays: the dead workers' files are folded into it.
    assert [path.name for path in hangs.iterdir()] == [log.name]


def test_a_clean_xdist_run_leaves_nothing(tmp_path):
    done, hangs = _run(tmp_path, "-n", "2", "-k", "quick")
    out = done.stdout + done.stderr
    assert done.returncode == 0, out
    assert "worker deaths" not in out
    assert not hangs.exists() or list(hangs.iterdir()) == []


def test_a_run_without_workers_is_unchanged(tmp_path):
    done, hangs = _run(tmp_path, "-k", "quick")
    assert done.returncode == 0, done.stdout + done.stderr
    assert not hangs.exists() or list(hangs.iterdir()) == []


def test_an_unusable_folder_leaves_the_run_as_it_would_be_without_the_plugin(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the folder should be", encoding="utf-8")
    done, _ = _run(tmp_path, "-n", "2", hangs=blocked / "hangs", plugins=("worker_deaths",),
                   TEDEDIT_HANG_SESSION="blocked")
    out = done.stdout + done.stderr
    assert done.returncode == 1, out
    assert "2 passed" in out and "2 failed" in out
    assert "INTERNALERROR" not in out and "Traceback" not in out, out
    assert "worker death evidence not kept" in out


class _Capture:
    """pytest's global capture as the plugin finds it, on fds 1 and 2."""

    def __init__(self, active):
        self.multi = capture.MultiCapture(in_=None, out=capture.FDCapture(1), err=capture.FDCapture(2))
        self.multi.start_capturing()
        if not active:
            self.multi.suspend_capturing()
        self.streams = (self.multi.out.tmpfile, self.multi.err.tmpfile)

    def states(self):
        return self.multi._state, self.multi.out._state, self.multi.err._state

    def written(self):
        self.multi.resume_capturing()
        os.write(1, b"OUT-AFTER\n")
        os.write(2, b"ERR-AFTER\n")
        return self.multi.readouterr()

    def stop(self):
        self.multi.stop_capturing()


@pytest.mark.parametrize("active", [True, False], ids=["capturing", "suspended"])
def test_the_capture_keeps_its_streams_and_state(tmp_path, active):
    captured = _Capture(active)
    try:
        if active:
            os.write(1, b"OUT-BEFORE\n")
        states = captured.states()
        assert worker_deaths._keep_capture(captured.multi, tmp_path / "w") == ""
        # The same file objects, still open (sys.stdout is one while capturing), in the same state.
        assert (captured.multi.out.tmpfile, captured.multi.err.tmpfile) == captured.streams
        assert not any(stream.closed for stream in captured.streams)
        assert captured.states() == states
        if active:
            os.write(1, b"OUT-WHILE\n")
        out = (tmp_path / "w.out").read_text(encoding="utf-8")
        assert out == ("OUT-BEFORE\nOUT-WHILE\n" if active else "")
        text = captured.written()
        assert text.out == out + "OUT-AFTER\n" and text.err == "ERR-AFTER\n"
    finally:
        captured.stop()


@pytest.mark.parametrize("failure", ["open", "read", "write", "move", "restore"])
def test_a_failed_capture_move_moves_nothing(tmp_path, monkeypatch, failure):
    """Whatever step fails, every descriptor and offset is put back (a step
    that fails while putting back does not stop the others), and every
    descriptor the move made is closed."""
    real = {name: getattr(os, name) for name in ("open", "read", "write", "dup", "dup2", "close")}
    made, closed, calls = [], [], {"read": 0, "write": 0, "dup2": 0}

    def opening(*args, **kwargs):
        made.append(real["open"](*args, **kwargs))
        return made[-1]

    def duplicating(fd):
        made.append(real["dup"](fd))
        return made[-1]

    def closing(fd):
        closed.append(fd)
        return real["close"](fd)

    def failing(name, nth):
        def call(*args, **kwargs):
            calls[name] += 1
            if calls[name] in nth:
                raise OSError(f"{name} failed")
            return real[name](*args, **kwargs)
        return call
    captured = _Capture(active=True)
    try:
        if failure == "open":
            (tmp_path / "w.err").mkdir()         # the second file cannot be opened
        os.write(1, b"OUT-BEFORE\n")
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", opening)
            patch.setattr(os, "dup", duplicating)
            patch.setattr(os, "close", closing)
            if failure in ("read", "write"):     # stdout's copy fails after the old offset moved to 0
                patch.setattr(os, failure, failing(failure, {1}))
            elif failure == "move":              # stdout's two descriptors move, then stderr's first fails
                patch.setattr(os, "dup2", failing("dup2", {3}))
            elif failure == "restore":           # ... and putting stderr's back fails too
                patch.setattr(os, "dup2", failing("dup2", {3, 4}))
            with pytest.raises(OSError):
                worker_deaths._keep_capture(captured.multi, tmp_path / "w")
        assert made and set(made) <= set(closed)
        assert not (tmp_path / "w.out").exists()
        os.write(1, b"OUT-WHILE\n")
        assert captured.written().out == "OUT-BEFORE\nOUT-WHILE\nOUT-AFTER\n"
    finally:
        captured.stop()


def test_the_tail_read_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_deaths, "KEPT", 8)
    sizes = []

    class Recording:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()

        def seek(self, *args):
            return self.file.seek(*args)

        def read(self, size=-1):
            sizes.append(size)
            return self.file.read(size)
    monkeypatch.setattr(worker_deaths, "open", lambda *args: Recording(open(*args)), raising=False)
    path = tmp_path / "noisy.err"
    path.write_bytes(b"0123456789abcdef")
    assert worker_deaths._read(path) == "[...]89abcdef"
    path.write_bytes(b"short")
    assert worker_deaths._read(path) == "short"
    assert sizes and all(0 <= size <= 8 for size in sizes)


@pytest.fixture
def controller(tmp_path, monkeypatch):
    """The controller's tracking, empty, with its folder in tmp_path; the
    worker it returns stands for this process (alive, so waits are short)."""
    monkeypatch.setenv("TEDEDIT_TEST_HANG_DIR", str(tmp_path))
    monkeypatch.setenv("TEDEDIT_HANG_SESSION", "t")
    monkeypatch.setattr(worker_deaths, "WAIT", 0.01)
    monkeypatch.setattr(worker_deaths, "_workers", {})
    monkeypatch.setattr(worker_deaths, "_deaths", [])
    monkeypatch.setattr(worker_deaths, "_config", None)
    monkeypatch.setattr(worker_deaths, "_record", None)   # an xdist worker running this keeps its own
    worker = worker_deaths._Worker(tmp_path / f"t-gw1-{os.getpid()}", os.getpid())
    for path, text in zip(worker.files(), ("running test_victim.py::test_dies\n", "STDOUT-KEPT\n", "")):
        path.write_text(text, encoding="utf-8")
    worker_deaths._workers["gw1"] = worker
    yield worker
    worker.close()


NODE = SimpleNamespace(gateway=SimpleNamespace(id="gw1"))


def test_workers_still_tracked_at_the_end_have_their_files_removed(controller):
    # One that never reached node down (xdist's internal-error path).
    worker_deaths.pytest_unconfigure(None)
    assert worker_deaths._workers == {}
    assert not any(path.exists() for path in controller.files())
    assert controller.handle is None


def test_a_death_that_cannot_be_written_stays_tracked_until_it_is(controller, tmp_path):
    (tmp_path / "t-deaths.txt").mkdir()          # the deaths file cannot be opened
    worker_deaths.pytest_testnodedown(NODE, "Not properly terminated")
    assert worker_deaths._workers == {"gw1": controller}
    assert all(path.exists() for path in controller.files())
    (tmp_path / "t-deaths.txt").rmdir()
    worker_deaths.pytest_unconfigure(None)
    assert worker_deaths._workers == {}
    assert not any(path.exists() for path in controller.files())
    text = (tmp_path / "t-deaths.txt").read_text(encoding="utf-8")
    assert "running test_victim.py::test_dies" in text and "STDOUT-KEPT" in text


def test_files_that_cannot_go_yet_stay_tracked_until_they_do(controller, monkeypatch):
    unlink, refusals = Path.unlink, []

    def refusing(path, missing_ok=False):
        if len(refusals) < 20:                   # every retry of the first file
            refusals.append(path)
            raise PermissionError("in use")
        return unlink(path, missing_ok=missing_ok)
    monkeypatch.setattr(worker_deaths.time, "sleep", lambda seconds: None)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", refusing)
        worker_deaths.pytest_testnodedown(NODE, "Not properly terminated")
    assert worker_deaths._workers == {"gw1": controller}
    worker_deaths.pytest_unconfigure(None)
    assert worker_deaths._workers == {}
    assert not any(path.exists() for path in controller.files())


@pytest.mark.skipif(sys.platform != "win32", reason="process handles are opened on Windows only")
def test_a_failing_handle_close_is_contained(controller, monkeypatch):
    assert controller.handle is not None
    handle = controller.handle

    def failing(handle):
        raise OSError("CloseHandle failed")
    close = ctypes.windll.kernel32.CloseHandle
    monkeypatch.setattr(ctypes.windll.kernel32, "CloseHandle", failing)
    worker_deaths.pytest_unconfigure(None)
    assert worker_deaths._workers == {}
    assert not any(path.exists() for path in controller.files())
    close(handle)


@pytest.mark.skipif(sys.platform != "win32", reason="process handles are opened on Windows only")
@pytest.mark.parametrize("when", ["node down", "unconfigure"])
def test_a_failing_wait_still_writes_the_death_and_removes_the_files(controller, monkeypatch, tmp_path, when):
    def failing(handle, milliseconds):
        raise OSError("WaitForSingleObject failed")
    if when == "unconfigure":
        (tmp_path / "t-deaths.txt").mkdir()      # node down cannot write it; unconfigure waits again
        worker_deaths.pytest_testnodedown(NODE, "Not properly terminated")
        (tmp_path / "t-deaths.txt").rmdir()
    monkeypatch.setattr(ctypes.windll.kernel32, "WaitForSingleObject", failing)
    if when == "node down":
        worker_deaths.pytest_testnodedown(NODE, "Not properly terminated")
    worker_deaths.pytest_unconfigure(None)
    assert worker_deaths._workers == {}
    assert not any(path.exists() for path in controller.files())
    text = (tmp_path / "t-deaths.txt").read_text(encoding="utf-8")
    assert "running test_victim.py::test_dies" in text
    if when == "node down":
        assert "exit code unknown" in text
