"""tools/hang_watch.py: which processes count as a stale test run."""

import sys

import pytest

from tools.hang_watch import Proc, _started, stale

NOW = 100_000.0
OLD = NOW - 50 * 60
NEW = NOW - 5 * 60
LAUNCHER = r"C:\Python\Launcher\py.exe -3.12 -m pytest -q tests -n 4"
PYTHON = r"C:\Python312\python.exe -m pytest -q tests -n 4"
WORKER = r'C:\Python312\python.exe -u -c "import sys;exec(eval(sys.stdin.readline()))"'


def _pids(found):
    return [proc.pid for proc in found]


def test_an_old_run_is_listed_once_at_its_outermost_process():
    procs = [Proc(10, 1, OLD, LAUNCHER), Proc(11, 10, OLD, PYTHON), Proc(12, 11, OLD, WORKER)]
    assert _pids(stale(procs, NOW, 40)) == [10]


def test_a_young_run_is_not_listed():
    assert stale([Proc(10, 1, NEW, LAUNCHER), Proc(11, 10, NEW, PYTHON)], NOW, 40) == []


def test_a_natives_run_keeps_its_own_guard():
    # tools/run_natives.py's command line: one native file, killed by the runner's own --timeout
    cmd = r"C:\Python312\python.exe -m pytest -q -s -p no:cacheprovider tests/test_native_tools.py"
    assert stale([Proc(10, 1, OLD, cmd)], NOW, 40) == []


def test_the_watcher_never_lists_its_own_ancestry():
    # A watcher started from a pytest run (as these tests are) must not report it.
    procs = [Proc(10, 1, OLD, PYTHON), Proc(20, 10, NOW, "python tools/hang_watch.py")]
    assert stale(procs, NOW, 40, own_pid=20) == []
    assert _pids(stale(procs, NOW, 40)) == [10]


def test_other_processes_and_names_containing_pytest_text_are_ignored():
    procs = [Proc(10, 1, OLD, r"C:\Program Files\Git\usr\bin\bash.exe m8t.sh tests/test_ui_reference.py"),
             Proc(11, 1, OLD, "notepad.exe pytest_notes.txt")]
    assert stale(procs, NOW, 40) == []


def test_a_shell_wrapping_the_command_is_not_the_run():
    shell = (r'"C:\Program Files\Git\bin\bash.exe" -c "source snap.sh && eval '
             r"'py -3.12 -m pytest -q tests -n 4'" + '"')
    procs = [Proc(5, 1, OLD, shell), Proc(10, 5, OLD, LAUNCHER), Proc(11, 10, OLD, PYTHON)]
    assert _pids(stale(procs, NOW, 40)) == [10]


def test_a_pytest_executable_counts():
    assert _pids(stale([Proc(10, 1, OLD, r'"C:\venv\Scripts\pytest.exe" -q tests')], NOW, 40)) == [10]


def test_oldest_first():
    procs = [Proc(10, 1, OLD + 60, PYTHON), Proc(20, 1, OLD, PYTHON)]
    assert _pids(stale(procs, NOW, 40)) == [20, 10]


def test_cim_dates_parse():
    assert _started("/Date(1761786000000)/") == 1761786000.0
    assert _started(None) is None


@pytest.mark.skipif(sys.platform != "win32", reason="reads Windows processes")
def test_the_live_snapshot_sees_this_process():
    import os
    from tools.hang_watch import snapshot
    assert os.getpid() in {proc.pid for proc in snapshot()}


def test_a_command_line_with_a_control_character_is_read(monkeypatch):
    """A raw control character in some process's command line once crashed the
    watcher (strict JSON); the snapshot reads it and keeps going."""
    import subprocess
    from types import SimpleNamespace

    from tools import hang_watch

    out = '[{"ProcessId": 7, "ParentProcessId": 1, "CreationDate": "/Date(5000)/", "CommandLine": "a\tb\x01c"}]'
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert hang_watch.snapshot() == [Proc(7, 1, 5.0, "a\tb\x01c")]
