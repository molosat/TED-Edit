"""The session log: a native crash or an uncaught error lands in this run's log, the profile path
is redacted, a session that died is found at the next launch, and old logs are pruned. Each run
happens in a child process, so the hooks never take over pytest's own."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tededit import app_log

# SEM_NOGPFAULTERRORBOX: the crashing child must not queue a Windows error dialog.
SEM_NOGPFAULTERRORBOX = 0x0002
START: str = "from tededit import app_log; app_log.start_session_log(); "
NATIVE_CRASH: str = (f"import ctypes, faulthandler, sys; "
                     f"sys.platform == 'win32' and ctypes.windll.kernel32.SetErrorMode({SEM_NOGPFAULTERRORBOX}); "
                     f"{START}faulthandler._sigsegv()")
UNCAUGHT_ERROR: str = (f"import sys; from pathlib import Path; {START}"
                       "sys.excepthook(*(lambda e: (type(e), e, e.__traceback__))("
                       "ValueError(f'broken map at {Path.home()}/maps/x.ted'))); app_log.end_session_log()")
CLEAN_EXIT: str = f"{START}app_log.end_session_log()"
SUBPROCESS_TIMEOUT_SECONDS = 60


@pytest.fixture
def local_app_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    return tmp_path


def _run_child(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], env=dict(os.environ), timeout=SUBPROCESS_TIMEOUT_SECONDS,
                   cwd=Path(app_log.__file__).parents[1])


def _only_log() -> str:
    logs: list[Path] = sorted(app_log.log_directory().glob(f"{app_log.SESSION_PREFIX}*.log"))
    assert len(logs) == 1, logs
    return logs[0].read_text(encoding="utf-8", errors="replace")


def test_a_native_crash_is_in_the_log_and_found_at_the_next_launch(local_app_data: Path) -> None:
    _run_child(NATIVE_CRASH)

    crashed: list[Path] = app_log.find_crashed_session_logs()

    assert len(crashed) == 1
    text: str = crashed[0].read_text(encoding="utf-8", errors="replace")
    assert "TED-Edit" in text and "Python" in text
    assert "Fatal Python error" in text or "Windows fatal exception" in text
    # Found once: the next launch does not report it again.
    assert app_log.find_crashed_session_logs() == []


def test_a_clean_exit_is_not_a_crash(local_app_data: Path) -> None:
    _run_child(CLEAN_EXIT)

    assert app_log.find_crashed_session_logs() == []
    assert "closed normally" in _only_log()


def test_an_uncaught_error_is_logged_with_the_profile_path_redacted(local_app_data: Path) -> None:
    _run_child(UNCAUGHT_ERROR)

    text: str = _only_log()
    assert "Uncaught exception" in text and "ValueError" in text
    assert f"broken map at {app_log.HOME_PLACEHOLDER}/maps/x.ted" in text
    assert str(Path.home()) not in text


def test_old_session_logs_are_pruned(local_app_data: Path) -> None:
    directory: Path = app_log.log_directory()
    directory.mkdir(parents=True)
    old_count: int = app_log.KEPT_SESSION_LOGS + 2
    for index in range(old_count):
        (directory / f"{app_log.SESSION_PREFIX}20260101-0000{index:02d}-1.log").write_text("old", encoding="utf-8")

    _run_child(CLEAN_EXIT)

    remaining: list[str] = sorted(path.name for path in directory.glob("*.log"))
    assert f"{app_log.SESSION_PREFIX}20260101-000000-1.log" not in remaining
    assert f"{app_log.SESSION_PREFIX}20260101-000001-1.log" not in remaining
    assert len(remaining) == app_log.KEPT_SESSION_LOGS + 1
