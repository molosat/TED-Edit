"""The crash log: a native crash in the windowed app leaves its Python stack in crash.log."""

import os
import subprocess
import sys
from pathlib import Path

from tededit import crash_log

# SEM_NOGPFAULTERRORBOX: the crashing child must not queue a Windows error dialog.
CRASH_AFTER_ENABLING: str = ("import ctypes, faulthandler, sys; "
                             "sys.platform == 'win32' and ctypes.windll.kernel32.SetErrorMode(0x0002); "
                             "from tededit import crash_log; crash_log.enable_crash_log(); "
                             "faulthandler._sigsegv()")
ENABLE_ONLY: str = "from tededit import crash_log; crash_log.enable_crash_log()"
SUBPROCESS_TIMEOUT_SECONDS = 60


def test_a_native_crash_is_written_to_the_crash_log(tmp_path: Path) -> None:
    environment: dict[str, str] = {**os.environ, "LOCALAPPDATA": str(tmp_path)}
    subprocess.run([sys.executable, "-c", CRASH_AFTER_ENABLING], env=environment,
                   timeout=SUBPROCESS_TIMEOUT_SECONDS, cwd=Path(crash_log.__file__).parents[1])

    text: str = (tmp_path / "TED-Edit" / crash_log.CRASH_LOG_NAME).read_text(encoding="utf-8", errors="replace")
    assert "TED-Edit started" in text
    assert "Fatal Python error" in text or "Windows fatal exception" in text


def test_an_oversized_log_starts_over(tmp_path: Path) -> None:
    path: Path = tmp_path / "TED-Edit" / crash_log.CRASH_LOG_NAME
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * (crash_log.CRASH_LOG_MAX_BYTES + 1))

    # In a child: enabling the log in this process would take over pytest's own fault handler.
    environment: dict[str, str] = {**os.environ, "LOCALAPPDATA": str(tmp_path)}
    subprocess.run([sys.executable, "-c", ENABLE_ONLY], env=environment, check=True,
                   timeout=SUBPROCESS_TIMEOUT_SECONDS, cwd=Path(crash_log.__file__).parents[1])

    assert path.stat().st_size < crash_log.CRASH_LOG_MAX_BYTES
