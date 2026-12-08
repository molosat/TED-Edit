"""Sends Python's fault dump (the stack of a native crash) to %LOCALAPPDATA%/TED-Edit/crash.log,
because the windowed build has no console to print it to. Does not log handled errors."""

import faulthandler
import os
from datetime import datetime
from pathlib import Path
from typing import TextIO

CRASH_LOG_NAME = "crash.log"
# Each launch appends one line; past this size the log starts over.
CRASH_LOG_MAX_BYTES = 1_000_000


def crash_log_path() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "TED-Edit" / CRASH_LOG_NAME


def enable_crash_log() -> None:
    """Start this launch's entry in the log and route fatal errors to it for the life of the process."""
    path: Path = crash_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    is_oversized: bool = path.is_file() and path.stat().st_size > CRASH_LOG_MAX_BYTES
    # faulthandler writes to the file descriptor at crash time and keeps the stream alive itself.
    stream: TextIO = open(path, "w" if is_oversized else "a", encoding="utf-8")
    stream.write(f"--- TED-Edit started {datetime.now().isoformat(timespec='seconds')}, pid {os.getpid()}\n")
    stream.flush()
    faulthandler.enable(stream)
