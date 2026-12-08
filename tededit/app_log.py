"""The session log: one file per run under %LOCALAPPDATA%/TED-Edit/logs holding Python logging,
uncaught Python errors, Qt warnings and native crash stacks, with the user's profile path shown as ~.
Also finds the logs of earlier sessions that died. Does not decide what to show the user (crash_report.py)."""

import faulthandler
import logging
import os
import platform
import sys
import threading
import types
from datetime import datetime
from pathlib import Path
from typing import TextIO

from PySide6 import __version__ as PYSIDE_VERSION
from PySide6.QtCore import QLockFile, QMessageLogContext, QtMsgType, qInstallMessageHandler, qVersion

from . import __version__

LOG_FOLDER_NAME = "logs"
SESSION_PREFIX = "session-"
# Older session logs beyond this many are deleted at startup.
KEPT_SESSION_LOGS = 10
HOME_PLACEHOLDER = "~"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# Qt's debug and info chatter is left out; its warnings and errors are worth a reader's time.
QT_MESSAGE_LEVELS: dict[QtMsgType, int] = {QtMsgType.QtWarningMsg: logging.WARNING,
                                           QtMsgType.QtCriticalMsg: logging.ERROR,
                                           QtMsgType.QtFatalMsg: logging.CRITICAL}

_LOG: logging.Logger = logging.getLogger(__name__)
# This process's session lock: held for the whole run, so a lock left behind means the run died.
_session_lock: QLockFile | None = None


def log_directory() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "TED-Edit" / LOG_FOLDER_NAME


def redact_home(text: str) -> str:
    """The text with the user's profile folder shown as ~, so a shared log does not carry their Windows user name."""
    home = str(Path.home())
    for spelling in (home, home.replace("\\", "/")):
        text = text.replace(spelling, HOME_PLACEHOLDER)
    return text


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact_home(super().format(record))


def find_crashed_session_logs() -> list[Path]:
    """The logs of earlier sessions that ended without a clean exit, oldest first. Their locks are
    removed, so each crash is found once. Call before start_session_log."""
    crashed: list[Path] = []
    for lock_path in sorted(log_directory().glob(f"{SESSION_PREFIX}*.lock")):
        lock = _lock_file(lock_path)
        if not lock.tryLock(0):
            # A live owner is another TED-Edit still running, not a crash; any other failure is logged.
            if lock.error() != QLockFile.LockError.LockFailedError:
                _LOG.warning("Cannot read the session lock %s: %s", lock_path, lock.error())
            continue
        lock.unlock()
        crashed.append(lock_path.with_suffix(".log"))
    return crashed


def start_session_log() -> Path:
    """Open this run's log, route logging, uncaught errors, Qt warnings and native crashes to it,
    and hold the session lock. Returns the log's path; raises OSError when the log cannot be created."""
    global _session_lock
    directory: Path = log_directory()
    directory.mkdir(parents=True, exist_ok=True)
    _delete_old_session_logs(directory)
    stem: str = f"{SESSION_PREFIX}{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    log_path: Path = directory / f"{stem}.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(_RedactingFormatter(LOG_FORMAT))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    lock: QLockFile = _lock_file(directory / f"{stem}.lock")
    if lock.tryLock(0):
        _session_lock = lock
    else:
        _LOG.error("Cannot hold the session lock %s: a crash of this session will not be reported", lock.fileName())
    stream: TextIO = handler.stream
    # faulthandler writes a native crash's stack straight to the file, with no Python code running.
    faulthandler.enable(stream)
    _install_error_hooks()
    _write_header()
    return log_path


def end_session_log() -> None:
    """Called on a clean exit: the next launch does not report this session as a crash."""
    global _session_lock
    _LOG.info("TED-Edit closed normally")
    if _session_lock is not None:
        _session_lock.unlock()
        _session_lock = None


def _lock_file(path: Path) -> QLockFile:
    lock = QLockFile(str(path))
    # Only a dead owner makes the lock stale; a long session is not stale.
    lock.setStaleLockTime(0)
    return lock


def _delete_old_session_logs(directory: Path) -> None:
    # The names start with the session's start time, so they sort oldest first.
    logs: list[Path] = sorted(directory.glob(f"{SESSION_PREFIX}*.log"))
    for old_log in logs[:-KEPT_SESSION_LOGS]:
        is_session_running: bool = old_log.with_suffix(".lock").exists()
        if is_session_running:
            continue
        try:
            old_log.unlink(missing_ok=True)
        except OSError as error:
            # Another process may hold it open; it goes at a later startup, and startup must not stop here.
            _LOG.warning("Cannot delete old log %s: %s", old_log, error)


def _install_error_hooks() -> None:
    sys.excepthook = _log_uncaught_exception
    threading.excepthook = _log_uncaught_thread_exception
    qInstallMessageHandler(_log_qt_message)


def _log_uncaught_exception(error_type: type[BaseException], error: BaseException,
                            trace: types.TracebackType | None) -> None:
    # PySide sends an exception raised in a slot here; the app keeps running, so it is an error, not a crash.
    _LOG.error("Uncaught exception", exc_info=(error_type, error, trace))


def _log_uncaught_thread_exception(hook_args: threading.ExceptHookArgs) -> None:
    _LOG.error("Uncaught exception in thread %s", hook_args.thread.name if hook_args.thread else "?",
               exc_info=(hook_args.exc_type, hook_args.exc_value, hook_args.exc_traceback))


def _log_qt_message(message_type: QtMsgType, _context: QMessageLogContext, message: str) -> None:
    level: int | None = QT_MESSAGE_LEVELS.get(message_type)
    if level is not None:
        logging.getLogger("qt").log(level, "%s", message)


def _write_header() -> None:
    frozen: str = "packaged" if getattr(sys, "frozen", False) else "source"
    _LOG.info("TED-Edit %s (%s) on %s; Python %s, Qt %s, PySide %s", __version__, frozen, platform.platform(),
              platform.python_version(), qVersion(), PYSIDE_VERSION)
