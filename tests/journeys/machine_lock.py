"""The machine lock the display-using sessions share (%PUBLIC%\\Documents\\TED-Edit\\runner-locks\\MACHINE_BUSY, a folder
holding an owner file, taken with mkdir), and keeping the display awake while journeys record.
It reads, takes and releases the lock; it judges nothing (preflight.py reports a held lock).

A hard kill of the supervisor leaves the lock behind. Our owner line names the supervisor's
process id, so a later run can tell a lock of ours whose process is dead and remove it."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .identity_scan import redact_identities

_PUBLIC_PROFILE = Path(os.environ.get("PUBLIC") or (Path(os.environ.get("SystemDrive", "C:") + "/") / "Users" / "Public"))
MACHINE_LOCK_PATH = _PUBLIC_PROFILE / "Documents" / "TED-Edit" / "runner-locks" / "MACHINE_BUSY"
LOCK_OWNER_FILE_NAME = "owner"
LOCK_OWNER_MAX_CHARS = 200
UNNAMED_OWNER = "an unnamed owner"
OUR_OWNER_PREFIX = "TED-Edit journeys"
OUR_OWNER_PATTERN = re.compile(rf"^{OUR_OWNER_PREFIX} \(tests\.journeys supervisor, pid (\d+)\), started (\S+)")
# Keep the system and the display awake while set (SetThreadExecutionState flags).
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
# OpenProcess's error for a process id no process has. Any other failure (access denied, as
# for a sandboxed or restricted-token peer) leaves the process possibly alive.
ERROR_INVALID_PARAMETER = 87
# FILETIME counts 100 ns intervals from 1601-01-01 UTC.
FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=UTC)
FILETIME_INTERVALS_PER_MICROSECOND = 10
# The owner line's start time is whole seconds and written after the process started.
OWNER_START_TOLERANCE = timedelta(seconds=1)

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
_kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
_kernel32.SetThreadExecutionState.restype = wintypes.DWORD
_kernel32.SetThreadExecutionState.argtypes = (wintypes.DWORD,)
_kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE, *(ctypes.POINTER(wintypes.FILETIME),) * 4)


def our_owner_line() -> str:
    started: str = datetime.now(UTC).isoformat(timespec="seconds")
    return f"{OUR_OWNER_PREFIX} (tests.journeys supervisor, pid {os.getpid()}), started {started}"


class MachineLockHeld(Exception):
    """Someone else took the lock between the preflight check and our mkdir."""


@contextmanager
def held_machine_lock() -> Iterator[None]:
    """Take the lock for the run and always remove it after. Raises MachineLockHeld if
    someone holds it."""
    MACHINE_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        MACHINE_LOCK_PATH.mkdir()
    except FileExistsError as exc:
        raise MachineLockHeld(f"machine lock held by {read_lock_owner(MACHINE_LOCK_PATH)}") from exc
    try:
        (MACHINE_LOCK_PATH / LOCK_OWNER_FILE_NAME).write_text(our_owner_line() + "\n", encoding="utf-8")
        yield
    finally:
        shutil.rmtree(MACHINE_LOCK_PATH)


def read_lock_owner(lock_path: Path) -> str:
    """The first line of the lock's owner text, identities redacted (it is printed): the file
    itself, or the owner file inside the folder (any file there if it has none)."""
    owner_file: Path | None = lock_path
    if lock_path.is_dir():
        named_owner: Path = lock_path / LOCK_OWNER_FILE_NAME
        files: list[Path] = sorted(path for path in lock_path.iterdir() if path.is_file())
        owner_file = named_owner if named_owner.is_file() else (files[0] if files else None)
    if owner_file is None:
        return UNNAMED_OWNER
    lines: list[str] = owner_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return redact_identities(lines[0][:LOCK_OWNER_MAX_CHARS]) if lines else UNNAMED_OWNER


def find_dead_owner_pid(owner: str) -> int | None:
    """The process id in an owner line of ours whose process has ended; None for any other
    owner, or ours while it still runs. A live process created after the lock was taken
    reuses the pid: the owner is dead."""
    match: re.Match[str] | None = OUR_OWNER_PATTERN.match(owner)
    if match is None:
        return None
    pid: int = int(match.group(1))
    try:
        lock_started: datetime = datetime.fromisoformat(match.group(2))
    except ValueError:
        return None  # a garbled start time cannot prove the owner dead: the lock stays, as another owner's would
    return None if is_process_alive(pid, created_by=lock_started + OWNER_START_TOLERANCE) else pid


def remove_stale_own_lock() -> str | None:
    """Remove the lock if a TED-Edit journeys run that has since died left it; returns the line
    saying so, or None if there was nothing to remove. Other owners' locks are never touched."""
    if not MACHINE_LOCK_PATH.exists():
        return None
    dead_pid: int | None = find_dead_owner_pid(read_lock_owner(MACHINE_LOCK_PATH))
    if dead_pid is None:
        return None
    shutil.rmtree(MACHINE_LOCK_PATH)  # ours: always a folder (held_machine_lock)
    return f"removed a stale lock from a dead TED-Edit journeys run (pid {dead_pid})"


def is_process_alive(pid: int, created_by: datetime | None = None) -> bool:
    """Whether process ``pid`` runs and, given ``created_by``, was created no later than that."""
    process_handle: int | None = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not process_handle:
        return ctypes.get_last_error() != ERROR_INVALID_PARAMETER
    try:
        exit_code = wintypes.DWORD()
        if not _kernel32.GetExitCodeProcess(process_handle, ctypes.byref(exit_code)):
            raise OSError(f"GetExitCodeProcess({pid}) failed (error {ctypes.get_last_error()})")
        if exit_code.value != STILL_ACTIVE:
            return False
        return created_by is None or read_creation_time(process_handle) <= created_by
    finally:
        _kernel32.CloseHandle(process_handle)


def read_creation_time(process_handle: int) -> datetime:
    creation, exit_time, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
    if not _kernel32.GetProcessTimes(process_handle, ctypes.byref(creation), ctypes.byref(exit_time),
                                     ctypes.byref(kernel_time), ctypes.byref(user_time)):
        raise OSError(f"GetProcessTimes failed (error {ctypes.get_last_error()})")
    intervals: int = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
    return FILETIME_EPOCH + timedelta(microseconds=intervals // FILETIME_INTERVALS_PER_MICROSECOND)


@contextmanager
def display_kept_awake() -> Iterator[None]:
    """Ask Windows not to sleep or turn the display off while journeys record."""
    _kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    try:
        yield
    finally:
        _kernel32.SetThreadExecutionState(ES_CONTINUOUS)
