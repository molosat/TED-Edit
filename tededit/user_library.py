"""The user library folder (Phase 8 P8-D5), Qt-free: where the prefab library
(prefabs.json, M5) and the target-mod profiles (profiles.json, M6) live, and
the rules every library file is written by.

A library file is read whole, changed and replaced under its lock file, so
another window's addition is never lost; a write stages a file of its own,
flushes, fsyncs and replaces. A file this build cannot read is never
rewritten (LibraryReadOnly)."""

from __future__ import annotations

import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ENV = "TEDEDIT_USER_LIBRARY"
LOCK_TIMEOUT_S = 10.0


class LibraryReadOnly(Exception):
    """The library file could not be read; it is never rewritten."""


def library_dir() -> Path:
    override = os.environ.get(ENV)
    if override:
        return Path(override)
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "tededit"
    return Path.home() / ".tededit"


def read_bytes(path: Path, *, attempts=25) -> bytes:
    """The file's bytes. A writer replacing it can deny a read for a moment
    on Windows (PermissionError while os.replace runs): retried briefly,
    so a healthy library never reads as unreadable."""
    for attempt in range(attempts):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.02)


@contextmanager
def locked(path: Path):
    """Hold the library's lock file (``<name>.lock``) for one read, modify
    and replace: an OS byte-range lock, released when the handle closes,
    so a process that dies leaves no stale lock. Raises OSError after
    LOCK_TIMEOUT_S."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a+b") as handle:
        deadline = time.monotonic() + LOCK_TIMEOUT_S
        while True:
            try:
                _lock(handle)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise OSError(f"{path.name} is being saved by another TED-Edit; try again") from None
                time.sleep(0.02)
        try:
            yield
        finally:
            _unlock(handle)


if os.name == "nt":
    import msvcrt

    def _lock(handle):
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(handle):
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(handle):
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle):
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` (UTF-8, as given: LF stays LF) to ``path``: stage in a
    file of this writer's own, flush, fsync, replace."""
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` the same way: never a partial file, and on
    any failure the old file keeps its bytes and no ``.part`` remains."""
    path = Path(path)
    part = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.part")
    try:
        with open(part, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
