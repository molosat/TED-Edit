"""The user library folder (Phase 8 P8-D5), Qt-free: where the prefab library
(prefabs.json, M5), the target-mod profiles (profiles.json, M6) and the other
kinds live, and the rules every library file is read and written by
(``LibraryFile``, M13).

A library file is read whole, changed and replaced under its lock file, so
another window's addition is never lost; a write stages a file of its own,
flushes, fsyncs and replaces. A file this build cannot read is never
rewritten (LibraryReadOnly)."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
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


# The one library-file reader and writer (M13 Decision 1). Every kind
# (prefabs, profiles, brush presets, favourites, auto-paint rule sets,
# snippets) declares a LibraryFile; its load, write, update and save are
# these, so the rules above hold in one place.

class Newer(ValueError):
    """The file's format is newer than this build reads."""


def check_format(data, fmt: int) -> None:
    """The one format test, run before a kind looks at its lists: ``data``
    is a JSON object whose ``format`` is an integer of at least 1 (not a
    bool) and at most ``fmt``. Raises ValueError, or Newer past ``fmt``."""
    if not isinstance(data, dict):
        raise ValueError("not a library")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("format")
    if version > fmt:
        raise Newer()


@dataclass(frozen=True)
class LibraryFile:
    """One kind of user library file: its name, the noun its reasons use
    ("fix or move it to save {noun}"), its parse (``from_json``, raising
    ValueError or Newer for a file-level fault) and dump (``to_json``), and
    its empty and read-only libraries."""
    file_name: str
    noun: str
    parse: Callable
    dump: Callable
    empty: Callable
    read_only: Callable

    def path(self, path=None) -> Path:
        return Path(path) if path is not None else library_dir() / self.file_name

    def signature(self, path=None) -> tuple[int, int] | None:
        """(``st_mtime_ns``, ``st_size``), None when the file is missing: a
        reader compares it with its last read to see another window's save."""
        try:
            stat = self.path(path).stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def load(self, path=None):
        """(library, messages) from the file. A missing file is empty and
        writable; an unreadable, unparsable or newer one is read-only with
        its reason. Never raises for the file's content."""
        path = self.path(path)
        unreadable = f"{path.name} could not be read; fix or move it to save {self.noun}"
        try:
            raw = read_bytes(path)
        except FileNotFoundError:
            return self.empty(), ()
        except OSError:
            return self.read_only(unreadable), (unreadable,)
        try:
            return self.parse(json.loads(raw.decode("utf-8")))
        except Newer:
            reason = f"{path.name} was written by a newer TED-Edit"
        except (ValueError, UnicodeDecodeError, RecursionError):
            reason = unreadable
        return self.read_only(reason), (reason,)

    def write(self, path, library) -> None:
        atomic_write_text(Path(path), json.dumps(self.dump(library), indent=1) + "\n")

    def _current(self, path):
        current, _ = self.load(path)
        if not current.writable:
            raise LibraryReadOnly(current.reason)
        return current

    def update(self, change, path=None):
        """Apply ``change(library) -> library or None`` to the file as it is
        now and write the result, all under its lock. None when ``change``
        declined; LibraryReadOnly when the file, or the library ``change``
        returned, must not be written (the file is then untouched)."""
        path = self.path(path)
        with locked(path):
            updated = change(self._current(path))
            if updated is None:
                return None
            if not updated.writable:
                raise LibraryReadOnly(updated.reason)
            self.write(path, updated)
            return updated

    def save(self, library, path=None, *, check=None) -> None:
        """Write ``library`` under the file's lock. LibraryReadOnly when it,
        or the file on disk now, must not be rewritten; ``check(current)``
        runs under the lock before the write and may raise to refuse it.
        The file is untouched on any refusal."""
        path = self.path(path)
        if not library.writable:
            raise LibraryReadOnly(library.reason)
        with locked(path):
            current = self._current(path)
            if check is not None:
                check(current)
            self.write(path, library)
