"""Crash-recovery copies of unsaved maps, kept outside the map's folder.

Each window session owns ``<id>.ted`` (the staged map bytes), ``<id>.json``
(the map's own path and lighting state) and ``<id>.lock`` in the autosave
folder. The lock is held while the session runs, so a later launch treats a
copy as orphaned, and offers to recover it, only when its owner has exited
without removing it: a crash, a kill or a power loss.
"""

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QLockFile, QStandardPaths

from . import kernel

DIRECTORY_ENV = "TEDEDIT_AUTOSAVE_DIR"


def default_directory() -> Path:
    override = os.environ.get(DIRECTORY_ENV)
    if override:
        return Path(override)
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(base) / "TED-Edit" / "autosave"


def _lock(path: Path) -> QLockFile:
    lock = QLockFile(str(path))
    # Only a dead owner makes a lock stale; a long session is not stale.
    lock.setStaleLockTime(0)
    return lock


def _write_json(path: Path, value) -> None:
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=1)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(part, path)


@dataclass
class Orphan:
    """A copy left by a session that did not exit cleanly; holds its lock."""
    ident: str
    data_path: Path
    map_path: Path | None
    lighting_stale: bool
    saved_at: str
    lock: QLockFile
    source_digest: str | None = None

    @property
    def saved_at_local(self) -> str:
        try:
            return datetime.fromisoformat(self.saved_at).astimezone().strftime("%Y-%m-%d %H:%M")
        except ValueError:
            return self.saved_at

    @property
    def name(self) -> str:
        return self.map_path.name if self.map_path is not None else "Untitled map"

    def read(self) -> bytes:
        return self.data_path.read_bytes()

    def discard(self) -> None:
        for path in (self.data_path, self.data_path.with_suffix(".json")):
            path.unlink(missing_ok=True)
        self.release()

    def release(self) -> None:
        if self.lock.isLocked():
            self.lock.unlock()


class AutosaveStore:
    def __init__(self, directory: Path | None = None):
        self.directory = Path(directory) if directory is not None else default_directory()
        self.ident = uuid.uuid4().hex
        self._lock = None

    @property
    def data_path(self) -> Path:
        return self.directory / f"{self.ident}.ted"

    @property
    def meta_path(self) -> Path:
        return self.directory / f"{self.ident}.json"

    def exists(self) -> bool:
        return self.data_path.exists()

    def _acquire(self) -> None:
        if self._lock is not None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        lock = _lock(self.directory / f"{self.ident}.lock")
        if not lock.tryLock(0):
            raise OSError(f"cannot lock the autosave session ({lock.error().name})")
        self._lock = lock

    def write(self, staged: bytes, map_path: Path | None, *, lighting_stale: bool = False,
              source_digest: str | None = None) -> Path:
        """Install the staged bytes with the kernel's atomic replacement.

        ``source_digest`` identifies the file state the edits started from, so
        that recovery can tell whether the map changed on disk since.
        """
        self._acquire()
        _write_json(self.meta_path, {
            "map_path": None if map_path is None else str(map_path),
            "source_sha256": source_digest,
            "lighting_stale": bool(lighting_stale),
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        kernel.install_document(self.data_path, staged, backup=False)
        return self.data_path

    def clear(self) -> None:
        """Remove this session's copy; it is no longer needed."""
        for path in (self.data_path, self.meta_path):
            path.unlink(missing_ok=True)

    def close(self) -> None:
        self.clear()
        if self._lock is not None:
            self._lock.unlock()
            self._lock = None

    def orphans(self) -> list[Orphan]:
        """Copies whose session is gone, newest first, each locked for this caller."""
        found = []
        if not self.directory.is_dir():
            return found
        for data_path in self.directory.glob("*.ted"):
            ident = data_path.stem
            if ident == self.ident:
                continue
            lock = _lock(self.directory / f"{ident}.lock")
            if not lock.tryLock(0):
                continue
            map_path, stale, saved_at, digest = None, False, "", None
            try:
                meta = json.loads(data_path.with_suffix(".json").read_text(encoding="utf-8"))
                map_path = Path(meta["map_path"]) if meta.get("map_path") else None
                stale = bool(meta.get("lighting_stale"))
                saved_at = str(meta.get("saved_at", ""))
                digest = meta.get("source_sha256") or None
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
            if not data_path.exists():
                lock.unlock()
                continue
            if not saved_at:
                saved_at = datetime.fromtimestamp(data_path.stat().st_mtime, timezone.utc).isoformat(
                    timespec="seconds")
            found.append(Orphan(ident, data_path, map_path, stale, saved_at, lock, digest))
        found.sort(key=lambda orphan: orphan.data_path.stat().st_mtime, reverse=True)
        return found
