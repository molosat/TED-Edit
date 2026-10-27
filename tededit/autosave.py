"""Crash-recovery copies of unsaved maps, kept outside the map's folder.

Each window session owns ``<id>.ted`` (the staged map bytes), ``<id>.json``
(the map's own path, lighting state and sidecar) and ``<id>.lock`` in the
autosave folder. The metadata names the SHA-256 of the map bytes it belongs
to.

The invariant: whenever ``<id>.ted`` exists and ``<id>.json`` or
``<id>.prev.json`` is the metadata of exactly those bytes, that stays true
at every step of every write, failed or interrupted ones included. No write
changes a metadata file until it has positively established, from the files
on disk read in that same write, which file matches the installed bytes (or
that none does): ``write`` hashes the installed copy and reads both metadata
files every time. A metadata file that does not parse matches no bytes, a
known state: it is never moved to ``<id>.prev.json`` and may be replaced.
A read that cannot complete (an OSError other than a missing file, such as
a sharing violation) is unknown and raises ``AutosaveDeferred`` before
anything is changed, so that cycle leaves the disk as it was and the next
one retries.
The current metadata moves to ``<id>.prev.json`` only when it is the match;
when the previous file is the match it stays; the previous file is removed
only after the new bytes are installed. Recovery takes the file that
matches.

The lock is held while the session runs, so a later launch treats a copy as
orphaned, and offers to recover it, only when its owner has exited without
removing it: a crash, a kill or a power loss.
"""

import hashlib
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
    # The map sidecar's JSON at the autosave (P8-D4), None when not stored.
    map_sidecar: dict | None = None
    # The digest of the bytes the metadata holding map_sidecar names (None:
    # legacy metadata). Recovery trusts map_sidecar's records only when it
    # matches the bytes it recovers.
    map_sidecar_sha256: str | None = None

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
        for path in (self.data_path, self.data_path.with_suffix(".json"), _previous(self.data_path)):
            path.unlink(missing_ok=True)
        self.release()

    def release(self) -> None:
        if self.lock.isLocked():
            self.lock.unlock()


def _previous(data_path: Path) -> Path:
    return data_path.with_name(f"{data_path.stem}.prev.json")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _matching_meta(data_path: Path) -> dict:
    """The metadata generation that belongs to the map bytes on disk: the
    current one, else the previous one. Metadata without a digest (written
    before generations were recorded) is taken as it is; when neither
    generation matches, the copy's own fields are kept but not its sidecar."""
    metas = []
    for path in (data_path.with_suffix(".json"), _previous(data_path)):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            metas.append(meta)
    if not metas:
        return {}
    hashed = [meta for meta in metas if meta.get("data_sha256")]
    if hashed:
        digest = _digest(data_path.read_bytes())
        for meta in hashed:
            if meta.get("data_sha256") == digest:
                return meta
    # No file matches by hash: a legacy (unhashed) file is taken as it is,
    # as before generations were recorded; otherwise the copy's own fields
    # are kept but not a sidecar that belongs to other bytes.
    legacy = [meta for meta in metas if not meta.get("data_sha256")]
    if legacy:
        return legacy[0]
    return {**metas[0], "map_sidecar": None}


class AutosaveDeferred(OSError):
    """An autosave cycle that changed nothing: a file it must read to keep
    the invariant could not be read. The next cycle retries."""


CORRUPT = {}     # metadata that does not parse: it matches no bytes


def _read_or_absent(path: Path, parse):
    """``parse(bytes)`` of the file, None when it does not exist, CORRUPT
    when it does not parse; a read that cannot complete is indeterminate
    and raises AutosaveDeferred."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise AutosaveDeferred(f"cannot read {path.name} ({exc})") from exc
    try:
        return parse(data)
    except (ValueError, TypeError, UnicodeDecodeError):
        return CORRUPT


def _parse_meta(data: bytes) -> dict:
    meta = json.loads(data.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("not an object")
    return meta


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
              source_digest: str | None = None, map_sidecar: dict | None = None) -> Path:
        """Install the staged bytes with the kernel's atomic replacement.

        ``source_digest`` identifies the file state the edits started from, so
        that recovery can tell whether the map changed on disk since.
        """
        self._acquire()
        previous = _previous(self.data_path)
        # Every read precedes every change (the module's invariant).
        installed = _read_or_absent(self.data_path, _digest)
        current = _read_or_absent(self.meta_path, _parse_meta)
        _read_or_absent(previous, _parse_meta)
        if installed is not None and current is not None and current.get("data_sha256") == installed:
            os.replace(self.meta_path, previous)
        # Otherwise the current metadata belongs to bytes that are not
        # installed (an earlier write failed, or the copy was replaced), and
        # the previous file, the match if any file is, stays.
        digest = _digest(staged)
        _write_json(self.meta_path, {
            "map_path": None if map_path is None else str(map_path),
            "source_sha256": source_digest,
            "lighting_stale": bool(lighting_stale),
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "map_sidecar": map_sidecar,
            "data_sha256": digest,
        })
        kernel.install_document(self.data_path, staged, backup=False)
        previous.unlink(missing_ok=True)
        return self.data_path

    def clear(self) -> None:
        """Remove this session's copy; it is no longer needed."""
        for path in (self.data_path, self.meta_path, _previous(self.data_path)):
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
            map_path, stale, saved_at, digest, map_sidecar, proof = None, False, "", None, None, None
            try:
                meta = _matching_meta(data_path)
                map_path = Path(meta["map_path"]) if meta.get("map_path") else None
                stale = bool(meta.get("lighting_stale"))
                saved_at = str(meta.get("saved_at", ""))
                digest = meta.get("source_sha256") or None
                map_sidecar = meta.get("map_sidecar")
                if not isinstance(map_sidecar, dict):
                    map_sidecar = None
                proof = meta.get("data_sha256") or None
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
            if not data_path.exists():
                lock.unlock()
                continue
            if not saved_at:
                saved_at = datetime.fromtimestamp(data_path.stat().st_mtime, timezone.utc).isoformat(
                    timespec="seconds")
            found.append(Orphan(ident, data_path, map_path, stale, saved_at, lock, digest, map_sidecar, proof))
        found.sort(key=lambda orphan: orphan.data_path.stat().st_mtime, reverse=True)
        return found
