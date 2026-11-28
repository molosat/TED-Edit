"""Atomic published cards, unpublished worker output, and asynchronous cache
metadata. The manager's fingerprints decide when a card is current."""
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from threading import Condition, Thread
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .identity import ThumbnailIndexStamp, ThumbnailKey

_LOG: logging.Logger = logging.getLogger(__name__)

YAWS = (0, 90, 180, 270)
# The last session's card digests by (type, kind): read at start so cached
# cards show before fingerprinting confirms them (ThumbnailManager).
INDEX_FILE_NAME = 'index.json'
INDEX_FORMAT_VERSION = 1
INDEX_CARD_FIELD_COUNT = 3
INDEX_READ_LIMIT_BYTES = 4 * 1024 * 1024
STOP_MAX_WRITE_ATTEMPTS = 2
CACHE_WRITE_TEMP_PREFIX = 'thumbnail-metadata-'
FAILURES_FILE_NAME = 'failures.json'
METADATA_FILES = (INDEX_FILE_NAME, FAILURES_FILE_NAME)
# A digest names files under the cache root: anything but a SHA-256 hex digest
# (a corrupt or hand-edited index) is ignored, never turned into a path.
DIGEST_PATTERN = re.compile(r'[0-9a-f]{64}')

IndexDigests = dict[tuple[str, str], str]
FailureRecords = dict[tuple[str, str], tuple[str, str]]
FailureChanges = dict[tuple[str, str], tuple[str, str] | None]


@dataclass(frozen=True)
class _IndexUpdate:
    stamp: 'ThumbnailIndexStamp | None'
    digests: IndexDigests
    write: Callable[[], None]


@dataclass(frozen=True)
class _FailureUpdate:
    changes: FailureChanges
    clears_file: bool
    save: Callable[['_FailureUpdate'], None]

    def write(self) -> None:
        self.save(self)


@dataclass
class _QueuedWrite:
    update: _IndexUpdate | _FailureUpdate
    attempts_remaining: int = 1


# Caches for a resolved root share a worker and the pending update to each file.
# The condition protects the registry and scheduling, never disk I/O.
_CACHE_WRITES_CHANGED: Condition = Condition()
_CACHE_WRITERS: dict[Path, '_CacheWriter'] = {}


class _CacheWriter:
    def __init__(self) -> None:
        self.writes: dict[str, _QueuedWrite] = {}
        self.active_file: str | None = None
        self.is_running = False

    def schedule(self, root: Path) -> None:
        # Caller holds the condition. A daemon thread lets process exit
        # honor its deadline even if the filesystem never returns.
        if self.is_running:
            return
        try:
            Thread(target=self.run, args=(root,), name='thumbnail-cache', daemon=True).start()
        except (RuntimeError, OSError):
            _LOG.exception('Thumbnail cache writer could not start')
            return
        self.is_running = True

    def run(self, root: Path) -> None:
        # Keep the queue check and the transition to idle under the same lock.
        with _CACHE_WRITES_CHANGED:
            try:
                while self._write_next():
                    pass
            finally:
                self.active_file = None
                self.is_running = False
                if not self.writes:
                    del _CACHE_WRITERS[root]
                _CACHE_WRITES_CHANGED.notify_all()

    def _write_next(self) -> bool:
        filename: str | None = next((name for name, write in self.writes.items()
                                     if write.attempts_remaining), None)
        if filename is None:
            return False
        write: _QueuedWrite = self.writes[filename]
        write.attempts_remaining -= 1
        self.active_file = filename
        is_saved = False
        # The caller holds the condition. Release it while the filesystem can block.
        _CACHE_WRITES_CHANGED.release()
        try:
            write.update.write()
            is_saved = True
        except Exception:  # noqa: BLE001
            # A failed attempt must leave the writer free to drain eligible saves.
            _LOG.exception("Thumbnail cache could not save %s", filename)
        finally:
            _CACHE_WRITES_CHANGED.acquire()
        if is_saved and self.writes[filename] is write:
            del self.writes[filename]
        self.active_file = None
        _CACHE_WRITES_CHANGED.notify_all()
        return True

    def has_scheduled_write(self, filename: str) -> bool:
        write: _QueuedWrite | None = self.writes.get(filename)
        return self.active_file == filename or (
            self.is_running and write is not None and write.attempts_remaining > 0)


def wait_for_cache_writes(timeout_seconds: float) -> bool:
    """Drain all active thumbnail cache writers against one timeout."""
    with _CACHE_WRITES_CHANGED:
        return _CACHE_WRITES_CHANGED.wait_for(
            lambda: not any(writer.is_running for writer in _CACHE_WRITERS.values()), timeout_seconds)


def _apply_failure_changes(records: FailureRecords, changes: FailureChanges) -> None:
    for choice, record in changes.items():
        if record is None:
            records.pop(choice, None)
        else:
            records[choice] = record


def default_root():
    local = os.environ.get('LOCALAPPDATA')
    return (Path(local) / 'TED-Edit' if local else Path.home() / '.local/share/TED-Edit') / 'thumbnails/v1'


class ThumbnailCache:
    def __init__(self, root: Path | None = None) -> None:
        self.root: Path = (Path(root) if root is not None else default_root()).resolve()
        # failures.json as last read, plus this instance's unsaved changes
        # (None forgets). Other managers may share the root: saves merge.
        self._failures: FailureRecords | None = None
        self._unsaved: FailureChanges = {}

    def get(self, key) -> Path | None:
        path = self.root / f'{key.digest}.png'
        return path if path.is_file() and all(
            (self.root / f'{key.digest}-{yaw}.png').is_file() for yaw in YAWS) else None

    def _atomic(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix: str | None = CACHE_WRITE_TEMP_PREFIX if path.name in METADATA_FILES else None
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=prefix, suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def put(self, key, png: bytes, stills: list[bytes]):
        if len(stills) != 4:
            raise ValueError('Four turntable stills required')
        for yaw, data in zip(YAWS, stills):
            self._atomic(self.root / f'{key.digest}-{yaw}.png', data)
        self._atomic(self.root / f'{key.digest}.png', png)
        self.forget_failure(key.type_name, key.kind)

    def promote(self, key: 'ThumbnailKey', staging: Path) -> Path | None:
        paths = [f'{key.digest}-{yaw}.png' for yaw in YAWS] + [f'{key.digest}.png']
        if not all((staging / p).is_file() for p in paths):
            raise ValueError('Incomplete worker output')
        self.root.mkdir(parents=True, exist_ok=True)
        for name in paths:
            (staging / name).replace(self.root / name)
        self.forget_failure(key.type_name, key.kind, background=True)
        return self.get(key)

    def card_path(self, digest: str) -> Path:
        """Where the card for ``digest`` is published (it may not exist)."""
        return self.root / f'{digest}.png'

    def read_index(self, stamp: 'ThumbnailIndexStamp') -> IndexDigests:
        """The saved digests by (type, kind) when the index was written under
        ``stamp``, else none. A missing, unreadable or malformed index is no
        index: it is only a hint that the fingerprint pass confirms."""
        # A new window or request may read before the previous save finishes.
        # Use the same snapshot the writer will publish, even after a failure.
        pending: _IndexUpdate | _FailureUpdate | None = self._pending_update(INDEX_FILE_NAME)
        if isinstance(pending, _IndexUpdate):
            return pending.digests.copy() if pending.stamp == stamp else {}
        try:
            with (self.root / INDEX_FILE_NAME).open('rb') as stream:
                payload: bytes = stream.read(INDEX_READ_LIMIT_BYTES + 1)
            if len(payload) > INDEX_READ_LIMIT_BYTES:
                return {}
            saved: object = json.loads(payload.decode('utf-8'))
        except (OSError, ValueError, RecursionError):
            return {}
        if not isinstance(saved, dict):
            return {}
        if saved.get('format') != INDEX_FORMAT_VERSION or saved.get('stamp') != stamp:
            return {}
        cards: object = saved.get('cards')
        if not isinstance(cards, list):
            return {}
        digests: IndexDigests = {}
        for entry in cards:
            if not isinstance(entry, list) or len(entry) != INDEX_CARD_FIELD_COUNT:
                continue
            if not all(isinstance(field, str) for field in entry):
                continue
            name, kind, digest = cast(list[str], entry)
            if DIGEST_PATTERN.fullmatch(digest):
                digests[(name, kind)] = digest
        return digests

    def queue_index_save(self, stamp: 'ThumbnailIndexStamp', digests: IndexDigests) -> None:
        """Snapshot the index on the GUI thread and serialize it in the shared writer."""
        stamp_snapshot: ThumbnailIndexStamp = {**stamp, 'mods': stamp['mods'].copy()}
        digest_snapshot: IndexDigests = digests.copy()
        self._queue_write(INDEX_FILE_NAME, _IndexUpdate(
            stamp_snapshot, digest_snapshot, partial(self.write_index, stamp_snapshot, digest_snapshot)))

    def _queue_write(self, filename: str, update: _IndexUpdate | _FailureUpdate) -> None:
        with _CACHE_WRITES_CHANGED:
            writer: _CacheWriter | None = _CACHE_WRITERS.get(self.root)
            if writer is None:
                writer = _CacheWriter()
                _CACHE_WRITERS[self.root] = writer
            previous: _QueuedWrite | None = writer.writes.pop(filename, None)
            if previous is not None and isinstance(update, _FailureUpdate):
                prior: _IndexUpdate | _FailureUpdate = previous.update
                assert isinstance(prior, _FailureUpdate), 'Failure updates must merge with failure updates'
                if not update.clears_file:
                    # Carry changes that may still be in flight or may have failed.
                    update = _FailureUpdate({**prior.changes, **update.changes}, prior.clears_file, update.save)
            writer.writes[filename] = _QueuedWrite(update)
            writer.schedule(self.root)

    def _pending_update(self, filename: str) -> _IndexUpdate | _FailureUpdate | None:
        with _CACHE_WRITES_CHANGED:
            writer: _CacheWriter | None = _CACHE_WRITERS.get(self.root)
            pending: _QueuedWrite | None = writer.writes.get(filename) if writer is not None else None
            return pending.update if pending is not None else None

    def write_index(self, stamp: 'ThumbnailIndexStamp', digests: IndexDigests) -> None:
        cards: list[list[str]] = [[name, kind, digest] for (name, kind), digest in digests.items()]
        self._atomic(self.root / INDEX_FILE_NAME, json.dumps(
            dict(format=INDEX_FORMAT_VERSION, stamp=stamp, cards=cards), ensure_ascii=True).encode('utf-8'))

    def retry_pending_saves(self, filename: str | None = None) -> None:
        """Give queued or failed updates another attempt without waiting."""
        with _CACHE_WRITES_CHANGED:
            writer: _CacheWriter | None = _CACHE_WRITERS.get(self.root)
            if writer is None:
                return
            writes: Iterable[_QueuedWrite] = writer.writes.values()
            if filename is not None:
                pending: _QueuedWrite | None = writer.writes.get(filename)
                if pending is None:
                    return
                writes = (pending,)
            for write in writes:
                write.attempts_remaining = min(write.attempts_remaining + 1, STOP_MAX_WRITE_ATTEMPTS)
            writer.schedule(self.root)

    def wait_for_index(self, timeout_seconds: float) -> bool:
        return self._wait_for_write(INDEX_FILE_NAME, timeout_seconds)

    def wait_for_writes(self, timeout_seconds: float) -> bool:
        with _CACHE_WRITES_CHANGED:
            writer: _CacheWriter | None = _CACHE_WRITERS.get(self.root)
            return writer is None or _CACHE_WRITES_CHANGED.wait_for(lambda: not writer.is_running, timeout_seconds)

    def wait_for_failures(self, timeout_seconds: float | None) -> bool:
        return self._wait_for_write(FAILURES_FILE_NAME, timeout_seconds)

    def _wait_for_write(self, filename: str, timeout_seconds: float | None) -> bool:
        with _CACHE_WRITES_CHANGED:
            writer: _CacheWriter | None = _CACHE_WRITERS.get(self.root)
            return writer is None or _CACHE_WRITES_CHANGED.wait_for(
                lambda: not writer.has_scheduled_write(filename), timeout_seconds)

    def failures(self) -> dict[tuple[str, str], str]:
        return {choice: reason for choice, (_digest, reason) in self._failure_records().items()}

    def failure_snapshot(self) -> dict[tuple[str, str], str]:
        # UI previews use only records already loaded or updated by the manager.
        return {choice: reason for choice, (_digest, reason) in (self._failures or {}).items()}

    def _failure_records(self) -> FailureRecords:
        """Include queued changes so a retry can read during a pending write."""
        pending: _IndexUpdate | _FailureUpdate | None = self._pending_update(FAILURES_FILE_NAME)
        if isinstance(pending, _FailureUpdate):
            records: FailureRecords = {} if pending.clears_file else self._read_failures()
            _apply_failure_changes(records, pending.changes)
        else:
            records = self._read_failures()
        _apply_failure_changes(records, self._unsaved)
        # The memo is the dict callers mutate (fail/forget), not a copy.
        self._failures = records
        return records

    def _read_failures(self, *, for_write: bool = False) -> FailureRecords:
        """Treat missing or malformed files as empty. Propagate other I/O
        errors during a write to preserve a file held by another process."""
        try:
            return {(name, kind): (digest, reason) for name, kind, digest, reason in json.loads(
                (self.root / FAILURES_FILE_NAME).read_text(encoding='utf-8'))}
        except FileNotFoundError:
            return {}
        except OSError:
            if for_write:
                raise
            return {}
        except (ValueError, TypeError, RecursionError):
            return {}

    def _known_failures(self) -> FailureRecords:
        return self._failures if self._failures is not None else self._failure_records()

    def _save_failures(self, failures: FailureRecords) -> None:
        self._atomic(self.root / FAILURES_FILE_NAME, json.dumps(
            [[name, kind, digest, reason] for (name, kind), (digest, reason) in failures.items()],
            ensure_ascii=True).encode('utf-8'))

    def fail(self, key: 'ThumbnailKey', reason: str, *, defer: bool = False) -> None:
        record: tuple[str, str] = (key.digest, reason)
        self._known_failures()[(key.type_name, key.kind)] = record
        self._unsaved[(key.type_name, key.kind)] = record
        if not defer:
            self.save_failures()

    def forget_failure(self, name: str, kind: str, *, defer: bool = False, background: bool = False) -> None:
        # Only a recorded failure needs a write; most promotions never failed.
        if self._known_failures().pop((name, kind), None) is None:
            return
        self._unsaved[(name, kind)] = None
        if not defer:
            self.save_failures(background=background)

    def save_failures(self, *, background: bool = False) -> None:
        """Merge pending changes over the file on the shared cache writer."""
        if self._unsaved:
            changes: FailureChanges = self._unsaved
            self._unsaved = {}
            self._queue_write(FAILURES_FILE_NAME, _FailureUpdate(changes, False, self._write_failures))
        elif not background:
            self.retry_pending_saves(FAILURES_FILE_NAME)
        if not background:
            self.wait_for_failures(None)

    def _write_failures(self, update: _FailureUpdate) -> None:
        if update.clears_file and not update.changes:
            (self.root / FAILURES_FILE_NAME).unlink(missing_ok=True)
            return
        records: FailureRecords = {} if update.clears_file else self._read_failures(for_write=True)
        _apply_failure_changes(records, update.changes)
        self._save_failures(records)

    def clear(self) -> None:
        index_path: Path = self.root / INDEX_FILE_NAME
        self._queue_write(INDEX_FILE_NAME, _IndexUpdate(None, {}, partial(index_path.unlink, missing_ok=True)))
        self._queue_write(FAILURES_FILE_NAME, _FailureUpdate({}, True, self._write_failures))
        self._failures, self._unsaved = None, {}
        if self.root.exists():
            for path in self.root.iterdir():
                # The metadata writer and render workers may still own these paths.
                is_metadata_temporary: bool = path.name.startswith(CACHE_WRITE_TEMP_PREFIX) and path.suffix == '.tmp'
                if path.name == 'staging' or path.name in METADATA_FILES or is_metadata_temporary:
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
