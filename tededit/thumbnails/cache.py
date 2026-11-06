"""Atomic published cards and generation-scoped, unpublished worker output."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor

YAWS = (0, 90, 180, 270)


def default_root():
    local = os.environ.get('LOCALAPPDATA')
    return (Path(local) / 'TED-Edit' if local else Path.home() / '.local/share/TED-Edit') / 'thumbnails/v1'


class ThumbnailCache:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else default_root()
        # failures.json as last read, plus this instance's unsaved changes
        # (None forgets). Other managers may share the root: saves merge.
        self._failures = None
        self._unsaved = {}
        # Background saves run in submission order on one thread.
        self._writer, self._writes = None, []
        # Changes from failed writes, merged under the next write's (only the
        # writer thread, or the GUI thread after flush(), touches it).
        self._carried = {}

    def get(self, key) -> Path | None:
        path = self.root / f'{key.digest}.png'
        return path if path.is_file() and all(
            (self.root / f'{key.digest}-{yaw}.png').is_file() for yaw in YAWS) else None

    def _atomic(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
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

    def promote(self, key, staging):
        paths = [f'{key.digest}-{yaw}.png' for yaw in YAWS] + [f'{key.digest}.png']
        if not all((staging / p).is_file() for p in paths):
            raise ValueError('Incomplete worker output')
        self.root.mkdir(parents=True, exist_ok=True)
        for name in paths:
            (staging / name).replace(self.root / name)
        self.forget_failure(key.type_name, key.kind)
        return self.get(key)

    def failures(self) -> dict[tuple[str, str], str]:
        return {choice: reason for choice, (_digest, reason) in self._failure_records().items()}

    def failure_snapshot(self) -> dict[tuple[str, str], str]:
        # UI previews use only records already loaded or updated by the manager.
        return {choice: reason for choice, (_digest, reason) in (self._failures or {}).items()}

    def _failure_records(self):
        """The saved records with this instance's unsaved changes applied."""
        self.flush()
        records = self._read_failures()
        for choice, record in self._unsaved.items():
            if record is None:
                records.pop(choice, None)
            else:
                records[choice] = record
        # The memo is the dict callers mutate (fail/forget), not a copy.
        self._failures = records
        return records

    def _read_failures(self, *, for_write=False):
        """A read for a write treats only a missing file as no records: a file
        another process holds must fail the write, not truncate the record."""
        try:
            return {(name, kind): (digest, reason) for name, kind, digest, reason in json.loads(
                (self.root / 'failures.json').read_text(encoding='utf-8'))}
        except FileNotFoundError:
            return {}
        except OSError:
            if for_write:
                raise
            return {}
        except (ValueError, TypeError):
            return {}

    def _known_failures(self):
        return self._failures if self._failures is not None else self._failure_records()

    def _save_failures(self, failures):
        self._atomic(self.root / 'failures.json', json.dumps(
            [[name, kind, digest, reason] for (name, kind), (digest, reason) in failures.items()],
            ensure_ascii=True).encode('utf-8'))

    def fail(self, key, reason, *, defer=False):
        record = (key.digest, reason)
        self._known_failures()[(key.type_name, key.kind)] = record
        self._unsaved[(key.type_name, key.kind)] = record
        if not defer:
            self.save_failures()

    def forget_failure(self, name, kind, *, defer=False):
        # Only a recorded failure needs a write; most promotions never failed.
        if self._known_failures().pop((name, kind), None) is None:
            return
        self._unsaved[(name, kind)] = None
        if not defer:
            self.save_failures()

    def save_failures(self, *, background=False):
        """Write unsaved changes, merged over the file's current records.

        In the background the read-merge-write (about 15 ms for a real game's
        record) leaves the GUI thread; a foreground save, a read or clear()
        first waits for pending background writes. A write that fails (an
        indexer holding the file, say) keeps its changes for the next save."""
        if not background:
            self.flush()
        if not self._unsaved:
            return
        changes, self._unsaved = self._unsaved, {}
        if not background:
            self._write_failures(changes)
            self._restore_carried()
            return
        if self._writer is None:
            self._writer = ThreadPoolExecutor(1, thread_name_prefix='thumbnail-failures')
        self._writes.append(self._writer.submit(self._write_failures, changes))

    def _write_failures(self, changes):
        # Earlier failed changes ride under this write's, so a later write
        # supersedes them whether it succeeds or fails too.
        pending = {**self._carried, **changes}
        try:
            records = self._read_failures(for_write=True)
            for choice, record in pending.items():
                if record is None:
                    records.pop(choice, None)
                else:
                    records[choice] = record
            self._save_failures(records)
        except OSError:
            self._carried = pending
        else:
            self._carried = {}

    def _restore_carried(self):
        # Changes made since the failed write are newer and win.
        carried, self._carried = self._carried, {}
        for choice, record in carried.items():
            self._unsaved.setdefault(choice, record)

    def flush(self):
        """Wait for background saves and end their thread (a closed window
        must not keep it). Failed writes return their changes to the next
        save, so callers (stop, clear, a catalogue refresh) never see them."""
        writer, writes = self._writer, self._writes
        self._writer, self._writes = None, []
        if writer is not None:
            writer.shutdown(wait=True)
        self._restore_carried()
        for write in writes:
            write.result()

    def clear(self):
        self.flush()
        self._failures, self._unsaved = None, {}
        if self.root.exists():
            for path in self.root.iterdir():
                # In-flight workers, including other managers, own staging.
                if path.name == 'staging':
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
