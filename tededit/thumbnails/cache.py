"""Atomic published cards and generation-scoped, unpublished worker output."""
import json
import os
from pathlib import Path
import shutil
import tempfile

YAWS = (0, 90, 180, 270)


def default_root():
    local = os.environ.get('LOCALAPPDATA')
    return (Path(local) / 'TED-Edit' if local else Path.home() / '.local/share/TED-Edit') / 'thumbnails/v1'


class ThumbnailCache:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else default_root()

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

    def _failure_records(self):
        try:
            return {(name, kind): (digest, reason) for name, kind, digest, reason in json.loads(
                (self.root / 'failures.json').read_text(encoding='utf-8'))}
        except (OSError, ValueError, TypeError):
            return {}

    def _save_failures(self, failures):
        self._atomic(self.root / 'failures.json', json.dumps(
            [[name, kind, digest, reason] for (name, kind), (digest, reason) in failures.items()],
            ensure_ascii=True).encode('utf-8'))

    def fail(self, key, reason):
        failures = self._failure_records()
        failures[(key.type_name, key.kind)] = (key.digest, reason)
        self._save_failures(failures)

    def forget_failure(self, name, kind):
        failures = self._failure_records()
        if failures.pop((name, kind), None) is not None:
            self._save_failures(failures)

    def clear(self):
        if self.root.exists():
            for path in self.root.iterdir():
                # In-flight workers, including other managers, own staging.
                if path.name == 'staging':
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
