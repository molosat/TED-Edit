"""Resolve compiled game effects and watch winning loose files for reload."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from PySide6.QtCore import QFileSystemWatcher, QObject, QTimer, Signal

if TYPE_CHECKING:
    from ..gamedata import GameData


class EffectFile(NamedTuple):
    data: bytes
    path: str
    loose: bool


class EffectLibrary(QObject):
    changed = Signal(str)

    def __init__(self, gamedata: GameData, parent=None) -> None:
        super().__init__(parent)
        self.gamedata = gamedata
        self._files = {}
        self._pending = set()
        self._watcher = QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._file_changed)
        self._watcher.directoryChanged.connect(self._directory_changed)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(75)
        self._timer.timeout.connect(self._notify)
        self._retry = QTimer(self)
        self._retry.setInterval(100)
        self._retry.timeout.connect(self._reattach)

    def resolve(self, name: str) -> EffectFile:
        # Root order is significant; GameData selects the highest layer for
        # each candidate. The caller may use .fx, .fxo or extensionless names.
        basename = name.replace("\\", "/").rsplit("/", 1)[-1]
        stem = Path(basename).stem.upper()
        for folder in ("", "TERRAIN/", "ENGINE/"):
            path = f"DATA/ART/SHADERS/{folder}{stem}.FXO"
            if self.gamedata.exists(path):
                data = self.gamedata.read(path)
                loose = self.gamedata.loose_path(path)
                self._files.pop(name, None)
                if loose is not None:
                    self._files[name] = str(loose)
                self._sync_watches()
                return EffectFile(data, path, loose is not None)
        raise FileNotFoundError(f"Cannot resolve compiled game effect: {name}")

    def _sync_watches(self) -> None:
        files = {path for path in self._files.values() if Path(path).is_file()}
        directories = {str(Path(path).parent) for path in self._files.values()
                       if Path(path).parent.is_dir()}
        wanted = files | directories
        current = set(self._watcher.files()) | set(self._watcher.directories())
        if current - wanted:
            self._watcher.removePaths(sorted(current - wanted))
        if wanted - current:
            self._watcher.addPaths(sorted(wanted - current))
        if len(files) != len(set(self._files.values())):
            self._retry.start()
        else:
            self._retry.stop()

    def _file_changed(self, path: str) -> None:
        self._pending.update(name for name, file in self._files.items() if file == path)
        self._timer.start()

    def _directory_changed(self, directory: str) -> None:
        # QFileSystemWatcher drops a replaced file; directory watches catch its
        # reappearance, including saves that rename a temporary file over it.
        self._pending.update(name for name, file in self._files.items()
                             if str(Path(file).parent) == directory)
        self._timer.start()

    def _reattach(self) -> None:
        current = set(self._watcher.files())
        self._pending.update(name for name, file in self._files.items()
                             if file not in current and Path(file).is_file())
        self._sync_watches()
        if self._pending:
            self._timer.start()

    def _notify(self) -> None:
        self._sync_watches()
        pending, self._pending = self._pending, set()
        for name in sorted(pending):
            self.changed.emit(name)
