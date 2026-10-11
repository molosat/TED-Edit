"""UI-free editable terrain and its guarded save transaction."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import kernel
from .history import History
from .model import MapModel


class SaveRefused(RuntimeError):
    def __init__(self, error_class: str, message: str):
        super().__init__(f"{error_class}: {message}")
        self.error_class = error_class


@dataclass(frozen=True)
class SaveResult:
    path: Path
    written: bool
    changed_planes: tuple[str, ...]
    cell_counts: dict[str, int]
    clamps: int
    lighting_recomputed: bool
    lighting_stale: bool
    backup_path: Path | None = None


class MapDocument:
    """Heights are exact s16 samples; brush amounts and model heights are world units.

    Callbacks receive this document after edits, undo/redo and successful save.
    Array edits are detectable by dirty/save; use brushes for tracked history
    and notifications. Clamp accounting counts brush saturation attempts since
    the last successful save, including attempts later undone.
    """

    def __init__(self, path: str | Path, data: bytes | None = None, *, max_entries: int = 200):
        opened = kernel.open_document(path, data)
        self.path = Path(path)
        self.original_bytes = opened.original_bytes
        self.tree = opened.tree
        self.width, self.height = opened.model.width, opened.model.height
        self.height_scale = opened.height_scale
        self.known_codes = opened.known_codes
        self.layer_names = opened.model.layer_names
        self.objects, self.errors, self.kind = opened.model.objects, dict(opened.model.errors), opened.model.kind
        self.heights = None if opened.heights is None else opened.heights.copy()
        self.layers = None if opened.model.layers is None else opened.model.layers.copy()
        self.passability = None if opened.model.passability is None else opened.model.passability.copy()
        self.light = self._readonly(opened.model.light)
        self._saved = self._snapshots()
        self._lit_heights = None if self.heights is None else self.heights.copy()
        self.clamps = 0
        self.callbacks = []
        self.history = History(self, max_entries)

    @classmethod
    def open(cls, path, data=None, **kwargs):
        return cls(path, data, **kwargs)

    @classmethod
    def from_bytes(cls, data: bytes, path: str | Path, **kwargs):
        return cls(path, data, **kwargs)

    @staticmethod
    def _readonly(plane):
        if plane is None:
            return None
        return np.frombuffer(plane.tobytes(), dtype=plane.dtype).reshape(plane.shape)

    def _snapshots(self):
        return {name: plane.copy() for name in ("heights", "layers", "passability")
                if (plane := getattr(self, name)) is not None}

    def _changes(self):
        return {name: int(np.count_nonzero(getattr(self, name) != saved))
                for name, saved in self._saved.items()
                if not np.array_equal(getattr(self, name), saved)}

    @property
    def dirty(self):
        return bool(self._changes())

    @property
    def editable(self):
        if self.heights is None:
            return False
        try:
            return kernel.document_kind(self.tree) == "land"
        except Exception:
            # Partial reads remain viewable, but an ambiguous header cannot
            # authorize writes. Save still independently runs the kernel gate.
            return False

    @property
    def lighting_stale(self):
        return self.heights is not None and not np.array_equal(self.heights, self._lit_heights)

    def _notify(self):
        for callback in tuple(self.callbacks):
            callback(self)

    def to_model(self) -> MapModel:
        return MapModel(
            self.path, self.width, self.height,
            None if self.heights is None else self.heights.astype(np.float32) * self.height_scale,
            None if self.layers is None else self.layers.copy(), self.light,
            None if self.passability is None else self.passability.copy(),
            self.layer_names, self.objects, dict(self.errors), self.kind,
        )

    def begin_stroke(self, label):
        return self.history.begin_stroke(label)

    def end_stroke(self):
        return self.history.end_stroke()

    def undo(self):
        return self.history.undo()

    def redo(self):
        return self.history.redo()

    @property
    def can_undo(self):
        return self.history.can_undo

    @property
    def can_redo(self):
        return self.history.can_redo

    def _apply_plane(self, name, rows, columns, values, *, label, clamps=0):
        plane = getattr(self, name)
        changed = plane[rows, columns] != values
        count = int(np.count_nonzero(changed))
        self.clamps += clamps
        if not count:
            return 0
        automatic = self.history.stroke is None
        if automatic:
            self.begin_stroke(label)
        self.history.capture(name, rows, columns)
        plane[rows, columns] = values
        if automatic:
            self.end_stroke()
        self._notify()
        return count

    def save(self, path=None, *, backup=True, recompute_lighting=False) -> SaveResult:
        target = self.path if path is None else Path(path)
        counts = self._changes()
        if not counts:
            return SaveResult(target, False, (), {}, self.clamps, False, self.lighting_stale)
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before saving")
        try:
            if target.resolve() == self.path.resolve() and target.exists():
                if target.read_bytes() != self.original_bytes:
                    raise SaveRefused("source-changed", "the map on disk changed since it was opened or saved")
            staged = kernel.stage_document(
                self.original_bytes, {name: getattr(self, name) for name in counts},
                recompute_lighting=recompute_lighting,
            )
            # All reads needed to adopt the saved state precede installation.
            opened = kernel.open_document(target, staged)
            backup_path = kernel.install_document(target, staged, backup=backup)
        except SaveRefused:
            raise
        except Exception as exc:
            raise SaveRefused(getattr(exc, "error_class", type(exc).__name__), str(exc)) from exc
        result = SaveResult(target, True, tuple(counts), counts, self.clamps,
                            recompute_lighting, self.lighting_stale and not recompute_lighting,
                            backup_path)
        self.path, self.original_bytes, self.tree = target, staged, opened.tree
        self.light = self._readonly(opened.model.light)
        self._saved = self._snapshots()
        if recompute_lighting:
            self._lit_heights = self.heights.copy()
        self.clamps = 0
        self._notify()
        return result

    def save_copy(self, path, *, backup=True, recompute_lighting=False) -> SaveResult:
        """Save As from source bytes, including an unchanged document.

        Dirty documents already stage their original bytes through save(). An
        unchanged copy must also run the gates before installing any bytes.
        """
        if self.dirty or Path(path).resolve() == self.path.resolve():
            return self.save(path, backup=backup, recompute_lighting=recompute_lighting)
        if self.history.stroke is not None:
            raise SaveRefused("active-stroke", "finish the stroke before saving")
        target = Path(path)
        try:
            staged = kernel.stage_document(self.original_bytes, {}, recompute_lighting=recompute_lighting)
            opened = kernel.open_document(target, staged)
            backup_path = kernel.install_document(target, staged, backup=backup)
        except SaveRefused:
            raise
        except Exception as exc:
            raise SaveRefused(getattr(exc, "error_class", type(exc).__name__), str(exc)) from exc
        self.path, self.original_bytes, self.tree = target, staged, opened.tree
        self.light = self._readonly(opened.model.light)
        if recompute_lighting:
            self._lit_heights = self.heights.copy()
        result = SaveResult(target, True, (), {}, self.clamps, recompute_lighting,
                            self.lighting_stale, backup_path)
        self.clamps = 0
        self._notify()
        return result
