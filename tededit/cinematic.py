"""UI-free, lossless cinematic document and transactional snapshot edits."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from uuid import UUID, uuid4

from .kernel import import_kernel_module
from .original_limits import DEFAULT_CINEMATIC_FRAME_LIMIT


CAMERA_SEED_FRAME = -1
TARGET_SEED_FRAME = 0

TRACK_NAMES = {0: "Camera", 1: "Target", 2: "Field of View", 3: "Roll", 6: "Shake", 8: "Fog"}
# Camera and Target keys carry world positions; the other tracks carry scalar or colour values.
POSITION_TRACK_IDS: tuple[int, ...] = (0, 1)
FOG_TRACK_ID = 8


def codec():
    return import_kernel_module("tec_format")


def rotate_z(vector, heading):
    """TED headings are degrees, counterclockwise about world +z."""
    x, y, z = vector
    angle = math.radians(heading)
    c, s = math.cos(angle), math.sin(angle)
    return (c*x-s*y, s*x+c*y, z)


def _atomic_write(path, data):
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def linked_keys(document, objectids) -> int:
    """How many Camera and Target keys (slots 0 and 1) of the cinematic
    ``document`` link to one of ``objectids``; 0 without a document. Replace
    type warns with this count: the .tec file is not rewritten (P8-D3)."""
    if document is None:
        return 0
    ids = frozenset(objectids)
    k = codec()
    return sum(1 for track in document.tec.slots if track.slot_id in (0, 1)
               for key in track.records
               if isinstance(key, k.PositionKey) and key.index in ids)


class CinematicDocument:
    """Indices are record indices, including opaque rows. Slot arguments are IDs.

    Unknown tracks and RawRecord entries cannot be edited. Snapshots preserve
    original float bytes as well as track ordering; only typed keys are sorted.
    Callbacks receive the document after an edit, restore, or successful save.
    """
    original_limits: bool = False
    numeric_frame_limit: int = DEFAULT_CINEMATIC_FRAME_LIMIT

    def __init__(self, tec, path=None, *, max_entries=200):
        if not isinstance(max_entries, int) or max_entries < 0:
            raise ValueError("max_entries must be a nonnegative integer")
        self.tec = deepcopy(tec)
        for track in self.tec.slots:
            for record in track.records:
                record._editor_identity = uuid4()
        self.path = Path(path) if path is not None else None
        self._saved = self.tec.to_bytes()
        self._undo, self._redo = [], []
        self.max_entries = max_entries
        self.callbacks = []
        self.revision = 0   # counts content changes (edits, undo, redo); caches key on it
        self._transaction = None

    @classmethod
    def open(cls, path, **kwargs):
        return cls.from_bytes(Path(path).read_bytes(), path, **kwargs)

    @classmethod
    def from_bytes(cls, data, path=None, **kwargs):
        return cls(codec().parse(data), path, **kwargs)

    @classmethod
    def new(cls):
        return cls(codec().new_tec())

    @property
    def dirty(self):
        return self.tec.to_bytes() != self._saved

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)

    def _notify(self):
        self.revision += 1
        for callback in tuple(self.callbacks):
            callback(self)

    def _notify_saved(self):
        """A save changes the path and dirty state, not the content: listeners
        see ``saving`` set (the session keeps Undo's target)."""
        self.saving = True
        try:
            self._notify()
        finally:
            self.saving = False

    def slot(self, slot):
        matches = [track for track in self.tec.slots if track.slot_id == slot]
        if len(matches) != 1:
            raise ValueError(f"Expected one track with slot ID {slot}")
        return matches[0]

    @staticmethod
    def record_identity(record: Any) -> UUID:
        # Snapshot copies retain this token. The codec only writes its wire fields.
        return record._editor_identity

    def key(self, slot, index):
        if slot not in TRACK_NAMES:
            raise ValueError("Unknown tracks are preservation-only")
        records = self.slot(slot).records
        if not isinstance(index, int) or not 0 <= index < len(records):
            raise IndexError("Key index is outside the track")
        key = records[index]
        k = codec()   # once: the lookup reads the environment each call, and playback reads keys every tick
        expected = {0: k.PositionKey, 1: k.PositionKey, 8: k.PositionKey,
                    2: k.ScalarKey, 3: k.ScalarKey, 6: k.ShakeKey}[slot]
        if not isinstance(key, expected):
            raise ValueError("Opaque or unexpected records are preservation-only")
        return key

    def _commit(self, before, after_bytes):
        if after_bytes != before.to_bytes():
            if self.max_entries:
                self._undo.append(before)
                del self._undo[:-self.max_entries]
            self._redo.clear()
            self._notify()

    def _edit(self, operation):
        if self._transaction is not None:
            # Inside a transaction: validate now, snapshot and notify at its end.
            try:
                result = operation()
                self.tec.to_bytes()
            except Exception:
                self.tec = self._transaction
                raise
            return result
        before = deepcopy(self.tec)
        try:
            result = operation()
            after_bytes = self.tec.to_bytes()  # Check all wire ranges before committing.
        except Exception:
            self.tec = before
            raise
        self._commit(before, after_bytes)
        return result

    @contextmanager
    def transaction(self):
        """Several edits as one undo entry and one notification; a failure
        restores the state before the transaction. Nested use is a no-op."""
        if self._transaction is not None:
            yield
            return
        before = self._transaction = deepcopy(self.tec)
        try:
            yield
            after_bytes = self.tec.to_bytes()
        except Exception:
            self.tec = before
            raise
        finally:
            self._transaction = None
        self._commit(before, after_bytes)

    def seed_path(self, camera: tuple[float, float, float],
                  target: tuple[float, float, float]) -> int:
        """The original seed uses camera -1 and target 0 as one undo entry;
        returns the camera key's index."""
        with self.transaction():
            index = self.add_key(0, CAMERA_SEED_FRAME)
            self.set_key_field(0, index, "position", camera)
            self.set_key_field(0, index, "transition", 0)
            target_index = self.add_key(1, TARGET_SEED_FRAME)
            self.set_key_field(1, target_index, "position", target)
            self.set_key_field(1, target_index, "transition", 0)
        return index

    @staticmethod
    def _frame(value):
        if isinstance(value, bool) or not isinstance(value, int) or not -2147483648 <= value <= 2147483647:
            raise ValueError("Frame must be a signed 32-bit integer")
        return value

    def _sort(self, slot):
        # Leave opaque rows at their original indices, including their bytes.
        records = self.slot(slot).records
        positions = [i for i, key in enumerate(records) if not isinstance(key, codec().RawRecord)]
        ordered = sorted((records[i] for i in positions), key=lambda key: key.frame)
        for i, key in zip(positions, ordered):
            records[i] = key

    def _unique(self, slot, frame, except_index=None):
        for index, key in enumerate(self.slot(slot).records):
            if index != except_index and hasattr(key, "frame") and key.frame == frame:
                raise ValueError(f"A key already exists at frame {frame}")

    def add_key(self, slot, frame):
        frame = self._frame(frame)
        if slot not in TRACK_NAMES:
            raise ValueError("Unknown tracks are preservation-only")
        self._unique(slot, frame)
        k = codec()
        key = (k.ScalarKey(frame=frame, value=55.0 if slot == 2 else 0.0) if slot in (2, 3)
               else k.ShakeKey(frame=frame) if slot == 6
               else k.PositionKey(frame=frame, position=(1., 1., 1.), vector3=(1000., 2000., 0.), transition=2)
               if slot == 8 else k.PositionKey(frame=frame))
        key._editor_identity = uuid4()
        def operation():
            self.slot(slot).records.append(key)
            self._sort(slot)
            return next(i for i, entry in enumerate(self.slot(slot).records) if entry is key)
        return self._edit(operation)

    def delete_key(self, slot, index):
        self.key(slot, index)
        return self._edit(lambda: self.slot(slot).records.pop(index))

    def move_key_frame(self, slot: int, index: int, frame: int) -> int:
        if self.original_limits:
            from .original_limits import constrain_key
            frame = constrain_key(self, slot, index, "frame", frame)
        frame = self._frame(frame)
        key = self.key(slot, index)
        self._unique(slot, frame, index)
        def operation():
            key.frame = frame
            self._sort(slot)
            return next(i for i, entry in enumerate(self.slot(slot).records) if entry is key)
        return self._edit(operation)

    def set_key_field(self, slot: int, index: int, field: str, value: object) -> int | None:
        if self.original_limits and field != "frame":
            from .original_limits import constrain_key
            value = constrain_key(self, slot, index, field, value)
        key = self.key(slot, index)
        if field not in {f.name for f in fields(key) if not f.name.startswith("_")}:
            raise ValueError(f"Unknown editable field: {field}")
        if field == "frame":
            return self.move_key_frame(slot, index, value)
        if field in ("position", "vector2", "vector3"):
            value = tuple(float(number) for number in value)
            if len(value) != 3 or not all(map(math.isfinite, value)):
                raise ValueError("Vector must contain three finite numbers")
        elif field in ("transition", "index", "duration", "flag"):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field} must be an integer")
            if field == "transition" and value not in range(4):
                raise ValueError("Transition must be Spline, Linear, Cut or Rotate")
        else:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("Edited floats must be finite")
        return self._edit(lambda: setattr(key, field, value))

    def link_key(self, slot, index, objectid, object_position, object_heading):
        if slot not in (0, 1):
            raise ValueError("Only Camera and Target keys can link")
        key = self.key(slot, index)
        # The editor button toggles: linking an already linked key unlinks it.
        if key.index != -1:
            return self.unlink_key(slot, index)
        if not isinstance(objectid, int) or not 0 <= objectid <= 2147483647:
            raise ValueError("Object ID must be a nonnegative signed 32-bit integer")
        position = tuple(map(float, object_position))
        if len(position) != 3 or not all(map(math.isfinite, position)) or not math.isfinite(object_heading):
            raise ValueError("Object transform must be finite")
        offset = rotate_z(tuple(a-b for a, b in zip(key.position, position)), -object_heading)
        def operation():
            key.index, key.vector3 = objectid, offset
        return self._edit(operation)

    def unlink_key(self, slot, index):
        if slot not in (0, 1):
            raise ValueError("Only Camera and Target keys can link")
        key = self.key(slot, index)
        def operation():
            key.index, key.vector3 = -1, (0., 0., 0.)
        return self._edit(operation)

    def _restore(self, source, destination):
        if not source:
            return False
        destination.append(deepcopy(self.tec))
        self.tec = source.pop()
        self._notify()
        return True

    def undo(self):
        return self._restore(self._undo, self._redo)

    def redo(self):
        return self._restore(self._redo, self._undo)

    def save(self, path=None):
        path = Path(path) if path is not None else self.path
        if path is None:
            raise ValueError("Choose a cinematic filename before saving")
        data = self.tec.to_bytes()
        if path.exists():
            _atomic_write(path.with_suffix(path.suffix + ".bak"), path.read_bytes())
        _atomic_write(path, data)
        self.path, self._saved = path, data
        self._notify_saved()
        return path
