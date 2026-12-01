"""UI-free replay entries, lossless framing, and transactional snapshot edits."""

from copy import deepcopy
from dataclasses import dataclass, field
import math
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gamedata import GameData
    from eaw_formats.xmlsrc import Node
from pathlib import Path
import struct
import zlib
from uuid import UUID, uuid4

from .cinematic import _atomic_write
from .kernel import import_kernel_module


EVENT_TYPES = ("Move", "Attack", "Animation", "Kill", "Deploy", "UnDeploy")


def codec():
    return import_kernel_module("rec_format")


def hard_point_crc(name):
    return zlib.crc32(name.upper().encode("ascii"))


def targetable_hardpoints(game_data: "GameData", type_name: str) -> tuple[str, ...]:
    from .definitions import definitions

    synth: ModuleType = import_kernel_module("ted_object_synth")
    unit_definitions: dict[str, "Node"] = definitions(game_data)
    try:
        chain: list["Node"] = synth._type_chain(unit_definitions, type_name)
    except KeyError:
        return ()  # Unknown map types retain numeric CRC entry.
    hardpoints: "Node | None" = synth._nearest(chain, "HARDPOINTS")
    if hardpoints is None:
        return ()
    names: list[str] = list(synth.token_list(hardpoints.text or ""))
    parser: ModuleType = import_kernel_module("xml_tolerant")
    try:
        manifest, _warnings = parser.parse_bytes(game_data.read("DATA/XML/HARDPOINTDATAFILES.XML"))
    except FileNotFoundError:
        return ()  # A partial install cannot establish which hardpoints are targetable.
    hardpoint_definitions: dict[str, "Node"] = {}
    for entry in manifest.children:
        if entry.tag.upper() != "FILE" or not entry.text.strip():
            continue
        path: str = "DATA/XML/" + entry.text.strip().replace("\\", "/")
        root, _warnings = parser.parse_bytes(game_data.read(path))
        for definition in root.children:
            name: str = next((value for key, value in definition.attrib.items() if key.upper() == "NAME"), "")
            if name:
                hardpoint_definitions.setdefault(name.upper(), definition)
    targetable: list[str] = []
    for name in names:
        if name not in hardpoint_definitions:
            continue
        chain = synth._type_chain(hardpoint_definitions, name)
        flag: "Node | None" = synth._nearest(chain, "IS_TARGETABLE")
        # Absent Is_Targetable is assumed targetable; explicit false always excludes it.
        if flag is None or flag.text.strip().casefold() in ("yes", "true", "1"):
            targetable.append(name)
    return tuple(dict.fromkeys(targetable))


@dataclass
class ReplayEntry:
    type: str
    player: int
    frame: int
    object_ids: list[int]
    event: object | None
    chunk_index: int = field(default=1, repr=False)
    _raw: list = field(default_factory=list, repr=False)
    _original: list = field(default_factory=list, repr=False)
    # Snapshots copy this token along with the entry; encoding reads wire fields.
    editor_identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    @property
    def position(self):
        if isinstance(self.event, codec().MoveToRayEvent):
            return self.event.second
        return getattr(self.event, "position", (0., 0., 0.))

    @property
    def target(self):
        return getattr(self.event, "target", 0)

    @property
    def hard_point(self):
        return getattr(self.event, "param", 0)

    def encoded(self):
        k = codec()
        events = [k.SelectEvent(self.player, self.frame, list(self.object_ids))]
        if self.event is not None:
            event = deepcopy(self.event)
            event.player, event.frame = self.player, self.frame
            events.append(event)
        events.append(k.SelectEvent(self.player, self.frame))
        return [(0x97, k.encode_event(event), False) for event in events]

    def records(self):
        encoded = self.encoded()
        return self._raw if self._raw and encoded == self._original else encoded


@dataclass
class OpaqueEntry:
    chunk_id: int
    payload: bytes
    container: bool = False
    chunk_index: int = field(default=1, repr=False)
    type: str = field(default="Opaque", init=False)
    editor_identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    def records(self):
        return [(self.chunk_id, self.payload, self.container)]


def _typed_event(kind, player, frame, is_space):
    k = codec()
    if kind not in EVENT_TYPES:
        raise ValueError(f"Unknown event type: {kind}")
    cls = {"Move": k.MoveToRayEvent if is_space else k.MoveToPositionEvent,
           "Attack": k.AttackEvent, "Animation": k.AnimationEvent,
           "Kill": k.KillEvent, "Deploy": k.SetUnitAbilityModeEvent}.get(kind)
    return cls(player, frame) if cls else None


class ReplayDocument:
    """Typed entries sort stably within event chunks; opaque slots stay in place.

    The RecFile retains headers, auxiliary values, unknown root children and
    empty-container flags. Original group bytes survive until that group changes.
    """

    def __init__(self, rec, path=None, *, is_space=False, max_entries=200):
        if not isinstance(max_entries, int) or not 0 <= max_entries <= 200:
            raise ValueError("max_entries must be an integer in 0..200")
        self.rec = deepcopy(rec)
        self.path = Path(path) if path is not None else None
        self.is_space = bool(is_space)
        self.max_entries = max_entries
        self.callbacks = []
        self.revision = 0   # counts content changes (edits, undo, redo); caches key on it
        self._undo, self._redo = [], []
        self.entries = self._parse_entries()
        self._saved = self.rec.to_bytes()

    @classmethod
    def open(cls, path, **kwargs):
        return cls.from_bytes(Path(path).read_bytes(), path, **kwargs)

    @classmethod
    def from_bytes(cls, data, path=None, **kwargs):
        return cls(codec().parse(data), path, **kwargs)

    @classmethod
    def new(cls, map_path, frame_count=600, **kwargs):
        k = codec()
        frame_count = cls._integer(frame_count, 100, 3600, "Total frames")
        rec = k.RecFile([k.HeaderChunk([
            (0x64, cls._path_bytes(map_path)), (0x65, struct.pack("<I", frame_count)),
            (0x74, b"\0"), (0x75, b"\0" * 4),
            (0x76, struct.pack("<9I", 0, 0, 5, 2, 0, 0, 0, 0, 31))]),
            k.EventsChunk(container=False), k.ValuesChunk(0x34), k.ValuesChunk(0x35)])
        return cls(rec, **kwargs)

    def _parse_entries(self):
        k = codec()
        kinds = {k.MoveToPositionEvent: "Move", k.MoveToRayEvent: "Move",
                 k.AttackEvent: "Attack", k.AnimationEvent: "Animation",
                 k.KillEvent: "Kill", k.SetUnitAbilityModeEvent: "Deploy"}
        entries = []
        for ci, chunk in enumerate(self.rec.chunks):
            if not isinstance(chunk, k.EventsChunk):
                continue
            raw = [(ident, payload, chunk.event_containers[i]
                    if i < len(chunk.event_containers) else False)
                   for i, (ident, payload) in enumerate(chunk.events)]
            decoded = []
            for ident, payload, container in raw:
                try:
                    decoded.append(k.decode_event(payload) if ident == 0x97 and not container else None)
                except (k.ParseError, ValueError):
                    decoded.append(None)
            i = 0
            while i < len(raw):
                first = decoded[i]
                group = None
                if isinstance(first, k.SelectEvent):
                    for size in (3, 2):
                        if i + size > len(raw):
                            continue
                        last = decoded[i + size - 1]
                        middle = decoded[i + 1] if size == 3 else None
                        if (isinstance(last, k.SelectEvent) and not last.object_ids
                                and (last.player, last.frame) == (first.player, first.frame)
                                and (size == 2 or (type(middle) in kinds and
                                    (middle.player, middle.frame) == (first.player, first.frame)))):
                            group = ReplayEntry(kinds[type(middle)] if size == 3 else "UnDeploy",
                                first.player, first.frame, list(first.object_ids), middle, ci)
                            group._raw = raw[i:i + size]
                            group._original = group.encoded()
                            break
                if group is not None:
                    entries.append(group)
                    i += len(group._raw)
                else:
                    # Consume an unexpected bracket together. Otherwise its
                    # trailing empty Select could pair with the next group's
                    # empty opening Select and hide a valid subsequent entry.
                    size = 1
                    if isinstance(first, k.SelectEvent) and i + 2 < len(raw):
                        last = decoded[i + 2]
                        if (isinstance(last, k.SelectEvent) and not last.object_ids
                                and (last.player, last.frame) == (first.player, first.frame)):
                            size = 3
                    entries.extend(OpaqueEntry(*record, chunk_index=ci) for record in raw[i:i + size])
                    i += size
        return entries

    @property
    def map_path(self):
        return self.rec.map_path

    @property
    def frame_count(self):
        return self.rec.frame_count

    @property
    def is_game_recording(self):
        """Game recordings carry per-player minis absent from editor replays."""
        return any(0x66 <= ident <= 0x73 or ident == 0x77
                   for ident, _ in self.rec.header_minis)

    @property
    def dirty(self):
        return self.to_bytes() != self._saved

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)

    def to_bytes(self):
        return self.rec.to_bytes()

    def entry(self, index):
        if not isinstance(index, int) or not 0 <= index < len(self.entries):
            raise IndexError("Event index is outside the replay")
        entry = self.entries[index]
        if isinstance(entry, OpaqueEntry):
            raise ValueError("Opaque entries are preservation-only")
        return entry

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

    def _snapshot(self):
        return deepcopy((self.rec, self.entries))

    def _edit(self, operation):
        before = self._snapshot()
        previous_bytes = self.to_bytes()
        try:
            result = operation()
            self._sync_events()
            after = self.to_bytes()  # Encode before committing any history.
        except Exception:
            self.rec, self.entries = before
            raise
        if after != previous_bytes:
            if self.max_entries:
                self._undo.append(before)
                del self._undo[:-self.max_entries]
            self._redo.clear()
            self._notify()
        return result

    def _sync_events(self):
        for ci, chunk in enumerate(self.rec.chunks):
            if isinstance(chunk, codec().EventsChunk):
                records = [record for entry in self.entries if entry.chunk_index == ci for record in entry.records()]
                chunk.events = [(ident, raw) for ident, raw, _ in records]
                chunk.event_containers = [container for _, _, container in records]
                if records:
                    chunk.container = True

    @staticmethod
    def _integer(value, low, high, name):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in {low}..{high}")
        return value

    @staticmethod
    def _path_bytes(path):
        path = str(path)
        if "\0" in path:
            raise ValueError("Map path cannot contain NUL")
        raw = path.encode("ascii") + b"\0"
        if len(raw) > 255:
            raise ValueError("Map path exceeds the 255-byte header mini")
        return raw

    def _sort(self):
        for ci in {entry.chunk_index for entry in self.entries}:
            slots = [i for i, entry in enumerate(self.entries)
                     if isinstance(entry, ReplayEntry) and entry.chunk_index == ci]
            ordered = sorted((self.entries[i] for i in slots), key=lambda entry: entry.frame)
            for i, entry in zip(slots, ordered):
                self.entries[i] = entry

    def add_entry(self, type: str, frame: int, player: int, object_ids: list[int], *,
                  position: tuple[float, ...] | None = None) -> int:
        frame = self._integer(frame, 0, (1 << 26) - 1, "Frame")
        player = self._integer(player, 0, 11, "Player")
        ids = [self._integer(i, 0, 0xffffffff, "Object ID") for i in object_ids]
        event = _typed_event(type, player, frame, self.is_space)
        if position is not None:
            if type != "Move" or len(position) != 3 or not all(map(math.isfinite, position)):
                raise ValueError("An initial destination requires a Move and three finite coordinates")
            if self.is_space:
                event.second = tuple(position)
            else:
                event.position = tuple(position)
        def operation() -> int:
            ci = next((i for i, c in enumerate(self.rec.chunks) if isinstance(c, codec().EventsChunk)), None)
            if ci is None:
                ci = len(self.rec.chunks)
                self.rec.chunks.append(codec().EventsChunk())
            entry = ReplayEntry(type, player, frame, ids, event, ci)
            # Insert after the last row belonging to this event chunk.
            at = max([i + 1 for i, row in enumerate(self.entries) if row.chunk_index == ci], default=0)
            self.entries.insert(at, entry)
            self._sort()
            return next(i for i, row in enumerate(self.entries) if row is entry)
        return self._edit(operation)

    def delete_entry(self, index):
        self.entry(index)
        return self._edit(lambda: self.entries.pop(index))

    def set_entry_field(self, index, field, value):
        entry = self.entry(index)
        if field not in {"type", "player", "frame", "object_ids", "position", "target", "hard_point"}:
            raise ValueError(f"Unknown editable field: {field}")
        if field in ("player", "frame", "target", "hard_point"):
            maximum = {"player": 11, "frame": (1 << 26) - 1}.get(field, 0xffffffff)
            value = self._integer(value, 0, maximum, field)
        elif field == "object_ids":
            value = [self._integer(i, 0, 0xffffffff, "Object ID") for i in value]
        elif field == "position":
            value = tuple(float(v) for v in value)
            if len(value) != 3 or not all(math.isfinite(v) and -10000 <= v <= 10000 for v in value):
                raise ValueError("Position requires three finite axes in -10000..10000")
            if entry.type != "Move":
                raise ValueError("Only Move entries have an editable position")
        if field in ("target", "hard_point") and entry.type != "Attack":
            raise ValueError("Only Attack entries have a target and hard point")
        if field == "frame" and value == entry.frame:
            return index  # An unsorted source is still untouched by a no-op.
        def operation():
            if field == "type":
                if value != entry.type:
                    entry.event = _typed_event(value, entry.player, entry.frame, self.is_space)
                    entry.type = value
            elif field == "position":
                setattr(entry.event, "second" if isinstance(entry.event, codec().MoveToRayEvent) else "position", value)
            elif field in ("target", "hard_point"):
                setattr(entry.event, "param" if field == "hard_point" else field, value)
            else:
                setattr(entry, field, value)
                if entry.event is not None and field in ("player", "frame"):
                    setattr(entry.event, field, value)
            if field == "frame":
                self._sort()
            return next(i for i, row in enumerate(self.entries) if row is entry)
        return self._edit(operation)

    def _set_header(self, ident, raw):
        def operation():
            header = next((c for c in self.rec.chunks if isinstance(c, codec().HeaderChunk)), None)
            if header is None:
                header = codec().HeaderChunk()
                self.rec.chunks.insert(0, header)
                for entry in self.entries:
                    entry.chunk_index += 1
            for i, (mini, _) in enumerate(header.minis):
                if mini == ident:
                    header.minis[i] = (ident, raw)
                    break
            else:
                header.minis.append((ident, raw))
        return self._edit(operation)

    def set_frame_count(self, value):
        value = self._integer(value, 100, 3600, "Total frames")
        return self._set_header(0x65, struct.pack("<I", value))

    def set_map_path(self, path):
        return self._set_header(0x64, self._path_bytes(path))

    def set_is_space(self, value):
        # Context for newly created / changed types; existing events stay lossless.
        self.is_space = bool(value)

    def _restore(self, source, destination):
        if not source:
            return False
        destination.append(self._snapshot())
        self.rec, self.entries = source.pop()
        self._notify()
        return True

    def undo(self):
        return self._restore(self._undo, self._redo)

    def redo(self):
        return self._restore(self._redo, self._undo)

    def save(self, path=None):
        path = Path(path) if path is not None else self.path
        if path is None:
            raise ValueError("Choose a replay filename before saving")
        data = self.to_bytes()
        if path.exists():
            _atomic_write(path.with_suffix(path.suffix + ".bak"), path.read_bytes())
        _atomic_write(path, data)
        self.path, self._saved = path, data
        self._notify_saved()
        return path
