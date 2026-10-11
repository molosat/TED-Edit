"""Lossless EaW/FoC terrain-editor cinematic-camera (.tec) files.

Top-level chunks are ordered track slots, without a root wrapper. Known
keyframes expose editable fields; unfamiliar record layouts remain opaque.
Original float bytes are retained per component so even signaling NaNs survive
an unchanged round trip, while edited fields are encoded as little-endian f32.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Iterable

_CHUNK = struct.Struct("<II")
_CONTAINER = 0x80000000
_SIZE_MASK = 0x7fffffff
Position = tuple[float, float, float]


class ParseError(Exception):
    """Malformed or truncated cinematic-camera chunk framing."""


@dataclass
class _Key:
    _float_bytes: dict[tuple[str, int], tuple[float, bytes]] = field(
        default_factory=dict, init=False, repr=False, compare=False)


@dataclass
class PositionKey(_Key):
    frame: int = 0
    position: Position = (0.0, 0.0, 0.0)  # X/Y/Z when unlinked.
    vector2: Position = (0.0, 0.0, 0.0)  # Derived tangent; the evaluator overwrites it.
    vector3: Position = (0.0, 0.0, 0.0)  # Linked X/Y/Z; fog near/far in x/y.
    transition: int = 1  # 0..3 = Spline, Linear, Cut, Rotate.
    index: int = -1  # Linked object; -1 = none.
    field_05: float = 0.0  # Inert: stored, never read (editor or game).
    tension: float = 0.5
    field_07: float = 0.0  # Inert.
    field_08: float = 0.0  # Inert.
    ease_out: float = 0.0
    ease_in: float = 0.0
    duration: int = 300  # Orbit period (frames) of a Rotate first/last key.
    flag: int = 0  # Nonzero: reverse the orbit / take the long way.


@dataclass
class ScalarKey(_Key):
    frame: int = 0
    transition: int = 1
    value: float = 0.0
    ease_out: float = 0.0
    ease_in: float = 0.0


@dataclass
class ShakeKey(_Key):
    frame: int = 0
    duration: int = 150  # Effect length in frames.
    frequency: float = 1.0  # Noise rate per 1000 frames.
    up_down: float = 1.0  # Noise amplitude on the camera's up axis.
    left_right: float = 1.0  # Noise amplitude on the camera's right axis.
    ease_out: float = 0.25  # Fraction of the shake spent fading out.
    ease_in: float = 0.25  # Fraction of the shake spent fading in.


@dataclass
class RawRecord:
    record_id: int
    body: bytes
    container_flag: bool = False


Record = PositionKey | ScalarKey | ShakeKey | RawRecord

# Mini id, public field name, struct format, in the editor's exact wire order.
_LAYOUTS = {
    4: (PositionKey, (
        (0x00, "frame", "i"), (0x01, "position", "3f"),
        (0x02, "vector2", "3f"), (0x0A, "vector3", "3f"),
        (0x03, "transition", "i"), (0x04, "index", "i"),
        (0x05, "field_05", "f"), (0x06, "tension", "f"),
        (0x07, "field_07", "f"), (0x08, "field_08", "f"),
        (0x0B, "ease_out", "f"), (0x0C, "ease_in", "f"),
        (0x16, "duration", "i"), (0x17, "flag", "B"))),
    5: (ScalarKey, (
        (0x00, "frame", "i"), (0x03, "transition", "i"),
        (0x09, "value", "f"), (0x0B, "ease_out", "f"),
        (0x0C, "ease_in", "f"))),
    7: (ShakeKey, (
        (0x00, "frame", "i"), (0x0D, "duration", "i"),
        (0x0E, "frequency", "f"), (0x12, "up_down", "f"),
        (0x13, "left_right", "f"), (0x0C, "ease_in", "f"),
        (0x0B, "ease_out", "f"))),
}


def _chunk(chunk_id: int, body: bytes, container: bool = False) -> bytes:
    if len(body) > _SIZE_MASK:
        raise ValueError("chunk body exceeds 31-bit size")
    return _CHUNK.pack(chunk_id, len(body) | (_CONTAINER if container else 0)) + body


def _encode_record(record: Record) -> bytes:
    if isinstance(record, RawRecord):
        return _chunk(record.record_id, record.body, record.container_flag)
    for ident, (cls, layout) in _LAYOUTS.items():
        if isinstance(record, cls):
            break
    else:
        raise ValueError("unsupported keyframe class")
    minis = []
    for mini_id, name, fmt in layout:
        value = getattr(record, name)
        if fmt.endswith("f"):
            values = value if fmt == "3f" else (value,)
            if len(values) != (3 if fmt == "3f" else 1):
                raise ValueError(f"{name} must have three axes")
            parts = []
            for axis, number in enumerate(values):
                saved = record._float_bytes.get((name, axis))
                # Double bit comparison distinguishes signed zero and handles NaNs.
                if saved and struct.pack("<d", number) == struct.pack("<d", saved[0]):
                    parts.append(saved[1])
                else:
                    parts.append(struct.pack("<f", number))
            raw = b"".join(parts)
        else:
            raw = struct.pack("<" + fmt, value)
        minis.append(bytes((mini_id, len(raw))) + raw)
    return _chunk(ident, b"".join(minis))


@dataclass
class Slot:
    slot_id: int
    container_flag: bool = False
    records: list[Record] = field(default_factory=list)


@dataclass
class TecFile:
    slots: list[Slot] = field(default_factory=list)

    def to_bytes(self) -> bytes:
        return b"".join(_chunk(slot.slot_id,
                               b"".join(_encode_record(r) for r in slot.records),
                               slot.container_flag or bool(slot.records))
                      for slot in self.slots)


def _read_chunks(data: bytes) -> list[tuple[int, bool, bytes]]:
    chunks = []
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ParseError(f"truncated chunk header at {offset}")
        ident, word = _CHUNK.unpack_from(data, offset)
        end = offset + 8 + (word & _SIZE_MASK)
        if end > len(data):
            raise ParseError(f"chunk body overruns input at {offset}")
        chunks.append((ident, bool(word & _CONTAINER), data[offset + 8:end]))
        offset = end
    return chunks


def _decode_record(ident: int, container: bool, body: bytes) -> Record:
    fallback = RawRecord(ident, body, container)
    if container or ident not in _LAYOUTS:
        return fallback
    cls, layout = _LAYOUTS[ident]
    key = cls()
    offset = 0
    for mini_id, name, fmt in layout:
        size = struct.calcsize("<" + fmt)
        end = offset + 2 + size
        if end > len(body) or body[offset:offset + 2] != bytes((mini_id, size)):
            return fallback
        raw = body[offset + 2:end]
        values = struct.unpack("<" + fmt, raw)
        setattr(key, name, values if fmt == "3f" else values[0])
        if fmt.endswith("f"):
            for axis, value in enumerate(values):
                key._float_bytes[name, axis] = (value, raw[axis * 4:axis * 4 + 4])
        offset = end
    return key if offset == len(body) else fallback


def parse(data: bytes) -> TecFile:
    """Read ordered slots, retaining unknown or noncanonical records verbatim."""
    return TecFile([
        Slot(ident, container, [_decode_record(i, flag, raw)
                               for i, flag, raw in _read_chunks(body)])
        for ident, container, body in _read_chunks(data)
    ])


def new_tec(camera: Iterable[Record] = (), target: Iterable[Record] = (),
            roll: Iterable[Record] = (), fov: Iterable[Record] = (),
            shake: Iterable[Record] = (), fog: Iterable[Record] = ()) -> TecFile:
    """Build the editor's six slots; empty slots have no container flag."""
    slots = []
    for ident, keys in zip((0, 1, 3, 2, 6, 8), (camera, target, roll, fov, shake, fog)):
        records = list(keys)
        slots.append(Slot(ident, bool(records), records))
    return TecFile(slots)
