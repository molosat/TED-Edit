"""Lossless EaW/FoC replay framing and current (0x97) cinematic events.

Header minis and legacy 0x96 events remain opaque. Root children retain their
order and container flags, including the unflagged empty events chunk.
Event fields use an LSB-first bitstream; positions use the engine's float32
quantiser. Unknown event types retain every bit after the common header.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

_CHUNK = struct.Struct("<II")
_U32 = struct.Struct("<I")
_CONTAINER = 0x80000000
_SIZE_MASK = 0x7fffffff
Position = tuple[float, float, float]


class ParseError(Exception):
    """Malformed or truncated replay framing or event bitstream."""


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


POSITION_MIN = -10000.0
POSITION_MAX = 10000.0
_steps = int(math.ceil(_f32(_f32(POSITION_MAX - POSITION_MIN) / _f32(0.1))
                       - 1.1920929e-07) + 1.0)
_total, _bit, POSITION_BITS = 0, 1, 0
while _total < _steps:
    _total += _bit
    POSITION_BITS += 1
    _bit <<= 1
POSITION_STEP = _f32((POSITION_MAX - POSITION_MIN) / (_total - 1))


def quantize_axis(value: float) -> int:
    """Clamp and round an axis using the engine's derived step."""
    if not math.isfinite(value):
        raise ValueError("position must be finite")
    return int((min(POSITION_MAX, max(POSITION_MIN, value)) - POSITION_MIN)
               / POSITION_STEP + 0.5)


def dequantize_axis(code: int) -> float:
    return POSITION_MIN + code * POSITION_STEP


@dataclass
class HeaderChunk:
    minis: list[tuple[int, bytes]] = field(default_factory=list)


@dataclass
class EventsChunk:
    events: list[tuple[int, bytes]] = field(default_factory=list)
    container: bool = True
    # Usually all false; retained independently of each opaque payload.
    event_containers: list[bool] = field(default_factory=list, repr=False)


@dataclass
class ValuesChunk:
    chunk_id: int
    values: list[int] = field(default_factory=list)


@dataclass
class RawChunk:
    chunk_id: int
    payload: bytes
    container: bool = False


ReplayChunk = HeaderChunk | EventsChunk | ValuesChunk | RawChunk


def _chunk(chunk_id: int, body: bytes, container: bool = False) -> bytes:
    if len(body) > _SIZE_MASK:
        raise ValueError("chunk body exceeds 31-bit size")
    return _CHUNK.pack(chunk_id, len(body) | (_CONTAINER if container else 0)) + body


@dataclass
class RecFile:
    chunks: list[ReplayChunk] = field(default_factory=list)

    @property
    def header_minis(self) -> list[tuple[int, bytes]]:
        return next((c.minis for c in self.chunks if isinstance(c, HeaderChunk)), [])

    @property
    def map_path(self) -> str | None:
        raw = next((raw for ident, raw in self.header_minis if ident == 0x64), None)
        return None if raw is None else raw.rstrip(b"\0").decode("ascii")

    @property
    def frame_count(self) -> int | None:
        raw = next((raw for ident, raw in self.header_minis if ident == 0x65), None)
        if raw is None:
            return None
        if len(raw) != 4:
            raise ParseError("frame count mini must contain a u32")
        return _U32.unpack(raw)[0]

    @property
    def events(self) -> list[tuple[int, bytes]]:
        return next((c.events for c in self.chunks if isinstance(c, EventsChunk)), [])

    def to_bytes(self) -> bytes:
        children = []
        for c in self.chunks:
            if isinstance(c, HeaderChunk):
                body = b"".join(bytes((ident, len(raw))) + raw for ident, raw in c.minis)
                children.append(_chunk(0x32, body))
            elif isinstance(c, EventsChunk):
                if c.events and not c.container:
                    raise ValueError("nonempty events chunk must be a container")
                body = b"".join(_chunk(ident, raw, c.event_containers[i]
                                     if i < len(c.event_containers) else False)
                                for i, (ident, raw) in enumerate(c.events))
                children.append(_chunk(0x33, body, c.container))
            elif isinstance(c, ValuesChunk):
                body = _U32.pack(len(c.values)) + b"".join(_U32.pack(v) for v in c.values)
                children.append(_chunk(c.chunk_id, body))
            else:
                children.append(_chunk(c.chunk_id, c.payload, c.container))
        return _chunk(0, b"".join(children), True)


def _read_chunks(data: bytes) -> list[tuple[int, bool, bytes]]:
    result = []
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ParseError(f"truncated chunk header at {offset}")
        ident, word = _CHUNK.unpack_from(data, offset)
        end = offset + 8 + (word & _SIZE_MASK)
        if end > len(data):
            raise ParseError(f"chunk body overruns input at {offset}")
        result.append((ident, bool(word & _CONTAINER), data[offset + 8:end]))
        offset = end
    return result


def parse(data: bytes) -> RecFile:
    roots = _read_chunks(data)
    if len(roots) != 1 or roots[0][:2] != (0, True):
        raise ParseError("expected one root container with id 0")
    chunks: list[ReplayChunk] = []
    for ident, container, body in _read_chunks(roots[0][2]):
        if ident == 0x32 and not container:
            minis = []
            offset = 0
            while offset < len(body):
                if len(body) - offset < 2:
                    raise ParseError("truncated header mini")
                mini_id, size = body[offset:offset + 2]
                end = offset + 2 + size
                if end > len(body):
                    raise ParseError("header mini overruns body")
                minis.append((mini_id, body[offset + 2:end]))
                offset = end
            chunks.append(HeaderChunk(minis))
        elif ident == 0x33 and (container or not body):
            events = _read_chunks(body)
            chunks.append(EventsChunk([(i, raw) for i, _, raw in events], container,
                                      [flag for _, flag, _ in events]))
        elif ident in (0x34, 0x35) and not container:
            if len(body) < 4:
                raise ParseError("truncated replay value count")
            count = _U32.unpack_from(body)[0]
            if len(body) != 4 + count * 4:
                raise ParseError("replay value count does not match body length")
            chunks.append(ValuesChunk(ident, [v[0] for v in struct.iter_unpack("<I", body[4:])]))
        else:
            chunks.append(RawChunk(ident, body, container))
    return RecFile(chunks)


@dataclass
class Event:
    player: int
    frame: int
    type: int = field(kw_only=True)


@dataclass
class SelectEvent(Event):
    object_ids: list[int] = field(default_factory=list)
    type: int = field(default=5, init=False)


@dataclass
class MoveToPositionEvent(Event):
    position: Position = (0.0, 0.0, 0.0)
    mode: int = 0
    flag: int = 0
    type: int = field(default=1, init=False)


@dataclass
class MoveToRayEvent(Event):
    first: Position = (0.0, 0.0, 1000.0)
    second: Position = (0.0, 0.0, 0.0)
    mode: int = 0
    type: int = field(default=14, init=False)


@dataclass
class AttackEvent(Event):
    target: int = 0
    param: int = 0
    a: int = 1
    b: int = 0
    c: int = 0
    object_ids: list[int] = field(default_factory=list)
    type: int = field(default=6, init=False)


@dataclass
class AnimationEvent(Event):
    type: int = field(default=26, init=False)


@dataclass
class KillEvent(Event):
    type: int = field(default=27, init=False)


@dataclass
class SetUnitAbilityModeEvent(Event):
    object_ids: list[int] = field(default_factory=list)
    ability: int = 0
    enable: int = 1
    d: int = 1
    e: int = 1
    value: int = 0x3fffff
    position: Position = (0.0, 0.0, 0.0)
    type: int = field(default=43, init=False)


@dataclass
class UnknownEvent(Event):
    tail: int = 0
    tail_bits: int = 0


class _Bits:
    def __init__(self, raw: bytes = b"") -> None:
        self.value = int.from_bytes(raw, "little")
        self.length = len(raw) * 8
        self.offset = 0

    def read(self, width: int) -> int:
        if self.offset + width > self.length:
            raise ParseError("truncated event bitstream")
        result = (self.value >> self.offset) & ((1 << width) - 1)
        self.offset += width
        return result

    def write(self, value: int, width: int) -> None:
        if width < 0 or not isinstance(value, int) or not 0 <= value < (1 << width):
            raise ValueError(f"{value!r} does not fit {width} bits")
        self.value |= value << self.offset
        self.offset += width

    def position(self) -> Position:
        return tuple(dequantize_axis(self.read(POSITION_BITS)) for _ in range(3))

    def write_position(self, position: Position) -> None:
        if len(position) != 3:
            raise ValueError("position must have three axes")
        for axis in position:
            self.write(quantize_axis(axis), POSITION_BITS)

    def ids(self, count: int) -> list[int]:
        if count > (self.length - self.offset) // 32:
            raise ParseError("object count exceeds event body")
        return [self.read(32) for _ in range(count)]


def decode_event(raw: bytes) -> Event:
    """Decode a current 0x97 payload (legacy 0x96 payloads are opaque)."""
    bits = _Bits(raw)
    kind, player, frame = bits.read(6), bits.read(7), bits.read(26)
    if kind == 5:
        event = SelectEvent(player, frame, bits.ids(bits.read(7)))
    elif kind == 1:
        event = MoveToPositionEvent(player, frame, bits.position(), bits.read(8), bits.read(1))
    elif kind == 14:
        event = MoveToRayEvent(player, frame, bits.position(), bits.position(), bits.read(8))
    elif kind == 6:
        target, param = bits.read(32), bits.read(32)
        a, b, c = bits.read(1), bits.read(1), bits.read(1)
        event = AttackEvent(player, frame, target, param, a, b, c, bits.ids(bits.read(32)))
    elif kind == 26:
        event = AnimationEvent(player, frame)
    elif kind == 27:
        event = KillEvent(player, frame)
    elif kind == 43:
        count, ability = bits.read(7), bits.read(7)
        enable, d, e = bits.read(1), bits.read(1), bits.read(1)
        value, position = bits.read(32), bits.position()
        event = SetUnitAbilityModeEvent(player, frame, bits.ids(count), ability,
                                        enable, d, e, value, position)
    else:
        width = bits.length - bits.offset
        return UnknownEvent(player, frame, type=kind, tail=bits.read(width), tail_bits=width)
    remaining = bits.length - bits.offset
    if remaining >= 8 or bits.read(remaining):
        raise ParseError("unexpected event tail or nonzero padding")
    return event


def encode_event(event: Event) -> bytes:
    bits = _Bits()
    bits.write(event.type, 6)
    bits.write(event.player, 7)
    bits.write(event.frame, 26)
    if isinstance(event, SelectEvent):
        bits.write(len(event.object_ids), 7)
    elif isinstance(event, MoveToPositionEvent):
        bits.write_position(event.position)
        bits.write(event.mode, 8)
        bits.write(event.flag, 1)
    elif isinstance(event, MoveToRayEvent):
        bits.write_position(event.first)
        bits.write_position(event.second)
        bits.write(event.mode, 8)
    elif isinstance(event, AttackEvent):
        bits.write(event.target, 32)
        bits.write(event.param, 32)
        for flag in (event.a, event.b, event.c):
            bits.write(flag, 1)
        bits.write(len(event.object_ids), 32)
    elif isinstance(event, SetUnitAbilityModeEvent):
        bits.write(len(event.object_ids), 7)
        bits.write(event.ability, 7)
        for flag in (event.enable, event.d, event.e):
            bits.write(flag, 1)
        bits.write(event.value, 32)
        bits.write_position(event.position)
    elif isinstance(event, UnknownEvent):
        bits.write(event.tail, event.tail_bits)
    elif not isinstance(event, (AnimationEvent, KillEvent)):
        raise ValueError("unsupported event class")
    if isinstance(event, (SelectEvent, AttackEvent, SetUnitAbilityModeEvent)):
        for ident in event.object_ids:
            bits.write(ident, 32)
    return bits.value.to_bytes((bits.offset + 7) // 8, "little")


def cinematic_event(kind: str, player: int, frame: int, object_ids: list[int],
                    position: Position | None = None, target: int = 0,
                    param: int = 0) -> list[bytes]:
    """Encode the editor's select/action/deselect sequence for one entry."""
    event: Event | None
    if kind in ("move_land", "move_space"):
        if position is None:
            raise ValueError("movement requires a position")
        event = (MoveToPositionEvent(player, frame, position) if kind == "move_land"
                 else MoveToRayEvent(player, frame, second=position))
    elif kind == "attack":
        event = AttackEvent(player, frame, target, param)
    elif kind == "animation":
        event = AnimationEvent(player, frame)
    elif kind == "kill":
        event = KillEvent(player, frame)
    elif kind == "deploy":
        event = SetUnitAbilityModeEvent(player, frame)
    elif kind == "undeploy":
        event = None
    else:
        raise ValueError(f"unknown cinematic kind {kind!r}")
    events = [SelectEvent(player, frame, list(object_ids))]
    if event is not None:
        events.append(event)
    events.append(SelectEvent(player, frame))
    return [encode_event(item) for item in events]
