"""Lossless river/road terrain tracks at TED c:1/c:0x101/c:9.

OBSERVED: _MP_LAND_NABOO and 29 other shipped land maps; DECOMPILED:
retail editor serializer FUN_1400d6470, 2026-10-10. Decoded fields are
views of raw bytes; only explicit width edits re-encode float payloads.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

from .ted_format import ChunkNode, RawBody, TedFile

_CHUNK = struct.Struct("<II")
_CONTAINER = 0x80000000
_SIZE_MASK = 0x7fffffff
_PATH = (("c", 1), ("c", 0x101), ("c", 9))


@dataclass
class Mini:
    mini_id: int
    payload: bytes

    def to_bytes(self) -> bytes:
        if len(self.payload) > 255:
            raise ValueError("mini payload exceeds 8-bit size")
        return bytes((self.mini_id, len(self.payload))) + self.payload


@dataclass
class Chunk:
    chunk_id: int
    container_flag: bool = False
    payload: bytes = b""
    children: list[Chunk] = field(default_factory=list)
    minis: list[Mini] | None = None

    def to_bytes(self) -> bytes:
        if self.container_flag:
            body = b"".join(c.to_bytes() for c in self.children)
        elif self.minis is not None:
            body = b"".join(m.to_bytes() for m in self.minis)
        else:
            body = self.payload
        if len(body) > _SIZE_MASK:
            raise ValueError("chunk body exceeds 31-bit size")
        return _CHUNK.pack(self.chunk_id, len(body) | (
            _CONTAINER if self.container_flag else 0)) + body


def _read_minis(body: bytes) -> list[Mini]:
    minis = []
    offset = 0
    while offset < len(body):
        if len(body) - offset < 2:
            raise ValueError(f"truncated mini header at {offset}")
        ident, size = body[offset:offset + 2]
        end = offset + 2 + size
        if end > len(body):
            raise ValueError(f"mini payload overruns input at {offset}")
        minis.append(Mini(ident, body[offset + 2:end]))
        offset = end
    return minis


def _read_chunks(data: bytes, path: tuple[int, ...] = ()) -> list[Chunk]:
    chunks = []
    offset = 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError(f"truncated chunk header at {offset}")
        ident, word = _CHUNK.unpack_from(data, offset)
        end = offset + 8 + (word & _SIZE_MASK)
        if end > len(data):
            raise ValueError(f"chunk body overruns input at {offset}")
        body = data[offset + 8:end]
        node = Chunk(ident, bool(word & _CONTAINER), body)
        route = path + (ident,)
        if node.container_flag:
            node.children = _read_chunks(body, route)
        elif route in ((0x100, 0x101), (0x100, 0x102),
                       (0x100, 0x104), (0x100, 0x105)):
            node.minis = _read_minis(body)
        chunks.append(node)
        offset = end
    return chunks


def _f32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        # IEEE single-precision arithmetic overflows to infinity, without clamp.
        return math.copysign(math.inf, value)


@dataclass
class Track:
    chunk: Chunk

    @property
    def chunks(self) -> list[Chunk]:
        """Raw children in wire order, including unfamiliar chunks and minis."""
        return self.chunk.children

    def _minis(self, chunk_id: int, mini_id: int) -> list[Mini]:
        return [m for c in self.chunks
                if c.chunk_id == chunk_id and c.minis is not None
                for m in c.minis if m.mini_id == mini_id]

    @property
    def texture(self) -> str:
        leaf = next((c for c in self.chunks if c.chunk_id == 0x103
                     and not c.container_flag), None)
        return (leaf.payload.split(b"\0", 1)[0].decode(
            "ascii", errors="surrogateescape") if leaf is not None else "")

    @property
    def points(self) -> list[tuple[float, float, float]]:
        return [struct.unpack("<3f", m.payload)
                for m in self._minis(0x102, 7) if len(m.payload) == 12]

    @property
    def widths(self) -> list[float]:
        return [struct.unpack("<f", m.payload)[0]
                for m in self._minis(0x104, 8) if len(m.payload) == 4]

    @property
    def point_count(self) -> int | None:
        mini = next((m for m in self._minis(0x101, 6)
                     if len(m.payload) == 4), None)
        return struct.unpack("<I", mini.payload)[0] if mini is not None else None

    def _width_edit(self, index: int, value: float) -> tuple[list[Mini], float]:
        points, widths = self._minis(0x102, 7), self._minis(0x104, 8)
        if (len(points) != len(widths)
                or any(len(m.payload) != 12 for m in points)
                or any(len(m.payload) != 4 for m in widths)):
            raise ValueError("track point and width records must match")
        if not isinstance(index, int) or not 0 <= index < len(widths):
            raise IndexError("control point index out of range")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("width must be finite f32") from exc
        value = _f32(value)
        if not math.isfinite(value):
            raise ValueError("width must be finite f32")
        return widths, value

    def set_point_width(self, index: int, width: float) -> None:
        """Editor command 0x0C: replace one control point's width."""
        minis, value = self._width_edit(index, width)
        minis[index].payload = struct.pack("<f", value)

    def set_track_width(self, current_index: int, value: float) -> None:
        """Editor command 0x0D: add the selected point's f32 delta to all widths."""
        minis, value = self._width_edit(current_index, value)
        old = [struct.unpack("<f", m.payload)[0] for m in minis]
        delta = _f32(value - old[current_index])
        replacements = [struct.pack("<f", _f32(width + delta)) for width in old]
        for mini, payload in zip(minis, replacements):
            mini.payload = payload

    def to_bytes(self) -> bytes:
        return self.chunk.to_bytes()


@dataclass
class Tracks:
    chunks: list[Chunk] = field(default_factory=list)

    @property
    def tracks(self) -> list[Track]:
        """Known track containers in wire order; edit membership via chunks."""
        return [Track(c) for c in self.chunks
                if c.chunk_id == 0x100 and c.container_flag]

    def to_bytes(self) -> bytes:
        return b"".join(c.to_bytes() for c in self.chunks)


def parse_tracks(payload: bytes) -> Tracks:
    """Retain all chunk/mini order and flags; reject incomplete framing."""
    return Tracks(_read_chunks(payload))


def _node(ted: TedFile) -> ChunkNode:
    nodes = ted.find_all(_PATH)
    if len(nodes) != 1:
        raise ValueError("map must contain exactly one c:1/c:0x101/c:9")
    node = nodes[0]
    if not isinstance(node, ChunkNode) or not isinstance(node.body, RawBody):
        raise ValueError("track chunk must have a RawBody")
    return node


def read_tracks(ted: TedFile) -> Tracks:
    return parse_tracks(_node(ted).body.payload)


def write_tracks(ted: TedFile, tracks: Tracks) -> None:
    """Replace the RawBody; TedFile recomputes ancestor sizes on encoding."""
    node = _node(ted)
    payload = tracks.to_bytes()
    if len(payload) > _SIZE_MASK:
        raise ValueError("track body exceeds 31-bit size")
    node.body = RawBody(payload)
    node.raw_size_word = len(payload) | (_CONTAINER if payload else 0)
    ted._source = None
