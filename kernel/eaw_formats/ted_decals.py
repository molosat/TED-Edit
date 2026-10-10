"""Lossless terrain decals at TED c:1/c:0x101/c:6.

OBSERVED and DECOMPILED: editor reverse engineering,
2026-10-09. Fields are views of raw minis; reading a
float never changes its original bit pattern.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Iterable

from .ted_format import ChunkNode, RawBody, TedFile

_CHUNK = struct.Struct("<II")
_CONTAINER = 0x80000000
_SIZE_MASK = 0x7fffffff
_PATH = (("c", 1), ("c", 0x101), ("c", 6))


@dataclass
class Mini:
    mini_id: int
    payload: bytes

    def to_bytes(self) -> bytes:
        if len(self.payload) > 255:
            raise ValueError("mini payload exceeds 8-bit size")
        return bytes((self.mini_id, len(self.payload))) + self.payload


def _chunk(ident: int, body: bytes, container: bool = False) -> bytes:
    if len(body) > _SIZE_MASK:
        raise ValueError("chunk body exceeds 31-bit size")
    return _CHUNK.pack(ident, len(body) | (
        _CONTAINER if container else 0)) + body


def _number(minis: list[Mini], ident: int, fmt: str):
    mini = next((m for m in minis if m.mini_id == ident
                 and len(m.payload) == struct.calcsize("<" + fmt)), None)
    if mini is None:
        return None
    values = struct.unpack("<" + fmt, mini.payload)
    return values[0] if len(values) == 1 else values


@dataclass
class Decal:
    minis: list[Mini] = field(default_factory=list)

    @property
    def render_mode(self) -> int | None:
        return _number(self.minis, 2, "I")

    @property
    def position(self) -> tuple[float, float, float] | None:
        return _number(self.minis, 3, "3f")

    @property
    def angle(self) -> float | None:
        return _number(self.minis, 4, "f")

    @property
    def angle_degrees(self) -> float | None:
        angle = self.angle
        return math.degrees(angle) if angle is not None else None

    @property
    def scale(self) -> tuple[float, float] | None:
        return _number(self.minis, 5, "2f")

    @property
    def intensity(self) -> float | None:
        return _number(self.minis, 6, "f")

    @property
    def picker(self) -> tuple[int, int] | None:
        column = _number(self.minis, 7, "I")
        row = _number(self.minis, 8, "I")
        return (column, row) if column is not None and row is not None else None

    def to_bytes(self) -> bytes:
        return _chunk(0x10, b"".join(m.to_bytes() for m in self.minis))


@dataclass
class RawChunk:
    chunk_id: int
    payload: bytes
    container_flag: bool = False

    def to_bytes(self) -> bytes:
        return _chunk(self.chunk_id, self.payload, self.container_flag)


@dataclass
class Decals:
    chunks: list[Decal | RawChunk] = field(default_factory=list)

    @property
    def decals(self) -> list[Decal]:
        """Known records in wire order; edit collection membership via chunks."""
        return [c for c in self.chunks if isinstance(c, Decal)]

    def to_bytes(self) -> bytes:
        return b"".join(c.to_bytes() for c in self.chunks)


def parse_decals(payload: bytes) -> Decals:
    """Decode a RawBody, retaining unknown chunks and minis in wire order.

    Unknown chunk bodies are opaque, including any extra bytes within them.
    Incomplete chunk or known-record mini framing raises ValueError.
    """
    chunks = []
    offset = 0
    while offset < len(payload):
        if len(payload) - offset < 8:
            raise ValueError(f"truncated chunk header at {offset}")
        ident, word = _CHUNK.unpack_from(payload, offset)
        end = offset + 8 + (word & _SIZE_MASK)
        if end > len(payload):
            raise ValueError(f"chunk body overruns input at {offset}")
        body = payload[offset + 8:end]
        if ident != 0x10:
            chunks.append(RawChunk(ident, body, bool(word & _CONTAINER)))
        else:
            if word & _CONTAINER:
                raise ValueError("decal record must have container flag clear")
            minis = []
            pos = 0
            while pos < len(body):
                if len(body) - pos < 2:
                    raise ValueError(f"truncated mini header at {pos}")
                mini_id, size = body[pos:pos + 2]
                mini_end = pos + 2 + size
                if mini_end > len(body):
                    raise ValueError(f"mini payload overruns input at {pos}")
                minis.append(Mini(mini_id, body[pos + 2:mini_end]))
                pos = mini_end
            chunks.append(Decal(minis))
        offset = end
    return Decals(chunks)


def new_decal(position, render_mode=0, angle=0.0, scale=(10.0, 10.0),
              intensity=1.0, picker=(0, 0)) -> Decal:
    """Build the editor's eleven minis; angle is radians and z is forced to 0."""
    if len(position) != 3 or len(scale) != 2 or len(picker) != 2:
        raise ValueError("position, scale and picker require 3, 2 and 2 components")
    fields = ((0, "I", (0,)), (1, "B", (1,)),
              (2, "I", (render_mode,)),
              (3, "3f", (position[0], position[1], 0.0)),
              (4, "f", (angle,)), (5, "2f", scale),
              (6, "f", (intensity,)), (7, "I", (picker[0],)),
              (8, "I", (picker[1],)), (10, "f", (0.0,)),
              (11, "I", (1,)))
    return Decal([Mini(ident, struct.pack("<" + fmt, *values))
                  for ident, fmt, values in fields])


def _node(ted: TedFile) -> ChunkNode:
    nodes = ted.find_all(_PATH)
    if len(nodes) != 1:
        raise ValueError("map must contain exactly one c:1/c:0x101/c:6")
    node = nodes[0]
    if not isinstance(node, ChunkNode) or not isinstance(node.body, RawBody):
        raise ValueError("decal chunk must have a RawBody")
    return node


def read_decals(ted: TedFile) -> Decals:
    return parse_decals(_node(ted).body.payload)


def write_decals(ted: TedFile, decals: Decals | Iterable[Decal]) -> None:
    """Replace the raw leaf; TedFile recomputes ancestor lengths on encoding."""
    node = _node(ted)
    records = decals if isinstance(decals, Decals) else Decals(list(decals))
    payload = records.to_bytes()
    if len(payload) > _SIZE_MASK:
        raise ValueError("decal body exceeds 31-bit size")
    node.body = RawBody(payload)
    # Nonempty unknown records also need a nonzero length; never discard them.
    node.raw_size_word = len(payload) | (_CONTAINER if records.decals else 0)
    ted._source = None
