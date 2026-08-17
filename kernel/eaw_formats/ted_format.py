"""Lossless structural reader/writer for EaW/FoC .ted map files.

Implements the design notes
(revision 9): an ordered syntax tree, allowlist-grammar decoding (a body is
decoded iff its records exactly tile it), and a raw-preserving writer.
Structure only -- every byte whose meaning is unproven stays opaque.
"""
from __future__ import annotations
import struct
from dataclasses import dataclass
from typing import Literal, Union

PathElem = tuple[Literal["c", "m"], int]
Path = tuple[PathElem, ...]

_CHUNK_HEADER = struct.Struct("<II")   # u32 type id, u32 raw size word
_SIZE_MASK = 0x7FFFFFFF               # bits 30-0; bit 31 is independent
_BIT31 = 0x80000000


class TedParseError(Exception):
    """Malformed input at root level. Carries offset and path."""

    def __init__(self, message: str, offset: int, path: Path) -> None:
        super().__init__(f"{message} (offset {offset}, path {path!r})")
        self.offset = offset
        self.path = path


class TedWriteError(Exception):
    """An edit the container cannot represent. Carries path."""

    def __init__(self, message: str, path: Path) -> None:
        super().__init__(f"{message} (path {path!r})")
        self.path = path


@dataclass(frozen=True)
class SrcSpan:
    """Byte offset and length of a node in the source file."""
    offset: int
    length: int


@dataclass
class RawBody:
    payload: bytes


@dataclass
class MiniNode:
    """TERMINAL: payload is always raw bytes."""
    mini_id: int
    payload: bytes
    src_span: SrcSpan


@dataclass
class MiniBody:
    minis: list[MiniNode]


@dataclass
class ChunkNode:
    type_id: int
    raw_size_word: int
    body: "Body"
    src_span: SrcSpan


@dataclass
class ChunkBody:
    children: list[ChunkNode]


Body = Union[RawBody, ChunkBody, MiniBody]


@dataclass(frozen=True)
class Degradation:
    """Reference to an authorised RawBody node of the final tree.

    offset is the owning chunk's header offset == that node's src_span start.
    Deliberately no reason field: under the s5.2 biconditional a body degrades
    for exactly one reason -- it did not tile.
    """
    path: Path
    offset: int


@dataclass
class TedFile:
    roots: list[ChunkNode]
    tail: bytes                       # <8 bytes after the last root chunk (s5.3)
    degradations: list[Degradation]   # exactly the authorised RawBody nodes,
                                      # header-offset order (s5.3)


ANY = -1  # wildcard chunk id, legal only as a pattern's final element (s5.2)

BodyKind = Literal["raw", "chunks", "minis"]


class Grammar:
    """Path-aware allowlist. Full-path, exact-length matching;
    the only possible overlap is exact-vs-wildcard at the final element,
    resolved by exact-beats-wildcard. Unresolvable duplicates are load-time
    errors. Patterns address chunk paths only: MiniNode is terminal."""

    def __init__(self, entries: list[tuple[Path, BodyKind]]) -> None:
        table: dict[Path, BodyKind] = {}
        for pattern, kind in entries:
            if kind not in ("raw", "chunks", "minis"):
                raise ValueError(f"unknown body kind {kind!r} for {pattern!r}")
            if not pattern:
                raise ValueError("empty pattern")
            for i, (tag, ident) in enumerate(pattern):
                if tag != "c":
                    raise ValueError(
                        f"pattern {pattern!r} targets a mini id; MiniNode is terminal")
                if ident == ANY and i != len(pattern) - 1:
                    raise ValueError(
                        f"wildcard must be the final element: {pattern!r}")
            if pattern in table:
                raise ValueError(f"duplicate pattern of equal specificity: {pattern!r}")
            table[pattern] = kind
        self._table = table
        self.max_depth = max(len(p) for p in table)  # bounds descent (s5.3)

    def kind_for(self, path: Path) -> BodyKind:
        exact = self._table.get(path)
        if exact is not None:
            return exact
        wild = self._table.get(path[:-1] + (("c", ANY),))
        if wild is not None:
            return wild
        return "raw"


V1_GRAMMAR = Grammar([
    ((("c", 0x01),), "chunks"),
    ((("c", 0x01), ("c", 0x101)), "chunks"),
    ((("c", 0x01), ("c", 0x101), ("c", 0x00)), "minis"),
    ((("c", 0x01), ("c", 0x101), ("c", 0x02)), "chunks"),
    ((("c", 0x01), ("c", 0x101), ("c", 0x02), ("c", ANY)), "minis"),
    ((("c", 0x101),), "chunks"),
    ((("c", 0x101), ("c", 0x00)), "minis"),
    ((("c", 0x101), ("c", 0x02)), "chunks"),
    ((("c", 0x101), ("c", 0x02), ("c", ANY)), "minis"),
])
