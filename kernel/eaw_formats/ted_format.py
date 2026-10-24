"""Lossless structural reader/writer for EaW/FoC .ted map files.

Implements the design notes
(revision 9): an ordered syntax tree, allowlist-grammar decoding (a body is
decoded iff its records exactly tile it), and a raw-preserving writer.
Structure only -- every byte whose meaning is unproven stays opaque.
"""
from __future__ import annotations
import gc
import struct
from dataclasses import dataclass, field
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
    _source: bytes | None = field(default=None, repr=False, compare=False)
    # True for a tree ted_edit.apply_edits(verify="local") returned: its
    # owned nodes were checked locally, but the whole-file re-encode and
    # re-parse of ``_source`` have not run. ted_edit.verify_full runs them.
    deferred_verification: bool = field(default=False, repr=False, compare=False)

    def to_bytes(self, *, use_cache: bool = False) -> bytes:
        """Serialize. use_cache=False (default) is a forced structural
        re-encode -- the oracle-1 identity gate (s7.1). use_cache=True returns
        the parsed source bytes verbatim and is valid only while the tree is
        unmodified; there is no invalidation tracking (s8.1)."""
        if use_cache and self._source is not None:
            return self._source
        out = bytearray()
        for root in self.roots:
            out += _encode_chunk(root, (("c", root.type_id),))
        out += self.tail
        return bytes(out)

    def find_all(self, path: tuple[PathElem, ...]) -> list["ChunkNode | MiniNode"]:
        """All nodes at exactly this tagged path, in source order (s8.1).
        The 'c'/'m' tags keep the two numeric id spaces from colliding."""
        results: list[ChunkNode | MiniNode] = []
        if not path:
            return results
        for root in self.roots:
            if path[0] == ("c", root.type_id) or path[0][0] == "c":
                _find_walk(root, (("c", root.type_id),), path, results)
        return results


# The recursive walks below are module functions or methods, never nested
# closures: a nested function that calls itself holds itself through its
# closure cell, and that cycle keeps everything else the closure reaches
# (results, a CopyOnWrite and its tree) alive until a cyclic collection.
# On a real map that left every edit's and save's trees, about 300k objects
# each, for the collector, whose full passes then grew with the heap
# (save 12 s -> 28 s, 2026-10-20).

def _find_walk(node: ChunkNode, npath: Path, path: tuple[PathElem, ...],
               results: list["ChunkNode | MiniNode"]) -> None:
    if npath == path:
        results.append(node)
        return
    if len(npath) >= len(path) or path[:len(npath)] != npath:
        return
    nxt = path[len(npath)]
    if isinstance(node.body, ChunkBody) and nxt[0] == "c":
        for child in node.body.children:
            if child.type_id == nxt[1]:
                _find_walk(child, npath + (("c", child.type_id),), path, results)
    elif (isinstance(node.body, MiniBody) and nxt[0] == "m"
          and len(npath) + 1 == len(path)):
        results.extend(m for m in node.body.minis if m.mini_id == nxt[1])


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
    # Direct-root 0x101 (former records 6-9) RETIRED to raw (2026-08-26): zero
    # witnesses across 2,430 real maps (mod census) and no independent parser
    # reads it -- ModCheck's loaders both require the 0x01 wrapper first
    # [format comparison]. Retiring means a top-level 0x101 now decodes as an
    # opaque leaf; a mod that ever ships a coincidentally-tiling direct-root
    # 0x101 surfaces as raw rather than being silently mis-structured as terrain.
    # See docs/the recorded test results "Records 6-9 retired to raw".
    # P1a: wrapped environment routes.
    # Evidence: 101-map/229-record boundary-exact whole-body walk (0 leftover
    # bytes) + controlled mutation experiments at predicted offsets (dome
    # spinner drives an earlier PR, color-swatch cycles an earlier PR). Direct-root 0x100:
    # zero witnesses in 439/439 committed manifests -- NOT added.
    ((("c", 0x01), ("c", 0x100)), "chunks"),
    ((("c", 0x01), ("c", 0x100), ("c", 0x4)), "chunks"),
    ((("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6)), "minis"),
    # P1b: root map-properties chunk is a mini-list.
    # Evidence: controlled-experiment proof from the E02 rename pair (both
    # sides tile end-to-end; exactly mini 0x08 replaced) -- see
    # docs/the recorded test results "P1b properties-route proof (2026-08-26)".
    # Root-level 0x00 occurs in 439/439 committed-manifest census keys.
    ((("c", 0x00),), "minis"),
    # The design notes object ops (2026-08-26): framing verified on pristine maps.meg
    # extracts (3,002 records) + independent re-parse. See
    # the design notes and
    # skills/format reference/references/the recorded test results.
    ((("c", 0x01), ("c", 0x102)), "chunks"),
    ((("c", 0x01), ("c", 0x102), ("c", 0x01)), "chunks"),
    ((("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C)), "chunks"),
    ((("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C), ("c", 0x454)), "minis"),
    ((("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C), ("c", 0x459)), "chunks"),
    ((("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C), ("c", 0x459),
      ("c", 0x4B0)), "minis"),
    ((("c", 0x02),), "chunks"),
    ((("c", 0x02), ("c", 0x0B)), "minis"),
    # g3 (2026-08-29 decode-tail promotion): playable-area and camera records.
    # c:103 = playable map area (minis 0x05 min corner / 0x06 max corner,
    # vec3 f32 each — sentinel bounds landed exactly; engine-notes 2026-08-29
    # decode-tail entry). c:10C = the editor camera/view-state record (42-mini
    # stream ids 0x00–0x29 complete on 106/106 retail land maps; gesture-
    # isolated pitch/yaw/target/distance; engine-notes 2026-08-29 camera
    # entry). Zero-degradation gate: g3 census snapshots over all six shipped
    # archives plus the campaign-attempt and editor-capture corpora.
    ((("c", 0x01), ("c", 0x103)), "minis"),
    ((("c", 0x01), ("c", 0x10C)), "minis"),
])


def _tile_chunks(data: bytes, start: int, end: int) -> list[tuple[int, int, int, int]] | None:
    """Frame [start:end) as 8-byte-header chunks. Returns
    [(type_id, raw_word, header_off, child_end)] or None if it does not tile."""
    frames = []
    pos = start
    while pos < end:
        if end - pos < 8:
            return None
        type_id, raw_word = _CHUNK_HEADER.unpack_from(data, pos)
        child_end = pos + 8 + (raw_word & _SIZE_MASK)
        if child_end > end:
            return None
        frames.append((type_id, raw_word, pos, child_end))
        assert child_end > pos  # walk must advance (s5.3): header width >= 8
        pos = child_end
    return frames


def _tile_minis(data: bytes, start: int, end: int) -> list[tuple[int, int, int]] | None:
    """Frame [start:end) as 2-byte-header minis: [(mini_id, header_off, end)]."""
    frames = []
    pos = start
    while pos < end:
        if end - pos < 2:
            return None
        rec_end = pos + 2 + data[pos + 1]
        if rec_end > end:
            return None
        frames.append((data[pos], pos, rec_end))
        assert rec_end > pos
        pos = rec_end
    return frames


def _build_node(data: bytes, hdr_off: int, type_id: int, raw_word: int,
                body_start: int, body_end: int, path: Path,
                grammar: Grammar) -> ChunkNode:
    """Decode-or-degrade (s5.2): tiling is settled from this body's own bytes
    before any child body is examined; a body that fails is RawBody whole and
    its contents are never parsed further."""
    span = SrcSpan(hdr_off, body_end - hdr_off)
    kind = grammar.kind_for(path)
    if kind == "chunks":
        frames = _tile_chunks(data, body_start, body_end)
        if frames is not None:
            children = [
                _build_node(data, off, ct, cw, off + 8, cend,
                            path + (("c", ct),), grammar)
                for ct, cw, off, cend in frames
            ]
            return ChunkNode(type_id, raw_word, ChunkBody(children), span)
    elif kind == "minis":
        frames = _tile_minis(data, body_start, body_end)
        if frames is not None:
            minis = [
                MiniNode(mid, bytes(data[off + 2:rend]), SrcSpan(off, rend - off))
                for mid, off, rend in frames
            ]
            return ChunkNode(type_id, raw_word, MiniBody(minis), span)
    return ChunkNode(type_id, raw_word, RawBody(bytes(data[body_start:body_end])), span)


def _collect_degradations(roots: list[ChunkNode], grammar: Grammar) -> list[Degradation]:
    """s5.3 law: exactly the authorised RawBody nodes of the final tree, one
    record each, in header-offset (== pre-order) order."""
    out: list[Degradation] = []
    for root in roots:
        _degradation_walk(root, (("c", root.type_id),), grammar, out)
    return out


def _degradation_walk(node: ChunkNode, path: Path, grammar: Grammar,
                      out: list[Degradation]) -> None:
    if isinstance(node.body, RawBody):
        if grammar.kind_for(path) != "raw":
            out.append(Degradation(path, node.src_span.offset))
    elif isinstance(node.body, ChunkBody):
        for child in node.body.children:
            _degradation_walk(child, path + (("c", child.type_id),), grammar, out)


def _parse(data: bytes, grammar: Grammar) -> TedFile:
    roots: list[ChunkNode] = []
    pos = 0
    n = len(data)
    while n - pos >= 8:  # s5.3 top-level termination: the 8-byte rule
        type_id, raw_word = _CHUNK_HEADER.unpack_from(data, pos)
        body_end = pos + 8 + (raw_word & _SIZE_MASK)
        if body_end > n:
            raise TedParseError("root-level chunk body overruns EOF", pos, ())
        roots.append(_build_node(data, pos, type_id, raw_word, pos + 8, body_end,
                                 (("c", type_id),), grammar))
        assert body_end > pos
        pos = body_end
    ted = TedFile(roots=roots, tail=bytes(data[pos:]),
                  degradations=_collect_degradations(roots, grammar))
    ted._source = bytes(data)  # cached source for to_bytes(use_cache=True)
    return ted


def parse(data: bytes) -> TedFile:
    """Parse .ted bytes under the fixed v1 grammar. No tuning parameters,
    by design.

    The cyclic garbage collector is paused for the parse: a 6 MB land map
    allocates about 100k nodes, and every collection that triggers walks
    the other trees the process holds, which made one parse 3-6x slower
    (0.3 s alone, 0.9-1.8 s beside three live trees, 2026-10-19). The tree
    has no reference cycles, so nothing is collected later than it would
    be (the walks over it are kept acyclic for the same reason, see
    _find_walk). The caller's collector state is restored, even on
    TedParseError."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        return _parse(data, V1_GRAMMAR)
    finally:
        if enabled:
            gc.enable()


def decode_chunk(data: bytes, offset: int, path: Path) -> ChunkNode:
    """Decode the chunk whose header is at ``offset`` exactly as ``parse``
    decodes it at the tagged chunk ``path``: the grammar's decision for a
    body depends only on its path and its own bytes, so this equals the
    node a whole-file parse builds there. Raises TedParseError when the
    chunk overruns ``data``."""
    if len(data) - offset < 8:
        raise TedParseError("chunk header overruns the data", offset, path)
    type_id, raw_word = _CHUNK_HEADER.unpack_from(data, offset)
    body_end = offset + 8 + (raw_word & _SIZE_MASK)
    if body_end > len(data):
        raise TedParseError("chunk body overruns the data", offset, path)
    return _build_node(data, offset, type_id, raw_word, offset + 8, body_end,
                       path, V1_GRAMMAR)


def encode_chunk(node: ChunkNode, path: Path) -> bytes:
    """Encode one chunk as ``TedFile.to_bytes`` encodes it at ``path``."""
    return _encode_chunk(node, path)


def _encode_body(body: Body, path: Path) -> bytes:
    if isinstance(body, RawBody):
        return body.payload
    if isinstance(body, ChunkBody):
        return b"".join(_encode_chunk(c, path + (("c", c.type_id),))
                        for c in body.children)
    parts = []
    for m in body.minis:
        if len(m.payload) > 255:
            raise TedWriteError("mini payload exceeds u8 length field",
                                path + (("m", m.mini_id),))
        parts.append(bytes((m.mini_id, len(m.payload))) + m.payload)
    return b"".join(parts)


def _encode_chunk(node: ChunkNode, path: Path) -> bytes:
    body = _encode_body(node.body, path)
    if len(body) >= _BIT31:
        raise TedWriteError(
            "chunk body length would collide with bit 31", path)
    # length bits recomputed; bit 31 carried verbatim, never re-derived (s6.3)
    word = (node.raw_size_word & _BIT31) | len(body)
    return _CHUNK_HEADER.pack(node.type_id, word) + body


class SharedNodeMutated(Exception):
    """CopyOnWrite.check_sharing found the original tree changed."""


def _identity_snapshot(ted):
    """Every object of ``ted`` by identity, with its scalar fields.

    The snapshot holds the objects themselves (``keep``), so no id in it
    can be reused by a new object while it lives: equal snapshots mean
    nothing in the tree was replaced or changed in place.
    """
    keep = [ted.roots, ted.degradations, ted.tail]
    shape = [id(ted.roots), tuple(map(id, ted.roots)), id(ted.tail),
             id(ted.degradations), tuple(ted.degradations)]
    stack = list(reversed(ted.roots))
    while stack:
        node = stack.pop()
        body = node.body
        keep.append(node)
        keep.append(body)
        if isinstance(body, ChunkBody):
            keep.append(body.children)
            content = (id(body.children), tuple(map(id, body.children)))
            stack.extend(reversed(body.children))
        elif isinstance(body, MiniBody):
            keep.append(body.minis)
            keep.extend(body.minis)
            keep.extend(m.payload for m in body.minis)
            content = (id(body.minis), tuple(
                (id(m), m.mini_id, id(m.payload), m.src_span)
                for m in body.minis))
        else:
            keep.append(body.payload)
            content = id(body.payload)
        shape.append((id(node), node.type_id, node.raw_size_word,
                      node.src_span, id(body), content))
    return shape, keep


class CopyOnWrite:
    """A mutable view of a parsed tree that leaves the original untouched.

    Mutating consumers (ted_edit script derivation and family planning,
    ted_populate synthesis) edit nodes in place while other readers keep
    the pristine parse. Instead of a fresh parse per mutating consumer,
    ``tree`` starts out sharing every node with the original; ``own`` and
    ``own_all`` replace the chunks on a path, root down, with private
    copies before anything mutates them.
    Payload bytes, ids and spans are immutable and stay shared.
    """

    def __init__(self, ted, *, check_sharing=False):
        self.tree = TedFile(list(ted.roots), ted.tail, list(ted.degradations))
        # Copies by id; holding them keeps every id unique while in use.
        self._owned = {}
        # id(original node) -> (original, its copy), for callers that map
        # memos of the original tree onto ``tree`` (MapView.rebased).
        self.replaced = {}
        self.original = ted  # the tree this view shares nodes with
        self._baseline = _identity_snapshot(ted) if check_sharing else None

    def check_sharing(self):
        """Debug assertion: raise SharedNodeMutated unless every node of the
        original tree, with its body, child or mini list, minis and payload
        objects, is still the very object it was when this view was made.
        Only a view made with ``check_sharing=True`` can check; the
        snapshot walks the whole tree, so it is off by default."""
        if self._baseline is None:
            raise ValueError("this CopyOnWrite was made without check_sharing")
        if _identity_snapshot(self.original)[0] != self._baseline[0]:
            raise SharedNodeMutated(
                "a node shared with the original tree was mutated or replaced")

    def _copy(self, node):
        if id(node) in self._owned:
            return node
        body = node.body
        if isinstance(body, ChunkBody):
            body = ChunkBody(list(body.children))
        elif isinstance(body, MiniBody):
            body = MiniBody([MiniNode(m.mini_id, m.payload, m.src_span)
                             for m in body.minis])
        else:
            body = RawBody(body.payload)
        copy = ChunkNode(node.type_id, node.raw_size_word, body, node.src_span)
        self._owned[id(copy)] = copy
        self.replaced[id(node)] = (node, copy)
        return copy

    def owns(self, node):
        """True for this view's private copies. Any other chunk in
        ``tree`` is the original's own node, unless the caller put it there."""
        return self._owned.get(id(node)) is node

    def own(self, occurrence_path, positions=None):
        """Privatise the chunks ``_locate_occurrence`` walks for this path.

        Minis are copied with their owning chunk. A stale path stops the
        walk; ``_locate_occurrence`` then refuses it as before.
        ``positions`` memoizes each sibling list's indices by type across
        calls (one scan of a 2,000-record list, not one per record); share
        one dict only while no list changes length or order. ``own`` itself
        only replaces nodes in place.
        """
        nodes = self.tree.roots
        for (kind, ident), occurrence in occurrence_path:
            if kind != "c":
                return
            if positions is None:
                indices = [i for i, node in enumerate(nodes) if node.type_id == ident]
            else:
                entry = positions.get(id(nodes))
                if entry is None or entry[0] is not nodes:
                    groups = {}
                    for i, node in enumerate(nodes):
                        groups.setdefault(node.type_id, []).append(i)
                    entry = positions[id(nodes)] = (nodes, groups)
                indices = entry[1].get(ident, ())
            if not 0 <= occurrence < len(indices):
                return
            index = indices[occurrence]
            node = nodes[index] = self._copy(nodes[index])
            if not isinstance(node.body, ChunkBody):
                return
            nodes = node.body.children

    def own_all(self, path):
        """Privatise every chunk ``find_all`` visits for a tagged path."""
        self._own_walk(self.tree.roots, path, 0)

    def _own_walk(self, nodes, path, depth):
        if depth == len(path) or path[depth][0] != "c":
            return
        for index, node in enumerate(nodes):
            if node.type_id != path[depth][1]:
                continue
            node = nodes[index] = self._copy(node)
            if isinstance(node.body, ChunkBody):
                self._own_walk(node.body.children, path, depth + 1)
