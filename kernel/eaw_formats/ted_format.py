"""Lossless structural reader/writer for EaW/FoC .ted map files.

Implements the design notes
(revision 9): an ordered syntax tree, allowlist-grammar decoding (a body is
decoded iff its records exactly tile it), and a raw-preserving writer.
Structure only -- every byte whose meaning is unproven stays opaque.
"""
from __future__ import annotations
import bisect
import copy
import gc
import itertools
import operator
import struct
import weakref
from dataclasses import dataclass, field, fields
from typing import Callable, Literal, NamedTuple, Union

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


class SrcSpan(NamedTuple):
    """Absolute byte offset and length of a chunk node in the source file
   : its header's offset, and header plus body length.

    A named tuple: immutable with no write path at all (a frozen
    dataclass can be re-initialised in place through its ``__init__``),
    and cheaper to build, one per chunk of every parse."""
    offset: int
    length: int


class RelSpan(NamedTuple):
    """A mini's span relative to its owning chunk (RT7, 2026-10-24): the
    offset of the mini's 2-byte header from the chunk's header offset, and
    the mini's length (2 + payload). The mini is at file offset
    ``chunk.src_span.offset + mini.rel_span.offset``; ``mini_span(chunk,
    mini)`` and ``mini_spans(chunk)`` give the absolute SrcSpan.

    Minis are two thirds of a map's nodes and every chunk of the moved
    region of an edited file changes its absolute position; a relative span
    stays what it was, so a moved chunk shares its mini body unchanged
    (``_shifted``). Before RT7 a mini had an absolute ``src_span``; that
    name is gone (reading it raises AttributeError), and this is a type of
    its own, so a relative offset never passes for an absolute one: the
    third field makes it a 3-tuple, which no SrcSpan (or 2-tuple) equals
    under the C-level tuple comparison, and unpacking it into two names
    raises ValueError. ``relative_to`` is always ``"chunk"``."""
    offset: int
    length: int
    relative_to: str = "chunk"


_RELATIVE_TO = "chunk"

_MINI_SRC_SPAN = (
    "a mini has no src_span since RT7: its span is relative to its owning "
    "chunk (mini.rel_span, a RelSpan); use ted_format.mini_span(chunk, mini) "
    "for the absolute span in the file")


def mini_span(chunk, mini) -> SrcSpan:
    """The absolute span (in ``chunk``'s source bytes) of ``mini``, which
    must be one of the minis of ``chunk``'s mini body (by identity: a mini
    of another chunk would give another chunk's bytes, so it raises
    ValueError)."""
    for candidate in chunk.body.minis:
        if candidate is mini:
            rel = mini.rel_span
            return SrcSpan(chunk.src_span.offset + rel[0], rel[1])
    raise ValueError(f"the mini {mini.mini_id:#x} is not a mini of the chunk "
                     f"{chunk.type_id:#x} at {chunk.src_span.offset}")


def mini_spans(chunk):
    """``(mini, absolute SrcSpan)`` for each mini of ``chunk``'s mini body, in order."""
    base = chunk.src_span.offset
    for mini in chunk.body.minis:
        rel = mini.rel_span
        yield mini, SrcSpan(base + rel[0], rel[1])


@dataclass(slots=True, weakref_slot=True)
class RawBody:
    payload: bytes


@dataclass(slots=True, weakref_slot=True)
class MiniNode:
    """TERMINAL: payload is always raw bytes. ``rel_span`` is the
    mini's RelSpan, relative to its owning chunk; there is deliberately no
    ``src_span`` (reading it raises AttributeError saying so;
    ``mini_span(chunk, mini)`` is the absolute span)."""
    mini_id: int
    payload: bytes
    rel_span: RelSpan

    @property
    def src_span(self):
        raise AttributeError(_MINI_SRC_SPAN)

    @src_span.setter
    def src_span(self, value):
        raise AttributeError(_MINI_SRC_SPAN)


@dataclass(slots=True, weakref_slot=True)
class MiniBody:
    minis: list[MiniNode]


@dataclass(slots=True, weakref_slot=True)
class ChunkNode:
    type_id: int
    raw_size_word: int
    body: "Body"
    src_span: SrcSpan


@dataclass(slots=True, weakref_slot=True)
class ChunkBody:
    children: list[ChunkNode]


Body = Union[RawBody, ChunkBody, MiniBody]


class SealedTreeError(TypeError):
    """A write to a sealed tree: ``parse(data, sealed=True)`` and the trees
    ted_edit returns are read-only, so a reused tree stays the parse of
    its bytes (see ``can_reuse``). Copy-on-write views of a sealed tree
    hold unsealed copies of the nodes they own and edit those."""


def _refuse_write(self, name, value=None):
    raise SealedTreeError(
        f"{type(self).__name__} of a sealed tree is read-only (attribute {name!r})")


class _Sealed(tuple):
    """The children, minis, roots or degradations of a sealed tree: a tuple,
    so no method changes it, and equal to a list of equal items, as the
    list it stands for (a plain parse's) is."""

    __slots__ = ()

    def __eq__(self, other):
        if isinstance(other, list):
            other = tuple(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = tuple.__hash__


def _reseal(sealed_class, base, args):
    obj = base(*args)
    obj.__class__ = sealed_class
    return obj


def _sealed_class(base, container=None):
    """A subclass of the slotted dataclass ``base`` whose instances refuse
    every attribute write (``__class__`` included; slots leave no
    ``__dict__``). Same slots, so a node is sealed by assigning its
    ``__class__`` once, and reads stay the base class's slot reads. A
    sealed body holds its children or minis as a tuple, so no container
    method can change it. Equal to a base instance with equal fields (a
    list and a tuple of equal items compare equal), as parse trees compare."""
    names = tuple(f.name for f in fields(base))
    get = (operator.attrgetter(*names) if len(names) > 1
           else (lambda obj, _get=operator.attrgetter(names[0]): (_get(obj),)))
    if container is None:
        key = get
    else:
        items = operator.attrgetter(container)

        def key(obj):
            return (tuple(items(obj)),)

    def __eq__(self, other):
        if isinstance(other, base):
            return key(self) == key(other)
        return NotImplemented

    def __reduce__(self):
        return _reseal, (type(self), base, get(self))

    def __deepcopy__(self, memo):
        values = [list(copy.deepcopy(v, memo)) if name == container
                  else copy.deepcopy(v, memo) for name, v in zip(names, get(self))]
        return base(*values)

    return type(base.__name__, (base,), {
        "__slots__": (), "__setattr__": _refuse_write, "__delattr__": _refuse_write,
        "__eq__": __eq__, "__hash__": None, "__reduce__": __reduce__,
        "__deepcopy__": __deepcopy__,
        "__module__": __name__, "__qualname__": f"_Sealed{base.__name__}",
        "__doc__": f"A sealed {base.__name__} (read-only)."})


_SealedRawBody = _sealed_class(RawBody)
_SealedMiniNode = _sealed_class(MiniNode)
_SealedMiniBody = _sealed_class(MiniBody, "minis")
_SealedChunkNode = _sealed_class(ChunkNode)
_SealedChunkBody = _sealed_class(ChunkBody, "children")


class Degradation(NamedTuple):
    """Reference to an authorised RawBody node of the final tree.

    offset is the owning chunk's header offset == that node's src_span start.
    Deliberately no reason field: under the s5.2 biconditional a body degrades
    for exactly one reason -- it did not tile. A named tuple, immutable like
    SrcSpan.
    """
    path: Path
    offset: int


@dataclass(slots=True, weakref_slot=True)
class _TedFileFields:
    roots: list[ChunkNode]            # a tuple in a sealed tree
    tail: bytes                       # <8 bytes after the last root chunk (s5.3)
    degradations: list[Degradation]   # exactly the authorised RawBody nodes,
                                      # header-offset order (s5.3); a tuple
                                      # in a sealed tree
    _source: bytes | None = field(default=None, repr=False, compare=False)
    # True for a tree ted_edit.apply_edits(verify="local") returned: its
    # owned nodes were checked locally, but the whole-file re-encode and
    # re-parse of ``_source`` have not run. ted_edit.verify_full runs them.
    deferred_verification: bool = field(default=False, repr=False, compare=False)
    # Unique per sealing (0 while unsealed): ted_edit keys planning memos to
    # it, so a tree sealed again never meets memos of an earlier seal.
    _seal_generation: int = field(default=0, repr=False, compare=False)


class TedFile(_TedFileFields):
    """A parsed .ted file. The tree's fields are slots; the
    instance ``__dict__`` only holds caches a caller keeps on the tree
    (TED-Edit's environment index), never part of its value."""

    __slots__ = ("__dict__",)

    def to_bytes(self, *, use_cache: bool = False) -> bytes:
        """Serialize. use_cache=False (default) is a forced structural
        re-encode -- the oracle-1 identity gate (s7.1). use_cache=True returns
        the parsed source bytes verbatim and is valid only while the tree is
        unmodified; there is no invalidation tracking (s8.1)."""
        if use_cache and self._source is not None:
            return self._source
        # A subclass may define its own roots or tail; only these two are known to the native writer.
        file_type: type[TedFile] = type(self)
        if file_type is TedFile or file_type is _SealedTedFile:
            encoded: bytes | None = _try_encode_roots(self.roots, getattr(self, "tail", None))
            if encoded is not None:
                return encoded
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


_SEALED_FIELDS = frozenset(("roots", "tail", "degradations", "_source",
                            "_seal_generation", "__class__", "__dict__"))
_SEALS = itertools.count(1)


class _SealedTedFile(TedFile):
    """A sealed tree: its value (roots, tail, degradations, as _Sealed tuples), its
    kept source and seal generation are read-only, and so is its class; all
    its nodes are sealed. ``deferred_verification`` may still be cleared
    (ted_edit.verify_full does), and other attribute names, caches a caller
    keeps on the tree, go to its ``__dict__``, which no field reads."""

    __slots__ = ()

    def __setattr__(self, name, value):
        if name in _SEALED_FIELDS or (name == "deferred_verification" and value):
            _refuse_write(self, name)
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if name in _SEALED_FIELDS or name == "deferred_verification":
            _refuse_write(self, name)
        object.__delattr__(self, name)

    def __eq__(self, other):
        if isinstance(other, TedFile):
            return ((tuple(self.roots), self.tail, tuple(self.degradations))
                    == (tuple(other.roots), other.tail, tuple(other.degradations)))
        return NotImplemented

    __hash__ = None

    def __reduce__(self):
        return _reseal_tree, (self.roots, self.tail, self.degradations, self._source,
                              self.deferred_verification)

    def __deepcopy__(self, memo):
        # A deep copy is made to be written: a plain, writable tree. Pickling
        # (__reduce__) and copy.copy keep a tree sealed.
        ted = TedFile([copy.deepcopy(root, memo) for root in self.roots], self.tail,
                      list(self.degradations), self._source, self.deferred_verification)
        ted.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return ted


def _seal_tree(ted: TedFile) -> TedFile:
    """Seal a TedFile whose nodes are all sealed: tuples for its lists, a
    new seal generation, the sealed class."""
    ted.roots = _Sealed(ted.roots)
    ted.degradations = _Sealed(ted.degradations)
    ted._seal_generation = next(_SEALS)
    ted.__class__ = _SealedTedFile
    return ted


def _reseal_tree(roots, tail, degradations, source, deferred):
    return _seal_tree(TedFile(roots, tail, degradations, source, deferred))


def is_sealed(ted) -> bool:
    """Whether ``ted`` is a sealed tree (``parse(data, sealed=True)`` or a
    tree ted_edit sealed before returning it)."""
    return isinstance(ted, _SealedTedFile)


def _seal_view(ted: TedFile) -> TedFile:
    """Seal, in place, a copy-on-write tree of a sealed tree.

    Every node the view does not own is the sealed original's; the walk
    descends only into unsealed nodes (the view's copies, and whatever it
    put in them) and seals them, their bodies, lists and minis. Returns
    ``ted``, now sealed, with a new seal generation.
    """
    if type(ted) is not TedFile:
        raise TypeError(f"cannot seal a {type(ted).__name__}")
    stack = [ted.roots]
    while stack:
        nodes = stack.pop()
        for node in nodes:
            if type(node) is _SealedChunkNode:
                continue
            if type(node) is not ChunkNode:
                raise TypeError(f"cannot seal a {type(node).__name__} node")
            body = node.body
            cls = type(body)
            if cls is ChunkBody:
                body.children = _Sealed(body.children)
                body.__class__ = _SealedChunkBody
                stack.append(body.children)
            elif cls is MiniBody:
                for mini in body.minis:
                    if type(mini) is MiniNode:
                        mini.__class__ = _SealedMiniNode
                    elif type(mini) is not _SealedMiniNode:
                        raise TypeError(f"cannot seal a {type(mini).__name__} mini")
                body.minis = _Sealed(body.minis)
                body.__class__ = _SealedMiniBody
            elif cls is RawBody:
                body.__class__ = _SealedRawBody
            elif cls is _SealedChunkBody:
                stack.append(body.children)
            elif cls not in (_SealedMiniBody, _SealedRawBody):
                raise TypeError(f"cannot seal a {cls.__name__} body")
            node.__class__ = _SealedChunkNode
    return _seal_tree(ted)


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
    errors. Patterns address chunk paths only: MiniNode is terminal.
    ``sealed`` grammars build sealed trees (``parse(data, sealed=True)``)."""

    sealed = False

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
# The same grammar, building sealed trees.
_SEALED_V1_GRAMMAR = copy.copy(V1_GRAMMAR)
_SEALED_V1_GRAMMAR.sealed = True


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
    if grammar.sealed:
        return _build_sealed(data, hdr_off, type_id, raw_word, body_start, body_end,
                             path, grammar)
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
                MiniNode(mid, bytes(data[off + 2:rend]), _tuple_new(RelSpan, (off - hdr_off, rend - off, _RELATIVE_TO)))
                for mid, off, rend in frames
            ]
            return ChunkNode(type_id, raw_word, MiniBody(minis), span)
    return ChunkNode(type_id, raw_word, RawBody(bytes(data[body_start:body_end])), span)


def _build_sealed(data: bytes, hdr_off: int, type_id: int, raw_word: int,
                  body_start: int, body_end: int, path: Path,
                  grammar: Grammar) -> ChunkNode:
    """_build_node, building the sealed classes (each object is made as its
    base class and sealed by one ``__class__`` store)."""
    span = SrcSpan(hdr_off, body_end - hdr_off)
    kind = grammar.kind_for(path)
    if kind == "chunks":
        frames = _tile_chunks(data, body_start, body_end)
        if frames is not None:
            body = ChunkBody(_Sealed([
                _build_sealed(data, off, ct, cw, off + 8, cend,
                              path + (("c", ct),), grammar)
                for ct, cw, off, cend in frames
            ]))
            body.__class__ = _SealedChunkBody
            node = ChunkNode(type_id, raw_word, body, span)
            node.__class__ = _SealedChunkNode
            return node
    elif kind == "minis":
        frames = _tile_minis(data, body_start, body_end)
        if frames is not None:
            minis = []
            for mid, off, rend in frames:
                mini = MiniNode(mid, bytes(data[off + 2:rend]), _tuple_new(RelSpan, (off - hdr_off, rend - off, _RELATIVE_TO)))
                mini.__class__ = _SealedMiniNode
                minis.append(mini)
            body = MiniBody(_Sealed(minis))
            body.__class__ = _SealedMiniBody
            node = ChunkNode(type_id, raw_word, body, span)
            node.__class__ = _SealedChunkNode
            return node
    body = RawBody(bytes(data[body_start:body_end]))
    body.__class__ = _SealedRawBody
    node = ChunkNode(type_id, raw_word, body, span)
    node.__class__ = _SealedChunkNode
    return node


_tuple_new = tuple.__new__  # SrcSpan(a, b) without the named tuple's Python __new__


# --- span-free memos of sealed nodes (RT6, 2026-10-24) ----------------------
#
# A sealed chunk node cannot change, so a value computed from its content
# stays that value while the node lives: the object roster's per-record
# decode, read five times by one placement and twice by one delete, is
# computed once per record. ``span_free_memo(node)`` is a dict for such
# values, one per sealed chunk node, found by the node's identity and only
# while that very node lives (a weak reference, checked on every lookup, so
# a reused id never meets another node's memo). A re-spanned copy
# (``_shifted``) has its original's content with other spans, so it shares
# its original's memo: a value stored there must be a function of the
# node's type ids, size words, bodies, mini ids and payloads only, never of
# any span. Unsealed nodes (a copy-on-write view's own, a writer's new
# ones) have no memo: they can change.

class _MemoRef(weakref.ref):
    __slots__ = ("key",)


_SPAN_FREE_MEMOS: dict[int, tuple[_MemoRef, dict]] = {}


def _forget_memo(ref, _memos=_SPAN_FREE_MEMOS):
    """A memo's node died: drop its entry, unless the id already carries a
    newer node's (the dict is bound here, so a callback during interpreter
    shutdown still finds it)."""
    entry = _memos.get(ref.key)
    if entry is not None and entry[0] is ref:
        _memos.pop(ref.key, None)


def _attach_memo(node, memo) -> None:
    ref = _MemoRef(node, _forget_memo)
    ref.key = id(node)
    _SPAN_FREE_MEMOS[ref.key] = (ref, memo)


def span_free_memo(node) -> dict | None:
    """The memo of the sealed chunk node ``node`` (made on first use), or
    None for any other node. Store only values computed from the node's
    content without reading a span (see above)."""
    if type(node) is not _SealedChunkNode:
        return None
    entry = _SPAN_FREE_MEMOS.get(id(node))
    if entry is not None and entry[0]() is node:
        return entry[1]
    memo = {}
    _attach_memo(node, memo)
    return memo


def _shifted(node: ChunkNode, delta: int) -> ChunkNode:
    """A sealed copy of the sealed subtree ``node`` with every chunk span
    moved by ``delta``: what parse builds for the same bytes ``delta``
    further on (the grammar's decisions depend on a body's path and bytes,
    not its offset). Mini spans are relative to their chunk and raw bodies
    hold no span, so every leaf body is shared; only the chunk nodes are
    new (about 0.7 us each: a 2,000-record object list, 12k chunks, ~8 ms;
    before RT7 every one of its 56k minis was a new node too, ~33 ms). The
    leaf children of a chunk body are copied in its own loop. A copied node
    whose body is a chunk list shares its original's span-free memo (leaf
    copies start without one, which only costs a lookup's miss)."""
    body = node.body
    cls = type(body)
    if cls is _SealedChunkBody:
        children = []
        append = children.append
        for child in body.children:
            child_body = child.body
            if type(child_body) is _SealedChunkBody:
                append(_shifted(child, delta))
                continue
            offset, length = child.src_span
            moved_child = ChunkNode(child.type_id, child.raw_size_word, child_body,
                                    _tuple_new(SrcSpan, (offset + delta, length)))
            moved_child.__class__ = _SealedChunkNode
            append(moved_child)
        moved = ChunkBody(_Sealed(children))
        moved.__class__ = _SealedChunkBody
    elif cls is _SealedMiniBody or cls is _SealedRawBody:
        moved = body
    else:
        raise TypeError(f"cannot move a {cls.__name__} body")
    offset, length = node.src_span
    out = ChunkNode(node.type_id, node.raw_size_word, moved,
                    _tuple_new(SrcSpan, (offset + delta, length)))
    out.__class__ = _SealedChunkNode
    entry = _SPAN_FREE_MEMOS.get(id(node))
    if entry is not None and entry[0]() is node:
        _attach_memo(out, entry[1])
    return out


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


def _parse_python_roots(data: bytes, grammar: Grammar) -> tuple[list[ChunkNode], int]:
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
    return roots, pos


def _parse(data: bytes, grammar: Grammar) -> TedFile:
    # The loader's first-use check calls the reference walk above.
    from . import _native

    sealed: bool = grammar.sealed
    has_native_grammar: bool = grammar is V1_GRAMMAR or grammar is _SEALED_V1_GRAMMAR
    roots: list[ChunkNode] | None
    pos: int
    if _native.native is not None and type(data) is bytes and has_native_grammar:
        roots, pos = _native.native.parse_roots(data, _native.make_context(grammar))
        if roots is None:
            raise TedParseError("root-level chunk body overruns EOF", pos, ())
    else:
        roots, pos = _parse_python_roots(data, grammar)
    ted = TedFile(roots=roots, tail=bytes(data[pos:]),
                  degradations=_collect_degradations(roots, grammar))
    ted._source = bytes(data)  # cached source for to_bytes(use_cache=True)
    return _seal_tree(ted) if sealed else ted


def parse(data: bytes, *, sealed: bool = False) -> TedFile:
    """Parse .ted bytes under the fixed v1 grammar. No tuning parameters,
    by design.

    ``sealed=True`` returns a read-only tree: every attribute write on its
    nodes, bodies and minis, every change to its lists, and every write of
    its roots, tail, degradations or kept source raises SealedTreeError.
    It stays the parse of ``data``, so gates and ted_edit reuse it without
    checking it again (``can_reuse``). The default tree is writable.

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
        return _parse(data, _SEALED_V1_GRAMMAR if sealed else V1_GRAMMAR)
    finally:
        if enabled:
            gc.enable()


def parse_reusing(data: bytes, tree: "TedFile | None" = None) -> TedFile:
    """``parse(data)``, or ``tree`` when it is exactly that parse.

    Lets a chain of gates over the same bytes share one parse. A gate must
    prove its property of the bytes, so a supplied ``tree`` stands in for
    the parse only when ``can_reuse(tree, data)``; any other tree --
    modified in place, another file's, a copy whose framing moved, not a
    TedFile -- is declined and ``data`` is parsed instead.
    """
    if tree is not None and can_reuse(tree, data):
        return tree
    return parse(data)


def can_reuse(tree, data) -> bool:
    """Whether ``tree`` may stand in for ``parse(data)``.

    A sealed tree kept the bytes it was parsed from (or, for a tree
    ted_edit sealed, the bytes it was proven to encode) and cannot have
    changed since: it stands in for exactly those bytes, by identity or
    one comparison. Any other tree is checked against ``data`` in full
    (``tree_represents``).
    """
    if isinstance(tree, _SealedTedFile):
        source = tree._source
        if source is not None and (source is data or source == data):
            return True
    return tree_represents(tree, data)


def tree_represents(tree, data) -> bool:
    """Whether ``tree`` is exactly what ``parse(data)`` builds.

    Checks, without building anything: the roots and every chunk's
    children tile their bytes, each chunk's type id, size word and span
    are its header's, each body has the kind the grammar gives its path
    and decodes to (a raw body at a decoded path only where the bytes do
    not tile, recorded in ``degradations``), every mini's id, length, span
    and payload, and every raw payload and the tail equal the bytes.
    Equal to ``tree == parse(data)`` (the kept source and the verification
    flag are not part of a tree's value), at the cost of the comparisons
    only: about 30 ms against a 80 ms parse on a 5 MB land map. Sealed
    trees skip it (``can_reuse``).
    """
    if not isinstance(tree, TedFile) or type(tree.roots) not in _SEQUENCES:
        return False
    if type(data) is not bytes:
        data = bytes(data)
    try:
        return _represents(tree, data, V1_GRAMMAR)
    except (AttributeError, IndexError, TypeError, ValueError, struct.error):
        return False


def _represents(tree: TedFile, data: bytes, grammar: Grammar) -> bool:
    unpack, kind_for, startswith = _CHUNK_HEADER.unpack_from, grammar.kind_for, data.startswith
    n, pos, frames = len(data), 0, []
    for root in tree.roots:
        if n - pos < 8:
            return False
        type_id, raw_word = unpack(data, pos)
        end = pos + 8 + (raw_word & _SIZE_MASK)
        if end > n:
            return False
        frames.append((root, pos, end, (("c", type_id),)))
        pos = end
    if n - pos >= 8 or type(tree.tail) is not bytes or tree.tail != data[pos:]:
        return False
    degradations = []
    stack = frames[::-1]
    while stack:
        node, offset, end, path = stack.pop()
        if type(node) not in _CHUNK_NODES:
            return False
        type_id, raw_word = unpack(data, offset)
        span, node_type, node_word = node.src_span, node.type_id, node.raw_size_word
        if type(span) is not SrcSpan:
            return False
        span_offset, span_length = span
        if (node_type != type_id or node_word != raw_word or span_offset != offset
                or span_length != end - offset or type(node_type) is not int
                or type(node_word) is not int or type(span_offset) is not int
                or type(span_length) is not int):
            return False
        body, start, kind = node.body, offset + 8, kind_for(path)
        cls = _BASE.get(type(body))
        if cls is ChunkBody:
            children = body.children
            if kind != "chunks" or type(children) not in _SEQUENCES:
                return False
            pos, framed = start, []
            for child in children:
                if end - pos < 8:
                    return False
                child_type, child_word = unpack(data, pos)
                child_end = pos + 8 + (child_word & _SIZE_MASK)
                if child_end > end:
                    return False
                framed.append((child, pos, child_end, path + (("c", child_type),)))
                pos = child_end
            if pos != end:
                return False
            stack.extend(reversed(framed))
        elif cls is MiniBody:
            minis = body.minis
            if kind != "minis" or type(minis) not in _SEQUENCES:
                return False
            pos = start
            for mini in minis:
                if type(mini) not in _MINI_NODES:
                    return False
                payload, rel_span, mini_id = mini.payload, mini.rel_span, mini.mini_id
                if type(rel_span) is not RelSpan:
                    return False
                offset, length, relative_to = rel_span
                size = len(payload)
                if (offset != pos - span_offset or length != size + 2 or data[pos] != mini_id
                        or relative_to != _RELATIVE_TO or type(relative_to) is not str
                        or data[pos + 1] != size or type(payload) is not bytes
                        or not startswith(payload, pos + 2) or type(mini_id) is not int
                        or type(offset) is not int or type(length) is not int):
                    return False
                pos += size + 2
            if pos != end:
                return False
        elif cls is RawBody:
            payload = body.payload
            if (type(payload) is not bytes or len(payload) != end - start
                    or not startswith(payload, start)):
                return False
            if kind != "raw":
                tile = _tile_chunks if kind == "chunks" else _tile_minis
                if tile(data, start, end) is not None:
                    return False  # parse would have decoded this body
                degradations.append(Degradation(path, offset))
        else:
            return False
    found = tree.degradations
    if type(found) not in _SEQUENCES or len(found) != len(degradations):
        return False
    for got, want in zip(found, degradations):
        if (type(got) is not Degradation or not _same(got.path, want.path)
                or not _same(got.offset, want.offset)):
            return False
    return True


def _same(value, want) -> bool:
    """Equal and of the very types parse builds, element by element (a
    float offset or a list path compares equal, but is not the parse)."""
    if type(value) is not type(want):
        return False
    if type(want) is tuple:
        return len(value) == len(want) and all(map(_same, value, want))
    return value == want


_CHUNK_NODES = frozenset((ChunkNode, _SealedChunkNode))
_MINI_NODES = frozenset((MiniNode, _SealedMiniNode))
_SEQUENCES = frozenset((list, tuple, _Sealed))
_BASE = {ChunkBody: ChunkBody, MiniBody: MiniBody, RawBody: RawBody,
         _SealedChunkBody: ChunkBody, _SealedMiniBody: MiniBody, _SealedRawBody: RawBody}


def body_kind(body) -> type:
    """RawBody, MiniBody or ChunkBody for a body of either a sealed or an
    unsealed tree (None for anything else): compare kinds with this, not
    ``type(body)``, since a sealed body is a subclass."""
    return _BASE.get(type(body))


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


class _EncodeClasses(NamedTuple):
    chunk_node: tuple[type[ChunkNode], type[ChunkNode]]
    chunk_body: tuple[type[ChunkBody], type[ChunkBody]]
    mini_node: tuple[type[MiniNode], type[MiniNode]]
    mini_body: tuple[type[MiniBody], type[MiniBody]]
    raw_body: tuple[type[RawBody], type[RawBody]]
    sealed_tuple: type[_Sealed]


def _try_encode_roots(
    roots: list[ChunkNode] | tuple[ChunkNode, ...], tail: bytes | None,
) -> bytes | None:
    from . import _native

    # An accelerator built before the encoder was added still parses; Python encodes then.
    native_encode: Callable[..., bytes | None] | None = getattr(
        _native.native, "encode_roots", None,
    )
    if native_encode is None:
        return None
    classes: _EncodeClasses = _EncodeClasses(
        chunk_node=(ChunkNode, _SealedChunkNode),
        chunk_body=(ChunkBody, _SealedChunkBody),
        mini_node=(MiniNode, _SealedMiniNode),
        mini_body=(MiniBody, _SealedMiniBody),
        raw_body=(RawBody, _SealedRawBody),
        sealed_tuple=_Sealed,
    )
    return native_encode(roots, tail, classes)


def encode_chunk(node: ChunkNode, path: Path) -> bytes:
    """Encode one chunk as ``TedFile.to_bytes`` encodes it at ``path``."""
    # ``path`` only names nodes in TedWriteError, which the Python writer raises on fallback;
    # a path that is not a tuple keeps the Python writer's own TypeError.
    if type(path) is tuple:
        encoded: bytes | None = _try_encode_roots([node], b"")
        if encoded is not None:
            return encoded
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


# --- checkpointed whole-tree passes -------------------------------------------
#
# ted_edit.verify_full re-encodes, parses and compares a whole map (130-150
# ms of pure Python on a 5 MB map). On a worker thread that holds the GIL
# in 5 ms slices, every Qt-to-Python callback of the GUI thread waits for
# one: input during the check ran 2-5x slower (RT3, 2026-10-24). These
# passes call a caller's ``checkpoint()`` about every CHECKPOINT_UNITS
# nodes, whatever the tree's shape, so the caller can yield (wait with the
# GIL released while its GUI is busy) or abort by raising. Each pass builds
# or returns its own result and writes nothing it was given, so an
# exception from the checkpoint leaves no partial state. The plain passes
# (parse, to_bytes, ==) are untouched.

# Work units between two checkpoint calls (a chunk node or a mini is one
# unit), chosen for a call about every 0.2-0.5 ms on a 5 MB land map.
CHECKPOINT_UNITS = {"encode": 768, "parse": 256, "compare": 768}

# A body of more children or minis than this is walked in runs of this
# many, with a tick after each run, so a wide body cannot hold the GIL for
# its whole length; smaller bodies (every record of a real map) are done in
# one go, at no extra cost. A call can thus come at most WIDE_RUN units
# late: the gap between two calls is under every + WIDE_RUN units.
WIDE_RUN = 64


class _Ticker:
    """Calls ``checkpoint()`` once at least ``every`` units have passed.
    ``done`` counts the units before the latest call (for tests)."""

    __slots__ = ("checkpoint", "every", "units", "done")

    def __init__(self, checkpoint, every):
        self.checkpoint, self.every, self.units, self.done = checkpoint, every, 0, 0

    def add(self, units):
        self.units += units
        if self.units >= self.every:
            self.done += self.units
            self.units = 0
            self.checkpoint()

    def flush(self):
        """Call now, before a long C-level stretch (making a wide body's
        tuple and freeing its list)."""
        self.done += self.units
        self.units = 0
        self.checkpoint()


def to_bytes_checkpointed(ted: TedFile, checkpoint, every: int | None = None) -> bytes:
    """``ted.to_bytes(use_cache=False)``, calling ``checkpoint()`` between
    nodes (see CHECKPOINT_UNITS)."""
    hint = len(ted._source) if ted._source is not None else 0
    return bytes(_encode_checkpointed(ted, checkpoint, every, size_hint=hint))


def _encode_checkpointed(ted: TedFile, checkpoint, every: int | None = None,
                         size_hint: int = 0) -> bytearray:
    """to_bytes_checkpointed's buffer. Every chunk is written in place into
    one buffer (``size_hint`` bytes up front, doubled when short) and each
    container's size word patched after its children: no large body is
    copied again at each level above it, nor the buffer by its growth,
    which were the longest stretches between two checkpoints."""
    ticker = _Ticker(checkpoint, every or CHECKPOINT_UNITS["encode"])
    out = bytearray(size_hint)
    if size_hint:
        checkpoint()  # after the allocation, a stretch of its own on a large map
    pos = 0
    for root in ted.roots:
        pos = _encode_into(out, pos, root, (("c", root.type_id),), ticker)
    end = _put(out, pos, ted.tail)
    del out[end:]
    return out


def _put(out: bytearray, pos: int, data) -> int:
    """Write ``data`` at ``pos``, growing ``out`` by doubling when short (a
    slice assignment past the end grows it to the exact size each time,
    copying the whole buffer at every write)."""
    end = pos + len(data)
    if end > len(out):
        out += bytes(max(end - len(out), len(out)))
    out[pos:end] = data
    return end


_HEADER_GAP = bytes(8)
_RAW_RUN = 1 << 18  # bytes of a raw payload copied between two ticks


def _encode_into(out: bytearray, pos: int, node, path, ticker) -> int:
    body = node.body
    kind = _BASE.get(type(body))
    if kind is ChunkBody:
        at = pos
        pos = _put(out, pos, _HEADER_GAP)
        for child in body.children:
            pos = _encode_into(out, pos, child, path + (("c", child.type_id),), ticker)
    elif kind is MiniBody and len(body.minis) > WIDE_RUN:
        at = pos
        pos = _put(out, pos, _HEADER_GAP)
        minis = body.minis
        for start in range(0, len(minis), WIDE_RUN):
            run = minis[start:start + WIDE_RUN]
            pos = _put(out, pos, _encode_body(MiniBody(run), path))  # its checks and errors
            ticker.add(len(run))
    elif kind is RawBody and len(body.payload) > _RAW_RUN:
        # A large raw body (a heightfield) is copied in runs, a tick after each.
        at = pos
        pos = _put(out, pos, _HEADER_GAP)
        payload = memoryview(body.payload)
        for start in range(0, len(payload), _RAW_RUN):
            pos = _put(out, pos, payload[start:start + _RAW_RUN])
            ticker.add(WIDE_RUN)
    else:
        end = _put(out, pos, _encode_chunk(node, path))
        ticker.add(1 + len(body.minis) if kind is MiniBody else 1)
        return end
    size = pos - at - 8
    if size >= _BIT31:
        raise TedWriteError("chunk body length would collide with bit 31", path)
    # as _encode_chunk: length recomputed, bit 31 carried verbatim (s6.3)
    _CHUNK_HEADER.pack_into(out, at, node.type_id, (node.raw_size_word & _BIT31) | size)
    ticker.add(1)
    return pos


def parse_checkpointed(data: bytes, checkpoint, every: int | None = None) -> TedFile:
    """``parse(data, sealed=True)``, calling ``checkpoint()`` between nodes
    (see CHECKPOINT_UNITS). Builds the same tree; the collector is paused
    and restored as in parse, also when the checkpoint raises."""
    ticker = _Ticker(checkpoint, every or CHECKPOINT_UNITS["parse"])
    grammar = _SEALED_V1_GRAMMAR
    enabled = gc.isenabled()
    gc.disable()
    try:
        roots, degradations = [], []
        pos, n = 0, len(data)
        while n - pos >= 8:  # s5.3 top-level termination, as _parse
            type_id, raw_word = _CHUNK_HEADER.unpack_from(data, pos)
            body_end = pos + 8 + (raw_word & _SIZE_MASK)
            if body_end > n:
                raise TedParseError("root-level chunk body overruns EOF", pos, ())
            roots.append(_build_ticking(data, pos, type_id, raw_word, pos + 8, body_end,
                                        (("c", type_id),), grammar, ticker, degradations))
            pos = body_end
        ted = TedFile(roots=roots, tail=bytes(data[pos:]), degradations=degradations)
        ted._source = bytes(data)
        return _seal_tree(ted)
    finally:
        if enabled:
            gc.enable()


# Above this many items, making a body's tuple and freeing the list it came
# from are stretches worth a call each: CPython makes a tuple subclass in
# three passes over the items' reference counts and frees a list in a
# fourth, about 3 ms and 1 ms at 100,000 items (a real map's widest body
# has about 2,000).
_FLUSH_WIDTH = 4096


def _tile_run(chunks, data, pos, end):
    """The next frames of the body [pos:end), at most WIDE_RUN of them, as
    _tile_chunks (``chunks``) or _tile_minis frame them, with the same
    checks; None where the body does not tile."""
    frames = []
    if chunks:
        while pos < end and len(frames) < WIDE_RUN:
            if end - pos < 8:
                return None
            type_id, raw_word = _CHUNK_HEADER.unpack_from(data, pos)
            child_end = pos + 8 + (raw_word & _SIZE_MASK)
            if child_end > end:
                return None
            frames.append((type_id, raw_word, pos, child_end))
            pos = child_end
    else:
        while pos < end and len(frames) < WIDE_RUN:
            if end - pos < 2:
                return None
            rec_end = pos + 2 + data[pos + 1]
            if rec_end > end:
                return None
            frames.append((data[pos], pos, rec_end))
            pos = rec_end
    return frames


def _build_ticking(data, hdr_off, type_id, raw_word, body_start, body_end, path, grammar,
                   ticker, degradations):
    """_build_sealed with a tick per node and per run of WIDE_RUN minis.

    A body is tiled and built a run of frames at a time, so no stretch
    covers a whole wide body and no frame list of it is kept (freeing one
    was a stretch of its own). Should a later run not tile, the body is raw
    after all: what was built of it is dropped, its degradations with it,
    and the result is parse's (decode-or-degrade, s5.2). Degradations are
    recorded as the leaves are built, in header-offset order, the order
    _collect_degradations gives."""
    span = SrcSpan(hdr_off, body_end - hdr_off)
    kind = grammar.kind_for(path)
    if kind == "chunks":
        mark, children, pos = len(degradations), [], body_start
        while pos < body_end:
            run = _tile_run(True, data, pos, body_end)
            if run is None:
                del degradations[mark:]
                children = None
                break
            for ct, cw, off, cend in run:
                children.append(_build_ticking(data, off, ct, cw, off + 8, cend,
                                               path + (("c", ct),), grammar, ticker,
                                               degradations))
            pos = run[-1][-1]
        if children is not None:
            wide = len(children) > _FLUSH_WIDTH
            if wide:
                ticker.flush()
            body = ChunkBody(_Sealed(children))
            if wide:
                ticker.flush()
                del children  # freeing the list is a stretch of its own
            body.__class__ = _SealedChunkBody
            node = ChunkNode(type_id, raw_word, body, span)
            node.__class__ = _SealedChunkNode
            ticker.add(1)
            return node
    elif kind == "minis":
        minis, pos = [], body_start
        while pos < body_end:
            run = _tile_run(False, data, pos, body_end)
            if run is None:
                minis = None
                break
            minis += _sealed_minis(data, run, hdr_off)
            pos = run[-1][-1]
            ticker.add(len(run))
        if minis is not None:
            wide = len(minis) > _FLUSH_WIDTH
            if wide:
                ticker.flush()
            body = MiniBody(_Sealed(minis))
            if wide:
                ticker.flush()
                del minis
            body.__class__ = _SealedMiniBody
            node = ChunkNode(type_id, raw_word, body, span)
            node.__class__ = _SealedChunkNode
            ticker.add(1)
            return node
    body = RawBody(bytes(data[body_start:body_end]))
    body.__class__ = _SealedRawBody
    node = ChunkNode(type_id, raw_word, body, span)
    node.__class__ = _SealedChunkNode
    if kind != "raw":
        degradations.append(Degradation(path, hdr_off))
    ticker.add(1)
    return node


def _sealed_minis(data, frames, hdr_off):
    minis = []
    for mid, off, rend in frames:
        mini = MiniNode(mid, bytes(data[off + 2:rend]), _tuple_new(RelSpan, (off - hdr_off, rend - off, _RELATIVE_TO)))
        mini.__class__ = _SealedMiniNode
        minis.append(mini)
    return minis


class _Run:
    """The children of a wide chunk body (or the roots) from ``start`` on,
    still to compare; each pop pushes the next WIDE_RUN pairs."""

    __slots__ = ("left", "right", "start")

    def __init__(self, left, right, start):
        self.left, self.right, self.start = left, right, start


def trees_equal_checkpointed(a: TedFile, b: TedFile, checkpoint,
                             every: int | None = None) -> bool:
    """``a == b`` for two trees (roots, tail and degradations; a tuple and
    a list of equal items compare equal, as sealed trees compare), calling
    ``checkpoint()`` between nodes (see CHECKPOINT_UNITS)."""
    if (a.tail != b.tail or len(a.roots) != len(b.roots)
            or tuple(a.degradations) != tuple(b.degradations)):
        return False
    ticker = _Ticker(checkpoint, every or CHECKPOINT_UNITS["compare"])
    stack = [_Run(a.roots, b.roots, 0)]
    while stack:
        item = stack.pop()
        if type(item) is _Run:
            left, right, start = item.left, item.right, item.start
            stop = start + WIDE_RUN
            if stop < len(left):
                stack.append(_Run(left, right, stop))
            stack.extend(zip(reversed(left[start:stop]), reversed(right[start:stop])))
            continue
        x, y = item
        if type(x) not in _CHUNK_NODES or type(y) not in _CHUNK_NODES:
            if x != y:
                return False
            continue
        if (x.type_id != y.type_id or x.raw_size_word != y.raw_size_word
                or x.src_span != y.src_span):
            return False
        bx, by = x.body, y.body
        kx, ky = _BASE.get(type(bx)), _BASE.get(type(by))
        if kx is ChunkBody and ky is ChunkBody:
            cx, cy = bx.children, by.children
            if len(cx) != len(cy):
                return False
            if len(cx) > WIDE_RUN:
                stack.append(_Run(cx, cy, 0))
            else:
                stack.extend(zip(reversed(cx), reversed(cy)))
            ticker.add(1)
        elif kx is MiniBody and ky is MiniBody and len(bx.minis) > WIDE_RUN:
            mx, my = bx.minis, by.minis
            if len(mx) != len(my):
                return False
            for start in range(0, len(mx), WIDE_RUN):
                if tuple(mx[start:start + WIDE_RUN]) != tuple(my[start:start + WIDE_RUN]):
                    return False
                ticker.add(min(WIDE_RUN, len(mx) - start))
            ticker.add(1)
        else:
            if bx != by:
                return False
            ticker.add(1 + len(bx.minis) if kx is MiniBody else 1)
    return True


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
                (id(m), m.mini_id, id(m.payload), m.rel_span)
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
            body = MiniBody([MiniNode(m.mini_id, m.payload, m.rel_span)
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


# --- local staging of length-changing edits (RT5, 2026-10-24) ---------------
#
# restage() turns a copy-on-write view of a sealed tree, edited in any way
# (records removed or added, payloads resized), into the after bytes and a
# sealed tree of exactly those bytes, without encoding the untouched nodes or
# parsing the result. Every sealed node of the view is the before tree's own
# node, provably at a position the before tree had it, so its bytes are a
# slice of the before bytes; every unsealed node (an owned copy or a node a
# writer made) is encoded here. A node whose offset moved is re-spanned:
# the before tree's sealed subtree is copied with shifted chunk spans
# (``_shifted``; mini spans are relative to their chunk, so its mini bodies
# are shared as they are), the view's own nodes are updated in place before
# sealing. Shared siblings that are consecutive in the before tree are
# placed as one run (``shared_run``): one slice of the before bytes, one
# degradation lookup and one delta.

class _NotLocal(Exception):
    """The view is not one restage can prove; take the full path."""


class TreeMismatch(Exception):
    """restage found a node of the before tree that the edit rewrote not
    matching the before bytes at its span: the sealed tree is not the parse
    of those bytes (only an explicit object-level write can make one so),
    and the edit, planned on it, would write what the tree says."""


class _Restage:
    """One restage walk: the after pieces, offsets and checks."""

    __slots__ = ("view", "pieces", "pos", "copies", "degradations", "before_degradations",
                 "degradation_offsets", "leaves", "seen")

    def __init__(self, before: bytes, private: "CopyOnWrite") -> None:
        self.view = memoryview(before)
        self.pieces = []
        self.pos = 0
        # an owned copy -> the before tree's node it copies
        self.copies = {id(copy_): original for original, copy_ in private.replaced.values()}
        self.degradations = []
        self.before_degradations = tuple(private.original.degradations)
        self.degradation_offsets = [d.offset for d in self.before_degradations]
        self.leaves = []
        self.seen = set()

    def place_all(self, nodes, originals, path, kept):
        """Place ``nodes`` in turn; return them as placed. ``originals`` is
        the before tree's list this one was copied from, and ``kept`` says
        that it was at ``path`` there too (the grammar decodes a body by its
        path, so a subtree keeps its decoding only under an unchanged path).
        A sealed node must then be one of ``originals``, by identity and in
        the same relative order; under a changed path none can be shared.
        A copy keeps the path for its own children only when it is the copy
        of one of ``originals`` with its type id unchanged."""
        out = []
        index, count = 0, len(originals)
        ids = None
        copies = self.copies
        run = []  # consecutive shared siblings, consecutive in the before tree too
        for node in nodes:
            if type(node) is _SealedChunkNode:
                if not kept:
                    raise _NotLocal(f"a shared node under {path!r}, whose path changed")
                if index < count and originals[index] is node:
                    index += 1
                    run.append(node)
                    continue
                if run:
                    self.shared_run(run, out)
                    run = []
                while index < count and originals[index] is not node:
                    index += 1
                if index == count:
                    raise _NotLocal("a shared node is not where the before tree has it")
                index += 1
                run.append(node)
            else:
                if run:
                    self.shared_run(run, out)
                    run = []
                original = copies.get(id(node))
                child_kept = False
                if kept and original is not None and original.type_id == node.type_id:
                    if ids is None:
                        ids = {id(other) for other in originals}
                    child_kept = id(original) in ids
                out.append(self.written(node, path + (("c", node.type_id),), child_kept))
        if run:
            self.shared_run(run, out)
        return out

    def shared_run(self, run, out):
        """Place a run of shared siblings that are consecutive in the before
        tree: one slice of the before bytes (siblings tile their parent's
        body, so their spans are contiguous, which is checked), one
        degradation lookup, one delta for every node of the run."""
        first = run[0].src_span
        cursor = first.offset
        for node in run:
            span = node.src_span
            if span.offset != cursor:
                raise _NotLocal("shared siblings are not contiguous in the before bytes")
            cursor += span.length
        start = self.pos
        length = cursor - first.offset
        self.pieces.append(self.view[first.offset:cursor])
        self.pos = start + length
        delta = start - first.offset
        if self.degradation_offsets:
            low = bisect.bisect_left(self.degradation_offsets, first.offset)
            high = bisect.bisect_left(self.degradation_offsets, cursor)
            self.degradations.extend(Degradation(d.path, d.offset + delta)
                                     for d in self.before_degradations[low:high])
        if delta == 0:
            out.extend(run)
        else:
            out.extend([_shifted(node, delta) for node in run])

    def check_original(self, original, path):
        """The before tree's node an owned copy was made from (the content
        the edit started from) is what the before bytes hold at its span:
        its header, and its whole body unless it is a chunk list (whose
        children are placed, and checked, one by one)."""
        span = original.src_span
        view = self.view
        if type(original) is not _SealedChunkNode or span.offset + span.length > len(view):
            raise TreeMismatch(f"the copied node at {path!r} is not the before tree's")
        type_id, word = _CHUNK_HEADER.unpack_from(view, span.offset)
        body = original.body
        cls = type(body)
        if (type_id != original.type_id or word != original.raw_size_word
                or 8 + (word & _SIZE_MASK) != span.length):
            raise TreeMismatch(f"the before bytes at {span.offset} do not frame {path!r}")
        start, end = span.offset + 8, span.offset + span.length
        if cls is _SealedRawBody:
            # As bytes: a memoryview compares element by element (a map's
            # 814 KB zone leaf took 1.7 ms; the copy and memcmp 0.1 ms).
            same = view[start:end].tobytes() == body.payload
        elif cls is _SealedMiniBody:
            same = view[start:end] == _encode_body(body, path)
        else:
            same = cls is _SealedChunkBody
        if not same:
            raise TreeMismatch(f"the before bytes at {span.offset} are not {path!r} as the "
                               "before tree holds it")

    def written(self, node, path, kept):
        if type(node) is not ChunkNode or id(node) in self.seen:
            raise _NotLocal(f"cannot place the node at {path!r}")
        self.seen.add(id(node))
        start = self.pos
        header = len(self.pieces)
        self.pieces.append(b"")
        self.pos = start + 8
        body = node.body
        cls = type(body)
        original = self.copies.get(id(node))
        if original is not None:
            self.check_original(original, path)
        if cls is ChunkBody:
            if V1_GRAMMAR.kind_for(path) != "chunks":
                raise _NotLocal(f"the grammar does not decode chunks at {path!r}")
            originals = (original.body.children
                         if original is not None and type(original.body) is _SealedChunkBody
                         else ())
            body.children = self.place_all(body.children, originals, path, kept)
        elif cls is MiniBody:
            pos = self.pos
            pieces = self.pieces
            for mini in body.minis:
                payload = mini.payload
                if type(mini) is not MiniNode or type(payload) is not bytes or len(payload) > 255:
                    raise _NotLocal(f"cannot place a mini at {path!r}")
                size = len(payload)
                mini.rel_span = RelSpan(pos - start, size + 2)
                pieces.append(bytes((mini.mini_id, size)))
                pieces.append(payload)
                pos += size + 2
            self.pos = pos
            self.leaves.append((node, path))
        elif cls is RawBody:
            if type(body.payload) is not bytes:
                raise _NotLocal(f"cannot place the raw body at {path!r}")
            self.pieces.append(body.payload)
            self.pos += len(body.payload)
            self.leaves.append((node, path))
            if V1_GRAMMAR.kind_for(path) != "raw":
                self.degradations.append(Degradation(path, start))
        else:
            raise _NotLocal(f"cannot place a {cls.__name__} at {path!r}")
        length = self.pos - start - 8
        if length >= _BIT31:
            raise _NotLocal(f"the body at {path!r} would collide with bit 31")
        word = (node.raw_size_word & _BIT31) | length
        self.pieces[header] = _CHUNK_HEADER.pack(node.type_id, word)
        node.raw_size_word = word
        node.src_span = SrcSpan(start, length + 8)
        return node


def restage(private: "CopyOnWrite", before: bytes):
    """The after bytes and the sealed tree of an edited copy-on-write view of
    the sealed tree of ``before``, or None when the view is not one this can
    prove (the caller then encodes and parses in full).

    Proves, without encoding untouched nodes or parsing: every sealed node
    in the view is the before tree's own, under the copy of its own parent
    (or among the roots) and in the before order, and every ancestor of it is
    the copy of its own before-tree ancestor with the type id it had there,
    so its bytes are its span of ``before`` and its path, which the grammar
    decodes it by, is unchanged; every unsealed chunk body is
    where the grammar decodes chunks and frames its children by
    construction; every unsealed mini or raw chunk re-decodes from the
    after bytes (``decode_chunk``, the parser's own decoder) to the node as
    placed, spans included; the tail is the before tail. The tree returned
    is then what ``parse(after)`` builds (the grammar is position-independent;
    ``verify_full`` checks it in full later): sealed, with ``_source`` the
    after bytes and ``deferred_verification`` set. It is ``private.tree``,
    with its own nodes re-spanned in place and every moved shared subtree
    replaced by a re-spanned sealed copy (``_shifted``). Whether the result
    satisfies an edit script or the edit's postconditions is the caller's
    to check.

    Also proves that every before-tree node the edit copied to rewrite is
    what the before bytes hold (``TreeMismatch`` otherwise): an edit never
    writes content the before tree holds but its bytes do not.

    On None the view keeps its content (nothing the encoder reads changed:
    spans and size words' length bits are recomputed by every encode).
    """
    original = private.original
    tree = private.tree
    if (type(original) is not _SealedTedFile or type(tree) is not TedFile
            or not can_reuse(original, before) or type(tree.tail) is not bytes
            or tree.tail != original.tail):
        return None
    try:
        walk = _Restage(before, private)
        roots = walk.place_all(tree.roots, original.roots, (), True)
        pieces = walk.pieces
        pieces.append(tree.tail)
        after = b"".join(pieces)
        for node, path in walk.leaves:
            if decode_chunk(after, node.src_span.offset, path) != node:
                raise _NotLocal(f"the after bytes re-decode {path!r} to another node")
    except (_NotLocal, TedParseError, TypeError, ValueError, OverflowError, struct.error):
        return None
    tree.roots = roots
    tree.degradations = walk.degradations
    tree._source = after
    tree.deferred_verification = True
    return after, _seal_view(tree)
