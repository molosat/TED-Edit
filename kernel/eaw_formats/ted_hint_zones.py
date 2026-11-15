"""Lossless AI hint-zone payloads at TED c:1/c:0x10B.

OBSERVED: TED-Edit audit passes 22 and step-3, 2026-10-09. Only
known leaves are mini lists; other leaves remain opaque. Decoded fields are
views of raw records, so untouched float bit patterns are never re-encoded.
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from numbers import Real

_CHUNK = struct.Struct("<II")
_CONTAINER = 0x80000000
_SIZE_MASK = 0x7fffffff
COLOUR_MINI_ID = 0x06
RGBA_COMPONENTS = 4
_RGBA = struct.Struct("<4f")
# OBSERVED: TED-Edit pass29, DAT_140f08820 (0xAARRGGBB).
ZONE_PALETTE = ((255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255),
                (255, 255, 0, 255), (255, 0, 255, 255), (0, 255, 255, 255))
# OBSERVED: TED-Edit pass30 CellPassabilityType registry. Connection codes
# are bitmasks, unlike the single-slot terrain passability paint codes.
CONNECTION_BITS = {1: "Clear", 2: "Steep", 4: "Obstacle", 8: "RebelWall",
                   16: "EmpireWall", 32: "Water", 64: "Shield",
                   128: "InfantryOnly", 256: "Impassable"}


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
    """One chunk.

    ``parse`` decodes a zone's cell and connection lists (routes 0/7 and
    0/14) lazily when every record has the editor's standard shape: until
    something reads ``children``, such a list keeps only its source body
    (``payload``, as every parsed container does) and encodes as that body.
    Nothing can reach records that were never decoded, so the source bytes
    are exactly what decoding and re-encoding them gives (``parse`` proved
    their framing). Reading ``children`` or assigning any field decodes
    them first; the list then encodes from its children like any other
    container. A large map's zones hold about 50k cell records, and a zone
    edit touches one or two lists."""
    chunk_id: int
    container_flag: bool = False
    payload: bytes = b""
    children: list[Chunk] = field(default_factory=list)
    minis: list[Mini] | None = None

    def __setattr__(self, name, value):
        if name != "children" and self.__dict__.get("_lazy") is not None:
            self.children  # decode from the source body before it changes
        object.__setattr__(self, name, value)

    @property
    def decoded(self) -> bool:
        """False while a lazily read list still holds only its source."""
        return self.__dict__.get("_lazy") is None

    def to_bytes(self) -> bytes:
        if self.container_flag:
            if self.__dict__.get("_lazy") is not None:
                body = self.payload
            else:
                body = b"".join(child.to_bytes() for child in self.children)
        elif self.minis is not None:
            body = b"".join(mini.to_bytes() for mini in self.minis)
        else:
            body = self.payload
        if len(body) > _SIZE_MASK:
            raise ValueError("chunk body exceeds 31-bit size")
        return _CHUNK.pack(self.chunk_id, len(body) | (
            _CONTAINER if self.container_flag else 0)) + body


def _get_children(chunk):
    d = chunk.__dict__
    route = d.get("_lazy")
    if route is not None:
        d["_children"] = _read_chunks(d["payload"], route)
        d["_lazy"] = None
    return d["_children"]


def _set_children(chunk, value):
    d = chunk.__dict__
    d["_lazy"] = None
    d["_children"] = value


# Installed after @dataclass so the generated __init__, __eq__ and __repr__
# go through it like any attribute access.
Chunk.children = property(_get_children, _set_children)

# A cell record as the editor writes every one of them: id 0, a 9-byte
# leaf of mini 0x01 (u16 x, u16 y) and mini 0x02 (u8 flag).
_STANDARD_CELL = re.compile(
    rb"(?:\x00\x00\x00\x00\x09\x00\x00\x00\x01\x04.{4}\x02\x01.)*", re.DOTALL)
# A connection record: id 0, mini 0x01 (u32 or u64 target), mini 0x02 (u32).
_STANDARD_CONNECTION = re.compile(
    rb"(?:\x00\x00\x00\x00(?:\x0c\x00\x00\x00\x01\x04.{4}|\x10\x00\x00\x00\x01\x08.{8})\x02\x04.{4})*", re.DOTALL)
_CELL = struct.Struct("<10xHH2xB")
_XY = struct.Struct("<2H")
_CELL_SIZE = 17
# The bytes every standard cell record has at these offsets (the parts of
# _STANDARD_CELL that are not '.').
_CELL_FIXED = tuple(enumerate(b"\x00\x00\x00\x00\x09\x00\x00\x00\x01\x04")) + ((14, 2), (15, 1))


class _CellFraming:
    """_STANDARD_CELL's fullmatch, read as what it says: the body is whole
    17-byte records, each with the fixed bytes at _CELL_FIXED. One strided
    slice per fixed offset instead of a pattern walk: about 3x faster on a
    map's 46k cells (2026-10-24), and the same verdict on every body (the
    pattern is fixed bytes and single-byte wildcards, DOTALL)."""

    @staticmethod
    def fullmatch(body):
        count, rest = divmod(len(body), _CELL_SIZE)
        if rest:
            return False
        return all(body[offset::_CELL_SIZE].count(value) == count
                   for offset, value in _CELL_FIXED)


# Lists read lazily, by route, with the check that proves their framing.
_LAZY = {(0, 7): _CellFraming, (0, 14): _STANDARD_CONNECTION}


def _node(ident, flag, body):
    node = object.__new__(Chunk)
    node.__dict__.update(chunk_id=ident, container_flag=flag, payload=body,
                         _children=[], minis=None, _lazy=None)
    return node


def standard_cells(chunk: Chunk) -> list[tuple[int, int, int]] | None:
    """The (x, y, flag) records of a cell list that is still undecoded,
    read straight from its source body (every record is then the standard
    17-byte cell, so this equals decoding them); None once it is decoded."""
    if chunk.__dict__.get("_lazy") != (0, 7):
        return None
    return list(_CELL.iter_unpack(chunk.payload))


def standard_cell_keys(chunk: Chunk) -> frozenset[int] | None:
    """The (x, y) identities of a cell list that is still undecoded, each as
    the int ``x | y << 16`` (the u32 at record offset 10), read from its
    source body: ``{x | y << 16 for x, y, _ in standard_cells(chunk)}``
    without a tuple per record. None once the list is decoded."""
    if chunk.__dict__.get("_lazy") != (0, 7):
        return None
    body = chunk.payload
    count = len(body) // _CELL_SIZE
    packed = bytearray(4 * count)
    for index in range(4):
        packed[index::4] = body[10 + index::_CELL_SIZE]
    return frozenset(struct.unpack(f"<{count}I", packed))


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
        node = _node(ident, bool(word & _CONTAINER), body)
        route = path + (ident,)
        if node.container_flag:
            pattern = _LAZY.get(route)
            if pattern is not None and pattern.fullmatch(body):
                # Framing proven; decode the records only when read.
                node.__dict__["_lazy"] = route
            else:
                node.__dict__["_children"] = _read_chunks(body, route)
        elif route in ((0, 0), (0, 15), (0, 14, 0), (0, 7, 0)):
            node.__dict__["minis"] = _read_minis(body)
        chunks.append(node)
        offset = end
    return chunks


def _find(minis: list[Mini], ident: int, size: int | None = None) -> Mini | None:
    return next((m for m in minis if m.mini_id == ident
                 and (size is None or len(m.payload) == size)), None)


def _number(minis: list[Mini], ident: int, fmt: str):
    mini = _find(minis, ident, struct.calcsize("<" + fmt))
    if mini is None:
        return None
    values = struct.unpack("<" + fmt, mini.payload)
    return values[0] if len(values) == 1 else values


def _unsigned_id(minis: list[Mini], ident: int) -> int | None:
    mini = _find(minis, ident)
    if mini is None or len(mini.payload) not in (4, 8):
        return None
    return int.from_bytes(mini.payload, "little", signed=False)


def _text(payload: bytes) -> str:
    # surrogateescape exposes unfamiliar bytes without losing their identity.
    return payload.split(b"\0", 1)[0].decode("ascii", errors="surrogateescape")


def _encode_text(text: str) -> bytes:
    if "\0" in text:
        raise ValueError("text must not contain NUL")
    raw = text.encode("ascii") + b"\0"
    if len(raw) > 255:
        raise ValueError("text exceeds mini payload size")
    return raw


def editor_hint_order(tokens) -> list[str]:
    """Return the editor's hint-map iteration order without changing the input.

    Family wave 2026-10-11: zone+0xD0 is an MSVC unordered_map. Its
    32-bit FNV-1a variant feeds a 31-bit Park-Miller state. Buckets retain
    first-seen order, with byte-sorted tokens inside each bucket. Rehashing
    regroups the current list, not the original insertion sequence.
    """
    def token_bytes(token):
        # Parsed ASCIIZ tokens may expose unfamiliar bytes via surrogateescape.
        return token.encode("ascii", errors="surrogateescape")

    def token_hash(raw):
        value = 0x84222325
        for byte in raw:
            value = ((value ^ byte) * 0x1B3) & 0xffffffff
        # The nine editor vectors pin the 31-bit state entering Park-Miller.
        value &= 0x7fffffff
        value = (value % 127773) * 16807 - (value // 127773) * 2836
        return value + 0x7fffffff if value < 0 else value

    ordered = []
    buckets = 8
    for token in tokens:
        raw = token_bytes(token)
        ordered.append((token, raw, token_hash(raw)))
        if len(ordered) > buckets:
            buckets *= 8 if buckets < 512 else 2
        groups = {}
        for item in ordered:
            groups.setdefault(item[2] & (buckets - 1), []).append(item)
        ordered = [item for group in groups.values()
                   for item in sorted(group, key=lambda item: item[1])]
    return [token for token, _, _ in ordered]


@dataclass(frozen=True)
class Hint:
    token: str
    value: float


@dataclass(frozen=True)
class Connection:
    target_id: int
    code: int


@dataclass
class Zone:
    chunk: Chunk

    @property
    def children(self) -> list[Chunk]:
        return self.chunk.children

    @property
    def minis(self) -> list[Mini]:
        """Raw property minis, in wire order (also editable directly)."""
        properties = next((c for c in self.children if c.chunk_id == 0
                           and c.minis is not None), None)
        if properties is None:
            raise ValueError("zone has no properties leaf")
        return properties.minis

    @property
    def zone_id(self) -> int | None:
        return _unsigned_id(self.minis, 0x02)

    @property
    def zone_id_width(self) -> int | None:
        """Original id payload width; edits never re-encode this mini."""
        mini = _find(self.minis, 0x02)
        width = len(mini.payload) if mini is not None else None
        return width if width in (4, 8) else None

    @property
    def name(self) -> str | None:
        mini = _find(self.minis, 0x01)
        return _text(mini.payload) if mini is not None else None

    @property
    def centre(self) -> tuple[float, float, float] | None:
        return _number(self.minis, 0x05, "3f")

    @property
    def hint_count(self) -> int | None:
        return _number(self.minis, 0x04, "I")

    @property
    def cell_count(self) -> int | None:
        return _number(self.minis, 0x03, "I")

    @property
    def colour(self) -> tuple[float, float, float, float] | None:
        return _number(self.minis, 0x06, "4f")

    @property
    def list_index(self) -> int | None:
        return _number(self.minis, 0x0D, "I")

    def _hint_pairs(self) -> list[tuple[int, int]]:
        pairs = []
        pending = None
        for index, mini in enumerate(self.minis):
            if mini.mini_id == 0x08:
                pending = index
            elif mini.mini_id == 0x09 and len(mini.payload) == 4 and pending is not None:
                pairs.append((pending, index))
                pending = None
        return pairs

    @property
    def hints(self) -> list[Hint]:
        return [Hint(_text(self.minis[token].payload),
                     struct.unpack("<f", self.minis[value].payload)[0])
                for token, value in self._hint_pairs()]

    def _records(self, ident: int):
        for child in self.children:
            if child.chunk_id == ident and child.container_flag:
                for record in child.children:
                    if record.chunk_id == 0 and record.minis is not None:
                        yield record.minis

    @property
    def connections(self) -> list[Connection]:
        result = []
        for minis in self._records(14):
            target, code = _unsigned_id(minis, 1), _number(minis, 2, "I")
            if target is not None and code is not None:
                result.append(Connection(target, code))
        return result

    @property
    def cells(self) -> list[tuple[int, int, int]]:
        result = []
        if all(not (c.chunk_id == 7 and c.container_flag) or not c.decoded
               for c in self.children):
            # Undecoded lists read their records from the source bytes.
            for child in self.children:
                if child.chunk_id == 7 and child.container_flag:
                    result.extend(standard_cells(child))
            return result
        for minis in self._records(7):
            if len(minis) == 2:
                # The editor's record (paint_cells writes it too): mini 1
                # of 4 bytes, then mini 2 of 1 byte. _number would find
                # exactly these two, so read them directly.
                first, second = minis
                if (first.mini_id == 1 and second.mini_id == 2
                        and len(first.payload) == 4 and len(second.payload) == 1):
                    result.append((*_XY.unpack(first.payload), second.payload[0]))
                    continue
            xy, flag = _number(minis, 1, "2H"), _number(minis, 2, "B")
            if xy is not None and flag is not None:
                result.append((*xy, flag))
        return result

    def set_colour(self, colour: tuple[float, float, float, float]) -> None:
        """Replace only one RGBA f32 mini; never infer missing properties."""
        properties: list[Chunk] = [c for c in self.children if c.chunk_id == 0]
        if (len(properties) != 1 or properties[0].container_flag
                or properties[0].minis is None):
            raise ValueError("zone requires exactly one properties leaf")
        matches: list[Mini] = [m for m in properties[0].minis
                               if m.mini_id == COLOUR_MINI_ID]
        if len(matches) != 1 or len(matches[0].payload) != _RGBA.size:
            raise ValueError("zone requires exactly one 16-byte colour mini 0x06")
        if not isinstance(colour, (tuple, list)) or len(colour) != RGBA_COMPONENTS:
            raise ValueError("colour requires four finite RGBA f32 components")
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in colour):
            raise ValueError("colour requires four finite RGBA f32 components")
        try:
            payload: bytes = _RGBA.pack(*colour)
        except (OverflowError, struct.error) as exc:
            raise ValueError("colour requires four finite RGBA f32 components") from exc
        if not all(math.isfinite(value) for value in _RGBA.unpack(payload)):
            raise ValueError("colour requires four finite RGBA f32 components")
        matches[0].payload = payload

    def set_name(self, name: str) -> None:
        raw = _encode_text(name)
        mini = _find(self.minis, 1)
        if mini is None:
            raise ValueError("zone has no name mini")
        mini.payload = raw

    def _list_chunk(self, ident: int) -> Chunk:
        return next(c for c in self.children if c.chunk_id == ident)

    @staticmethod
    def _set_records(node: Chunk, records: list[Chunk]) -> None:
        node.children = records
        node.container_flag = bool(records)
        node.payload = b""
        node.minis = None

    def paint_cells(self, cells) -> None:
        """Append validated, unowned cells in request order (pass30)."""
        if not cells:
            return
        node = self._list_chunk(7)
        records = node.children + [Chunk(0, minis=[
            Mini(1, struct.pack("<2H", x, y)), Mini(2, b"\x01")]) for x, y in cells]
        self._set_records(node, records)
        _find(self.minis, 3, 4).payload = struct.pack("<I", len(self.cells))

    def erase_cells(self, cells) -> None:
        node = self._list_chunk(7)
        cells = set(cells)
        records = [r for r in node.children if not (
            r.chunk_id == 0 and r.minis is not None
            and _number(r.minis, 1, "2H") in cells)]
        if len(records) == len(node.children):
            return
        self._set_records(node, records)
        _find(self.minis, 3, 4).payload = struct.pack("<I", len(self.cells))

    def clear_connections(self) -> None:
        """Reset a populated list to the editor's empty non-container form."""
        if self.connections:
            self._set_records(self._list_chunk(14), [])

    def set_connection_bit(self, target_id, code, id_width, *, clear=False) -> None:
        node = self._list_chunk(14)
        record = next((r for r in node.children if r.chunk_id == 0
                       and r.minis is not None
                       and _unsigned_id(r.minis, 1) == target_id), None)
        if record is None:
            if not clear:
                self._set_records(node, node.children + [Chunk(0, minis=[
                    Mini(1, target_id.to_bytes(id_width, "little")),
                    Mini(2, struct.pack("<I", code))])])
            return
        mini = _find(record.minis, 2, 4)
        old = struct.unpack("<I", mini.payload)[0]
        value = old & ~code if clear else old | code
        if value == old:
            return
        if value:
            mini.payload = struct.pack("<I", value)
        else:
            self._set_records(node, [r for r in node.children if r is not record])

    def set_centre(self, centre) -> None:
        _find(self.minis, 5, 12).payload = struct.pack("<3f", *centre)

    def _count_update(self, delta: int) -> tuple[Mini, bytes]:
        mini = _find(self.minis, 4, 4)
        if mini is None:
            raise ValueError("zone has no hint-count mini")
        count = struct.unpack("<I", mini.payload)[0] + delta
        if not 0 <= count <= 0xffffffff:
            raise ValueError("hint count outside u32 range")
        return mini, struct.pack("<I", count)

    def add_hint(self, token: str, value: float = 0.0) -> None:
        pair = [Mini(8, _encode_text(token)), Mini(9, struct.pack("<f", value))]
        count, raw = self._count_update(1)
        pairs = self._hint_pairs()
        # Empty-zone pairs start after mini 0x0D (pass22). Append logically,
        # then serialize the editor's hint-map order (family wave 2026-10-11).
        insertion = pairs[-1][1] + 1 if pairs else len(self.minis)
        self.minis[insertion:insertion] = pair
        count.payload = raw
        self._order_hints()

    def _order_hints(self, pairs=None) -> None:
        """Reorder only hint slots; unfamiliar minis and raw f32s survive."""
        slots = self._hint_pairs()
        if pairs is None:
            pairs = [(self.minis[t], self.minis[v]) for t, v in slots]
        by_token = {}
        for pair in pairs:
            by_token.setdefault(_text(pair[0].payload), []).append(pair)
        queues = {token: iter(records) for token, records in by_token.items()}
        tokens = editor_hint_order(_text(t.payload) for t, _ in pairs)
        for (t, v), token in zip(slots, tokens):
            self.minis[t], self.minis[v] = next(queues[token])

    def set_hint_value(self, index: int, value: float) -> None:
        _, position = self._hint_pairs()[index]
        self.minis[position].payload = struct.pack("<f", value)

    def set_hint_token(self, index: int, token: str) -> None:
        raw = _encode_text(token)
        pairs = [(self.minis[t], self.minis[v]) for t, v in self._hint_pairs()]
        old_token, value = pairs.pop(index)
        if _text(old_token.payload) == token:
            return  # pass28: an unchanged selection does nothing
        # pass28 section 3: remove the old token and append its replacement.
        pairs.append((Mini(8, raw), value))
        self._order_hints(pairs)

    def remove_hint(self, index: int) -> None:
        token, value = self._hint_pairs()[index]
        count, raw = self._count_update(-1)
        del self.minis[value]
        del self.minis[token]
        count.payload = raw
        self._order_hints()

    def to_bytes(self) -> bytes:
        return self.chunk.to_bytes()


@dataclass
class HintZones:
    chunks: list[Chunk] = field(default_factory=list)

    @property
    def zones(self) -> list[Zone]:
        return [Zone(chunk) for chunk in self.chunks
                if chunk.chunk_id == 0 and chunk.container_flag]

    def zone_by_name(self, name: str) -> Zone | None:
        """Return the first matching zone, or None."""
        return next((zone for zone in self.zones if zone.name == name), None)

    def append_zone(self, centre, name, colour, zone_id, id_width) -> Zone:
        """Append pass29's exact new-zone layout; caller validates identity."""
        props = Chunk(0, minis=[
            Mini(2, zone_id.to_bytes(id_width, "little")),
            Mini(4, struct.pack("<I", 0)), Mini(3, struct.pack("<I", 0)),
            Mini(1, _encode_text(name)), Mini(5, struct.pack("<3f", *centre)),
            Mini(6, struct.pack("<4f", *colour)),
            Mini(13, struct.pack("<I", len(self.zones))),
        ])
        record = Chunk(0, True, children=[props, Chunk(14), Chunk(7), Chunk(15)])
        self.chunks.append(record)
        return Zone(record)

    def delete_zone(self, zone: Zone) -> None:
        """Unlink incoming connections and rewrite surviving list indices."""
        self.chunks.remove(zone.chunk)
        for index, other in enumerate(self.zones):
            for mini in other.minis:
                if mini.mini_id == 13:
                    mini.payload = struct.pack("<I", index)
            for child in other.children:
                if child.chunk_id != 14 or not child.container_flag:
                    continue
                retained = [record for record in child.children
                            if not (record.chunk_id == 0 and record.minis is not None
                                    and _unsigned_id(record.minis, 1) == zone.zone_id)]
                if len(retained) == len(child.children):
                    continue
                child.children = retained
                if not retained:
                    # THEORY: inferred from pass29 new-zone records; no capture
                    # shows a connection list losing its last record.
                    child.container_flag = False
                    child.payload = b""
                    child.minis = None

    def to_bytes(self) -> bytes:
        return b"".join(chunk.to_bytes() for chunk in self.chunks)


def parse(payload: bytes) -> HintZones:
    """Parse the RawBody payload, rejecting incomplete chunk/mini framing."""
    return HintZones(_read_chunks(payload))
