"""Lossless river/road terrain tracks at TED c:1/c:0x101/c:9.

OBSERVED: all 596 tracks in 439 shipped maps; DECOMPILED: retail editor
serializer FUN_1400D6470 and Track page commands through FUN_140081900,
2026-10-10. Property fields include segment width, scrolling, opacity,
texture stretch/clamps and track type. Decoded fields are views of raw bytes;
only explicit width or property edits re-encode their target payloads.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from numbers import Real

from .ted_format import ChunkNode, RawBody, TedFile

_CHUNK = struct.Struct("<II")
_CONTAINER = 0x80000000
_SIZE_MASK = 0x7fffffff
_PATH = (("c", 1), ("c", 0x101), ("c", 9))
DEFAULT_TRACK_TEXTURE = "W_Generic_White.tga"
_TEXTURE_EXTENSIONS = (".tga", ".dds", ".bmp")
_TEXTURE_MAX_BYTES = 255
_ASCII_PRINTABLE_MIN = 32
_ASCII_PRINTABLE_MAX = 126

# Property name, mini ID and little-endian scalar format in leaf 0x101.
_PROPERTIES = (
    ("spacing", 0x00, "f"), ("display_flags", 0x01, "I"),
    ("segment_width", 0x02, "I"), ("u_scroll", 0x03, "f"),
    ("v_scroll", 0x04, "f"), ("opacity", 0x05, "f"),
    ("point_count", 0x06, "I"), ("start_opacity", 0x0A, "f"),
    ("end_opacity", 0x0B, "f"), ("z_adjust", 0x0C, "f"),
    ("u_stretch", 0x0D, "f"), ("clamp_u", 0x0E, "B"),
    ("clamp_v", 0x0F, "B"), ("track_type", 0x10, "I"),
)
_FLOAT_RANGES = {
    "u_scroll": (-1, 1), "v_scroll": (-1, 1), "opacity": (0, 1),
    "start_opacity": (0, 1), "end_opacity": (0, 1),
    "z_adjust": (0, 1000), "u_stretch": (0, 1000),
    "edge1_opacity": (0, 1), "edge2_opacity": (0, 1),
}


@dataclass(frozen=True)
class TrackProperties:
    spacing: float
    display_flags: int
    segment_width: int
    u_scroll: float
    v_scroll: float
    opacity: float
    point_count: int
    start_opacity: float
    end_opacity: float
    z_adjust: float
    u_stretch: float
    clamp_u: bool
    clamp_v: bool
    track_type: int
    edge1_opacity: float
    edge_middle: float
    edge2_opacity: float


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


def _texture_payload(name: str) -> bytes:
    if (not isinstance(name, str) or not name or len(name) > _TEXTURE_MAX_BYTES
            or any(not _ASCII_PRINTABLE_MIN <= ord(c) <= _ASCII_PRINTABLE_MAX or c in "/\\:" for c in name)
            or not name.lower().endswith(_TEXTURE_EXTENSIONS)):
        raise ValueError("texture must be a printable ASCII .tga/.dds/.bmp basename of at most 255 bytes")
    return name.encode("ascii") + b"\0"


def new_track_record(points, *, texture=DEFAULT_TRACK_TEXTURE) -> bytes:
    """Build the new-track encoding OBSERVED in editor saves on 2026-10-11."""
    try:
        positions = [_position_payload(p) for p in points]
    except (TypeError, ValueError, OverflowError, struct.error) as exc:
        raise ValueError("points require three finite f32 components each") from exc
    if len(positions) < 3:
        raise ValueError("a new track requires at least three points")
    texture_raw = _texture_payload(texture)
    defaults = (10.0, 7, 50, 0.0, 0.0, 1.0, len(positions),
                0.0, 0.0, 0.0, 0.0, 0, 0, 1)
    return Chunk(0x100, container_flag=True, children=[
        Chunk(0x101, minis=[Mini(ident, struct.pack("<" + fmt, value))
                           for (_, ident, fmt), value in zip(_PROPERTIES, defaults)]),
        Chunk(0x103, payload=texture_raw),
        Chunk(0x102, minis=[Mini(7, raw) for raw in positions]),
        Chunk(0x104, minis=[Mini(8, struct.pack("<f", 20.0)) for _ in positions]),
        Chunk(0x105, minis=[Mini(9, struct.pack("<f", 1.0)) for _ in range(3)]),
    ]).to_bytes()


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

    def _property_minis(self) -> dict[str, tuple[Mini, str]]:
        """Validate required leaves/scalars without normalizing unknown records."""
        leaves = {}
        for ident in (0x101, 0x105):
            matches = [c for c in self.chunks if c.chunk_id == ident]
            if (len(matches) != 1 or matches[0].container_flag
                    or matches[0].minis is None):
                raise ValueError(f"track requires exactly one 0x{ident:X} leaf")
            leaves[ident] = matches[0].minis
        result = {}
        for name, ident, fmt in _PROPERTIES:
            matches = [m for m in leaves[0x101] if m.mini_id == ident]
            if len(matches) != 1 or len(matches[0].payload) != struct.calcsize(fmt):
                raise ValueError(f"invalid track property mini 0x{ident:02X}")
            result[name] = (matches[0], fmt)
        edges = [m for m in leaves[0x105] if m.mini_id == 9]
        if len(edges) != 3 or any(len(m.payload) != 4 for m in edges):
            raise ValueError("track requires three f32 edge minis 09")
        for name, mini in zip(("edge1_opacity", "edge_middle", "edge2_opacity"), edges):
            result[name] = (mini, "f")
        return result

    @property
    def properties(self) -> TrackProperties:
        """Decode the validated property leaves; leave raw float bits untouched."""
        values = {name: struct.unpack("<" + fmt, mini.payload)[0]
                  for name, (mini, fmt) in self._property_minis().items()}
        for name in ("clamp_u", "clamp_v"):
            values[name] = bool(values[name])
        return TrackProperties(**values)

    def set_property(self, name: str, value: object) -> None:
        """Replace one scalar payload after shape and editor-range validation."""
        if not isinstance(name, str):
            raise ValueError("unknown or read-only track property")
        if name in ("segment_width", "track_type"):
            if name == "track_type" and isinstance(value, str):
                value = {"shoreline": 0, "road": 1, "river": 2}.get(value.lower())
            low, high = (1, 100) if name == "segment_width" else (0, 2)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in {low}..{high}")
        elif name in ("clamp_u", "clamp_v"):
            if not isinstance(value, (bool, int)) or value not in (0, 1):
                raise ValueError(f"{name} must be bool or integer 0/1")
        elif name in _FLOAT_RANGES:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite real number")
            try:
                value = _f32(float(value))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"{name} must be a finite f32") from exc
            low, high = _FLOAT_RANGES[name]
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be a finite f32 in {low}..{high}")
        else:
            raise ValueError("unknown or read-only track property")
        mini, fmt = self._property_minis()[name]
        mini.payload = struct.pack("<" + fmt, value)

    @property
    def texture(self) -> str:
        leaf = next((c for c in self.chunks if c.chunk_id == 0x103
                     and not c.container_flag), None)
        return (leaf.payload.split(b"\0", 1)[0].decode(
            "ascii", errors="surrogateescape") if leaf is not None else "")

    def set_texture(self, name: str) -> None:
        """Replace only the unique texture leaf's ASCIIZ payload."""
        payload = _texture_payload(name)
        leaves = [c for c in self.chunks if c.chunk_id == 0x103]
        if (len(leaves) != 1 or leaves[0].container_flag
                or leaves[0].minis is not None):
            raise ValueError("track requires exactly one 0x103 texture leaf")
        leaves[0].payload = payload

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

    def _point_records(self):
        """Validate the coupled point/width/count shape before topology edits."""
        leaves = {}
        for ident, mid, size in ((0x102, 7, 12), (0x104, 8, 4)):
            matches = [c for c in self.chunks if c.chunk_id == ident]
            if len(matches) != 1 or matches[0].minis is None:
                raise ValueError("track requires unique point and width leaves")
            records = [m for m in matches[0].minis if m.mini_id == mid]
            if any(len(m.payload) != size for m in records):
                raise ValueError("invalid point or width mini size")
            leaves[ident] = (matches[0].minis, records)
        counts = self._minis(0x101, 6)
        if (len(counts) != 1 or len(counts[0].payload) != 4
                or self.point_count != len(leaves[0x102][1])
                or self.point_count != len(leaves[0x104][1])):
            raise ValueError("track point, width and declared counts must match")
        return leaves[0x102], leaves[0x104], counts[0]

    def move_point(self, index: int, position) -> None:
        (unused, points), _, _ = self._point_records()
        if type(index) is not int or not 0 <= index < len(points):
            raise IndexError("control point index out of range")
        points[index].payload = _position_payload(position)

    def add_point(self, index: int, position, width: float) -> None:
        """Insert explicit point/width minis and increment the existing count."""
        (point_list, points), (width_list, widths), count = self._point_records()
        if type(index) is not int or not 0 <= index <= len(points):
            raise IndexError("control point insertion index out of range")
        point_raw = _position_payload(position)
        value = _f32(float(width))
        if not math.isfinite(value):
            raise ValueError("width must be finite f32")
        count_raw = struct.pack("<I", len(points) + 1)
        for minis, records, mid, raw in (
                (point_list, points, 7, point_raw),
                (width_list, widths, 8, struct.pack("<f", value))):
            at = (next(i for i, m in enumerate(minis) if m is records[index])
                  if index < len(records) else len(minis))
            minis.insert(at, Mini(mid, raw))
        count.payload = count_raw

    def delete_point(self, index: int) -> None:
        (point_list, points), (width_list, widths), count = self._point_records()
        if type(index) is not int or not 0 <= index < len(points):
            raise IndexError("control point index out of range")
        # Remove by identity, never dataclass equality (coincident points exist).
        for minis, record in ((point_list, points[index]), (width_list, widths[index])):
            at = next(i for i, m in enumerate(minis) if m is record)
            del minis[at]
        count.payload = struct.pack("<I", len(points) - 1)


def _position_payload(position) -> bytes:
    if len(position) != 3:
        raise ValueError("position requires three finite f32 components")
    raw = struct.pack("<3f", *position)
    if not all(math.isfinite(v) for v in struct.unpack("<3f", raw)):
        raise ValueError("position requires three finite f32 components")
    return raw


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
