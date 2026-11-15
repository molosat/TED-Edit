"""Byte-faithful Environment panel (dialog 134), OBSERVED 2026-10-12.

Editor decompile and Ryloth land captures at
captures/env establish Add
1084, Remove 1089, current combo 1095, Mirror Sun 1183, and Environment
Set Save/Load/Merge 1100/1101/1102. Reproduction:
a local evidence script; capture bytes are never vendored.

Records are c:1/c:100/c:4/c:6 mini streams; current is mini 25 in the raw
c:1/c:100/c:8 marker. Current-record mirrors reuse ted_edit's registry
concomitant planner. Only Load/Merge rebuild the supported-weather mask.
Save exports the complete list body, including its optional empty c:5
terminator (present in set1.tee). Imports accept records with or without
that terminator, and refuse other content. Load's out-of-range clamp is
THEORY; preserving valid indices is OBSERVED at both 0 and 1.

Add encodes constructor field values, with uninitialized bloom_size
deliberately zeroed. Mirror Sun uses the executable's binary32 R2D
constant 57.295776, not 180/pi; every intermediate rounds to binary32.
Force Fill Light Alignment is UI state only (e3_remove == e4_unforce).
"""
from __future__ import annotations

import math
import struct
from numbers import Integral

from . import ted_edit, ted_fields, ted_populate
from .ted_format import (
    ChunkBody, ChunkNode, MiniBody, MiniNode, RawBody, RelSpan, SrcSpan, TedFile,
    TedParseError, TedWriteError, parse,
)
from .ted_views import MapView

__all__ = ["EnvSetRefusal", "env_count", "current_env", "add_env",
           "remove_env", "select_env", "mirror_sun", "export_tee",
           "load_tee", "merge_tee"]

_ENV = (("c", 1), ("c", 0x100))
_LIST = _ENV + (("c", 4),)
_MARKER = _ENV + (("c", 8),)
_TPROPS = (("c", 1), ("c", 0x101), ("c", 0))
_NEW = SrcSpan(0, 0)
_NEW_MINI = RelSpan(0, 0)


class EnvSetRefusal(Exception):
    """Named-category refusal; input bytes and external state stay untouched."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def _f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as exc:
        raise EnvSetRefusal("invalid-value", "arithmetic exceeds binary32") from exc


def _encoded(nodes):
    return TedFile(list(nodes), b"", []).to_bytes(use_cache=False)


def _one(ted, path, body_type):
    matches = ted.find_all(path)
    if len(matches) != 1 or not isinstance(matches[0].body, body_type):
        raise EnvSetRefusal("structure-ambiguous", f"expected one decoded {path!r}")
    return matches[0]


def _mini(record, ident, length=None):
    matches = [m for m in record.body.minis if m.mini_id == ident]
    if (len(matches) != 1
            or (length is not None and len(matches[0].payload) != length)):
        raise EnvSetRefusal("structure-ambiguous", f"invalid or duplicate mini {ident:#x}")
    return matches[0]


def _records(listing):
    children = listing.body.children
    records = list(children)
    if (records and records[-1].type_id == 5
            and isinstance(records[-1].body, RawBody)
            and records[-1].body.payload == b""):
        records.pop()
    if not records or any(r.type_id != 6 or not isinstance(r.body, MiniBody)
                          or not r.body.minis for r in records):
        raise EnvSetRefusal("structure-ambiguous", "expected environment records and optional empty c:5")
    return records


def _marker_cell(marker):
    # Decode locally: the shared grammar intentionally keeps c:8 raw.
    payload = marker.body.payload
    pos, cells = 0, []
    while pos < len(payload):
        if pos + 2 > len(payload) or pos + 2 + payload[pos + 1] > len(payload):
            raise EnvSetRefusal("structure-ambiguous", "current marker does not mini-tile")
        end = pos + 2 + payload[pos + 1]
        if payload[pos] == 0x25:
            cells.append((pos + 2, end))
        pos = end
    if len(cells) != 1 or cells[0][1] - cells[0][0] != 4:
        raise EnvSetRefusal("structure-ambiguous", "expected one u32 current marker mini 0x25")
    return cells[0][0]


def _open(raw):
    if not isinstance(raw, bytes):
        raise EnvSetRefusal("invalid-arguments", "map must be bytes")
    try:
        ted = parse(raw)
        if ted.to_bytes(use_cache=False) != raw:
            raise EnvSetRefusal("structure-ambiguous", "map does not round-trip byte-for-byte")
        kind = ted_populate.header_kind(ted)
        if kind not in ("land", "space"):
            raise EnvSetRefusal("unsupported-kind", "Environment Set requires land or space")
        if kind == "space":
            # No inferred space layout: support only the same proven paths.
            for path, body in ((_LIST, ChunkBody), (_MARKER, RawBody),
                               (_ENV + (("c", 2),), RawBody)):
                try:
                    _one(ted, path, body)
                except EnvSetRefusal as exc:
                    raise EnvSetRefusal("unsupported-kind", "space map lacks the supported environment paths") from exc
        listing = _one(ted, _LIST, ChunkBody)
        records = _records(listing)
        marker = _one(ted, _MARKER, RawBody)
        offset = _marker_cell(marker)
        index = struct.unpack_from("<I", marker.body.payload, offset)[0]
        if index >= len(records):
            raise EnvSetRefusal("structure-ambiguous", "current environment index is out of range")
        return ted, listing, records, marker, index
    except TedParseError as exc:
        raise EnvSetRefusal("parse-error", str(exc)) from exc
    except ted_populate.PopulateRefusal as exc:
        raise EnvSetRefusal(exc.error_class, str(exc)) from exc


def env_count(raw: bytes) -> int:
    """Number of records; dialog 134 Add/Remove captures, OBSERVED 2026-10-12."""
    return len(_open(raw)[2])


def current_env(raw: bytes) -> int:
    """Zero-based current combo index (1095), OBSERVED 2026-10-12."""
    return _open(raw)[4]


def _constructor(number):
    # Field values in the constructor's serialization order, not a blob.
    # Constructor angles use f32(degrees*pi)/180; Mirror Sun differs.
    angle = lambda degrees: _f32(_f32(_f32(degrees) * _f32(math.pi)) / 180.0)
    values = (
        (0x00, (1.0, 1.0, 1.0)), (0x01, (0.75, 0.75, 0.75)),
        (0x02, (0.75, 0.75, 0.75)), (0x03, (1.0, 1.0, 1.0)),
        (0x04, (0.0, 0.0, 0.0)), (0x05, 0.75), (0x06, 0.5), (0x07, 0.5),
        (0x08, angle(0)), (0x09, angle(120)), (0x0A, angle(210)),
        (0x0B, angle(45)), (0x0C, angle(-10)), (0x0D, angle(-10)),
        (0x13, 0), (0x14, f"Environment {number}"), (0x10, False),
        (0x11, 1000.0), (0x12, 10000.0), (0x0F, (1.0, 1.0, 1.0)),
        (0x15, (0.3, 0.3, 0.7)), (0x29, ""), (0x17, (0.5, 0.5, 0.5)),
        (0x19, ""), (0x1A, ""), (0x1B, 1.0), (0x1C, 1.0),
        (0x1D, 0.0), (0x1E, 0.0), (0x1F, 0.0), (0x20, 0.0), (0x21, 0.0),
        (0x24, 0.9), (0x23, 0.0), (0x28, 0.0),
        (0x2B, 0.0), (0x2C, 2.0), (0x2D, 500.0), (0x2E, 30.0),
        (0x2F, "W_Clouds00"),
    )
    minis = []
    for ident, value in values:
        if isinstance(value, str):
            payload = value.encode("ascii") + b"\0"
        elif isinstance(value, tuple):
            payload = struct.pack("<3f", *value)
        elif ident == 0x13:
            payload = struct.pack("<I", value)
        elif ident == 0x10:
            payload = bytes((value,))
        else:
            payload = struct.pack("<f", value)
        minis.append(MiniNode(ident, payload, _NEW_MINI))
    return ChunkNode(6, 0, MiniBody(minis), _NEW)


def _refresh(ted: TedFile, records: list[ChunkNode], index: int) -> list[ted_edit.PlannedWrite]:
    # Plan companions only. Re-encoding primaries would corrupt verbatim
    # imports (notably radian angles and the uninitialized bloom mini).
    kind: str = ted_populate.header_kind(ted)
    # Fresh space maps have fog mirrors but no terrain/cloud mirror owner.
    # Keep the existing terrain-bearing path strict, including on legacy space.
    has_terrain: bool = bool(ted.find_all((("c", 1), ("c", 0x101))))
    mirror_kind: str = "land" if kind == "land" or has_terrain else "space"
    view: MapView = MapView(ted, kind=mirror_kind)
    writes: list[ted_edit.PlannedWrite] = []
    try:
        for row in ted_fields.REGISTRY.values():
            if (not row.name.startswith("env.") or not row.concomitants
                    or any(c.get("derive") == "weather-mask" for c in row.concomitants)):
                continue
            if mirror_kind == "space" and row.applicability == "land":
                continue
            payload = _mini(records[index], row.mini_id).payload
            value = row.codec.decode(payload)
            op = ted_edit.SetField(row.name, {"env": index}, value)
            # Paths, rather than registry UI applicability, gate space maps.
            primary = ted_edit.resolve_write(view, op, mirror_kind)
            writes.extend(ted_edit._concomitant_writes(view, row, op, primary))
        for write in writes:
            occurrence = write.resolved.occurrence
            node, _, _ = ted_edit._locate_occurrence(ted, occurrence["path"])
            if "raw_offset" in occurrence:
                off, length = occurrence["raw_offset"], occurrence["raw_length"]
                body = node.body.payload
                node.body.payload = body[:off] + write.new_payload + body[off + length:]
            else:
                node.payload = write.new_payload
    except (ted_edit.TedEditError, ted_fields.CodecInvalid) as exc:
        raise EnvSetRefusal("mirror-refused", str(exc)) from exc
    return writes


def _weather_mask(ted, records):
    header = _one(ted, (("c", 0),), MiniBody)
    target = _mini(header, 4, 4)
    row = ted_fields.REGISTRY["env.weather"]
    mask = 0
    try:
        for record in records:
            weather = row.codec.decode(_mini(record, row.mini_id, 4).payload)
            mask |= struct.unpack("<I", ted_edit._weather_mask_payload([weather], target.payload))[0]
    except (ted_edit.TedEditError, ted_fields.CodecInvalid) as exc:
        raise EnvSetRefusal("invalid-weather", str(exc)) from exc
    target.payload = struct.pack("<I", mask)
    return target.payload


def _finish(ted, index, *, refresh=False, weather=False):
    marker = _one(ted, _MARKER, RawBody)
    off = _marker_cell(marker)
    body = marker.body.payload
    marker.body.payload = body[:off] + struct.pack("<I", index) + body[off + 4:]
    expected_marker = marker.body.payload
    expected_list = _encoded([_one(ted, _LIST, ChunkBody)])
    try:
        # Fresh spans and degradation bookkeeping before registry resolution.
        staged, _, records, _, _ = _open(ted.to_bytes(use_cache=False))
        writes = _refresh(staged, records, index) if refresh else []
        mask = _weather_mask(staged, records) if weather else None
        result = staged.to_bytes(use_cache=False)
        checked, listing, _, checked_marker, actual_index = _open(result)
        if (actual_index != index or checked_marker.body.payload != expected_marker
                or _encoded([listing]) != expected_list):
            raise EnvSetRefusal("readback-failed", "environment list/current bytes differ")
        for write in writes:
            occurrence = write.resolved.occurrence
            node, _, _ = ted_edit._locate_occurrence(checked, occurrence["path"])
            if "raw_offset" in occurrence:
                off, length = occurrence["raw_offset"], occurrence["raw_length"]
                actual = node.body.payload[off:off + length]
            else:
                actual = node.payload
            if actual != write.new_payload:
                raise EnvSetRefusal("readback-failed", "current environment mirror differs")
        if mask is not None and _mini(_one(checked, (("c", 0),), MiniBody), 4, 4).payload != mask:
            raise EnvSetRefusal("readback-failed", "weather mask differs")
        return result
    except TedWriteError as exc:
        raise EnvSetRefusal("write-error", str(exc)) from exc


def add_env(raw: bytes) -> bytes:
    """Add 1084: append defaults, select old count; keep weather mask.

    OBSERVED e0->e1_add, e1_add->e2_add2, e10_remove0->e11_add;
    bloom_size alone is normalized to zero (editor leaves it uninitialized).
    """
    ted, listing, records, _, _ = _open(raw)
    listing.body.children.insert(len(records), _constructor(len(records) + 1))
    return _finish(ted, len(records), refresh=True)


def remove_env(raw: bytes) -> bytes:
    """Remove 1089: refuse the last record; select max(old index-1, 0).

    OBSERVED e2->e3, e5->e6, e9->e10 (index 0), e12->e13 (middle).
    """
    ted, listing, records, _, index = _open(raw)
    if len(records) == 1:
        raise EnvSetRefusal("last-environment", "cannot remove the last environment")
    del listing.body.children[index]
    return _finish(ted, max(index - 1, 0), refresh=True)


def select_env(raw: bytes, index: int) -> bytes:
    """Combo 1095: select index and refresh mirrors; e11->e12, e13->e14."""
    ted, _, records, _, _ = _open(raw)
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(records):
        raise EnvSetRefusal("invalid-index", "environment index must be an in-range integer")
    return _finish(ted, int(index), refresh=True)


def mirror_sun(raw: bytes) -> bytes:
    """1183: change only current fill1_z/fill1_tilt; e4->e5, e8->e9.

    OBSERVED R2D at exe 0x140bd3b00 is f32(57.295776), not f32(180/pi).
    """
    ted, _, records, _, index = _open(raw)
    record = records[index]
    try:
        sun_z = ted_fields.f32.decode(_mini(record, 8, 4).payload)
        sun_tilt = ted_fields.f32.decode(_mini(record, 0x0B, 4).payload)
    except ted_fields.CodecInvalid as exc:
        raise EnvSetRefusal("invalid-value", "sun angles must be finite binary32") from exc
    r2d, d2r = _f32(57.295776), _f32(math.pi / 180.0)
    angle = _f32(_f32(sun_z * r2d) + 180.0)
    if angle >= 360.0:
        angle = _f32(angle - 360.0)
    tilt = _f32(-_f32(sun_tilt * r2d))
    _mini(record, 9, 4).payload = struct.pack("<f", _f32(angle * d2r))
    _mini(record, 0x0C, 4).payload = struct.pack("<f", _f32(tilt * d2r))
    return _finish(ted, index)


def export_tee(raw: bytes) -> bytes:
    """Save 1100: exact c:1/c:100/c:4 body; e5_mirror equals set1.tee."""
    return _encoded([_open(raw)[1]])[8:]


def _tee(raw):
    if not isinstance(raw, bytes) or not raw:
        raise EnvSetRefusal("invalid-tee", "environment set must contain record bytes")
    # Reuse the fixed grammar at its proven path, with no parser extensions.
    def wrap(ident, body):
        return struct.pack("<II", ident, len(body)) + body
    wrapped = wrap(1, wrap(0x100, wrap(4, raw)))
    try:
        ted = parse(wrapped)
        if ted.to_bytes(use_cache=False) != wrapped:
            raise EnvSetRefusal("invalid-tee", "environment set does not round-trip")
        listing = _one(ted, _LIST, ChunkBody)
        records = _records(listing)
        if _encoded(listing.body.children) != raw:
            raise EnvSetRefusal("invalid-tee", "environment set has trailing bytes")
        return listing, records
    except (TedParseError, EnvSetRefusal) as exc:
        raise EnvSetRefusal("invalid-tee", "expected mini-framed c:6 records and optional empty c:5 terminator") from exc


def load_tee(raw: bytes, tee_bytes: bytes) -> bytes:
    """Load 1101: replace verbatim, refresh mirrors, OR weather across records.

    OBSERVED e6+set1->e7, e14+set1->e15 (retain valid index 0/1).
    THEORY: clamp an out-of-range old index to the new count minus one.
    """
    ted, listing, records, _, index = _open(raw)
    incoming, new_records = _tee(tee_bytes)
    # A record-only import retains the destination's optional terminator.
    suffix = incoming.body.children[len(new_records):] or listing.body.children[len(records):]
    listing.body.children = new_records + suffix
    return _finish(ted, min(index, len(new_records) - 1), refresh=True, weather=True)


def merge_tee(raw: bytes, tee_bytes: bytes) -> bytes:
    """Merge 1102: append, keep current, reset four imported cloud fields.

    OBSERVED e7+set1->e8, e15+set1->e16: 2B=0, 2C=2, 2D=500,
    2F=W_Clouds00; all other imported minis remain verbatim.
    """
    ted, listing, records, _, index = _open(raw)
    _, new_records = _tee(tee_bytes)
    for record in new_records:
        for ident, value in ((0x2B, 0.0), (0x2C, 2.0), (0x2D, 500.0)):
            _mini(record, ident, 4).payload = struct.pack("<f", value)
        _mini(record, 0x2F).payload = b"W_Clouds00\0"
    listing.body.children[len(records):len(records)] = new_records
    return _finish(ted, index, refresh=True, weather=True)
