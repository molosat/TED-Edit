"""Typed, before-image-addressed edits of opaque TED record families.

Used by ted_edit's planner, script derivation and readback. Family codecs own
serialization; this module owns identity, constraints, conflicts and evidence
gates. No family chunk is synthesized when absent.

ResetZoneConnections matches Reset AI Hint Zones (dialog 148, control 1116):
clear every populated connections child to the new-zone empty leaf encoding,
preserving all other zone bytes. It requires ZONE_RESET_WRITES_VERIFIED and
cannot share a batch with another zone operation.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from . import ted_decals as decals, ted_hint_zones as zones, ted_tracks as tracks
from .ted_format import ChunkNode, RawBody


@dataclass(frozen=True)
class AddDecal:
    position: tuple
    render_mode: int = 0
    angle: float = 0.0
    scale: tuple = (10.0, 10.0)
    intensity: float = 1.0
    picker: tuple = (0, 0)


@dataclass(frozen=True)
class SetDecal:
    decal_index: int
    expected: bytes  # complete Decal.to_bytes() from the before image
    field_name: str
    value: object


@dataclass(frozen=True)
class DeleteDecal:
    decal_index: int
    expected: bytes


@dataclass(frozen=True)
class SetTrackProperty:
    track_index: int
    property_name: str
    value: object


@dataclass(frozen=True)
class SetTrackTexture:
    track_index: int
    texture: str


@dataclass(frozen=True)
class SetTrackWidth:
    track_index: int
    point_index: int
    value: float


@dataclass(frozen=True)
class SetPointWidth:
    track_index: int
    point_index: int
    value: float


@dataclass(frozen=True)
class MovePoint:
    track_index: int
    point_index: int
    to: tuple


@dataclass(frozen=True)
class AddPoint:
    track_index: int
    point_index: int  # insertion index in the before-image point roster
    position: tuple
    width: float


@dataclass(frozen=True)
class DeletePoint:
    track_index: int
    point_index: int


@dataclass(frozen=True)
class AddTrack:
    record: bytes  # one complete, caller-supplied track; no invented defaults


@dataclass(frozen=True)
class DeleteTrack:
    track_index: int


@dataclass(frozen=True)
class AddZone:
    centre: tuple
    name: str | None = None
    colour: tuple | None = None
    zone_id: int | None = None


@dataclass(frozen=True)
class DeleteZone:
    zone_id: int


@dataclass(frozen=True)
class PaintZoneCells:
    zone_id: int
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class EraseZoneCells:
    zone_id: int
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ConnectZones:
    zone_id: int
    other_id: int
    code: int


@dataclass(frozen=True)
class DisconnectZones:
    zone_id: int
    other_id: int
    code: int


@dataclass(frozen=True)
class ResetZoneConnections:
    pass


@dataclass(frozen=True)
class AutoConnectZones:
    pass


@dataclass(frozen=True)
class SetZoneCentre:
    zone_id: int
    centre: tuple[float, float, float]


@dataclass(frozen=True)
class SetZoneColour:
    zone_id: int
    colour: tuple[float, float, float, float]


@dataclass(frozen=True)
class SetZoneName:
    zone_id: int
    name: str


@dataclass(frozen=True)
class AddHint:
    zone_id: int
    token: str
    value: float = 0.0


@dataclass(frozen=True)
class RemoveHint:
    zone_id: int
    token: str


@dataclass(frozen=True)
class SetHintValue:
    zone_id: int
    token: str
    value: float


@dataclass(frozen=True)
class SetHintToken:
    zone_id: int
    token: str  # before-image token identity
    to: str


DECAL_OPS = (AddDecal, SetDecal, DeleteDecal)
TRACK_OPS = (SetTrackProperty, SetTrackTexture, SetTrackWidth, SetPointWidth, MovePoint,
             AddPoint, DeletePoint, AddTrack, DeleteTrack)
ZONE_CELL_OPS = (PaintZoneCells, EraseZoneCells)
ZONE_CONNECTION_OPS = (ConnectZones, DisconnectZones)
ZONE_GEOMETRY_OPS = ZONE_CELL_OPS + ZONE_CONNECTION_OPS + (SetZoneCentre,)
ZONE_OPS = (AddZone, DeleteZone, SetZoneName, SetZoneColour, AddHint, RemoveHint, SetHintValue,
            SetHintToken, ResetZoneConnections, AutoConnectZones) + ZONE_GEOMETRY_OPS
FAMILY_OPS = DECAL_OPS + TRACK_OPS + ZONE_OPS
PATHS = {
    "decals": (("c", 1), ("c", 0x101), ("c", 6)),
    "tracks": (("c", 1), ("c", 0x101), ("c", 9)),
    "zones": (("c", 1), ("c", 0x10B)),
}
DECAL_FIELDS = {
    "render_mode": ((2, "I"),), "position": ((3, "3f"),),
    "angle": ((4, "f"),), "scale": ((5, "2f"),),
    "intensity": ((6, "f"),), "picker": ((7, "I"), (8, "I")),
}


def _api():
    from . import ted_edit
    return ted_edit


def family(op):
    if isinstance(op, DECAL_OPS):
        return "decals"
    if isinstance(op, TRACK_OPS):
        return "tracks"
    return "zones"


def _flag(op):
    if isinstance(op, AutoConnectZones):
        return "ZONE_AUTO_CONNECT_WRITES_VERIFIED"
    if isinstance(op, ResetZoneConnections):
        return "ZONE_RESET_WRITES_VERIFIED"
    if isinstance(op, ZONE_CELL_OPS):
        return "ZONE_CELL_WRITES_VERIFIED"
    if isinstance(op, ZONE_CONNECTION_OPS):
        return "ZONE_CONNECTION_WRITES_VERIFIED"
    if isinstance(op, SetZoneCentre):
        return "ZONE_CENTRE_WRITES_VERIFIED"
    if isinstance(op, SetZoneColour):
        return "ZONE_COLOUR_WRITES_VERIFIED"
    if isinstance(op, (AddZone, DeleteZone)):
        return "ZONE_MEMBERSHIP_WRITES_VERIFIED"
    if isinstance(op, AddDecal):
        return "DECAL_ADD_VERIFIED"
    if isinstance(op, DeleteDecal):
        return "DECAL_DELETE_VERIFIED"
    if isinstance(op, SetDecal):
        return ("DECAL_POSITION_WRITES_VERIFIED" if op.field_name == "position"
                else "DECAL_WRITES_VERIFIED")
    if isinstance(op, (AddTrack, DeleteTrack)):
        return "TRACK_MEMBERSHIP_WRITES_VERIFIED"
    if isinstance(op, SetTrackTexture):
        return "TRACK_TEXTURE_WRITES_VERIFIED"
    if isinstance(op, TRACK_OPS):
        return "TRACK_WRITES_VERIFIED"
    if isinstance(op, SetZoneName):
        return "HINT_ZONE_NAME_WRITES_VERIFIED"
    if isinstance(op, RemoveHint):
        return "HINT_ZONE_REMOVE_VERIFIED"
    if isinstance(op, SetHintToken):
        return "HINT_ZONE_TOKEN_WRITES_VERIFIED"
    return "HINT_ZONE_WRITES_VERIFIED"


def _node(ted, name):
    api = _api()
    path = PATHS[name]
    if any(path[:len(d.path)] == d.path for d in ted.degradations):
        raise api.DegradedRegion(f"{name} family is in a degraded region")
    nodes = ted.find_all(path)
    if not nodes:
        raise api.FieldAbsent(f"{name} family chunk is absent")
    if len(nodes) != 1:
        raise api.DuplicateTarget(f"{name} family chunk is duplicated")
    for depth in range(1, len(path)):
        if len(ted.find_all(path[:depth])) != 1:
            raise api.DuplicateTarget(f"{name} family ancestor path is ambiguous")
    if not isinstance(nodes[0], ChunkNode) or not isinstance(nodes[0].body, RawBody):
        raise api.CodecMismatch(f"{name} family must have a raw payload")
    return nodes[0]


def _read(payload, name):
    return {"decals": decals.parse_decals, "tracks": tracks.parse_tracks,
            "zones": zones.parse}[name](payload)


def _records(collection, name):
    return getattr(collection, name)


def _index(index, size):
    if type(index) is not int or not 0 <= index < size:
        raise _api().FamilyResolutionError(f"record index {index!r} out of range")
    return index


def _unique_minis(minis, ident, size=None):
    found = [m for m in minis if m.mini_id == ident]
    if len(found) > 1:
        raise _api().DuplicateTarget(f"duplicate mini 0x{ident:X}")
    if not found or (size is not None and len(found[0].payload) != size):
        raise _api().CodecMismatch(f"missing or invalid mini 0x{ident:X}")
    return found[0]


def _float(value):
    if isinstance(value, (bool, str, bytes)):
        raise ValueError("expected finite f32")
    raw = struct.pack("<f", value)
    result = struct.unpack("<f", raw)[0]
    if not math.isfinite(result):
        raise ValueError("expected finite f32")
    return result


def _decal_values(name, value):
    if name not in DECAL_FIELDS:
        raise _api().FieldReadOnly(f"unknown/read-only decal field {name!r}")
    if name == "render_mode":
        if type(value) is not int or not 0 <= value <= 13:
            raise ValueError("render_mode must be an integer in 0..13")
        return value
    if name == "picker":
        if len(value) != 2 or any(type(v) is not int or not 0 <= v <= 3 for v in value):
            raise ValueError("picker must be a cell in the evidenced 4x4 atlas (0..3)")
        return tuple(value)
    if name in ("position", "scale"):
        size = 3 if name == "position" else 2
        if len(value) != size:
            raise ValueError(f"{name} requires {size} components")
        value = tuple(_float(v) for v in value)
        if name == "position" and value[2] != 0:
            raise ValueError("decal position z must be zero")
        return value
    return _float(value)


def _validate_zone(zone):
    props = [c for c in zone.children if c.chunk_id == 0]
    if len(props) != 1 or props[0].minis is None:
        raise _api().CodecMismatch("zone requires one properties leaf")
    if len(_unique_minis(zone.minis, 2).payload) not in (4, 8):
        raise _api().CodecMismatch("zone id mini 0x2 must be 4 or 8 bytes")
    _unique_minis(zone.minis, 1)
    _unique_minis(zone.minis, 4, 4)
    pairs = zone._hint_pairs()
    if (len(pairs) != zone.hint_count
            or len([m for m in zone.minis if m.mini_id == 8]) != len(pairs)
            or len([m for m in zone.minis if m.mini_id == 9]) != len(pairs)):
        raise _api().CodecMismatch("hint pairs and declared count must match")
    for mini in [m for m in zone.minis if m.mini_id in (1, 8)]:
        if not mini.payload.endswith(b"\0") or b"\0" in mini.payload[:-1]:
            raise _api().CodecMismatch("zone names/tokens must have one terminal NUL")
    tokens = [h.token for h in zone.hints]
    if len(set(tokens)) != len(tokens):
        raise _api().DuplicateTarget("zone has duplicate hint tokens")


def _hint_index(zone, token):
    matches = [i for i, hint in enumerate(zone.hints) if hint.token == token]
    if not matches:
        raise _api().FamilyResolutionError(f"hint token {token!r} absent")
    if len(matches) != 1:
        raise _api().DuplicateTarget(f"hint token {token!r} duplicated")
    return matches[0]


def _remove_identity(items, target):
    del items[next(i for i, item in enumerate(items) if item is target)]


def _preserved(record, op, *, after=False):
    """Freeze all target-record content outside the operation's decoded cells.

    Payload placeholders retain mini order/shape for scalar writes. Topology
    writes omit only point/width or hint-pair records, checked separately by
    full semantic rosters. Unfamiliar minis/leaves always remain in the freeze.
    """
    if isinstance(op, (AddDecal, DeleteDecal, AddTrack, DeleteTrack, AddZone, DeleteZone,
                       ResetZoneConnections, AutoConnectZones)
                  + ZONE_GEOMETRY_OPS):
        return None
    if isinstance(op, SetDecal):
        owned = {ident for ident, _ in DECAL_FIELDS.get(op.field_name, ())}
        return tuple((m.mini_id, len(m.payload), None if m.mini_id in owned else m.payload)
                     for m in record.minis)
    hint_topology = isinstance(op, (AddHint, RemoveHint, SetHintToken))
    point_topology = isinstance(op, (AddPoint, DeletePoint))
    hint_index = _hint_index(record, op.token) if isinstance(op, SetHintValue) else None
    hint_pair = record._hint_pairs()[hint_index] if hint_index is not None else None
    context = (op, hint_topology, point_topology, hint_pair)
    return _preserved_node(record.chunk, (record.chunk.chunk_id,), context)


# A module function, not a nested closure: a nested function that calls
# itself holds itself through its closure cell, a reference cycle that kept
# the record, the op and the walk alive until a full collection (two such
# closures per family edit, 2026-10-23; see ted_format._find_walk).
def _preserved_node(node, path, context):
    op, hint_topology, point_topology, hint_pair = context
    if node.container_flag:
        return (node.chunk_id, True, tuple(_preserved_node(c, path + (c.chunk_id,), context)
                                           for c in node.children))
    if node.minis is None:
        if isinstance(op, SetTrackTexture) and path == (0x100, 0x103):
            return node.chunk_id, False, None
        return node.chunk_id, False, node.payload
    cells = []
    occurrence = {}
    for index, m in enumerate(node.minis):
        nth = occurrence.get(m.mini_id, 0)
        occurrence[m.mini_id] = nth + 1
        owned = False
        if isinstance(op, TRACK_OPS):
            if point_topology and ((path[-1], m.mini_id) in ((0x102, 7), (0x104, 8))):
                continue
            if point_topology and (path[-1], m.mini_id) == (0x101, 6):
                owned = True
            elif isinstance(op, MovePoint) and (path[-1], m.mini_id, nth) == (0x102, 7, op.point_index):
                owned = True
            elif isinstance(op, SetPointWidth) and (path[-1], m.mini_id, nth) == (0x104, 8, op.point_index):
                owned = True
            elif isinstance(op, SetTrackWidth) and (path[-1], m.mini_id) == (0x104, 8):
                owned = True
            elif isinstance(op, SetTrackProperty):
                slots = {n: (0x101, ident, 0) for n, ident, _ in tracks._PROPERTIES}
                slots.update(edge1_opacity=(0x105, 9, 0), edge2_opacity=(0x105, 9, 2))
                owned = (path[-1], m.mini_id, nth) == slots.get(op.property_name)
        elif path == (0, 0):
            if hint_topology and m.mini_id in (8, 9):
                continue
            owned = ((isinstance(op, (AddHint, RemoveHint)) and m.mini_id == 4)
                     or (isinstance(op, SetZoneName) and m.mini_id == 1)
                     or (isinstance(op, SetZoneColour) and m.mini_id == zones.COLOUR_MINI_ID)
                     or (isinstance(op, SetHintValue) and index == hint_pair[1]))
        # Strings can grow; every other fixed-field shape is checked by codecs.
        cells.append((m.mini_id, None if owned else m.payload))
    return node.chunk_id, False, tuple(cells)


def _hint_records(zone):
    return tuple((zone.minis[t].payload, zone.minis[v].payload) for t, v in zone._hint_pairs())


def _hint_goals(tokens, records):
    # Independently derive order and the complete token -> raw-value mapping
    # from the before image with the edit applied, not the codec's output.
    return [("tokens", tuple(zones.editor_hint_order(tokens))),
            ("hint_records", tuple(sorted(records)))]


@dataclass(frozen=True)
class FamilyBatch:
    field_name: str
    ops: tuple
    expected_records: tuple[bytes, ...]
    # Semantic checks address final known-record indices, after membership edits.
    checks: tuple
    # Independently derived semantic roster for zone membership operations.
    zone_ids: tuple[int, ...] | None = None
    # Zones: the before payload's records, each its own source bytes (the
    # planner proved every one decodes and re-encodes to itself), so the
    # read-back re-decodes only the records the plan changed or checks.
    before_records: tuple[bytes, ...] | None = None


def _semantic(record, key):
    if key == "point_records":
        return (tuple(m.payload for m in record._minis(0x102, 7)),
                tuple(m.payload for m in record._minis(0x104, 8)))
    if key == "hint_records":
        return tuple(sorted(_hint_records(record)))
    if key.startswith("property."):
        return getattr(record.properties, key.split(".", 1)[1])
    if key.startswith("hint."):
        token = key.split(".", 1)[1]
        return record.hints[_hint_index(record, token)].value
    if key == "tokens":
        return tuple(h.token for h in record.hints)
    return getattr(record, key)


def _check(record, key, expected):
    if _semantic(record, key) != expected:
        raise _api().PostconditionFailed(f"family semantic readback failed: {key}")


def _mutate(collection, original_records, op, name):
    """Return target identity, conflict keys, and independently derived goals."""
    api = _api()
    goals = []
    if isinstance(op, AddDecal):
        values = {key: _decal_values(key, (op.position[0], op.position[1], 0.0)
                                    if key == "position" and len(op.position) == 3
                                    else getattr(op, key)) for key in DECAL_FIELDS}
        record = decals.new_decal(**values)
        collection.chunks.append(record)
        return record, ("append",), list(values.items())
    if isinstance(op, AddTrack):
        added = tracks.parse_tracks(op.record)
        if len(added.chunks) != 1 or len(added.tracks) != 1:
            raise ValueError("AddTrack requires exactly one complete track record")
        record = added.tracks[0]
        record._point_records()
        _ = record.properties
        collection.chunks.append(record.chunk)
        return record, ("append",), [("point_records", _semantic(record, "point_records")),
                                     ("point_count", record.point_count)]
    if name == "zones":
        if type(op.zone_id) is not int or not 0 <= op.zone_id <= 0xffffffffffffffff:
            raise api.FamilyResolutionError("zone id must be a u64 integer")
        matches = [r for r in original_records if r.zone_id == op.zone_id]
        if not matches:
            raise api.FamilyResolutionError(f"zone id {op.zone_id} absent")
        if len(matches) != 1:
            raise api.DuplicateTarget(f"zone id {op.zone_id} duplicated")
        record = matches[0]
        _validate_zone(record)
    else:
        index = op.decal_index if name == "decals" else op.track_index
        record = original_records[_index(index, len(original_records))]
    if isinstance(op, (DeleteDecal, DeleteTrack)):
        _remove_identity(collection.chunks, record if name == "decals" else record.chunk)
        return record, ("delete",), goals
    if isinstance(op, SetDecal):
        value = _decal_values(op.field_name, op.value)
        values = value if op.field_name == "picker" else (value,)
        for (ident, fmt), val in zip(DECAL_FIELDS[op.field_name], values):
            mini = _unique_minis(record.minis, ident, struct.calcsize("<" + fmt))
            mini.payload = struct.pack("<" + fmt, *(val if fmt in ("3f", "2f") else (val,)))
        return record, (op.field_name,), [(op.field_name, value)]
    if name == "tracks":
        record._point_records()
        if isinstance(op, SetTrackTexture):
            record.set_texture(op.texture)
            return record, ("texture",), [("texture", op.texture)]
        if isinstance(op, SetTrackProperty):
            if op.property_name == "z_adjust" and record.properties.track_type != 2:
                raise api.FieldInapplicable("z_adjust is a river-only track property")
            # Use the codec's constraints/rounding, then derive a semantic value
            # independently of the mutated payload.
            expected = op.value
            if op.property_name == "track_type" and isinstance(expected, str):
                expected = {"shoreline": 0, "road": 1, "river": 2}.get(expected.lower())
            elif op.property_name in tracks._FLOAT_RANGES:
                expected = _float(expected)
            record.set_property(op.property_name, op.value)
            return record, ("property." + op.property_name,), [("property." + op.property_name, expected)]
        points, widths = record.points, record.widths
        point_raw = [m.payload for m in record._minis(0x102, 7)]
        width_raw = [m.payload for m in record._minis(0x104, 8)]
        if isinstance(op, AddPoint):
            expected_point = tuple(_float(v) for v in op.position)
            expected_width = _float(op.width)
            record.add_point(op.point_index, op.position, op.width)
            points.insert(op.point_index, expected_point)
            widths.insert(op.point_index, expected_width)
            point_raw.insert(op.point_index, struct.pack("<3f", *expected_point))
            width_raw.insert(op.point_index, struct.pack("<f", expected_width))
            keys = ("topology",)
        else:
            index = _index(op.point_index, len(points))
            if isinstance(op, DeletePoint):
                record.delete_point(index)
                del points[index], widths[index]
                del point_raw[index], width_raw[index]
                keys = ("topology",)
            elif isinstance(op, MovePoint):
                points[index] = tuple(_float(v) for v in op.to)
                record.move_point(index, op.to)
                point_raw[index] = struct.pack("<3f", *points[index])
                keys = (f"point.{index}",)
            elif isinstance(op, SetPointWidth):
                widths[index] = _float(op.value)
                record.set_point_width(index, op.value)
                width_raw[index] = struct.pack("<f", widths[index])
                keys = (f"width.{index}",)
            else:
                value = _float(op.value)
                delta = tracks._f32(value - widths[index])
                widths = [tracks._f32(w + delta) for w in widths]
                if not all(math.isfinite(w) for w in widths):
                    raise ValueError("track width arithmetic produced a nonfinite width")
                record.set_track_width(index, value)
                width_raw = [struct.pack("<f", w) for w in widths]
                keys = ("all_widths",)
        return record, keys, [("point_records", (tuple(point_raw), tuple(width_raw))),
                             ("point_count", len(points))]
    if isinstance(op, SetZoneColour):
        _unique_minis(record.minis, zones.COLOUR_MINI_ID, zones._RGBA.size)
        record.set_colour(op.colour)
        colour: tuple[float, ...] = tuple(_float(value) for value in op.colour)
        expected_colour_payload: bytes = zones._RGBA.pack(*colour)
        if _unique_minis(record.minis, zones.COLOUR_MINI_ID).payload != expected_colour_payload:
            raise api.UnexpectedBytes("zone colour codec violated exact RGBA byte goal")
        return record, ("colour",), [("colour", colour)]
    if isinstance(op, SetZoneName):
        record.set_name(op.name)
        return record, ("name",), [("name", op.name)]
    tokens = tuple(h.token for h in record.hints)
    hint_records = _hint_records(record)
    if isinstance(op, AddHint):
        if op.token in tokens:
            raise api.DuplicateTarget(f"hint token {op.token!r} already present")
        value = _float(op.value)
        record.add_hint(op.token, value)
        return record, ("hints",), _hint_goals(
            tokens + (op.token,),
            hint_records + ((zones._encode_text(op.token), struct.pack("<f", value)),))
    index = _hint_index(record, op.token)
    if isinstance(op, RemoveHint):
        record.remove_hint(index)
        return record, ("hints",), _hint_goals(
            tokens[:index] + tokens[index + 1:], hint_records[:index] + hint_records[index + 1:])
    if isinstance(op, SetHintValue):
        value = _float(op.value)
        record.set_hint_value(index, value)
        return record, ("hint." + op.token,), [("hint." + op.token, value)]
    if op.to != op.token and op.to in tokens:
        raise api.DuplicateTarget(f"replacement hint token {op.to!r} already present")
    record.set_hint_token(index, op.to)
    if op.to == op.token:
        return record, ("hints",), [("tokens", tokens), ("hint_records", tuple(sorted(hint_records)))]
    return record, ("hints",), _hint_goals(
        tokens[:index] + tokens[index + 1:] + (op.to,),
        hint_records[:index] + hint_records[index + 1:]
        + ((zones._encode_text(op.to), hint_records[index][1]),))


def _conflict(keys, previous):
    if "delete" in keys or "delete" in previous:
        return True
    if "topology" in keys or "topology" in previous:
        return True  # keep point identities pinned to the before-image roster
    if "hints" in keys or "hints" in previous:
        return True  # token membership/replacement is a separate transaction
    if ("all_widths" in keys and any(k.startswith("width.") for k in previous)
            or "all_widths" in previous and any(k.startswith("width.") for k in keys)):
        return True
    return bool(set(keys) & set(previous))


def _keys(op):
    if isinstance(op, ZONE_CELL_OPS):
        return ("cells",)
    if isinstance(op, ZONE_CONNECTION_OPS):
        return (f"connection.{op.other_id}",)
    if isinstance(op, SetZoneCentre):
        return ("centre",)
    if isinstance(op, (AddDecal, AddTrack, AddZone)):
        return ("append",)
    if isinstance(op, (DeleteDecal, DeleteTrack, DeleteZone)):
        return ("delete",)
    if isinstance(op, SetDecal):
        return (op.field_name,)
    if isinstance(op, SetTrackProperty):
        return ("property." + op.property_name,)
    if isinstance(op, SetTrackTexture):
        return ("texture",)
    if isinstance(op, (AddPoint, DeletePoint)):
        return ("topology",)
    if isinstance(op, MovePoint):
        return (f"point.{op.point_index}",)
    if isinstance(op, SetPointWidth):
        return (f"width.{op.point_index}",)
    if isinstance(op, SetTrackWidth):
        return ("all_widths",)
    if isinstance(op, SetZoneColour):
        return ("colour",)
    if isinstance(op, SetZoneName):
        return ("name",)
    if isinstance(op, SetHintValue):
        return ("hint." + op.token,)
    return ("hints",)


def _wire_chunk(ident, body, container):
    return struct.pack("<II", ident, len(body) | (0x80000000 if container else 0)) + body


def _zone_target(collection, original_records, ident):
    api = _api()
    if type(ident) is not int or not 0 <= ident <= 0xffffffffffffffff:
        raise api.FamilyResolutionError("zone id must be a u64 integer")
    found = [z for z in original_records if z.zone_id == ident]
    if len(found) != 1:
        error = api.DuplicateTarget if found else api.FamilyResolutionError
        raise error(f"zone id {ident!r} does not resolve uniquely")
    target = found[0]
    if not any(c is target.chunk for c in collection.chunks):
        raise api.ConflictingOps("zone target was deleted in this transaction")
    _validate_zone(target)
    if target.zone_id_width == 4 and not api.HINT_ZONE_LEGACY_IDS_VERIFIED:
        raise api.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked(
            "zone operation requires HINT_ZONE_LEGACY_IDS_VERIFIED=True")
    return target


# Undecoded cell list body -> its cell identities (standard_cell_keys). Keyed
# by the body's content, of which the value is a pure function, so an entry
# can never be stale; a paint checks every zone's list, and between two
# edits all but the edited zones' bodies are the same bytes again. Cleared
# when full (a map's zones hold about a hundred lists).
_CELL_KEYS: dict[bytes, frozenset[int]] = {}
_CELL_KEYS_LIMIT = 1024


def _cell_keys(node):
    """standard_cell_keys(node), memoized by the list's source body; None
    for a decoded list (its ``payload`` no longer says what it holds)."""
    if node.decoded:
        return None
    body = node.payload
    if type(body) is not bytes:
        return zones.standard_cell_keys(node)
    keys = _CELL_KEYS.get(body)
    if keys is None:
        keys = zones.standard_cell_keys(node)
        if keys is None:
            return None
        if len(_CELL_KEYS) >= _CELL_KEYS_LIMIT:
            _CELL_KEYS.clear()
        _CELL_KEYS[body] = keys
    return keys


def _zone_list(zone, ident, *, keys=False):
    """Validate decoded records without discarding unfamiliar chunks/minis.

    With ``keys`` (cell lists), also return the cell identities, each as
    ``x | y << 16``."""
    api = _api()
    found = [c for c in zone.children if c.chunk_id == ident]
    if len(found) != 1:
        raise api.CodecMismatch(f"zone requires one chunk {ident} list")
    node = found[0]
    if not node.container_flag and (node.payload or node.minis):
        raise api.CodecMismatch(f"zone chunk {ident} has an opaque nonempty list")
    identities = []
    standard = _cell_keys(node) if ident == 7 else None
    if standard is not None:
        # Still undecoded: every record is a standard cell, which passes
        # the per-record checks below; the identities come from the source
        # bytes, one per 17-byte record, so they repeat exactly when the
        # set is smaller than the record count.
        count = len(node.payload) // zones._CELL_SIZE
        if len(standard) != count:
            raise api.DuplicateTarget(f"duplicate zone chunk {ident} record identity")
    else:
        for record in node.children:
            if record.chunk_id != 0:
                continue
            if record.container_flag or record.minis is None:
                raise api.CodecMismatch(f"invalid zone chunk {ident} record")
            target = _unique_minis(record.minis, 1, 4 if ident == 7 else None)
            _unique_minis(record.minis, 2, 1 if ident == 7 else 4)
            if ident == 14 and len(target.payload) not in (4, 8):
                raise api.CodecMismatch("connection id must be 4 or 8 bytes")
            identities.append(struct.unpack("<2H", target.payload) if ident == 7
                              else int.from_bytes(target.payload, "little"))
        if len(set(identities)) != len(identities):
            raise api.DuplicateTarget(f"duplicate zone chunk {ident} record identity")
        count = len(identities)
    if ident == 7:
        _unique_minis(zone.minis, 3, 4)
        if zone.cell_count != count:
            raise api.CodecMismatch("zone cell count does not match cell records")
    if not keys:
        return node
    if standard is None:
        standard = frozenset(x | y << 16 for x, y in identities)
    return node, standard


def _zone_replacement_bytes(zone, *, child=None, child_raw=None, mini=None, mini_raw=None):
    children = []
    for node in zone.children:
        if node is child:
            children.append(child_raw)
        elif node.chunk_id == 0 and mini is not None:
            body = b"".join(mini_raw if m is mini else m.to_bytes() for m in node.minis)
            children.append(_wire_chunk(0, body, False))
        else:
            children.append(node.to_bytes())
    return _wire_chunk(0, b"".join(children), True)


def _mutate_zone_reset(collection):
    """Prove each replacement independently; no zone ids are written."""
    expected = {id(c): c.to_bytes() for c in collection.chunks}
    goals, addresses = [], []
    roster = collection.zones
    for zone in roster:
        _validate_zone(zone)
        node = _zone_list(zone, 14)
        if zone.connections:
            expected[id(zone.chunk)] = _zone_replacement_bytes(
                zone, child=node, child_raw=_wire_chunk(14, b"", False))
            zone.clear_connections()
            addresses.append((zone.chunk, ("connections",)))
        goals.append((zone.chunk, "connections", []))
    if any(c.to_bytes() != expected[id(c)] for c in collection.chunks):
        raise _api().UnexpectedBytes("zone codec violated independent before-image byte goals")
    return roster[0] if roster else None, ("connections",), goals, addresses


def _mutate_zone_autoconnect(ted, collection):
    """Compute map-wide edges, proving wire replacements before codec writes."""
    from .ted_zone_autoconnect import predict
    api = _api()
    roster = collection.zones
    nodes = []
    for zone in roster:
        _validate_zone(zone)
        _zone_list(zone, 7)
        nodes.append(_zone_list(zone, 14))
    ids = [z.zone_id for z in roster]
    if len(set(ids)) != len(ids):
        raise api.DuplicateTarget("zone ids must be unique in the map")
    widths = {z.zone_id_width for z in roster}
    widths.update(len(_unique_minis(r.minis, 1).payload)
                  for node in nodes for r in node.children if r.chunk_id == 0)
    if len(widths) > 1:
        raise api.CodecMismatch("AutoConnectZones requires a uniform map zone id width")
    width = next(iter(widths), 8)
    if width == 4 and not api.HINT_ZONE_LEGACY_IDS_VERIFIED:
        raise api.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked(
            "AutoConnectZones requires HINT_ZONE_LEGACY_IDS_VERIFIED=True")
    predicted, _ = predict(ted, roster)
    expected = {id(c): c.to_bytes() for c in collection.chunks}
    goals, addresses = [], []
    for zone, node, connections in zip(roster, nodes, predicted):
        goals.append((zone.chunk, "connections", [zones.Connection(t, c) for t, c in connections]))
        if connections == [(c.target_id, c.code) for c in zone.connections]:
            continue
        old = {zones._unsigned_id(r.minis, 1): r for r in node.children if r.chunk_id == 0}
        records, raw_records = [], []
        for target, code in connections:
            record = old.get(target)
            if record is None:
                raw_records.append(_wire_chunk(0, bytes((1, width))
                    + target.to_bytes(width, "little") + struct.pack("<BBI", 2, 4, code), False))
                record = zones.Chunk(0, minis=[zones.Mini(1, target.to_bytes(width, "little")),
                                             zones.Mini(2, struct.pack("<I", code))])
            else:
                code_mini = _unique_minis(record.minis, 2, 4)
                raw_records.append(_wire_chunk(0, b"".join(
                    struct.pack("<BBI", 2, 4, code) if m is code_mini else m.to_bytes()
                    for m in record.minis), False))
                if code_mini.payload != struct.pack("<I", code):
                    code_mini.payload = struct.pack("<I", code)
            records.append(record)
        # Preserve unfamiliar list children in their original slots, while
        # emitting decoded connections in the computed order and appending new ones.
        ordered, raw_ordered = [], []
        index = 0
        for prior in node.children:
            if prior.chunk_id == 0:
                ordered.append(records[index])
                raw_ordered.append(raw_records[index])
                index += 1
            else:
                ordered.append(prior)
                raw_ordered.append(prior.to_bytes())
        ordered.extend(records[index:])
        raw_ordered.extend(raw_records[index:])
        expected[id(zone.chunk)] = _zone_replacement_bytes(
            zone, child=node, child_raw=_wire_chunk(14, b"".join(raw_ordered), bool(ordered)))
        zone._set_records(node, ordered)
        addresses.append((zone.chunk, ("connections",)))
    if any(c.to_bytes() != expected[id(c)] for c in collection.chunks):
        raise api.UnexpectedBytes("zone codec violated independent before-image byte goals")
    return roster[0] if roster else None, ("connections",), goals, addresses


def _mutate_zone_geometry(ted, collection, original_records, op, seen, encoded=None):
    """Independent before-image byte and semantic goals for pass30 gestures.

    ``encoded`` maps id(chunk) to what each chunk of ``collection`` encodes
    to now (plan_families' last encode of them; only reads ran since), in
    place of encoding them all again for the goals of the chunks this op
    leaves alone. The check after the codec write still encodes every
    chunk."""
    api = _api()
    target = _zone_target(collection, original_records, op.zone_id)
    targets = [target]
    if isinstance(op, ZONE_CONNECTION_OPS):
        if op.zone_id == op.other_id:
            raise ValueError("a zone cannot connect to itself")
        if type(op.code) is not int or op.code not in zones.CONNECTION_BITS:
            raise ValueError("connection code must be exactly one editor registry bit")
        targets.append(_zone_target(collection, original_records, op.other_id))
    addresses = [(z.chunk, (f"connection.{targets[1 - i].zone_id}",)
                  if isinstance(op, ZONE_CONNECTION_OPS) else _keys(op))
                 for i, z in enumerate(targets)]
    if any(c is old and _conflict(keys, old_keys)
           for c, keys in addresses for old, old_keys in seen):
        raise api.ConflictingOps("zone operations address overlapping record fields")
    expected = (dict(encoded) if encoded is not None
                else {id(c): c.to_bytes() for c in collection.chunks})
    goals = []
    if isinstance(op, ZONE_CELL_OPS):
        if not isinstance(op.cells, tuple) or any(
                not isinstance(cell, tuple) or len(cell) != 2
                or any(type(v) is not int or not 0 <= v <= 65535 for v in cell)
                for cell in op.cells):
            raise ValueError("cells require a tuple of integer (x, y) u16 pairs")
        if len(set(op.cells)) != len(op.cells):
            raise ValueError("duplicate cells in request")
        node = _zone_list(target, 7)
        before_cells = target.cells
        # An undecoded list is whole standard records: its records' bytes
        # are its source body, 17 bytes each, in before_cells order.
        source = zones.standard_cells(node)
        if isinstance(op, PaintZoneCells):
            from .ted_terrain import height_grid_dims, TerrainRefusal
            try:
                width, height = height_grid_dims(ted)
            except TerrainRefusal as exc:
                raise api.CodecMismatch(f"cannot read zone cell grid: {exc}") from exc
            if any(x >= width or y >= height for x, y in op.cells):
                raise ValueError("zone cell is outside the map height grid")
            occupied = [_zone_list(zone, 7, keys=True)[1] for zone in collection.zones]
            added = tuple(cell for cell in op.cells
                          if not any((cell[0] | cell[1] << 16) in keys for keys in occupied))
            cells = before_cells + [(x, y, 1) for x, y in added]
            new_records = [_wire_chunk(0, struct.pack("<BBHHBBB", 1, 4, x, y, 2, 1, 1), False)
                           for x, y in added]
            if source is not None:
                body = node.payload + b"".join(new_records)
            else:
                body = b"".join([r.to_bytes() for r in node.children] + new_records)
            changed = bool(added)
        else:
            removed = set(op.cells)
            cells = [c for c in before_cells if c[:2] not in removed]
            if source is not None:
                size = zones._CELL_SIZE
                body = node.payload
                body = b"".join(body[i * size:(i + 1) * size]
                                for i, (x, y, _) in enumerate(source) if (x, y) not in removed)
            else:
                body = b"".join(r.to_bytes() for r in node.children if not (
                    r.chunk_id == 0 and zones._number(r.minis, 1, "2H") in removed))
            changed = len(cells) != len(before_cells)
        if changed:
            # Every record encodes to at least a header: records <=> bytes.
            expected[id(target.chunk)] = _zone_replacement_bytes(
                target, child=node, child_raw=_wire_chunk(7, body, bool(body)),
                mini=_unique_minis(target.minis, 3, 4),
                mini_raw=struct.pack("<BBI", 3, 4, len(cells)))
        goals.extend((target.chunk, k, v) for k, v in (("cells", cells), ("cell_count", len(cells))))
        if isinstance(op, PaintZoneCells):
            target.paint_cells(added)
        else:
            target.erase_cells(op.cells)
    elif isinstance(op, ZONE_CONNECTION_OPS):
        widths = {z.zone_id_width for z in collection.zones}
        if len(widths) != 1 or next(iter(widths)) not in (4, 8):
            raise api.CodecMismatch("connection writes require a uniform map zone id width")
        width = next(iter(widths))
        clear = isinstance(op, DisconnectZones)
        for zone, other in ((targets[0], targets[1]), (targets[1], targets[0])):
            node = _zone_list(zone, 14)
            connections = []
            records = []
            found = False
            changed = False
            for record in node.children:
                if record.chunk_id != 0 or zones._unsigned_id(record.minis, 1) != other.zone_id:
                    records.append(record.to_bytes())
                    continue
                found = True
                old = zones._number(record.minis, 2, "I")
                value = old & ~op.code if clear else old | op.code
                changed = value != old
                if value == old:
                    records.append(record.to_bytes())
                elif value:
                    records.append(_wire_chunk(0, b"".join(
                        struct.pack("<BBI", 2, 4, value) if m.mini_id == 2 else m.to_bytes()
                        for m in record.minis), False))
            for connection in zone.connections:
                value = ((connection.code & ~op.code if clear else connection.code | op.code)
                         if connection.target_id == other.zone_id else connection.code)
                if connection.target_id != other.zone_id or value or value == connection.code:
                    connections.append(zones.Connection(connection.target_id, value))
            if not found and not clear:
                changed = True
                records.append(_wire_chunk(0, bytes((1, width))
                    + other.zone_id.to_bytes(width, "little") + struct.pack("<BBI", 2, 4, op.code), False))
                connections.append(zones.Connection(other.zone_id, op.code))
            if changed:
                expected[id(zone.chunk)] = _zone_replacement_bytes(
                    zone, child=node, child_raw=_wire_chunk(14, b"".join(records), bool(records)))
            goals.append((zone.chunk, "connections", connections))
            zone.set_connection_bit(other.zone_id, op.code, width, clear=clear)
    else:
        if len(op.centre) != 3:
            raise ValueError("centre requires 3 components")
        centre = tuple(_float(v) for v in op.centre)
        mini = _unique_minis(target.minis, 5, 12)
        expected[id(target.chunk)] = _zone_replacement_bytes(
            target, mini=mini, mini_raw=bytes((5, 12)) + struct.pack("<3f", *centre))
        goals.append((target.chunk, "centre", centre))
        target.set_centre(centre)
    if any(c.to_bytes() != expected[id(c)] for c in collection.chunks):
        raise api.UnexpectedBytes("zone codec violated independent before-image byte goals")
    return target, _keys(op), goals, addresses


def _deleted_zone_bytes(zone, deleted_id, index):
    """Independent before-image byte goal: only index and incoming edges owned."""
    children = []
    for child in zone.children:
        if child.chunk_id == 0:
            body = b"".join(struct.pack("<BBI", 13, 4, index) if m.mini_id == 13
                            else m.to_bytes() for m in child.minis)
            children.append(_wire_chunk(0, body, False))
        elif child.chunk_id == 14 and child.container_flag:
            retained = [r for r in child.children
                        if not (r.chunk_id == 0 and r.minis is not None
                                and zones._unsigned_id(r.minis, 1) == deleted_id)]
            if len(retained) == len(child.children):
                children.append(child.to_bytes())
            else:
                # THEORY: an emptied list uses the new-zone leaf encoding.
                children.append(_wire_chunk(14, b"".join(r.to_bytes() for r in retained),
                                            bool(retained)))
        else:
            children.append(child.to_bytes())
    return _wire_chunk(0, b"".join(children), True)


def _mutate_zone_membership(collection, original_records, op):
    api = _api()
    roster = collection.zones
    for zone in roster:
        _validate_zone(zone)
    ids = [z.zone_id for z in roster]
    id_set = set(ids)
    if len(id_set) != len(ids):
        raise api.DuplicateTarget("zone ids must be unique in the map")
    if any(z.zone_id_width == 4 for z in roster) and not api.HINT_ZONE_LEGACY_IDS_VERIFIED:
        raise api.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked(
            f"{type(op).__name__} requires HINT_ZONE_LEGACY_IDS_VERIFIED=True")
    goals = []
    if isinstance(op, AddZone):
        widths = {z.zone_id_width for z in roster}
        if len(widths) > 1:
            raise api.CodecMismatch("AddZone requires a uniform existing zone id width")
        width = next(iter(widths), 8)
        ident = op.zone_id
        if ident is None:
            # Never 0 (a plausible null); next after the largest id, else the
            # lowest unused positive id that fits the width.
            ident = max(id_set, default=0) + 1
            if ident >= 1 << (8 * width):
                ident = 1
                while ident in id_set:
                    ident += 1
        if type(ident) is not int or not 0 <= ident < 1 << (8 * width):
            raise ValueError(f"zone id must fit {width} bytes")
        if ident in id_set:
            raise api.DuplicateTarget(f"zone id {ident} already present")
        if len(op.centre) != 3:
            raise ValueError("centre requires 3 components")
        centre = tuple(_float(v) for v in op.centre)
        count = len(roster)
        name = f"New Zone {count + 1}" if op.name is None else op.name
        colour = (tuple(v / 255 for v in zones.ZONE_PALETTE[count % 6])
                  if op.colour is None else op.colour)
        if len(colour) != 4:
            raise ValueError("colour requires 4 RGBA components")
        colour = tuple(_float(v) for v in colour)
        # Derive the exact layout from the request, independently of append_zone.
        props = (bytes((2, width)) + ident.to_bytes(width, "little")
                 + struct.pack("<BBIBBI", 4, 4, 0, 3, 4, 0)
                 + zones.Mini(1, zones._encode_text(name)).to_bytes()
                 + bytes((5, 12)) + struct.pack("<3f", *centre)
                 + bytes((6, 16)) + struct.pack("<4f", *colour)
                 + struct.pack("<BBI", 13, 4, count))
        expected = collection.to_bytes() + _wire_chunk(
            0, _wire_chunk(0, props, False) + b"".join(
                _wire_chunk(i, b"", False) for i in (14, 7, 15)), True)
        record = collection.append_zone(centre, name, colour, ident, width)
        goals = [(record.chunk, k, v) for k, v in (
            ("zone_id", ident), ("zone_id_width", width), ("name", name),
            ("centre", centre), ("colour", colour), ("hint_count", 0),
            ("cell_count", 0), ("list_index", count), ("hints", []),
            ("cells", []), ("connections", []))]
        keys = ("append",)
        expected_ids = tuple(ids) + (ident,)
    else:
        if type(op.zone_id) is not int or not 0 <= op.zone_id <= 0xffffffffffffffff:
            raise api.FamilyResolutionError("zone id must be a u64 integer")
        matches = [z for z in original_records if z.zone_id == op.zone_id]
        if len(matches) != 1:
            raise api.FamilyResolutionError(f"zone id {op.zone_id} absent")
        record = matches[0]
        if not any(z.chunk is record.chunk for z in roster):
            raise api.ConflictingOps("zone already deleted in this transaction")
        survivors = [z for z in roster if z.chunk is not record.chunk]
        for zone in survivors:
            _unique_minis(zone.minis, 13, 4)
            for child in zone.children:
                if child.chunk_id == 14 and child.container_flag:
                    for connection in child.children:
                        if connection.chunk_id == 0 and connection.minis is not None:
                            if len(_unique_minis(connection.minis, 1).payload) not in (4, 8):
                                raise api.CodecMismatch("invalid connection target width")
                            _unique_minis(connection.minis, 2, 4)
        indices = {id(z.chunk): i for i, z in enumerate(survivors)}
        expected = b"".join(
            _deleted_zone_bytes(zones.Zone(c), op.zone_id, indices[id(c)])
            if id(c) in indices else c.to_bytes()
            for c in collection.chunks if c is not record.chunk)
        for index, zone in enumerate(survivors):
            goals.extend((zone.chunk, k, v) for k, v in (
                ("zone_id", zone.zone_id), ("list_index", index),
                ("connections", [c for c in zone.connections if c.target_id != op.zone_id])))
        collection.delete_zone(record)
        keys = ("delete",)
        expected_ids = tuple(z.zone_id for z in survivors)
    if collection.to_bytes() != expected:
        raise api.UnexpectedBytes("zone membership codec violated before-image byte goals")
    return record, keys, goals, expected_ids


def plan_families(ted, ops, kind):
    api = _api()
    planned, satisfied = [], []
    for name in PATHS:
        requested = [op for op in ops if family(op) == name]
        if not requested:
            continue
        if (name == "zones" and len(requested) > 1
                and any(isinstance(op, (ResetZoneConnections, AutoConnectZones)) for op in requested)):
            raise api.ConflictingOps("map-wide zone operations cannot share a batch with another zone op")
        if kind != "land":
            raise api.FieldInapplicable(f"{name} writes require kind='land'; got {kind!r}")
        node = _node(ted, name)
        try:
            collection = _read(node.body.payload, name)
        except (ValueError, TypeError, struct.error) as exc:
            raise api.CodecMismatch(f"cannot decode {name}: {exc}") from exc
        # ``current`` is what every chunk of the collection encodes to as of
        # the last encode (the collection's encoding is their join). Each
        # encode below serves every check up to the next write: here, the
        # codec's reproduction of the payload, the original records' bytes
        # and the first op's prior image; after each op, its satisfaction
        # check, the next op's prior image and, after the last, the final
        # records (a zone map encodes in about 1 ms, and an op ran nine
        # such encodes, 2026-10-24).
        current = [(c, c.to_bytes()) for c in collection.chunks]
        if b"".join(raw for _, raw in current) != node.body.payload:
            raise api.CodecMismatch(f"{name} codec does not reproduce original payload")
        original_records = _records(collection, name)
        original_chunks = list(current)
        original_flag = node.raw_size_word & 0x80000000
        touched, goals, seen = set(), [], []
        zone_ids = None
        for op in requested:
            # Resolve/validate on local codec objects, then check the flag; no
            # mutation ever escapes a refused plan.
            prior = b"".join(raw for _, raw in current)
            membership_goals = []
            addresses = []
            try:
                if isinstance(op, (SetDecal, DeleteDecal)):
                    record = original_records[_index(op.decal_index, len(original_records))]
                    original_raw = next(raw for c, raw in original_chunks if c is record)
                    if not isinstance(op.expected, bytes) or original_raw != op.expected:
                        raise api.FamilyResolutionError("decal before-image content check failed")
                # Freeze before mutation, including unknown content in the target.
                if isinstance(op, (AddZone, DeleteZone)):
                    if isinstance(op, DeleteZone):
                        candidates = [r for r in original_records if r.zone_id == op.zone_id]
                        if len(candidates) == 1 and any(
                                candidates[0].chunk is previous for previous, _ in seen):
                            raise api.ConflictingOps("zone deletion overlaps a prior zone edit")
                    membership_before = {id(c): c.to_bytes() for c in collection.chunks}
                    record, keys, membership_goals, zone_ids = _mutate_zone_membership(
                        collection, original_records, op)
                    # Each survivor was proved against independent before-image
                    # byte goals, including all unknown chunks and minis.
                    touched.update(id(c) for c in collection.chunks
                                   if c.to_bytes() != membership_before.get(id(c)))
                    preserved = None
                    checks = []
                elif isinstance(op, ResetZoneConnections):
                    record, keys, membership_goals, addresses = _mutate_zone_reset(collection)
                    touched.update(id(c) for c, _ in addresses)
                    preserved = None
                    checks = []
                elif isinstance(op, AutoConnectZones):
                    record, keys, membership_goals, addresses = _mutate_zone_autoconnect(ted, collection)
                    touched.update(id(c) for c, _ in addresses)
                    preserved = None
                    checks = []
                elif isinstance(op, ZONE_GEOMETRY_OPS):
                    record, keys, membership_goals, addresses = _mutate_zone_geometry(
                        ted, collection, original_records, op, seen,
                        {id(c): raw for c, raw in current})
                    touched.update(id(c) for c, _ in addresses)
                    preserved = None
                    checks = []
                elif not isinstance(op, (AddDecal, AddTrack)):
                    if name == "zones":
                        candidates = [r for r in original_records if r.zone_id == op.zone_id]
                        if len(candidates) != 1:
                            error = api.DuplicateTarget if candidates else api.FamilyResolutionError
                            raise error(f"zone id {op.zone_id!r} does not resolve uniquely")
                        target = candidates[0]
                        _validate_zone(target)
                        if target.zone_id_width == 4 and not api.HINT_ZONE_LEGACY_IDS_VERIFIED:
                            raise api.HINT_ZONE_LEGACY_IDS_VERIFIEDBlocked(
                                f"{type(op).__name__} requires HINT_ZONE_LEGACY_IDS_VERIFIED=True")
                    else:
                        index = op.decal_index if name == "decals" else op.track_index
                        target = original_records[_index(index, len(original_records))]
                        if name == "tracks":
                            try:
                                target._point_records()
                                if isinstance(op, SetTrackProperty):
                                    _ = target.properties
                            except ValueError as exc:
                                raise api.CodecMismatch(f"invalid stored track shape: {exc}") from exc
                    identity = target if name == "decals" else target.chunk
                    if name == "zones" and not any(c is identity for c in collection.chunks):
                        raise api.ConflictingOps("family target was deleted in this transaction")
                    keys = _keys(op)
                    if any(identity is previous and _conflict(keys, previous_keys)
                           for previous, previous_keys in seen):
                        raise api.ConflictingOps("family operations address overlapping record fields")
                    preserved = _preserved(target, op)
                else:
                    preserved = None
                if not isinstance(op, (AddZone, DeleteZone, ResetZoneConnections, AutoConnectZones)
                                  + ZONE_GEOMETRY_OPS):
                    record, keys, checks = _mutate(collection, original_records, op, name)
                if preserved != _preserved(record, op, after=True):
                    raise api.UnexpectedBytes("codec changed unowned target-record content")
            except api.TedEditError:
                raise
            except (ValueError, TypeError, IndexError, OverflowError, struct.error) as exc:
                raise api.ConstraintViolation(f"cannot apply {type(op).__name__}: {exc}") from exc
            flag = _flag(op)
            if not getattr(api, flag):
                raise getattr(api, flag + "Blocked")(f"{type(op).__name__} requires {flag}=True")
            identity = record if name == "decals" or record is None else record.chunk
            if addresses:
                seen.extend(addresses)
            elif keys != ("append",) and identity is not None:
                seen.append((identity, keys))
            if identity is not None:
                touched.add(id(identity))
            for key, expected in checks:
                _check(record, key, expected)
            # Later disjoint point/width ops supersede their full-roster goals.
            goals = [(r, k, v) for r, k, v in goals
                     if r is not identity or k not in {k for k, _ in checks}]
            goals.extend((identity, k, v) for k, v in checks)
            for goal_record, key, expected in membership_goals:
                _check(zones.Zone(goal_record), key, expected)
                goals = [(r, k, v) for r, k, v in goals
                         if r is not goal_record or k != key]
                goals.append((goal_record, key, expected))
            current = [(c, c.to_bytes()) for c in collection.chunks]
            if prior == b"".join(raw for _, raw in current):
                satisfied.append(op)
        final = {id(c): raw for c, raw in current}
        for c, raw in original_chunks:
            if id(c) in touched:
                continue
            # A chunk no longer in the collection is encoded on its own.
            if (final[id(c)] if id(c) in final else c.to_bytes()) != raw:
                raise api.UnexpectedBytes("codec changed an untargeted family record")
        expected_records = tuple(raw for _, raw in current)
        final_records = _records(collection, name)
        final_ids = [id(r if name == "decals" else r.chunk) for r in final_records]
        final_checks = tuple((final_ids.index(id(r)), k, v) for r, k, v in goals
                             if id(r) in final_ids)
        payload = b"".join(expected_records)
        # Call the established writer to plan the family size/flag convention.
        if name == "decals":
            decals.write_decals(ted, collection)
        elif name == "tracks":
            tracks.write_tracks(ted, collection)
        else:
            node.body = RawBody(payload)
            node.raw_size_word = (node.raw_size_word & 0x80000000) | len(payload)
        if node.body.payload != payload:
            raise api.UnexpectedBytes("family writer changed bytes outside its planned record payloads")
        occurrence = {
            "path": tuple((element, 0) for element in PATHS[name]),
            "payload": b"".join(raw for _, raw in original_chunks),
            "family": name, "raw_leaf": True,
            "size_flag": node.raw_size_word & 0x80000000,
        }
        resolved = api.ResolvedWrite(None, occurrence)
        before_records = None
        if name == "zones" and all(_self_framed(raw) for _, raw in original_chunks):
            # The raws join to the payload and each frames itself, so each
            # is the source bytes the parse decoded its chunk from.
            before_records = tuple(raw for _, raw in original_chunks)
        batch = FamilyBatch(name, tuple(requested), expected_records, final_checks, zone_ids,
                            before_records)
        if payload != occurrence["payload"] or original_flag != occurrence["size_flag"]:
            planned.append(api.PlannedOp(batch, resolved, (api.PlannedWrite(resolved, payload),)))
            if original_flag != occurrence["size_flag"]:
                satisfied = [op for op in satisfied if not any(op is r for r in requested)]
    return planned, satisfied


def _self_framed(record):
    """Whether ``record`` is one whole chunk: its header's length bits
    are the rest of it."""
    return (len(record) >= 8
            and struct.unpack_from("<I", record, 4)[0] & 0x7FFFFFFF == len(record) - 8)


def _zone_records_hold(payload, batch):
    """Whether a zone plan that keeps the record roster (no zone added or
    removed) reads back, re-decoding only the records the plan changed or
    checks. True only when every check passes; on any failure (False, or
    an exception, which this never lets out) verify_batch runs the whole
    read-back, so a refusal is exactly the one it gives (type, message and
    which check fails first): this may only skip work on success.

    The after payload must be exactly the planned records, each a whole
    chunk, so the parser frames it into them one by one; a record equal to
    the before record at its place is bytes the parse already decoded
    (planning proved they re-encode to themselves), and decoding depends on
    a record's bytes alone, so it decodes to that record again. Every other
    record, and every checked zone, is decoded here and must re-encode to
    its planned bytes and pass the checks the whole read-back runs."""
    try:
        records, before = batch.expected_records, batch.before_records
        if len(records) != len(before):
            return False
        offset = 0
        for record in records:
            if not _self_framed(record) or not payload.startswith(record, offset):
                return False
            offset += len(record)
        if offset != len(payload):
            return False
        # The zone roster: records that are populated id-0 containers.
        roster = [i for i, record in enumerate(records)
                  if struct.unpack_from("<I", record)[0] == 0
                  and struct.unpack_from("<I", record, 4)[0] & 0x80000000]
        checked = {roster[index] for index, _, _ in batch.checks}
        decoded = {}
        for i, record in enumerate(records):
            if i in checked or record != before[i]:
                chunks = zones.parse(record).chunks
                if len(chunks) != 1 or chunks[0].to_bytes() != record:
                    return False
                decoded[i] = zones.Zone(chunks[0])
        for index, key, expected in batch.checks:
            _check(decoded[roster[index]], key, expected)
        for index in {i for i, _, _ in batch.checks}:
            _validate_zone(decoded[roster[index]])
    except Exception:
        return False
    return True


def verify_batch(after_ted, planned):
    batch = planned.op
    node = _node(after_ted, batch.field_name)
    try:
        if (batch.field_name == "zones" and batch.zone_ids is None
                and batch.before_records is not None):
            if _zone_records_hold(node.body.payload, batch):
                return
            # Not proven: the whole read-back gives the verdict.
        collection = _read(node.body.payload, batch.field_name)
        if tuple(c.to_bytes() for c in collection.chunks) != batch.expected_records:
            raise _api().PostconditionFailed("family roster/record bytes differ from plan")
        records = _records(collection, batch.field_name)
        if batch.zone_ids is not None and tuple(z.zone_id for z in records) != batch.zone_ids:
            raise _api().PostconditionFailed("zone membership semantic roster differs from plan")
        for index, key, expected in batch.checks:
            _check(records[index], key, expected)
        if batch.field_name == "zones":
            for index in {i for i, _, _ in batch.checks}:
                _validate_zone(records[index])
    except _api().TedEditError:
        raise
    except (ValueError, TypeError, IndexError, struct.error) as exc:
        raise _api().PostconditionFailed(f"cannot reparse family postconditions: {exc}") from exc
