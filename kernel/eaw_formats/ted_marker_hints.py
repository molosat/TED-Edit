"""Object Marker Hint reads/writes (OBSERVED 2026-10-10, TED-Edit pass24).

Child 0x482 of an object record follows 0x459/0x46E and precedes a build
pad's 0x476 (the only shipped order). It is an opaque container holding
one leaf chunk 0 with a single Latin-1, NUL-terminated mini 0x01.
First insertion adds a HINT behaviour in opaque container 0x4B7 and changes
0x4B0 mini 0x09 (saved-behaviour count) from zero to one. Existing hints
replace text only. Behaviour entries can be read without registering their
save-time fixup pointers (DECOMPILED editor serializer/reader).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from . import ted_objects
from .ted_format import ChunkBody, ChunkNode, MiniBody, RawBody, SrcSpan

_CONTAINER = 0x80000000
_HINT_BEHAVIOUR = bytes.fromhex(
    "b80400001c0000000004e7ee53020104000000000204000000000308"
    "0000000000000000")


@dataclass(frozen=True)
class BehaviourEntry:
    type_crc: int
    field_30: int
    field_3c: int
    fixup_id: int


@dataclass(frozen=True)
class HintBehaviour:
    entries: tuple[BehaviourEntry, ...]


def _object_record(ted, objectid):
    try:
        index = ted_objects.resolve_objectid(ted, objectid)
        record = ted_objects._object_records(ted)[index]
    except ted_objects.ObjectError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(record.body, ChunkBody):
        raise ValueError("object record is not chunk-framed")
    return record


def _hint_node(ted, objectid):
    record = _object_record(ted, objectid)
    hints = [node for node in record.body.children if node.type_id == 0x482]
    if len(hints) > 1:
        raise ValueError("object has multiple 0x482 chunks")
    return record, (hints[0] if hints else None)


def _decode_hint(node):
    if not isinstance(node.body, RawBody) or not node.raw_size_word & _CONTAINER:
        raise ValueError("0x482 must be an opaque container")
    payload = node.body.payload
    if len(payload) < 11:
        raise ValueError("0x482 lacks its inner chunk or hint mini")
    chunk_id, size_word = struct.unpack_from("<II", payload)
    if chunk_id != 0 or size_word != len(payload) - 8:
        raise ValueError("0x482 must contain exactly one leaf chunk 0")
    if payload[8] != 1 or payload[9] != len(payload) - 10:
        raise ValueError("0x482 must contain a single mini 0x01")
    string = payload[10:]
    if string[-1] != 0 or b"\0" in string[:-1]:
        raise ValueError("Marker Hint must end in a single NUL")
    return string[:-1].decode("latin1")


def _encode_hint(text):
    if not isinstance(text, str) or "\0" in text:
        raise ValueError("Marker Hint must be a string without NUL")
    try:
        string = text.encode("latin1")
    except UnicodeEncodeError as exc:
        raise ValueError("Marker Hint must be encodable as Latin-1") from exc
    if len(string) > 254:
        raise ValueError("Marker Hint exceeds 254 bytes")
    body = bytes((1, len(string) + 1)) + string + b"\0"
    return struct.pack("<II", 0, len(body)) + body


def marker_hint(ted, objectid) -> str | None:
    """Read a hint without its NUL, or None when the object lacks 0x482.

    Missing/ambiguous objects and malformed hint bodies raise ValueError.
    """
    _, node = _hint_node(ted, objectid)
    return None if node is None else _decode_hint(node)


def hint_behaviour(ted, objectid) -> HintBehaviour | None:
    """Decode every 0x4B8 entry, or return None when no 0x4B7 exists.

    Malformed framing, entry IDs or required minis raise ValueError.
    Fixup IDs are returned as integers; zero needs no load-time registration.
    """
    record = _object_record(ted, objectid)
    carriers = [n for n in record.body.children if n.type_id == 0x459]
    nodes = []
    for carrier in carriers:
        if not isinstance(carrier.body, ChunkBody):
            raise ValueError("0x459 must be chunk-framed")
        nodes.extend(n for n in carrier.body.children if n.type_id == 0x4B7)
    if not nodes:
        return None
    if len(nodes) != 1:
        raise ValueError("object has multiple 0x4B7 chunks")
    node = nodes[0]
    if not isinstance(node.body, RawBody) or not node.raw_size_word & _CONTAINER:
        raise ValueError("0x4B7 must be an opaque container")
    payload = node.body.payload
    if node.raw_size_word & ~_CONTAINER != len(payload):
        raise ValueError("0x4B7 size does not match its payload")
    entries = []
    pos = 0
    while pos < len(payload):
        if len(payload) - pos < 8:
            raise ValueError("0x4B7 has truncated entry framing")
        entry_id, size = struct.unpack_from("<II", payload, pos)
        pos += 8
        if entry_id != 0x4B8 or size & _CONTAINER:
            raise ValueError("0x4B7 must contain leaf 0x4B8 entries")
        end = pos + size
        if end > len(payload):
            raise ValueError("0x4B7 has truncated entry payload")
        fields = {}
        while pos < end:
            if end - pos < 2:
                raise ValueError("0x4B8 has truncated mini framing")
            mini_id, length = payload[pos:pos + 2]
            pos += 2
            if (mini_id not in (0, 1, 2, 3) or mini_id in fields
                    or length not in ((4, 8) if mini_id == 3 else (4,))
                    or pos + length > end):
                raise ValueError("0x4B8 has invalid behaviour minis")
            fields[mini_id] = int.from_bytes(payload[pos:pos + length], "little")
            pos += length
        if len(fields) != 4:
            raise ValueError("0x4B8 lacks required behaviour minis")
        entries.append(BehaviourEntry(*(fields[i] for i in range(4))))
    return HintBehaviour(tuple(entries))


def _first_hint_target(record):
    carriers = [n for n in record.body.children if n.type_id == 0x459]
    if len(carriers) != 1 or not isinstance(carriers[0].body, ChunkBody):
        raise ValueError("first Marker Hint requires exactly one chunk-framed 0x459")
    carrier = carriers[0]
    if any(n.type_id == 0x4B7 for n in carrier.body.children):
        raise ValueError("first Marker Hint requires no existing 0x4B7")
    bases = [n for n in carrier.body.children if n.type_id == 0x4B0]
    if len(bases) != 1 or not isinstance(bases[0].body, MiniBody):
        raise ValueError("first Marker Hint requires exactly one mini-framed 0x4B0")
    counts = [m for m in bases[0].body.minis if m.mini_id == 9]
    if (len(counts) != 1 or len(counts[0].payload) != 4
            or counts[0].payload != b"\0" * 4):
        raise ValueError("first Marker Hint requires one u32 mini 0x09 equal to zero")
    return carrier, counts[0]


def set_marker_hint(ted, objectid, text):
    """Replace hint text, or insert 0x482 with its first HINT behaviour.

    Text must be Latin-1 without NUL and at most 254 bytes. Invalid text,
    missing/ambiguous objects and malformed existing hints raise ValueError.
    First insertion requires one 0x459/0x4B0, one u32 mini 0x09 equal to
    zero, and no 0x4B7. Validation finishes before mutation. Empty text
    retains both the hint chunk and any behaviour.
    """
    payload = _encode_hint(text)
    record, node = _hint_node(ted, objectid)
    if node is None:
        carrier, count = _first_hint_target(record)
        children = record.body.children
        at = next((i for i, n in enumerate(children) if n.type_id == 0x476),
                  len(children))
        new_hint = ChunkNode(
            type_id=0x482, raw_size_word=_CONTAINER | len(payload),
            body=RawBody(payload), src_span=SrcSpan(0, 0))
        behaviour = ChunkNode(
            type_id=0x4B7, raw_size_word=_CONTAINER | len(_HINT_BEHAVIOUR),
            body=RawBody(_HINT_BEHAVIOUR), src_span=SrcSpan(0, 0))
        new_count = struct.pack("<I", 1)
        children.insert(at, new_hint)
        carrier.body.children.append(behaviour)
        count.payload = new_count
    else:
        _decode_hint(node)
        node.body = RawBody(payload)
        node.raw_size_word = _CONTAINER | len(payload)
    ted._source = None
