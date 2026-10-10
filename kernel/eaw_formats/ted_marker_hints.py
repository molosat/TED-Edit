"""Object Marker Hint reads/writes (OBSERVED 2026-10-09, TED-Edit pass16).

Child 0x482 of an object record follows 0x459/0x46E and precedes a build
pad's 0x476 (the only shipped order). It is an opaque container holding
one leaf chunk 0 with a single Latin-1, NUL-terminated mini 0x01.
Writes leave the undecoded 0x4B7 and 0x4B0 mini 0x09 untouched.
"""
from __future__ import annotations

import struct

from . import ted_objects
from .ted_format import ChunkBody, ChunkNode, RawBody, SrcSpan

_CONTAINER = 0x80000000


def _hint_node(ted, objectid):
    try:
        index = ted_objects.resolve_objectid(ted, objectid)
        record = ted_objects._object_records(ted)[index]
    except ted_objects.ObjectError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(record.body, ChunkBody):
        raise ValueError("object record is not chunk-framed")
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


def set_marker_hint(ted, objectid, text):
    """Replace or append only 0x482; an empty string retains the chunk.

    Text must be Latin-1 without NUL and at most 254 bytes. Invalid text,
    missing/ambiguous objects and malformed existing hints raise ValueError.
    """
    payload = _encode_hint(text)
    record, node = _hint_node(ted, objectid)
    if node is None:
        children = record.body.children
        at = next((i for i, n in enumerate(children) if n.type_id == 0x476),
                  len(children))
        children.insert(at, ChunkNode(
            type_id=0x482, raw_size_word=_CONTAINER | len(payload),
            body=RawBody(payload), src_span=SrcSpan(0, 0)))
    else:
        _decode_hint(node)
        node.body = RawBody(payload)
        node.raw_size_word = _CONTAINER | len(payload)
    ted._source = None
