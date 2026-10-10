"""Starting Object reads/writes for build pads (OBSERVED 2026-10-09).

The opaque 0x476 body contains one leaf chunk 1 with up to seven ordered
minis; 21 of 3,954 shipped records stop early, after mini 0x03 or 0x04.
Mini 0x02 stores the under-construction (UC_) type CRC; zero means None.
"""
from __future__ import annotations

import struct
import zlib

from . import ted_objects
from .ted_format import ChunkBody, RawBody

# Shipped maps store minis 0x00/0x01 as 4 bytes; the retail editor saves them as 8.
_MINI_SHAPE = ((0, (4, 8)), (1, (4, 8)), (2, (4,)), (3, (4,)), (4, (1,)), (5, (4,)),
               (6, (4,)))


def type_crc(name: str) -> int:
    """Return the type-name CRC used by the game (uppercase Latin-1)."""
    return zlib.crc32(name.upper().encode("latin1"))


def _pad_node(ted, objectid):
    try:
        index = ted_objects.resolve_objectid(ted, objectid)
        record = ted_objects._object_records(ted)[index]
    except ted_objects.ObjectError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(record.body, ChunkBody):
        raise ValueError("object record is not chunk-framed")
    pads = [node for node in record.body.children if node.type_id == 0x476]
    if len(pads) > 1:
        raise ValueError("object has multiple 0x476 chunks")
    return pads[0] if pads else None


def _starting_offset(node):
    """Validate the observed shape and return mini 0x02's payload offset."""
    if not isinstance(node.body, RawBody) or not node.raw_size_word & 0x80000000:
        raise ValueError("0x476 must be an opaque container")
    payload = node.body.payload
    if len(payload) < 8:
        raise ValueError("0x476 lacks its inner chunk header")
    chunk_id, size_word = struct.unpack_from("<II", payload)
    if chunk_id != 1 or size_word != len(payload) - 8:
        raise ValueError("0x476 must contain exactly one leaf chunk 1")
    offset = 8
    starting_offset = None
    for count, (mini_id, lengths) in enumerate(_MINI_SHAPE):
        if offset == len(payload) and count > 2:
            break  # older maps stop after mini 0x03 or 0x04
        length = payload[offset + 1] if offset + 2 <= len(payload) else -1
        if (length not in lengths or offset + 2 + length > len(payload)
                or payload[offset] != mini_id):
            raise ValueError("0x476 mini list does not have the observed shape")
        offset += 2
        if mini_id == 2:
            starting_offset = offset
        offset += length
    if offset != len(payload):
        raise ValueError("0x476 mini list has trailing bytes")
    return starting_offset


def starting_object(ted, objectid) -> int | None:
    """Read the Starting Object CRC, or None for an object without 0x476.

    A pad with no Starting Object returns zero. Missing/ambiguous objects
    and malformed pad bodies raise ValueError.
    """
    node = _pad_node(ted, objectid)
    if node is None:
        return None
    offset = _starting_offset(node)
    return struct.unpack_from("<I", node.body.payload, offset)[0]


def set_starting_object(ted, objectid, value):
    """Replace only the Starting Object's four bytes; zero clears it.

    A string names the under-construction type, not the finished buildable.
    Invalid CRCs, missing objects/pads and malformed bodies raise ValueError.
    """
    crc = type_crc(value) if isinstance(value, str) else value
    if not isinstance(crc, int) or not 0 <= crc <= 0xFFFFFFFF:
        raise ValueError("Starting Object CRC must be a u32")
    node = _pad_node(ted, objectid)
    if node is None:
        raise ValueError(f"object {objectid} has no 0x476 build-pad chunk")
    offset = _starting_offset(node)
    payload = node.body.payload
    node.body = RawBody(payload[:offset] + struct.pack("<I", crc)
                        + payload[offset + 4:])
    ted._source = None
