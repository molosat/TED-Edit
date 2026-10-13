"""Editor base-position bookkeeping for object-changing saves."""
from __future__ import annotations

import struct

from . import ted_objects
from .crc import eaw_crc32
from .ted_format import ChunkNode, RawBody, SrcSpan


def expected_payload(roster):
    """Return root c:3 bytes, or None, from objects in list order."""
    # DECOMPILED 2026-10-13: FUN_140071a40 -> FUN_14028e6f0;
    # consecutive TEAM_%02d types, first object only, stop at the first gap.
    first = {}
    for obj in roster:
        first.setdefault(obj.type_crc, obj.position)
    pairs = []
    index = 0
    while eaw_crc32(f"TEAM_{index:02d}_BASE_POSITION_MARKER") in first:
        position = first[eaw_crc32(f"TEAM_{index:02d}_BASE_POSITION_MARKER")]
        pairs.append(struct.pack("<2f", *position[:2]))
        index += 1
    return struct.pack("<I", len(pairs)) + b"".join(pairs) if pairs else None


def apply(ted):
    """Update c:3 and an existing header m:0x12, preserving other bytes."""
    payload = expected_payload(ted_objects.objects_roster(ted))
    for mini in ted.find_all((("c", 0), ("m", 0x12))):
        mini.payload = bytes([payload is not None])
    roots = [root for root in ted.roots if root.type_id == 3]
    if payload is None:
        ted.roots[:] = [root for root in ted.roots if root.type_id != 3]
    elif len(roots) == 1 and isinstance(roots[0].body, RawBody) \
            and roots[0].body.payload == payload:
        return
    elif roots:
        roots[0].body = RawBody(payload)
        roots[0].raw_size_word = len(payload)
        ted.roots[:] = [root for root in ted.roots
                        if root.type_id != 3 or root is roots[0]]
    else:
        # DECOMPILED 2026-10-13: FUN_140071a40 writes c:0,c:3,c:2,c:1.
        index = next(i for i, root in enumerate(ted.roots) if root.type_id == 0)
        ted.roots.insert(index + 1, ChunkNode(
            3, len(payload), RawBody(payload), SrcSpan(0, 0)))
