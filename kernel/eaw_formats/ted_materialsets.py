"""Byte-faithful Texture panel Material Set Save/Load (dialog 143), OBSERVED 2026-10-12.

Decompile of FUN_1400aa780 / FUN_1400aaa20 and Ryloth land captures at
captures/tem establish Save
1083 as the complete c:1/c:101/c:2 chunk and Load 1082 as its verbatim
replacement. Every shipped map has 64 c:3 layer children; painted indices
are not remapped. Reproduction: a local evidence script;
capture bytes are never vendored.

Load changes that chunk and only the derived size words in its c:101 and
c:1 parents. Imports must be one container c:2 with exactly 64 c:3 chunks.
Space maps and land maps without one supported layer-list path are refused.
"""
from __future__ import annotations

import struct

from . import ted_populate
from .ted_format import (
    ChunkBody, ChunkNode, TedParseError, TedWriteError, parse,
)

__all__ = ["MaterialSetRefusal", "export_tem", "load_tem"]

_LAYER_LIST = (("c", 0x01), ("c", 0x101), ("c", 0x02))
_SIZE_MASK = 0x7FFFFFFF
_CONTAINER_BIT = 0x80000000


class MaterialSetRefusal(Exception):
    """Named refusal category; input bytes remain untouched."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def _map_nodes(raw: bytes) -> tuple[object, ChunkNode, ChunkNode, ChunkNode]:
    if not isinstance(raw, bytes):
        raise MaterialSetRefusal("invalid-arguments", "map must be bytes")
    try:
        ted = parse(raw)
        if ted.to_bytes(use_cache=False) != raw:
            raise MaterialSetRefusal(
                "structure-ambiguous", "map does not round-trip byte-for-byte")
    except TedParseError as exc:
        raise MaterialSetRefusal("parse-error", str(exc)) from exc
    except TedWriteError as exc:
        raise MaterialSetRefusal("write-error", str(exc)) from exc

    try:
        kind = ted_populate.header_kind(ted)
    except ted_populate.PopulateRefusal as exc:
        raise MaterialSetRefusal(exc.error_class, str(exc)) from exc
    if kind == "space":
        raise MaterialSetRefusal("unsupported-kind", "Material Set requires a land map")
    if kind != "land":
        raise MaterialSetRefusal("unsupported-kind", "Material Set requires a land map")

    found = []
    for depth in range(1, len(_LAYER_LIST) + 1):
        path = _LAYER_LIST[:depth]
        matches = ted.find_all(path)
        if len(matches) != 1 or not isinstance(matches[0], ChunkNode):
            raise MaterialSetRefusal(
                "structure-ambiguous", f"expected one chunk at {path!r}")
        if not isinstance(matches[0].body, ChunkBody):
            raise MaterialSetRefusal(
                "structure-ambiguous", f"expected a decoded chunk at {path!r}")
        found.append(matches[0])
    return ted, found[0], found[1], found[2]


def _layer_bytes(raw: bytes, layer_list: ChunkNode) -> bytes:
    span = layer_list.src_span
    return raw[span.offset:span.offset + span.length]


def _validate_tem(tem_bytes: bytes) -> None:
    if not isinstance(tem_bytes, bytes):
        raise MaterialSetRefusal("invalid-arguments", "material set must be bytes")
    if len(tem_bytes) < 8:
        raise MaterialSetRefusal("invalid-material-set", "material set lacks a chunk header")

    type_id, size_word = struct.unpack_from("<II", tem_bytes)
    if type_id != 0x02:
        raise MaterialSetRefusal("invalid-material-set", "material set must be one c:0x02 chunk")
    if not size_word & _CONTAINER_BIT:
        raise MaterialSetRefusal("invalid-material-set", "c:0x02 must have its container bit set")

    declared_size = size_word & _SIZE_MASK
    actual_size = len(tem_bytes) - 8
    if declared_size != actual_size:
        reason = "trailing bytes" if declared_size < actual_size else "truncated chunk body"
        raise MaterialSetRefusal("invalid-material-set", f"material set has {reason}")

    pos = 8
    count = 0
    while pos < len(tem_bytes):
        if len(tem_bytes) - pos < 8:
            raise MaterialSetRefusal("invalid-material-set", "material set has trailing bytes")
        child_type, child_word = struct.unpack_from("<II", tem_bytes, pos)
        child_end = pos + 8 + (child_word & _SIZE_MASK)
        if child_end > len(tem_bytes):
            raise MaterialSetRefusal("invalid-material-set", "layer chunk body is truncated")
        if child_type != 0x03:
            raise MaterialSetRefusal(
                "invalid-material-set", f"expected c:0x03 layer child, got {child_type:#x}")
        count += 1
        pos = child_end

    if count != 64:
        raise MaterialSetRefusal(
            "invalid-slot-count", f"material set has {count} layer slots; expected 64")


def export_tem(raw: bytes) -> bytes:
    """Save button 1083: return the complete layer-list chunk verbatim."""
    _, _, _, layer_list = _map_nodes(raw)
    return _layer_bytes(raw, layer_list)


def _adjust_parent_size(output: bytearray, parent: ChunkNode, delta: int) -> None:
    offset = parent.src_span.offset + 4
    old_word = struct.unpack_from("<I", output, offset)[0]
    size = (old_word & _SIZE_MASK) + delta
    if size < 0 or size > _SIZE_MASK:
        raise MaterialSetRefusal("size-overflow", "updated parent size is out of range")
    struct.pack_into("<I", output, offset, (old_word & _CONTAINER_BIT) | size)


def load_tem(raw: bytes, tem_bytes: bytes) -> bytes:
    """Load button 1082: replace c:1/c:101/c:2 verbatim and refresh parent sizes."""
    _, wrapper, terrain, layer_list = _map_nodes(raw)
    _validate_tem(tem_bytes)

    old = layer_list.src_span
    delta = len(tem_bytes) - old.length
    output = bytearray(raw[:old.offset] + tem_bytes + raw[old.offset + old.length:])
    _adjust_parent_size(output, terrain, delta)
    _adjust_parent_size(output, wrapper, delta)
    result = bytes(output)

    # Read back through the same map gates: the imported chunk must survive
    # structural parsing and remain byte-identical to the supplied file.
    _, _, _, checked_layer_list = _map_nodes(result)
    if _layer_bytes(result, checked_layer_list) != tem_bytes:
        raise MaterialSetRefusal("readback-failed", "reloaded layer-list chunk differs from file")
    return result
