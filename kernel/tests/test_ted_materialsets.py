"""Synthetic Texture panel Material Set Save/Load fixtures only."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_materialsets as materialsets
from eaw_formats.ted_format import parse
from ted_fixtures import (
    chunk, file, kind_header, layer_list, retail_like_names, space_map,
)

PATH = (("c", 1), ("c", 0x101), ("c", 0x02))


def map_bytes(layer_chunk=None, *, kind=1):
    if layer_chunk is None:
        layer_chunk = layer_list(retail_like_names((0, "PAINTED"), (63, "LAST")))
    terrain_body = (chunk(0x00, b"opaque terrain props") + layer_chunk
                    + chunk(0x05, b"heightfield bytes") + chunk(0xEE, b"keep me"))
    # c:101 is deliberately emitted without bit 31, despite containing chunks.
    terrain = chunk(0x101, terrain_body)
    wrapper = chunk(0x01, terrain + chunk(0xEF, b"wrapper sibling"), container_bit=True)
    return file(kind_header(kind), wrapper, b"tail")


def _node(raw, path):
    nodes = parse(raw).find_all(path)
    assert len(nodes) == 1
    return nodes[0]


def _expected_load(raw, tem_bytes):
    layer = _node(raw, PATH)
    terrain = _node(raw, PATH[:2])
    wrapper = _node(raw, PATH[:1])
    span = layer.src_span
    delta = len(tem_bytes) - span.length
    expected = bytearray(raw[:span.offset] + tem_bytes + raw[span.offset + span.length:])
    for parent in (terrain, wrapper):
        offset = parent.src_span.offset + 4
        word = struct.unpack_from("<I", expected, offset)[0]
        struct.pack_into("<I", expected, offset,
                         (word & 0x80000000) + ((word & 0x7FFFFFFF) + delta))
    return bytes(expected)


def test_export_returns_exact_layer_list_chunk():
    raw = map_bytes()
    layer = _node(raw, PATH)
    expected = raw[layer.src_span.offset:layer.src_span.offset + layer.src_span.length]

    assert materialsets.export_tem(raw) == expected
    assert struct.unpack_from("<II", expected) == (0x02, 0x80000000 | (len(expected) - 8))


def test_load_changes_only_layer_chunk_and_ancestor_size_words():
    raw = map_bytes()
    tem_bytes = layer_list(retail_like_names((0, "NEW"), (31, "PAINT"), (63, "END")))

    result = materialsets.load_tem(raw, tem_bytes)

    assert result == _expected_load(raw, tem_bytes)
    assert materialsets.export_tem(result) == tem_bytes
    assert parse(result).to_bytes(use_cache=False) == result


def _tem(children):
    return chunk(0x02, b"".join(children), container_bit=True)


@pytest.mark.parametrize(
    "tem_bytes,error_class",
    [
        (chunk(0x04, b"", container_bit=True), "invalid-material-set"),
        (_tem([chunk(0x04, b"") for _ in range(64)]), "invalid-material-set"),
        (_tem([chunk(0x03, b"") for _ in range(63)]), "invalid-slot-count"),
        (_tem([chunk(0x03, b"") for _ in range(65)]), "invalid-slot-count"),
        (_tem([chunk(0x03, b"") for _ in range(64)]) + b"\xAA", "invalid-material-set"),
    ],
    ids=["wrong-outer-type", "wrong-child-type", "63-slots", "65-slots", "trailing-byte"],
)
def test_invalid_material_set_is_refused(tem_bytes, error_class):
    raw = map_bytes()

    with pytest.raises(materialsets.MaterialSetRefusal) as exc:
        materialsets.load_tem(raw, tem_bytes)

    assert exc.value.error_class == error_class
    assert raw == map_bytes()


def test_space_map_is_refused():
    with pytest.raises(materialsets.MaterialSetRefusal) as exc:
        materialsets.export_tem(space_map())

    assert exc.value.error_class == "unsupported-kind"


def test_land_map_without_one_layer_list_is_refused():
    with pytest.raises(materialsets.MaterialSetRefusal) as exc:
        materialsets.export_tem(map_bytes(layer_chunk=b""))

    assert exc.value.error_class == "structure-ambiguous"


def test_duplicate_layer_lists_are_refused():
    one = layer_list(retail_like_names())
    with pytest.raises(materialsets.MaterialSetRefusal) as exc:
        materialsets.export_tem(map_bytes(one + one))

    assert exc.value.error_class == "structure-ambiguous"
