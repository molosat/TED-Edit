"""Parser behavior and the mandatory synthetic fixture suite."""
import pytest

from eaw_formats.ted_format import (
    ChunkBody, Degradation, Grammar, MiniBody, RawBody, TedParseError, parse, _parse,
)
from ted_fixtures import chunk, chunk_with_word, direct_root_map, mini, wrapped_map, LAYER_ID


def test_empty_file():
    ted = parse(b"")
    assert ted.roots == [] and ted.tail == b"" and ted.degradations == []


def test_wrapped_map_decodes_to_expected_tree():
    ted = parse(wrapped_map())
    assert len(ted.roots) == 1
    root = ted.roots[0]
    assert root.type_id == 0x01 and isinstance(root.body, ChunkBody)
    (terrain,) = root.body.children
    assert terrain.type_id == 0x101 and isinstance(terrain.body, ChunkBody)
    props, layer_list = terrain.body.children
    assert props.type_id == 0x00 and isinstance(props.body, MiniBody)
    assert [m.mini_id for m in props.body.minis] == [29]
    (layer,) = layer_list.body.children
    assert layer.type_id == LAYER_ID and isinstance(layer.body, MiniBody)
    assert [m.mini_id for m in layer.body.minis] == [12, 19]
    assert ted.degradations == []


def test_direct_root_map_same_subtree_shape():
    # the design notes: both authorised placements produce the same subtree shape
    wrapped = parse(wrapped_map()).roots[0].body.children[0]
    direct = parse(direct_root_map()).roots[0]
    def shape(node):
        if isinstance(node.body, ChunkBody):
            return (node.type_id, "chunks", tuple(shape(c) for c in node.body.children))
        if isinstance(node.body, MiniBody):
            return (node.type_id, "minis", tuple(m.mini_id for m in node.body.minis))
        return (node.type_id, "raw", node.body.payload)
    assert shape(wrapped) == shape(direct)


def test_root_overrun_raises():
    with pytest.raises(TedParseError) as exc:
        parse(chunk_with_word(0x01, 0x00000010, b"\x00" * 4))  # declares 16, has 4
    assert exc.value.offset == 0 and exc.value.path == ()


def test_tail_preserved_worked_example():
    # the design notes worked example: 10 bytes in, one chunk + 1-byte tail
    data = bytes.fromhex("13 00 00 00 01 00 00 80 AA FF".replace(" ", ""))
    ted = parse(data)
    (root,) = ted.roots
    assert root.raw_size_word == 0x80000001          # bit 31 verbatim
    assert isinstance(root.body, RawBody) and root.body.payload == b"\xAA"
    assert ted.tail == b"\xFF"
    assert ted.degradations == []                     # 0x13 unauthorised: not a condition


def test_degradation_law_membership_and_fields():
    # authorised parent tiles; two authorised children fail tiling (1-byte chunk bodies)
    body = chunk(0x101, b"\xAA") + chunk(0x101, b"\xBB")
    ted = parse(chunk(0x01, body))
    assert ted.degradations == [
        Degradation((("c", 0x01), ("c", 0x101)), 8),
        Degradation((("c", 0x01), ("c", 0x101)), 17),
    ]
    # both children are RawBody, whole; parse succeeded
    kids = ted.roots[0].body.children
    assert [type(k.body) for k in kids] == [RawBody, RawBody]


def test_oracle3_grammar_injection():
    # decoder follows the grammar it is given (s7.1 oracle 3): same bytes,
    # different grammar, different tree -- via the private seam only.
    data = chunk(0x42, mini(7, b"xy"))
    assert isinstance(parse(data).roots[0].body, RawBody)          # v1: raw
    g = Grammar([((("c", 0x42),), "minis")])
    assert isinstance(_parse(data, g).roots[0].body, MiniBody)     # injected: minis
