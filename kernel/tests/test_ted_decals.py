"""Synthetic decal records, editor wire bytes and TED raw-leaf integration."""
import math
import struct

import pytest

from eaw_formats.ted_decals import (
    Decals, new_decal, parse_decals, read_decals, write_decals,
)
from eaw_formats.ted_format import RawBody, parse
from ted_fixtures import chunk, mini


EDITOR_PAIR = bytes.fromhex(
    "100000004b000000000400000000010101020400000000030ce5932c45edd25045000000000404000000000508000020 "
    "410000204106040000803f0704030000000804020000000a04000000000b0401000000100000004b0000000004000000 "
    "00010101020404000000030c1dad2445dce26245000000000404efad153f0508000048410000e8400604cdcccc3e0704 "
    "010000000804040000000a04000000000b0401000000")
PATH = (("c", 1), ("c", 0x101), ("c", 6))


def test_editor_pair_round_trip_and_fields():
    assert len(EDITOR_PAIR) == 166
    decoded = parse_decals(EDITOR_PAIR)
    assert decoded.to_bytes() == EDITOR_PAIR
    first, second = decoded.decals
    assert first.render_mode == 0
    assert first.scale == (10, 10)
    assert first.intensity == 1.0
    assert first.angle == first.angle_degrees == 0
    assert first.picker == (3, 2)
    assert second.render_mode == 4
    assert second.scale == (12.5, 7.25)
    assert second.intensity == pytest.approx(0.4)
    assert second.angle == pytest.approx(math.radians(33.5))
    assert second.angle_degrees == pytest.approx(33.5)
    assert second.picker == (1, 4)
    assert first.position == struct.unpack("<3f", bytes.fromhex(
        "e5932c45edd2504500000000"))
    assert second.position == struct.unpack("<3f", bytes.fromhex(
        "1dad2445dce2624500000000"))
    created = new_decal(second.position, render_mode=4,
                        # The editor's stored angle differs by one f32 ULP
                        # from Python's radians(33.5); use the record's value.
                        angle=second.angle, scale=(12.5, 7.25),
                        intensity=0.4, picker=(1, 4))
    assert created.to_bytes() == EDITOR_PAIR[83:]
    assert [m.mini_id for m in created.minis] == list(range(9)) + [10, 11]


def test_empty_and_defaults():
    decoded = parse_decals(b"")
    assert decoded.decals == []
    assert decoded.to_bytes() == b""
    decal = new_decal((1, 2, 99))
    assert len(decal.to_bytes()) == 83
    assert decal.position == (1, 2, 0)
    assert decal.render_mode == decal.angle == 0
    assert decal.scale == (10, 10)
    assert decal.intensity == 1
    assert decal.picker == (0, 0)
    assert [(m.mini_id, m.payload) for m in decal.minis
            if m.mini_id in (0, 1, 10, 11)] == [
        (0, struct.pack("<I", 0)), (1, b"\x01"),
        (10, struct.pack("<f", 0)), (11, struct.pack("<I", 1))]


def test_write_recomputes_sizes_and_restores_empty():
    original = chunk(1, chunk(0x101, chunk(6, b"")), container_bit=True)
    ted = parse(original)
    node = ted.find_all(PATH)[0]
    assert isinstance(node.body, RawBody)
    assert node.raw_size_word == 0
    assert read_decals(ted).to_bytes() == b""
    decal = new_decal((1, 2, 3))
    write_decals(ted, Decals([decal]))
    expected = chunk(1, chunk(0x101, chunk(6, decal.to_bytes(),
                                           container_bit=True)), container_bit=True)
    assert node.raw_size_word == 0x80000053
    assert ted.to_bytes() == expected
    assert ted.to_bytes(use_cache=True) == expected
    reparsed = parse(ted.to_bytes())
    assert reparsed.find_all(PATH)[0].raw_size_word == 0x80000053
    assert read_decals(reparsed).decals[0].position == (1, 2, 0)
    write_decals(ted, [])
    assert node.raw_size_word == 0
    assert ted.to_bytes() == original


def test_unknown_minis_chunks_and_float_bits_survive():
    body = EDITOR_PAIR[:83][8:]
    body = body.replace(mini(4, struct.pack("<f", 0)),
                        mini(4, struct.pack("<I", 0x7f800001)))
    body += mini(0xf0, b"\xff\x00extra") + mini(0xf0, b"")
    before = chunk(0xab, b"opaque\xff", container_bit=True)
    after = chunk(0xcd, b"\x01")
    raw = before + chunk(0x10, body) + after + EDITOR_PAIR[83:]
    decoded = parse_decals(raw)
    assert len(decoded.decals) == 2
    assert math.isnan(decoded.decals[0].angle)
    assert decoded.decals[0].minis[-2].payload == b"\xff\x00extra"
    assert decoded.to_bytes() == raw
    decoded.decals[0].minis[-1].payload = b"edit"
    assert decoded.to_bytes() == (
        before + chunk(0x10, body[:-2] + mini(0xf0, b"edit"))
        + after + EDITOR_PAIR[83:])


def test_legacy_f64_mini_survives():
    body = EDITOR_PAIR[8:83].replace(mini(10, struct.pack("<f", 0)),
                                    mini(9, struct.pack("<d", 2.5)))
    raw = chunk(0x10, body)
    assert parse_decals(raw).to_bytes() == raw
    assert parse_decals(raw).decals[0].minis[-2].mini_id == 9


@pytest.mark.parametrize("raw", [
    b"\x10", EDITOR_PAIR[:-1], chunk(0x10, b"\x03"),
    chunk(0x10, b"\x03\x0cshort"),
    chunk(0x10, b"", container_bit=True),
    struct.pack("<II", 0xfe, 20) + b"short",
])
def test_malformed_input(raw):
    with pytest.raises(ValueError):
        parse_decals(raw)


@pytest.mark.parametrize("leaves", [b"", chunk(6, b"") * 2])
def test_missing_or_duplicate_leaf_refused(leaves):
    ted = parse(chunk(1, chunk(0x101, leaves)))
    original = ted.to_bytes()
    with pytest.raises(ValueError):
        read_decals(ted)
    with pytest.raises(ValueError):
        write_decals(ted, [new_decal((1, 2, 3))])
    assert ted.to_bytes() == original
