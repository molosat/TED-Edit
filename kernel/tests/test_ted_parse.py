"""Parser behavior and the mandatory synthetic fixture suite."""
import pytest

from eaw_formats.ted_format import (
    ChunkBody, Degradation, Grammar, MiniBody, RawBody, TedParseError, parse, _parse,
)
from ted_fixtures import (
    FOREIGN_LAYER_ID,
    chunk,
    chunk_with_word,
    direct_root_map,
    foreign_wrapped_map,
    mini,
    wrapped_map,
)


def test_empty_file():
    ted = parse(b"")
    assert ted.roots == [] and ted.tail == b"" and ted.degradations == []


def test_wrapped_map_decodes_to_expected_tree():
    ted = parse(foreign_wrapped_map())
    assert len(ted.roots) == 1
    root = ted.roots[0]
    assert root.type_id == 0x01 and isinstance(root.body, ChunkBody)
    (terrain,) = root.body.children
    assert terrain.type_id == 0x101 and isinstance(terrain.body, ChunkBody)
    props, layer_list = terrain.body.children
    assert props.type_id == 0x00 and isinstance(props.body, MiniBody)
    assert [m.mini_id for m in props.body.minis] == [29]
    (layer,) = layer_list.body.children
    assert layer.type_id == FOREIGN_LAYER_ID and isinstance(layer.body, MiniBody)
    assert [m.mini_id for m in layer.body.minis] == [12, 19]
    assert ted.degradations == []


def test_wrapped_env_map_decodes_env_records():
    from ted_fixtures import env_record_body, mini as m, wrapped_env_map
    rec = env_record_body(m(0x19, b"DAY_BLUE_SKY\x00"), m(0x13, b"\x01\x00\x00\x00"))
    ted = parse(wrapped_env_map(rec, rec))
    env = ted.roots[0].body.children[0]           # the 0x100 chunk
    assert env.type_id == 0x100 and isinstance(env.body, ChunkBody)
    env_list = env.body.children[0]               # the 0x4 list
    assert env_list.type_id == 0x4
    kids = env_list.body.children
    assert [c.type_id for c in kids] == [0x6, 0x6, 0x5]
    assert isinstance(kids[0].body, MiniBody)
    assert [mn.mini_id for mn in kids[0].body.minis] == [0x19, 0x13]
    # raw siblings stay raw
    assert isinstance(env.body.children[1].body, RawBody)   # 0x2 global
    assert isinstance(env.body.children[2].body, RawBody)   # 0x8 constant
    assert ted.degradations == []


def test_env_record_bad_mini_tiling_degrades():
    from ted_fixtures import wrapped_env_map
    # a 0x6 body that cannot tile as minis (1 stray byte)
    ted = parse(chunk(0x01, chunk(0x100, chunk(0x4, chunk(0x6, b"\xFF")))))
    d = ted.degradations
    assert len(d) == 1
    assert d[0].path == (("c", 0x01), ("c", 0x100), ("c", 0x4), ("c", 0x6))


def test_root_properties_decodes_minis():
    from ted_fixtures import mini as m, properties_chunk
    name = "Rattatak".encode("utf-16-le") + b"\x00\x00"
    ted = parse(properties_chunk(m(0x04, b"\x01\x00\x00\x00"), m(0x08, name)))
    props = ted.roots[0]
    assert props.type_id == 0x00 and isinstance(props.body, MiniBody)
    assert [mn.mini_id for mn in props.body.minis] == [0x04, 0x08]
    assert props.body.minis[1].payload == name
    assert ted.degradations == []


def test_root_properties_bad_tiling_degrades():
    ted = parse(chunk(0x00, b"\x04"))   # 1 byte: cannot frame a mini header
    assert ted.degradations == [Degradation((("c", 0x00),), 0)]


def test_direct_root_101_decodes_raw_after_retirement():
    # Records 6-9 RETIRED 2026-08-26: a terrain chunk 0x101 only decodes when
    # wrapped under 0x01. At the root it is an opaque leaf, NOT terrain.
    wrapped = parse(wrapped_map()).roots[0].body.children[0]
    assert isinstance(wrapped.body, ChunkBody)          # wrapped 0x101 -> terrain
    direct = parse(direct_root_map()).roots[0]
    assert direct.type_id == 0x101
    assert isinstance(direct.body, RawBody)             # direct-root 0x101 -> raw leaf
    assert direct.body.payload == direct_root_map()[8:]  # whole body is opaque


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


def test_terrain_absent_still_parses():
    ted = parse(chunk(0x01, b""))       # empty wrapper body tiles as zero children
    assert isinstance(ted.roots[0].body, ChunkBody)
    assert ted.roots[0].body.children == [] and ted.degradations == []


def test_byte_identical_bodies_distinguished_only_by_path():
    # 8 zero bytes tile as ONE zero-length chunk AND as FOUR zero-length minis.
    # Classification must be path-driven, never content-guessed (s7.2).
    payload = b"\x00" * 8
    g = Grammar([((("c", 0x0A),), "chunks"), ((("c", 0x0B),), "minis")])
    a = _parse(chunk(0x0A, payload), g).roots[0]
    b = _parse(chunk(0x0B, payload), g).roots[0]
    assert isinstance(a.body, ChunkBody) and len(a.body.children) == 1
    assert isinstance(b.body, MiniBody) and len(b.body.minis) == 4


def test_coincidentally_tiling_unauthorised_stays_raw():
    payload = b"\x02\x00\x00\x00" * 4   # the real-world passability shape (s5.1)
    ted = parse(chunk(0x42, payload))
    assert isinstance(ted.roots[0].body, RawBody)
    assert ted.degradations == []       # unauthorised: not a condition at all


def test_authorised_nontiling_degrades_and_records():
    # trailing byte after last child
    ted = parse(chunk(0x01, chunk(0x101, b"") + b"\xFF"))
    assert isinstance(ted.roots[0].body, RawBody)
    assert ted.degradations == [Degradation((("c", 0x01),), 0)]
    # child overrunning the body
    ted2 = parse(chunk(0x01, chunk_with_word(0x101, 0x00000100, b"\x00" * 8)))
    assert isinstance(ted2.roots[0].body, RawBody)
    assert ted2.degradations == [Degradation((("c", 0x01),), 0)]


def test_midbody_remainder_pair_pins_per_kind_widths():
    # chunks body: 1-7 trailing bytes each degrade (cannot hold an 8-byte header)
    for r in range(1, 8):
        ted = parse(chunk(0x01, chunk(0x101, b"") + b"\x00" * r))
        assert isinstance(ted.roots[0].body, RawBody), f"remainder {r} must degrade"
    # minis body: those same remainders tile as 2-byte minis and DECODE
    g = Grammar([((("c", 0x0B),), "minis")])
    for r in range(2, 8, 2):
        ted = _parse(chunk(0x0B, b"\x00" * r), g)
        assert isinstance(ted.roots[0].body, MiniBody), f"remainder {r} must decode"
    # a single remaining byte fails either kind
    assert isinstance(_parse(chunk(0x0B, b"\x00"), g).roots[0].body, RawBody)


def test_exact_16_byte_double_overrun_degrades_not_raises():
    data = bytes.fromhex("01000000" "08000000" "00000000" "FFFFFF7F")
    ted = parse(data)                    # must NOT raise (s5.3)
    assert isinstance(ted.roots[0].body, RawBody)
    assert ted.degradations == [Degradation((("c", 0x01),), 0)]  # parent's header offset


def test_nested_double_failure_exactly_one_record():
    # s7.2: parent fails framing before the child body is examined
    data = bytes.fromhex("01000000" "0A000000" "01010000" "01000000" "AA" "FF")
    ted = parse(data)
    assert ted.degradations == [Degradation((("c", 0x01),), 0)]


def test_tails_and_root_overrun():
    for r in range(1, 8):
        blob = chunk(0x13, b"") + b"\xEE" * r
        assert parse(blob).tail == b"\xEE" * r
    with pytest.raises(TedParseError):
        parse(chunk_with_word(0x01, 0x00000009, b"\x00" * 8))


def test_zero_length_records_and_duplicates_legal():
    g = Grammar([((("c", 0x0B),), "minis")])
    ted = _parse(chunk(0x0B, mini(4, b"") + mini(4, b"") + mini(9, b"")), g)
    assert [m.mini_id for m in ted.roots[0].body.minis] == [4, 4, 9]
    ted2 = parse(chunk(0x01, chunk(0x101, b"") + chunk(0x101, b"")))
    assert [c.type_id for c in ted2.roots[0].body.children] == [0x101, 0x101]


def test_record_count_pair_no_count_is_a_criterion():
    # 257 zero-length minis tile exactly -> DECODE (one past rev-5/6's cap)
    g = Grammar([((("c", 0x0B),), "minis")])
    ted = _parse(chunk(0x0B, b"\x00\x00" * 257), g)
    assert isinstance(ted.roots[0].body, MiniBody)
    assert len(ted.roots[0].body.minis) == 257 and ted.degradations == []
    # 65,537 zero-length chunks tile exactly -> DECODE
    g2 = Grammar([((("c", 0x0A),), "chunks")])
    ted2 = _parse(chunk(0x0A, chunk(0x00, b"") * 65_537), g2)
    assert len(ted2.roots[0].body.children) == 65_537 and ted2.degradations == []


def test_257_minis_with_trailing_byte_degrades():
    g = Grammar([((("c", 0x0B),), "minis")])
    ted = _parse(chunk(0x0B, b"\x00\x00" * 257 + b"\xFF"), g)
    assert isinstance(ted.roots[0].body, RawBody)
    assert ted.degradations == [Degradation((("c", 0x0B),), 0)]


def test_direct_root_101_no_longer_degrades_after_retirement():
    # Before retirement, direct-root 0x101 was "chunks" and an un-tileable body
    # was a degradation. Retired to raw 2026-08-26: the body is now authoritative
    # opaque bytes -- no degradation, whatever the body contains. The SAME bytes
    # under the 0x01 wrapper still degrade (0x101 stays "chunks" there).
    body = chunk(0x00, b"") + b"\xFF"                       # fails 8-byte tiling
    ted = parse(chunk(0x101, body))                        # direct-root -> raw
    assert ted.degradations == []
    assert isinstance(ted.roots[0].body, RawBody)
    wrapped = parse(chunk(0x01, chunk(0x101, body)))       # wrapped -> still degrades
    assert wrapped.degradations == [
        Degradation((("c", 0x01), ("c", 0x101)), 8)]


def test_zero_byte_body_coincidentally_tiles():
    g = Grammar([((("c", 0x0A),), "chunks"), ((("c", 0x0B),), "minis")])
    assert _parse(chunk(0x0A, b""), g).roots[0].body == ChunkBody([])
    assert _parse(chunk(0x0B, b""), g).roots[0].body == MiniBody([])
