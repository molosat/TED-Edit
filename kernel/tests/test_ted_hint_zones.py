"""Synthetic hint-zone framing, raw preservation, and exact edit bytes."""
import struct
import random
from collections import Counter

import pytest

from eaw_formats.ted_hint_zones import Connection, Hint, editor_hint_order, parse


# The only capture bytes embedded here: pass29's two 115-byte new-zone records.
EDITOR_ZONES_PASS29 = tuple(bytes.fromhex(raw) for raw in (
    "000000006b000080000000004b0000000208d0f21639c8010000040400000000030400000000010d4e6577205a6f6e652031353700050c73781945e9d7454580ee014306100000803f00000000000000000000803f0d049c0000000e0000000000000007000000000000000f00000000000000",
    "000000006b000080000000004b000000020830f41639c8010000040400000000030400000000010d4e6577205a6f6e652031353800050c73781945e9d7454580ee01430610000000000000803f000000000000803f0d049d0000000e0000000000000007000000000000000f00000000000000",
))


def chunk(ident, body=b"", container=False):
    return struct.pack("<II", ident, len(body) | (0x80000000 if container else 0)) + body


def mini(ident, payload):
    return bytes((ident, len(payload))) + payload


def properties(zone_id, name, hints=(), *, id_width=8):
    return (mini(2, zone_id.to_bytes(id_width, "little"))
            + mini(4, struct.pack("<I", len(hints)))
            + mini(3, struct.pack("<I", 725))
            + mini(1, name.encode("ascii") + b"\0")
            + mini(5, struct.pack("<3f", 1.25, -2.5, 3.75))
            + mini(6, bytes(range(16)))
            + b"".join(mini(8, token.encode("ascii") + b"\0")
                       + mini(9, struct.pack("<f", value)) for token, value in hints)
            + mini(13, struct.pack("<I", 0)))


def zone(body, connections=(), cells=(), *, connection_width=8):
    return chunk(0, chunk(0, body)
                 + chunk(14, b"".join(chunk(0, mini(1, target.to_bytes(connection_width, "little"))
                                         + mini(2, struct.pack("<I", code)))
                                     for target, code in connections), True)
                 + chunk(15)
                 + chunk(7, b"".join(chunk(0, mini(1, struct.pack("<2H", x, y))
                                        + mini(2, bytes((flag,))))
                                    for x, y, flag in cells), True), True)


@pytest.fixture
def two_zones():
    return (zone(properties(0x123456789abcdef0, "Alpha", [("Base", 2.0)]),
                 [(0xabcdef0123456789, 32), (9, 128)],
                 [(1, 2, 0), (65535, 256, 1), (5, 6, 255)])
            + zone(properties(0xabcdef0123456789, "Beta")))


def test_round_trip_and_fields(two_zones):
    decoded = parse(two_zones)
    assert decoded.to_bytes() == two_zones
    assert len(decoded.zones) == 2
    first, second = decoded.zones
    assert first.zone_id == 0x123456789abcdef0
    assert first.zone_id_width == 8
    assert first.name == "Alpha"
    assert first.centre == (1.25, -2.5, 3.75)
    assert first.hint_count == 1
    assert first.hints == [Hint("Base", 2.0)]
    assert first.connections == [Connection(0xabcdef0123456789, 32), Connection(9, 128)]
    assert first.cells == [(1, 2, 0), (65535, 256, 1), (5, 6, 255)]
    assert [c.chunk_id for c in first.children] == [0, 14, 15, 7]
    assert first.children[2].minis == []
    assert second.connections == []
    assert second.children[1].container_flag
    assert second.children[3].container_flag
    assert second.hints == []
    assert decoded.zone_by_name("Beta").chunk is second.chunk
    assert decoded.zone_by_name("missing") is None


@pytest.mark.parametrize("raw", EDITOR_ZONES_PASS29)
def test_pass29_new_zone_record_layout_and_round_trip(raw):
    assert len(raw) == 115
    decoded = parse(raw)
    assert decoded.to_bytes() == raw
    record = decoded.zones[0]
    assert [m.mini_id for m in record.minis] == [2, 4, 3, 1, 5, 6, 13]
    assert [c.chunk_id for c in record.children] == [0, 14, 7, 15]
    assert all(not c.container_flag and c.to_bytes() == chunk(c.chunk_id)
               for c in record.children[1:])
    assert record.hint_count == record.cell_count == 0
    assert record.hints == record.cells == record.connections == []
    assert record.colour in [(1, 0, 0, 1), (0, 1, 0, 1)]
    assert record.name == f"New Zone {record.list_index + 1}"


@pytest.mark.parametrize("width,ident", [(4, 0), (4, 0xffffffff),
                                      (8, 0), (8, 0xffffffffffffffff)])
@pytest.mark.parametrize("connection_width", [4, 8])
def test_id_widths_and_connection_targets_are_lossless(width, ident, connection_width):
    target = (1 << (connection_width * 8)) - 1
    raw = zone(properties(ident, "Alpha", id_width=width),
               [(target, 128), (0, 32)], connection_width=connection_width)
    decoded = parse(raw)
    record = decoded.zones[0]
    assert record.zone_id == ident
    assert record.zone_id_width == width
    assert record.connections == [Connection(target, 128), Connection(0, 32)]
    assert decoded.to_bytes() == raw


@pytest.mark.parametrize("payload", [None, b"", b"\x01", b"\x01" * 3,
                                     b"\x01" * 5, b"\x01" * 9])
def test_missing_or_invalid_id_width_is_not_decoded(payload):
    raw = zone(b"" if payload is None else mini(2, payload))
    decoded = parse(raw)
    assert decoded.zones[0].zone_id is None
    assert decoded.zones[0].zone_id_width is None
    assert decoded.to_bytes() == raw


def test_invalid_connection_target_width_is_not_decoded():
    raw = chunk(0, chunk(0, properties(7, "Alpha"))
                + chunk(14, chunk(0, mini(1, b"\x01" * 5)
                                  + mini(2, struct.pack("<I", 32))), True), True)
    decoded = parse(raw)
    assert decoded.zones[0].connections == []
    assert decoded.to_bytes() == raw


def test_add_append_remove_exact_bytes(two_zones):
    decoded = parse(two_zones)
    target = decoded.zone_by_name("Beta")
    original_body = properties(0xabcdef0123456789, "Beta")
    pair = mini(8, b"Chokepoint\0") + mini(9, struct.pack("<f", 0))
    target.add_hint("Chokepoint")
    edited_body = original_body[:10] + mini(4, struct.pack("<I", 1)) + original_body[16:] + pair
    expected = decoded.zones[0].to_bytes() + zone(edited_body)
    assert decoded.to_bytes() == expected
    assert len(expected) - len(two_zones) == 2 + len("Chokepoint") + 1 + 6
    assert target.hint_count == 1
    target.add_hint("High_Ground", 3.5)
    pair2 = mini(8, b"High_Ground\0") + mini(9, struct.pack("<f", 3.5))
    edited_body2 = edited_body[:12] + struct.pack("<I", 2) + edited_body[16:] + pair2
    assert decoded.to_bytes() == decoded.zones[0].to_bytes() + zone(edited_body2)
    assert [m.mini_id for m in target.minis][-5:] == [13, 8, 9, 8, 9]
    target.remove_hint(1)
    assert decoded.to_bytes() == expected
    target.remove_hint(0)
    assert decoded.to_bytes() == two_zones


def test_add_after_existing_pair(two_zones):
    decoded = parse(two_zones)
    target = decoded.zones[0]
    target.minis.insert(-1, type(target.minis[0])(0xf0, b"keep"))
    target.add_hint("Retreat", 4.0)
    assert [m.mini_id for m in target.minis][-6:] == [8, 9, 8, 9, 0xf0, 13]
    assert target.hints == [Hint("Base", 2.0), Hint("Retreat", 4.0)]


def test_value_changes_only_four_bytes(two_zones):
    decoded = parse(two_zones)
    needle = mini(8, b"Base\0") + mini(9, struct.pack("<f", 2.0))
    start = two_zones.index(needle) + len(needle) - 4
    decoded.zones[0].set_hint_value(0, 7.25)
    expected = two_zones[:start] + struct.pack("<f", 7.25) + two_zones[start + 4:]
    assert decoded.to_bytes() == expected
    assert decoded.zones[0].hints == [Hint("Base", 7.25)]


def test_name_and_token_edits(two_zones):
    decoded = parse(two_zones)
    first = decoded.zones[0]
    first.set_name("Longer Zone Name")
    first.set_hint_token(0, "Base_Entry")
    expected = (zone(properties(0x123456789abcdef0, "Longer Zone Name", [("Base_Entry", 2.0)]),
                     [(0xabcdef0123456789, 32), (9, 128)],
                     [(1, 2, 0), (65535, 256, 1), (5, 6, 255)])
                + decoded.zones[1].to_bytes())
    assert decoded.to_bytes() == expected
    assert parse(expected).zones[0].name == "Longer Zone Name"


def test_unknown_records_order_flags_and_float_bits():
    body = properties(7, "Raw")
    body = body.replace(mini(5, struct.pack("<3f", 1.25, -2.5, 3.75)),
                        mini(5, struct.pack("<III", 0x7f800001, 0x80000000, 1)))
    body += mini(0xf1, b"\xff\0\x80") + mini(0xf1, b"")
    children = (chunk(7, container=True) + chunk(99, b"opaque\xff")
                + chunk(0, body) + chunk(15) + chunk(14, container=True)
                + chunk(98, chunk(88, b"other") + chunk(87, container=True), True))
    raw = chunk(0, children, True) + chunk(123, b"top-level raw")
    decoded = parse(raw)
    assert decoded.to_bytes() == raw
    target = decoded.zones[0]
    assert [c.chunk_id for c in target.children] == [7, 99, 0, 15, 14, 98]
    assert target.minis[-2].payload == b"\xff\0\x80"
    target.add_hint("Base")
    target.remove_hint(0)
    assert decoded.to_bytes() == raw
    target.set_name("New")
    assert decoded.to_bytes() == raw.replace(b"Raw\0", b"New\0")


def test_unknown_minis_between_hint_pair_survive_removal():
    body = properties(1, "Pair", [("Base", 0.0)])
    body = body.replace(b"\x09\x04", mini(0xf2, b"keep") + b"\x09\x04")
    decoded = parse(zone(body))
    decoded.zones[0].remove_hint(0)
    expected = properties(1, "Pair")
    expected = expected[:-6] + mini(0xf2, b"keep") + expected[-6:]
    assert decoded.to_bytes() == zone(expected)


def test_observed_73_byte_properties():
    body = bytes.fromhex(
        "0208d006a130710200000404000000000304d502000001"
        "0b4e6577205a6f6e65203100050c744f3744fac32944"
        "07d33dc20610000080"
        "3f00000000000000000000803f0d0400000000")
    assert len(body) == 73
    decoded = parse(zone(body))
    target = decoded.zones[0]
    assert target.name == "New Zone 1"
    assert target.hint_count == 0
    assert target.centre == pytest.approx((733.24, 679.06, -47.46), abs=0.01)
    assert decoded.to_bytes() == zone(body)
    target.add_hint("Chokepoint")
    target.set_hint_value(0, 7.25)
    pair = bytes.fromhex("080b43686f6b65706f696e740009040000e840")
    expected = body[:12] + struct.pack("<I", 1) + body[16:] + pair
    assert decoded.to_bytes() == zone(expected)
    assert target.children[0].to_bytes() == chunk(0, expected)
    assert expected.endswith(bytes.fromhex("0d0400000000") + pair)


@pytest.mark.parametrize("raw", [
    b"\0", chunk(0)[:-1], chunk(0, b"x")[:-1],
    chunk(0, b"x", True), chunk(0, chunk(0, b"x"), True),
    chunk(0, chunk(0, b"\x01\x04x"), True),
    chunk(0, chunk(14, chunk(0, b"\x01"), True), True),
    chunk(0, chunk(7, chunk(0, b"\x01\x04x"), True), True),
    chunk(0, chunk(15, b"\x01"), True),
    chunk(123, chunk(99)[:-1], True),
])
def test_truncated_or_overrunning_input(raw):
    with pytest.raises(ValueError):
        parse(raw)


def test_empty_input_and_empty_zone():
    assert parse(b"").to_bytes() == b""
    raw = chunk(0, container=True)
    assert parse(raw).to_bytes() == raw


@pytest.mark.parametrize("operation", [
    lambda z: z.set_name("x" * 255),
    lambda z: z.set_name("bad\0name"),
    lambda z: z.add_hint("x" * 255),
    lambda z: z.set_hint_token(0, "bad\0token"),
    lambda z: z.set_hint_value(99, 1),
    lambda z: z.remove_hint(99),
])
def test_failed_edits_do_not_mutate(two_zones, operation):
    decoded = parse(two_zones)
    with pytest.raises((ValueError, IndexError)):
        operation(decoded.zones[0])
    assert decoded.to_bytes() == two_zones


# Family wave 2026-10-11 hint_order_vectors.json: tokens only, no map bytes.
EDITOR_HINT_ORDER_VECTORS = [
    (['Chokepoint', 'High_Ground', 'Base_Entry', 'Base_Perch_Point', 'Base', 'Retreat'],
     ['Chokepoint', 'High_Ground', 'Base_Entry', 'Base', 'Base_Perch_Point', 'Retreat']),
    (['Retreat', 'Base', 'Base_Perch_Point', 'Base_Entry', 'High_Ground', 'Chokepoint'],
     ['Retreat', 'Base', 'Base_Perch_Point', 'Base_Entry', 'High_Ground', 'Chokepoint']),
    (['Chokepoint', 'Ambush'],
     ['Ambush', 'Chokepoint']),
    (['Ambush', 'Chokepoint'],
     ['Ambush', 'Chokepoint']),
    (['Base', 'Chokepoint', 'Retreat', 'Base_Perch_Point', 'High_Ground', 'Base_Entry'],
     ['Base', 'Base_Perch_Point', 'Chokepoint', 'Retreat', 'High_Ground', 'Base_Entry']),
    (['Base_Entry', 'Base_Perch_Point', 'High_Ground', 'Retreat', 'Base', 'Chokepoint'],
     ['Base_Entry', 'Base', 'Base_Perch_Point', 'High_Ground', 'Retreat', 'Chokepoint']),
    (['Base_Entry', 'Retreat', 'Base_Perch_Point', 'Chokepoint', 'High_Ground', 'Base'],
     ['Base_Entry', 'Retreat', 'Base', 'Base_Perch_Point', 'Chokepoint', 'High_Ground']),
    (['Chokepoint', 'High_Ground', 'Base_Entry', 'Base_Perch_Point', 'Base', 'Retreat', 'Ambush', 'Overlook', 'Ford'],
     ['Ambush', 'Chokepoint', 'High_Ground', 'Base_Entry', 'Overlook', 'Base', 'Base_Perch_Point', 'Retreat', 'Ford']),
    (['Pass', 'Gate', 'Ridge', 'Ford', 'Overlook', 'Ambush', 'Retreat', 'Base', 'Base_Perch_Point', 'Base_Entry', 'High_Ground', 'Chokepoint'],
     ['Pass', 'Retreat', 'Gate', 'Ridge', 'Ford', 'Overlook', 'Ambush', 'Base', 'Base_Perch_Point', 'Base_Entry', 'High_Ground', 'Chokepoint']),
]


@pytest.mark.parametrize("written,expected", EDITOR_HINT_ORDER_VECTORS)
def test_editor_hint_order_vectors_and_idempotence(written, expected):
    original = written.copy()
    actual = editor_hint_order(written)
    assert actual == expected
    assert written == original
    assert editor_hint_order(actual) == actual
    assert editor_hint_order(iter(written)) == expected


@pytest.mark.parametrize("count", [0, 1, 8, 9, 12, 64, 65, 512, 513, 1024, 1025])
def test_editor_hint_order_permutation_property(count):
    # Deterministic generated inputs cover duplicates, arbitrary raw token
    # bytes and both growth factors without requiring a test dependency.
    rng = random.Random(count)
    for _ in range(3):
        tokens = [bytes(rng.randrange(1, 256) for _ in range(rng.randrange(1, 24)))
                  .decode("ascii", errors="surrogateescape") for _ in range(count)]
        if count > 1:
            tokens[-1] = tokens[0]
        original = tokens.copy()
        result = editor_hint_order(tokens)
        assert Counter(result) == Counter(tokens)
        assert tokens == original


def test_reordering_preserves_raw_values_and_unknown_mini_slots():
    target = parse(zone(properties(7, "Alpha", [("Chokepoint", 1.0)]))).zones[0]
    pair = target._hint_pairs()[0]
    value = struct.pack("<I", 0x7f800001)  # don't re-encode a signaling NaN
    target.minis[pair[1]].payload = value
    target.minis.insert(pair[1], type(target.minis[0])(0xf3, b"between"))
    unknown_index = next(i for i, m in enumerate(target.minis) if m.mini_id == 0xf3)
    target.add_hint("Ambush", -0.0)
    assert [h.token for h in target.hints] == ["Ambush", "Chokepoint"]
    assert [target.minis[v].payload for _, v in target._hint_pairs()] == [struct.pack("<f", -0.0), value]
    assert target.minis[unknown_index].payload == b"between"
    target.set_hint_token(1, "Base")
    assert dict((target.minis[t].payload, target.minis[v].payload)
                for t, v in target._hint_pairs()) == {b"Ambush\0": struct.pack("<f", -0.0), b"Base\0": value}
    assert target.hint_count == 2


@pytest.mark.parametrize("width", [4, 8])
def test_pass30_codec_cells_connections_centre_exact_bytes(width):
    from eaw_formats.ted_hint_zones import HintZones, Mini
    collection = HintZones()
    z = collection.append_zone((1, 2, 3), "A", (1, 0, 0, 1), 7, width)
    z.minis.append(Mini(0xf0, b"raw"))
    before = collection.to_bytes()
    z.paint_cells(((5, 3), (1, 2)))
    expected = chunk(7, chunk(0, mini(1, struct.pack("<2H", 5, 3)) + mini(2, b"\x01"))
                     + chunk(0, mini(1, struct.pack("<2H", 1, 2)) + mini(2, b"\x01")), True)
    assert z._list_chunk(7).to_bytes() == expected
    assert z.cell_count == 2 and z.centre == (1, 2, 3)
    populated = collection.to_bytes()
    z.erase_cells(((0, 0),))
    assert collection.to_bytes() == populated
    z.erase_cells(((5, 3), (1, 2)))
    assert collection.to_bytes() == before
    z.set_connection_bit(8, 2, width)
    z.set_connection_bit(8, 64, width)
    assert z._list_chunk(14).to_bytes() == chunk(14, chunk(
        0, mini(1, (8).to_bytes(width, "little")) + mini(2, struct.pack("<I", 66))), True)
    connected = collection.to_bytes()
    z.set_connection_bit(8, 2, width)
    z.set_connection_bit(8, 32, width, clear=True)
    assert collection.to_bytes() == connected
    z.set_connection_bit(8, 2, width, clear=True)
    assert z.connections == [Connection(8, 64)]
    z.set_connection_bit(8, 64, width, clear=True)
    assert collection.to_bytes() == before
    z.set_centre((10, -20, 30))
    assert collection.to_bytes() == before.replace(
        mini(5, struct.pack("<3f", 1, 2, 3)), mini(5, struct.pack("<3f", 10, -20, 30)))
    assert parse(collection.to_bytes()).to_bytes() == collection.to_bytes()
