"""Synthetic whole-map shifts; no game assets or editor required."""
import itertools
import struct

import pytest

from eaw_formats.ted_format import ChunkBody, RawBody, parse
from eaw_formats.ted_hint_zones import parse as parse_zones
from eaw_formats.ted_objects import _object_records, _transform_minis
from eaw_formats.ted_shift import shift_map
from eaw_formats import ted_decals, ted_tracks
from ted_fixtures import chunk, mini, object_record


N = 4
S = 7.5  # Deliberately not the observed map's 20, to exercise scale derivation.
TERRAIN = tuple(0xAABB0000 + i for i in range(N * N))
PASSABILITY = tuple(1000 + i for i in range(N * N))
CELLS = ((3, 0, 1), (0, 3, 255), (2, 1, 0))
IDS = (0x123456789ABCDEF0, 0xFEDCBA9876543210)


def path(*ids):
    return tuple(("c", ident) for ident in ids)


def node(ted, *ids):
    return ted.find_all(path(*ids))[0]


def zone(zone_id, other_id, cells):
    props = (mini(2, struct.pack("<Q", zone_id))
             + mini(5, struct.pack("<3f", 1.25, -2.5, 3.75))
             + mini(0xF0, b"opaque"))
    connections = b"".join(chunk(0, mini(1, struct.pack("<Q", target))
                                   + mini(2, struct.pack("<I", code)))
                           for target, code in ((other_id, 128), (zone_id, 32)))
    records = b"".join(chunk(0, mini(1, struct.pack("<2H", x, y))
                               + mini(2, bytes((flag,))) + mini(99, b"keep"))
                       for x, y, flag in cells)
    return chunk(0, chunk(0, props) + chunk(14, connections, container_bit=True)
                 + chunk(15, b"") + chunk(7, records, container_bit=True),
                 container_bit=True)


def map_bytes():
    header = chunk(0, mini(0x10, struct.pack("<f", N * S))
                   + mini(0x11, struct.pack("<f", N * S)))
    terrain = chunk(0x101, chunk(5, struct.pack("<16I", *TERRAIN))
                    + chunk(6, b"") + chunk(9, b""))
    objects = chunk(0x102, chunk(0, b"")
                    + chunk(1, object_record(1, 55, (2.5, 10.0, 17.25),
                                             (0.1, 0.2, 0.3))
                            + object_record(2, 66, (-5.0, 12.5, -7.0),
                                            (-0.1, 0.0, 3.0)))
                    + chunk(8, b""))
    hints = zone(IDS[0], IDS[1], CELLS) + zone(IDS[1], IDS[0], ((1, 2, 2),))
    return header + chunk(1, terrain + chunk(0x10A, struct.pack("<16I", *PASSABILITY))
                         + objects + chunk(0x10B, hints) + chunk(0x10C, b"untouched"))


@pytest.mark.parametrize("dx,dy", [(1, 0), (0, -2), (3, 1), (-1, 0), (N, -N)])
def test_shift_exact_bytes_and_inverse(dx, dy):
    raw = map_bytes()
    ted = parse(raw)
    before_zones = parse_zones(node(ted, 1, 0x10B).body.payload)
    expected = parse(raw)
    terrain_values = [TERRAIN[((y - dy) % N) * N + (x - dx) % N]
                      for y in range(N) for x in range(N)]
    pass_values = [PASSABILITY[((x - dx) % N) * N + (y - dy) % N]
                   for x in range(N) for y in range(N)]
    node(expected, 1, 0x101, 5).body = RawBody(struct.pack("<16I", *terrain_values))
    node(expected, 1, 0x10A).body = RawBody(struct.pack("<16I", *pass_values))
    for record in _object_records(expected):
        position = next(m for m in _transform_minis(record) if m.mini_id == 4)
        x, y, z = struct.unpack("<3f", position.payload)
        position.payload = struct.pack("<3f", x + dx * S, y + dy * S, z)
    expected_zones = parse_zones(node(expected, 1, 0x10B).body.payload)
    for zone_view in expected_zones.zones:
        centre = next(m for m in zone_view.minis if m.mini_id == 5)
        x, y, z = zone_view.centre
        centre.payload = struct.pack("<3f", x + dx * S, y + dy * S, z)
        for cell in next(c for c in zone_view.children if c.chunk_id == 7).children:
            xy = next(m for m in cell.minis if m.mini_id == 1)
            x, y = struct.unpack("<2H", xy.payload)
            xy.payload = struct.pack("<2H", (x + dx) % N, (y + dy) % N)
    node(expected, 1, 0x10B).body = RawBody(expected_zones.to_bytes())

    shift_map(ted, dx, dy)
    # Exact comparison also checks every rotation, pointer mini and unknown byte.
    assert ted.to_bytes() == expected.to_bytes()
    assert ted._source is None
    assert ted.to_bytes(use_cache=True) == expected.to_bytes()
    assert struct.unpack("<16I", node(ted, 1, 0x101, 5).body.payload) == tuple(terrain_values)
    assert struct.unpack("<16I", node(ted, 1, 0x10A).body.payload) == tuple(pass_values)
    after_zones = parse_zones(node(ted, 1, 0x10B).body.payload)
    for before, after in zip(before_zones.zones, after_zones.zones):
        assert after.zone_id == before.zone_id
        assert after.connections == before.connections
        assert after.centre == (before.centre[0] + dx * S,
                                before.centre[1] + dy * S, before.centre[2])
        assert after.cells == [((x + dx) % N, (y + dy) % N, flag)
                               for x, y, flag in before.cells]
    shift_map(ted, -dx, -dy)
    assert ted.to_bytes() == raw


def test_zero_shift_is_noop():
    ted = parse(map_bytes())
    cached = ted._source
    body = node(ted, 1, 0x101, 5).body
    shift_map(ted, 0, 0)
    assert ted._source is cached
    assert node(ted, 1, 0x101, 5).body is body
    assert ted.to_bytes() == cached


def remove(ted, ids):
    target = node(ted, *ids)
    parent = ted.roots if len(ids) == 1 else node(ted, *ids[:-1]).body.children
    parent.remove(target)


@pytest.mark.parametrize("ids", [(0,), (1,), (1, 0x101, 5), (1, 0x10A), (1, 0x10B)])
def test_missing_required_chunks(ids):
    ted = parse(map_bytes())
    remove(ted, ids)
    assert_refusal(ted, "root chunks" if len(ids) == 1 else "missing")


def assert_refusal(ted, reason, dx=1, dy=1, **kwargs):
    before = ted.to_bytes()
    cached = ted._source
    with pytest.raises(ValueError, match=reason):
        shift_map(ted, dx, dy, **kwargs)
    assert ted.to_bytes() == before
    assert ted._source is cached


@pytest.mark.parametrize("ident", [0, 1, 0x13, 0x101])
def test_extra_root(ident):
    ted = parse(map_bytes() + chunk(ident, b""))
    assert_refusal(ted, "root chunks")


@pytest.mark.parametrize("ids", [(1, 0x102, 0), (1, 0x102, 8)])
def test_nonempty_unsupported_chunk(ids):
    ted = parse(map_bytes())
    node(ted, *ids).body = RawBody(b"unsupported")
    assert_refusal(ted, "non-empty unsupported chunk")


@pytest.mark.parametrize("payload", [b"", b"x", bytes(20), bytes(63)])
def test_invalid_terrain_length(payload):
    ted = parse(map_bytes())
    node(ted, 1, 0x101, 5).body = RawBody(payload)
    assert_refusal(ted, "terrain grid length")


def test_passability_length():
    ted = parse(map_bytes())
    node(ted, 1, 0x10A).body = RawBody(bytes(60))
    assert_refusal(ted, "passability grid length")


@pytest.mark.parametrize("width,height", [(30, 31), (0, 0), (-30, -30),
                                          (float("inf"), float("inf")),
                                          (float("nan"), float("nan"))])
def test_invalid_world_dimensions(width, height):
    ted = parse(map_bytes())
    for ident, value in ((0x10, width), (0x11, height)):
        ted.find_all((("c", 0), ("m", ident)))[0].payload = struct.pack("<f", value)
    assert_refusal(ted, "world_width")


@pytest.mark.parametrize("ident", [0x10, 0x11])
def test_missing_world_dimension(ident):
    ted = parse(map_bytes())
    node(ted, 0).body.minis[:] = [m for m in node(ted, 0).body.minis if m.mini_id != ident]
    assert_refusal(ted, "missing")


def test_malformed_world_dimension():
    ted = parse(map_bytes())
    ted.find_all((("c", 0), ("m", 0x10)))[0].payload = b"x"
    assert_refusal(ted, "world_width/world_height")


@pytest.mark.parametrize("mode", ["missing", "short", "opaque"])
def test_invalid_object_position(mode):
    ted = parse(map_bytes())
    # Second record ensures a valid earlier object has not already been mutated.
    record = _object_records(ted)[1]
    minis = _transform_minis(record)
    position = next(m for m in minis if m.mini_id == 4)
    if mode == "missing":
        minis.remove(position)
    elif mode == "short":
        position.payload = bytes(8)
    else:
        record.body = RawBody(b"opaque")
    assert_refusal(ted, "12-byte position")


@pytest.mark.parametrize("payload", [b"x", chunk(0, b"x", container_bit=True),
                                      chunk(0, b""),
                                      chunk(0, chunk(0, mini(2, bytes(8))), container_bit=True),
                                      chunk(0, chunk(0, mini(5, bytes(12))), container_bit=True)])
def test_malformed_hint_zones(payload):
    ted = parse(map_bytes())
    node(ted, 1, 0x10B).body = RawBody(payload)
    assert_refusal(ted, "malformed hint-zone payload")


@pytest.mark.parametrize("part,mini_id,size", [("properties", 5, 8),
                                               ("properties", 2, 6),
                                               ("cells", 1, 2), ("cells", 2, 4),
                                               ("connections", 1, 6),
                                               ("connections", 2, 1)])
def test_malformed_hint_zone_fields(part, mini_id, size):
    ted = parse(map_bytes())
    zones = parse_zones(node(ted, 1, 0x10B).body.payload)
    last = zones.zones[-1]
    minis = last.minis if part == "properties" else next(
        c for c in last.children if c.chunk_id == (7 if part == "cells" else 14)
    ).children[0].minis
    next(m for m in minis if m.mini_id == mini_id).payload = bytes(size)
    node(ted, 1, 0x10B).body = RawBody(zones.to_bytes())
    assert_refusal(ted, "malformed hint-zone payload")


@pytest.mark.parametrize("dx,dy", [(5, 0), (-5, 0), (0, 5), (0, -5),
                                  (1.0, 0), (0, "1"), (True, 0)])
def test_invalid_delta(dx, dy):
    assert_refusal(parse(map_bytes()), "<= N|must be ints", dx, dy)


def test_empty_hint_zones():
    ted = parse(map_bytes())
    node(ted, 1, 0x10B).body = RawBody(b"")
    shift_map(ted, 1, -1)
    assert node(ted, 1, 0x10B).body.payload == b""


def test_z_bits_preserved():
    ted = parse(map_bytes())
    position = next(m for m in _transform_minis(_object_records(ted)[0]) if m.mini_id == 4)
    position.payload = position.payload[:8] + struct.pack("<I", 0x7F800001)
    zones = parse_zones(node(ted, 1, 0x10B).body.payload)
    centre = next(m for m in zones.zones[0].minis if m.mini_id == 5)
    centre.payload = centre.payload[:8] + struct.pack("<I", 0x80000000)
    node(ted, 1, 0x10B).body = RawBody(zones.to_bytes())
    shift_map(ted, 1, -1)
    assert position.payload[8:] == struct.pack("<I", 0x7F800001)
    shifted = parse_zones(node(ted, 1, 0x10B).body.payload)
    assert next(m for m in shifted.zones[0].minis if m.mini_id == 5).payload[8:] == struct.pack("<I", 0x80000000)


def team_entry(objectid, x, y):
    return chunk(0x0B, mini(0x0C, struct.pack("<I", objectid))
                 + mini(0x0D, struct.pack("<I", 0xABCDEF01))
                 + mini(0x0E, struct.pack("<f", x))
                 + mini(0x0F, struct.pack("<f", y)))


def consistent_teams():
    return chunk(2, team_entry(1, 2.5 / (N * S), 10.0 / (N * S))
                 + team_entry(2, -5.0 / (N * S), 12.5 / (N * S)))


PAIRS = ((1.25, -2.5), (100.0, 200.0), (-30.0, 45.0))


def pairs_root():
    return chunk(3, struct.pack("<I", len(PAIRS))
                 + b"".join(struct.pack("<2f", *xy) for xy in PAIRS))


def test_absent_world_dimensions_use_twenty_without_adding_minis():
    ted = parse(map_bytes())
    node(ted, 0).body.minis.clear()
    shift_map(ted, 2, -1)
    assert node(ted, 0).body.minis == []
    positions = [struct.unpack("<3f", next(m for m in _transform_minis(record)
                                          if m.mini_id == 4).payload)
                 for record in _object_records(ted)]
    assert positions == [(42.5, -10.0, 17.25), (35.0, -7.5, -7.0)]


@pytest.mark.parametrize("dx,dy", [(2, -1), (2, 0), (0, -1)])
def test_team_normalization_and_fraction_translation(dx, dy):
    # The second entry matches x but not y: BOTH must match to recompute.
    raw = map_bytes() + chunk(2, team_entry(1, 2.5 / (N * S), 10.0 / (N * S))
                             + team_entry(2, -5.0 / (N * S), 0.7)
                             + team_entry(999, -0.0, 0.9))
    ted = parse(raw)
    before = [tuple(m.payload for m in entry.body.minis)
              for entry in node(ted, 2).body.children]
    shift_map(ted, dx, dy)
    entries = node(ted, 2).body.children
    new_position = next(m for m in _transform_minis(_object_records(ted)[0])
                        if m.mini_id == 4).payload
    xy = struct.unpack("<2f", new_position[:8])
    for index, entry in enumerate(entries):
        assert [m.mini_id for m in entry.body.minis] == [0x0C, 0x0D, 0x0E, 0x0F]
        assert tuple(m.payload for m in entry.body.minis[:2]) == before[index][:2]
        for axis, delta in enumerate((dx, dy)):
            old = before[index][axis + 2]
            expected = (old if delta == 0 else struct.pack("<f", xy[axis] / (N * S))
                        if index == 0 else struct.pack("<f", struct.unpack("<f", old)[0]
                                                       + delta * S / (N * S)))
            assert entry.body.minis[axis + 2].payload == expected
    assert ted._source is None


def test_ambiguous_objectid_uses_fraction_translation():
    ted = parse(map_bytes() + consistent_teams())
    minis = _transform_minis(_object_records(ted)[1])
    next(m for m in minis if m.mini_id == 0).payload = struct.pack("<I", 1)
    entry = node(ted, 2).body.children[0]
    old = [m.payload for m in entry.body.minis[2:]]
    shift_map(ted, 2, -1)
    assert [m.payload for m in entry.body.minis[2:]] == [
        struct.pack("<f", struct.unpack("<f", payload)[0] + delta / N)
        for payload, delta in zip(old, (2, -1))]


def test_unrepresentable_old_normalization_uses_fraction_translation():
    ted = parse(map_bytes() + chunk(2, team_entry(1, 0.0, 0.0)))
    for m in node(ted, 0).body.minis:
        m.payload = struct.pack("<f", 1e-40)
    shift_map(ted, 1, -1)
    assert [m.payload for m in node(ted, 2).body.children[0].body.minis[2:]] == [
        struct.pack("<f", 0.25), struct.pack("<f", -0.25)]


def test_optional_tables_with_absent_world_dimensions():
    ted = parse(map_bytes() + chunk(2, team_entry(1, 2.5 / (N * 20), 10 / (N * 20)))
                + pairs_root())
    node(ted, 0).body.minis.clear()
    raw = ted.to_bytes()
    shift_map(ted, 2, -1)
    assert [m.payload for m in node(ted, 2).body.children[0].body.minis[2:]] == [
        struct.pack("<f", 42.5 / 80), struct.pack("<f", -10 / 80)]
    assert node(ted, 3).body.payload == struct.pack("<I", len(PAIRS)) + b"".join(
        struct.pack("<2f", x + 40, y - 20) for x, y in PAIRS)
    shift_map(ted, -2, 1)
    assert ted.to_bytes() == raw


@pytest.mark.parametrize("mode", ["opaque_table", "wrong_child", "opaque_entry",
                                  "order", "missing", "extra", "short"])
def test_malformed_team_table_refuses_before_mutation(mode):
    ted = parse(map_bytes() + consistent_teams())
    table = node(ted, 2)
    entry = table.body.children[-1]
    if mode == "opaque_table":
        table.body = RawBody(b"opaque")
    elif mode == "wrong_child":
        entry.type_id = 0x0A
    elif mode == "opaque_entry":
        entry.body = RawBody(b"opaque")
    elif mode == "order":
        entry.body.minis.reverse()
    elif mode == "missing":
        entry.body.minis.pop()
    elif mode == "extra":
        entry.body.minis.append(entry.body.minis[0])
    else:
        entry.body.minis[-1].payload = b"x"
    assert_refusal(ted, "team")


@pytest.mark.parametrize("dx,dy", [(2, -1), (2, 0), (0, -1)])
def test_root_three_translates_world_pairs(dx, dy):
    ted = parse(map_bytes() + pairs_root())
    payload = node(ted, 3).body.payload
    # Preserve a signalling NaN bit pattern on the unshifted axis.
    if not dx:
        payload = payload[:4] + struct.pack("<I", 0x7F800001) + payload[8:]
    if not dy:
        payload = payload[:8] + struct.pack("<I", 0x80000000) + payload[12:]
    node(ted, 3).body = RawBody(payload)
    expected = bytearray(payload)
    for offset in range(4, len(payload), 8):
        for axis, delta in enumerate((dx, dy)):
            if delta:
                start = offset + axis * 4
                value = struct.unpack("<f", payload[start:start + 4])[0]
                expected[start:start + 4] = struct.pack("<f", value + delta * S)
    shift_map(ted, dx, dy)
    assert node(ted, 3).body.payload == bytes(expected)


@pytest.mark.parametrize("payload", [b"", b"x", struct.pack("<I", 1),
                                      struct.pack("<I", 0) + bytes(8),
                                      struct.pack("<I", 2) + bytes(8),
                                      struct.pack("<I", 1) + bytes(9)])
def test_malformed_root_three_refuses_before_mutation(payload):
    assert_refusal(parse(map_bytes() + consistent_teams() + chunk(3, payload)),
                   "root 3 length")


def test_root_three_requires_raw_body():
    ted = parse(map_bytes() + pairs_root())
    node(ted, 3).body = ChunkBody([])
    assert_refusal(ted, "root 3 must have a raw payload")


def test_root_three_encoding_overflow_refuses_before_mutation():
    maximum = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
    ted = parse(map_bytes() + consistent_teams()
                + chunk(3, struct.pack("<I2f", 1, maximum, 0)))
    for m in node(ted, 0).body.minis:
        m.payload = struct.pack("<f", maximum)
    assert_refusal(ted, "exceeds f32 range", dx=N, dy=0)


@pytest.mark.parametrize("optional", [(), (2,), (3,), (2, 3)])
def test_supported_root_sets_in_any_order_and_inverse(optional):
    ted = parse(map_bytes() + (consistent_teams() if 2 in optional else b"")
                + (pairs_root() if 3 in optional else b""))
    for roots in itertools.permutations(ted.roots):
        ted.roots[:] = roots
        raw = ted.to_bytes()
        shift_map(ted, 2, -1)
        assert [r.type_id for r in ted.roots] == [r.type_id for r in roots]
        shift_map(ted, -2, 1)
        assert ted.to_bytes() == raw


@pytest.mark.parametrize("ident", [2, 3])
def test_duplicate_optional_roots_refused(ident):
    extra = consistent_teams() if ident == 2 else pairs_root()
    assert_refusal(parse(map_bytes() + extra + extra), "root chunks")


def test_empty_noncontainer_cells_leaf_is_accepted():
    ted = parse(map_bytes())
    zones = parse_zones(node(ted, 1, 0x10B).body.payload)
    last = zones.zones[-1]
    cells = next(c for c in last.children if c.chunk_id == 7)
    cells.container_flag, cells.children, cells.minis, cells.payload = False, [], None, b""
    node(ted, 1, 0x10B).body = RawBody(zones.to_bytes())
    before = node(ted, 1, 0x10B).body.payload
    shift_map(ted, 1, 0)
    assert parse_zones(node(ted, 1, 0x10B).body.payload).zones[-1].cells == []
    assert len(node(ted, 1, 0x10B).body.payload) == len(before)


@pytest.mark.parametrize("ident", [6, 9])
def test_decals_and_tracks_are_left_untouched(ident):
    ted = parse(map_bytes())
    node(ted, 1, 0x101, ident).body = RawBody(b"opaque payload")
    shift_map(ted, 1, -1)
    assert node(ted, 1, 0x101, ident).body.payload == b"opaque payload"


def overlay_map():
    ted = parse(map_bytes())
    tracks = b"".join(
        chunk(0x100,
              chunk(0x101, mini(6, struct.pack("<I", 2)) + mini(99, b"count"))
              + chunk(0x102, mini(7, struct.pack("<3f", x, y, 3.75))
                      + mini(99, b"point")
                      + mini(7, struct.pack("<3f", -x, -y, -7)))
              + chunk(0x103, b"river.tga\0tail")
              + chunk(0x104, mini(8, struct.pack("<f", 2.5))
                      + mini(8, struct.pack("<f", 4)))
              + chunk(0x105, mini(99, b"properties")), container_bit=True)
        for x, y in ((1.25, -2.5), (100, 200)))
    decals = b"".join(
        chunk(0x10, mini(99, b"unknown") + mini(3, struct.pack("<3f", x, y, z))
              + mini(4, struct.pack("<f", 0.25)) + mini(5, struct.pack("<2f", 10, 20)))
        for x, y, z in ((1.25, -2.5, 3.75), (100, 200, -7)))
    # Include opaque records and writer-canonical outer flags for inverse tests.
    tracks += chunk(0x777, b"opaque track")
    decals += chunk(0x777, b"opaque decal", container_bit=True)
    ted_tracks.write_tracks(ted, ted_tracks.parse_tracks(tracks))
    ted_decals.write_decals(ted, ted_decals.parse_decals(decals))
    return parse(ted.to_bytes())


def test_default_preserves_nonempty_overlays_exactly():
    ted = overlay_map()
    before = [(node(ted, 1, 0x101, ident).body.payload,
               node(ted, 1, 0x101, ident).raw_size_word) for ident in (9, 6)]
    shift_map(ted, 2, -1)
    assert [(node(ted, 1, 0x101, ident).body.payload,
             node(ted, 1, 0x101, ident).raw_size_word) for ident in (9, 6)] == before


@pytest.mark.parametrize("ident,flag", [(9, "with_tracks"), (6, "with_decals")])
@pytest.mark.parametrize("dx,dy", [(2, -1), (2, 0), (0, -1)])
def test_overlay_translation_preserves_every_other_byte(ident, flag, dx, dy):
    ted = overlay_map()
    target = node(ted, 1, 0x101, ident)
    records = (ted_tracks.parse_tracks(target.body.payload) if ident == 9
               else ted_decals.parse_decals(target.body.payload))
    positions = ([m for track in records.tracks for leaf in track.chunks
                  if leaf.chunk_id == 0x102 for m in leaf.minis if m.mini_id == 7]
                 if ident == 9 else [m for decal in records.decals for m in decal.minis
                                    if m.mini_id == 3])
    # Noncanonical f32 bits must survive both z and an unshifted axis.
    for position in positions:
        position.payload = position.payload[:8] + struct.pack("<I", 0x7F800001)
        if dx == 0:
            position.payload = struct.pack("<I", 0x7F800001) + position.payload[4:]
        if dy == 0:
            position.payload = position.payload[:4] + struct.pack("<I", 0x80000000) + position.payload[8:]
    target.body = RawBody(records.to_bytes())
    other = node(ted, 1, 0x101, 6 if ident == 9 else 9).body.payload
    for position in positions:
        old = position.payload
        position.payload = b"".join(
            struct.pack("<f", struct.unpack("<f", old[axis * 4:axis * 4 + 4])[0] + delta * S)
            if delta else old[axis * 4:axis * 4 + 4]
            for axis, delta in enumerate((dx, dy))) + old[8:]
    expected = records.to_bytes()
    # Exercise the writer's flag convention even with a noncanonical input flag.
    target.raw_size_word = len(target.body.payload)
    shift_map(ted, dx, dy, **{flag: True})
    assert target.body.payload == expected
    assert target.raw_size_word == len(expected) | 0x80000000
    assert node(ted, 1, 0x101, 6 if ident == 9 else 9).body.payload == other


def test_both_overlays_shift_and_inverse_restore_bytes():
    ted = overlay_map()
    before = ted.to_bytes()
    shift_map(ted, 2, -1, with_tracks=True, with_decals=True)
    shift_map(ted, -2, 1, with_tracks=True, with_decals=True)
    assert ted.to_bytes() == before


@pytest.mark.parametrize("ident,flag,payload", [
    (9, "with_tracks", b"x"),
    (9, "with_tracks", chunk(0x100, chunk(0x102, mini(7, bytes(8))), container_bit=True)),
    (9, "with_tracks", chunk(0x100, chunk(0x102, b"", container_bit=True), container_bit=True)),
    (6, "with_decals", b"x"),
    (6, "with_decals", chunk(0x10, mini(3, bytes(8)))),
    (6, "with_decals", chunk(0x10, mini(99, b"missing"))),
    (6, "with_decals", chunk(0x10, mini(3, bytes(12)) * 2)),
])
def test_malformed_overlay_is_opt_in_and_atomic(ident, flag, payload):
    ted = overlay_map()
    node(ted, 1, 0x101, ident).body = RawBody(payload)
    ted = parse(ted.to_bytes())
    assert_refusal(ted, f"c:1/c:0x101/c:{ident}", with_tracks=True, with_decals=True)
    shift_map(ted, 1, -1, **{flag: False})
    assert node(ted, 1, 0x101, ident).body.payload == payload


@pytest.mark.parametrize("flag", ["with_tracks", "with_decals"])
@pytest.mark.parametrize("value", [0, 1, None, "true", [], 1.0])
@pytest.mark.parametrize("dx,dy", [(1, -1), (0, 0)])
def test_overlay_flags_require_real_bools(flag, value, dx, dy):
    assert_refusal(parse(map_bytes()), "must be bools", dx, dy, **{flag: value})


def test_empty_overlays_are_noops():
    ted = parse(map_bytes())
    overlays = [node(ted, 1, 0x101, ident) for ident in (6, 9)]
    for target in overlays:
        target.raw_size_word = 0x80000000
    before = [(target.body, target.raw_size_word) for target in overlays]
    shift_map(ted, 1, -1, with_tracks=True, with_decals=True)
    assert [(target.body, target.raw_size_word) for target in overlays] == before


def test_unknown_only_decal_payload_keeps_writer_size_convention():
    ted = parse(map_bytes())
    target = node(ted, 1, 0x101, 6)
    target.body = RawBody(chunk(0x777, b"unknown"))
    target.raw_size_word = 0x80000000 | len(target.body.payload)
    before = target.body.payload
    shift_map(ted, 1, -1, with_decals=True)
    assert target.body.payload == before
    assert target.raw_size_word == len(before)
