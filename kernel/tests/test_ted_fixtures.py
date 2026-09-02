"""Smoke tests for the hand-built .ted byte builders."""
import struct

from eaw_formats import ted_objects
from eaw_formats.ted_format import parse
from ted_fixtures import (
    chunk, chunk_with_word, direct_root_map, height_grid, kind_header,
    land_map, mini, modern_object_record, object_record, raw_root_c3,
    space_bounds, space_camera, space_header, space_map, team_entry, wrapped_map,
)


def test_chunk_layout():
    b = chunk(0x101, b"\xAA\xBB", container_bit=True)
    type_id, word = struct.unpack_from("<II", b, 0)
    assert type_id == 0x101
    assert word == 0x80000002          # bit 31 set, length 2
    assert b[8:] == b"\xAA\xBB"


def test_chunk_with_word_is_verbatim():
    b = chunk_with_word(0x13, 0x80000001, b"\xAA")
    assert struct.unpack_from("<II", b, 0)[1] == 0x80000001


def test_mini_layout():
    m = mini(12, b"GRASS.TGA\x00")
    assert m[0] == 12 and m[1] == 10 and m[2:] == b"GRASS.TGA\x00"


def test_maps_share_terrain_bytes():
    w, d = wrapped_map(), direct_root_map()
    # the wrapped map is exactly the direct-root map re-wrapped in an 0x01 chunk
    assert w[16:] == d[8:]


def test_modern_object_record_parses_in_land_map():
    data = land_map(modern_object_record(
        7, 0xC0FFEE, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)))
    ted = parse(data)
    assert ted.degradations == []
    assert ted.tail == b""
    roster = ted_objects.objects_roster(ted)
    assert [obj.objectid for obj in roster] == [7]
    assert roster[0].type_crc == 0xC0FFEE
    assert roster[0].position == (1.0, 2.0, 3.0)
    assert roster[0].rotation == (0.0, 0.0, 90.0)


def test_modern_object_record_carries_modern_minis_and_8_byte_slots():
    data = land_map(modern_object_record(1, 2, (0, 0, 0), (0, 0, 0)))
    ted = parse(data)
    transform = ted.find_all(
        (("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C),
         ("c", 0x459), ("c", 0x4B0)))
    assert len(transform) == 1
    minis = {m.mini_id: m.payload for m in transform[0].body.minis}
    assert minis[0x06] == b"\x00" * 8
    for mini_id in (0x36, 0x37, 0x3B):
        assert mini_id in minis
    assert minis[0x15] == minis[0x04]
    assert minis[0x12] == minis[0x05]
    slots = ted.find_all(
        (("c", 0x01), ("c", 0x102), ("c", 0x01), ("c", 0x44C), ("c", 0x454)))
    slot_minis = {m.mini_id: m.payload for m in slots[0].body.minis}
    assert slot_minis[0x00] == b"\x00" * 8
    assert slot_minis[0x01] == b"\x00" * 8


def test_land_map_header_and_height_grid_shape():
    data = land_map(
        modern_object_record(1, 1, (0, 0, 0), (0, 0, 0)),
        kind=2,
        grid=height_grid(3, 2, [0, 512, 1024, 0, 512, 1024]))
    ted = parse(data)
    headers = ted.find_all((("c", 0x00),))
    assert len(headers) == 1
    kind_minis = [m for m in headers[0].body.minis if m.mini_id == 0x01]
    assert len(kind_minis) == 1
    assert kind_minis[0].payload == (2).to_bytes(4, "little")
    cells = ted.find_all((("c", 0x01), ("c", 0x101), ("c", 0x05)))
    assert len(cells) == 1
    assert len(cells[0].body.payload) == 3 * 2 * 4
    assert kind_header(1) == kind_header()


def test_space_map_layout_and_raw_leaves_round_trip():
    record = object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # legacy
    data = space_map(record, root_c3=raw_root_c3(b"\x11" * 20))
    ted = parse(data)
    assert ted.degradations == []
    assert ted.tail == b""
    assert [r.type_id for r in ted.roots] == [0x00, 0x03, 0x01]
    header = ted.roots[0]
    minis = {m.mini_id: m.payload for m in header.body.minis}
    assert minis[0x01] == (2).to_bytes(4, "little")
    assert struct.unpack("<f", minis[0x10])[0] == 10000.0
    assert struct.unpack("<f", minis[0x11])[0] == 10000.0
    assert ted.roots[1].body.payload == b"\x11" * 20
    bounds = ted.find_all((("c", 0x01), ("c", 0x103)))
    assert len(bounds) == 1
    outer = {m.mini_id: struct.unpack("<fff", m.payload)
             for m in bounds[0].body.minis}
    assert outer[0x04] == (-5000.0, -5000.0, -5000.0)
    assert outer[0x05] == (5000.0, 5000.0, 5000.0)
    assert outer[0x07] == (-4600.0, -4600.0, 0.0)
    assert outer[0x08] == (4600.0, 4600.0, 0.0)
    camera = ted.find_all((("c", 0x01), ("c", 0x105)))
    assert len(camera) == 1 and len(camera[0].body.payload) == 270
    assert ted.find_all((("c", 0x01), ("c", 0x101))) == []
    assert len(ted_objects.objects_roster(ted)) == 1
    assert ted.to_bytes(use_cache=False) == data


def test_space_map_variants():
    record = object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # legacy
    no_dims = parse(space_map(record, dims=None, bounds=b""))
    header_ids = [m.mini_id for m in no_dims.roots[0].body.minis]
    assert header_ids == [0x01]
    assert no_dims.find_all((("c", 0x01), ("c", 0x103))) == []
    partial = parse(space_map(record, dims=(10000.0, None), bounds=b""))
    assert [m.mini_id for m in partial.roots[0].body.minis] == [0x01, 0x10]
    fallback = parse(space_map(
        record, dims=None, bounds=space_bounds(outer=(4000.0, 3000.0))))
    assert [m.mini_id for m in fallback.roots[0].body.minis] == [0x01]
    assert len(fallback.find_all((("c", 0x01), ("c", 0x103)))) == 1
    with_team = parse(space_map(record, team_entries=(team_entry(1),)))
    assert [r.type_id for r in with_team.roots] == [0x00, 0x02, 0x01]
    both = parse(space_map(record, team_entries=(team_entry(1),),
                           root_c3=raw_root_c3()))
    assert [r.type_id for r in both.roots] == [0x00, 0x03, 0x02, 0x01]
    assert space_header() == space_header(kind=2, dims=(10000.0, 10000.0))
    assert len(space_camera()) == 8 + 270
