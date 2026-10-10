"""Hand-built terrain tracks; no shipped maps or editor captures required."""
import math
import struct

import pytest

from eaw_formats.ted_format import RawBody, parse
from eaw_formats.ted_tracks import parse_tracks, read_tracks, write_tracks
from ted_fixtures import chunk, mini


PATH = (("c", 1), ("c", 0x101), ("c", 9))
POINTS = [(100.0, 200.0, 0.0), (120.0, 240.0, 3.5), (-50.0, 300.0, -2.0)]


def track_bytes(*, widths=(66.0, 44.0, 78.0), texture=b"W_River_07.tga\0",
                extras=False):
    properties = [
        (0x00, "f", 10.0), (0x01, "I", 5), (0x02, "I", 50),
        (0x03, "f", -0.6111), (0x04, "I", 0), (0x05, "f", 1.0),
        (0x06, "I", 3), (0x0A, "I", 0), (0x0B, "I", 0),
        (0x0C, "I", 0), (0x0D, "f", 84.0), (0x0E, "B", 0),
        (0x0F, "B", 0), (0x10, "I", 2),
    ]
    props = b"".join(mini(i, struct.pack("<" + fmt, value))
                     for i, fmt, value in properties)
    points = b"".join(mini(7, struct.pack("<3f", *p)) for p in POINTS)
    width_body = b"".join(mini(8, struct.pack("<f", w)) for w in widths)
    other = b"".join(mini(9, struct.pack("<f", v)) for v in (0.0, 1.0, 0.0))
    if extras:
        props += mini(0xf0, b"\xffraw") + mini(0xf0, b"")
        points = mini(0x91, b"point extra") + points
        width_body = (mini(0x92, b"width extra") + width_body[:6]
                      + mini(0x93, b"") + width_body[6:])
        other += mini(0x94, struct.pack("<I", 0x7f800001))
    body = (chunk(0x101, props) + chunk(0x103, texture)
            + chunk(0x102, points) + chunk(0x104, width_body)
            + chunk(0x105, other))
    if extras:
        body += chunk(0xabc, b"opaque\xff")
        body += chunk(0xdef, chunk(0x101, b"not minis"), container_bit=True)
    return chunk(0x100, body, container_bit=True)


def map_bytes(payload, *, flag=None):
    return chunk(1, chunk(0x101, chunk(9, payload, container_bit=(
        bool(payload) if flag is None else flag))), container_bit=True)


def width_offsets(raw):
    """Locate width payloads independently in the hand-built track grammar."""
    offsets = []
    pos = 8
    while pos < len(raw):
        ident, word = struct.unpack_from("<II", raw, pos)
        end = pos + 8 + (word & 0x7fffffff)
        if ident == 0x104:
            mpos = pos + 8
            while mpos < end:
                mid, size = raw[mpos:mpos + 2]
                if mid == 8:
                    assert size == 4
                    offsets.append(mpos + 2)
                mpos += 2 + size
        pos = end
    return offsets


def assert_width_patch(before, after, replacements):
    expected = bytearray(before)
    for offset, value in replacements:
        expected[offset:offset + 4] = struct.pack("<f", value)
    assert after == bytes(expected)


def test_two_track_round_trip_and_fields():
    first = track_bytes()
    second = track_bytes(widths=(12.5, 7.0, -9.0), texture=b"Road_01.tga\0")
    decoded = parse_tracks(first + second)
    assert decoded.to_bytes() == first + second
    assert len(decoded.tracks) == 2
    river, road = decoded.tracks
    assert river.texture == "W_River_07.tga"
    assert river.points == POINTS
    assert river.widths == [66.0, 44.0, 78.0]
    assert river.point_count == 3
    assert road.texture == "Road_01.tga"
    assert road.widths == [12.5, 7.0, -9.0]
    assert [c.chunk_id for c in river.chunks] == [0x101, 0x103, 0x102, 0x104, 0x105]
    assert river.chunks[0].minis[3].payload == struct.pack("<f", -0.6111)
    assert river.chunks[1].payload == b"W_River_07.tga\0"
    assert [m.payload for m in river.chunks[4].minis] == [
        struct.pack("<f", v) for v in (0.0, 1.0, 0.0)]


def test_unknown_chunks_minis_order_flags_and_float_bits():
    before = chunk(0x777, chunk(0x104, b"not minis"), container_bit=True)
    raw_track = track_bytes(extras=True, texture=b"odd\xff.tga\0tail")
    raw_track = raw_track.replace(struct.pack("<f", 84.0),
                                  struct.pack("<I", 0x7f800001))
    after = chunk(0x100, b"opaque leaf") + chunk(0x888, b"\xff")
    raw = before + raw_track + after
    decoded = parse_tracks(raw)
    assert len(decoded.tracks) == 1
    assert decoded.tracks[0].texture == "odd\udcff.tga"
    assert decoded.to_bytes() == raw
    assert decoded.chunks[0].container_flag
    assert not decoded.chunks[2].container_flag
    assert decoded.tracks[0].chunks[-1].children[0].payload == b"not minis"


def test_set_point_width_patches_one_four_byte_payload():
    raw = track_bytes(extras=True)
    decoded = parse_tracks(raw)
    track = decoded.tracks[0]
    track.set_point_width(1, -2.75)
    assert track.widths == [66.0, -2.75, 78.0]
    assert_width_patch(raw, decoded.to_bytes(), [(width_offsets(raw)[1], -2.75)])


def test_set_track_width_patches_only_width_payloads():
    raw = track_bytes(extras=True)
    decoded = parse_tracks(raw)
    track = decoded.tracks[0]
    track.set_track_width(1, 54.0)
    assert track.widths == [76.0, 54.0, 88.0]
    assert_width_patch(raw, decoded.to_bytes(), zip(width_offsets(raw), (76, 54, 88)))


def test_track_width_uses_f32_delta_and_addition():
    # f32(16777216 - (-1)) rounds to 16777216 before each addition.
    raw = track_bytes(widths=(1.0, -1.0, 3.0))
    decoded = parse_tracks(raw)
    decoded.tracks[0].set_track_width(1, 16777216.0)
    assert decoded.tracks[0].widths == [16777216.0, 16777215.0, 16777220.0]
    assert_width_patch(raw, decoded.to_bytes(), zip(
        width_offsets(raw), (16777216.0, 16777215.0, 16777220.0)))


@pytest.mark.parametrize("method", ["set_point_width", "set_track_width"])
@pytest.mark.parametrize("index", [-1, 3, 100, 1.5, "1"])
def test_bad_index_refused_without_mutation(method, index):
    raw = track_bytes()
    decoded = parse_tracks(raw)
    with pytest.raises(IndexError):
        getattr(decoded.tracks[0], method)(index, 1.0)
    assert decoded.to_bytes() == raw


@pytest.mark.parametrize("method", ["set_point_width", "set_track_width"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 1e100, None])
def test_nonfinite_or_unrepresentable_width_refused(method, value):
    raw = track_bytes()
    decoded = parse_tracks(raw)
    with pytest.raises(ValueError):
        getattr(decoded.tracks[0], method)(0, value)
    assert decoded.to_bytes() == raw


@pytest.mark.parametrize("method", ["set_point_width", "set_track_width"])
@pytest.mark.parametrize("widths", [(1.0, 2.0), (1.0, 2.0, 3.0, 4.0)])
def test_count_mismatch_refused_without_mutation(method, widths):
    raw = track_bytes(widths=widths)
    decoded = parse_tracks(raw)
    with pytest.raises(ValueError):
        getattr(decoded.tracks[0], method)(0, 10.0)
    assert decoded.to_bytes() == raw


def test_missing_point_count_and_unfamiliar_field_lengths_remain_raw():
    raw = chunk(0x100, chunk(0x101, mini(6, b"short"))
                + chunk(0x102, mini(7, b"short"))
                + chunk(0x104, mini(8, b"short")), container_bit=True)
    decoded = parse_tracks(raw)
    track = decoded.tracks[0]
    assert track.point_count is None
    assert track.texture == ""
    assert track.points == track.widths == []
    assert decoded.to_bytes() == raw
    with pytest.raises(ValueError):
        track.set_track_width(0, 10.0)
    assert decoded.to_bytes() == raw


def test_read_write_updates_file_sizes_cache_and_reparses():
    original = map_bytes(b"")
    ted = parse(original)
    node = ted.find_all(PATH)[0]
    assert isinstance(node.body, RawBody)
    tracks = parse_tracks(track_bytes())
    tracks.tracks[0].set_track_width(1, 54.0)
    write_tracks(ted, tracks)
    expected = map_bytes(tracks.to_bytes())
    assert node.raw_size_word == len(tracks.to_bytes()) | 0x80000000
    assert ted._source is None
    assert ted.to_bytes() == ted.to_bytes(use_cache=True) == expected
    reparsed = parse(expected)
    assert read_tracks(reparsed).tracks[0].widths == [76, 54, 88]
    readback = read_tracks(reparsed)
    readback.tracks[0].set_point_width(2, 90.0)
    write_tracks(reparsed, readback)
    assert read_tracks(parse(reparsed.to_bytes())).tracks[0].widths == [76, 54, 90]
    # Growing an unknown raw leaf changes child and ancestor sizes as well.
    readback.tracks[0].chunks[1].payload += b"extra"
    write_tracks(reparsed, readback)
    assert reparsed.to_bytes() == map_bytes(readback.to_bytes())
    assert read_tracks(parse(reparsed.to_bytes())).to_bytes() == readback.to_bytes()
    write_tracks(ted, parse_tracks(b""))
    assert node.raw_size_word == 0
    assert ted.to_bytes() == original


def test_empty_payload_and_c9_round_trip():
    assert parse_tracks(b"").tracks == []
    assert parse_tracks(b"").to_bytes() == b""
    raw = map_bytes(b"")
    ted = parse(raw)
    assert read_tracks(ted).tracks == []
    write_tracks(ted, read_tracks(ted))
    assert ted.find_all(PATH)[0].raw_size_word == 0
    assert ted.to_bytes() == raw


def test_unknown_only_payload_write_sets_container_flag():
    ted = parse(map_bytes(b""))
    raw = chunk(0xabc, b"unknown")
    write_tracks(ted, parse_tracks(raw))
    assert ted.to_bytes() == map_bytes(raw)
    assert read_tracks(parse(ted.to_bytes())).to_bytes() == raw


@pytest.mark.parametrize("leaves", [b"", chunk(9, b"") * 2])
def test_missing_or_duplicate_c9_refused(leaves):
    raw = chunk(1, chunk(0x101, leaves))
    ted = parse(raw)
    with pytest.raises(ValueError):
        read_tracks(ted)
    with pytest.raises(ValueError):
        write_tracks(ted, parse_tracks(track_bytes()))
    assert ted.to_bytes() == raw


@pytest.mark.parametrize("raw", [
    b"\x00", track_bytes()[:-1],
    struct.pack("<II", 0x777, 20) + b"short",
    chunk(0x100, b"\x00", container_bit=True),
    chunk(0x777, struct.pack("<II", 3, 20), container_bit=True),
    chunk(0x100, chunk(0x101, b"\x06"), container_bit=True),
    chunk(0x100, chunk(0x102, b"\x07\x0cshort"), container_bit=True),
    chunk(0x100, chunk(0x104, b"\x08\x04x"), container_bit=True),
    chunk(0x100, chunk(0x105, b"\x09\x04"), container_bit=True),
])
def test_malformed_chunk_or_mini_framing(raw):
    with pytest.raises(ValueError):
        parse_tracks(raw)
