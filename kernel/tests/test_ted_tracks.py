"""Hand-built terrain tracks; no shipped maps or editor captures required."""
import math
import struct
from dataclasses import FrozenInstanceError

import pytest

from eaw_formats.ted_format import RawBody, parse
from eaw_formats.ted_tracks import TrackProperties, parse_tracks, read_tracks, write_tracks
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


# Independent wire locations/formats, also used for whole-track byte comparisons.
PROPERTY_SLOTS = {
    "segment_width": (0x101, 2, 0, "I"),
    "u_scroll": (0x101, 3, 0, "f"), "v_scroll": (0x101, 4, 0, "f"),
    "opacity": (0x101, 5, 0, "f"), "start_opacity": (0x101, 10, 0, "f"),
    "end_opacity": (0x101, 11, 0, "f"), "z_adjust": (0x101, 12, 0, "f"),
    "u_stretch": (0x101, 13, 0, "f"), "clamp_u": (0x101, 14, 0, "B"),
    "clamp_v": (0x101, 15, 0, "B"), "track_type": (0x101, 16, 0, "I"),
    "edge1_opacity": (0x105, 9, 0, "f"),
    "edge2_opacity": (0x105, 9, 2, "f"),
}


def property_offset(raw, leaf_id, mini_id, occurrence):
    pos = 8
    while pos < len(raw):
        ident, word = struct.unpack_from("<II", raw, pos)
        end = pos + 8 + (word & 0x7fffffff)
        if ident == leaf_id:
            mpos = pos + 8
            while mpos < end:
                mid, size = raw[mpos:mpos + 2]
                if mid == mini_id:
                    if occurrence == 0:
                        return mpos + 2
                    occurrence -= 1
                mpos += 2 + size
        pos = end
    raise AssertionError("missing synthetic property")


def test_properties_decode_and_are_frozen():
    raw = bytearray(track_bytes(extras=True))
    # Distinct, exactly representable values exercise every float and bool field.
    changes = [(0x101, 3, 0, -0.5), (0x101, 4, 0, 0.25),
               (0x101, 5, 0, 0.75), (0x101, 10, 0, 0.125),
               (0x101, 11, 0, 0.875), (0x101, 12, 0, 123.5),
               (0x105, 9, 0, 0.25), (0x105, 9, 1, 0.5),
               (0x105, 9, 2, 0.75)]
    for leaf, ident, index, value in changes:
        offset = property_offset(raw, leaf, ident, index)
        raw[offset:offset + 4] = struct.pack("<f", value)
    raw[property_offset(raw, 0x101, 14, 0)] = 1
    tracks = parse_tracks(bytes(raw))
    props = tracks.tracks[0].properties
    assert props == TrackProperties(
        spacing=10.0, display_flags=5, segment_width=50,
        u_scroll=-0.5, v_scroll=0.25, opacity=0.75, point_count=3,
        start_opacity=0.125, end_opacity=0.875, z_adjust=123.5,
        u_stretch=84.0, clamp_u=True, clamp_v=False, track_type=2,
        edge1_opacity=0.25, edge_middle=0.5, edge2_opacity=0.75)
    assert props.clamp_u is True and props.clamp_v is False
    with pytest.raises(FrozenInstanceError):
        props.spacing = 20
    assert tracks.to_bytes() == bytes(raw)


VALID_PROPERTY_VALUES = [
    ("segment_width", value, value) for value in (1, 37, 100)
] + [
    (name, value, value)
    for name in ("u_scroll", "v_scroll") for value in (-1, 0.375, 1)
] + [
    (name, value, value)
    for name in ("opacity", "start_opacity", "end_opacity",
                 "edge1_opacity", "edge2_opacity") for value in (0, 0.375, 1)
] + [
    (name, value, value)
    for name in ("z_adjust", "u_stretch") for value in (0, 12.5, 1000)
] + [
    (name, value, int(value))
    for name in ("clamp_u", "clamp_v") for value in (False, True, 0, 1)
] + [
    ("track_type", value, expected)
    for value, expected in ((0, 0), (1, 1), (2, 2), ("shoreline", 0),
                            ("ROAD", 1), ("RiVeR", 2))
] + [
    # UI bounds apply after f32 rounding, so these round back onto a boundary.
    ("u_scroll", -1 - 1e-8, -1), ("opacity", 1 + 1e-8, 1),
    ("u_stretch", 1000 + 1e-6, 1000), ("v_scroll", 0.1, 0.1),
]


@pytest.mark.parametrize("name,value,expected_value", VALID_PROPERTY_VALUES)
def test_property_edits_round_trip_and_only_patch_target(name, value, expected_value):
    raw = track_bytes(extras=True)
    ted = parse(map_bytes(raw))
    tracks = read_tracks(ted)
    tracks.tracks[0].set_property(name, value)
    leaf, ident, occurrence, fmt = PROPERTY_SLOTS[name]
    offset = property_offset(raw, leaf, ident, occurrence)
    payload = struct.pack("<" + fmt, expected_value)
    expected = bytearray(raw)
    expected[offset:offset + len(payload)] = payload
    assert tracks.to_bytes() == bytes(expected)
    # Edits are local until the existing write helper commits them.
    assert ted.to_bytes() == map_bytes(raw)
    write_tracks(ted, tracks)
    assert ted.to_bytes() == map_bytes(bytes(expected))
    readback = read_tracks(parse(ted.to_bytes()))
    assert readback.to_bytes() == bytes(expected)
    actual = getattr(readback.tracks[0].properties, name)
    assert actual == struct.unpack("<" + fmt, payload)[0]
    if name in ("clamp_u", "clamp_v"):
        assert isinstance(actual, bool)


INVALID_PROPERTY_VALUES = [
    (name, value)
    for name in ("u_scroll", "v_scroll", "opacity", "start_opacity",
                 "end_opacity", "edge1_opacity", "edge2_opacity", "z_adjust", "u_stretch")
    for value in (math.nan, math.inf, -math.inf, True, False, "0.5", None,
                  complex(0.5), -2, 1001, 10**400)
] + [
    (name, value)
    for name in ("opacity", "start_opacity", "end_opacity", "edge1_opacity", "edge2_opacity")
    for value in (-0.01, 1.01)
] + [
    (name, value)
    for name in ("u_scroll", "v_scroll") for value in (-1.01, 1.01)
] + [
    (name, value) for name in ("z_adjust", "u_stretch") for value in (-0.01, 1000.01)
] + [
    ("segment_width", value) for value in (0, 101, True, False, 1.0, "1", None)
] + [
    ("track_type", value) for value in (-1, 3, True, False, 1.0, "1", "unknown", None)
] + [
    (name, value) for name in ("clamp_u", "clamp_v")
    for value in (-1, 2, 0.0, 1.0, "true", None)
] + [
    (name, 1) for name in ("unknown", "spacing", "display_flags", "point_count", "edge_middle", None)
]


@pytest.mark.parametrize("name,value", INVALID_PROPERTY_VALUES)
def test_invalid_property_edits_do_not_mutate(name, value):
    raw = track_bytes(extras=True)
    tracks = parse_tracks(raw)
    with pytest.raises(ValueError):
        tracks.tracks[0].set_property(name, value)
    assert tracks.to_bytes() == raw


@pytest.mark.parametrize("ident", [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16])
@pytest.mark.parametrize("damage", ["missing", "duplicate", "size"])
def test_invalid_required_property_minis_refused(ident, damage):
    tracks = parse_tracks(track_bytes())
    track = tracks.tracks[0]
    minis = track.chunks[0].minis
    target = next(m for m in minis if m.mini_id == ident)
    if damage == "missing":
        minis.remove(target)
    elif damage == "duplicate":
        minis.append(target)
    else:
        target.payload = b"\x00\x00"
    _assert_property_shape_rejected(tracks)


def _assert_property_shape_rejected(tracks):
    # Reparse synthetic malformed shapes to ensure the wire representation is tested.
    raw = tracks.to_bytes()
    tracks = parse_tracks(raw)
    track = tracks.tracks[0]
    with pytest.raises(ValueError):
        _ = track.properties
    # Even an edit to the other leaf must validate the entire required shape.
    for name in PROPERTY_SLOTS:
        with pytest.raises(ValueError):
            track.set_property(name, 1)
        assert tracks.to_bytes() == raw


@pytest.mark.parametrize("ident", [0x101, 0x105])
@pytest.mark.parametrize("damage", ["missing", "duplicate", "container"])
def test_invalid_property_leaves_refused(ident, damage):
    tracks = parse_tracks(track_bytes())
    children = tracks.tracks[0].chunks
    target = next(c for c in children if c.chunk_id == ident)
    if damage == "missing":
        children.remove(target)
    elif damage == "duplicate":
        children.append(target)
    else:
        target.container_flag = True
        target.children = []
    _assert_property_shape_rejected(tracks)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "size"])
def test_invalid_edge_minis_refused(damage):
    tracks = parse_tracks(track_bytes())
    minis = tracks.tracks[0].chunks[4].minis
    if damage == "missing":
        minis.pop()
    elif damage == "duplicate":
        minis.append(minis[0])
    else:
        minis[1].payload = b"\x00\x00"
    _assert_property_shape_rejected(tracks)
