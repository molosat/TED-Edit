"""Synthetic new-track and texture edits; no map or game captures."""
import math
import struct

import pytest

from eaw_formats import ted_edit as edit
from eaw_formats.ted_format import parse
from eaw_formats.ted_tracks import (
    DEFAULT_TRACK_TEXTURE, TrackProperties, new_track_record, parse_tracks, read_tracks,
)
from ted_fixtures import chunk, mini
from test_ted_tracks import POINTS, map_bytes, track_bytes


@pytest.mark.parametrize("count,size", [(3, 224), (4, 244), (5, 264)])
def test_new_record_sizes_fields_and_points(count, size):
    points = POINTS + [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]
    raw = new_track_record(points[:count])
    assert len(raw) == size
    decoded = parse_tracks(raw)
    assert decoded.to_bytes() == raw
    track = decoded.tracks[0]
    assert track.texture == DEFAULT_TRACK_TEXTURE == "W_Generic_White.tga"
    assert track.points == points[:count]
    assert track.widths == [20.0] * count
    assert track.properties == TrackProperties(
        spacing=10.0, display_flags=7, segment_width=50,
        u_scroll=0.0, v_scroll=0.0, opacity=1.0, point_count=count,
        start_opacity=0.0, end_opacity=0.0, z_adjust=0.0, u_stretch=0.0,
        clamp_u=False, clamp_v=False, track_type=1,
        edge1_opacity=1.0, edge_middle=1.0, edge2_opacity=1.0)
    assert [c.chunk_id for c in track.chunks] == [0x101, 0x103, 0x102, 0x104, 0x105]
    assert track.chunk.container_flag
    assert all(not c.container_flag for c in track.chunks)
    assert [(m.mini_id, m.payload) for m in track.chunks[-1].minis] == [
        (9, struct.pack("<f", 1.0))] * 3


def test_new_record_matches_independent_field_list():
    fields = [
        (0, "f", 10.0), (1, "I", 7), (2, "I", 50),
        (3, "f", 0.0), (4, "f", 0.0), (5, "f", 1.0), (6, "I", 3),
        (10, "f", 0.0), (11, "f", 0.0), (12, "f", 0.0), (13, "f", 0.0),
        (14, "B", 0), (15, "B", 0), (16, "I", 1),
    ]
    body = (chunk(0x101, b"".join(mini(i, struct.pack("<" + f, v)) for i, f, v in fields))
            + chunk(0x103, b"W_Generic_White.tga\0")
            + chunk(0x102, b"".join(mini(7, struct.pack("<3f", *p)) for p in POINTS))
            + chunk(0x104, mini(8, struct.pack("<f", 20.0)) * 3)
            + chunk(0x105, mini(9, struct.pack("<f", 1.0)) * 3))
    assert new_track_record(POINTS) == chunk(0x100, body, container_bit=True)


@pytest.mark.parametrize("points", [POINTS[:2], [], [(math.nan, 0, 0)] * 3,
                                      [(math.inf, 0, 0)] * 3, [(1e100, 0, 0)] * 3,
                                      [(0, 0)] * 3])
def test_new_record_refuses_invalid_points(points):
    with pytest.raises(ValueError):
        new_track_record(points)


@pytest.mark.parametrize("name", ["", "dir/a.tga", "dir\\a.tga", "C:a.dds",
                                  "a\0.tga", "a.png", "caf\u00e9.tga", "a\n.tga",
                                  "a\x7f.tga", "a" * 252 + ".tga", "dir/a.bmp", "dir\\a.bmp",
                                  "C:a.bmp", "a\0.bmp", "caf\u00e9.bmp",
                                  "a\n.bmp", "a" * 252 + ".bmp", None])
def test_invalid_texture_refused_without_mutation(name):
    raw = track_bytes(extras=True)
    tracks = parse_tracks(raw)
    with pytest.raises(ValueError):
        tracks.tracks[0].set_texture(name)
    assert tracks.to_bytes() == raw
    with pytest.raises(ValueError):
        new_track_record(POINTS, texture=name)


@pytest.mark.parametrize("name", ["W_River_01.tga", "Road.DDS", "Road.bmp", "Road.BMP",
                                  "a" * 251 + ".TGA", "a" * 251 + ".BMP"])
def test_texture_replaces_only_leaf_payload(name):
    raw = track_bytes(extras=True)
    tracks = parse_tracks(raw)
    track = tracks.tracks[0]
    before = [c.to_bytes() for c in track.chunks]
    track.set_texture(name)
    expected = before[:]
    expected[1] = chunk(0x103, name.encode("ascii") + b"\0")
    assert [c.to_bytes() for c in track.chunks] == expected
    assert tracks.to_bytes() == chunk(0x100, b"".join(expected), container_bit=True)
    assert parse_tracks(tracks.to_bytes()).tracks[0].texture == name
    assert parse_tracks(new_track_record(POINTS, texture=name)).tracks[0].texture == name


@pytest.mark.parametrize("damage", ["missing", "duplicate", "container"])
def test_texture_requires_unique_leaf(damage):
    tracks = parse_tracks(track_bytes())
    leaves = tracks.tracks[0].chunks
    leaf = leaves[1]
    if damage == "missing":
        leaves.remove(leaf)
    elif damage == "duplicate":
        leaves.append(leaf)
    else:
        leaf.container_flag = True
    before = tracks.to_bytes()
    with pytest.raises(ValueError):
        tracks.tracks[0].set_texture("Road.dds")
    assert tracks.to_bytes() == before


def test_texture_operation_gate_blocks_when_false(monkeypatch):
    before = map_bytes(track_bytes())
    assert edit.TRACK_TEXTURE_WRITES_VERIFIED is True
    monkeypatch.setattr(edit, "TRACK_TEXTURE_WRITES_VERIFIED", False)
    with pytest.raises(edit.TRACK_TEXTURE_WRITES_VERIFIEDBlocked) as error:
        edit.apply_edits(before, [edit.SetTrackTexture(0, "W_River_01.tga")], "land")
    assert isinstance(error.value, edit.TRACK_WRITES_VERIFIEDBlocked)


@pytest.mark.parametrize("add_first", [False, True])
def test_texture_operation_composes_with_add_track(monkeypatch, add_first):
    monkeypatch.setattr(edit, "TRACK_TEXTURE_WRITES_VERIFIED", True)
    original = track_bytes(extras=True)
    second = track_bytes(texture=b"keep.dds\0")
    before = map_bytes(original + second)
    added = new_track_record(POINTS)
    ops = [edit.SetTrackTexture(0, "W_River_01.tga"), edit.AddTrack(added)]
    if add_first:
        ops.reverse()
    after, _ = edit.apply_edits(before, ops, "land")
    expected = parse_tracks(original)
    expected.tracks[0].set_texture("W_River_01.tga")
    assert after == map_bytes(expected.to_bytes() + second + added)
    assert [t.texture for t in read_tracks(parse(after)).tracks] == [
        "W_River_01.tga", "keep.dds", DEFAULT_TRACK_TEXTURE]


def test_texture_operation_alone_and_conflicts(monkeypatch):
    monkeypatch.setattr(edit, "TRACK_TEXTURE_WRITES_VERIFIED", True)
    before = map_bytes(new_track_record(POINTS))
    op = edit.SetTrackTexture(0, "W_River_01.tga")
    after, _ = edit.apply_edits(before, [op], "land")
    assert after == map_bytes(new_track_record(POINTS, texture=op.texture))
    with pytest.raises(edit.ConflictingOps):
        edit.apply_edits(before, [op, edit.SetTrackTexture(0, "Road.dds")], "land")
    after, _ = edit.apply_edits(before, [op, edit.SetTrackProperty(0, "opacity", 0.5)], "land")
    track = read_tracks(parse(after)).tracks[0]
    assert track.texture == op.texture and track.properties.opacity == 0.5


def test_bmp_texture_operation_is_byte_exact() -> None:
    before: bytes = map_bytes(track_bytes(extras=True))
    old_texture: bytes = b"W_River_07.tga\0"
    new_texture: bytes = b"W_River_07.BMP\0"
    assert len(old_texture) == len(new_texture)
    after, _ = edit.apply_edits(before, [edit.SetTrackTexture(0, "W_River_07.BMP")], "land")
    assert after == before.replace(old_texture, new_texture, 1)
