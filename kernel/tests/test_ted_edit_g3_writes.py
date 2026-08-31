"""Write-promotion pass (2026-08-29): the g3-route and decode-tail rows
that gained read-write access apply through the shared edit pipeline, and
the rows the pass deliberately left read-only still refuse."""
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
from eaw_formats.ted_edit import (      # noqa: E402
    FieldReadOnly, SetField, apply_edits, resolve_write)
from eaw_formats.ted_format import parse  # noqa: E402
from eaw_formats.ted_views import MapView  # noqa: E402
from ted_fixtures import LAYER_ID, chunk, file, mini, properties_chunk  # noqa: E402


def _f32(v):
    return struct.pack("<f", v)


def _vec3(v):
    return struct.pack("<3f", *v)


def _header_map() -> bytes:
    """Root c:0 header carrying the promoted map.* minis + a minimal body."""
    props = properties_chunk(
        mini(0x02, struct.pack("<I", 3)),
        mini(0x03, struct.pack("<I", 5)),
        mini(0x05, struct.pack("<I", 3)),
        mini(0x0B, b"\x00"),
    )
    body = chunk(0x01, chunk(0x101, chunk(0x00, mini(29, b"W.TGA\x00"))))
    return file(props, body)


def _g3_map() -> bytes:
    """Body wrapper holding terrain + the g3 bounds (c:103) and camera
    (c:10C) mini routes."""
    props = chunk(0x00, mini(29, b"W.TGA\x00")
                  + mini(0x15, _f32(-200.0))
                  + mini(0x21, _f32(10.0)))
    layers = chunk(LAYER_ID, mini(12, b"G.TGA\x00"))
    bounds = chunk(0x103, mini(0x05, _vec3((400.0, 400.0, 0.0)))
                   + mini(0x06, _vec3((3960.0, 3960.0, 0.0))))
    camera = chunk(0x10C, mini(0x00, _f32(50.0))
                   + mini(0x01, _f32(0.0))
                   + mini(0x02, _vec3((100.0, 100.0, 0.0)))
                   + mini(0x03, _f32(460.0))
                   + mini(0x04, _f32(460.0)))
    return chunk(0x01, chunk(0x101, props + layers) + bounds + camera)


def _value(after: bytes, name: str):
    read = MapView(parse(after), kind="land").get(name)
    assert read.state == "value", (name, read.state)
    return read.value


def test_map_header_writes_apply_and_read_back():
    before = _header_map()
    after, results = apply_edits(
        before,
        [SetField("map.num_players", None, 7),
         SetField("map.levels", None, 3),
         SetField("map.custom", None, 1)],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 3
    assert _value(after, "map.num_players") == 7
    assert _value(after, "map.levels") == 3
    assert _value(after, "map.custom") == 1


def test_partial_enum_header_row_still_refuses():
    view = MapView(parse(_header_map()), kind="land")
    with pytest.raises(FieldReadOnly):
        resolve_write(view, SetField("map.faction_owner", None, 5), "land")


def test_playable_bounds_write_applies():
    after, results = apply_edits(
        _g3_map(),
        [SetField("map.playable_min", None, (430.0, 420.0, 0.0))],
        kind="land")
    assert [r.status for r in results] == ["applied"]
    assert _value(after, "map.playable_min") == (430.0, 420.0, 0.0)
    assert _value(after, "map.playable_max") == (3960.0, 3960.0, 0.0)


def test_camera_scalar_and_vec_writes_apply():
    after, results = apply_edits(
        _g3_map(),
        [SetField("camera.pitch", None, 24.5),
         SetField("camera.yaw", None, 28.5),
         SetField("camera.target", None, (250.0, 750.0, 0.0))],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 3
    assert _value(after, "camera.pitch") == 24.5
    assert _value(after, "camera.yaw") == 28.5
    assert _value(after, "camera.target") == (250.0, 750.0, 0.0)


def test_camera_distance_write_updates_byte_duplicate_mini_0x04():
    before = _g3_map()
    assert before.count(_f32(460.0)) == 2  # minis 0x03 and 0x04 start paired
    after, results = apply_edits(
        before, [SetField("camera.distance", None, 710.0)], kind="land")
    assert [r.status for r in results] == ["applied"]
    assert _value(after, "camera.distance") == 710.0
    # The concomitant dual-write kept the pair invariant: both payloads
    # now hold the new value and no stale copy of the old one remains.
    assert after.count(_f32(710.0)) == 2
    assert after.count(_f32(460.0)) == 0


def test_water_scalar_write_applies_and_value_matched_depth_refuses():
    before = _g3_map()
    after, results = apply_edits(
        before, [SetField("terrain.water_table_height", None, -123.0)],
        kind="land")
    assert [r.status for r in results] == ["applied"]
    assert _value(after, "terrain.water_table_height") == -123.0

    view = MapView(parse(before), kind="land")
    with pytest.raises(FieldReadOnly):
        resolve_write(
            view, SetField("terrain.water_edge_fade_depth", None, 5.0),
            "land")
