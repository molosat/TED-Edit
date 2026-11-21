"""Write-promotion pass (2026-08-29): the g3-route and decode-tail rows
that gained read-write access apply through the shared edit pipeline, and
the rows the pass deliberately left read-only still refuse."""
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "kernel"))
from eaw_formats.ted_edit import (      # noqa: E402
    CodecMismatch, ConstraintViolation, FieldInapplicable, FieldReadOnly,
    SetField, apply_edits)
from eaw_formats.ted_format import parse  # noqa: E402
from eaw_formats.ted_views import MapView  # noqa: E402
from ted_fixtures import (  # noqa: E402
    LAYER_ID, chunk, env_record_body, file, fog_blob, mini, properties_chunk,
    wrapped_env_map)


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
        mini(0x06, struct.pack("<I", 2)),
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


def test_header_enum_rows_write_by_name_and_reject_out_of_table():
    # 2026-08-31 writemap promotion: both header enums carry the full
    # UI-derived tables (identity index->value, f14/f15 A/B) and read/write
    # by NAME via the u32_enum codec, like layer_surface_type.
    before = _header_map()
    after, results = apply_edits(
        before,
        [SetField("map.faction_owner", None, "Empire"),
         SetField("map.type", None, "Volcanic")],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 2
    assert _value(after, "map.faction_owner") == "Empire"
    assert _value(after, "map.type") == "Volcanic"
    with pytest.raises(ConstraintViolation):
        apply_edits(before, [SetField("map.type", None, "Ocean")], kind="land")


def test_q_series_space_applicability_flips():
    """q-series 2026-09-01: the space Scene-panel drives certified the env
    Scene family on space maps (same minis, same shapes, fog blob included),
    while weather (space editor skips the mask rewrite), the wind/cloud
    family (no tprops on space), and the playable bounds (divergent space
    c:103 layout) stay land-only."""
    before = wrapped_env_map(env_record_body(
        mini(0x05, _f32(0.5))
        + mini(0x11, _f32(1000.0))
        + mini(0x13, struct.pack("<I", 0))
        + mini(0x1D, _f32(0.0))
        + mini(0x2B, _f32(0.0))),
        global_37=fog_blob())

    after, results = apply_edits(before, [
        SetField("env.sun_intensity", {"env": 0}, 0.31),
        SetField("env.dome1_tilt", {"env": 0}, 43.0),
        SetField("env.fog_start", {"env": 0}, 42.0),
    ], kind="space")
    assert [r.status for r in results] == ["applied"] * 3
    view = MapView(parse(after), kind="space")
    assert view.get("env.sun_intensity").value == pytest.approx(0.31)
    assert view.get("env.dome1_tilt").value == pytest.approx(43.0)
    assert view.get("env.fog_start").value == pytest.approx(42.0)
    blob = parse(after).find_all(
        (("c", 0x01), ("c", 0x100), ("c", 0x02)))[0].body.payload
    assert struct.unpack("<f", bytes(blob[27:31]))[0] == pytest.approx(42.0)

    for name, value in (("env.weather", "Rain"),
                        ("env.wind_heading", 90.0)):
        with pytest.raises(FieldInapplicable):
            apply_edits(before, [SetField(name, {"env": 0}, value)],
                        kind="space")
    with pytest.raises(FieldInapplicable):
        apply_edits(_g3_map(), [
            SetField("map.playable_min", None, (430.0, 420.0, 0.0)),
        ], kind="space")


# The canonical 42-entry c:105/c:10C camera record sequence (r-series
# census: identical on 177/177 space maps and 172/172 land carriers).
_C105_SEQ = ((0x00, 4), (0x01, 4), (0x02, 12), (0x03, 4), (0x04, 4),
             (0x05, 4), (0x06, 4), (0x07, 4), (0x08, 4), (0x09, 4),
             (0x0A, 4), (0x0B, 4), (0x0C, 4), (0x0D, 4), (0x0E, 4),
             (0x0F, 4), (0x10, 4), (0x11, 4), (0x12, 4), (0x13, 4),
             (0x14, 4), (0x15, 4), (0x16, 12), (0x17, 1), (0x28, 4),
             (0x18, 4), (0x19, 4), (0x1A, 4), (0x1B, 4), (0x29, 4),
             (0x1C, 1), (0x1D, 4), (0x1E, 4), (0x1F, 4), (0x20, 4),
             (0x21, 4), (0x22, 4), (0x23, 4), (0x24, 4), (0x25, 4),
             (0x26, 4), (0x27, 12))


def _c105_payload(pitch=34.0, yaw=0.0, target=(0.0, 0.0, 0.0),
                  distance=900.0) -> bytes:
    values = {0x00: _f32(pitch), 0x01: _f32(yaw), 0x02: _vec3(target),
              0x03: _f32(distance), 0x04: _f32(distance)}
    out = b""
    for tid, ln in _C105_SEQ:
        out += bytes((tid, ln)) + values.get(tid, b"\x00" * ln)
    assert len(out) == 270
    return out


def _space_camera_map(payload=None) -> bytes:
    return chunk(0x01, chunk(0x105, payload if payload is not None
                             else _c105_payload()))


def test_t_series_space_camera_reads_and_writes_via_blob_window():
    """t-series 2026-09-01: camera.* applies to both kinds — the space
    c:105 record is served by per-placement blob windows, and the distance
    byte-duplicate concomitant is placement-gated (the c:105 offset-34
    cell on space, the c:10C mini 0x04 on land)."""
    before = _space_camera_map()
    view = MapView(parse(before), kind="space")
    assert view.get("camera.pitch").value == 34.0
    assert view.get("camera.distance").value == 900.0
    assert view.get("camera.target").value == (0.0, 0.0, 0.0)

    after, results = apply_edits(before, [
        SetField("camera.pitch", None, 50.0),
        SetField("camera.distance", None, 1900.0),
    ], kind="space")
    assert [r.status for r in results] == ["applied"] * 2
    pay = bytes(parse(after).find_all(
        (("c", 0x01), ("c", 0x105)))[0].body.payload)
    assert pay[2:6] == _f32(50.0)
    assert pay[28:32] == _f32(1900.0)
    # The placement-gated concomitant kept the byte-duplicate cell paired.
    assert pay[34:38] == _f32(1900.0)
    assert MapView(parse(after), kind="space").get(
        "camera.distance").value == 1900.0


def test_t_series_land_267_byte_c105_variant_refuses():
    """The 16 EaW-era land planet maps carry a DIFFERENT 267-byte c:105
    (the legacy cloud-layers record, decoded by the x-series); the
    blob_length guard refuses it instead of writing blind."""
    before = _space_camera_map(payload=_c105_payload()[:267])
    read = MapView(parse(before), kind="space").get("camera.pitch")
    assert read.state == "ambiguous"
    with pytest.raises(CodecMismatch):
        apply_edits(before, [SetField("camera.pitch", None, 50.0)],
                    kind="space")


def test_t_series_camera_refuses_when_both_records_present():
    """A map carrying BOTH c:10C and c:105 (never shipped) is ambiguous —
    multi-placement resolution refuses rather than picking one."""
    both = chunk(0x01,
                 chunk(0x10C, mini(0x00, _f32(50.0)))
                 + chunk(0x105, _c105_payload()))
    read = MapView(parse(both), kind="space").get("camera.pitch")
    assert read.state == "ambiguous"


def _space_bounds_map() -> bytes:
    """A space-shaped body wrapper: c:103 with the four-corner layout the
    s-series decoded (outer pair m:4/m:5, playable pair m:7/m:8)."""
    bounds = chunk(0x103, mini(0x04, _vec3((-3500.0, -3500.0, -5000.0)))
                   + mini(0x05, _vec3((3500.0, 3500.0, 5000.0)))
                   + mini(0x07, _vec3((-3100.0, -3100.0, -5000.0)))
                   + mini(0x08, _vec3((3100.0, 3100.0, 5000.0))))
    return chunk(0x01, bounds)


def test_s_series_space_playable_bounds_write_applies():
    """s-series 2026-09-01: the space playable pair is read-write (isolated
    single-site dialog drives); the outer pair and world dims stay
    read-only (their only editor write path is the Width/Height bake)."""
    before = _space_bounds_map()
    after, results = apply_edits(before, [
        SetField("map.space_playable_min", None, (-3070.0, -3130.0, -5000.0)),
        SetField("map.space_playable_max", None, (3090.0, 3110.0, 5000.0)),
    ], kind="space")
    assert [r.status for r in results] == ["applied"] * 2
    view = MapView(parse(after), kind="space")
    assert view.get("map.space_playable_min").value == \
        (-3070.0, -3130.0, -5000.0)
    assert view.get("map.space_playable_max").value == \
        (3090.0, 3110.0, 5000.0)
    # The outer pair is untouched by the playable writes.
    assert view.get("map.space_outer_min").value == (-3500.0, -3500.0, -5000.0)
    assert view.get("map.space_outer_max").value == (3500.0, 3500.0, 5000.0)

    with pytest.raises(FieldReadOnly):
        apply_edits(before, [
            SetField("map.space_outer_min", None, (-4900.0, -4700.0, -5000.0)),
        ], kind="space")
    with pytest.raises(FieldInapplicable):
        apply_edits(before, [
            SetField("map.space_playable_min", None,
                     (-3070.0, -3130.0, -5000.0)),
        ], kind="land")


def test_s_series_world_dims_read_only_on_both_kinds():
    data = file(
        properties_chunk(mini(0x10, _f32(10000.0)), mini(0x11, _f32(9400.0))),
        chunk(0x01, b""))
    for kind in ("land", "space"):
        view = MapView(parse(data), kind=kind)
        assert view.get("map.world_width").value == 10000.0
        assert view.get("map.world_height").value == 9400.0
    with pytest.raises(FieldReadOnly):
        apply_edits(data, [SetField("map.world_width", None, 8000.0)],
                    kind="space")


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


def test_o_series_water_panel_writes_apply():
    """o-series 2026-08-31: the Water panel promoted render mode (u32_enum
    by NAME, index == stored value), both water colors (vec3 RGB/255), the
    High/Low LOD texture names (formerly the duplicate water_texture_0/1
    rows), the lava-gated third texture slot, and the env-side sky color
    (formerly env.unknown_0x15)."""
    props = chunk(0x00, mini(0x16, struct.pack("<I", 1))
                  + mini(0x1A, _vec3((1.0, 1.0, 1.0)))
                  + mini(0x1B, _vec3((1.0, 1.0, 1.0)))
                  + mini(0x1D, b"W_WaterBump00.tga\x00")
                  + mini(0x1E, b"W_WaterBump00.tga\x00")
                  + mini(0x1F, b"\x00"))
    before = chunk(0x01, chunk(0x101, props))
    after, results = apply_edits(
        before,
        [SetField("terrain.water_render_mode", None, "Lava"),
         SetField("terrain.water_color_1", None, (0.2, 0.4, 0.6)),
         SetField("terrain.water_color_2", None, (0.1, 0.3, 0.5)),
         SetField("terrain.water_bump_high", None, "w_waterbump01"),
         SetField("terrain.water_bump_low", None, "w_waterbump02"),
         SetField("terrain.water_texture_2", None, "w_lava00_bc")],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 6
    assert _value(after, "terrain.water_render_mode") == "Lava"
    assert _value(after, "terrain.water_color_1") == \
        pytest.approx((0.2, 0.4, 0.6))
    assert _value(after, "terrain.water_color_2") == \
        pytest.approx((0.1, 0.3, 0.5))
    assert _value(after, "terrain.water_bump_high") == "w_waterbump01"
    assert _value(after, "terrain.water_bump_low") == "w_waterbump02"
    assert _value(after, "terrain.water_texture_2") == "w_lava00_bc"
    with pytest.raises(ConstraintViolation):
        apply_edits(before, [SetField("terrain.water_render_mode", None,
                                      "Swamp")], kind="land")


def _bank_payload(size=150.0, tilt=0.0, velocity=0.05, direction=0.0):
    """A scrolling bank's fixed TLV stream (p-series): header cd5ba40a,
    u32 length 0x18, then 4x [id u8, len u8=4, f32 payload]."""
    out = bytes.fromhex("cd5ba40a") + struct.pack("<I", 0x18)
    for i, v in enumerate((size, tilt, velocity, direction)):
        out += bytes((i, 4)) + _f32(v)
    return out


def _banks_map(bump=None, water=None):
    return chunk(0x01, chunk(
        0x101,
        chunk(0x07, bump if bump is not None else _bank_payload())
        + chunk(0x08, water if water is not None else _bank_payload())))


def test_p_series_scrolling_bank_writes_apply():
    """p-series 2026-08-31: the first blob-window primaries — guarded
    fixed offsets inside the two 32-byte TLV bank leaves. Angles use the
    f32_radians codec (surface degrees, stored radians)."""
    before = _banks_map()
    after, results = apply_edits(
        before,
        [SetField("terrain.bump_scroll_size", None, 200.0),
         SetField("terrain.bump_scroll_tilt", None, 33.0),
         SetField("terrain.water_scroll_velocity", None, 0.07),
         SetField("terrain.water_scroll_direction", None, 90.0)],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 4
    assert _value(after, "terrain.bump_scroll_size") == 200.0
    assert _value(after, "terrain.bump_scroll_tilt") == \
        pytest.approx(33.0, abs=1e-4)
    assert _value(after, "terrain.water_scroll_velocity") == \
        pytest.approx(0.07)
    assert _value(after, "terrain.water_scroll_direction") == \
        pytest.approx(90.0, abs=1e-4)
    # Untouched fields keep their bytes; the other bank's stream is intact.
    assert _value(after, "terrain.bump_scroll_velocity") == \
        pytest.approx(0.05)
    assert _value(after, "terrain.water_scroll_size") == 150.0


def test_scrolling_bank_write_refuses_on_tlv_guard_mismatch():
    # Corrupt the bump bank's TLV1 id byte (offset 14: 0x01 -> 0x09): the
    # tilt write must refuse on the guard, not write into a drifted layout.
    bank = bytearray(_bank_payload())
    bank[14] = 0x09
    before = _banks_map(bump=bytes(bank))
    with pytest.raises(CodecMismatch, match="guard"):
        apply_edits(before, [SetField("terrain.bump_scroll_tilt", None, 10.0)],
                    kind="land")


def test_scrolling_bank_write_refuses_on_blob_length_drift():
    before = _banks_map(bump=_bank_payload() + b"\x00")
    with pytest.raises(CodecMismatch, match="blob length"):
        apply_edits(before, [SetField("terrain.bump_scroll_size", None, 99.0)],
                    kind="land")


def test_water_scalar_and_edge_fade_depth_writes_apply():
    # edge_fade_depth joined the read-write set 2026-08-31 (writemap g4:
    # direct isolated Water-panel mutation 10->15 on m:21).
    before = _g3_map()
    after, results = apply_edits(
        before,
        [SetField("terrain.water_table_height", None, -123.0),
         SetField("terrain.water_edge_fade_depth", None, 15.0)],
        kind="land")
    assert [r.status for r in results] == ["applied"] * 2
    assert _value(after, "terrain.water_table_height") == -123.0
    assert _value(after, "terrain.water_edge_fade_depth") == 15.0
