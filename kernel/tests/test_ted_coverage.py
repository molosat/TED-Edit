"""format research: which TED units a codec decodes."""
import struct
import types

import pytest

from eaw_formats import ted_coverage, ted_fields
from eaw_formats.ted_format import parse


def _minis(*minis):
    return b"".join(bytes((mid, len(p))) + p for mid, p in minis)


def _chunk(cid, body):
    return struct.pack("<II", cid, len(body)) + body


def _container(cid, body):
    return struct.pack("<II", cid, len(body) | (1 << 31)) + body


def _props(*minis):
    return _chunk(0, _minis(*minis))


def test_a_registered_mini_is_decoded_and_others_are_listed_by_full_path():
    name = "A".encode("utf-16-le") + b"\0\0"
    data = _props((0x08, name), (200, b"xy")) + _chunk(7, b"abc")
    assert ted_coverage.opaque_units(parse(data)) == ["mini-payload 0 mini 200", "raw-body 7"]


def test_a_payload_its_codec_rejects_stays_opaque():
    data = _props((0x08, b"\xff"))   # an odd length is no UTF-16 string
    assert ted_coverage.opaque_units(parse(data)) == ["mini-payload 0 mini 8"]


def test_an_unset_sentinel_is_decoded_through_is_unset():
    """terrain.water_texture_2 (asciiz_or_unset, 1/257/0 mini 31): the shipped unset sentinel is a decoded value
    only through is_unset(); decode() alone rejects it."""
    assert ted_fields.REGISTRY["terrain.water_texture_2"].codec_name == "asciiz_or_unset"
    u32 = struct.pack("<I", 2)
    data = _container(1, _container(257, _chunk(0, _minis((0, u32), (1, u32), (31, b"\0")))))
    assert ted_coverage.opaque_units(parse(data)) == []
    data = _container(1, _container(257, _chunk(0, _minis((0, u32), (1, u32), (31, b"Water.dds\0")))))
    assert ted_coverage.opaque_units(parse(data)) == []


def test_a_malformed_context_binding_leaves_the_unit_opaque():
    """terrain.height (grid_u32 at 1/257/5) reads nx and ny from 1/257/0 minis 0 and 1; a binding that does not
    decode makes the grid opaque instead of stopping the coverage run."""
    grid = struct.pack("<4I", 1, 2, 3, 4)
    good = _container(1, _container(257, _chunk(0, _minis((0, struct.pack("<I", 2)), (1, struct.pack("<I", 2))))
                                    + _chunk(5, grid)))
    bad = _container(1, _container(257, _chunk(0, _minis((0, b"\2\0\0"), (1, struct.pack("<I", 2)))) + _chunk(5, grid)))
    assert "raw-body 1/257/5" not in ted_coverage.opaque_units(parse(good))
    left = ted_coverage.opaque_units(parse(bad))
    assert "raw-body 1/257/5" in left and "mini-payload 1/257/0 mini 0" in left


def test_raw_rows_and_blob_windows_never_count():
    table = ted_coverage.mini_placements()
    for entries in table.values():
        for _name, codec, _ctx in entries:
            assert codec is not ted_fields.raw


def test_a_decoder_entry_decodes_its_unit(monkeypatch):
    monkeypatch.setitem(ted_coverage.DECODERS, ((("c", 0),), 200), ("test.pair", ted_fields.u8, "unit test"))
    data = _props((200, b"\x05"))
    assert ted_coverage.opaque_units(parse(data)) == []


def test_every_decoder_names_a_field_and_cites_evidence():
    for key, (name, codec, evidence) in ted_coverage.DECODERS.items():
        assert name and evidence and codec is not ted_fields.raw, key


def test_units_label_every_byte_kept_unit_like_opaque_units():
    data = _props((0x08, b"\xff"), (200, b"xy")) + _chunk(7, b"abc")
    assert [label for label, _ in ted_coverage.units(parse(data))] == ["mini-payload 0 mini 8", "mini-payload 0 mini 200", "raw-body 7"]


def test_an_anchor_that_is_not_a_container_leaves_the_unit_opaque(monkeypatch):
    """A binding whose anchor is the raw body itself (anchor_depth 1 at a root raw chunk) passes the registry's
    schema but names no children: the unit stays opaque instead of raising."""
    spec = types.SimpleNamespace(context=({"name": "n", "anchor_depth": 1, "rel_path": (("c", 0),), "mini_id": 0,
                                           "codec_name": "u32"},))
    table = {((("c", 7),), None): [("test.grid", ted_fields.CODECS["u32"], spec)]}
    monkeypatch.setattr(ted_coverage, "mini_placements", lambda: table)
    assert ted_coverage.opaque_units(parse(_chunk(7, struct.pack("<I", 1)))) == ["raw-body 7"]


def _unit_file(path, mini_id, payload):
    body = _chunk(path[-1], payload if mini_id is None else _minis((mini_id, payload)))
    for cid in reversed(path[:-1]):
        body = _container(cid, body)
    return parse(body)


@pytest.mark.parametrize("path,mid", [
    ((1, 258, 1, 1100, 1108), 0),
    ((1, 258, 1, 1100, 1108), 1),
    ((1, 258, 1, 1100, 1113, 1200), 6),
])
@pytest.mark.parametrize("width", [4, 8])
def test_object_pointer_generations_decode_named_address_and_width(path, mid, width):
    codec = ted_coverage.pointer
    value = {"width": width, "address": 1234567}
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, mid, payload)) == []


def test_object_pointer_rejects_other_widths():
    with pytest.raises(ted_fields.CodecInvalid):
        ted_coverage.pointer.decode(b"abc")


@pytest.mark.parametrize("mid,codec_name,value", [
    (2, "u32", 3), (3, "f32", 1.25),
    (18, "vec3_f32", (10.0, -20.0, 30.0)),
    (21, "vec3_f32", (40.0, 50.0, -60.0)),
    (11, "u8", 0), (12, "u32", 7), (15, "u32", 31), (20, "u8", 255),
    (40, "u8", 1), (41, "u8", 0), (9, "u32", 8), (42, "u8", 8),
    (43, "u32", 3), (50, "u8", 255), (51, "u32", 99), (52, "u8", 1),
    (53, "u8", 0), (54, "u32", 1), (55, "u32", 2), (59, "u32", 3),
])
def test_object_scalar_family_decodes_from_values(mid, codec_name, value):
    codec = ted_fields.CODECS[codec_name]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 258, 1, 1100, 1113, 1200), mid, payload)) == []


@pytest.mark.parametrize("width", [1, 4])
def test_object_scatter_word_keeps_its_scalar_width(width):
    codec = ted_coverage.scatter_word
    value = {"width": width, "value": 1}
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 258, 1, 1100, 1113, 1200), 34, payload)) == []


def test_ability_sheet_decodes_named_type_and_optional_parameters():
    codec = ted_coverage.ability_sheet
    value = [
        {"record": "ability", "container": False, "fields": [
            {"field": "ability_type", "value": "TRACTOR_BEAM"},
            {"field": "parameter_0", "value": 1}, {"field": "parameter_2", "value": 0}]},
        {"record": "ability", "container": False, "fields": [
            {"field": "ability_type", "value": "NONE"}, {"field": "parameter_0", "value": 0}]},
    ]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 258, 1, 1100, 1113, 1210), None, payload)) == []


def test_empty_behavior_record_is_a_decoded_empty_struct():
    codec = ted_coverage.empty_record
    payload = codec.encode({})
    assert codec.decode(payload) == {}
    assert ted_coverage.opaque_units(_unit_file((1, 258, 1, 1100, 1113, 1209), None, payload)) == []


def test_ability_sheet_rejects_unknown_tags_and_truncated_record():
    codec = ted_coverage.ability_sheet
    with pytest.raises(ted_fields.CodecInvalid):
        codec.decode(_chunk(0, _minis((99, b"x"))))
    with pytest.raises(ted_fields.CodecInvalid):
        codec.decode(struct.pack("<II", 0, 10) + b"x")


@pytest.mark.parametrize("cid,record_name,fields", [
    (1134, "marker", [{"field": "marker_name", "value": None}]),
    (1154, "trigger", [{"field": "trigger_name", "value": "Trigger One"}]),
    (1142, "marker_state", [
        {"field": "word_0", "value": 0}, {"field": "word_3", "value": 5},
        {"field": "enabled", "value": 1}]),
])
def test_object_auxiliary_records_decode_named_fields(cid, record_name, fields):
    path = (1, 258, 1, 1100, cid)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"record": record_name, "container": False, "fields": fields}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_object_marker_pointer_record_supports_both_generations():
    path = (1, 258, 1, 1100, 1113, 1207)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    for width in (4, 8):
        value = [{"record": "marker_pointer", "container": False, "fields": [
            {"field": "type_crc", "value": 123},
            {"field": "heap_pointer", "value": {"width": width, "address": 456}}]}]
        payload = codec.encode(value)
        assert codec.decode(payload) == value
        assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


@pytest.mark.parametrize("mid,codec_name,value", [
    (12, "u32", 123), (13, "u32", 456), (14, "f32", 0.25), (15, "f32", 0.75),
])
def test_team_index_decodes_identity_and_normalized_coordinates(mid, codec_name, value):
    codec = ted_fields.CODECS[codec_name]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((2, 11), mid, payload)) == []


@pytest.mark.parametrize("field", ["word_0", "word_1"])
def test_marker_state_wide_word_variant(field):
    path = (1, 258, 1, 1100, 1142)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"record": "marker_state", "container": False, "fields": [
        {"field": field, "value": {"width": 8, "address": 1234567}}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


@pytest.mark.parametrize("mid,codec_name,value", [
    (0, "u32", 513), (1, "u32", 1), (4, "u32", 3), (7, "u32", 12), (18, "u8", 1),
])
def test_map_header_structural_scalars(mid, codec_name, value):
    codec = ted_fields.CODECS[codec_name]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((0,), mid, payload)) == []


def test_fog_blob_decodes_the_whole_record():
    path = (1, 256, 2)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"record": "fog", "container": False, "fields": [
        {"field": "color", "value": (0.25, 0.5, 0.75)}, {"field": "enabled", "value": 1},
        {"field": "start", "value": 125.0}, {"field": "end", "value": 1000.0}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


@pytest.mark.parametrize("path", [(1, 256, 4, 5), (1, 258, 8)])
def test_environment_and_object_sentinels_are_empty_structs(path):
    codec = ted_coverage.empty_record
    payload = codec.encode({})
    assert codec.decode(payload) == {}
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_environment_global_record_decodes_both_words():
    path = (1, 256, 8)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"field": "word_37", "value": 3}, {"field": "word_42", "value": 17}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_object_metadata_decodes_saved_path_and_scalar_slots():
    path = (1, 258, 0)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"field": "word_0", "value": 0}, {"field": "flag_3", "value": 1},
             {"field": "saved_path", "value": "Data/Art/Maps/Example.TED"}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


@pytest.mark.parametrize("mid", list(range(4, 42)))
def test_camera_remaining_cells_decode_typed_values(mid):
    path = (1, 268)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), mid)][1]
    if mid in (23, 28):
        value = 1
    elif mid == 22:
        value = (100.0, -200.0, 0.0)
    elif mid == 39:
        value = {"x_word": 1, "y_word": 2, "z_word": 3}
    elif mid in (5, 31, 40, 41):
        value = 123
    else:
        value = 55.0
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, mid, payload)) == []


def test_space_camera_whole_body_decodes_named_fields():
    path = (1, 261)
    codec = ted_coverage.camera_or_clouds
    value = {"kind": "camera", "fields": [
        {"field": "pitch", "value": 50.0}, {"field": "yaw", "value": 0.0},
        {"field": "target", "value": (100.0, 200.0, 0.0)},
        {"field": "distance", "value": 1900.0}]}
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_legacy_cloud_record_keeps_group_and_marker_fields():
    codec = ted_coverage.camera_or_clouds
    value = {"kind": "clouds", "fields": [
        {"field": "header_marker", "value": 0},
        {"field": "header", "value": [{"field": "enabled_layers", "value": 1}]},
        {"field": "layer_marker", "value": 0},
        {"field": "layer", "value": [
            {"field": "direction", "value": 90.0}, {"field": "unknown", "value": 2.0},
            {"field": "height", "value": 1000.0}, {"field": "speed", "value": 30.0},
            {"field": "texture", "value": "W_Clouds00.tga"}]},
        {"field": "trailer_marker", "value": 0}, {"field": "trailer", "value": {}},
    ]}
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 261), None, payload)) == []


@pytest.mark.parametrize("mid,codec_name,value", [
    (4, "u32", 94 * 125), (5, "u32", 64), (15, "f32", 1000.0),
    (16, "vec3_f32", (30.0, 0.0, 0.0)), (17, "u8", 0),
])
def test_terrain_structural_properties(mid, codec_name, value):
    codec = ted_fields.CODECS[codec_name]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 257, 0), mid, payload)) == []


@pytest.mark.parametrize("cid", [7, 8])
def test_water_scroll_banks_decode_all_four_fields(cid):
    path = (1, 257, cid)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"record": "scroll_bank", "container": False, "fields": [
        {"field": "size", "value": 100.0}, {"field": "tilt_radians", "value": 0.5},
        {"field": "velocity", "value": 0.03125}, {"field": "direction_radians", "value": 1.0}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_track_records_decode_info_texture_points_widths_and_opacities():
    path = (1, 257, 9)
    codec = ted_coverage.tracks
    value = [{"record": "track", "container": True, "fields": [
        {"record": "info", "container": False, "fields": [{"field": "scalar_0", "value": 10.0}]},
        {"record": "texture", "container": False, "fields": "w_waves00.tga"},
        {"record": "control_points", "container": False, "fields": [
            {"field": "position", "value": (100.0, 200.0, 0.0)}]},
        {"record": "widths", "container": False, "fields": [{"field": "width", "value": 30.0}]},
        {"record": "opacities", "container": False, "fields": [{"field": "opacity", "value": 0.5}]},
    ]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_decal_records_decode_position_extent_and_opacity():
    codec = ted_coverage.decals
    value = [{"record": "decal", "container": False, "fields": [
        {"field": "position", "value": (100.0, 200.0, 0.0)},
        {"field": "extent", "value": {"width": 15.0, "height": 19.0}},
        {"field": "opacity", "value": 1.0}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 257, 6), None, payload)) == []


@pytest.mark.parametrize("path,name", [((1, 257, 6), "decals"), ((1, 257, 9), "tracks")])
def test_empty_terrain_record_collections_are_decoded(path, name):
    codec = getattr(ted_coverage, name)
    payload = codec.encode([])
    assert codec.decode(payload) == []
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_ai_zone_records_decode_name_center_cells_and_connections():
    codec = ted_coverage.ai_zones
    value = [{"record": "zone", "container": True, "fields": [
        {"record": "properties", "container": False, "fields": [
            {"field": "name", "value": "New Zone 1"},
            {"field": "center", "value": (733.0, 679.0, -47.0)},
            {"field": "weights", "value": {"x": 1.0, "y": 0.0, "z": 0.0, "w": 1.0}},
            {"field": "cell_count", "value": 1}]},
        {"record": "cells", "container": True, "fields": [
            {"record": "cell", "container": False, "fields": [
                {"field": "vertex", "value": {"x": 35, "y": 21}},
                {"field": "enabled", "value": 1}]}]},
        {"record": "connections", "container": True, "fields": [
            {"record": "connection", "container": False, "fields": [
                {"field": "target_word", "value": 123},
                {"field": "passability", "value": 32}]}]},
        {"record": "sentinel", "container": False, "fields": {}},
    ]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 267), None, payload)) == []


def test_ai_zone_vertex_rejects_out_of_range_components():
    with pytest.raises(ted_fields.CodecInvalid):
        ted_coverage.vertex_address.encode({"x": 65536, "y": 0})


def test_ai_zone_optional_hint_type_and_scalar():
    codec = ted_coverage.ai_zones
    value = [{"record": "zone", "container": True, "fields": [
        {"record": "properties", "container": False, "fields": [
            {"field": "hint_type", "value": "Chokepoint"}, {"field": "scalar_9", "value": 3.0}]}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 267), None, payload)) == []


def test_legacy_waypoint_record_decodes_properties_pointers_and_positions():
    codec = ted_coverage.waypoints
    value = [
        {"record": "properties", "container": False, "fields": [
            {"field": "position_12", "value": (100.0, 200.0, 30.0)},
            {"field": "word_6", "value": 123}]},
        {"record": "path", "container": True, "fields": [
            {"record": "pointers", "container": False, "fields": [
                {"field": "pointer", "value": {"width": 4, "address": 456}}]},
            {"record": "positions", "container": False, "fields": [
                {"field": "position", "value": (10.0, 20.0, 0.0)}]},
        ]},
    ]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 258, 1, 1100, 1146), None, payload)) == []


@pytest.mark.parametrize("counted,positions", [
    (False, []), (True, [{"x": 100.0, "y": 200.0}, {"x": -300.0, "y": 400.0}]),
])
def test_spawn_points_decode_counted_coordinate_pairs(counted, positions):
    codec = ted_coverage.spawn_points
    value = {"counted": counted, "positions": positions}
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((3,), None, payload)) == []


def test_spawn_points_reject_count_mismatch():
    with pytest.raises(ted_fields.CodecInvalid):
        ted_coverage.spawn_points.decode(struct.pack("<I", 2) + struct.pack("<ff", 1.0, 2.0))


@pytest.mark.parametrize("mid,codec_name,value", [
    (0, "f32", 50.0), (1, "f32", 0.0), (2, "f32", 650.0),
    (3, "vec3_f32", (100.0, 200.0, 0.0)),
    (4, "vec3_f32", (-100.0, -200.0, -5000.0)), (6, "vec3_f32", (100.0, 200.0, 0.0)),
])
def test_legacy_view_and_bounds_cells_decode_typed_values(mid, codec_name, value):
    codec = ted_fields.CODECS[codec_name]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 259), mid, payload)) == []


@pytest.mark.parametrize("mid", [4, 6])
@pytest.mark.parametrize("value", [
    {"form": "scalar", "value": 35.0}, (-100.0, -200.0, -5000.0),
])
def test_ledger_owned_bounds_decode_shipped_forms_without_an_override(mid, value):
    name = "map.space_outer_min" if mid == 4 else "map.playable_max"
    spec = ted_fields.REGISTRY[name]
    assert spec.codec_name == "vec3_or_scalar_f32"
    payload = spec.codec.encode(value)
    assert spec.codec.decode(payload) == value
    assert spec.codec.encode(spec.codec.decode(payload)) == payload
    assert ted_coverage.opaque_units(_unit_file((1, 259), mid, payload)) == []
    assert ((("c", 1), ("c", 259)), mid) not in ted_coverage.DECODERS


@pytest.mark.parametrize("name,path,mid", [
    ("terrain.layer_color", (1, 257, 2, 3), 12),
    ("terrain.layer_normal", (1, 257, 2, 3), 19),
    ("env.skydome_primary", (1, 256, 4, 6), 25),
    ("terrain.water_bump_low", (1, 257, 0), 30),
])
@pytest.mark.parametrize("value", [None, "DAY_BLUE_SKY"])
def test_ledger_owned_names_decode_set_and_unset_shipped_forms(name, path, mid, value):
    spec = ted_fields.REGISTRY[name]
    payload = spec.codec.encode(value)
    if value is None:
        assert payload == b"\x00"
        assert spec.codec.is_unset(payload)
        # The field read contract handles unset before decode().
        with pytest.raises(ted_fields.CodecInvalid):
            spec.codec.decode(payload)
        decoded = None
    else:
        assert not spec.codec.is_unset(payload)
        decoded = spec.codec.decode(payload)
        assert decoded == value
    assert spec.codec.encode(decoded) == payload
    assert ted_coverage.opaque_units(_unit_file(path, mid, payload)) == []
    assert (tuple(("c", cid) for cid in path), mid) not in ted_coverage.DECODERS


def test_layer_color_decodes_aetenii_non_ascii_terminated_name():
    codec = ted_fields.REGISTRY["terrain.layer_color"].codec
    value = "\xf6?\xb1>\xd0\xf3\xce\xbd"
    payload = codec.encode(value)
    assert payload == bytes.fromhex("f6 3f b1 3e d0 f3 ce bd 00")
    assert codec.decode(payload) == value
    assert codec.encode(codec.decode(payload)) == payload
    assert ted_coverage.opaque_units(_unit_file((1, 257, 2, 3), 12, payload)) == []


@pytest.mark.parametrize("name,mid,constant", [
    ("env.const_0x1b", 27, 1.0), ("env.const_0x1c", 28, 1.0),
    ("env.unknown_0x21", 33, 0.0),
])
def test_environment_surveyed_scalars_decode_named_f32_fields(name, mid, constant):
    path = (1, 256, 4, 6)
    spec = ted_fields.REGISTRY[name]
    codec = spec.codec
    assert codec is ted_fields.f32
    assert spec.access == "unexposed"
    assert f"grammar:| {name} | 711 |" in spec.evidence
    assert (tuple(("c", cid) for cid in path), mid) not in ted_coverage.DECODERS
    payload = codec.encode(constant)
    assert codec.decode(payload) == constant
    assert codec.encode(codec.decode(payload)) == payload
    assert ted_coverage.opaque_units(_unit_file(path, mid, payload)) == []


@pytest.mark.parametrize("mid", [4, 6])
def test_bounds_invalid_width_remains_opaque(mid):
    payload = struct.pack("<2f", 35.0, 40.0)
    assert ted_coverage.opaque_units(_unit_file((1, 259), mid, payload)) == [
        f"mini-payload 1/259 mini {mid}"]


def test_legacy_object_pointer_table_decodes_repeated_pointers():
    path = (1, 258, 1, 1120)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"record": "pointer_table", "container": False, "fields": [
        {"field": "pointer", "value": {"width": 4, "address": 123}},
        {"field": "pointer", "value": {"width": 4, "address": 456}}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


def test_legacy_team_records_decode_ten_object_slots():
    path = (1, 258, 1, 11)
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"record": "team", "container": False, "fields": [
        {"field": "owner", "value": 1},
        {"field": "pointer", "value": {"width": 4, "address": 123}},
        {"field": "object_slots", "value": {"slots": list(range(10))}},
        {"field": "mask", "value": 7}, {"field": "flag", "value": 0}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []


@pytest.mark.parametrize("mid,codec_name,value", [(22, "u8", 0), (24, "f32", 1.0)])
def test_environment_optional_structural_scalars(mid, codec_name, value):
    codec = ted_fields.CODECS[codec_name]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((1, 256, 4, 6), mid, payload)) == []


def test_decoders_do_not_override_ledger_owned_units():
    owned = {(tuple(p.path), spec.mini_id) for spec in ted_fields.REGISTRY.values()
             for p in spec.paths if p.blob_window is None}
    assert owned.isdisjoint(ted_coverage.DECODERS)


def test_preview_tga_decodes_header_identifier_and_bgra_pixels():
    codec = ted_coverage.preview_tga
    value = {"header": {
        "color_map_type": 0, "image_type": 2, "color_map_first": 0,
        "color_map_length": 0, "color_map_depth": 0, "x_origin": 0, "y_origin": 0,
        "width": 2, "height": 1, "pixel_depth": 32, "alpha_bits": 8,
        "origin_right_to_left": False, "origin_top_to_bottom": True, "reserved_bits": 0,
    }, "image_id": "(Saved by D3DX", "pixels": [
        {"blue": 10, "green": 20, "red": 30, "alpha": 40},
        {"blue": 50, "green": 60, "red": 70, "alpha": 80},
    ]}
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file((19,), None, payload)) == []


def test_preview_tga_rejects_truncation_and_unsupported_pixel_type():
    with pytest.raises(ted_fields.CodecInvalid):
        ted_coverage.preview_tga.decode(b"short")
    header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 24, 0)
    with pytest.raises(ted_fields.CodecInvalid):
        ted_coverage.preview_tga.decode(header + bytes((1, 2, 3)))


@pytest.mark.parametrize("path,record_name,field_name", [
    ((1, 258, 1, 1120), "pointer_table", "word_27"),
    ((1, 258, 1, 11), "team", "word_29"),
])
def test_legacy_object_optional_word_variants(path, record_name, field_name):
    codec = ted_coverage.DECODERS[(tuple(("c", i) for i in path), None)][1]
    value = [{"record": record_name, "container": False,
              "fields": [{"field": field_name, "value": 1234567}]}]
    payload = codec.encode(value)
    assert codec.decode(payload) == value
    assert ted_coverage.opaque_units(_unit_file(path, None, payload)) == []
