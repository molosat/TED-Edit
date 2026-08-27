import pytest

from eaw_formats import ted_fields
from eaw_formats.ted_format import ChunkBody, parse
from eaw_formats.ted_views import FieldRead, MapView, path_str
from ted_fixtures import (
    chunk,
    env_record_body,
    file,
    mini,
    object_map,
    object_record,
    properties_chunk,
    wrapped_env_map,
    wrapped_map,
)


def _view(data, kind="Unknown"):
    return MapView(parse(data), kind=kind)

def test_value_json_shape():
    r = FieldRead.value_(80.0, b"\x00\x00\xa0\x42", row=None)
    assert r.to_json() == {"state": "value", "value": 80.0, "raw_bytes": "0000a042"}

def test_unset_and_absent_json():
    assert FieldRead.unset(row=None).to_json() == {"state": "unset"}
    assert FieldRead.absent(row=None).to_json() == {"state": "absent"}

def test_unknown_json():
    assert FieldRead.unknown(row=None).to_json() == {"state": "unknown"}

def test_ambiguous_codec_invalid_carries_raw():
    r = FieldRead.ambiguous("codec-invalid", row=None, raw=b"\xff\xff")
    assert r.to_json() == {"state": "ambiguous", "ambiguous_kind": "codec-invalid",
                           "raw_bytes": "ffff"}

def test_ambiguous_multiple_placements_carries_occurrences():
    occ = ({"path": "c:1:0/c:257:0/c:0:0/m:29:0", "raw_bytes": b"AB"},)
    r = FieldRead.ambiguous("multiple-placements", row=None, occurrences=occ)
    assert r.to_json() == {
        "state": "ambiguous", "ambiguous_kind": "multiple-placements",
        "occurrences": [{"path": "c:1:0/c:257:0/c:0:0/m:29:0", "raw_bytes": "4142"}]}

def test_path_str_chunk_and_mini_occurrences():
    assert path_str(((("c", 0x01), 0), (("c", 0x101), 0), (("m", 29), 2))) \
        == "c:1:0/c:257:0/m:29:2"


def test_get_value_singleton():
    data = wrapped_env_map(
        env_record_body(mini(0x11, b"\x00\x00\xa0\x42")))
    result = _view(data).get("env.fog_start", target={"env": 0})

    assert result.state == "value"
    assert result.value == pytest.approx(80.0)


def test_get_absent_when_mini_missing():
    data = wrapped_env_map(env_record_body())

    assert _view(data).get(
        "env.fog_start", target={"env": 0}).state == "absent"


def test_get_object_position_without_target_is_duplicate():
    data = object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0)),
    )

    result = _view(data, kind="land").get("object.position")

    assert result.state == "ambiguous"
    assert result.ambiguous_kind == "duplicate-target"


def test_get_unknown_precedence_over_valid_when_placement_degraded():
    degraded_props = chunk(0x00, b"\xff")
    valid_props = chunk(0x00, mini(29, b"WATER0.TGA\x00"))
    data = chunk(0x01, chunk(0x101, degraded_props + valid_props))
    ted = parse(data)

    assert [d.path for d in ted.degradations] == [
        (("c", 0x01), ("c", 0x101), ("c", 0x00))]
    assert MapView(ted).get("terrain.water_texture_0").state == "unknown"


def test_get_ambiguous_duplicate_target_two_matching_minis():
    body = env_record_body(
        mini(0x11, b"\x00\x00\xa0\x42"),
        mini(0x11, b"\x00\x00\x20\x41"),
    )
    result = _view(wrapped_env_map(body)).get(
        "env.fog_start", target={"env": 0})

    assert result.state == "ambiguous"
    assert result.ambiguous_kind == "duplicate-target"
    assert len(result.occurrences) == 2


def test_get_unset_sentinel():
    data = wrapped_env_map(env_record_body(mini(0x1A, b"\x00")))

    assert _view(data).get(
        "env.skydome_secondary", target={"env": 0}).state == "unset"


def test_get_ambiguous_codec_invalid_reports_raw():
    raw = b"\xff\xff\x80\x7f"
    data = wrapped_env_map(env_record_body(mini(0x11, raw)))
    result = _view(data).get("env.fog_start", target={"env": 0})

    assert result.state == "ambiguous"
    assert result.ambiguous_kind == "codec-invalid"
    assert result.raw_bytes == raw


def test_multi_env_addresses_by_index():
    first = b"\x00\x00\xa0\x42"
    second = b"\x00\x00\x20\x41"
    ted = parse(wrapped_env_map(
        env_record_body(mini(0x11, first)),
        env_record_body(mini(0x11, second)),
    ))
    env_list = ted.roots[0].body.children[0].body.children[0]

    assert isinstance(env_list.body, ChunkBody)
    assert [child.type_id for child in env_list.body.children].count(0x06) == 2

    view = MapView(ted)
    assert [env.index for env in view.envs] == [0, 1]
    assert view.envs[0].get("env.fog_start").value == pytest.approx(80.0)
    assert view.envs[1].get("env.fog_start").value == pytest.approx(10.0)


def test_get_rotation_by_objectid_target():
    data = object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0)),
    )

    result = _view(data, kind="land").get(
        "object.rotation", target={"objectid": 1002})

    assert result.state == "value"
    assert result.value == (0.0, 0.0, 45.0)


def test_get_position_by_objectid_target():
    data = object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0)),
    )
    v = MapView(parse(data), kind="land")
    r = v.get("object.position", target={"objectid": 1002})
    assert r.state == "value"
    assert r.value == (4.0, 5.0, 6.0)


def test_map_name_reads_utf16():
    payload = "NAME".encode("utf-16-le") + b"\x00\x00"
    named = file(properties_chunk(mini(0x08, payload)))

    result = _view(named).map_name

    assert result.state == "value"
    assert result.value == "NAME"


def test_space_only_terrain_strings_are_absent():
    space_only = chunk(0x01, chunk(0x101, b""))

    reads = _view(space_only).terrain_strings()

    assert set(reads) == {
        "terrain.water_texture_0",
        "terrain.water_texture_1",
        "terrain.water_texture_2",
    }
    assert all(read.state == "absent" for read in reads.values())


def test_layer_strings_are_keyed_by_field_name():
    layers = _view(wrapped_map()).layer_strings()

    assert len(layers) == 1
    assert layers[0]["terrain.layer_color"].value == "GRASS.TGA"
    assert layers[0]["terrain.layer_normal"].value == "GRASSN.TGA"


def test_layer_strings_address_missing_minis_by_layer_node():
    layer_a = chunk(0x05, mini(0x0C, b"COLOR_A.TGA\x00"))
    layer_b = chunk(
        0x07,
        mini(0x0C, b"COLOR_B.TGA\x00")
        + mini(0x13, b"NORMAL_B.TGA\x00"),
    )
    data = chunk(0x01, chunk(0x101, chunk(0x02, layer_a + layer_b)))

    layers = _view(data).layer_strings()

    assert len(layers) == 2
    assert layers[0]["terrain.layer_color"].value == "COLOR_A.TGA"
    assert layers[1]["terrain.layer_color"].value == "COLOR_B.TGA"
    assert layers[0]["terrain.layer_normal"].state == "absent"
    assert layers[1]["terrain.layer_normal"].state == "value"
    assert layers[1]["terrain.layer_normal"].value == "NORMAL_B.TGA"


def test_show_lists_every_registry_field_and_expands_env_index():
    data = wrapped_env_map(
        env_record_body(mini(0x11, b"\x00\x00\xa0\x42")))

    fields = _view(data, kind="land").show()["fields"]

    assert set(ted_fields.REGISTRY) <= {field["name"] for field in fields}
    fog = [field for field in fields if field["name"] == "env.fog_start"]
    assert len(fog) == 1
    assert fog[0]["env"] == 0
    assert fog[0]["read"]["state"] == "value"


def test_show_empty_env_roster_emits_plain_env_field_entry():
    fields = _view(wrapped_map(), kind="land").show()["fields"]

    fog = [field for field in fields if field["name"] == "env.fog_start"]
    assert len(fog) == 1
    assert "env" not in fog[0]
    assert fog[0]["read"]["state"] == "absent"


def test_show_space_tags_land_field_without_suppressing_read():
    data = wrapped_env_map(
        env_record_body(mini(0x11, b"\x00\x00\xa0\x42")))

    shown = _view(data, kind="space").show()
    fog = next(field for field in shown["fields"]
               if field["name"] == "env.fog_start")

    assert shown["kind"] == "space"
    assert fog["grade_limited"] is True
    assert fog["read"]["state"] == "value"


def test_show_unknown_tags_non_both_but_not_map_name():
    payload = "NAME".encode("utf-16-le") + b"\x00\x00"
    data = file(
        properties_chunk(mini(0x08, payload)),
        wrapped_env_map(env_record_body(mini(0x11, b"\x00\x00\xa0\x42"))),
    )

    fields = _view(data, kind="Unknown").show()["fields"]

    assert all(
        field["grade_limited"] is True
        for field in fields
        if ted_fields.REGISTRY[field["name"]].applicability != "both"
    )
    map_name = next(field for field in fields if field["name"] == "map.name")
    assert map_name["grade_limited"] is False


def test_show_land_does_not_limit_land_fields():
    data = wrapped_env_map(
        env_record_body(mini(0x11, b"\x00\x00\xa0\x42")))

    fields = _view(data, kind="land").show()["fields"]

    assert all(
        field["grade_limited"] is False
        for field in fields
        if ted_fields.REGISTRY[field["name"]].applicability == "land"
    )
