import hashlib
import struct
from dataclasses import replace

import pytest

from eaw_formats import ted_fields
from eaw_formats.ted_format import ChunkBody, Degradation, parse
from eaw_formats.ted_views import FieldRead, MapView, path_str
from ted_fixtures import (
    chunk,
    env_record_body,
    file,
    mini,
    object_map,
    object_record,
    properties_chunk,
    space_map,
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
    assert MapView(ted).get("terrain.water_bump_high").state == "unknown"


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


@pytest.mark.parametrize("name,value", [
    ("owner", 0), ("health", 0.1), ("enable_level", 2),
    ("ai_usable", 0), ("spawns_garrisons", 1), ("render_flags", 2),
])
def test_get_object_panel_field_by_objectid_target(name, value):
    data = object_map(
        object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0),
                      panel_fields={}),
        object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0),
                      panel_fields={name: value}),
    )
    view = _view(data, kind="land")
    result = view.get("object." + name, target={"objectid": 1002})

    assert result.state == "value"
    assert result.value == pytest.approx(value)
    assert view.get("object." + name).state == "ambiguous"


@pytest.mark.parametrize("name,value", [
    ("owner", 12), ("health", 1.5), ("health", float("nan")),
])
def test_get_object_panel_range_violation_is_codec_invalid(name, value):
    data = object_map(object_record(
        1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0),
        panel_fields={name: value}))
    result = _view(data, kind="land").get(
        "object." + name, target={"objectid": 1001})

    assert result.state == "ambiguous"
    assert result.ambiguous_kind == "codec-invalid"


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
        "terrain.water_bump_high",
        "terrain.water_bump_low",
        "terrain.water_texture_2",
    }
    assert all(read.state == "absent" for read in reads.values())


def test_layer_strings_are_keyed_by_field_name():
    layers = _view(wrapped_map()).layer_strings()

    assert len(layers) == 1
    assert layers[0]["terrain.layer_color"].value == "GRASS.TGA"
    assert layers[0]["terrain.layer_normal"].value == "GRASSN.TGA"


def test_layer_strings_address_missing_minis_by_layer_node():
    layer_a = chunk(0x03, mini(0x0C, b"COLOR_A.TGA\x00"))
    layer_b = chunk(
        0x03,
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
    # env.wind_speed stayed land-only through the q-series applicability
    # audit (no tprops on space maps); env.fog_start flipped to "both".
    data = wrapped_env_map(
        env_record_body(mini(0x2C, b"\x00\x00\xa0\x42")))

    shown = _view(data, kind="space").show()
    wind = next(field for field in shown["fields"]
                if field["name"] == "env.wind_speed")

    assert shown["kind"] == "space"
    assert wind["grade_limited"] is True
    assert wind["read"]["state"] == "value"


def test_s_move_space_object_transforms_are_not_grade_limited():
    data = space_map(object_record(
        40328, 0xBB, (100.0, 200.0, -400.0), (0.0, 0.0, 90.0)))
    view = _view(data, kind="space")
    fields = {field["name"]: field for field in view.show()["fields"]}
    for name, value in (("object.position", (100.0, 200.0, -400.0)),
                        ("object.rotation", (0.0, 0.0, 90.0))):
        assert fields[name]["grade_limited"] is False
        assert view.get(name, target={"objectid": 40328}).value == value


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


# verification criteria grid fixtures ------------------------------------------------------

_HEIGHT_GRID = struct.pack("<4f", 0.0, 1.5, -2.0, 500.0)
_PASSABILITY_GRID = struct.pack("<4I", 0, 1, 2, 4)


def _grid_spec(name, placement, *, anchor_depth, rel_path, codec,
               codec_name):
    return ted_fields.FieldSpec(
        name=name,
        paths=(ted_fields.PlacementSpec(
            placement, False, "chunks:body wrapper (0x01)", "cited"),),
        mini_id=None,
        codec=codec,
        codec_name=codec_name,
        constraints={},
        payload_lengths=4,
        candidate_codecs=(),
        distribution="synthetic",
        fixing_experiment=(),
        applicability="land",
        access="read-only",
        concomitants=(),
        grade="cited",
        evidence=("spec:3a",),
        context=(
            {"name": "nx", "anchor_depth": anchor_depth,
             "rel_path": rel_path, "mini_id": 0x0, "codec_name": "u32"},
            {"name": "ny", "anchor_depth": anchor_depth,
             "rel_path": rel_path, "mini_id": 0x1, "codec_name": "u32"},
        ),
        layout={"fast_axis_mini": None, "x_axis_storage": "fast",
                "y_axis_storage": "slow", "x_reversed": False,
                "y_reversed": False},
    )


@pytest.fixture
def grid_rows(monkeypatch):
    """Install only the two synthetic chunk-payload rows for each test."""
    monkeypatch.setitem(
        ted_fields.REGISTRY,
        "test.height",
        _grid_spec(
            "test.height",
            (("c", 0x01), ("c", 0x101), ("c", 0x05)),
            anchor_depth=2,
            rel_path=(("c", 0x00),),
            codec=ted_fields.grid_f32,
            codec_name="grid_f32",
        ),
    )
    monkeypatch.setitem(
        ted_fields.REGISTRY,
        "test.passability",
        _grid_spec(
            "test.passability",
            (("c", 0x01), ("c", 0x10A)),
            anchor_depth=1,
            rel_path=(("c", 0x101), ("c", 0x00)),
            codec=ted_fields.grid_u32,
            codec_name="grid_u32",
        ),
    )


def _props_body(*, nx=2, ny=2, omit_nx=False, omit_ny=False, duplicate_nx=False,
                duplicate_ny=False, invalid_nx=False, invalid_ny=False):
    nx_payload = b"\x01\x02\x03" if invalid_nx else struct.pack("<I", nx)
    ny_payload = b"\x04\x05\x06" if invalid_ny else struct.pack("<I", ny)
    minis = []
    if not omit_nx:
        minis.append(mini(0x0, nx_payload))
        if duplicate_nx:
            minis.append(mini(0x0, nx_payload))
    if not omit_ny:
        minis.append(mini(0x1, ny_payload))
        if duplicate_ny:
            minis.append(mini(0x1, ny_payload))
    return b"".join(minis)


def _grid_fixture(*, include_height=True, include_passability=True,
                  nx=2, ny=2,
                  omit_context_intermediate=False, omit_props=False,
                  degraded_props=False,
                  duplicate_props=False, omit_nx=False, omit_ny=False,
                  duplicate_nx=False, duplicate_ny=False,
                  invalid_nx=False, invalid_ny=False,
                  height_grid_payloads=None, passability_payloads=None,
                  extra_height_grid_payloads=(),
                  wrong_grid_length=False, degraded_paths=(),
                  decoy_c101=False, pass_decoy_root=False):
    props = (b"\xff" if (omit_props or degraded_props) else _props_body(
        nx=nx, ny=ny,
        omit_nx=omit_nx, omit_ny=omit_ny, duplicate_nx=duplicate_nx,
        duplicate_ny=duplicate_ny, invalid_nx=invalid_nx,
        invalid_ny=invalid_ny))
    props_chunks = [] if omit_props else [chunk(0x00, props)]
    if duplicate_props:
        props_chunks.append(chunk(0x00, props))

    if height_grid_payloads is None:
        height_grid_payloads = (_HEIGHT_GRID,)
    if passability_payloads is None:
        passability_payloads = (_PASSABILITY_GRID,)
    if wrong_grid_length:
        height_grid_payloads = (b"\x00" * 15,)

    def c101(*, use_decoy=False, include_grid=True):
        body = []
        if use_decoy:
            body.append(chunk(0x00, mini(0x0, struct.pack("<I", 9))
                              + mini(0x1, struct.pack("<I", 9))))
        else:
            body.extend(props_chunks)
            if include_grid and include_height:
                body.extend(chunk(0x05, payload)
                            for payload in height_grid_payloads)
                body.extend(chunk(0x06, payload)
                            for payload in extra_height_grid_payloads)
        return chunk(0x101, b"".join(body))

    def root():
        children = []
        if (not omit_context_intermediate
                and (include_height or include_passability or decoy_c101)):
            if decoy_c101:
                children.append(c101(use_decoy=True))
            children.append(c101())
        if include_passability:
            children.extend(chunk(0x10A, payload)
                            for payload in passability_payloads)
        return chunk(0x01, b"".join(children))

    main = root()
    roots = []
    if pass_decoy_root:
        roots.append(chunk(0x01, chunk(
            0x101,
            chunk(0x00, mini(0x0, struct.pack("<I", 9))
                  + mini(0x1, struct.pack("<I", 9))))))
    roots.append(main)
    ted = parse(file(*roots))
    for path in degraded_paths:
        ted.degradations.append(Degradation(path, 0))
    return ted


def _grid_view(**kwargs):
    return MapView(_grid_fixture(**kwargs), kind="land")


def _bounded(payload):
    return {"sha256": hashlib.sha256(payload).hexdigest(),
            "length": len(payload)}


class TestGridReads:
    def test_absent_on_nonterrain_map(self, grid_rows):
        read = _grid_view(include_height=False, include_passability=False).get(
            "test.height")
        assert read.state == "absent"
        assert read.value is None
        assert read.ambiguous_kind is None
        assert read.context is None
        assert read.to_json() == {"state": "absent"}

    def test_blocked_before_chunk_occurrence_counting(self, grid_rows,
                                                      monkeypatch):
        row = ted_fields.REGISTRY["test.height"]
        monkeypatch.setitem(
            ted_fields.REGISTRY,
            "test.height",
            replace(row, access="blocked"),
        )
        read = _grid_view(
            include_passability=False,
            height_grid_payloads=(_HEIGHT_GRID, _HEIGHT_GRID),
        ).get("test.height")

        assert read.state == "unknown"
        assert read.value is None
        assert read.ambiguous_kind is None
        assert read.context is None
        assert read.to_json() == {"state": "unknown"}

    def test_multiple_placements_chunk_payload(self, grid_rows, monkeypatch):
        alternate_payload = struct.pack("<4f", 10.0, 11.0, 12.0, 13.0)
        row = ted_fields.REGISTRY["test.height"]
        alternate_placement = ted_fields.PlacementSpec(
            (("c", 0x01), ("c", 0x101), ("c", 0x06)),
            False, "chunks:body wrapper (0x01)", "cited")
        monkeypatch.setitem(
            ted_fields.REGISTRY,
            "test.multiple",
            replace(row, name="test.multiple",
                    paths=row.paths + (alternate_placement,)),
        )
        read = _grid_view(
            include_passability=False,
            extra_height_grid_payloads=(alternate_payload,),
        ).get("test.multiple")

        expected_occurrences = [
            {"path": "c:1:0/c:257:0/c:5:0",
             "raw_bytes": _bounded(_HEIGHT_GRID)},
            {"path": "c:1:0/c:257:0/c:6:0",
             "raw_bytes": _bounded(alternate_payload)},
        ]
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "multiple-placements"
        assert read.value is None
        assert read.raw_bytes is None
        assert read.context is None
        assert read.to_json() == {
            "state": "ambiguous",
            "ambiguous_kind": "multiple-placements",
            "occurrences": expected_occurrences,
        }

    def test_grid_element_codec_invalid(self, grid_rows):
        payload = struct.pack("<4f", 0.0, float("nan"), -2.0, 500.0)
        read = _grid_view(
            include_passability=False,
            height_grid_payloads=(payload,),
        ).get("test.height")

        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "codec-invalid"
        assert read.value is None
        assert read.raw_bytes == _bounded(payload)
        assert read.context is None
        assert read.to_json() == {
            "state": "ambiguous",
            "ambiguous_kind": "codec-invalid",
            "raw_bytes": _bounded(payload),
        }

    def test_value_flat_and_bounded_json(self, grid_rows):
        read = _grid_view(include_passability=False).get("test.height")
        expected_value = {"nx": 2, "ny": 2,
                          "elements": [0.0, 1.5, -2.0, 500.0]}
        expected_raw = _bounded(_HEIGHT_GRID)
        assert read.state == "value"
        assert read.value == expected_value
        assert read.raw_bytes == expected_raw
        assert read.ambiguous_kind is None
        assert read.context is None
        assert read.to_json() == {
            "state": "value", "value": expected_value,
            "raw_bytes": expected_raw,
        }

    def test_degraded_placement_unknown(self, grid_rows):
        path = (("c", 0x01), ("c", 0x101), ("c", 0x05))
        read = _grid_view(include_passability=False,
                          degraded_paths=(path,)).get("test.height")
        assert read.state == "unknown"
        assert read.value is None
        assert read.ambiguous_kind is None
        assert read.context is None
        assert read.to_json() == {"state": "unknown"}

    def test_degraded_context_unknown(self, grid_rows):
        read = _grid_view(include_passability=False,
                          degraded_props=True).get("test.height")
        assert read.state == "unknown"
        assert read.value is None
        assert read.ambiguous_kind is None
        assert read.context is None
        assert read.to_json() == {"state": "unknown"}

    def test_duplicate_grid_chunk(self, grid_rows):
        read = _grid_view(include_passability=False,
                          height_grid_payloads=(_HEIGHT_GRID, _HEIGHT_GRID)
                          ).get("test.height")
        expected_occurrences = [
            {"path": "c:1:0/c:257:0/c:5:0",
             "raw_bytes": _bounded(_HEIGHT_GRID)},
            {"path": "c:1:0/c:257:0/c:5:1",
             "raw_bytes": _bounded(_HEIGHT_GRID)},
        ]
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "duplicate-target"
        assert read.value is None
        assert read.context is None
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "duplicate-target",
            "occurrences": expected_occurrences,
        }

    def test_context_missing_mini(self, grid_rows):
        read = _grid_view(include_passability=False, omit_nx=True).get(
            "test.height")
        context = {
            "name": "nx", "mini_id": 0,
            "intended_path": "c:1:0/c:257:0/c:0:0/m:0:0",
            "resolved_prefix": "c:1:0/c:257:0/c:0:0",
        }
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "context-missing"
        assert read.value is None
        assert read.raw_bytes is None
        assert read.context == context
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "context-missing",
            "context": context,
        }

    def test_context_missing_intermediate(self, grid_rows):
        read = _grid_view(include_height=False, omit_context_intermediate=True
                          ).get("test.passability")
        context = {
            "name": "nx", "mini_id": 0,
            "intended_path": "c:1:0/c:257:0/c:0:0/m:0:0",
            "resolved_prefix": "c:1:0",
        }
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "context-missing"
        assert read.value is None
        assert read.raw_bytes is None
        assert read.context == context
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "context-missing",
            "context": context,
        }

    def test_context_invalid(self, grid_rows):
        invalid = b"\x01\x02\x03"
        read = _grid_view(include_passability=False, invalid_nx=True).get(
            "test.height")
        context = {
            "name": "nx", "mini_id": 0,
            "intended_path": "c:1:0/c:257:0/c:0:0/m:0:0",
            "resolved_prefix": "c:1:0/c:257:0/c:0:0/m:0:0",
        }
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "context-invalid"
        assert read.value is None
        assert read.raw_bytes == invalid
        assert read.context == context
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "context-invalid",
            "context": context, "raw_bytes": "010203",
        }

    def test_context_duplicate_chunk_occurrences_bounded(self, grid_rows):
        props = _props_body()
        read = _grid_view(include_passability=False,
                          duplicate_props=True).get("test.height")
        context = {
            "name": "nx", "mini_id": 0,
            "intended_path": "c:1:0/c:257:0/c:0:0/m:0:0",
            "resolved_prefix": "c:1:0/c:257:0",
        }
        expected_occurrences = [
            {"path": "c:1:0/c:257:0/c:0:0", "raw_bytes": _bounded(props)},
            {"path": "c:1:0/c:257:0/c:0:1", "raw_bytes": _bounded(props)},
        ]
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "context-duplicate"
        assert read.value is None
        assert read.raw_bytes is None
        assert read.context == context
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "context-duplicate",
            "context": context, "occurrences": expected_occurrences,
        }

    def test_context_duplicate_mini_occurrences_inline_hex(self, grid_rows):
        # Direct duplicated context MINI: nx resolves first (declaration
        # order), then ny hits two m:0x1 minis. Unlike the chunk-duplicate
        # case, the occurrences carry the mini payloads as INLINE HEX, not
        # bounded {sha256, length} dicts.
        read = _grid_view(include_passability=False,
                          duplicate_ny=True).get("test.height")
        context = {
            "name": "ny", "mini_id": 1,
            "intended_path": "c:1:0/c:257:0/c:0:0/m:1:0",
            "resolved_prefix": "c:1:0/c:257:0/c:0:0",
        }
        ny_payload = struct.pack("<I", 2)
        expected_occurrences = [
            {"path": "c:1:0/c:257:0/c:0:0/m:1:0",
             "raw_bytes": ny_payload.hex()},
            {"path": "c:1:0/c:257:0/c:0:0/m:1:1",
             "raw_bytes": ny_payload.hex()},
        ]
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "context-duplicate"
        assert read.value is None
        assert read.raw_bytes is None
        assert read.context == context
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "context-duplicate",
            "context": context, "occurrences": expected_occurrences,
        }

    def test_mixed_failure_first_wins(self, grid_rows):
        read = _grid_view(include_passability=False, omit_nx=True,
                          duplicate_ny=True).get("test.height")
        context = {
            "name": "nx", "mini_id": 0,
            "intended_path": "c:1:0/c:257:0/c:0:0/m:0:0",
            "resolved_prefix": "c:1:0/c:257:0/c:0:0",
        }
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "context-missing"
        assert read.value is None
        assert read.context == context
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "context-missing",
            "context": context,
        }

    def test_mixed_failure_invalid_beats_missing(self, grid_rows):
        read = _grid_view(include_passability=False, invalid_nx=True,
                          omit_ny=True).get("test.height")
        context = {
            "name": "nx", "mini_id": 0,
            "intended_path": "c:1:0/c:257:0/c:0:0/m:0:0",
            "resolved_prefix": "c:1:0/c:257:0/c:0:0/m:0:0",
        }
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "context-invalid"
        assert read.value is None
        assert read.raw_bytes == b"\x01\x02\x03"
        assert read.context == context
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "context-invalid",
            "context": context, "raw_bytes": "010203",
        }

    def test_anchor_correlation_uses_matched_instance(self, grid_rows):
        height = _grid_view(include_passability=False, decoy_c101=True).get(
            "test.height")
        passability = _grid_view(include_height=False,
                                  pass_decoy_root=True).get(
                                      "test.passability")
        expected_height = {"nx": 2, "ny": 2,
                           "elements": [0.0, 1.5, -2.0, 500.0]}
        expected_passability = {"nx": 2, "ny": 2,
                                "elements": [0, 1, 2, 4]}
        assert height.state == "value"
        assert height.value == expected_height
        assert height.ambiguous_kind is None
        assert height.to_json() == {
            "state": "value", "value": expected_height,
            "raw_bytes": _bounded(_HEIGHT_GRID),
        }
        assert passability.state == "value"
        assert passability.value == expected_passability
        assert passability.ambiguous_kind is None
        assert passability.to_json() == {
            "state": "value", "value": expected_passability,
            "raw_bytes": _bounded(_PASSABILITY_GRID),
        }

    def test_length_law_codec_invalid_bounded(self, grid_rows):
        payload = b"\x00" * 15
        read = _grid_view(include_passability=False,
                          wrong_grid_length=True).get("test.height")
        assert read.state == "ambiguous"
        assert read.ambiguous_kind == "codec-invalid"
        assert read.value is None
        assert read.raw_bytes == _bounded(payload)
        assert read.context is None
        assert read.to_json() == {
            "state": "ambiguous", "ambiguous_kind": "codec-invalid",
            "raw_bytes": _bounded(payload),
        }


class TestAddressedReads:
    def test_at_identity_layout(self, grid_rows, monkeypatch):
        elements = tuple(float(i) for i in range(6))
        payload = struct.pack("<6f", *elements)
        row = ted_fields.REGISTRY["test.height"]
        monkeypatch.setitem(
            ted_fields.REGISTRY,
            "test.height",
            replace(row, layout={
                "fast_axis_mini": 0, "x_axis_storage": "fast",
                "y_axis_storage": "slow", "x_reversed": False,
                "y_reversed": False}),
        )
        read = _grid_view(nx=3, ny=2, include_passability=False,
                          height_grid_payloads=(payload,)).get(
                              "test.height", at=(2, 1))

        assert read.to_json() == {
            "state": "value", "value": elements[5],
            "at": {"x": 2, "y": 1, "index": 5, "byte_offset": 20},
            "raw_bytes": payload[20:24].hex(),
        }

    def test_at_reversed_y(self, grid_rows):
        payload = struct.pack("<6f", *(float(i) for i in range(6)))
        row = ted_fields.REGISTRY["test.height"]
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setitem(
                ted_fields.REGISTRY,
                "test.height",
                replace(row, layout={
                    "fast_axis_mini": 0, "x_axis_storage": "fast",
                    "y_axis_storage": "slow", "x_reversed": False,
                    "y_reversed": True}),
            )
            read = _grid_view(nx=3, ny=2, include_passability=False,
                              height_grid_payloads=(payload,)).get(
                                  "test.height", at=(0, 0))

        assert read.value == 3.0
        assert read.to_json()["at"] == {
            "x": 0, "y": 0, "index": 3, "byte_offset": 12}
        assert read.to_json()["raw_bytes"] == payload[12:16].hex()

    def test_at_reversed_x(self, grid_rows):
        payload = struct.pack("<6f", *(float(i) for i in range(6)))
        row = ted_fields.REGISTRY["test.height"]
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setitem(
                ted_fields.REGISTRY,
                "test.height",
                replace(row, layout={
                    "fast_axis_mini": 0, "x_axis_storage": "fast",
                    "y_axis_storage": "slow", "x_reversed": True,
                    "y_reversed": False}),
            )
            read = _grid_view(nx=3, ny=2, include_passability=False,
                              height_grid_payloads=(payload,)).get(
                                  "test.height", at=(0, 0))

        assert read.value == 2.0
        assert read.to_json()["at"] == {
            "x": 0, "y": 0, "index": 2, "byte_offset": 8}
        assert read.to_json()["raw_bytes"] == payload[8:12].hex()

    def test_at_square_null_binding(self, grid_rows):
        read = _grid_view(include_passability=False).get(
            "test.height", at=(1, 1))

        assert read.to_json() == {
            "state": "value", "value": 500.0,
            "at": {"x": 1, "y": 1, "index": 3, "byte_offset": 12},
            "raw_bytes": _HEIGHT_GRID[12:16].hex(),
        }

    def test_at_refusals(self, grid_rows, monkeypatch):
        row = ted_fields.REGISTRY["test.height"]
        monkeypatch.setitem(
            ted_fields.REGISTRY,
            "test.narrowed",
            replace(row, name="test.narrowed"),
        )
        payload = struct.pack("<6f", *(float(i) for i in range(6)))
        view = _grid_view(nx=3, ny=2, include_passability=False,
                          height_grid_payloads=(payload,))

        with pytest.raises(ValueError):
            view.get("test.height", at=(3, 0))
        with pytest.raises(ValueError):
            view.get("env.sun_intensity", at=(0, 0))
        with pytest.raises(ValueError):
            view.get("test.narrowed", at=(0, 0))
