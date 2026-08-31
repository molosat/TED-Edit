"""Typed reads for the 2026-08-29 decode-tail registry promotion: c:0 map
header fields, layer material fields, terrain-props water fields, and the
object identity minis. Synthetic-fixture coverage of the value, absent, and
codec-invalid states plus the layer_materials roster."""
import struct

import pytest

from eaw_formats.ted_format import parse
from eaw_formats.ted_views import MapView
from ted_fixtures import (
    chunk,
    file,
    mini,
    object_map,
    object_record,
    properties_chunk,
)


def _view(data, kind="Unknown"):
    return MapView(parse(data), kind=kind)


def _u32(value):
    return struct.pack("<I", value)


def _f32(value):
    return struct.pack("<f", value)


# --- c:0 map header -------------------------------------------------------

def test_map_header_fields_decode():
    payload_name = "ZED".encode("utf-16-le") + b"\x00\x00"
    data = file(properties_chunk(
        mini(0x02, _u32(6)),
        mini(0x03, _u32(5)),
        mini(0x05, _u32(3)),
        mini(0x06, _u32(2)),
        mini(0x09, payload_name),
        mini(0x0B, b"\x00"),
    ))
    view = _view(data)

    assert view.get("map.num_players").value == 6
    assert view.get("map.levels").value == 5
    # u32_enum reads decode to the UI names since the 2026-08-31 enum
    # promotion (identity index->value; tables from the Map Properties
    # combo dumps).
    assert view.get("map.faction_owner").value == "Branched"
    assert view.get("map.type").value == "Desert"
    assert view.get("map.planet_name").value == "ZED"
    assert view.get("map.custom").value == 0
    assert view.get("map.game_types").state == "absent"


# --- layer material fields ------------------------------------------------

def _layer(minis_: bytes) -> bytes:
    return chunk(0x03, minis_)


def _layer_map(*layers: bytes) -> bytes:
    return file(chunk(0x01, chunk(0x101, chunk(0x02, b"".join(layers)))))


def test_layer_material_fields_decode_per_slot():
    layer0 = _layer(
        mini(0x06, _f32(64.24))
        + mini(0x07, _f32(215.0))
        + mini(0x08, _f32(0.785398))
        + mini(0x0D, b"\x00")
        + mini(0x12, b"\x01")
        + mini(0x14, _u32(3))
        + mini(0x23, b"\x00")
    )
    layer1 = _layer(mini(0x14, _u32(8)) + mini(0x07, _f32(100.0)))
    view = _view(_layer_map(layer0, layer1), kind="land")

    slot0 = {"slot": 0}
    assert view.get("terrain.layer_shininess", target=slot0).value \
        == pytest.approx(64.24)
    assert view.get("terrain.layer_texture_scale", target=slot0).value \
        == pytest.approx(215.0)
    # f32_radians rows surface DEGREES (the editor's unit).
    assert view.get("terrain.layer_z_angle", target=slot0).value \
        == pytest.approx(45.0)
    assert view.get("terrain.layer_lock", target=slot0).value == 0
    assert view.get("terrain.layer_hard_edge", target=slot0).value == 1
    assert view.get("terrain.layer_surface_type", target=slot0).value \
        == "Snow"
    assert view.get("terrain.layer_hole", target=slot0).value == 0

    slot1 = {"slot": 1}
    assert view.get("terrain.layer_surface_type", target=slot1).value \
        == "Lava"
    assert view.get("terrain.layer_shininess", target=slot1).state == "absent"


def test_layer_surface_type_out_of_table_is_codec_invalid():
    view = _view(_layer_map(_layer(mini(0x14, _u32(99)))), kind="land")

    read = view.get("terrain.layer_surface_type", target={"slot": 0})

    assert read.state == "ambiguous"
    assert read.to_json()["ambiguous_kind"] == "codec-invalid"


def test_layer_materials_roster_covers_every_slot():
    view = _view(
        _layer_map(_layer(mini(0x14, _u32(0))), _layer(b"")), kind="land")

    roster = view.layer_materials()

    assert len(roster) == 2
    assert roster[0]["terrain.layer_surface_type"].value == "Default"
    assert roster[1]["terrain.layer_surface_type"].state == "absent"
    assert set(roster[0]) >= {
        "terrain.layer_color", "terrain.layer_texture_scale",
        "terrain.layer_surface_type", "terrain.layer_hole",
    }


# --- terrain-props water fields -------------------------------------------

def _tprops_map(minis_: bytes) -> bytes:
    return file(chunk(0x01, chunk(0x101, chunk(0x00, minis_))))


def test_tprops_water_fields_decode():
    data = _tprops_map(
        mini(0x15, _f32(-200.0))
        + mini(0x17, _f32(0.5))
        + mini(0x20, _f32(0.25))
        + mini(0x0E, b"W_Clouds00.tga\x00")
    )
    view = _view(data, kind="land")

    assert view.get("terrain.water_table_height").value == pytest.approx(-200.0)
    assert view.get("terrain.water_opacity").value == pytest.approx(0.5)
    assert view.get("terrain.water_fallback_opacity").value \
        == pytest.approx(0.25)
    assert view.get("terrain.cloud_texture").value == "W_Clouds00.tga"
    assert view.get("terrain.water_edge_fade_depth").state == "absent"


# --- object identity minis ------------------------------------------------

def test_object_identity_reads_by_objectid():
    data = object_map(
        object_record(1001, 0xC0FFEE, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
        object_record(1002, 0xBEEF, (4.0, 5.0, 6.0), (0.0, 0.0, 0.0)),
    )
    view = _view(data, kind="land")

    assert view.get("object.id", target={"objectid": 1002}).value == 1002
    assert view.get(
        "object.type_crc", target={"objectid": 1002}).value == 0xBEEF


def test_object_identity_without_target_is_ambiguous():
    data = object_map(
        object_record(1001, 0xC0FFEE, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
        object_record(1002, 0xBEEF, (4.0, 5.0, 6.0), (0.0, 0.0, 0.0)),
    )

    read = _view(data, kind="land").get("object.id")

    assert read.state == "ambiguous"
