"""Registry settings over the existing kernel's synthetic fixture grammar."""

import math
import struct
import sys

import numpy as np
import pytest

from tededit import brushes, fields, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument, SaveRefused
from test_document_save import make_map

try:
    tools = kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)
sys.path.insert(0, str(tools / "tests"))
import ted_fixtures as fx


def initial_payload(spec):
    """Independent fixture encoding; production never packs field bytes."""
    codec = spec.codec_name
    if codec.startswith("f32"):
        return struct.pack("<f", max(0.25, spec.constraints.get("range", (0, 1))[0]))
    if codec.startswith("vec3"):
        return struct.pack("<3f", .25, .5, .75)
    if codec == "u8":
        return b"\x00"
    if codec in ("u32", "u32_enum"):
        # Render Mode Water (1), the common case: mode None labels every
        # water field Unused and makes it inert (Decision 11, F27).
        return struct.pack("<I", 1 if spec.name == "terrain.water_render_mode" else 0)
    if codec == "utf16z":
        return "Fixture".encode("utf-16-le") + b"\x00\x00"
    return b"FIXTURE\x00"


@pytest.fixture
def settings_map(tmp_path):
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    grouped = {}
    for spec in registry.values():
        if spec.name.startswith("object.") or spec.codec_name.startswith("grid_") or spec.applicability == "space":
            continue
        placement = spec.paths[0]
        if spec.mini_id is not None:
            grouped.setdefault(placement.path, {})[spec.mini_id] = initial_payload(spec)

    def minis(path):
        return b"".join(fx.mini(i, value) for i, value in grouped[path].items())

    header_path = (("c", 0),)
    grouped[header_path].update({0: struct.pack("<I", 513), 1: struct.pack("<I", 1),
                                4: struct.pack("<I", 1)})
    props_path = (("c", 1), ("c", 0x101), ("c", 0))
    grouped[props_path].update({0: struct.pack("<I", 4), 1: struct.pack("<I", 4),
                              4: struct.pack("<I", 16), 5: struct.pack("<I", 64),
                              0xF: struct.pack("<f", .25), 0x10: struct.pack("<3f", .25, 0, 0)})
    layer_path = (("c", 1), ("c", 0x101), ("c", 2), ("c", 3))
    layers = fx.chunk(2, fx.chunk(3, minis(layer_path)) * 64)
    bank = bytes.fromhex("cd5ba40a18000000") + b"".join(
        fx.mini(i, struct.pack("<f", .25)) for i in range(4))
    grid = fx.chunk(0x101, fx.chunk(0, minis(props_path)) + layers
                    + fx.chunk(5, struct.pack("<16I", *([0] * 16)))
                    + fx.chunk(7, bank) + fx.chunk(8, bank))
    env_path = (("c", 1), ("c", 0x100), ("c", 4), ("c", 6))
    env = fx.chunk(0x100, fx.env_body(minis(env_path), minis(env_path), global_37=fx.fog_blob()))
    camera = fx.chunk(0x10C, fx.camera_stream())
    bounds = fx.land_bounds()
    raw = fx.properties_chunk(minis(header_path)) + fx.land_map(
        fx.modern_object_record(11, 1234, (20, 20, 0), (0, 0, 0)), grid=grid,
        extra_terrain=fx.passability_chunk([1] * 16) + env + camera + bounds)[14:]
    # land_map's first root is its 14-byte kind_header; replace it with
    # the complete independent properties fixture assembled above.
    path = tmp_path / "settings.ted"
    path.write_bytes(raw)
    return MapDocument(path), raw


def test_adapter_kind_exclusions_targets_and_known_read(settings_map):
    doc, _ = settings_map
    rows = fields.list_fields(doc)
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    assert {f.name for f in rows} == {
        s.name for s in registry.values() if s.applicability in ("land", "both")
        and not s.name.startswith("object.") and not s.codec_name.startswith("grid_")}
    by_name = {f.name: f for f in rows}
    assert by_name["env.sun_z"].targets == ({"env": 0}, {"env": 1})
    assert by_name["terrain.layer_color"].targets == tuple({"slot": i} for i in range(64))
    assert fields.read_value(doc, "camera.pitch", None) == 50
    assert fields.read_value(doc, "env.sun_z", {"env": 1}) == math.degrees(.25)
    assert fields.read_field(doc, "env.name", {"env": 0}).state == "value"
    space = MapDocument.from_bytes(fx.space_map(), "memory.ted")
    names = {f.name for f in fields.list_fields(space)}
    assert "map.space_playable_min" in names and "map.playable_min" not in names
    assert "env.sun_z" in names and "env.weather" not in names
    assert not any(name.startswith("terrain.") for name in names)


@pytest.fixture
def space_settings_map(tmp_path):
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    env = b"".join(fx.mini(spec.mini_id, initial_payload(spec))
                   for spec in registry.values()
                   if spec.name.startswith("env.")
                   and spec.mini_id is not None)
    raw = fx.space_map(extra_c1=fx.chunk(0x100, fx.env_body(env, env, global_37=fx.fog_blob())))
    name = registry["map.name"]
    # Add a present map-name mini using the kernel's fixture grammar.
    replacement = fx.properties_chunk(
        fx.mini(1, struct.pack("<I", 2)),
        fx.mini(0x10, struct.pack("<f", 10000.)),
        fx.mini(0x11, struct.pack("<f", 10000.)),
        fx.mini(name.mini_id, initial_payload(name)))
    raw = replacement + raw[len(fx.space_header()):]
    path = tmp_path / "space-settings.ted"
    path.write_bytes(raw)
    return MapDocument(path), raw


def test_space_settings_undo_redo_save_readback(space_settings_map, monkeypatch):
    doc, raw = space_settings_map
    assert doc.settings_editable and doc.objects_editable and not doc.editable
    calls = []
    edit = kernel.import_kernel_module("ted_edit")
    apply = edit.apply_edits
    def record(before, ops, kind):
        calls.append((tuple(op.field_name for op in ops), kind))
        return apply(before, ops, kind=kind)
    monkeypatch.setattr(edit, "apply_edits", record)
    m = kernel._modules()
    def terrain_write(*args, **kwargs):
        pytest.fail("Space settings save called a terrain writer")
    for module, name in ((m.terrain, "write_height_grid"), (m.terrain, "write_layer_indices"),
                         (m.passability, "write_passability_grid"), (m.rotate, "compute_terrain_shadows")):
        monkeypatch.setattr(module, name, terrain_write)
    initial = fields.read_value(doc, "env.sun_diffuse", {"env": 1})
    assert doc.set_field("env.sun_diffuse", {"env": 1}, (.1, .2, .3))
    assert doc.set_field("map.name", None, "Space settings")
    expected = fields.read_value(doc, "env.sun_diffuse", {"env": 1})
    assert doc.undo() and fields.read_value(doc, "map.name") == "Fixture"
    assert doc.undo() and doc.preview_bytes == raw and not doc.dirty
    assert doc.redo() and doc.redo()
    calls.clear()
    result = doc.save()
    assert calls == [(("env.sun_diffuse",), "space"), (("map.name",), "space")]
    assert result.written and result.field_operations == 2 and result.changed_planes == ()
    assert result.backup_path.read_bytes() == raw and not doc.dirty
    reopened = MapDocument(doc.path)
    assert fields.read_value(reopened, "env.sun_diffuse", {"env": 1}) == expected
    assert fields.read_value(reopened, "env.sun_diffuse", {"env": 0}) == initial
    assert fields.read_value(reopened, "map.name") == "Space settings"
    assert doc.undo() and doc.dirty and doc.redo() and not doc.dirty
    assert doc.undo() and doc.undo()
    assert doc.save().written
    assert fields.read_value(MapDocument(doc.path), "map.name") == "Fixture"
    assert fields.read_value(MapDocument(doc.path), "env.sun_diffuse", {"env": 1}) == initial


@pytest.mark.parametrize("name,target,value,category", [
    ("env.weather", {"env": 0}, 0, "FieldInapplicable"),
    ("env.name", {"env": 0}, "Changed", "FieldReadOnly"),
])
def test_space_settings_refusal_preserves_redo(space_settings_map, name, target, value, category):
    doc, raw = space_settings_map
    doc.set_field("map.name", None, "Changed")
    doc.undo()
    before = doc._object_snapshot()
    with pytest.raises(kernel.WriteRefusal) as refused:
        doc.set_field(name, target, value)
    assert refused.value.error_class == category
    assert doc._object_snapshot() == before and doc.preview_bytes == raw
    assert not doc.history.labels and doc.history.can_redo and doc.history.stroke is None
    assert not doc.dirty and doc.path.read_bytes() == raw


def test_space_settings_require_readable_objects(tmp_path):
    doc = MapDocument.from_bytes(fx.space_map(fx.chunk(0x44C, b"bad")), tmp_path / "broken.ted")
    before = doc._object_snapshot()
    assert not doc.settings_editable
    with pytest.raises(kernel.WriteRefusal, match="unavailable"):
        doc.set_field("map.name", None, "Changed")
    assert doc._object_snapshot() == before and not doc.history.labels


def test_space_settings_save_rechecks_registry_before_install(space_settings_map, monkeypatch):
    from dataclasses import replace
    doc, raw = space_settings_map
    doc.set_field("env.sun_diffuse", {"env": 0}, (.1, .2, .3))
    before = doc._object_snapshot()
    labels = doc.history.labels
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    monkeypatch.setitem(registry, "env.sun_diffuse",
                        replace(registry["env.sun_diffuse"], applicability="land"))
    with pytest.raises(SaveRefused, match="FieldInapplicable"):
        doc.save()
    assert doc.path.read_bytes() == raw and doc.original_bytes == raw
    assert doc._object_snapshot() == before and doc.history.labels == labels and doc.dirty


CASES = [
    ("camera.pitch", None, 73.125),
    ("env.dome1_tilt", {"env": 1}, -37.25),
    ("env.sun_z", {"env": 1}, 123.456),
    ("camera.target", None, (11.5, 22.25, -3.75)),
    ("env.sun_diffuse", {"env": 1}, (.1, .2, .3)),
    ("map.custom", None, 1),
    ("map.num_players", None, 0xFFFFFFFF),
    ("map.faction_owner", None, "Empire"),
    ("env.cloud_texture", {"env": 1}, "NEW_CLOUD"),
    ("env.skydome_secondary", {"env": 1}, None),
    ("terrain.layer_color", {"slot": 1}, "Grass"),
    ("map.name", None, "Map \u03a9 \U0001f30d"),
    ("map.playable_max", None, (100., 200., 0.)),
    ("terrain.bump_scroll_direction", None, -84.12345),
]


@pytest.mark.parametrize("name,target,value", CASES)
def test_codec_edit_save_reopen_undo_redo(settings_map, name, target, value):
    doc, raw = settings_map
    initial = fields.read_field(doc, name, target).to_json()
    assert doc.set_field(name, target, value)
    expected = fields.read_field(doc, name, target).to_json()
    assert doc.dirty and len(doc.history.labels) == 1 and doc.path.read_bytes() == raw
    assert doc.undo() and not doc.dirty and doc.preview_bytes == raw
    assert fields.read_field(doc, name, target).to_json() == initial
    assert doc.redo() and fields.read_field(doc, name, target).to_json() == expected
    result = doc.save()
    assert result.field_operations == 1 and result.backup_path.read_bytes() == raw
    assert fields.read_field(MapDocument(doc.path), name, target).to_json() == expected
    assert not doc.dirty
    assert doc.undo() and doc.dirty
    assert doc.redo() and not doc.dirty
    doc.undo()
    doc.save()
    assert fields.read_field(MapDocument(doc.path), name, target).to_json() == initial


@pytest.mark.parametrize("name,target,value", [
    ("camera.pitch", None, float("nan")),
    ("terrain.layer_shininess", {"slot": 0}, 257),
    ("map.custom", None, 2),
    ("env.sun_diffuse", {"env": 0}, (0, 0, 1.1)),
    ("map.name", None, "X" * 200),
    ("map.faction_owner", None, "Unknown"),
    ("env.name", {"env": 0}, "New"),
    ("terrain.cloud_texture", None, "New"),
    ("env.sun_z", {"env": 999}, 90),
    ("terrain.layer_color", {"slot": 1}, "Gräss"),
])
def test_refusal_preserves_bytes_history_and_redo(settings_map, name, target, value):
    doc, raw = settings_map
    doc.set_field("camera.pitch", None, 75)
    doc.undo()
    before = doc._object_snapshot()
    with pytest.raises(kernel.import_kernel_module("ted_edit").TedEditError):
        doc.set_field(name, target, value)
    assert doc._object_snapshot() == before and doc.preview_bytes == raw
    assert doc.history.labels == () and doc.history.can_redo
    assert doc.history.stroke is None and not doc.dirty


def test_ordered_field_object_terrain_replay_one_install(settings_map, monkeypatch):
    doc, raw = settings_map
    installs, sequence = [], []
    edit = kernel.import_kernel_module("ted_edit")
    apply = edit.apply_edits
    install = kernel.install_document
    stage_objects = kernel._apply_object_edits
    def record(before, ops, kind="Unknown"):
        sequence.extend(op.field_name if isinstance(op, edit.SetField) else type(op).__name__ for op in ops)
        return apply(before, ops, kind)
    def record_objects(before, tree, ops, kind):
        # Object edits run apply_edits' steps on the cached parse.
        sequence.extend(type(op).__name__ for op in ops)
        return stage_objects(before, tree, ops, kind)
    monkeypatch.setattr(edit, "apply_edits", record)
    monkeypatch.setattr(kernel, "_apply_object_edits", record_objects)
    monkeypatch.setattr(kernel, "install_document", lambda *a, **k: (installs.append(a), install(*a, **k))[1])
    # Settings and dependent terrain edits retain their commit order.
    doc.set_field("terrain.layer_color", {"slot": 1}, "NEW")
    brushes.paint_texture_slot(doc, Brush(radius=30), (20, 20), 1)
    doc.move_object(11, 30, 40)
    doc.set_field("camera.pitch", None, 65)
    doc.rotate_object(11, 90)
    doc.set_field("camera.pitch", None, 70)
    doc.set_field("env.wind_heading", {"env": 0}, 45)
    doc.set_field("env.wind_speed2", {"env": 0}, 12)
    sequence.clear()
    doc.save()
    assert len(installs) == 1
    assert sequence == ["terrain.layer_color", "MoveObject", "camera.pitch", "RotateObject",
                        "camera.pitch", "env.wind_heading", "env.wind_speed2"]
    reopened = MapDocument(doc.path)
    assert reopened.objects == doc.objects
    np.testing.assert_array_equal(reopened.layers, doc.layers)
    assert fields.read_value(reopened, "camera.pitch") == 70
    assert doc.undo() and doc.undo() and doc.undo()
    doc.save()
    assert fields.read_value(MapDocument(doc.path), "camera.pitch") == 65


def test_save_refusal_atomic(settings_map, tmp_path, monkeypatch):
    doc, raw = settings_map
    doc.set_field("camera.pitch", None, 75)
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "apply_edits",
                        lambda *a, **k: (_ for _ in ()).throw(kernel.WriteRefusal("gate", "refused")))
    target = tmp_path / "existing.ted"
    target.write_bytes(b"existing")
    with pytest.raises(SaveRefused, match="gate"):
        doc.save(target)
    assert doc.path.read_bytes() == raw and target.read_bytes() == b"existing"
    assert doc.dirty and not list(tmp_path.glob("*.bak"))


@pytest.mark.parametrize("radians", [.25, -1.234567, 1e-30, 1e20])
def test_radians_api_exact_f32_round_trip(settings_map, radians):
    doc, _ = settings_map
    doc.set_field("env.sun_z", {"env": 0}, math.degrees(radians))
    before = doc.preview_bytes
    degrees = fields.read_value(doc, "env.sun_z", {"env": 0})
    assert not doc.set_field("env.sun_z", {"env": 0}, degrees)
    assert doc.preview_bytes == before


def changed_fixture(doc, path, mini_id, payload, index=0):
    """Mutate only the synthetic fixture, then reopen its new baseline."""
    tree = kernel.import_kernel_module("ted_format").parse(doc.original_bytes)
    node = tree.find_all(path)[index]
    next(mini for mini in node.body.minis if mini.mini_id == mini_id).payload = payload
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path)


def test_all_fixture_settings_have_total_reads(settings_map):
    doc, _ = settings_map
    for spec in fields.list_fields(doc):
        for target in spec.targets:
            assert fields.read_field(doc, spec.name, target).state == "value", (spec.name, target)


def test_empty_slot_named_before_paint_and_undo_after_save(settings_map):
    doc, _ = settings_map
    path = (("c", 1), ("c", 0x101), ("c", 2), ("c", 3))
    doc = changed_fixture(doc, path, 12, b"\x00", index=63)
    assert not doc.layer_names[63]
    doc.set_field("terrain.layer_color", {"slot": 63}, "NEW_TEXTURE")
    brushes.paint_texture_slot(doc, Brush(radius=30), (20, 20), 63)
    doc.save()
    reopened = MapDocument(doc.path)
    assert reopened.layer_names[63] == "NEW_TEXTURE" and np.any(reopened.layers == 63)
    doc.undo()
    doc.undo()
    doc.save()
    reopened = MapDocument(doc.path)
    assert not reopened.layer_names[63] and not np.any(reopened.layers == 63)


def test_same_value_camera_mirror_repair_is_dirty(settings_map):
    doc, _ = settings_map
    doc = changed_fixture(doc, (("c", 1), ("c", 0x10C)), 4, struct.pack("<f", 1))
    assert doc.set_field("camera.distance", None, 460)
    assert doc.dirty and doc.history.labels
    doc.save()
    assert not doc.dirty
    tree = kernel.import_kernel_module("ted_format").parse(doc.path.read_bytes())
    node = tree.find_all((("c", 1), ("c", 0x10C)))[0]
    assert next(m.payload for m in node.body.minis if m.mini_id == 4) == struct.pack("<f", 460)
    assert doc.undo() and doc.dirty


def test_scalar_variant_and_caller_value_mutation(settings_map):
    doc, _ = settings_map
    doc = changed_fixture(doc, (("c", 1), ("c", 0x103)), 6, struct.pack("<f", 250))
    assert fields.read_value(doc, "map.playable_max") == {"form": "scalar", "value": 250}
    value = {"form": "scalar", "value": 300}
    doc.set_field("map.playable_max", None, value)
    value["value"] = 400
    doc.save()
    assert fields.read_value(MapDocument(doc.path), "map.playable_max") == {"form": "scalar", "value": 300}


def test_lighting_retained_on_subsequent_settings_save_and_undo(make_map):
    doc, _ = make_map(5, 5, lighting=True)
    brushes.raise_height(doc, Brush(radius=30, strength=20), (40, 40))
    doc.save(recompute_lighting=True)
    expected = doc.light.copy()
    doc.set_field("env.sun_z", {"env": 0}, 120)
    doc.save()
    np.testing.assert_array_equal(MapDocument(doc.path).light, expected)
    doc.undo()
    doc.undo()
    doc.save()
    np.testing.assert_array_equal(MapDocument(doc.path).light, expected)


@pytest.mark.parametrize("catalog,expected", [
    (None, "new_b"),
    (frozenset({"new_b", "new_bc"}), "new_b"),
    (frozenset({"new_bc", "new_bump"}), "new_bc"),
    (frozenset({"new_bump"}), "new_bump"),
])
def test_layer_color_bump_follows_texture_catalog(settings_map, catalog, expected):
    doc, _ = settings_map
    doc.texture_catalog = catalog
    doc.set_field("terrain.layer_color", {"slot": 1}, "new")
    assert fields.read_value(doc, "terrain.layer_normal", {"slot": 1}) == expected
    doc.save()
    reopened = MapDocument(doc.path)
    assert fields.read_value(reopened, "terrain.layer_color", {"slot": 1}) == "new"
    assert fields.read_value(reopened, "terrain.layer_normal", {"slot": 1}) == expected


def test_layer_color_without_companion_keeps_bump(settings_map):
    doc, _ = settings_map
    before = fields.read_value(doc, "terrain.layer_normal", {"slot": 1})
    doc.texture_catalog = frozenset({"other_b"})
    doc.set_field("terrain.layer_color", {"slot": 1}, "LoneTexture")
    assert fields.read_value(doc, "terrain.layer_color", {"slot": 1}) == "LoneTexture"
    assert fields.read_value(doc, "terrain.layer_normal", {"slot": 1}) == before
    doc.save()
    assert fields.read_value(MapDocument(doc.path), "terrain.layer_normal", {"slot": 1}) == before
