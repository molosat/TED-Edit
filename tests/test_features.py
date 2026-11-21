"""M4b dynamic evidence gates, ordered replay and snapshot history."""

import importlib.util
import math
import struct
import sys
from dataclasses import replace

import pytest

from tededit import brushes, features, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument, SaveRefused
from tededit.gamedata import GameData, find_game_roots
from test_settings import settings_map

try:
    tools = kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)
sys.path.insert(0, str(tools / "tests"))
import ted_fixtures as fx


def helper(name):
    spec = importlib.util.spec_from_file_location("m4b_kernel_" + name, tools / "tests" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def feature_map(settings_map):
    return build_feature_map(settings_map)


@pytest.fixture
def legacy_feature_map(settings_map):
    """Shipped maps store zone ids and connection targets as 4 bytes."""
    return build_feature_map(settings_map, id_width=4)


def build_feature_map(settings_map, id_width=8):
    doc, raw = settings_map
    fmt = kernel.import_kernel_module("ted_format")
    decals = kernel.import_kernel_module("ted_decals")
    tracks = helper("test_ted_tracks")
    zones = helper("test_ted_hint_zones")
    tree = fmt.parse(raw)
    terrain = tree.find_all((("c", 1), ("c", 0x101)))[0]
    decal = decals.new_decal((20, 40, 0), angle=math.pi/4, scale=(30, 15), picker=(1, 2))
    dbytes = decal.to_bytes() + decals.RawChunk(0xabc, b"opaque-decal").to_bytes()
    tbytes = tracks.track_bytes(extras=True)
    zbytes = zones.zone(zones.properties(1234, "Alpha", [("Base", 2.), ("Retreat", 4.)], id_width=id_width),
                        connections=[(5678, 32)], cells=[(1, 2, 0), (2, 2, 1)], connection_width=id_width)
    for ident, payload in ((6, dbytes), (9, tbytes)):
        terrain.body.children.extend(fmt.parse(fx.chunk(ident, payload, container_bit=True)).roots)
    tree.find_all((("c", 1),))[0].body.children.extend(
        fmt.parse(fx.chunk(0x10B, zbytes, container_bit=True)).roots)
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


@pytest.fixture(params=[8, 4], ids=["editor-ids", "legacy-ids"])
def zone_geometry_map(settings_map, request):
    doc, raw = build_feature_map(settings_map, id_width=request.param)
    fmt = kernel.import_kernel_module("ted_format")
    zones = helper("test_ted_hint_zones")
    tree = fmt.parse(raw)
    leaf = tree.find_all((("c", 1), ("c", 0x10B)))[0]
    leaf.body.payload = leaf.body.payload.replace(fx.mini(3, struct.pack("<I", 725)),
                                                fx.mini(3, struct.pack("<I", 2)))
    properties = zones.properties(5678, "Beta", id_width=request.param)
    properties = properties.replace(fx.mini(3, struct.pack("<I", 725)), fx.mini(3, struct.pack("<I", 1)))
    properties = properties.replace(fx.mini(5, struct.pack("<3f", 1.25, -2.5, 3.75)),
                                    fx.mini(5, struct.pack("<3f", 10, 10, 0)))
    leaf.body.payload += zones.zone(properties, connections=[(1234, 34)],
                                   cells=[(0, 0, 1)], connection_width=request.param)
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


def feature_payloads(raw):
    tree = kernel.import_kernel_module("ted_format").parse(raw)
    return tuple(tree.find_all(path)[0].body.payload for path in (
        (("c", 1), ("c", 0x101), ("c", 6)),
        (("c", 1), ("c", 0x101), ("c", 9)), (("c", 1), ("c", 0x10B))))


def build_auto_connect_map(zone_geometry_map, *, zero_code=False, empty_window=False):
    """Diagonal neighbours: OR Steep into Water and add an InfantryOnly backlink."""
    doc, raw = zone_geometry_map
    fmt = kernel.import_kernel_module("ted_format")
    zones = helper("test_ted_hint_zones")
    tree = fmt.parse(raw)
    width = doc.zones[0].id_width
    leaf = tree.find_all((("c", 1), ("c", 0x10B)))[0]
    leaf.body.payload = b"".join(
        zones.zone(zones.properties(ident, name, id_width=width).replace(
            fx.mini(3, struct.pack("<I", 725)), fx.mini(3, struct.pack("<I", 1))).replace(
            fx.mini(5, struct.pack("<3f", 1.25, -2.5, 3.75)),
            fx.mini(5, struct.pack("<3f", *(10, 10, 0) if ident == 5678 else doc.zones[0].centre))),
            connections=edges, cells=cells, connection_width=width)
        for ident, name, edges, cells in (
            (1234, "Alpha", [(5678, 32)], [(1, 1, 0)]),
            (5678, "Beta", [], [(2, 2, 1)])))
    codes = [1] * 16
    codes[1 * 4 + 1] = 128
    codes[2 * 4 + 2] = 0 if zero_code else 2
    tree.find_all((("c", 1), ("c", 0x10A)))[0].body.payload = struct.pack("<16I", *codes)
    bounds = tree.find_all((("c", 1), ("c", 0x103)))[0]
    bounds.body = fmt.parse(fx.land_bounds(
        (100, 100, 0) if empty_window else (0, 0, 0), (60, 60, 0))).roots[0].body
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


@pytest.fixture
def auto_connect_map(zone_geometry_map):
    return build_auto_connect_map(zone_geometry_map)


def test_read_all_features_and_preserve_unknowns(feature_map):
    doc, raw = feature_map
    assert not any(name in doc.errors for name in features.FAMILIES)
    assert doc.decals[0].position == (20, 40, 0)
    assert doc.decals[0].picker == (1, 2)
    assert doc.tracks[0].widths == (66, 44, 78)
    assert dict(doc.tracks[0].properties)["segment_width"] == 50
    assert doc.zones[0].hints == (("Base", 2.), ("Retreat", 4.))
    assert doc.zones[0].connections == ((5678, 32),)
    assert doc.zones[0].cells == ((1, 2, 0), (2, 2, 1))
    assert doc.to_model().decals == doc.decals
    assert kernel.import_kernel_module("ted_format").parse(raw).to_bytes(use_cache=False) == raw


ZONE_COLOUR_RGB_RATIOS = (0.125, 0.5, 0.75)


CALLS = [
    ("add_decal", (10, 20), {"picker": (1, 4)}),
    ("move_decal", (0, 30, 40), {}), ("rotate_decal", (0, .5), {}),
    ("scale_decal", (0, 20, 30), {}), ("set_decal_fields", (0,), {"intensity": .5}),
    ("delete_decal", (0,), {}), ("add_track", (), {"record": None}),
    ("add_control_point", (0, 20, 40), {}), ("move_control_point", (0, 0, 20, 30), {}),
    ("delete_control_point", (0, 0), {}), ("set_track_properties", (0,), {"opacity": .5}),
    ("set_control_point_properties", (0, 0), {"width": 50}), ("delete_track", (0,), {}),
    ("add_zone", ("New zone", (10, 20, 0)), {}),
    ("set_zone_parameters", (0,), {"name": "Beta"}),
    ("set_zone_colour", (0, ZONE_COLOUR_RGB_RATIOS), {}),
    ("add_hint", (0, "Chokepoint", 7.25), {}), ("remove_hint", (0, 0), {}),
    ("replace_hint_token", (0, 0, "High_Ground"), {}),
    ("set_hint_value", (0, 0, 7.25), {}), ("delete_zone", (0,), {}),
    ("set_track_width", (0, 1, 55), {}),
]

FLAGS = {
    "add_decal": "DECAL_ADD_VERIFIED", "move_decal": "DECAL_POSITION_WRITES_VERIFIED",
    "delete_decal": "DECAL_DELETE_VERIFIED",
    **{name: "DECAL_WRITES_VERIFIED" for name in ("rotate_decal", "scale_decal", "set_decal_fields")},
    **{name: "TRACK_WRITES_VERIFIED" for name in ("add_control_point", "move_control_point",
        "delete_control_point", "set_track_properties", "set_control_point_properties", "set_track_width")},
    **{name: "TRACK_MEMBERSHIP_WRITES_VERIFIED" for name in ("add_track", "new_track", "delete_track")},
    "set_track_texture": "TRACK_TEXTURE_WRITES_VERIFIED",
    "set_zone_parameters": "HINT_ZONE_NAME_WRITES_VERIFIED",
    "set_zone_colour": "ZONE_COLOUR_WRITES_VERIFIED",
    "add_hint": "HINT_ZONE_WRITES_VERIFIED", "set_hint_value": "HINT_ZONE_WRITES_VERIFIED",
    "remove_hint": "HINT_ZONE_REMOVE_VERIFIED", "replace_hint_token": "HINT_ZONE_TOKEN_WRITES_VERIFIED",
    "add_zone": "ZONE_MEMBERSHIP_WRITES_VERIFIED", "delete_zone": "ZONE_MEMBERSHIP_WRITES_VERIFIED",
    "paint_zone_cells": "ZONE_CELL_WRITES_VERIFIED", "erase_zone_cells": "ZONE_CELL_WRITES_VERIFIED",
    "connect_zones": "ZONE_CONNECTION_WRITES_VERIFIED", "disconnect_zones": "ZONE_CONNECTION_WRITES_VERIFIED",
    "set_zone_centre": "ZONE_CENTRE_WRITES_VERIFIED",
    "reset_zone_connections": "ZONE_RESET_WRITES_VERIFIED",
    "auto_connect_zones": "ZONE_AUTO_CONNECT_WRITES_VERIFIED",
    "generate_zones": "ZONE_GENERATE_WRITES_VERIFIED",
}


@pytest.mark.parametrize("name,args,kwargs", CALLS, ids=[row[0] for row in CALLS])
def test_each_command_refuses_without_history_then_saves_unchanged(feature_map, tmp_path, monkeypatch, name, args, kwargs):
    doc, raw = feature_map
    edit = kernel.import_kernel_module("ted_edit")
    if name in FLAGS:
        monkeypatch.setattr(edit, FLAGS[name], False)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    doc.undo()
    before = doc._object_snapshot(), doc.history.labels, doc.can_redo, doc.to_model()
    with pytest.raises(kernel.WriteRefusal, match=FLAGS.get(name, "Kernel lacks the operation")) as exc:
        getattr(doc, name)(*args, **kwargs)
    assert exc.value.error_class == "feature-write-unverified"
    assert doc._object_snapshot() == before[0]
    assert doc.history.labels == before[1] and doc.can_redo == before[2]
    assert doc.preview_bytes == raw and not doc.dirty
    target = tmp_path / "copy.ted"
    assert doc.save_copy(target).written
    assert target.read_bytes() == raw
    reopened = MapDocument(target)
    assert reopened.decals == doc.decals and reopened.tracks == doc.tracks and reopened.zones == doc.zones
    assert doc.redo() and doc.undo()
    assert doc.preview_bytes == raw


@pytest.mark.parametrize("name,args,kwargs", [row for row in CALLS if row[0] in FLAGS],
                         ids=[row[0] for row in CALLS if row[0] in FLAGS])
def test_every_wired_command_stage_save_reparse_undo(feature_map, monkeypatch, name, args, kwargs):
    doc, raw = feature_map
    edit = kernel.import_kernel_module("ted_edit")
    monkeypatch.setattr(edit, FLAGS[name], True)
    kwargs = dict(kwargs)
    if name == "add_track":
        tree = kernel.import_kernel_module("ted_format").parse(raw)
        kwargs["record"] = kernel.import_kernel_module("ted_tracks").read_tracks(tree).tracks[0].to_bytes()
    original = (doc.decals, doc.tracks, doc.zones)
    assert getattr(doc, name)(*args, **kwargs)
    changed = (doc.decals, doc.tracks, doc.zones)
    assert changed != original and doc.dirty and doc.can_undo
    assert len(doc.pending_operations) == 1
    staged = doc.preview_bytes
    assert kernel.stage_operations(raw, doc.pending_operations) == staged
    assert doc.save().written and doc.path.read_bytes() == staged and not doc.dirty
    reopened = MapDocument(doc.path)
    assert (reopened.decals, reopened.tracks, reopened.zones) == changed
    assert doc.undo() and (doc.decals, doc.tracks, doc.zones) == original and doc.dirty
    assert doc.preview_bytes == raw and not doc.pending_operations
    assert doc.save().written and doc.path.read_bytes() == raw
    assert doc.redo() and (doc.decals, doc.tracks, doc.zones) == changed
    assert doc.save().written and doc.path.read_bytes() == staged
    # Assert the meaning of the adapter, not just that some bytes changed.
    if name == "add_decal":
        assert changed[0][-1].picker == (1, 3)
    elif name == "move_decal":
        assert changed[0][0].position == (30, 40, 0)
    elif name == "rotate_decal":
        assert changed[0][0].angle == .5
    elif name == "scale_decal":
        assert changed[0][0].scale == (20, 30)
    elif name == "set_decal_fields":
        assert changed[0][0].intensity == .5
    elif name == "delete_decal":
        assert changed[0] == ()
    elif name == "add_track":
        assert changed[1] == original[1] * 2
    elif name == "add_control_point":
        assert changed[1][0].points[-1] == (20, 40, 0) and changed[1][0].widths[-1] == 10
    elif name == "move_control_point":
        assert changed[1][0].points[0] == (20, 30, 0)
    elif name == "delete_control_point":
        assert changed[1][0].points == original[1][0].points[1:]
    elif name == "set_track_properties":
        assert dict(changed[1][0].properties)["opacity"] == .5
    elif name == "set_control_point_properties":
        assert changed[1][0].widths == (50, 44, 78)
    elif name == "set_track_width":
        assert changed[1][0].widths == (77, 55, 89)
    elif name == "delete_track":
        assert changed[1] == ()
    elif name == "set_zone_parameters":
        assert changed[2][0].name == "Beta"
    elif name == "set_zone_colour":
        assert changed[2][0].colour[:3] == ZONE_COLOUR_RGB_RATIOS
        assert changed[2][0].colour[-1] == original[2][0].colour[-1]
    elif name == "add_hint":
        assert changed[2][0].hints == original[2][0].hints + (("Chokepoint", 7.25),)
    elif name == "remove_hint":
        assert changed[2][0].hints == (("Retreat", 4.),)
    elif name == "replace_hint_token":
        # The kernel writes hints in the editor's save order (hash buckets), not append order.
        order = kernel.import_kernel_module("ted_hint_zones").editor_hint_order(["Retreat", "High_Ground"])
        assert changed[2][0].hints == tuple((t, {"Retreat": 4., "High_Ground": 2.}[t]) for t in order)
    elif name == "set_hint_value":
        assert changed[2][0].hints == (("Base", 7.25), ("Retreat", 4.))
    elif name == "add_zone":
        assert changed[2][:-1] == original[2]
        assert (changed[2][-1].name, changed[2][-1].centre, changed[2][-1].hints) == ("New zone", (10, 20, 0), ())
    elif name == "delete_zone":
        assert changed[2] == ()


def test_hint_replace_intent_and_duplicates_are_atomic(feature_map):
    doc, raw = feature_map
    hints = doc.zones[0].hints
    assert features.hint_replacement(hints, 0, "High_Ground") == (("High_Ground", 2.), ("Retreat", 4.))
    assert not doc.replace_hint_token(0, 0, "Base")
    for command in (lambda: doc.replace_hint_token(0, 0, "Retreat"), lambda: doc.add_hint(0, "Base", 1.)):
        with pytest.raises(kernel.WriteRefusal) as exc:
            command()
        assert exc.value.error_class == "duplicate-hint-token"
        assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty


def test_picker_clamp_uses_slot_count_and_does_not_modify_loaded_cell():
    assert features.clamp_picker((1, 4)) == (1, 3)
    assert features.clamp_picker((-10, 100)) == (0, 3)
    assert features.clamp_picker((5, 5), 9) == (2, 2)
    assert features.clamp_picker((5, 5), 15) == (2, 2)
    with pytest.raises(ValueError):
        features.clamp_picker((1.5, 2))


def test_refusal_mid_replay_keeps_source_and_destination(feature_map, tmp_path, monkeypatch):
    doc, raw = feature_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "TRACK_WRITES_VERIFIED", False)
    doc.move_object(11, 40, 40)
    doc.set_field("env.sun_z", {"env": 0}, 30.)
    doc.pending_operations.append(features.FeatureOperation("tracks", "set", 0, values=(("opacity", .5),)))
    target = tmp_path / "destination.ted"
    target.write_bytes(b"existing destination")
    installed = []
    monkeypatch.setattr(kernel, "install_document", lambda *a, **kw: installed.append(a))
    before = doc._object_snapshot()
    with pytest.raises(SaveRefused, match="feature-write-unverified"):
        doc.save_copy(target)
    assert not installed
    assert target.read_bytes() == b"existing destination" and doc.path.read_bytes() == raw
    assert doc._object_snapshot() == before


def test_mixed_objects_fields_planes_preserve_features_in_commit_order(feature_map, monkeypatch):
    doc, raw = feature_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "DECAL_WRITES_VERIFIED", False)
    payloads = feature_payloads(raw)
    doc.move_object(11, 40, 40)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    brushes.raise_height(doc, Brush(radius=20, strength=1, falloff="constant"), (20, 20))
    with pytest.raises(kernel.WriteRefusal):
        doc.rotate_decal(0, .5)
    doc.set_field("env.sun_z", {"env": 0}, 60.)
    doc.rotate_object(11, 45.)
    assert isinstance(doc.pending_operations[0], kernel.ObjectOperation)
    assert isinstance(doc.pending_operations[2], kernel.PlaneOperation)
    expected = kernel.stage_operations(raw, doc.pending_operations)
    assert doc.save().written and doc.path.read_bytes() == expected
    assert feature_payloads(expected) == payloads
    while doc.can_undo:
        doc.undo()
    assert doc.dirty and doc.objects[0].rotation[2] == 0
    assert doc.save().written and feature_payloads(doc.path.read_bytes()) == payloads
    while doc.can_redo:
        doc.redo()
    assert doc.save().written and doc.path.read_bytes() == expected
    reread = MapDocument(doc.path)
    assert reread.decals == doc.decals and reread.tracks == doc.tracks and reread.zones == doc.zones


def test_generic_structural_gates_do_not_authorize_feature_writes(feature_map, monkeypatch):
    doc, raw = feature_map
    edit = kernel.import_kernel_module("ted_edit")
    for flag in set(FLAGS.values()):
        monkeypatch.setattr(edit, flag, False)
    for family in features.FAMILIES:
        assert not features.capability(family).enabled
    def forbidden(*args, **kwargs):
        pytest.fail("An unverified writer must never be invoked")
    monkeypatch.setattr(kernel.import_kernel_module("ted_decals"), "write_decals", forbidden)
    monkeypatch.setattr(kernel.import_kernel_module("ted_tracks"), "write_tracks", forbidden)
    monkeypatch.setattr(kernel.import_kernel_module("ted_hint_zones").Zone, "set_name", forbidden)
    for family in features.FAMILIES:
        with pytest.raises(kernel.WriteRefusal):
            kernel.stage_operations(raw, [features.FeatureOperation(family, "delete", 0)])
    assert doc.preview_bytes == raw


def test_bad_feature_leaf_does_not_hide_other_layers(feature_map):
    doc, raw = feature_map
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    tree.find_all((("c", 1), ("c", 0x101), ("c", 6)))[0].body = fmt.RawBody(b"bad")
    opened = MapDocument.from_bytes(tree.to_bytes(), "malformed.ted")
    assert "decals" in opened.errors and opened.decals is None
    assert opened.tracks and opened.zones and opened.heights is not None


@pytest.mark.parametrize("family,command", [(family, command) for family, commands in features.GATES.items()
    for command, (_, flag) in commands.items() if flag is not None])
def test_missing_operation_and_live_flag_gate(feature_map, monkeypatch, family, command):
    doc, raw = feature_map
    edit = kernel.import_kernel_module("ted_edit")
    operation, flag = features.GATES[family][command]
    monkeypatch.setattr(edit, flag, True)
    assert doc.feature_capability(family, command).enabled
    monkeypatch.delattr(edit, operation)
    gate = doc.feature_capability(family, command)
    assert not gate.enabled and gate.reason == f"Kernel lacks the operation {operation}"
    with pytest.raises(kernel.WriteRefusal, match=operation):
        kernel.stage_operations(raw, [features.FeatureOperation(family, command, 0)])
    assert doc.preview_bytes == raw and not doc.can_undo


def test_invalid_kernel_payload_preserves_history_redo_and_selection(feature_map):
    doc, raw = feature_map
    doc.add_decal(10, 20)
    doc.undo()
    doc.selection.add(11)
    before = doc._object_snapshot(), doc.history.labels, doc.can_redo, set(doc.selection)
    with pytest.raises(Exception, match="finite"):
        doc.add_decal(float("nan"), 20)
    assert (doc._object_snapshot(), doc.history.labels, doc.can_redo, set(doc.selection)) == before
    assert doc.preview_bytes == raw and not doc.dirty


def test_save_rechecks_revoked_feature_flag_before_install(feature_map, monkeypatch, tmp_path):
    doc, raw = feature_map
    doc.add_decal(10, 20)
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "DECAL_ADD_VERIFIED", False)
    destination = tmp_path / "destination.ted"
    destination.write_bytes(b"existing")
    before = doc._object_snapshot()
    with pytest.raises(SaveRefused, match="DECAL_ADD_VERIFIED"):
        doc.save_copy(destination)
    assert destination.read_bytes() == b"existing" and doc.path.read_bytes() == raw
    assert doc._object_snapshot() == before and doc.can_undo and doc.dirty


def test_feature_staging_uses_true_header_kind(feature_map, monkeypatch):
    doc, raw = feature_map
    edit = kernel.import_kernel_module("ted_edit")
    apply = edit.apply_edits
    kinds = []
    def observed(before, operations, *, kind):
        actual = kernel.document_kind(kernel.import_kernel_module("ted_format").parse(before))
        assert kind == actual
        kinds.append(kind)
        return apply(before, operations, kind=kind)
    monkeypatch.setattr(edit, "apply_edits", observed)
    doc.add_decal(10, 20)
    doc.move_decal(0, 30, 50)
    doc.add_hint(0, "High_Ground", 3.5)
    doc.save()
    assert kinds and set(kinds) == {"land"}
    space = MapDocument.from_bytes(fx.space_map(), "space.ted")
    space.kind = "land"  # UI metadata cannot override the real header.
    with pytest.raises(kernel.WriteRefusal, match="space-map kernel evidence"):
        space.add_decal(1, 2)
    assert not space.can_undo and not space.dirty


def test_features_interleave_with_objects_fields_planes_and_save_history(feature_map):
    doc, raw = feature_map
    doc.move_object(11, 40, 40)
    doc.add_decal(10, 20)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    brushes.raise_height(doc, Brush(radius=20, strength=1, falloff="constant"), (20, 20))
    doc.move_decal(1, 70, 80)
    doc.add_hint(0, "High_Ground", 3.5)
    doc.delete_decal(0)
    doc.set_hint_value(0, 2, 7.25)
    assert [type(op) for op in doc.pending_operations] == [kernel.ObjectOperation,
        features.FeatureOperation, kernel.import_kernel_module("ted_edit").SetField,
        kernel.PlaneOperation, *([features.FeatureOperation] * 4)]
    expected = kernel.stage_operations(raw, doc.pending_operations)
    assert doc.save().written and doc.path.read_bytes() == expected
    assert doc.decals[0].position == (70, 80, 0)
    assert doc.zones[0].hints[-1] == ("High_Ground", 7.25)
    while doc.can_undo:
        doc.undo()
    assert doc.preview_bytes == raw and doc.save().written and doc.path.read_bytes() == raw
    while doc.can_redo:
        doc.redo()
    assert doc.save().written and doc.path.read_bytes() == expected


def test_a_save_after_a_save_stages_only_the_new_edits(feature_map, monkeypatch):
    doc, raw = feature_map
    doc.move_object(11, 40, 40)
    doc.add_decal(10, 20)
    doc.set_field("env.sun_z", {"env": 0}, 20.)
    brushes.raise_height(doc, Brush(radius=20, strength=1, falloff="constant"), (20, 20))
    assert doc.save().written
    first = len(doc.pending_operations)
    staged = []
    stage = kernel.stage_operations
    monkeypatch.setattr(kernel, "stage_operations", lambda before, ops, **k: staged.append(list(ops)) or
                        stage(before, ops, **k))
    doc.move_decal(1, 70, 80)
    doc.add_hint(0, "High_Ground", 3.5)
    staged.clear()
    assert doc.save().written
    assert staged[0] == doc.pending_operations[-2:]   # resumed from the first save's replay
    assert doc.path.read_bytes() == stage(raw, doc.pending_operations)
    calls = len(staged)
    assert doc.autosave_job()() == doc.path.read_bytes() and len(staged) == calls   # nothing left to stage
    doc.undo()
    doc.set_hint_value(0, 1, 7.25)   # the history diverges from the second save
    staged.clear()
    assert doc.save().written
    assert staged[0] == doc.pending_operations[first:]   # replayed from the first save (RT9)
    assert doc.path.read_bytes() == stage(raw, doc.pending_operations)


def test_a_replay_never_resumes_inside_one_call_s_object_group(monkeypatch):
    staged = []
    monkeypatch.setattr(kernel, "stage_operations",
                        lambda before, ops: staged.append(tuple(ops)) or before + b"+" * len(ops))
    move = lambda oid, batch: kernel.ObjectOperation("move", oid, (1., 2.), batch=batch)   # noqa: E731
    one_call = (move(1, 7), move(2, 7))
    later = one_call + (move(3, 8),)
    assert not kernel._group_boundary(one_call, 1) and kernel._group_boundary(one_call, 2)
    assert kernel._group_boundary(later, 0) and kernel._group_boundary(later, 2)
    inside = (b"map", one_call[:1], b"map+")
    assert kernel.stage_operations_from(inside, b"map", later) == (b"map+++", (b"map", later, b"map+++"))
    assert staged == [later]   # a full replay, not the split call's second half
    staged.clear()
    after = (b"map", one_call, b"map++")
    assert kernel.stage_operations_from(after, b"map", later)[0] == b"map+++" and staged == [later[2:]]
    staged.clear()
    assert kernel.stage_operations_from(after, b"other", later)[0] == b"other+++" and staged == [later]


@pytest.mark.parametrize("map_name,family", [
    ("UM11_RAIDERS_OF_THE_LOST_HOLOCRON", "decals"), ("EM09_A_NEW_WEAPON_OF_WAR", "tracks"),
    ("_MP_LAND_RYLOTH", "zones")])
def test_shipped_meg_map_reads_every_record_in_memory(map_name, family):
    roots = find_game_roots()
    for root in roots:
        game = GameData(root)
        for name in game.list(f"DATA/*{map_name}.TED"):
            source = game._source(name)
            if source is not None and source[1] is not None:
                doc = MapDocument.from_bytes(game.read(name), name)
                assert doc.kind == "land" and getattr(doc, family), f"{name} must exercise {family}"
                assert not any(f in doc.errors for f in features.FAMILIES)
                for f in features.FAMILIES:
                    for record in getattr(doc, f) or ():
                        assert record is not None
                return
    pytest.skip(f"Shipped {map_name} not found in install MEGs")


def test_legacy_zone_ids_edit_through_the_same_commands(legacy_feature_map):
    doc, raw = legacy_feature_map
    assert doc.zones[0].zone_id == 1234
    doc.set_zone_parameters(0, name="Beta")
    doc.add_hint(0, "Chokepoint", 7.25)
    doc.remove_hint(0, [h[0] for h in doc.zones[0].hints].index("Base"))
    doc.replace_hint_token(0, [h[0] for h in doc.zones[0].hints].index("Retreat"), "High_Ground")
    assert doc.save().written
    zone = MapDocument(doc.path).zones[0]
    assert zone.name == "Beta" and dict(zone.hints) == {"Chokepoint": 7.25, "High_Ground": 4.}
    hz = kernel.import_kernel_module("ted_hint_zones")
    tree = kernel.import_kernel_module("ted_format").parse(doc.path.read_bytes())
    saved = hz.parse(tree.find_all((("c", 1), ("c", 0x10B)))[0].body.payload).zones[0]
    assert saved.zone_id_width == 4 and saved.connections[0].target_id == 5678
    while doc.undo():
        pass
    assert doc.preview_bytes == raw


def test_legacy_zone_gate_refuses_without_history(legacy_feature_map, monkeypatch):
    doc, raw = legacy_feature_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    with pytest.raises(kernel.WriteRefusal, match="HINT_ZONE_LEGACY_IDS_VERIFIED"):
        doc.add_hint(0, "Chokepoint", 7.25)
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty


ZONE_GEOMETRY_CALLS = [
    ("paint_zone_cells", (0, [(0, 0), (1, 2), (3, 3)]), "ZONE_CELL_WRITES_VERIFIED"),
    ("erase_zone_cells", (0, [(0, 0), (1, 2)]), "ZONE_CELL_WRITES_VERIFIED"),
    ("connect_zones", (0, 1, "Shield"), "ZONE_CONNECTION_WRITES_VERIFIED"),
    ("disconnect_zones", (0, 1, "Water"), "ZONE_CONNECTION_WRITES_VERIFIED"),
    ("set_zone_centre", (0, (21, 22, 23)), "ZONE_CENTRE_WRITES_VERIFIED"),
    ("reset_zone_connections", (), "ZONE_RESET_WRITES_VERIFIED"),
    ("auto_connect_zones", (), "ZONE_AUTO_CONNECT_WRITES_VERIFIED"),
]


@pytest.mark.parametrize("name,args,flag", ZONE_GEOMETRY_CALLS)
def test_zone_geometry_stage_replay_save_undo(zone_geometry_map, monkeypatch, name, args, flag):
    if name == "auto_connect_zones":
        zone_geometry_map = build_auto_connect_map(zone_geometry_map)
    doc, raw = zone_geometry_map
    edit = kernel.import_kernel_module("ted_edit")
    monkeypatch.setattr(edit, flag, True)
    calls = []
    apply = edit.apply_edits
    def traced(before, ops, **kwargs):
        calls.append(kwargs["kind"])
        return apply(before, ops, **kwargs)
    monkeypatch.setattr(edit, "apply_edits", traced)
    original = doc.zones
    other_features = doc.decals, doc.tracks
    assert getattr(doc, name)(*args)
    changed, staged = doc.zones, doc.preview_bytes
    assert len(doc.history.labels) == len(doc.pending_operations) == 1
    assert kernel.stage_operations(raw, doc.pending_operations) == staged
    assert doc.save().written and MapDocument(doc.path).zones == changed
    assert calls and set(calls) == {"land"}
    assert doc.undo() and doc.zones == original and doc.preview_bytes == raw
    assert doc.save().written and doc.path.read_bytes() == raw
    assert doc.redo() and doc.preview_bytes == staged
    assert doc.save().written and MapDocument(doc.path).zones == changed
    assert all(z.id_width == original[0].id_width for z in changed)
    if name == "paint_zone_cells":
        assert changed[0].cells == original[0].cells + ((3, 3, 1),)
        assert changed[1].cells == original[1].cells
        assert changed[0].centre == original[0].centre
    elif name == "erase_zone_cells":
        assert changed[0].cells == ((2, 2, 1),) and changed[1] == original[1]
        assert changed[0].centre == original[0].centre
    elif name == "connect_zones":
        assert dict(changed[0].connections)[5678] == 96
        assert dict(changed[1].connections)[1234] == 98
    elif name == "disconnect_zones":
        assert changed[0].connections == ()
        assert changed[1].connections == ((1234, 2),)
    elif name == "reset_zone_connections":
        assert changed == tuple(replace(zone, connections=()) for zone in original)
        assert (doc.decals, doc.tracks) == other_features
    elif name == "auto_connect_zones":
        assert changed == (replace(original[0], connections=((5678, 34),)),
                           replace(original[1], connections=((1234, 128),)))
        assert (doc.decals, doc.tracks) == other_features
    else:
        assert changed[0].centre == (21, 22, 23)
        assert changed[0].cells == original[0].cells


@pytest.mark.parametrize("name,args,flag", ZONE_GEOMETRY_CALLS)
def test_zone_geometry_closed_and_revoked_flags(zone_geometry_map, tmp_path, monkeypatch, name, args, flag):
    if name == "auto_connect_zones":
        zone_geometry_map = build_auto_connect_map(zone_geometry_map)
    doc, raw = zone_geometry_map
    edit = kernel.import_kernel_module("ted_edit")
    doc.set_zone_parameters(0, name="Renamed")
    assert doc.undo()
    before = doc._object_snapshot(), doc.history.labels, doc.can_redo
    monkeypatch.setattr(edit, flag, False)
    with pytest.raises(kernel.WriteRefusal, match=flag):
        getattr(doc, name)(*args)
    assert (doc._object_snapshot(), doc.history.labels, doc.can_redo) == before
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty
    monkeypatch.setattr(edit, flag, True)
    assert getattr(doc, name)(*args)
    monkeypatch.setattr(edit, flag, False)
    target = tmp_path / "refused.ted"
    with pytest.raises(SaveRefused, match=flag):
        doc.save_copy(target)
    assert not target.exists() and doc.path.read_bytes() == raw


@pytest.mark.parametrize("name,args,flag", ZONE_GEOMETRY_CALLS)
def test_zone_geometry_legacy_preflight(zone_geometry_map, monkeypatch, name, args, flag):
    if name == "auto_connect_zones":
        zone_geometry_map = build_auto_connect_map(zone_geometry_map)
    doc, raw = zone_geometry_map
    if doc.zones[0].id_width != 4:
        return
    edit = kernel.import_kernel_module("ted_edit")
    monkeypatch.setattr(edit, flag, True)
    monkeypatch.setattr(edit, "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    with pytest.raises(kernel.WriteRefusal, match="HINT_ZONE_LEGACY_IDS_VERIFIED"):
        getattr(doc, name)(*args)
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty


@pytest.mark.parametrize("command,name", [
    ("reset_connections", "reset_zone_connections"), ("auto_connect", "auto_connect_zones")])
def test_whole_map_zone_command_satisfied_noop(zone_geometry_map, monkeypatch, command, name):
    if name == "auto_connect_zones":
        zone_geometry_map = build_auto_connect_map(zone_geometry_map)
    doc, _ = zone_geometry_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), FLAGS[name], True)
    assert getattr(doc, name)()
    assert doc.save().written
    empty = MapDocument(doc.path)
    raw = empty.preview_bytes
    assert features.stage(raw, [features.FeatureOperation("zones", command)]) == raw
    assert getattr(empty, name)() is False
    assert empty.preview_bytes == raw and not empty.dirty and not empty.can_undo
    assert not empty.pending_operations and not empty.history.labels
    # A satisfied whole-map command also preserves an existing redo branch.
    empty.set_zone_parameters(0, name="Renamed")
    assert empty.undo()
    before = empty._object_snapshot(), empty.history.labels, empty.can_redo
    assert getattr(empty, name)() is False
    assert (empty._object_snapshot(), empty.history.labels, empty.can_redo) == before


@pytest.mark.parametrize("fault,reason", [("zero_code", "code 0"), ("empty_window", "window")])
def test_auto_connect_kernel_refusal_preserves_preview_history_redo(zone_geometry_map, monkeypatch, fault, reason):
    doc, raw = build_auto_connect_map(zone_geometry_map, **{fault: True})
    edit = kernel.import_kernel_module("ted_edit")
    monkeypatch.setattr(edit, "ZONE_AUTO_CONNECT_WRITES_VERIFIED", True)
    doc.set_zone_parameters(0, name="Renamed")
    assert doc.undo()
    before = doc._object_snapshot(), doc.history.labels, doc.can_redo
    with pytest.raises(edit.ConstraintViolation, match=reason):
        doc.auto_connect_zones()
    assert (doc._object_snapshot(), doc.history.labels, doc.can_redo) == before
    assert doc.preview_bytes == raw and not doc.dirty and not doc.can_undo
    assert not doc.pending_operations and doc.can_redo


@pytest.mark.parametrize("shape,radius,count", [
    ("Circle", 0, 1), ("Circle", 1, 5), ("Circle", 3, 29),
    ("Square", 0, 1), ("Square", 1, 9), ("Square", 3, 49)])
def test_zone_brush_shape(shape, radius, count):
    cells = features.zone_brush_cells(10.25, 10.25, shape, radius, 30, 30)
    expected = {(10+dx, 10+dy) for dx in range(-radius, radius+1)
                for dy in range(-radius, radius+1)
                if shape == "Square" or dx*dx + dy*dy <= radius*radius}
    assert cells == expected and len(cells) == count
    clipped = features.zone_brush_cells(.25, .25, shape, radius, 4, 4)
    assert clipped == {(x-10, y-10) for x, y in expected if 10 <= x < 14 and 10 <= y < 14}


def test_zone_connection_names_and_refusal(zone_geometry_map, monkeypatch):
    doc, raw = zone_geometry_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "ZONE_CONNECTION_WRITES_VERIFIED", True)
    assert tuple(features.connection_types().values()) == (
        "Clear", "Steep", "Obstacle", "RebelWall", "EmpireWall", "Water", "Shield", "InfantryOnly", "Impassable")
    with pytest.raises(kernel.WriteRefusal, match="Choose a kernel connection type"):
        doc.connect_zones(0, 1, "Unknown")
    assert doc.preview_bytes == raw and not doc.can_undo


@pytest.mark.parametrize("name,args,flag", ZONE_GEOMETRY_CALLS)
def test_zone_geometry_actual_header_kind(monkeypatch, name, args, flag):
    doc = MapDocument.from_bytes(fx.space_map(), "space.ted")
    doc.kind = "land"
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, True)
    with pytest.raises(kernel.WriteRefusal, match="space-map kernel evidence"):
        getattr(doc, name)(*args)
    assert not doc.can_undo and not doc.dirty


@pytest.mark.parametrize("preserve", [True, False])
def test_generate_planning(feature_map, monkeypatch, preserve):
    doc, raw = feature_map
    edit = kernel.import_kernel_module("ted_edit")
    calls = []
    def apply(before, ops, kind):
        calls.append((ops, kind))
        return before, [edit.OpResult("GenerateZones", "applied", guards=("divide-by-zero",))]
    monkeypatch.setattr(edit, "apply_edits", apply)
    results = []
    assert features.stage(raw, [features.FeatureOperation("zones", "generate", values=(preserve,))], results=results) == raw
    assert calls == [([edit.GenerateZones(preserve=preserve, strict=False)], "land")]
    assert results[0].guards == ("divide-by-zero",)
    assert doc.generate_zones(preserve)[0].guards == ("divide-by-zero",)
    assert not doc.dirty and not doc.can_undo


@pytest.mark.parametrize("preserve", [True, False])
def test_generate_roundtrip(auto_connect_map, preserve):
    doc, raw = auto_connect_map
    original = doc.zones
    results = doc.generate_zones(preserve)
    assert results[0].field_name == "GenerateZones"
    changed = doc.zones
    assert changed and doc.dirty and doc.can_undo
    if preserve:
        assert {z.zone_id for z in original} <= {z.zone_id for z in changed}
    else:
        assert not {z.zone_id for z in original} & {z.zone_id for z in changed}
    assert doc.save().written and MapDocument(doc.path).zones == changed
    assert doc.undo() and doc.zones == original and doc.preview_bytes == raw
    assert doc.redo() and doc.zones == changed


@pytest.mark.parametrize("missing", ["GenerateZones", "ZONE_GENERATE_WRITES_VERIFIED"])
def test_generate_missing_capability(feature_map, monkeypatch, missing):
    doc, raw = feature_map
    monkeypatch.delattr(kernel.import_kernel_module("ted_edit"), missing)
    gate = features.capability("zones", "land", "generate")
    assert not gate.enabled and missing in gate.reason
    with pytest.raises(kernel.WriteRefusal, match=missing):
        doc.generate_zones()
    assert doc.preview_bytes == raw and not doc.can_undo


def test_generate_legacy_preflight(legacy_feature_map, monkeypatch):
    doc, raw = legacy_feature_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "HINT_ZONE_LEGACY_IDS_VERIFIED", False)
    with pytest.raises(kernel.WriteRefusal, match="HINT_ZONE_LEGACY_IDS_VERIFIED"):
        doc.generate_zones(False)
    assert doc.preview_bytes == raw and not doc.dirty
